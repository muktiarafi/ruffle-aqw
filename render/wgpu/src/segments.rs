//! AQW build: parallel command encoding.
//!
//! wgpu records render passes cheaply and does the expensive work (validation, resource
//! tracking, and the driver's own command recording) in `CommandEncoder::finish`. Crowded AQW
//! scenes record 1000-2000+ passes per frame, all in one encoder, so `finish` ran on one core.
//!
//! Instead, the frame's single command stream is cut into consecutive segments between render
//! passes; the segments are finished in parallel and submitted, in recording order, in the
//! same `queue.submit`. The GPU receives exactly the same commands in the same order, within
//! the same frame.
//!
//! A segment is finished on the thread pool as soon as it is cut, while the rest of the frame
//! is still being recorded (`Segment`); at submit time only what no worker has taken yet is
//! left to do. `RUFFLE_NO_EARLY_FINISH` keeps all of it for the submit, for comparisons.

use crate::descriptors::Descriptors;
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

// Per thread, not in the shared `Descriptors`: one thread renders one player, and several
// players (on several threads) can share `Descriptors` (Ruffle's test runner does). A segment
// must only ever be submitted by the player that recorded it.
// Turu: single TLS slot to stay within Android Bionic's 128 pthread_key_t limit.
struct SegmentsTls {
    /// Recorded-but-unfinished segments of the current command stream, in order.
    segments: RefCell<Vec<Segment>>,
    /// Total render passes at the last cut.
    cut_at: Cell<u64>,
    /// Total draw commands at the last cut.
    cut_at_draws: Cell<u64>,
}

impl SegmentsTls {
    const fn new() -> Self {
        Self {
            segments: RefCell::new(Vec::new()),
            cut_at: Cell::new(0),
            cut_at_draws: Cell::new(0),
        }
    }
}

thread_local! {
    static TLS: SegmentsTls = const { SegmentsTls::new() };
}

/// Turu: segments finished and submitted together at most. On Metal, wgpu makes a command
/// buffer of every pass (and of the barriers before it) when an encoder is finished, and they
/// count against the queue's 4096 until submitted: a crowded frame with skill animations on
/// (2000+ passes) ran out in one submit, which wgpu treats as a lost device ("the graphics
/// driver stopped working"). A segment has about [`PASSES_PER_SEGMENT`] passes, so a batch
/// stays far below that. (Mugetsu's D3D12 merges a pass's command buffers; Metal doesn't.)
/// Only [`finish_in_batches`] batches: Mugetsu's present thread (Windows by default) finishes
/// a frame's segments all at once. On Metal, no more than a batch is finished ahead of the
/// submit either ([`may_start`]): what is finished early counts against the 4096 too.
const SEGMENTS_PER_SUBMIT: usize = 16;

/// Render passes per segment: enough to amortize per-encoder overhead, few enough that a
/// heavy frame splits across all cores.
const PASSES_PER_SEGMENT: u64 = 48;
/// Or this many draw commands: an atlas page's passes hold the draws of dozens of layers, so a
/// segment of 48 of them would be far more work than one of 48 ordinary passes.
const DRAWS_PER_SEGMENT: u64 = 256;

/// A piece of a command stream, recorded and to be finished by whoever takes it first: a
/// worker, started when it was cut, or whoever submits it.
pub struct Segment(Arc<Slot>);

struct Slot {
    state: Mutex<State>,
    finished: Condvar,
}

enum State {
    Recorded(wgpu::CommandEncoder),
    /// Someone is finishing it, or its commands were taken or dropped.
    Taken,
    Finished(wgpu::CommandBuffer),
}

impl Slot {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Finishes the commands, unless someone else took them.
    fn finish(&self) {
        let mut state = self.lock();
        if !matches!(*state, State::Recorded(_)) {
            return;
        }
        let State::Recorded(encoder) = std::mem::replace(&mut *state, State::Taken) else {
            unreachable!("looked at above")
        };
        drop(state);
        let commands = encoder.finish();
        *self.lock() = State::Finished(commands);
        self.finished.notify_all();
    }
}

impl Segment {
    fn new(encoder: wgpu::CommandEncoder) -> Self {
        Self(Arc::new(Slot {
            state: Mutex::new(State::Recorded(encoder)),
            finished: Condvar::new(),
        }))
    }

    /// `new`, for a segment that isn't recorded into any more while others still are: a worker
    /// starts on it.
    fn started(encoder: wgpu::CommandEncoder) -> Self {
        static EARLY: OnceLock<bool> = OnceLock::new();
        let segment = Self::new(encoder);
        if *EARLY.get_or_init(|| std::env::var_os("RUFFLE_NO_EARLY_FINISH").is_none()) {
            let slot = segment.0.clone();
            rayon::spawn(move || slot.finish());
        }
        segment
    }

    /// Its commands, once whoever took them is done (`Slot::finish` was called before).
    fn commands(self) -> wgpu::CommandBuffer {
        let mut state = self.0.lock();
        loop {
            match std::mem::replace(&mut *state, State::Taken) {
                State::Finished(commands) => return commands,
                State::Taken => {
                    state = self
                        .0
                        .finished
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                State::Recorded(_) => unreachable!("finished or being finished"),
            }
        }
    }

    /// Lets go of its commands and of what they hold (the device): waits for whoever is just
    /// finishing them.
    fn forget(self) {
        let recorded = {
            let mut state = self.0.lock();
            match &*state {
                State::Recorded(_) => Some(std::mem::replace(&mut *state, State::Taken)),
                State::Taken | State::Finished(_) => None,
            }
        };
        if recorded.is_none() {
            drop(self.commands());
        }
    }
}

fn cut_points() -> (u64, u64) {
    (
        crate::perf_counters::total_passes(),
        crate::perf_counters::total_draws(),
    )
}

fn set_cut(at: (u64, u64)) {
    TLS.with(|tls| {
        tls.cut_at.set(at.0);
        tls.cut_at_draws.set(at.1);
    });
}

/// Turu: whether a worker may finish the next segment before the frame is submitted, `pending`
/// segments being recorded already. Not on Metal past a batch (see [`SEGMENTS_PER_SUBMIT`]):
/// the rest is finished, and submitted, a batch at a time in [`finish_in_batches`].
fn may_start(backend: wgpu::Backend, pending: usize) -> bool {
    backend != wgpu::Backend::Metal || pending < SEGMENTS_PER_SUBMIT
}

/// Queues a segment that isn't recorded into any more.
fn push(descriptors: &Descriptors, recorded: wgpu::CommandEncoder) {
    TLS.with(|tls| {
        let mut segments = tls.segments.borrow_mut();
        let segment = if may_start(descriptors.backend, segments.len()) {
            Segment::started(recorded)
        } else {
            Segment::new(recorded)
        };
        segments.push(segment);
    });
}

/// `RUFFLE_SERIAL_ENCODING` keeps the single-encoder behavior, for A/B comparisons.
fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_SERIAL_ENCODING").is_none())
}

/// Called only where no render pass is open on `encoder` (between passes). If enough passes
/// were recorded since the last cut, moves them into a pending segment and continues
/// recording into a fresh encoder.
pub fn maybe_cut(descriptors: &Descriptors, encoder: &mut wgpu::CommandEncoder) {
    if !enabled() {
        return;
    }
    let now = cut_points();
    let (cut_at, cut_at_draws) = TLS.with(|tls| (tls.cut_at.get(), tls.cut_at_draws.get()));
    if now.0.saturating_sub(cut_at) < PASSES_PER_SEGMENT
        && now.1.saturating_sub(cut_at_draws) < DRAWS_PER_SEGMENT
    {
        return;
    }
    set_cut(now);
    let recorded = std::mem::replace(
        encoder,
        descriptors
            .device
            .create_command_encoder(&Default::default()),
    );
    push(descriptors, recorded);
    crate::perf_counters::inc(crate::perf_counters::SEGMENTS);
}

/// Cuts unconditionally (if enabled). For work that isn't counted in render passes, like the
/// cacheAsBitmap/filter phase of a frame. Only call where no render pass is open.
pub fn cut_now(descriptors: &Descriptors, encoder: &mut wgpu::CommandEncoder) {
    if !enabled() {
        return;
    }
    set_cut(cut_points());
    let recorded = std::mem::replace(
        encoder,
        descriptors
            .device
            .create_command_encoder(&Default::default()),
    );
    push(descriptors, recorded);
    crate::perf_counters::inc(crate::perf_counters::SEGMENTS);
}

/// Finishes all pending segments followed by `tail` (the encoder still being recorded into),
/// in parallel, returning the command buffers in recording order for a single submit.
///
/// Turu: past [`SEGMENTS_PER_SUBMIT`], the earlier segments are finished and submitted here,
/// a batch at a time, in order; the last batch is returned. The staging belt must be finished
/// before this is called (as it always is), since the early batches reach the GPU first.
pub fn finish_all(
    descriptors: &Descriptors,
    tail: wgpu::CommandEncoder,
) -> Vec<wgpu::CommandBuffer> {
    finish_in_batches(descriptors, take_all(tail))
}

/// Turu: [`finish_encoders`], past [`SEGMENTS_PER_SUBMIT`] finishing and submitting the
/// earlier ones here, a batch at a time, in order; the last batch is returned (see
/// [`finish_all`]). Also for a frame whose new shapes' uploads go ahead of it
/// (`crate::shape_uploads`, on in Mugetsu's frontend).
pub fn finish_in_batches(
    descriptors: &Descriptors,
    mut segments: Vec<Segment>,
) -> Vec<wgpu::CommandBuffer> {
    while segments.len() > SEGMENTS_PER_SUBMIT {
        let rest = segments.split_off(SEGMENTS_PER_SUBMIT);
        let command_buffers = finish_encoders(segments);
        // Turu: hold the render-thread submit gate around early-batch submits so they cannot
        // overlap `surface.configure()` (see `render_thread::submitting`).
        let _gate = crate::render_thread::submitting();
        descriptors.queue.submit(command_buffers);
        segments = rest;
    }
    finish_encoders(segments)
}

/// Drops the segments recorded so far on this thread without submitting them: at shutdown
/// (they hold the device; this thread's storage is freed last of all, when the graphics
/// driver is already gone). Returns how many there were.
pub fn clear() -> usize {
    let segments = take_pending();
    let count = segments.len();
    segments.into_iter().for_each(Segment::forget);
    count
}

/// Takes the segments recorded so far on this thread, in order, without finishing them: the
/// command stream goes on being recorded by another thread (see `crate::render_thread`),
/// which takes them over with `restore`.
pub fn take_pending() -> Vec<Segment> {
    TLS.with(|tls| std::mem::take(&mut *tls.segments.borrow_mut()))
}

/// Puts segments another thread recorded (`take_pending`) before this thread's own.
pub fn restore(mut earlier: Vec<Segment>) {
    if earlier.is_empty() {
        return;
    }
    TLS.with(|tls| {
        let mut segments = tls.segments.borrow_mut();
        earlier.append(&mut segments);
        *segments = earlier;
    });
}

/// Takes the pending segments followed by `tail`, in recording order, to be finished
/// elsewhere (`finish_encoders`; on the present thread, see `crate::present`). Only on the
/// thread that recorded them.
pub fn take_all(tail: wgpu::CommandEncoder) -> Vec<Segment> {
    let mut encoders = TLS.with(|tls| std::mem::take(&mut *tls.segments.borrow_mut()));
    set_cut(cut_points());
    encoders.push(Segment::new(tail));
    encoders
}

/// Finishes what is left to finish of `segments` in parallel, returning the command buffers in
/// the same order.
pub fn finish_encoders(segments: Vec<Segment>) -> Vec<wgpu::CommandBuffer> {
    if let [segment] = &segments[..] {
        segment.0.finish();
    } else {
        segments.par_iter().for_each(|segment| segment.0.finish());
    }
    // (Those a worker took are waited for here, not on the pool.)
    segments.into_iter().map(Segment::commands).collect()
}

impl From<wgpu::CommandEncoder> for Segment {
    fn from(encoder: wgpu::CommandEncoder) -> Self {
        Self::new(encoder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(segment: &Segment) -> &'static str {
        match *segment.0.lock() {
            State::Recorded(_) => "recorded",
            State::Taken => "taken",
            State::Finished(_) => "finished",
        }
    }

    /// On Metal no more than a batch is finished ahead of the submit: finished command buffers
    /// count against the queue's limit until they are submitted.
    #[test]
    fn metal_starts_no_more_than_a_batch_early() {
        assert!(may_start(wgpu::Backend::Metal, SEGMENTS_PER_SUBMIT - 1));
        assert!(!may_start(wgpu::Backend::Metal, SEGMENTS_PER_SUBMIT));
        assert!(may_start(wgpu::Backend::Vulkan, SEGMENTS_PER_SUBMIT));
    }

    /// A segment is finished once, by a worker or by whoever submits it, and what is let go of
    /// holds nothing any more.
    #[test]
    fn a_segment_is_finished_by_whoever_takes_it_first() {
        let Some(descriptors) = crate::shape_uploads::tests::descriptors() else {
            return;
        };
        let (_one_at_a_time, descriptors) = descriptors;
        let encoder = || {
            descriptors
                .device
                .create_command_encoder(&Default::default())
        };
        let segment = Segment::new(encoder());
        assert_eq!(state(&segment), "recorded");
        segment.0.finish();
        assert_eq!(state(&segment), "finished");
        segment.0.finish();
        let commands = segment.commands();

        // Many at once, some started early: as many command buffers come back.
        let many = (0..64)
            .map(|n| {
                if n % 3 == 0 {
                    Segment::new(encoder())
                } else {
                    Segment::started(encoder())
                }
            })
            .collect();
        let finished = finish_encoders(many);
        assert_eq!(finished.len(), 64);
        descriptors
            .queue
            .submit(std::iter::once(commands).chain(finished));

        for n in 0..64 {
            let segment = if n % 2 == 0 {
                Segment::new(encoder())
            } else {
                Segment::started(encoder())
            };
            let slot = segment.0.clone();
            segment.forget();
            assert!(matches!(*slot.lock(), State::Taken));
        }
    }
}
