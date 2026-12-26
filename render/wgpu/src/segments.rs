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
thread_local! {
    /// Recorded-but-unfinished segments of the current command stream, in order.
    static SEGMENTS: RefCell<Vec<Segment>> = const { RefCell::new(Vec::new()) };
    /// Total render passes at the last cut.
    static CUT_AT: Cell<u64> = const { Cell::new(0) };
    /// Total draw commands at the last cut.
    static CUT_AT_DRAWS: Cell<u64> = const { Cell::new(0) };
}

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
    CUT_AT.with(|c| c.set(at.0));
    CUT_AT_DRAWS.with(|c| c.set(at.1));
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
    if now.0.saturating_sub(CUT_AT.with(Cell::get)) < PASSES_PER_SEGMENT
        && now.1.saturating_sub(CUT_AT_DRAWS.with(Cell::get)) < DRAWS_PER_SEGMENT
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
    SEGMENTS.with(|s| s.borrow_mut().push(Segment::started(recorded)));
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
    SEGMENTS.with(|s| s.borrow_mut().push(Segment::started(recorded)));
    crate::perf_counters::inc(crate::perf_counters::SEGMENTS);
}

/// Finishes all pending segments followed by `tail` (the encoder still being recorded into),
/// in parallel, returning the command buffers in recording order for a single submit.
pub fn finish_all(
    descriptors: &Descriptors,
    tail: wgpu::CommandEncoder,
) -> Vec<wgpu::CommandBuffer> {
    let _ = descriptors;
    finish_encoders(take_all(tail))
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
    SEGMENTS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Puts segments another thread recorded (`take_pending`) before this thread's own.
pub fn restore(mut earlier: Vec<Segment>) {
    if earlier.is_empty() {
        return;
    }
    SEGMENTS.with(|s| {
        let mut segments = s.borrow_mut();
        earlier.append(&mut segments);
        *segments = earlier;
    });
}

/// Takes the pending segments followed by `tail`, in recording order, to be finished
/// elsewhere (`finish_encoders`; on the present thread, see `crate::present`). Only on the
/// thread that recorded them.
pub fn take_all(tail: wgpu::CommandEncoder) -> Vec<Segment> {
    let mut encoders = SEGMENTS.with(|s| std::mem::take(&mut *s.borrow_mut()));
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
