//! AQW build: how long the player's work OUTSIDE its frames takes, for the perf log.
//!
//! The perf log's "frame" time is a game frame's own work. An input event (a click runs the
//! game's click script at once) and a finished task (a download's file is set up and its
//! "complete" script runs) are handled between frames, on the same thread, and were timed
//! by nothing: a session of 2026-11-20 had 86 gaps of 50 to 90 ms between game frames while
//! shop rows were clicked, with no frame over 7 ms. This says which of the two it is.
//! Measuring only: two clock reads for each event or task.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Copy, Clone)]
pub enum Kind {
    MouseMove,
    MouseDown,
    MouseUp,
    Key,
    OtherEvent,
    /// A step of one of the player's futures (a loader, a fetch, a timer).
    Task,
}

const NAMES: [&str; 6] = [
    "mouse moves",
    "mouse presses",
    "mouse releases",
    "keys",
    "other events",
    "tasks",
];

/// One of these that takes this long gets a line of its own, at once: the lines around it
/// (a "press at", a "loaded SWF") say what it was.
const SLOW_MICROS: u64 = 10_000;

struct Slot {
    count: AtomicU64,
    micros: AtomicU64,
    longest: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            micros: AtomicU64::new(0),
            longest: AtomicU64::new(0),
        }
    }
}

static SLOTS: [Slot; 6] = [const { Slot::new() }; 6];

pub fn kind_of(event: &ruffle_core::PlayerEvent) -> Kind {
    use ruffle_core::PlayerEvent;
    match event {
        PlayerEvent::MouseMove { .. } => Kind::MouseMove,
        PlayerEvent::MouseDown { .. } => Kind::MouseDown,
        PlayerEvent::MouseUp { .. } => Kind::MouseUp,
        PlayerEvent::KeyDown { .. } | PlayerEvent::KeyUp { .. } => Kind::Key,
        _ => Kind::OtherEvent,
    }
}

pub fn timed<T>(kind: Kind, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = work();
    let micros = start.elapsed().as_micros() as u64;
    let slot = &SLOTS[kind as usize];
    slot.count.fetch_add(1, Ordering::Relaxed);
    slot.micros.fetch_add(micros, Ordering::Relaxed);
    slot.longest.fetch_max(micros, Ordering::Relaxed);
    if micros >= SLOW_MICROS {
        tracing::info!(
            target: "ruffle_aqw_perf",
            "outside the frames: one of the {} took {:.1} ms",
            NAMES[kind as usize],
            micros as f64 / 1000.0
        );
    }
    out
}

/// The perf window's line (`None` when nothing was handled), and a new window.
pub fn take_line() -> Option<String> {
    let mut parts = Vec::new();
    for (slot, name) in SLOTS.iter().zip(NAMES) {
        let count = slot.count.swap(0, Ordering::Relaxed);
        let micros = slot.micros.swap(0, Ordering::Relaxed);
        let longest = slot.longest.swap(0, Ordering::Relaxed);
        if count > 0 {
            parts.push(format!(
                "{name} {count} ({:.1} ms in all, longest {:.1} ms)",
                micros as f64 / 1000.0,
                longest as f64 / 1000.0
            ));
        }
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

// The five-second averages miss ticks which only dispatch events or timers.
// Measure from one game tick start to the next, never charging a slow tick
// to the interval which ended just before it started. No per-event allocation.
use std::time::Duration;

#[derive(Default)]
struct Segment {
    total: Duration,
    peak: Duration,
}

impl Segment {
    fn add(&mut self, cost: Duration) {
        self.total += cost;
        self.peak = self.peak.max(cost);
    }
}

#[derive(Default)]
pub struct GapTrace {
    since: Option<Instant>,
    sleeping: Option<Instant>,
    wake: Segment,
    events: Segment,
    tasks: Segment,
    tick: Segment,
    between: Segment,
    draws: Segment,
    maintenance: Segment,
    waits_ms: f64,
    follow: Option<(f64, f64)>,
}

fn ms(cost: Duration) -> f64 {
    cost.as_secs_f64() * 1000.0
}

impl GapTrace {
    pub fn configured() -> Option<Self> {
        // The private diagnostics launcher already enables shape timing.
        (std::env::var_os("RUFFLE_TRACE_GAPS").is_some()
            || std::env::var_os("RUFFLE_TRACE_SHAPES").is_some())
        .then(Self::default)
    }

    pub fn sleep(&mut self, now: Instant) {
        self.sleeping = Some(now);
    }

    pub fn wake(&mut self, now: Instant) {
        if let Some(started) = self.sleeping.take() {
            self.wake.add(now.saturating_duration_since(started));
        }
    }

    pub fn event(&mut self, elapsed: Duration, task: bool) {
        if task {
            self.tasks.add(elapsed);
        } else {
            self.events.add(elapsed);
        }
    }

    pub fn maintenance(&mut self, elapsed: Duration) {
        self.maintenance.add(elapsed);
    }

    pub fn draw(&mut self, elapsed: Duration, waited_ms: f64) {
        self.draws.add(elapsed);
        self.waits_ms += waited_ms;
        if let Some((cost, wait)) = self.follow.take() {
            tracing::info!(
                target: "ruffle_aqw_perf",
                "slow picture pair (ms): first {cost:.2} (wait {wait:.2}), next {:.2} (wait {waited_ms:.2})",
                ms(elapsed)
            );
        } else if elapsed >= Duration::from_millis(16) {
            self.follow = Some((ms(elapsed), waited_ms));
        }
    }

    fn measured(&self) -> Duration {
        self.tick.total
            + self.between.total
            + self.draws.total
            + self.events.total
            + self.tasks.total
            + self.wake.total
            + self.maintenance.total
    }

    pub fn tick(&mut self, now: Instant, elapsed: Duration, advanced: bool) {
        if !advanced {
            self.between.add(elapsed);
            return;
        }
        if let Some(start) = self.since {
            let gap = now.saturating_duration_since(start);
            if gap >= Duration::from_millis(50) {
                let other = gap.saturating_sub(self.measured());
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "tick gap {:.2}ms, previous tick {:.2}, total/max (ms): between {:.2}/{:.2}, pictures {:.2}/{:.2} (wait {:.2}), events {:.2}/{:.2}, tasks {:.2}/{:.2}, loop wait {:.2}/{:.2}, reporting {:.2}, other {:.2}",
                    ms(gap), ms(self.tick.total), ms(self.between.total), ms(self.between.peak),
                    ms(self.draws.total), ms(self.draws.peak), self.waits_ms,
                    ms(self.events.total), ms(self.events.peak), ms(self.tasks.total),
                    ms(self.tasks.peak), ms(self.wake.total), ms(self.wake.peak),
                    ms(self.maintenance.total), ms(other)
                );
            }
        }
        *self = Self {
            since: Some(now),
            follow: self.follow,
            ..Default::default()
        };
        self.tick.add(elapsed);
    }
}

#[test]
fn gap_costs_follow_the_tick_that_started_them() {
    let mut t = GapTrace::default();
    let at = Instant::now();
    let d = Duration::from_millis;
    t.tick(at, d(3), true);
    t.sleep(at + d(3));
    t.wake(at + d(8));
    t.wake(at + d(10));
    t.event(d(4), false);
    t.event(d(7), true);
    t.tick(at + d(20), d(24), false);
    t.draw(d(18), 13.0);
    t.maintenance(d(2));
    assert_eq!(t.measured(), d(63));
    assert_eq!(t.between.peak, d(24));
    t.tick(at + d(85), d(1), true);
    assert_eq!(t.measured(), d(1));
    assert!(t.follow.is_some());
    t.draw(d(2), 1.0);
    assert!(t.follow.is_none());
    assert_eq!(t.measured(), d(3));
}
