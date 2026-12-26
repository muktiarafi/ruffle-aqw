//! AQW build: whether blends are drawn in piles (see `super::piles`), on this PC and in this
//! room.
//!
//! A pile saves passes and pays with a longer shader. On an RTX card that nearly doubles the
//! picture rate of a room full of stacked overlays; on a small Radeon in a processor the same
//! room gets a fifth slower, and another room quicker. No rule about names or sizes of cards
//! knows that beforehand, so both ways are timed now and then: a few pictures the way they are
//! drawn anyway, a few the other way. The other way takes over when it was quicker twice in a
//! row. A trial is a few dozen pictures, and as long as nothing changes they get rarer and rarer.
//!
//! What counts is how long it is from picture to picture. Where that is the same both ways (the
//! monitor sets the pace, or the game's own work does), the way with more to spare wins: whatever
//! is busier with a picture, the card or the processor recording it, is less busy.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Pictures timed each way in a trial.
const TIMED: usize = 12;
/// Pictures drawn the other way before they are timed (its layers have to get into the cache).
const SETTLE: usize = 6;
/// The first pause between trials, and the longest.
const FIRST_PAUSE: Duration = Duration::from_secs(4);
const LONGEST_PAUSE: Duration = Duration::from_secs(60);
/// The pause before a trial that has to confirm the last one.
const CONFIRM_PAUSE: Duration = Duration::from_millis(500);
/// The other way must take less than this part of the time to take over.
const QUICKER: f64 = 0.97;

/// What a picture takes, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cost {
    /// From this one to the next.
    period: f64,
    /// The card's work.
    card: f64,
    /// Recording it.
    recorded: f64,
}

impl Cost {
    fn quicker_than(&self, other: &Self) -> bool {
        if self.period < other.period * QUICKER {
            return true;
        }
        self.period * QUICKER <= other.period
            && self.card.max(self.recorded) < other.card.max(other.recorded) * QUICKER
    }
}
/// With fewer blends that read their backdrop, there are no piles.
pub(crate) const FEWEST_READERS: usize = 3;

/// How the next picture is drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Picture {
    piles: bool,
    /// Its number among the timed pictures of the trial.
    timed: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Until the next trial.
    Pause,
    /// The next picture's number in the trial.
    Trial(usize),
    /// All pictures are drawn, the card's times aren't here yet.
    Reading,
}

/// When to try what, and what to make of it.
#[derive(Debug)]
struct Rule {
    piles: bool,
    phase: Phase,
    next: Instant,
    pause: Duration,
    /// The last trial said that the other way is quicker.
    doubt: bool,
    /// When the last trial ended, and how many blends that read there were in it.
    last: Option<(Instant, usize)>,
}

impl Rule {
    fn new(piles: bool, now: Instant) -> Self {
        Self {
            piles,
            phase: Phase::Pause,
            next: now + FIRST_PAUSE / 4,
            pause: FIRST_PAUSE,
            doubt: false,
            last: None,
        }
    }

    /// `readers`: the blends of the last picture that read their backdrop.
    fn picture(&mut self, readers: usize, now: Instant) -> Picture {
        if self.phase == Phase::Pause && readers >= FEWEST_READERS {
            // (Another room.)
            let other = self.last.is_some_and(|(at, before)| {
                now >= at + FIRST_PAUSE && (readers > 2 * before || 2 * readers < before)
            });
            if now >= self.next || other {
                self.phase = Phase::Trial(0);
                self.last = Some((now, readers));
            }
        }
        let Phase::Trial(number) = self.phase else {
            return Picture {
                piles: self.piles,
                timed: None,
            };
        };
        self.phase = match number + 1 {
            n if n == 2 * TIMED + SETTLE => Phase::Reading,
            n => Phase::Trial(n),
        };
        if number < TIMED {
            Picture {
                piles: self.piles,
                timed: Some(number),
            }
        } else {
            Picture {
                piles: !self.piles,
                timed: (number >= TIMED + SETTLE).then(|| number - SETTLE),
            }
        }
    }

    /// What a trial's pictures took: the way they are drawn, and the other way. Whether the way
    /// changes.
    fn result(&mut self, this: Cost, other: Cost, now: Instant) -> bool {
        self.phase = Phase::Pause;
        let quicker = other.quicker_than(&this);
        let change = quicker && self.doubt;
        self.doubt = quicker && !change;
        self.pause = if quicker {
            FIRST_PAUSE
        } else {
            (self.pause * 2).min(LONGEST_PAUSE)
        };
        self.next = now
            + if self.doubt {
                CONFIRM_PAUSE
            } else {
                self.pause
            };
        if let Some((at, _)) = &mut self.last {
            *at = now;
        }
        self.piles ^= change;
        change
    }
}

/// The card's own clock, before and after each timed picture.
struct Clock {
    times: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Nanoseconds a tick.
    period: f64,
    state: Arc<AtomicU8>,
}

/// `Clock::state`.
const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;
const FAILED: u8 = 3;

impl Clock {
    const TIMES: u32 = 4 * TIMED as u32;
    const BYTES: u64 = Self::TIMES as u64 * wgpu::QUERY_SIZE as u64;

    /// `None`: this card can't say.
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let needed =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let period = f64::from(queue.get_timestamp_period());
        if !device.features().contains(needed) || period <= 0.0 {
            return None;
        }
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: create_debug_label!("Times of a pile trial").as_deref(),
                size: Self::BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            times: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: create_debug_label!("Times of a pile trial").as_deref(),
                ty: wgpu::QueryType::Timestamp,
                count: Self::TIMES,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            period,
            state: Arc::new(AtomicU8::new(IDLE)),
        })
    }

    /// Asks for the times once the pictures were submitted.
    fn ask(&self) {
        self.state.store(MAPPING, Ordering::Release);
        let state = self.state.clone();
        self.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                state.store(
                    if result.is_ok() { MAPPED } else { FAILED },
                    Ordering::Release,
                );
            });
    }

    /// What each timed picture took, in milliseconds.
    fn take(&self) -> Option<[f64; 2 * TIMED]> {
        let ticks: Vec<u64> = {
            let view = self.read.slice(..).get_mapped_range().ok()?;
            bytemuck::pod_collect_to_vec(&view)
        };
        self.read.unmap();
        self.state.store(IDLE, Ordering::Release);
        let mut took = [0.0; 2 * TIMED];
        for (took, pair) in took.iter_mut().zip(ticks.chunks_exact(2)) {
            // (A clock that jumped, or never ran.)
            *took = pair[1].checked_sub(pair[0]).filter(|&t| t != 0)? as f64 * self.period / 1e6;
        }
        Some(took)
    }
}

fn middle(times: &[f64]) -> f64 {
    let mut times = times.to_vec();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// See the module's description. One for each stage.
pub(crate) struct Choice {
    rule: Rule,
    clock: Option<Clock>,
    /// The card has no clock, or it doesn't work: the first guess stays.
    no_clock: bool,
    /// What the processor needed to record each timed picture, and how long it was until the
    /// next, in milliseconds.
    recorded: [f64; 2 * TIMED],
    periods: [f64; 2 * TIMED],
    /// The last picture, if it was a timed one: its number.
    before: Option<usize>,
    /// Pictures since the last timed one.
    since: usize,
    now: Picture,
    started: Instant,
}

impl Choice {
    /// The first guess: a card with memory of its own likes piles.
    pub fn new(integrated: bool) -> Self {
        let now = Instant::now();
        Self {
            rule: Rule::new(!integrated, now),
            clock: None,
            no_clock: false,
            recorded: [0.0; 2 * TIMED],
            periods: [0.0; 2 * TIMED],
            before: None,
            since: 0,
            now: Picture::default(),
            started: now,
        }
    }

    /// Before a picture is drawn: whether in piles. `readers`: the last one's blends that read
    /// their backdrop.
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        readers: usize,
    ) -> bool {
        match super::piles::wanted() {
            super::piles::Wanted::Never => return false,
            super::piles::Wanted::Always => return true,
            super::piles::Wanted::IfQuicker => {}
        }
        if self.no_clock {
            return self.rule.piles;
        }
        if let Some(before) = self.before.take() {
            self.periods[before] = self.started.elapsed().as_secs_f64() * 1000.0;
        }
        if self.rule.phase == Phase::Reading {
            self.read();
        }
        self.now = self.rule.picture(readers, Instant::now());
        if let Some(number) = self.now.timed {
            if self.clock.is_none() {
                self.clock = Clock::new(device, queue);
            }
            let Some(clock) = &self.clock else {
                self.give_up("this card doesn't tell the time");
                return self.rule.piles;
            };
            encoder.write_timestamp(&clock.times, 2 * number as u32);
            self.before = Some(number);
        }
        self.started = Instant::now();
        self.now.piles
    }

    /// After it is recorded, before it is submitted.
    pub fn end(&mut self, descriptors: &crate::Descriptors, encoder: &mut wgpu::CommandEncoder) {
        self.since += 1;
        let (Some(number), Some(clock)) = (self.now.timed.take(), &self.clock) else {
            return;
        };
        self.since = 0;
        self.recorded[number] = self.started.elapsed().as_secs_f64() * 1000.0;
        encoder.write_timestamp(&clock.times, 2 * number as u32 + 1);
        if number + 1 == 2 * TIMED {
            // (By itself: an encoder with this in it can't be put together, see `merge` in the
            // patched wgpu-core.)
            crate::segments::cut_now(descriptors, encoder);
            encoder.resolve_query_set(&clock.times, 0..Clock::TIMES, &clock.resolved, 0);
            encoder.copy_buffer_to_buffer(&clock.resolved, 0, &clock.read, 0, Clock::BYTES);
            crate::segments::cut_now(descriptors, encoder);
        }
    }

    fn give_up(&mut self, why: &str) {
        self.no_clock = true;
        self.clock = None;
        tracing::info!(
            target: "ruffle_aqw_perf",
            "blends in piles: {} ({why})",
            if self.rule.piles { "yes" } else { "no" },
        );
    }

    fn read(&mut self) {
        let Some(clock) = &self.clock else {
            return;
        };
        match clock.state.load(Ordering::Acquire) {
            // (A picture may be submitted from another thread, while the next one is recorded:
            // by the one after that it is, see `ActiveFrame::submit_for_target`.)
            IDLE if self.since >= 3 => clock.ask(),
            MAPPED => {
                let Some(took) = clock.take() else {
                    return self.give_up("this card's clock doesn't work");
                };
                let cost = |pictures: std::ops::Range<usize>| Cost {
                    period: middle(&self.periods[pictures.clone()]),
                    card: middle(&took[pictures.clone()]),
                    recorded: middle(&self.recorded[pictures]),
                };
                let (this, other) = (cost(0..TIMED), cost(TIMED..2 * TIMED));
                let was = self.rule.piles;
                let change = self.rule.result(this, other, Instant::now());
                let ms = |cost: Cost| {
                    let Cost {
                        period,
                        card,
                        recorded,
                    } = cost;
                    format!(
                        "a picture every {period:.2} ms, card {card:.2}, recording {recorded:.2}"
                    )
                };
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "blends in piles: {}{} ({}; {}: {}; {} blends)",
                    if self.rule.piles { "yes" } else { "no" },
                    if change { " from now on" } else { "" },
                    ms(this),
                    if was { "one by one" } else { "in piles" },
                    ms(other),
                    self.rule.last.map_or(0, |(_, readers)| readers),
                );
            }
            FAILED => self.give_up("this card's times can't be read"),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the card sets the pace.
    fn cost(card: f64) -> Cost {
        Cost {
            period: card,
            card,
            recorded: 1.0,
        }
    }

    #[test]
    fn the_period_counts_and_then_the_busier_part() {
        let of = |period, card, recorded| Cost {
            period,
            card,
            recorded,
        };
        // 60 players: the processor is the limit.
        assert!(!of(3.35, 1.29, 2.69).quicker_than(&of(3.15, 2.41, 1.84)));
        assert!(of(3.15, 2.41, 1.84).quicker_than(&of(3.35, 1.29, 2.69)));
        // The same with a monitor that sets the pace.
        assert!(!of(6.94, 1.29, 2.69).quicker_than(&of(6.94, 2.41, 1.84)));
        assert!(of(6.94, 2.41, 1.84).quicker_than(&of(6.95, 1.29, 2.69)));
        // Stacked overlays: the card is.
        assert!(of(1.70, 1.40, 1.55).quicker_than(&of(3.30, 3.01, 1.77)));
        assert!(of(6.94, 1.40, 1.55).quicker_than(&of(6.94, 3.01, 1.77)));
        // All the same.
        assert!(!of(5.0, 1.0, 1.0).quicker_than(&of(5.0, 1.0, 1.0)));
    }

    /// Draws pictures of `readers` blends for `seconds`, 100 a second, at a cost of `one` or
    /// `piled` milliseconds. Returns how many were drawn in piles.
    fn play(
        rule: &mut Rule,
        now: &mut Instant,
        seconds: f64,
        readers: usize,
        one: f64,
        piled: f64,
    ) -> usize {
        let mut times = [0.0; 2 * TIMED];
        let mut count = 0;
        for _ in 0..(seconds * 100.0) as usize {
            *now += Duration::from_millis(10);
            if rule.phase == Phase::Reading {
                rule.result(
                    cost(middle(&times[..TIMED])),
                    cost(middle(&times[TIMED..])),
                    *now,
                );
            }
            let picture = rule.picture(readers, *now);
            count += usize::from(picture.piles);
            if let Some(number) = picture.timed {
                times[number] = if picture.piles { piled } else { one };
            }
        }
        count
    }

    #[test]
    fn the_quicker_way_takes_over_and_stays() {
        for guess in [false, true] {
            let mut now = Instant::now();
            let mut rule = Rule::new(guess, now);
            play(&mut rule, &mut now, 3.0, 40, 5.0, 3.0);
            assert!(rule.piles, "after a second and two trials");
            let piles = play(&mut rule, &mut now, 100.0, 40, 5.0, 3.0);
            assert!(piles >= 9900, "{piles} of 10000 pictures in piles");
            // Another room, where it is the other way round.
            play(&mut rule, &mut now, 3.0, 400, 3.0, 5.0);
            assert!(!rule.piles, "a room with other blends is tried at once");
        }
    }

    #[test]
    fn a_tie_changes_nothing() {
        for guess in [false, true] {
            let mut now = Instant::now();
            let mut rule = Rule::new(guess, now);
            for _ in 0..30 {
                play(&mut rule, &mut now, 10.0, 40, 3.0, 2.95);
                assert_eq!(rule.piles, guess);
            }
            assert_eq!(rule.pause, LONGEST_PAUSE);
        }
    }

    #[test]
    fn one_odd_trial_changes_nothing() {
        let mut now = Instant::now();
        let mut rule = Rule::new(true, now);
        assert!(
            !rule.result(cost(5.0), cost(3.0), now),
            "once may be chance"
        );
        now += CONFIRM_PAUSE;
        assert!(
            rule.picture(40, now).timed.is_some(),
            "so it is tried again soon"
        );
        assert!(!rule.result(cost(3.0), cost(5.0), now));
        assert!(
            !rule.result(cost(5.0), cost(3.0), now),
            "twice, but not in a row"
        );
        assert!(rule.result(cost(5.0), cost(3.0), now));
        assert!(!rule.piles);
    }

    #[test]
    fn without_blends_nothing_is_tried() {
        let mut now = Instant::now();
        let mut rule = Rule::new(true, now);
        let piles = play(&mut rule, &mut now, 100.0, FEWEST_READERS - 1, 5.0, 3.0);
        assert_eq!((piles, rule.last), (10000, None));
    }

    #[test]
    fn a_trial_times_both_ways_alike() {
        let mut rule = Rule::new(true, Instant::now());
        let now = Instant::now() + LONGEST_PAUSE;
        let drawn: Vec<Picture> =
            std::iter::from_fn(|| (rule.phase != Phase::Reading).then(|| rule.picture(40, now)))
                .collect();
        let timed: Vec<(usize, bool)> = drawn
            .iter()
            .filter_map(|p| Some((p.timed?, p.piles)))
            .collect();
        assert_eq!(
            timed,
            (0..2 * TIMED).map(|n| (n, n < TIMED)).collect::<Vec<_>>()
        );
        assert_eq!(drawn.len(), 2 * TIMED + SETTLE);
        assert!(rule.picture(40, now).piles, "and then on as before");
    }
}
