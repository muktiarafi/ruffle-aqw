//! AQW build (Mugetsu): frame interpolation, an option that is off by default.
//!
//! AQW runs its scripts and timelines at 24-30 frames a second. With interpolation on, the
//! window is redrawn at the monitor's refresh rate, and each redraw places every object between
//! where it was on the previous SWF frame and where it is now, by how much of the time between
//! the two frames has passed. Only drawing uses the blended transforms: scripts, hit tests and
//! everything else only ever see the real frames. The price is that each frame shows up to one
//! frame later than without interpolation.
//!
//! Objects that appeared, were swapped for another, flipped, turned or jumped far since the
//! previous frame are drawn where they are (see `blend_matrix`). A list or a page that is
//! scrolled is drawn moving a good deal further than anything else (see `SCROLL_PX`; for those
//! scrolled by their `scrollRect` see `scroll_window`). What is dragged with the mouse is drawn
//! at the mouse (see `Follow`).

use super::scroll_window;
use crate::prelude::*;
use ruffle_render::filters::Filter;
use ruffle_render::transform::Transform;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use swf::{ColorTransform, Fixed8, Fixed16};
use web_time::Instant;

/// Moves longer than this (in the parent's pixels) within one frame are jumps, not motion.
const JUMP_PX: f64 = 100.0;

/// A scrolled list or page moves this far within one frame and is still drawn moving, further
/// than anything else (`JUMP_PX`). In a long list a pixel of the scroll bar is 30 to 45 pixels
/// of the list, and each notch of the wheel moves the bar by several: dragged, or scrolled
/// quickly, every frame's move was a jump. Beyond this (about the height of the stage) little
/// of what was seen is left, and the list may as well have been set back to its start.
pub(super) const SCROLL_PX: f64 = 600.0;

/// Moves of a list shorter than this don't ask for more of it to be drawn (see `widen`).
pub const SHORT_SCROLL_PX: f64 = 20.0;

/// Turns sharper than this within one frame (radians) are drawn as they are.
const MAX_TURN: f32 = 2.1;

static ENABLED: AtomicBool = AtomicBool::new(false);

// Turu: single TLS slot to stay within Android Bionic's 128 pthread_key_t limit.
struct InterpTls {
    /// SWF frames run so far (see `new_frame`).
    frame: Cell<u64>,
    /// When the current SWF frame finished running (its picture became ready).
    frame_finished: Cell<Option<Instant>>,
    /// While the screen is drawn with interpolation: how far it is from the previous SWF frame
    /// (0) to the current one (1).
    blend: Cell<Option<f32>>,
    /// How far from its place what is walked right now is drawn at the most, on the stage, as
    /// it's in a list being scrolled (see `widen`).
    shift: Cell<(Twips, Twips)>,
    follow: Cell<Follow>,
    /// The length of a SWF frame in ms, as last given to `begin_render` (0: not yet).
    frame_ms: Cell<f64>,
    test_amount: Cell<Option<f32>>,
    test_clock: Cell<Option<u32>>,
    dry_depth: Cell<u32>,
    /// The dry walk's trackers and rhythms, by their address.
    dry_states: std::cell::RefCell<std::collections::HashMap<usize, Option<Box<State>>>>,
    dry_beats: std::cell::RefCell<std::collections::HashMap<usize, Option<Beat>>>,
    /// How many looks were drawn in between two frames so far (see `note_blend`).
    blends: Cell<u64>,
}

impl Default for InterpTls {
    fn default() -> Self {
        Self {
            frame: Cell::new(1),
            frame_finished: Cell::new(None),
            blend: Cell::new(None),
            shift: Cell::new((Twips::ZERO, Twips::ZERO)),
            follow: Cell::new(Follow {
                them: [(0, None); FOLLOWERS],
                frame: 0,
            }),
            frame_ms: Cell::new(0.0),
            test_amount: Cell::new(None),
            test_clock: Cell::new(None),
            dry_depth: Cell::new(0),
            dry_states: std::cell::RefCell::new(std::collections::HashMap::new()),
            dry_beats: std::cell::RefCell::new(std::collections::HashMap::new()),
            blends: Cell::new(0),
        }
    }
}

thread_local! {
    static TLS: InterpTls = InterpTls::default();
}

/// What is dragged with the mouse (`startDrag`: AQW's windows; or moved by a script of its own
/// as the mouse goes: see `avm2::hand_drags`).
///
/// The scripts hear of the mouse once a frame, and move what is dragged then. Drawn on its way
/// there like anything else, a window was one to two frames behind the mouse. So it's drawn
/// where the mouse has taken it by the time of the picture (`Player::set_drawn_pointer`); the
/// scripts only ever see where it was at the last frame. In the frame it's let go of, and in the
/// next, it's drawn where it is: on its way there it would go back first.
#[derive(Clone, Copy)]
struct Follow {
    /// Its tracker's address (0: none) and where it's drawn while it's dragged; and the same of
    /// what goes with it. (`None`: drawn where it is, not on its way there: it's in something
    /// that follows the mouse, or it was let go of.)
    them: [(usize, Option<(Twips, Twips)>); FOLLOWERS],
    /// The last frame it was dragged in.
    frame: u64,
}

/// How many objects may be dragged together at the most.
pub(crate) const FOLLOWERS: usize = 3;

/// Something that is dragged, and where it's to be drawn (see `Follow::them`).
pub(crate) type Dragged<'a> = (&'a Tracker, Option<(Twips, Twips)>);

/// How far from where it was at the last frame what is dragged may be drawn: something of it
/// this far off the stage is drawn too (see `cull_bounds`).
const FOLLOW_PX: f64 = 300.0;

/// `RUFFLE_NO_LIVE_DRAG`: what is dragged is drawn like anything else (for comparisons).
fn live_drag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_LIVE_DRAG").is_none())
}

/// Before a picture is drawn with interpolation: what is dragged, and where it's to be drawn
/// (see `Follow`). Returns whether that has just begun (for any of it).
pub(crate) fn follow(dragged: &[Dragged<'_>]) -> bool {
    TLS.with(|tls| {
        let before = tls.follow.get();
        if dragged.is_empty() || !live_drag() {
            tls.follow.set(Follow {
                them: before.them.map(|(tracker, _)| (tracker, None)),
                ..before
            });
            return false;
        }
        let mut them = [(0, None); FOLLOWERS];
        for (to, &(tracker, at)) in them.iter_mut().zip(dragged) {
            *to = (tracker as *const Tracker as usize, at);
        }
        tls.follow.set(Follow {
            them,
            frame: tls.frame.get(),
        });
        let what = |them: [(usize, Option<_>); FOLLOWERS]| them.map(|(it, at)| (it, at.is_some()));
        what(before.them) != what(them)
    })
}

/// What is dragged is walked from now on.
pub(crate) fn widen_dragged() -> Shifted {
    let before = TLS.with(|tls| {
        let before = tls.shift.get();
        let far = Twips::from_pixels(FOLLOW_PX);
        tls.shift.set((before.0 + far, before.1 + far));
        before
    });
    Shifted(before)
}

/// `RUFFLE_NO_SCROLL_BLENDS`: lists scrolled far jump, as they did, and so do windows (see
/// `scroll_window`) (for comparisons).
pub(super) fn scroll_blends() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_SCROLL_BLENDS").is_none())
}

/// How often something was drawn differently from any other object because it's scrolled: a
/// list on its way (each picture), a window scrolled, something put into a window again.
static SCROLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note_scroll() {
    SCROLLS.fetch_add(1, Ordering::Relaxed);
}

/// See `note_scroll` (for the sweeps: where it's 0, scrolling changed nothing).
#[doc(hidden)]
pub fn scrolls() -> u64 {
    SCROLLS.load(Ordering::Relaxed)
}

/// While it lives, what is walked is drawn up to so far from its place (see `widen`).
pub struct Shifted((Twips, Twips));

impl Drop for Shifted {
    fn drop(&mut self) {
        TLS.with(|tls| tls.shift.set(self.0));
    }
}

/// The contents of a list that is scrolled by `(x, y)` in this frame, seen in `outer`'s
/// coordinates (its parent's, on the stage), are walked from now on. What is off the stage
/// isn't drawn, but it's asked for the place an object has in the end: while the list is on
/// its way, rows that have left the stage by then, or were never on it in either frame, are
/// seen. So what is that near to the stage is drawn too (see `cull_bounds`).
pub fn widen(outer: impl FnOnce() -> Matrix, (x, y): (Twips, Twips)) -> Option<Shifted> {
    if x.to_pixels().abs().max(y.to_pixels().abs()) < SHORT_SCROLL_PX {
        return None;
    }
    let outer = outer();
    let far = |a: f32, b: f32| {
        Twips::new((a * x.get() as f32).abs() as i32 + (b * y.get() as f32).abs() as i32)
    };
    note_scroll();
    let before = TLS.with(|tls| {
        let before = tls.shift.get();
        tls.shift.set((
            before.0 + far(outer.a, outer.c),
            before.1 + far(outer.b, outer.d),
        ));
        before
    });
    Some(Shifted(before))
}

/// Where an object has to be for something of it to be seen: on the stage (`view`), or, in a
/// list being scrolled, near it.
pub fn cull_bounds(view: Rectangle<Twips>) -> Rectangle<Twips> {
    let (x, y) = TLS.with(|tls| tls.shift.get());
    if (x, y) == (Twips::ZERO, Twips::ZERO) || !view.is_valid() {
        return view;
    }
    Rectangle {
        x_min: view.x_min - x,
        x_max: view.x_max + x,
        y_min: view.y_min - y,
        y_max: view.y_max + y,
    }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Called when a SWF frame starts running.
pub fn new_frame() {
    TLS.with(|tls| tls.frame.set(tls.frame.get() + 1));
}

/// Called when a SWF frame finished running. Blending is timed from here, so how long the
/// frame's scripts took doesn't make the motion skip ahead.
pub fn frame_finished() {
    TLS.with(|tls| tls.frame_finished.set(Some(Instant::now())));
}

/// The number of the current SWF frame.
pub fn frame() -> u64 {
    TLS.with(|tls| tls.frame.get())
}

/// Called before the screen is drawn; `frame_ms` is the length of a SWF frame.
pub fn begin_render(frame_ms: f64) {
    TLS.with(|tls| {
        tls.frame_ms.set(frame_ms);
        let blend = if enabled() && frame_ms > 0.0 {
            tls.frame_finished
                .get()
                .map(|started| {
                    (started.elapsed().as_secs_f64() * 1000.0 / frame_ms).clamp(0.0, 1.0) as f32
                })
                // (`RUFFLE_TEST_INTERP_AMOUNT=0.5`, testing: every picture is drawn that far
                // between two frames, so two runs' in-between pictures can be compared.)
                .map(|amount| test_amount().unwrap_or(amount))
        } else {
            None
        };
        tls.blend.set(blend);
    });
}

/// Testing: the next pictures are drawn this far between two frames, so that a benchmark's
/// runs all draw the same pictures (exporter's `crowdbench`).
#[doc(hidden)]
pub fn set_test_amount(amount: f64) {
    TLS.with(|tls| tls.test_amount.set(Some(amount.clamp(0.0, 1.0) as f32)));
}

/// Testing: what `getTimer` says (in ms), so that scripts that read it do the same in every run.
#[doc(hidden)]
pub fn set_test_clock(ms: u32) {
    TLS.with(|tls| tls.test_clock.set(Some(ms)));
}

pub(crate) fn test_clock() -> Option<u32> {
    TLS.with(|tls| tls.test_clock.get())
}

fn test_amount() -> Option<f32> {
    if let Some(amount) = TLS.with(|tls| tls.test_amount.get()) {
        return Some(amount);
    }
    static AMOUNT: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *AMOUNT.get_or_init(|| {
        std::env::var("RUFFLE_TEST_INTERP_AMOUNT")
            .ok()
            .and_then(|amount| amount.parse::<f32>().ok())
            .filter(|amount| (0.0..=1.0).contains(amount))
    })
}

/// The unit tests of `scroll_window`: the picture being drawn is that one. `None`: none is.
#[cfg(test)]
pub(super) fn test_moment(frame: u64, amount: Option<f32>) {
    TLS.with(|tls| {
        tls.frame.set(frame);
        tls.blend.set(amount);
    });
}

/// Called after the screen was drawn (other drawing, such as `BitmapData.draw`, is never blended).
pub fn end_render() {
    TLS.with(|tls| tls.blend.set(None));
}

/// Whether the screen is being drawn with interpolation right now.
pub fn active() -> bool {
    TLS.with(|tls| tls.blend.get().is_some())
}

/// While the screen is drawn with interpolation: how far it is from the previous SWF frame (0)
/// to the current one (1).
pub fn amount() -> Option<f32> {
    TLS.with(|tls| tls.blend.get())
}

/// The transform an object is drawn with `t` of the way from how it looked on the previous
/// frame (`from`) to its real `transform` (changed into it).
pub fn blend_look(from: (Matrix, ColorTransform), transform: &mut Transform, t: f32) {
    transform.matrix = blend_matrix(&from.0, &transform.matrix, t);
    transform.color_transform = blend_color(&from.1, &transform.color_transform, t);
}

/// What an object looked like: its transform, and its ratio (how far a shape tween is).
type Look = (Matrix, ColorTransform, u16);

#[derive(Clone)]
struct State {
    /// The SWF frame this object was last drawn in, and how it looked then.
    frame: u64,
    seen: Look,
    /// How it looked at the end of the frame before `frame`, if it was drawn then.
    previous: Option<Look>,
    /// The same for its filters (glows, shadows, ...), kept only for objects that have some.
    /// These snapshots never contain scaled or blended values. Two consecutive
    /// identical lists can share the same immutable allocation.
    seen_filters: Option<Rc<[Filter]>>,
    previous_filters: Option<Rc<[Filter]>>,
    /// For a shape tween that isn't moved on every frame (see `Tracker::ratio`): the ratio it
    /// was drawn at when its ratio last changed, and the frame that was in (0: it hasn't
    /// changed since it came on screen).
    ratio_from: u16,
    ratio_changed: u64,
    /// Over how many frames that change is drawn (1: within its own frame, as usual), and how
    /// many frames lay between the last two changes (0: not known, or it turned round then).
    ratio_span: u8,
    ratio_gap: u8,
    /// `previous` is where a list could have been scrolled from (`long_scroll`), but it isn't
    /// one: it jumped.
    jumped: bool,
    /// It was taken off its parent since it was last drawn (see `Tracker::take_removed`).
    removed: bool,
}

/// A tween moved on by a script every few frames, up to this long apart, is drawn moving
/// through the whole interval; one moved on less often jumps, as it's meant to. (AQW's aura
/// timers move on in the first frame that comes 100 ms or more after the last time: every 3
/// or 4 frames at 30 fps, whichever way the milliseconds fall.)
const MAX_HELD_MS: f64 = 140.0;

/// `MAX_HELD_MS` in SWF frames: 4 at 30 fps, 3 at 24.
fn max_held_frames() -> u8 {
    let frame_ms = TLS.with(|tls| tls.frame_ms.get());
    if frame_ms > 0.0 {
        (MAX_HELD_MS / frame_ms).round().clamp(2.0, 60.0) as u8
    } else {
        4
    }
}

/// What's known about how the instances of one shape tween are moved on: kept with the tween
/// (`MorphShapeShared`), so an instance that has just come on screen, or moves for the first
/// time, can fall in with the others (see `State::join`). AQW's aura timers are four clips of
/// one tween, a quarter turn each: every quarter a new instance takes over, and learning the
/// rhythm again by itself took it three moves, drawn in jumps.
#[derive(Default)]
pub struct Rhythm(Cell<Option<Beat>>);

/// An instance moved on in `frame`, drawn over `span` frames (the longest, if several did).
#[derive(Clone, Copy)]
struct Beat {
    frame: u64,
    span: u8,
}

/// A new instance of a tween whose others have a rhythm is drawn from the tween's start if
/// it's no further from it than this (an eighth of the tween; see `State::join`).
const NEAR_START: u16 = 8192;

impl State {
    fn previous_at(&self, frame: u64) -> Option<Look> {
        if self.frame == frame {
            self.previous
        } else if self.frame + 1 == frame {
            Some(self.seen)
        } else {
            None
        }
    }

    /// Called at the object's first draw in `frame`, before `seen` is replaced, with the ratio
    /// it has now: notes when a tween moved on and how regularly it does.
    fn note_ratio(&mut self, frame: u64, ratio: u16) {
        if self.frame + 1 != frame {
            // Not drawn in the frame before: nothing is known about its rhythm.
            self.ratio_span = 1;
            self.ratio_gap = 0;
            self.ratio_changed = 0;
            return;
        }
        if ratio == self.seen.2 {
            return;
        }
        // Where it was drawn when the last frame ended: the next move starts from there.
        let from = self.held_at(frame - 1, 1.0).unwrap_or(self.seen.2);
        let gap = match self.ratio_changed {
            0 => 255,
            changed => frame.saturating_sub(changed).min(255) as u8,
        };
        let max = max_held_frames();
        let regular = |gap: u8| (2..=max).contains(&gap);
        // Going back the way it came (a timer started over, say) is a jump, not its rhythm.
        let way = |from: u16, to: u16| (i32::from(to) - i32::from(from)).signum();
        let turned = way(self.seen.2, ratio) * way(self.ratio_from, self.seen.2) < 0;
        self.ratio_span = if turned || gap < 2 || !by_distance() {
            1
        } else if self.ratio_span > 1 && gap <= max.saturating_mul(2) {
            // Its rhythm goes on, a beat it sat out included (a slow timer has nowhere new to
            // go on some beats). Drawn over the longest interval it has had: drawn over the
            // last one, it stood still for a frame whenever the next move came a frame later,
            // and on an uneven rhythm (3 or 4 frames) that was every few moves. This way it
            // starts each move from where it has got to, so it's always under way, and one
            // that moves on evenly in time is drawn at an even speed.
            if gap <= max {
                self.ratio_span.max(gap)
            } else {
                self.ratio_span
            }
        } else if regular(gap) && regular(self.ratio_gap) {
            // A rhythm: two intervals in a row of a few frames each.
            gap.max(self.ratio_gap)
        } else {
            1
        };
        self.ratio_from = from;
        self.ratio_gap = if turned { 0 } else { gap };
        self.ratio_changed = frame;
    }

    /// Called for a shape tween each time it's drawn in `frame` (after `note_ratio`), with
    /// what's known of how its other instances are moved on; `drawn_before` is whether it was
    /// drawn in the frame before.
    fn join(&mut self, rhythm: &Rhythm, frame: u64, drawn_before: bool) {
        let moved = self.ratio_changed == frame;
        let beat = rhythm.get();
        if moved && self.ratio_span > 1 {
            let span = match beat {
                Some(beat) if beat.frame == frame => beat.span.max(self.ratio_span),
                _ => self.ratio_span,
            };
            rhythm.set(Some(Beat { frame, span }));
            return;
        }
        let Some(beat) = beat else {
            return;
        };
        // Recent: within two intervals. (The timer's next quarter may come a beat after the
        // last one's final move: its clip is empty on its first frame.)
        let recent = u64::from(max_held_frames()) * 2;
        if frame.saturating_sub(beat.frame) > recent || !by_distance() {
            return;
        }
        if moved {
            // Moved on, without a rhythm of its own yet, a few frames or more after its last
            // move (not right after it, and not turned round): drawn like the others.
            if self.ratio_gap >= 2 {
                self.ratio_span = beat.span;
            }
        } else if !drawn_before
            && self.ratio_changed == 0
            && (1..=NEAR_START).contains(&self.seen.2)
        {
            // New on screen, a little way in from the tween's start: it takes over from another
            // instance (a timer's next quarter), which is drawn an interval late. So is this
            // one: from the start to where it is, over the interval.
            self.ratio_from = 0;
            self.ratio_changed = frame;
            self.ratio_span = beat.span;
            self.ratio_gap = beat.span;
        }
    }

    /// For a tween drawn through several frames: the ratio it's at `t` of the way through
    /// `frame` (not rounded to a step), on its way from `ratio_from` to its real ratio.
    fn held_at(&self, frame: u64, t: f32) -> Option<u16> {
        if self.ratio_span <= 1 {
            return None;
        }
        let frames = frame.saturating_sub(self.ratio_changed) as f32 + t;
        let p = (frames / f32::from(self.ratio_span)).clamp(0.0, 1.0);
        let (from, to) = (f32::from(self.ratio_from), f32::from(self.seen.2));
        Some((from + (to - from) * p).round() as u16)
    }
}

/// `matrix`, but `at` that place, if any (see `Follow::them`).
fn placed(mut matrix: Matrix, at: Option<(Twips, Twips)>) -> Matrix {
    if let Some((x, y)) = at {
        (matrix.tx, matrix.ty) = (x, y);
    }
    matrix
}

/// Per display object: what it looked like on the previous frame. Boxed so it costs one pointer
/// while interpolation is off. Copies (duplicated clips) start without a history.
#[derive(Default)]
pub struct Tracker(Cell<Option<Box<State>>>);

impl Clone for Tracker {
    fn clone(&self) -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------------------------
// Dry walks (the self-checks only, see `self_check`): a walk that makes the commands a walk
// would make now and changes nothing. What a walk writes into the trackers (how each object
// looked in this frame, a tween's rhythm) goes into a scratch copy instead, read back by the
// same dry walk and dropped at its end, so the next real walk finds the trackers as they were.

/// Whether a dry walk was ever begun (so a walk that never makes one asks no thread-local).
static DRY_USED: AtomicBool = AtomicBool::new(false);

/// Something was drawn in between two frames (a transform, filters or a tween's ratio blended
/// with the previous frame's, part of the way): a cached picture drawn with it is in between
/// too (see `BitmapCache::aqw_moved_frame` in `display_object`). Not counted in a dry walk.
pub fn note_blend() {
    if !dry() {
        TLS.with(|tls| tls.blends.set(tls.blends.get() + 1));
    }
}

/// How many looks were drawn in between two frames so far.
pub fn blends() -> u64 {
    TLS.with(|tls| tls.blends.get())
}

/// Whether a dry walk is under way (see above).
#[inline]
pub fn dry() -> bool {
    DRY_USED.load(Ordering::Relaxed) && TLS.with(|tls| tls.dry_depth.get()) > 0
}

/// A dry walk begins (they nest); `dry_end` follows.
pub fn dry_begin() {
    DRY_USED.store(true, Ordering::Relaxed);
    TLS.with(|tls| tls.dry_depth.set(tls.dry_depth.get() + 1));
}

pub fn dry_end() {
    TLS.with(|tls| {
        let left = tls.dry_depth.get().saturating_sub(1);
        tls.dry_depth.set(left);
        if left == 0 {
            tls.dry_states.borrow_mut().clear();
            tls.dry_beats.borrow_mut().clear();
        }
    });
}

impl Rhythm {
    fn get(&self) -> Option<Beat> {
        if dry() {
            let key = self as *const Self as usize;
            if let Some(beat) = TLS.with(|tls| tls.dry_beats.borrow().get(&key).copied()) {
                return beat;
            }
        }
        self.0.get()
    }

    fn set(&self, beat: Option<Beat>) {
        if dry() {
            TLS.with(|tls| {
                tls.dry_beats
                    .borrow_mut()
                    .insert(self as *const Self as usize, beat)
            });
        } else {
            self.0.set(beat);
        }
    }
}

impl Tracker {
    /// The state, taken out (`put` gives it back). In a dry walk: the walk's copy.
    fn take(&self) -> Option<Box<State>> {
        if dry() {
            let key = self as *const Self as usize;
            if let Some(state) = TLS.with(|tls| tls.dry_states.borrow_mut().remove(&key)) {
                return state;
            }
            let real = self.0.take();
            let copy = real.clone();
            self.0.set(real);
            return copy;
        }
        self.0.take()
    }

    fn put(&self, state: Option<Box<State>>) {
        if dry() {
            TLS.with(|tls| {
                tls.dry_states
                    .borrow_mut()
                    .insert(self as *const Self as usize, state)
            });
        } else {
            self.0.set(state);
        }
    }

    /// Records `transform` and `ratio` (the object's real ones) and blends the transform with
    /// the previous frame's, while the screen is drawn with interpolation. Returns the previous
    /// frame's matrix and color transform it was blended from, if any (see `replay`).
    ///
    /// `scrolled`: whether it's a list that a script scrolls. Only asked for a move that could
    /// be one and is too long for anything else.
    pub fn blend(
        &self,
        transform: &mut Transform,
        ratio: u16,
        scrolled: impl FnOnce() -> bool,
    ) -> Option<(Matrix, ColorTransform)> {
        let Some(t) = amount() else {
            return None;
        };
        let frame = frame();
        let current = (transform.matrix, transform.color_transform, ratio);
        let mut state = self.take().unwrap_or_else(|| {
            Box::new(State {
                frame: 0,
                seen: current,
                previous: None,
                seen_filters: None,
                previous_filters: None,
                ratio_from: ratio,
                ratio_changed: 0,
                ratio_span: 1,
                ratio_gap: 0,
                jumped: false,
                removed: false,
            })
        });
        let mut previous = state.previous_at(frame);
        if scroll_window::is_fresh() {
            previous = None;
        }
        let follow = self.follow();
        if let (Some(_), Some((matrix, _, _))) = (follow, &mut previous) {
            *matrix = transform.matrix;
        }
        if state.frame != frame {
            state.note_ratio(frame, ratio);
            state.previous_filters = if state.frame + 1 == frame {
                state.seen_filters.take()
            } else {
                None
            };
            state.seen_filters = None;
        }
        state.frame = frame;
        state.seen = current;
        state.previous = previous;
        let long = previous.is_some_and(|(from, _, _)| long_scroll(&from, &transform.matrix));
        state.jumped = long && !scrolled();
        if long && !state.jumped {
            note_scroll();
        }
        let jumped = state.jumped;
        self.put(Some(state));
        let from = previous.map(|(mut matrix, color, _)| {
            if jumped {
                matrix = transform.matrix;
            }
            if t < 1.0 && (matrix != transform.matrix || color != transform.color_transform) {
                note_blend();
            }
            blend_look((matrix, color), transform, t);
            (matrix, color)
        });
        if let Some(at) = follow {
            let place = transform.matrix;
            transform.matrix = placed(place, at);
            if transform.matrix != place {
                note_blend();
            }
        }
        from
    }

    /// If it's dragged, or was in the frame before: where it's drawn (see `Follow::them`).
    fn follow(&self) -> Option<Option<(Twips, Twips)>> {
        let (follow, cur_frame) = TLS.with(|tls| (tls.follow.get(), tls.frame.get()));
        let it = self as *const Self as usize;
        let (_, at) = follow
            .them
            .into_iter()
            .find(|(tracker, _)| *tracker == it)?;
        (follow.frame + 1 >= cur_frame).then_some(at)
    }

    /// Whether it's drawn at the mouse (`followed`), in every picture anew.
    pub(crate) fn follows(&self) -> bool {
        self.follow().is_some_and(|at| at.is_some())
    }

    /// The matrix something that is dragged (or was, when this frame's picture was recorded) is
    /// drawn with, `matrix` being its real one.
    pub(crate) fn followed(&self, matrix: Matrix) -> Matrix {
        placed(matrix, self.follow().flatten())
    }

    /// Lean render (see `replay::lean_render`): the object was drawn by the last recorded
    /// walks without being visited (from their recordings, as it was): the last of them in SWF
    /// frame `drawn_frame`, and (`frame_before`) one in the frame before that as well. Leaves
    /// what `blend` would have left by being called in each of them with the look last seen.
    /// (Not the rhythm of a shape tween or the filters: objects with those are always
    /// visited.)
    pub fn catch_up(&self, drawn_frame: u64, frame_before: bool) {
        if amount().is_none() {
            return;
        }
        let Some(mut state) = self.take() else {
            return;
        };
        if state.frame < drawn_frame {
            let continuous = state.frame + 1 == drawn_frame || frame_before;
            state.previous = continuous.then_some(state.seen);
            state.jumped = false;
            state.previous_filters = None;
            state.seen_filters = None;
            state.frame = drawn_frame;
        }
        self.put(Some(state));
    }

    /// The matrix `matrix` (the object's real one) is drawn with right now, without recording.
    pub fn peek(&self, matrix: Matrix) -> Matrix {
        let Some(t) = amount() else {
            return matrix;
        };
        if let Some(at) = self.follow() {
            return placed(matrix, at);
        }
        let state = self.take();
        let previous = state.as_ref().and_then(|s| s.previous_at(frame()));
        // (Not drawn in this frame, or not at this place: nobody has asked whether it's a list.)
        let jumped = state
            .as_ref()
            .is_some_and(|s| s.jumped || s.frame != frame() || s.seen.0 != matrix);
        self.put(state);
        match previous {
            Some((previous, _, _)) if jumped && long_scroll(&previous, &matrix) => matrix,
            Some((previous, _, _)) => blend_matrix(&previous, &matrix, t),
            None => matrix,
        }
    }

    /// It's taken off its parent.
    pub fn removed(&self) {
        if let Some(mut state) = self.0.take() {
            state.removed = true;
            self.0.set(Some(state));
        }
    }

    /// Whether it was taken off its parent since it was last drawn in a window.
    pub(super) fn was_removed(&self) -> bool {
        let state = self.take();
        let removed = state.as_ref().is_some_and(|state| state.removed);
        self.put(state);
        removed
    }

    /// Whether it was taken off its parent since this was last asked (when it's drawn in a
    /// window, see `scroll_window`).
    pub(super) fn take_removed(&self) -> bool {
        let mut state = self.take();
        let removed = state
            .as_mut()
            .is_some_and(|state| std::mem::take(&mut state.removed));
        self.put(state);
        removed
    }

    /// Where it was in the frame before this one, if it was drawn.
    pub(super) fn previous_matrix(&self) -> Option<Matrix> {
        let state = self.take();
        let previous = state.as_ref().and_then(|s| s.previous_at(frame()));
        self.put(state);
        previous.map(|(matrix, _, _)| matrix)
    }

    /// Whether it was drawn in the frame before this one as well.
    pub fn was_drawn(&self) -> bool {
        let state = self.take();
        let was = state
            .as_ref()
            .is_some_and(|s| s.previous_at(frame()).is_some());
        self.put(state);
        was
    }

    /// Records `filters` (the object's real ones, after `blend`) and blends them with the
    /// previous frame's, e.g. a glow that pulses. Returns whether any changed.
    pub fn blend_filters(&self, filters: &mut [Filter]) -> bool {
        let Some(t) = amount() else {
            return false;
        };
        let Some(mut state) = self.take() else {
            return false;
        };
        let mut changed = false;
        if state.frame == frame() {
            if filters.is_empty() {
                // A filter removed mid-frame must break continuity on the next frame.
                state.seen_filters = None;
            } else if state.seen_filters.as_deref() != Some(&*filters) {
                state.seen_filters = match &state.previous_filters {
                    Some(previous) if previous.as_ref() == &*filters => Some(Rc::clone(previous)),
                    _ => Some(Rc::from(&*filters)),
                };
            }
            if let (Some(previous), Some(seen)) = (&state.previous_filters, &state.seen_filters)
                && !Rc::ptr_eq(previous, seen)
                && previous.len() == filters.len()
            {
                for (filter, previous) in filters.iter_mut().zip(previous.iter()) {
                    // Keep tracking both looks, but unchanged integer colors
                    // and fixed-point values need no interpolation. This also
                    // avoids rebuilding an identical gradient ramp.
                    if previous != &*filter
                        && let Some(blended) = blend_filter(previous, filter, t)
                        && blended != *filter
                    {
                        *filter = blended;
                        changed = true;
                        note_blend();
                    }
                }
            }
        }
        self.put(Some(state));
        changed
    }

    /// The ratio a shape tween (`MorphShape`) is drawn at right now, given its real one: AQW's
    /// skill cooldown wipes, for example, are shape tweens stepped once per frame.
    /// `rhythm` is the tween's own (see `Rhythm`). `travel_px` (only asked when it matters) is
    /// how far on screen, in pixels, the point of the tween that moves the most travels over
    /// the whole tween, or 0 for a tween that gets no in-betweens for moving slowly (see
    /// `tween_steps`).
    pub fn ratio(
        &self,
        ratio: u16,
        rhythm: &Rhythm,
        travel_px: impl FnOnce() -> f32,
    ) -> TweenRatio {
        let Some(t) = amount() else {
            return TweenRatio::Real(ratio);
        };
        let frame = frame();
        let mut state = self.take();
        let previous = state.as_ref().and_then(|s| s.previous_at(frame));
        // (Only if `blend` recorded it in this frame, at this ratio.)
        if let Some(s) = state.as_mut() {
            if s.frame == frame && s.seen.2 == ratio {
                s.join(rhythm, frame, previous.is_some());
            }
        }
        // A tween a script moves on every few frames (see `State::note_ratio`), drawn in this
        // frame at its real ratio `ratio`: where it's on its way from, and how far it is.
        let held = state.as_ref().and_then(|s| {
            (s.ratio_span > 1 && s.frame == frame && s.seen.2 == ratio).then(|| {
                let frames = frame.saturating_sub(s.ratio_changed) as f32 + t;
                (s.ratio_from, frames / f32::from(s.ratio_span))
            })
        });
        // Where one that moved on in this frame was drawn before (short of the previous
        // frame's ratio, if it was still on its way there).
        let moved_from = state
            .as_ref()
            .and_then(|s| (s.frame == frame && s.ratio_changed == frame).then_some(s.ratio_from));
        self.put(state);
        if let Some((from, p)) = held {
            let delta = (i32::from(ratio) - i32::from(from)).unsigned_abs();
            let steps = if delta == 0 {
                1
            } else {
                tween_steps(delta, travel_px)
            };
            if steps > 1 {
                return held_ratio(from, ratio, p, steps);
            }
            // A single step leaves nothing to draw on the way. As usual then: the previous
            // frame's ratio during the frame it changed in.
            return match previous {
                Some((_, _, previous)) if previous != ratio => TweenRatio::Real(previous),
                _ => TweenRatio::Real(ratio),
            };
        }
        let Some((_, _, previous)) = previous else {
            return TweenRatio::Real(ratio);
        };
        if let Some(from) = moved_from.filter(|from| *from != previous) {
            // It was still on its way to the previous frame's ratio (its rhythm ended): it
            // goes on from where it was drawn. That's no ratio of its own, so it's only ever
            // drawn as an in-between (`TweenRatio::Real` ratios are tessellated for keeps,
            // however slow that is).
            let delta = (i32::from(ratio) - i32::from(from)).unsigned_abs();
            let steps = if delta == 0 {
                1
            } else {
                tween_steps(delta, travel_px)
            };
            return held_ratio(from, ratio, t, steps);
        }
        let delta = (i32::from(ratio) - i32::from(previous)).unsigned_abs();
        if delta == 0 {
            return TweenRatio::Real(ratio);
        }
        let steps = tween_steps(delta, travel_px) as f32;
        blend_ratio(previous, ratio, (t * steps).floor() / steps)
    }
}

/// The ratio of a tween that a script moves on every few frames (AQW's aura timers: every
/// 100 ms, 3 or 4 frames): `p` of the way (in `steps` steps) from `from`, where it was drawn
/// when it moved on, to `to`, its real ratio, over the frames it's given (the longest of its
/// intervals; it may move on again before it gets there, and goes on from where it is then).
/// Blended within the one frame it changed in, it moved for 33 ms and stood for 67. It's drawn
/// that interval late instead, like everything else is one frame late.
///
/// Its ratios on the way are in-betweens (`from` may be one itself), with the real ratio to
/// draw if those are too slow to tessellate.
fn held_ratio(from: u16, to: u16, p: f32, steps: u32) -> TweenRatio {
    let delta = i32::from(to) - i32::from(from);
    // A jump of most of the tween (e.g. it started over) isn't motion.
    if delta == 0 || delta.abs() > 49152 || p >= 1.0 {
        return TweenRatio::Real(to);
    }
    let steps = steps as f32;
    let blended =
        i32::from(from) + (delta as f32 * ((p.max(0.0) * steps).floor() / steps)).round() as i32;
    let stepped = ((blended + 8) / 16 * 16).clamp(0, 65535);
    if (stepped - i32::from(to)) * delta.signum() >= 0 {
        TweenRatio::Real(to)
    } else {
        TweenRatio::Between {
            ratio: stepped as u16,
            previous: to,
        }
    }
}

/// The most steps a tween moves on in during one frame.
const MAX_TWEEN_STEPS: u32 = 8;

/// A tween that changes little per frame still gets in-betweens if its fastest point moves
/// more than this many pixels on screen in the frame: each step is then at most this long.
const TWEEN_STEP_PX: f32 = 1.0;

/// In how many steps a tween moves on during a frame in which its ratio changed by `delta`
/// (see `Tracker::ratio` for `travel_px`). Each new in-between ratio is a new tessellation, so
/// it's a few steps per frame, however often the screen is drawn:
/// - by how much of the tween the frame covers: one per 1024 of ratio, so a fast one, such as
///   the quick cooldown sweep all other skills get when one is used, has several;
/// - by how far it moves on screen: a slow one (a long cooldown's wipe, an aura's timer) on a
///   big window moved 2-3 pixels once per frame, next to motion drawn at the monitor's rate.
///   One that moves a pixel or less per frame is as smooth as it gets and keeps 1 step: it's
///   drawn at the previous frame's ratio until the frame is over.
///
/// `RUFFLE_NO_SLOW_TWEEN_STEPS` (testing) leaves the second rule out, as before it existed.
fn tween_steps(delta: u32, travel_px: impl FnOnce() -> f32) -> u32 {
    let by_ratio = delta.div_ceil(1024).clamp(1, MAX_TWEEN_STEPS);
    if by_ratio == MAX_TWEEN_STEPS || !by_distance() {
        return by_ratio;
    }
    steps_for(by_ratio, delta as f32 / 65535.0 * travel_px())
}

/// Whether slow tweens get in-betweens by how far they move, and held ones are drawn through
/// their interval (see `tween_steps`, `held_ratio`); not with `RUFFLE_NO_SLOW_TWEEN_STEPS`.
fn by_distance() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_SLOW_TWEEN_STEPS").is_none())
}

/// `tween_steps` for a tween that gets `by_ratio` steps for its speed and whose fastest point
/// moves `moved_px` pixels on screen in the frame.
fn steps_for(by_ratio: u32, moved_px: f32) -> u32 {
    // (A size that isn't a number, e.g. from a broken matrix, counts as no movement.)
    let by_distance = (moved_px / TWEEN_STEP_PX)
        .ceil()
        .clamp(1.0, MAX_TWEEN_STEPS as f32);
    by_ratio.max(if by_distance.is_nan() {
        1
    } else {
        by_distance as u32
    })
}

/// How a shape tween is drawn right now (see `Tracker::ratio`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TweenRatio {
    /// At one of its real ratios: the current frame's, or the previous frame's. These are
    /// tessellated without interpolation too, and kept.
    Real(u16),
    /// Between the previous frame's ratio and the current one, which only interpolation draws.
    Between { ratio: u16, previous: u16 },
}

/// Ratios are blended in steps of 16 (of 65535), so nearby draws can share a tessellation.
fn blend_ratio(from: u16, to: u16, t: f32) -> TweenRatio {
    let delta = i32::from(to) - i32::from(from);
    // A jump of most of the tween (e.g. it started over) isn't motion.
    if delta == 0 || delta.abs() > 49152 {
        return TweenRatio::Real(to);
    }
    // Whether `a` is at `b` or past it, going from `from` to `to`.
    let reached = |a: i32, b: i32| (a - b) * delta.signum() >= 0;
    let blended = i32::from(from) + (delta as f32 * t).round() as i32;
    let stepped = (blended + 8) / 16 * 16;
    // Never past the real ratios, and exactly them at the ends.
    if reached(blended, i32::from(to)) || reached(stepped, i32::from(to)) {
        TweenRatio::Real(to)
    } else if reached(i32::from(from), blended) || reached(i32::from(from), stepped) {
        TweenRatio::Real(from)
    } else {
        TweenRatio::Between {
            ratio: stepped as u16,
            previous: from,
        }
    }
}

fn lerp(from: f32, to: f32, t: f32) -> f32 {
    from + (to - from) * t
}

fn lerp_twips(from: Twips, to: Twips, t: f32) -> Twips {
    Twips::new(from.get() + ((to.get() - from.get()) as f32 * t).round() as i32)
}

/// The endpoints are fixed for the lifetime of one recording. Only the
/// turn fraction, lengths and resulting coordinates vary between pictures.
#[derive(Clone, Copy)]
enum Axis {
    Linear,
    Turn {
        from_len: f32,
        to_len: f32,
        from_angle: f32,
        turn: f32,
    },
}

/// None means a turn too sharp to interpolate. This is also a reusable result.
#[derive(Clone, Copy)]
pub(super) struct PreparedAxes(Option<(Axis, Axis)>);

/// Called with the same moving nodes, in the same order, on every replay.
/// Allocate slots only for changed axes. A translation, a color change, or
/// inheriting a parent's motion doesn't need one.
pub(super) fn replay_look(
    from: (Matrix, ColorTransform),
    transform: &mut Transform,
    t: f32,
    axes: &mut Vec<PreparedAxes>,
    next: &mut usize,
) {
    transform.matrix = blend_matrix_with(&from.0, &transform.matrix, t, Some((axes, next)));
    transform.color_transform = blend_color(&from.1, &transform.color_transform, t);
}

/// Whether it moved straight up or down, further than a jump, but no further than a list may be
/// scrolled. `Tracker::blend` decides which it was; where it was a jump, `from` is `to` from
/// there on.
fn long_scroll(from: &Matrix, to: &Matrix) -> bool {
    from.tx == to.tx
        && (from.a, from.b, from.c, from.d) == (to.a, to.b, to.c, to.d)
        && {
            let far = (to.ty - from.ty).to_pixels().abs();
            far > JUMP_PX && far <= SCROLL_PX
        }
        && scroll_blends()
}

fn blend_matrix(from: &Matrix, to: &Matrix, t: f32) -> Matrix {
    blend_matrix_with(from, to, t, None)
}

#[inline]
fn blend_matrix_with(
    from: &Matrix,
    to: &Matrix,
    t: f32,
    replay: Option<(&mut Vec<PreparedAxes>, &mut usize)>,
) -> Matrix {
    if from == to {
        return *to;
    }
    let dx = (to.tx - from.tx).to_pixels();
    let dy = (to.ty - from.ty).to_pixels();
    // The sum of the component lengths bounds the distance. For small
    // movements (including pure rotations) there is no jump to test.
    if dx.abs() + dy.abs() > JUMP_PX && dx.hypot(dy) > JUMP_PX && !long_scroll(from, to) {
        return *to;
    }
    let mut matrix = *to;
    matrix.tx = lerp_twips(from.tx, to.tx, t);
    matrix.ty = lerp_twips(from.ty, to.ty, t);
    if (from.a, from.b, from.c, from.d) != (to.a, to.b, to.c, to.d) {
        // Mirrored on one frame and not the other (e.g. a character turning round): no blend.
        let det_from = from.a * from.d - from.b * from.c;
        let det_to = to.a * to.d - to.b * to.c;
        if (det_from < 0.0) != (det_to < 0.0) {
            return *to;
        }
        // Each axis turns and stretches, so rotations keep their size halfway through.
        let prepare = || {
            Some((
                prepare_axis((from.a, from.b), (to.a, to.b))?,
                prepare_axis((from.c, from.d), (to.c, to.d))?,
            ))
        };
        let axes = match replay {
            None => prepare(),
            Some((plans, next)) => {
                let index = *next;
                *next += 1;
                if index == plans.len() {
                    plans.push(PreparedAxes(prepare()));
                }
                plans[index].0
            }
        };
        let Some((x, y)) = axes else {
            return *to;
        };
        (matrix.a, matrix.b) = sample_axis(x, (from.a, from.b), (to.a, to.b), t);
        (matrix.c, matrix.d) = sample_axis(y, (from.c, from.d), (to.c, to.d), t);
    }
    matrix
}

fn prepare_axis(from: (f32, f32), to: (f32, f32)) -> Option<Axis> {
    let from_len = from.0.hypot(from.1);
    let to_len = to.0.hypot(to.1);
    if from_len < 1e-4 || to_len < 1e-4 {
        return Some(Axis::Linear);
    }
    let from_angle = from.1.atan2(from.0);
    let mut turn = to.1.atan2(to.0) - from_angle;
    if turn > std::f32::consts::PI {
        turn -= std::f32::consts::TAU;
    } else if turn < -std::f32::consts::PI {
        turn += std::f32::consts::TAU;
    }
    if turn.abs() > MAX_TURN {
        return None;
    }
    Some(Axis::Turn {
        from_len,
        to_len,
        from_angle,
        turn,
    })
}

#[inline]
fn sample_axis(axis: Axis, from: (f32, f32), to: (f32, f32), t: f32) -> (f32, f32) {
    let Axis::Turn {
        from_len,
        to_len,
        from_angle,
        turn,
    } = axis
    else {
        return (lerp(from.0, to.0, t), lerp(from.1, to.1, t));
    };
    let angle = from_angle + turn * t;
    let len = lerp(from_len, to_len, t);
    (len * angle.cos(), len * angle.sin())
}

fn lerp16(from: Fixed16, to: Fixed16, t: f32) -> Fixed16 {
    if from == to {
        to
    } else {
        Fixed16::from_f32(lerp(from.to_f32(), to.to_f32(), t))
    }
}

fn lerp8(from: Fixed8, to: Fixed8, t: f32) -> Fixed8 {
    if from == to {
        to
    } else {
        Fixed8::from_f32(lerp(from.to_f32(), to.to_f32(), t))
    }
}

fn lerp_rgba(from: Color, to: Color, t: f32) -> Color {
    // A pulsing blur or strength often leaves the entire color unchanged.
    if from == to {
        return to;
    }
    let c = |a: u8, b: u8| lerp(f32::from(a), f32::from(b), t).round() as u8;
    Color::from_rgba(u32::from_be_bytes([
        c(from.a, to.a),
        c(from.r, to.r),
        c(from.g, to.g),
        c(from.b, to.b),
    ]))
}

/// The filter between `from` and `to`, if they're the same kind with the same options.
fn blend_filter(from: &Filter, to: &Filter, t: f32) -> Option<Filter> {
    Some(match (from, to) {
        (Filter::GlowFilter(from), Filter::GlowFilter(to)) if from.flags == to.flags => {
            Filter::GlowFilter(swf::GlowFilter {
                color: lerp_rgba(from.color, to.color, t),
                blur_x: lerp16(from.blur_x, to.blur_x, t),
                blur_y: lerp16(from.blur_y, to.blur_y, t),
                strength: lerp8(from.strength, to.strength, t),
                flags: to.flags,
            })
        }
        (Filter::DropShadowFilter(from), Filter::DropShadowFilter(to))
            if from.flags == to.flags =>
        {
            Filter::DropShadowFilter(swf::DropShadowFilter {
                color: lerp_rgba(from.color, to.color, t),
                blur_x: lerp16(from.blur_x, to.blur_x, t),
                blur_y: lerp16(from.blur_y, to.blur_y, t),
                angle: lerp16(from.angle, to.angle, t),
                distance: lerp16(from.distance, to.distance, t),
                strength: lerp8(from.strength, to.strength, t),
                flags: to.flags,
            })
        }
        (Filter::BlurFilter(from), Filter::BlurFilter(to)) if from.flags == to.flags => {
            Filter::BlurFilter(swf::BlurFilter {
                blur_x: lerp16(from.blur_x, to.blur_x, t),
                blur_y: lerp16(from.blur_y, to.blur_y, t),
                flags: to.flags,
            })
        }
        (Filter::BevelFilter(from), Filter::BevelFilter(to)) if from.flags == to.flags => {
            Filter::BevelFilter(swf::BevelFilter {
                shadow_color: lerp_rgba(from.shadow_color, to.shadow_color, t),
                highlight_color: lerp_rgba(from.highlight_color, to.highlight_color, t),
                blur_x: lerp16(from.blur_x, to.blur_x, t),
                blur_y: lerp16(from.blur_y, to.blur_y, t),
                angle: lerp16(from.angle, to.angle, t),
                distance: lerp16(from.distance, to.distance, t),
                strength: lerp8(from.strength, to.strength, t),
                flags: to.flags,
            })
        }
        (Filter::GradientGlowFilter(from), Filter::GradientGlowFilter(to))
            if from.flags == to.flags
                && from.colors.len() == to.colors.len()
                && from
                    .colors
                    .iter()
                    .zip(&to.colors)
                    .all(|(a, b)| a.ratio == b.ratio) =>
        {
            Filter::GradientGlowFilter(swf::GradientFilter {
                colors: from
                    .colors
                    .iter()
                    .zip(&to.colors)
                    .map(|(a, b)| swf::GradientRecord {
                        ratio: b.ratio,
                        color: lerp_rgba(a.color, b.color, t),
                    })
                    .collect(),
                blur_x: lerp16(from.blur_x, to.blur_x, t),
                blur_y: lerp16(from.blur_y, to.blur_y, t),
                angle: lerp16(from.angle, to.angle, t),
                distance: lerp16(from.distance, to.distance, t),
                strength: lerp8(from.strength, to.strength, t),
                flags: to.flags,
            })
        }
        _ => return None,
    })
}

fn blend_color(from: &ColorTransform, to: &ColorTransform, t: f32) -> ColorTransform {
    if from == to {
        return *to;
    }
    let mul = |a: Fixed8, b: Fixed8| Fixed8::from_f32(lerp(a.to_f32(), b.to_f32(), t));
    let add = |a: i16, b: i16| lerp(a as f32, b as f32, t).round() as i16;
    ColorTransform {
        r_multiply: mul(from.r_multiply, to.r_multiply),
        g_multiply: mul(from.g_multiply, to.g_multiply),
        b_multiply: mul(from.b_multiply, to.b_multiply),
        a_multiply: mul(from.a_multiply, to.a_multiply),
        r_add: add(from.r_add, to.r_add),
        g_add: add(from.g_add, to.g_add),
        b_add: add(from.b_add, to.b_add),
        a_add: add(from.a_add, to.a_add),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn what_is_dragged_is_drawn_at_the_mouse() {
        use super::{TLS, Tracker, follow};
        use crate::prelude::*;
        use ruffle_render::transform::Transform;
        let (dragged, other) = (Tracker::default(), Tracker::default());
        let px = Twips::from_pixels;
        let draw = |tracker: &Tracker, x: f64| {
            let mut transform = Transform {
                matrix: Matrix::translate(px(x), Twips::ZERO),
                ..Default::default()
            };
            let real = transform.matrix;
            tracker.blend(&mut transform, 0, || false);
            // (For the masks.)
            assert_eq!(tracker.peek(real), transform.matrix);
            transform.matrix.tx.to_pixels()
        };
        TLS.with(|tls| {
            tls.blend.set(Some(0.5));
            tls.frame.set(10);
        });
        draw(&dragged, 10.0);
        draw(&other, 10.0);
        TLS.with(|tls| tls.frame.set(11));
        assert_eq!(draw(&dragged, 20.0), 15.0);
        // Grabbed.
        assert!(follow(&[(&dragged, Some((px(34.0), Twips::ZERO)))]));
        assert!(dragged.follows() && !other.follows());
        assert_eq!(draw(&dragged, 20.0), 34.0);
        assert_eq!(draw(&other, 20.0), 15.0);
        for frame in [11, 12, 13] {
            TLS.with(|tls| tls.frame.set(frame));
            assert!(!follow(&[(&dragged, Some((px(41.0), Twips::ZERO)))]));
            assert_eq!(draw(&dragged, 36.0), 41.0);
        }
        // Let go of: it's where it is, in this frame and the next.
        assert!(!follow(&[]));
        assert!(!dragged.follows());
        assert_eq!(draw(&dragged, 44.0), 44.0);
        TLS.with(|tls| tls.frame.set(14));
        assert_eq!(draw(&dragged, 45.0), 45.0);
        // Then it's drawn like anything else.
        TLS.with(|tls| tls.frame.set(15));
        assert_eq!(draw(&dragged, 65.0), 55.0);
        // Another one is dragged, and at once this one again.
        assert!(follow(&[(&other, Some((px(1.0), Twips::ZERO)))]));
        assert!(follow(&[(&dragged, Some((px(2.0), Twips::ZERO)))]));
        // With another one, and what is in that: it moves in it, but isn't on its way.
        let inside = Tracker::default();
        TLS.with(|tls| tls.frame.set(20));
        for tracker in [&dragged, &other, &inside] {
            draw(tracker, 10.0);
        }
        TLS.with(|tls| tls.frame.set(21));
        let at = |x: f64| Some((px(x), Twips::ZERO));
        assert!(follow(&[
            (&dragged, at(33.0)),
            (&other, at(4.0)),
            (&inside, None)
        ]));
        assert!(dragged.follows() && other.follows() && !inside.follows());
        for (tracker, x) in [(&dragged, 33.0), (&other, 4.0), (&inside, 20.0)] {
            assert_eq!(draw(tracker, 20.0), x);
        }
        assert!(!follow(&[
            (&dragged, at(35.0)),
            (&other, at(6.0)),
            (&inside, None)
        ]));
        assert!(follow(&[(&dragged, at(35.0))]));
        TLS.with(|tls| tls.blend.set(None));
    }

    /// Lean render: an object that stands still isn't visited by the walks that draw it from
    /// their recordings; when it moves, `catch_up` must leave its tracker as if `blend` had
    /// been called in every one of those walks.
    #[test]
    fn catching_up_is_blending_in_every_walk() {
        use crate::prelude::*;
        use ruffle_render::transform::Transform;
        let at = |x: f64| Transform {
            matrix: Matrix::translate(Twips::from_pixels(x), Twips::ZERO),
            ..Default::default()
        };
        // Bit i: whether SWF frame i + 2 has a recorded walk (frame 1 always has one).
        for walks in 0u32..256 {
            for twice in [false, true] {
                super::TLS.with(|tls| {
                    tls.blend.set(Some(0.25));
                    tls.frame.set(1);
                });
                let (visited, skipped) = (super::Tracker::default(), super::Tracker::default());
                visited.blend(&mut at(10.0), 0, || false);
                skipped.blend(&mut at(10.0), 0, || false);
                let mut walked = vec![1u64];
                for i in 0..8 {
                    if walks & (1 << i) != 0 {
                        let frame = i as u64 + 2;
                        super::TLS.with(|tls| tls.frame.set(frame));
                        visited.blend(&mut at(10.0), 0, || false);
                        if twice {
                            visited.blend(&mut at(10.0), 0, || false);
                        }
                        walked.push(frame);
                    }
                }
                // It moves in frame 10, and is walked.
                super::TLS.with(|tls| tls.frame.set(10));
                let last = *walked.last().unwrap();
                skipped.catch_up(last, walked.contains(&(last - 1)));
                let (mut a, mut b) = (at(40.0), at(40.0));
                let (from_a, from_b) = (
                    visited.blend(&mut a, 0, || false),
                    skipped.blend(&mut b, 0, || false),
                );
                assert_eq!(from_a, from_b, "walks {walks:#b}");
                assert!(a.same(&b), "walks {walks:#b}");
                // And once more in the next frame.
                super::TLS.with(|tls| tls.frame.set(11));
                let (mut a, mut b) = (at(70.0), at(70.0));
                assert_eq!(
                    visited.blend(&mut a, 0, || false),
                    skipped.blend(&mut b, 0, || false)
                );
                assert!(a.same(&b));
                super::TLS.with(|tls| tls.blend.set(None));
            }
        }
    }

    use super::*;

    /// The self-checks' dry walks: what a walk would draw now, read through the walk's own
    /// copy of the trackers, and nothing left changed for the next real walk.
    #[test]
    fn a_dry_walk_blends_as_a_walk_and_changes_nothing() {
        let at = |x: f64| Transform {
            matrix: Matrix::translate(Twips::from_pixels(x), Twips::ZERO),
            ..Default::default()
        };
        TLS.with(|tls| {
            tls.blend.set(Some(0.5));
            tls.frame.set(1);
        });
        let (real, twin) = (Tracker::default(), Tracker::default());
        real.blend(&mut at(10.0), 0, || false);
        twin.blend(&mut at(10.0), 0, || false);
        // In frame 2 it has moved: a dry walk blends it as a walk would, twice over.
        TLS.with(|tls| tls.frame.set(2));
        dry_begin();
        let mut dry = at(30.0);
        assert!(real.blend(&mut dry, 0, || false).is_some());
        let mut again = at(30.0);
        real.blend(&mut again, 0, || false);
        assert!(dry.same(&again));
        assert!(dry_states_len() > 0);
        dry_end();
        assert_eq!(dry_states_len(), 0);
        // The real walk after it finds the tracker as the twin's, which no dry walk saw.
        let (mut a, mut b) = (at(30.0), at(30.0));
        assert_eq!(
            real.blend(&mut a, 0, || false),
            twin.blend(&mut b, 0, || false)
        );
        assert!(a.same(&b) && a.same(&dry));
        // And in the next frame too.
        TLS.with(|tls| tls.frame.set(3));
        let (mut a, mut b) = (at(30.0), at(30.0));
        assert_eq!(
            real.blend(&mut a, 0, || false),
            twin.blend(&mut b, 0, || false)
        );
        TLS.with(|tls| tls.blend.set(None));
    }

    fn dry_states_len() -> usize {
        TLS.with(|tls| tls.dry_states.borrow().len())
    }

    #[test]
    fn replay_axes_match_independent_axis_math_at_every_sample() {
        // Original walk equation. Keep this independent of prepare_axis and sample_axis.
        fn reference_axis(from: (f32, f32), to: (f32, f32), t: f32) -> Option<(f32, f32)> {
            let from_len = from.0.hypot(from.1);
            let to_len = to.0.hypot(to.1);
            if from_len < 1e-4 || to_len < 1e-4 {
                return Some((lerp(from.0, to.0, t), lerp(from.1, to.1, t)));
            }
            let from_angle = from.1.atan2(from.0);
            let mut turn = to.1.atan2(to.0) - from_angle;
            if turn > std::f32::consts::PI {
                turn -= std::f32::consts::TAU;
            } else if turn < -std::f32::consts::PI {
                turn += std::f32::consts::TAU;
            }
            if turn.abs() > MAX_TURN {
                return None;
            }
            let angle = from_angle + turn * t;
            let len = lerp(from_len, to_len, t);
            Some((len * angle.cos(), len * angle.sin()))
        }

        let mut axes = Vec::new();
        let origin = Matrix::IDENTITY;
        let cases = [
            (origin, Matrix::rotate(0.00001)),
            (origin, Matrix::scale(0.00001, 1.2)),
            (Matrix::rotate(3.0), Matrix::rotate(-2.9)),
            (Matrix::rotate(-3.0), Matrix::rotate(2.9)),
            (origin, Matrix::rotate(2.6)),
            (
                origin,
                Matrix {
                    c: 0.35,
                    d: 1.1,
                    ..origin
                },
            ),
        ];
        for t in [0.25, 0.0, 0.625, 1.0, 0.5] {
            let mut next = 0;
            for (from, mut to) in cases {
                to.tx = Twips::new(119);
                let mut expected = to;
                if let (Some((a, b)), Some((c, d))) = (
                    reference_axis((from.a, from.b), (to.a, to.b), t),
                    reference_axis((from.c, from.d), (to.c, to.d), t),
                ) {
                    (expected.a, expected.b, expected.c, expected.d) = (a, b, c, d);
                    expected.tx = lerp_twips(from.tx, to.tx, t);
                }
                let got = blend_matrix_with(&from, &to, t, Some((&mut axes, &mut next)));
                let bits = |m: Matrix| [m.a, m.b, m.c, m.d].map(f32::to_bits);
                assert_eq!(bits(got), bits(expected));
                assert_eq!((got.tx, got.ty), (expected.tx, expected.ty));
            }
            assert_eq!(next, cases.len());
            assert_eq!(axes.len(), cases.len());
        }
    }

    #[test]
    fn translation_jump_and_flip_need_no_axis_storage() {
        let mut plans = Vec::new();
        let mut next = 0;
        for to in [
            Matrix::IDENTITY,
            Matrix::translate(Twips::new(13), Twips::new(-31)),
            Matrix {
                tx: Twips::new(3000),
                ..Matrix::rotate(1.0)
            },
            Matrix::scale(-1.0, 1.0),
        ] {
            let at = blend_matrix_with(&Matrix::IDENTITY, &to, 0.5, Some((&mut plans, &mut next)));
            assert_eq!(at, blend_matrix(&Matrix::IDENTITY, &to, 0.5));
        }
        assert_eq!((plans.capacity(), next), (0, 0));
    }

    #[test]
    fn rotation_keeps_its_size() {
        let from = Matrix::IDENTITY;
        let to = Matrix::rotate(1.0);
        let half = blend_matrix(&from, &to, 0.5);
        assert!((half.a.hypot(half.b) - 1.0).abs() < 1e-5);
        assert!((half.b.atan2(half.a) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn jumps_and_flips_are_not_blended() {
        let from = Matrix::translate(Twips::ZERO, Twips::ZERO);
        let far = Matrix::translate(Twips::from_pixels(500.0), Twips::ZERO);
        assert_eq!(blend_matrix(&from, &far, 0.5), far);
        let flipped = Matrix::scale(-1.0, 1.0);
        assert_eq!(blend_matrix(&from, &flipped, 0.5), flipped);
        let near = Matrix::translate(Twips::from_pixels(10.0), Twips::ZERO);
        assert_eq!(blend_matrix(&from, &near, 0.5).tx, Twips::from_pixels(5.0));
    }

    #[test]
    fn a_scrolled_list_is_drawn_moving_further_than_anything_else() {
        let old = TLS.with(|tls| (tls.frame.get(), tls.blend.replace(Some(0.5))));
        let at = |x: f64, y: f64| Matrix::translate(Twips::from_pixels(x), Twips::from_pixels(y));
        // Moved from `from` to `to`: where it's drawn, and where a mask of its is.
        let drawn = |from: Matrix, to: Matrix, list: bool| {
            let tracker = Tracker::default();
            TLS.with(|tls| tls.frame.set(20));
            tracker.blend(
                &mut Transform {
                    matrix: from,
                    ..Default::default()
                },
                0,
                || false,
            );
            assert!(!tracker.was_drawn());
            TLS.with(|tls| tls.frame.set(21));
            assert!(tracker.was_drawn());
            let mut transform = Transform {
                matrix: to,
                ..Default::default()
            };
            let look = tracker.blend(&mut transform, 0, || list).unwrap();
            // A replay gets there too.
            let mut replayed = Transform {
                matrix: to,
                ..Default::default()
            };
            replay_look(look, &mut replayed, 0.5, &mut Vec::new(), &mut 0);
            assert_eq!(replayed.matrix, transform.matrix);
            assert_eq!(tracker.peek(to), transform.matrix);
            // Moved again in the same frame, by a script: a jump until it's drawn there.
            let again = Matrix::translate(from.tx, from.ty + Twips::from_pixels(200.0));
            assert_eq!(tracker.peek(again), again);
            transform.matrix
        };
        assert_eq!(drawn(at(5.0, 10.0), at(5.0, -290.0), true), at(5.0, -140.0));
        assert_eq!(
            drawn(at(5.0, 10.0), at(5.0, -290.0), false),
            at(5.0, -290.0)
        );
        // Anything moves this far, and nothing further than that, or sideways as well.
        assert_eq!(drawn(at(5.0, 10.0), at(5.0, -80.0), false), at(5.0, -35.0));
        assert_eq!(drawn(at(5.0, 10.0), at(5.0, -700.0), true), at(5.0, -700.0));
        assert_eq!(drawn(at(5.0, 10.0), at(6.0, -290.0), true), at(6.0, -290.0));
        TLS.with(|tls| {
            tls.frame.set(old.0);
            tls.blend.set(old.1);
        });
    }

    #[test]
    fn more_is_drawn_around_the_stage_while_a_list_is_scrolled() {
        let px = Twips::from_pixels;
        let stage = Rectangle {
            x_min: px(0.0),
            x_max: px(960.0),
            y_min: px(0.0),
            y_max: px(550.0),
        };
        let grown = |x: f64, y: f64| Rectangle {
            x_min: px(-x),
            x_max: px(960.0 + x),
            y_min: px(-y),
            y_max: px(550.0 + y),
        };
        assert!(widen(|| unreachable!(), (px(0.0), px(-19.0))).is_none());
        {
            let _list = widen(|| Matrix::scale(1.0, 2.0), (px(0.0), px(-100.0)));
            assert_eq!(cull_bounds(stage.clone()), grown(0.0, 200.0));
            let _inside = widen(Matrix::default, (px(30.0), px(0.0)));
            assert_eq!(cull_bounds(stage.clone()), grown(30.0, 200.0));
        }
        assert_eq!(cull_bounds(stage.clone()), stage);
    }

    #[test]
    fn short_moves_keep_the_original_radial_jump_boundary() {
        let origin = Matrix::default();
        for x in [-2001, -2000, -1600, -100, 0, 600, 1200, 1999, 2000, 2001] {
            for y in [-1600, -1200, -1, 0, 1, 1200, 1600] {
                let to = Matrix::translate(Twips::new(x), Twips::new(y));
                let mut expected = to;
                if to.tx.to_pixels().hypot(to.ty.to_pixels()) <= JUMP_PX {
                    expected.tx = lerp_twips(Twips::ZERO, to.tx, 0.5);
                    expected.ty = lerp_twips(Twips::ZERO, to.ty, 0.5);
                }
                assert_eq!(blend_matrix(&origin, &to, 0.5), expected);
            }
        }
    }

    #[test]
    fn glows_blend_and_other_kinds_do_not() {
        let glow = |blur: f32, alpha: u8| {
            Filter::GlowFilter(swf::GlowFilter {
                color: Color::from_rgba(u32::from_be_bytes([alpha, 255, 0, 0])),
                blur_x: Fixed16::from_f32(blur),
                blur_y: Fixed16::from_f32(blur),
                strength: Fixed8::from_f32(1.0),
                flags: swf::GlowFilterFlags::empty(),
            })
        };
        assert_eq!(
            blend_filter(&glow(2.0, 0), &glow(6.0, 200), 0.5),
            Some(glow(4.0, 100))
        );
        let blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: Fixed16::from_f32(4.0),
            blur_y: Fixed16::from_f32(4.0),
            flags: swf::BlurFilterFlags::empty(),
        });
        assert_eq!(blend_filter(&blur, &glow(2.0, 0), 0.5), None);
    }

    #[test]
    fn an_unchanged_filter_does_not_hide_a_pulse_or_its_final_value() {
        let blur = |size| {
            Filter::BlurFilter(swf::BlurFilter {
                blur_x: Fixed16::from_f32(size),
                blur_y: Fixed16::from_f32(size),
                flags: swf::BlurFilterFlags::from_passes(1),
            })
        };
        let tracker = Tracker::default();
        let draw = |frame, size, expected, moving| {
            TLS.with(|tls| tls.frame.set(frame));
            tracker.blend(&mut Transform::default(), 0, || false);
            let mut filters = [blur(3.0), blur(size)];
            let before = blends();
            assert_eq!(tracker.blend_filters(&mut filters), moving);
            assert_eq!(filters, [blur(3.0), blur(expected)]);
            assert_eq!(blends() - before, u64::from(moving));
        };
        let (old_frame, old_blend) =
            TLS.with(|tls| (tls.frame.get(), tls.blend.replace(Some(0.5))));
        draw(10, 2.0, 2.0, false);
        draw(11, 2.0, 2.0, false);
        let state = tracker.take().unwrap();
        assert!(Rc::ptr_eq(
            state.previous_filters.as_ref().unwrap(),
            state.seen_filters.as_ref().unwrap(),
        ));
        tracker.put(Some(state));
        draw(12, 6.0, 4.0, true);
        draw(12, 6.0, 4.0, true);
        draw(13, 6.0, 6.0, false);
        // A second change on this frame still blends from frame 12.
        draw(13, 2.0, 4.0, true);
        draw(13, 6.0, 6.0, false);
        assert!(!tracker.blend_filters(&mut []));
        draw(14, 2.0, 2.0, false);
        draw(16, 6.0, 6.0, false);
        TLS.with(|tls| {
            tls.blend.set(old_blend);
            tls.frame.set(old_frame);
        });
    }

    #[test]
    fn ratios_blend_in_steps_and_skip_restarts() {
        let between = |ratio, previous| TweenRatio::Between { ratio, previous };
        assert_eq!(blend_ratio(736, 1473, 0.5), between(1104, 736));
        assert_eq!(blend_ratio(1473, 736, 0.5), between(1104, 1473));
        assert_eq!(blend_ratio(736, 1473, 1.0), TweenRatio::Real(1473));
        assert_eq!(blend_ratio(65535, 0, 0.5), TweenRatio::Real(0));
        assert_eq!(blend_ratio(500, 500, 0.3), TweenRatio::Real(500));
        // At the start, the previous frame's own ratio, not one rounded to a step near it.
        assert_eq!(blend_ratio(1473, 2209, 0.0), TweenRatio::Real(1473));
        assert_eq!(blend_ratio(1473, 2209, 0.001), TweenRatio::Real(1473));
        // Rounded to a step at or past either end: that end.
        assert_eq!(blend_ratio(1473, 1500, 0.9), TweenRatio::Real(1500));
    }

    #[test]
    fn slow_tweens_step_by_how_far_they_move() {
        // A pixel or less in the frame: no in-betweens, however slow or fast the tween.
        assert_eq!(steps_for(1, 0.0), 1);
        assert_eq!(steps_for(1, 1.0), 1);
        // More: steps of at most a pixel, up to 8.
        assert_eq!(steps_for(1, 1.2), 2);
        assert_eq!(steps_for(1, 2.4), 3);
        assert_eq!(steps_for(1, 300.0), 8);
        // Never fewer than its speed alone gives (e.g. a tween that only changes colour).
        assert_eq!(steps_for(3, 0.0), 3);
        assert_eq!(steps_for(3, 5.5), 6);
        assert_eq!(steps_for(2, f32::NAN), 2);
        // A 180 px wipe over 150 frames (a 5 s cooldown) moves 1.2 px per frame.
        assert_eq!(steps_for(1, 437.0 / 65535.0 * 180.0), 2);
        // The fastest tweens don't ask for the size at all.
        assert_eq!(tween_steps(8 * 1024, || panic!("not needed")), 8);
    }

    /// The ratio `tracker`'s tween is drawn at `t` of the way through the current frame, where
    /// its real ratio is `ratio` (drawn first, as a walk does).
    fn drawn(tracker: &Tracker, ratio: u16, t: f32) -> u16 {
        drawn_among(tracker, &Rhythm::default(), ratio, t, 0.0)
    }

    /// `drawn` for an instance of a tween with the given rhythm, which travels `travel_px` on
    /// screen (a long way: 8 steps per move, so it's seen to move within a frame).
    fn drawn_among(tracker: &Tracker, rhythm: &Rhythm, ratio: u16, t: f32, travel_px: f32) -> u16 {
        TLS.with(|tls| tls.blend.set(Some(t)));
        let mut transform = Transform::default();
        tracker.blend(&mut transform, ratio, || false);
        let drawn = match tracker.ratio(ratio, rhythm, || travel_px) {
            TweenRatio::Real(ratio) | TweenRatio::Between { ratio, .. } => ratio,
        };
        TLS.with(|tls| tls.blend.set(None));
        drawn
    }

    /// Runs one frame for `tracker`'s tween at `ratio`: where it's drawn as the frame starts
    /// and as it ends.
    fn frame_of(tracker: &Tracker, rhythm: &Rhythm, ratio: u16) -> (u16, u16) {
        new_frame();
        let start = drawn_among(tracker, rhythm, ratio, 0.0, 10_000.0);
        (start, drawn_among(tracker, rhythm, ratio, 0.99, 10_000.0))
    }

    #[test]
    fn a_tween_on_an_uneven_rhythm_never_stands_still() {
        // An aura's timer at 30 fps: moved on every 3rd or 4th frame, by 745 for each frame
        // since the last time.
        let (tracker, rhythm) = (Tracker::default(), Rhythm::default());
        let mut ratio = 10_000u16;
        let mut since = 3;
        let mut ends = Vec::new();
        for frames in [3u16, 3, 4, 3, 4, 4, 3, 3, 3, 4, 3, 4, 4, 3] {
            ratio += since * 745;
            ends.extend((0..frames).map(|_| frame_of(&tracker, &rhythm, ratio).1));
            since = frames;
        }
        // Its rhythm is known from its third move (frame 10), and it has settled a few moves
        // later: from then on it moves about 745 in every frame, whichever way the intervals
        // fall. (Drawn over the last interval, it stood still in the 4th frame of every
        // interval that followed one of 3.)
        let steps: Vec<i32> = ends[20..]
            .windows(2)
            .map(|pair| i32::from(pair[1]) - i32::from(pair[0]))
            .collect();
        assert!(
            steps.iter().all(|step| (600..=890).contains(step)),
            "{steps:?} {ends:?}"
        );
        // And it's never ahead of its real ratio.
        assert!(ends.iter().all(|end| *end <= ratio));
    }

    #[test]
    fn a_tween_keeps_its_rhythm_over_a_beat_it_sat_out() {
        // A slow timer: one frame of its clip (745) per beat of 3 frames, none on one beat.
        let (tracker, rhythm) = (Tracker::default(), Rhythm::default());
        let mut ratio = 10_000u16;
        let mut last = (0, 0);
        for frames in [3, 3, 3, 3, 6] {
            ratio += 745;
            for _ in 0..frames {
                last = frame_of(&tracker, &rhythm, ratio);
            }
        }
        assert_eq!(last, (ratio, ratio));
        // The move after the long interval is still drawn through its 3 frames.
        ratio += 745;
        let first = frame_of(&tracker, &rhythm, ratio);
        assert!(
            first.0 <= ratio - 745 + 16 && first.1 < ratio - 400,
            "{first:?}"
        );
        frame_of(&tracker, &rhythm, ratio);
        frame_of(&tracker, &rhythm, ratio);
        assert_eq!(frame_of(&tracker, &rhythm, ratio), (ratio, ratio));
        // After a rest of more than two beats it's a new start: within the frame, as ever.
        for _ in 0..6 {
            frame_of(&tracker, &rhythm, ratio);
        }
        ratio += 745;
        frame_of(&tracker, &rhythm, ratio);
        assert_eq!(frame_of(&tracker, &rhythm, ratio).0, ratio);
    }

    #[test]
    fn a_held_tween_that_turns_round_jumps() {
        let (tracker, rhythm) = (Tracker::default(), Rhythm::default());
        let mut ratio = 10_000u16;
        for _ in 0..5 {
            ratio += 2235;
            for _ in 0..3 {
                frame_of(&tracker, &rhythm, ratio);
            }
        }
        // (It's held: a move forward is nowhere near done after one frame.)
        ratio += 2235;
        assert!(frame_of(&tracker, &rhythm, ratio).1 < ratio - 1000);
        frame_of(&tracker, &rhythm, ratio);
        frame_of(&tracker, &rhythm, ratio);
        // The timer starts over: there by the end of the frame, like any tween's frame.
        ratio = 3_000;
        frame_of(&tracker, &rhythm, ratio);
        assert_eq!(frame_of(&tracker, &rhythm, ratio), (ratio, ratio));
    }

    #[test]
    fn only_real_ratios_are_drawn_as_real() {
        // A tween on an uneven rhythm (drawn over 4 frames, moved on after 3) that then
        // moves on in the very next frame, and one that turns round: wherever it had got to,
        // it's drawn there as an in-between, with its real ratio to fall back on.
        for turn in [false, true] {
            let (tracker, rhythm) = (Tracker::default(), Rhythm::default());
            let mut ratio = 10_000u16;
            let mut real = vec![ratio];
            for frames in [3, 3, 4, 3, 3] {
                ratio += 2235;
                real.push(ratio);
                for _ in 0..frames {
                    frame_of(&tracker, &rhythm, ratio);
                }
            }
            ratio = if turn { ratio - 900 } else { ratio + 745 };
            real.push(ratio);
            if !turn {
                // (Right after its last move: it had three more frames to go.)
                ratio += 2235;
                real.push(ratio);
                frame_of(&tracker, &rhythm, ratio - 2235);
            }
            new_frame();
            for t in [0.0, 0.3, 0.7, 0.99] {
                TLS.with(|tls| tls.blend.set(Some(t)));
                tracker.blend(&mut Transform::default(), ratio, || false);
                match tracker.ratio(ratio, &rhythm, || 10_000.0) {
                    TweenRatio::Real(drawn) => assert!(real.contains(&drawn), "{drawn}"),
                    TweenRatio::Between { previous, .. } => assert_eq!(previous, ratio),
                }
                TLS.with(|tls| tls.blend.set(None));
            }
            // And it's at its real ratio once the frame is over.
            assert_eq!(frame_of(&tracker, &rhythm, ratio), (ratio, ratio));
        }
    }

    #[test]
    fn a_new_instance_falls_in_with_the_others() {
        // One instance of the tween moves on every 3 frames (a timer's first quarter).
        let rhythm = Rhythm::default();
        let first = Tracker::default();
        let mut ratio = 40_000u16;
        for _ in 0..5 {
            ratio += 2235;
            for _ in 0..3 {
                frame_of(&first, &rhythm, ratio);
            }
        }
        // On the next beat another takes over, a little way in: drawn from the start to
        // there over the interval, and its own first move goes on from there.
        let second = Tracker::default();
        let shown: Vec<(u16, u16)> = (0..3).map(|_| frame_of(&second, &rhythm, 1490)).collect();
        assert!(shown[0].0 <= 16 && shown[0].1 < 700, "{shown:?}");
        assert!(
            shown
                .windows(2)
                .all(|pair| pair[0].1 <= pair[1].0 && pair[1].0 < pair[1].1)
        );
        let moved = frame_of(&second, &rhythm, 1490 + 2235);
        assert!(
            moved.0.abs_diff(1490) <= 16 && moved.1 < 1490 + 1000,
            "{moved:?}"
        );

        // One that comes on screen far from the start is drawn where it is; its first move a
        // few frames later (the others' rhythm still fresh) is drawn through the interval.
        let third = Tracker::default();
        assert_eq!(frame_of(&third, &rhythm, 30_000), (30_000, 30_000));
        frame_of(&second, &rhythm, 1490 + 2235);
        frame_of(&third, &rhythm, 30_000);
        frame_of(&second, &rhythm, 1490 + 2235);
        frame_of(&third, &rhythm, 30_000);
        frame_of(&second, &rhythm, 1490 + 2 * 2235);
        let moved = drawn_among(&third, &rhythm, 32_235, 0.99, 10_000.0);
        assert!(moved < 31_200, "{moved}");

        // With nobody moving for a while, a new instance is drawn where it is.
        for _ in 0..10 {
            new_frame();
        }
        let fourth = Tracker::default();
        assert_eq!(frame_of(&fourth, &rhythm, 1490), (1490, 1490));
    }

    #[test]
    fn a_tween_moved_on_every_few_frames_is_drawn_through_the_interval() {
        // An aura's timer: 3 frames of its clip (3 x 745) every 3 game frames.
        let tracker = Tracker::default();
        let mut ratio = 10_000u16;
        let mut shown = Vec::new();
        for frame in 0..18 {
            new_frame();
            if frame % 3 == 0 && frame > 0 {
                ratio += 2235;
            }
            shown.push((drawn(&tracker, ratio, 0.0), drawn(&tracker, ratio, 0.5)));
        }
        // Once its rhythm is known (the third move, frame 9), it moves in every frame and
        // never backwards, one interval behind its real ratio.
        let held = &shown[9..];
        assert!(
            held.windows(2)
                .all(|pair| pair[0].1 <= pair[1].0 && pair[1].0 <= pair[1].1)
        );
        let moves = held.windows(2).filter(|pair| pair[1].0 > pair[0].0).count();
        assert!(moves >= 7, "{held:?}");
        // Right after a move it's still near where it was, and reaches it by the next move.
        assert!(shown[12].0 < 10_000 + 3 * 2235 + 800, "{shown:?}");
        assert!(shown[15].0.abs_diff(10_000 + 4 * 2235) <= 8, "{shown:?}");
        // Before that (the first two moves): within the frame it changed in, as ever.
        assert_eq!(shown[4].0, 10_000 + 2235);

        // One that stops moving ends at its real ratio and stays there.
        for _ in 0..6 {
            new_frame();
            shown.push((drawn(&tracker, ratio, 0.0), drawn(&tracker, ratio, 0.5)));
        }
        assert_eq!(shown.last().copied(), Some((ratio, ratio)));

        // A tween moved on every frame (a timeline's) is never held.
        let tracker = Tracker::default();
        for frame in 0..8u16 {
            new_frame();
            let ratio = 20_000 + frame * 745;
            let at_start = drawn(&tracker, ratio, 0.0);
            if frame > 0 {
                assert_eq!(at_start, ratio - 745);
            }
        }
    }

    #[test]
    fn held_ratios_step_to_the_real_one() {
        let between = |ratio| TweenRatio::Between {
            ratio,
            previous: 3235,
        };
        // (1000 -> 3235 in 3 steps; rounded to 16.)
        assert_eq!(held_ratio(1000, 3235, 0.0, 3), between(1008));
        assert_eq!(held_ratio(1000, 3235, 0.4, 3), between(1744));
        assert_eq!(held_ratio(1000, 3235, 0.7, 3), between(2496));
        assert_eq!(held_ratio(1000, 3235, 1.0, 3), TweenRatio::Real(3235));
        assert_eq!(held_ratio(1000, 3235, 1.7, 3), TweenRatio::Real(3235));
        assert_eq!(held_ratio(65000, 300, 0.5, 3), TweenRatio::Real(300));
    }
}
