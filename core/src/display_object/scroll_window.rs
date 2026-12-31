//! AQW build: frame interpolation for windows onto something longer (`scrollRect`): AQW's shop,
//! inventory, bank, enhancement and merge lists, the pages of the Book of Lore, the tabs.
//!
//! Such a list is scrolled in steps: a notch of the wheel is a row, whenever it comes, and while
//! its bar is dragged it's scrolled once a frame, by 20 to 40 px for each pixel of the bar in a
//! long list (so by 20, 40, 20, none, ...). Other objects (see `interp`) are drawn on a straight
//! line from where they were in the last frame; that would show every one of these steps. So a
//! window is pulled to its place (`Motion`): it goes on as fast as it was going when it's
//! scrolled again, and slows down when it isn't.
//!
//! The lists hold only the rows that can be seen: what is scrolled out is taken out at once and
//! used again at the other end, with another item. So
//! * what is no longer there is drawn from the commands it was last drawn with, in its part of
//!   the window, until it has left (`Strip`);
//! * a row that was taken out and put in again elsewhere isn't drawn moving there (`fresh`).
//!
//! If something in between was never drawn (the bar dragged quickly), what was seen last leaves
//! and what is there now follows right behind it (`skip`). If it wasn't being scrolled just
//! before, it jumps, as it does without interpolation. So does a list that was filled anew.

use super::interp::{self, SCROLL_PX};
use ruffle_render::commands::{Command, CommandList};
use ruffle_render::matrix::Matrix;
use std::cell::Cell;
use std::collections::HashSet;
use std::rc::Rc;
use swf::{Rectangle, Twips};

/// What's in a window narrower or lower than this isn't kept: it's no list (an item's icon has
/// one of its own).
const SMALLEST_LIST_PX: f64 = 60.0;

/// More commands than this aren't kept (the shop's list has some 700): they would be drawn a
/// second time while it's scrolled. Such a window jumps if something in it was taken out.
const MOST_COMMANDS: usize = 4000;

/// How hard a window is pulled to its place (see `Motion`), a frame. It's half way there after
/// 1.4 frames, and as good as there after 5. Dragged evenly, it's 1.7 frames behind.
const PULL: f64 = 1.2;

/// Closer to its place than this (in twips), and as slow (a frame), it is there.
const SETTLED: f64 = 2.0;

/// It's still being scrolled if it was this many frames ago.
const SCROLLED_LATELY: f64 = 3.0;

// Turu: stored inside `super::TLS` to share one pthread_key_t on Android.
pub(super) struct Tls {
    /// How many windows what is walked right now is in.
    windows: Cell<u32>,
    /// What is walked right now is in something that was taken out of a window and put in again.
    fresh: Cell<bool>,
}

impl Tls {
    pub(super) const fn new() -> Self {
        Self {
            windows: Cell::new(0),
            fresh: Cell::new(false),
        }
    }
}

/// Whether what is walked right now is in a window.
#[inline]
pub(super) fn in_window() -> bool {
    super::TLS.with(|tls| tls.scroll_window.windows.get()) > 0
}

/// See `fresh`.
#[inline]
pub(super) fn is_fresh() -> bool {
    super::TLS.with(|tls| tls.scroll_window.fresh.get())
}

/// While it lives, what is walked is in a window.
pub(super) struct Inside;

impl Inside {
    pub(super) fn enter() -> Self {
        super::TLS.with(|tls| {
            tls.scroll_window
                .windows
                .set(tls.scroll_window.windows.get() + 1)
        });
        Self
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        super::TLS.with(|tls| {
            tls.scroll_window
                .windows
                .set(tls.scroll_window.windows.get() - 1)
        });
    }
}

/// While it lives, what is walked was somewhere else, or something else, in the last frame: it
/// isn't blended with that.
pub(super) struct Fresh(bool);

pub(super) fn fresh() -> Fresh {
    interp::note_scroll();
    Fresh(super::TLS.with(|tls| tls.scroll_window.fresh.replace(true)))
}

impl Drop for Fresh {
    fn drop(&mut self) {
        super::TLS.with(|tls| tls.scroll_window.fresh.set(self.0));
    }
}

/// Something in the window (its address) and where it is.
pub(super) type Row = (usize, Twips, Twips);

/// What was in the window, as it was drawn.
#[derive(Clone)]
struct Content {
    /// From its coordinates to those of the target.
    matrix: Matrix,
    commands: Rc<[Command]>,
}

/// A part of what the window shows on its way that isn't there any more.
#[derive(Clone)]
pub(super) struct Strip {
    /// From where to where it's drawn, along the way it's scrolled.
    range: (Twips, Twips),
    /// From where to where `content` shows what was there.
    known: (Twips, Twips),
    content: Content,
}

impl Strip {
    /// It counts as `by` further along.
    fn shift(&mut self, by: Twips, vertical: bool) {
        for at in [
            &mut self.known.0,
            &mut self.known.1,
            &mut self.range.0,
            &mut self.range.1,
        ] {
            *at += by;
        }
        let (x, y) = if vertical {
            (Twips::ZERO, -by)
        } else {
            (-by, Twips::ZERO)
        };
        self.content.matrix *= Matrix::translate(x, y);
    }
}

/// How far (in twips) a window is drawn from its place along one axis, and how fast it moves (a
/// frame). It's pulled there by a spring that is damped just enough not to swing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Motion {
    away: f64,
    speed: f64,
}

/// `RUFFLE_TEST_STRAIGHT_SCROLL`: a window moves evenly, and is there after a frame (for tests
/// that compare its pictures on the way with those of a list that stands there).
fn straight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_TEST_STRAIGHT_SCROLL").is_some())
}

impl Motion {
    fn after(self, frames: f64) -> Self {
        if straight() {
            let away = self.away * (1.0 - frames.min(1.0));
            return Self { away, speed: 0.0 };
        }
        let pull = self.speed + PULL * self.away;
        let left = (-PULL * frames).exp();
        let after = Self {
            away: (self.away + pull * frames) * left,
            speed: (self.speed - PULL * pull * frames) * left,
        };
        // (Fast enough, it would go beyond.)
        let beyond = after.away * self.away <= 0.0;
        if beyond || (after.away.abs() < SETTLED && after.speed.abs() < SETTLED) {
            return Self::default();
        }
        after
    }

    /// Its place is `by` further along now. (It never moves further away from it: what is there
    /// may never have been drawn.)
    fn onwards(self, by: Twips) -> Self {
        let away = self.away - f64::from(by.get());
        let speed = if away * self.speed < 0.0 {
            self.speed
        } else {
            0.0
        };
        Self { away, speed }
    }

    fn twips(self) -> Twips {
        Twips::new(self.away.round() as i32)
    }
}

/// How a window was drawn (as `interp`'s `State` for a matrix).
#[derive(Clone)]
struct View {
    /// The real one.
    rect: Rectangle<Twips>,
    /// How far from there it was drawn at `started` (in frames, see `clock`), across and down.
    motion: (Motion, Motion),
    started: f64,
    /// When it was last drawn.
    last: f64,
    /// When it was last scrolled.
    scrolled: f64,
    /// Up and down, rather than sideways.
    vertical: bool,
    strips: Vec<Strip>,
    rows: Vec<Row>,
    content: Option<Content>,
    /// The frame `rows` and `content` are of. (0: they are to be kept again.)
    kept: u64,
}

/// How a window is drawn now.
pub(super) struct Glide {
    /// The corner it's drawn with.
    pub(super) corner: (Twips, Twips),
    /// How far it can be from its place.
    pub(super) far: (Twips, Twips),
    vertical: bool,
    /// The real corner, along the way it's scrolled: what's there is drawn from here on, for
    /// the length of the window. Only with strips.
    start: Twips,
    strips: Vec<Strip>,
}

#[derive(Default)]
pub(super) struct Window(Cell<Option<Box<View>>>);

impl Clone for Window {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// The moment the picture being drawn shows, in frames.
fn clock() -> Option<f64> {
    if !interp::scroll_blends() {
        return None;
    }
    interp::amount().map(|t| interp::frame() as f64 + f64::from(t))
}

fn corner(rect: &Rectangle<Twips>) -> (Twips, Twips) {
    (rect.x_min, rect.y_min)
}

fn size(rect: &Rectangle<Twips>) -> (Twips, Twips) {
    (rect.width(), rect.height())
}

impl View {
    fn new(rect: &Rectangle<Twips>, clock: f64) -> Self {
        Self {
            rect: rect.clone(),
            motion: Default::default(),
            started: clock,
            last: clock,
            scrolled: f64::NEG_INFINITY,
            vertical: true,
            strips: Vec::new(),
            rows: Vec::new(),
            content: None,
            kept: 0,
        }
    }

    fn motion_at(&self, clock: f64) -> (Motion, Motion) {
        let frames = (clock - self.started).max(0.0);
        (self.motion.0.after(frames), self.motion.1.after(frames))
    }

    /// The corner it's drawn with at `clock`.
    fn at(&self, clock: f64) -> (Twips, Twips) {
        let ((x, y), motion) = (corner(&self.rect), self.motion_at(clock));
        (x + motion.0.twips(), y + motion.1.twips())
    }

    /// Along the way it's scrolled.
    fn along(&self, (x, y): (Twips, Twips)) -> Twips {
        if self.vertical { y } else { x }
    }

    /// It has been scrolled to `rect` (of the same size) since it was last drawn; `rows` are in
    /// it now.
    fn scroll(&mut self, rect: &Rectangle<Twips>, rows: &[Row]) {
        interp::note_scroll();
        let start_of_frame = interp::frame() as f64;
        let began = self.last.max(start_of_frame);
        let lately = began - self.scrolled <= SCROLLED_LATELY;
        let (at, motion) = (self.at(began), self.motion_at(began));
        let (old, new) = (corner(&self.rect), corner(rect));
        self.rect = rect.clone();
        self.started = began;
        self.scrolled = began;
        self.kept = 0;
        if let Some(skip) = self.glide(at, old, new, rows, lately) {
            let skip = if self.vertical {
                (Twips::ZERO, skip)
            } else {
                (skip, Twips::ZERO)
            };
            self.motion.0 = motion.0.onwards(new.0 - old.0 - skip.0);
            self.motion.1 = motion.1.onwards(new.1 - old.1 - skip.1);
        } else {
            self.motion = Default::default();
            self.strips.clear();
        }
    }

    /// Whether it can glide from `at` to `new` (it was scrolled to `old` until now, and `rows`
    /// are there now); then `strips` are what it needs for that, and it counts as drawn that
    /// much further along (see `skip`). `lately`: it was being scrolled already.
    fn glide(
        &mut self,
        at: (Twips, Twips),
        old: (Twips, Twips),
        new: (Twips, Twips),
        rows: &[Row],
        lately: bool,
    ) -> Option<Twips> {
        let there: HashSet<&Row> = rows.iter().collect();
        let lost = !self.rows.iter().all(|row| there.contains(row));
        if !lost && self.strips.is_empty() {
            let far = (new.0 - at.0).to_pixels().hypot((new.1 - at.1).to_pixels());
            return (far <= SCROLL_PX).then_some(Twips::ZERO);
        }
        let vertical = at.0 == new.0 && old.0 == new.0;
        if !(vertical || at.1 == new.1 && old.1 == new.1) {
            return None;
        }
        if vertical != self.vertical && !self.strips.is_empty() {
            return None;
        }
        self.vertical = vertical;
        let long = self.along(size(&self.rect));
        let (at, old, new) = (self.along(at), self.along(old), self.along(new));
        let row = self.row(long);
        if lost && self.filled_anew(&there, (old.max(new), old.min(new) + long), row) {
            return None;
        }
        // What was in it until now. (Without strips, all it showed on the way it was on was
        // there.)
        let known = if self.strips.is_empty() {
            (at.min(old), at.max(old) + long)
        } else {
            (old, old + long)
        };
        let content = self.content.clone()?;
        self.strips.push(Strip {
            range: known,
            known,
            content,
        });
        let skip = skip(new - old, long, row);
        if skip != Twips::ZERO {
            if !lately {
                return None;
            }
            for strip in &mut self.strips {
                strip.shift(skip, vertical);
            }
        }
        let at = at + skip;
        if (new - at).to_pixels().abs() > SCROLL_PX.max(3.0 * long.to_pixels()) {
            return None;
        }
        self.cover(if at < new {
            (at, new)
        } else {
            (new + long, at + long)
        })
        .then_some(skip)
    }

    /// How far its rows are apart (if they aren't rows: the least there is).
    fn row(&self, long: Twips) -> Twips {
        let least = Twips::new(1);
        let mut places: Vec<Twips> = self
            .rows
            .iter()
            .map(|&(_, x, y)| self.along((x, y)))
            .collect();
        places.sort_unstable();
        let gaps = places.windows(2).map(|pair| pair[1] - pair[0]);
        gaps.filter(|&gap| gap > Twips::ZERO)
            .min()
            .filter(|&gap| gap < long)
            .unwrap_or(least)
    }

    /// Whether none of the rows that can be seen both before and after (they're in `both`) is
    /// the same: it was filled with something else (another tab), which is no scrolling.
    fn filled_anew(&self, there: &HashSet<&Row>, both: (Twips, Twips), row: Twips) -> bool {
        let mut seen = self.rows.iter().filter(|&&(_, x, y)| {
            let at = self.along((x, y));
            at >= both.0 && at + row <= both.1
        });
        let mut any = false;
        let stayed = seen.any(|row| {
            any = true;
            there.contains(row)
        });
        any && !stayed
    }

    /// Chooses the strips that show `need`, and what of it. Whether they can.
    fn cover(&mut self, need: (Twips, Twips)) -> bool {
        let mut chosen = Vec::new();
        let mut reached = need.0;
        while reached < need.1 {
            let furthest = (self.strips.iter())
                .filter(|strip| strip.known.0 <= reached && reached < strip.known.1)
                .max_by_key(|strip| strip.known.1);
            let Some(strip) = furthest else {
                return false;
            };
            let end = strip.known.1.min(need.1);
            chosen.push(Strip {
                range: (reached, end),
                ..strip.clone()
            });
            reached = end;
        }
        self.strips = chosen;
        true
    }
}

/// A window that is `long` was scrolled by `by`. If that's further than it is long, nobody ever
/// saw what is in between, and this much of the way is left out: what it showed is moved up
/// against what it shows now, so that its rows (that far apart) go on evenly.
fn skip(by: Twips, long: Twips, row: Twips) -> Twips {
    let far = Twips::new(by.get().abs());
    if far <= long {
        return Twips::ZERO;
    }
    let near = long - Twips::new((long - far).get().rem_euclid(row.get()));
    if by > Twips::ZERO {
        far - near
    } else {
        near - far
    }
}

impl Window {
    /// The state, taken out. In a dry walk (see `interp`): a copy of it.
    fn take(&self) -> Option<Box<View>> {
        let view = self.0.take();
        if interp::dry() {
            self.0.set(view.clone());
        }
        view
    }

    /// Turu: as if it was never drawn.
    pub(super) fn forget(&self) {
        self.0.set(None);
    }

    /// Turu: a window that shows `commands`.
    #[cfg(test)]
    pub(super) fn show_for_test(&self, commands: Vec<Command>) {
        let mut view = View::new(&Rectangle::default(), 0.0);
        view.content = Some(Content {
            matrix: Matrix::IDENTITY,
            commands: commands.into(),
        });
        self.0.set(Some(Box::new(view)));
    }

    fn put(&self, view: Option<Box<View>>) {
        if !interp::dry() {
            self.0.set(view);
        }
    }

    /// The corner `rect` (the real one) is drawn with right now.
    pub(super) fn peek(&self, rect: &Rectangle<Twips>) -> (Twips, Twips) {
        let Some(clock) = clock() else {
            return corner(rect);
        };
        let view = self.0.take();
        let at = view
            .as_ref()
            .filter(|view| view.rect == *rect)
            .map(|view| view.at(clock));
        self.0.set(view);
        at.unwrap_or(corner(rect))
    }

    /// It's drawn now, with `rect`. `drawn_before`: it was in the frame before as well. `None`
    /// without interpolation.
    pub(super) fn draw(
        &self,
        rect: &Rectangle<Twips>,
        drawn_before: bool,
        rows: impl FnOnce() -> Vec<Row>,
    ) -> Option<Glide> {
        let clock = clock()?;
        let mut view = self
            .take()
            .filter(|view| drawn_before && size(&view.rect) == size(rect))
            .unwrap_or_else(|| Box::new(View::new(rect, clock)));
        if view.rect != *rect {
            view.scroll(rect, &rows());
        }
        view.last = clock;
        let (at, to) = (view.at(clock), corner(rect));
        if at == to {
            view.motion = Default::default();
            view.strips.clear();
        } else {
            interp::note_blend();
        }
        // (Testing, the exporter's `mugsweep`: where windows are drawn.)
        #[cfg(feature = "aqw_shop")]
        if !interp::dry() && std::env::var_os("MUGSWEEP_WINDOWS").is_some() {
            let (at, to) = (at.1.to_pixels(), to.1.to_pixels());
            println!("WINDOW {clock:.4} {at:.2} {to:.2} {}", view.strips.len());
        }
        let glide = Glide {
            corner: at,
            far: if at == to {
                Default::default()
            } else {
                (view.motion.0.twips(), view.motion.1.twips())
            },
            vertical: view.vertical,
            start: view.along(to),
            strips: view.strips.clone(),
        };
        self.put(Some(view));
        Some(glide)
    }

    /// What was just drawn in it (with `matrix`, from its coordinates to the target's) is kept,
    /// once a frame, for when it's scrolled. `commands`: `None` if they can't be used for that.
    pub(super) fn keep(
        &self,
        matrix: Matrix,
        commands: Option<&[Command]>,
        rows: impl FnOnce() -> Vec<Row>,
    ) {
        if interp::dry() || clock().is_none() {
            return;
        }
        let Some(mut view) = self.0.take() else {
            return;
        };
        let (width, height) = size(&view.rect);
        if view.kept != interp::frame() && width.min(height).to_pixels() >= SMALLEST_LIST_PX {
            view.kept = interp::frame();
            view.rows = rows();
            view.content = commands
                .filter(|commands| commands.len() <= MOST_COMMANDS)
                .map(|commands| Content {
                    matrix,
                    commands: commands.into(),
                });
        }
        self.0.set(Some(view));
    }
}

/// Whether a window whose object is drawn with `matrix` can be cut into parts (`Glide::parts`).
pub(super) fn upright(matrix: &Matrix) -> bool {
    matrix.b == 0.0 && matrix.c == 0.0 && matrix.a > 0.0 && matrix.d > 0.0
}

impl Glide {
    /// Whether it's drawn in parts: something it shows isn't there any more.
    pub(super) fn has_strips(&self) -> bool {
        !self.strips.is_empty()
    }

    /// Where the part `range` of the window is drawn (what a rectangle of 1 x 1 is drawn with),
    /// if any of it can be seen. `matrix`: the window's object's, `long`, `wide`: its size.
    ///
    /// Two parts that meet have the very same edge there, so nothing is drawn twice, or not at
    /// all.
    fn part(&self, matrix: &Matrix, size: (f64, f64), range: (Twips, Twips)) -> Option<Matrix> {
        let (scale, origin, drawn, long) = if self.vertical {
            (
                f64::from(matrix.d),
                matrix.ty.to_pixels(),
                self.corner.1,
                size.1,
            )
        } else {
            (
                f64::from(matrix.a),
                matrix.tx.to_pixels(),
                self.corner.0,
                size.0,
            )
        };
        let edge = |at: Twips| {
            let place = origin + (at - drawn).to_pixels() * scale;
            Twips::from_pixels(place.clamp(origin, origin + long * scale)).to_pixels()
        };
        let (from, to) = (edge(range.0), edge(range.1));
        if from >= to {
            return None;
        }
        let mut part = *matrix;
        if self.vertical {
            part.a = matrix.a * size.0 as f32;
            part.d = (to - from) as f32;
            part.ty = Twips::from_pixels(from);
        } else {
            part.a = (to - from) as f32;
            part.d = matrix.d * size.1 as f32;
            part.tx = Twips::from_pixels(from);
        }
        Some(part)
    }

    /// Where what is still there is drawn (see `part`).
    pub(super) fn rest(&self, matrix: &Matrix, size: (f64, f64)) -> Option<Matrix> {
        let long = if self.vertical { size.1 } else { size.0 };
        self.part(
            matrix,
            size,
            (self.start, self.start + Twips::from_pixels(long)),
        )
    }

    /// Draws what isn't there any more, each in its part of the window.
    pub(super) fn draw_strips(&self, matrix: &Matrix, size: (f64, f64), into: &mut CommandList) {
        use ruffle_render::commands::CommandHandler;
        let content = *matrix * Matrix::translate(-self.corner.0, -self.corner.1);
        for strip in &self.strips {
            let was = strip.content.matrix;
            // (The window was resized in the meantime.)
            if (was.a, was.b, was.c, was.d) != (content.a, content.b, content.c, content.d) {
                continue;
            }
            let Some(part) = self.part(matrix, size, strip.range) else {
                continue;
            };
            into.push_mask();
            into.draw_rect(swf::Color::WHITE, part);
            into.activate_mask();
            let by = (content.tx - was.tx, content.ty - was.ty);
            into.commands
                .extend(strip.content.commands.iter().filter_map(|c| moved(c, by)));
            into.deactivate_mask();
            into.draw_rect(swf::Color::WHITE, part);
            into.pop_mask();
        }
    }
}

/// `command` drawn that far from its place. `None`: a shape that was still being made when it
/// was kept.
fn moved(command: &Command, by: (Twips, Twips)) -> Option<Command> {
    let list = |list: &CommandList| {
        let mut list = list.clone();
        list.commands = list.commands.iter().filter_map(|c| moved(c, by)).collect();
        list
    };
    if let Command::RenderShape { shape, .. } = command
        && super::graphic::deferred_shapes::is_placeholder(shape)
    {
        return None;
    }
    let mut command = command.clone();
    match &mut command {
        Command::RenderBitmap { transform, .. }
        | Command::RenderStage3D { transform, .. }
        | Command::RenderShape { transform, .. } => {
            transform.matrix.tx += by.0;
            transform.matrix.ty += by.1;
        }
        Command::DrawRect { matrix, .. }
        | Command::DrawLine { matrix, .. }
        | Command::DrawLineRect { matrix, .. } => {
            matrix.tx += by.0;
            matrix.ty += by.1;
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => {
            *maskee_commands = list(maskee_commands);
            *mask_commands = list(mask_commands);
        }
        Command::Blend(commands, _) => *commands = list(commands),
        Command::PushMask | Command::ActivateMask | Command::DeactivateMask | Command::PopMask => {}
    }
    Some(command)
}

#[cfg(test)]
mod tests {
    use super::*;
    use swf::Color;

    fn px(px: f64) -> Twips {
        Twips::from_pixels(px)
    }

    /// A list window of 200 x 100, scrolled to `y`.
    fn at(y: f64) -> Rectangle<Twips> {
        Rectangle {
            x_min: px(0.0),
            x_max: px(200.0),
            y_min: px(y),
            y_max: px(y + 100.0),
        }
    }

    /// The rows of 20 px that can be seen in it (which use the same objects again).
    fn rows(y: f64) -> Vec<Row> {
        let first = (y / 20.0).floor() as i32;
        let last = ((y + 100.0) / 20.0).ceil() as i32;
        (first..last)
            .map(|row| {
                (
                    row.rem_euclid(6) as usize,
                    px(0.0),
                    px(f64::from(row) * 20.0),
                )
            })
            .collect()
    }

    /// Its content as it's drawn: a rectangle for each row, its number as the colour.
    fn content(y: f64, matrix: Matrix) -> Vec<Command> {
        let row = |row: &Row| Command::DrawRect {
            color: Color::from_rgb((row.2.to_pixels() / 20.0) as u32, 255),
            matrix: matrix * Matrix::create_box(200.0, 20.0, row.1, row.2),
        };
        rows(y).iter().map(row).collect()
    }

    /// Draws the window scrolled to `y` as the walk does, the object at (10, 30); which rows
    /// can be seen where: (row, from, to) on the target, from the top.
    fn draw(window: &Window, y: f64, before: bool) -> Vec<(u32, f64, f64)> {
        let object = Matrix::translate(px(10.0), px(30.0));
        let size = (200.0, 100.0);
        let glide = window
            .draw(&at(y), before, || rows(y))
            .expect("interpolation is on");
        let matrix = object * Matrix::translate(-glide.corner.0, -glide.corner.1);
        let commands = content(y, matrix);
        window.keep(matrix, Some(&commands), || rows(y));
        let mut list = CommandList::new();
        glide.draw_strips(&object, size, &mut list);
        let whole = object * Matrix::scale(200.0, 100.0);
        let rest = if glide.has_strips() {
            glide.rest(&object, size)
        } else {
            Some(whole)
        };
        let mut parts = vec![(rest, commands)];
        let mut mask = None;
        for command in list.commands {
            match command {
                Command::PushMask => mask = Some(None),
                Command::ActivateMask => parts.push((mask.take().flatten(), Vec::new())),
                Command::DeactivateMask => mask = Some(None),
                Command::PopMask => mask = None,
                Command::DrawRect { matrix, .. } if mask.is_some() => mask = Some(Some(matrix)),
                command => parts.last_mut().unwrap().1.push(command),
            }
        }
        let mut seen = Vec::new();
        for (mask, commands) in parts {
            let Some(mask) = mask else { continue };
            let (top, end) = (mask.ty.to_pixels(), mask.ty.to_pixels() + f64::from(mask.d));
            for command in commands {
                let Command::DrawRect { color, matrix } = command else {
                    unreachable!()
                };
                let from = matrix.ty.to_pixels();
                let (from, to) = (from.max(top), (from + f64::from(matrix.d)).min(end));
                if from < to && !same(from, to) {
                    seen.push((color.to_rgb(), from, to));
                }
            }
        }
        seen.sort_by(|a, b| a.1.total_cmp(&b.1));
        seen
    }

    /// (But for what `f32` can't tell.)
    fn same(a: f64, b: f64) -> bool {
        (a - b).abs() < 0.0001
    }

    /// What a list standing still at `y` shows (a row cut in two may be told in two parts).
    fn check(seen: &[(u32, f64, f64)], y: f64) {
        let mut reached = 30.0;
        for &(row, from, to) in seen {
            assert!(same(from, reached), "a hole, or drawn twice: {seen:?}");
            let place = 30.0 + f64::from(row) * 20.0 - y;
            let there = from >= place - 0.0001 && to <= place + 20.0001;
            assert!(there, "row {row} not in its place at {y}: {seen:?}");
            reached = to;
        }
        assert!(same(reached, 130.0), "{seen:?}");
    }

    /// Interpolation as it is at `t` of the way through `frame`.
    fn moment(frame: u64, t: f32) {
        interp::test_moment(frame, Some(t));
    }

    /// Where the window's upper edge is drawn.
    fn drawn(window: &Window, y: f64) -> f64 {
        window.peek(&at(y)).1.to_pixels()
    }

    /// Whatever the window shows, there is no hole in it, and its rows are 20 px apart (but
    /// where `seams` parts of it meet: a row there may be half of one and half of another).
    fn whole(seen: &[(u32, f64, f64)], seams: usize) {
        let edge = |a: f64, b: f64| (a - b).abs() < 0.06;
        assert!(
            edge(seen.first().unwrap().1, 30.0) && edge(seen.last().unwrap().2, 130.0),
            "{seen:?}"
        );
        for pair in seen.windows(2) {
            assert!(edge(pair[0].2, pair[1].1), "{seen:?}");
        }
        // (A row cut in two may be told in two parts.)
        let starts: Vec<f64> = seen
            .windows(2)
            .filter(|p| p[0].0 != p[1].0)
            .map(|p| p[1].1)
            .collect();
        let off = |start: f64, grid: f64| {
            let off = (start - grid).rem_euclid(20.0);
            off.min(20.0 - off) > 0.06
        };
        let least = starts
            .iter()
            .map(|&grid| starts.iter().filter(|&&start| off(start, grid)).count());
        assert!(least.min().unwrap() <= seams, "{seen:?}");
    }

    /// Plays `scrolls` (where it is scrolled to in each frame, and how far through that), 12
    /// pictures a frame; where the window was drawn in each. Rows are in their places as long as
    /// `far` is false.
    fn play(from: f64, scrolls: &[(f64, f64)], frames: usize, far: bool) -> Vec<f64> {
        let window = Window::default();
        moment(99, 1.0);
        draw(&window, from, true);
        let mut places = Vec::new();
        let (mut next, mut y) = (0, from);
        for picture in 0..frames * 12 {
            moment(100 + picture as u64 / 12, (picture % 12) as f32 / 12.0);
            while next < scrolls.len() && scrolls[next].0 * 12.0 <= picture as f64 + 0.001 {
                y = scrolls[next].1;
                next += 1;
            }
            let seen = draw(&window, y, true);
            let strips = window
                .0
                .take()
                .map(|view| (view.strips.len(), window.0.set(Some(view))).0);
            assert!(strips.unwrap() <= 4);
            whole(&seen, if far { strips.unwrap() } else { 0 });
            let place = drawn(&window, y);
            if !far {
                for &(row, from, to) in &seen {
                    let row = 30.0 + f64::from(row) * 20.0 - place;
                    assert!(from >= row - 0.06 && to <= row + 20.06, "{place}: {seen:?}");
                }
            }
            places.push(place);
        }
        assert_eq!(*places.last().unwrap(), y);
        assert!(window.0.take().unwrap().strips.is_empty());
        interp::test_moment(0, None);
        places
    }

    #[test]
    fn a_window_glides_and_shows_what_was_taken_out() {
        // At the start of a frame, or in the middle of it.
        for when in [0.0, 0.5] {
            let places = play(100.0, &[(when, 160.0)], 9, false);
            assert!(
                places
                    .windows(2)
                    .all(|pair| pair[0] <= pair[1] && pair[1] - pair[0] < 4.0)
            );
            let after = |frames: f64| places[((when + frames) * 12.0) as usize];
            assert!((125.0..135.0).contains(&after(1.4)), "{}", after(1.4));
            assert!(after(5.0) > 158.0 && after(8.0) == 160.0);
            let back = play(160.0, &[(when, 100.0)], 9, false);
            assert!(
                places
                    .iter()
                    .zip(&back)
                    .all(|(a, b)| (a - 100.0 - (160.0 - b)).abs() < 0.11)
            );
        }
    }

    #[test]
    fn a_dragged_list_moves_evenly() {
        // 0.7, 1.3 and 2.4 pixels of the bar a frame, each 25 pixels of the list.
        for bar in [0.7, 1.3, 2.4] {
            for down in [true, false] {
                let place = |frame: i32| {
                    let far = (f64::from(frame) * bar).round() * 25.0;
                    if down { far } else { 2000.0 - far }
                };
                let drags: Vec<(f64, f64)> = (0..30).map(|n| (f64::from(n), place(n))).collect();
                let places = play(place(0), &drags, 40, false);
                let speed = bar * 25.0 / 12.0;
                for pair in places[8 * 12..29 * 12].windows(2) {
                    let moved = (pair[1] - pair[0]).abs();
                    assert!(
                        moved > 0.4 * speed && moved < 1.6 * speed,
                        "{bar}: {moved} of {speed}"
                    );
                }
            }
        }
    }

    #[test]
    fn scrolled_every_which_way() {
        let mut seed = 0x1234_5678_9ABC_DEF1_u64;
        let mut random = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n
        };
        for _ in 0..300 {
            let (mut y, mut when) = (1000.0, 0.0);
            let mut scrolls = Vec::new();
            for _ in 0..20 {
                when += [0.1, 0.1, 0.3, 1.0, 1.0, 1.0, 2.5][random(7) as usize];
                y += f64::from(random(33) as i32 - 16) * 5.0;
                scrolls.push((when, y));
            }
            let places = play(1000.0, &scrolls, when as usize + 14, false);
            // It never jumps (300 px behind, it does 11 px a picture).
            assert!(
                places
                    .windows(2)
                    .all(|pair| (pair[1] - pair[0]).abs() < 12.0)
            );
        }
    }

    #[test]
    fn dragged_quickly_what_was_seen_leaves_and_the_new_follows() {
        for by in [110.0, 250.0, 333.0, -110.0, -250.0] {
            // (It's being dragged already.)
            let mut drags = vec![(0.0, 9020.0)];
            drags.extend((1..12).map(|n| (f64::from(n), 9020.0 + f64::from(n) * by)));
            let places = play(9000.0, &drags, 24, true);
            // Where it's drawn is told from the end of the way: what's left out is no movement.
            let still = places[24..12 * 12]
                .windows(2)
                .filter(|pair| pair[0] == pair[1])
                .count();
            assert_eq!(still, 0, "{by}");
        }
        // Not being scrolled, it jumps.
        let places = play(9000.0, &[(1.0, 9250.0)], 3, true);
        assert_eq!(places[12], 9250.0);
        // What is left out: the rows go on evenly, and as much as can be is seen.
        let skipped = |by: f64| skip(px(by), px(100.0), px(20.0)).to_pixels();
        assert_eq!([100.0, 110.0, 250.0].map(skipped), [0.0, 20.0, 160.0]);
        assert_eq!([-100.0, -110.0, -250.0].map(skipped), [0.0, -20.0, -160.0]);
    }

    #[test]
    fn it_jumps_when_it_was_filled_anew_or_cannot_be_drawn() {
        let window = Window::default();
        moment(70, 1.0);
        draw(&window, 60.0, true);
        // Another tab: other rows, from the start.
        moment(71, 0.5);
        let others = || {
            rows(0.0)
                .iter()
                .map(|row| (row.0 + 100, row.1, row.2))
                .collect()
        };
        let glide = window.draw(&at(0.0), true, others).unwrap();
        assert!(glide.corner == (px(0.0), px(0.0)) && !glide.has_strips());
        // It wasn't on the stage in the frame before.
        let window = Window::default();
        moment(70, 1.0);
        draw(&window, 0.0, true);
        moment(71, 0.5);
        check(&draw(&window, 40.0, false), 40.0);
        // Too much is in it to be drawn twice.
        for count in [MOST_COMMANDS, MOST_COMMANDS + 1] {
            let window = Window::default();
            moment(80, 1.0);
            window.draw(&at(0.0), true, || rows(0.0));
            window.keep(
                Matrix::IDENTITY,
                Some(&vec![Command::PushMask; count]),
                || rows(0.0),
            );
            moment(81, 0.5);
            let glide = window.draw(&at(40.0), true, || rows(40.0)).unwrap();
            assert_eq!(glide.corner.1 == px(40.0), count > MOST_COMMANDS);
            assert_eq!(glide.has_strips(), count == MOST_COMMANDS);
        }
        interp::test_moment(0, None);
        // Without interpolation nothing is kept.
        let window = Window::default();
        assert!(window.draw(&at(0.0), true, || unreachable!()).is_none());
        assert!(window.0.take().is_none());
    }
}
