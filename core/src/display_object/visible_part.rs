//! AQW build: of a big filtered object that is redrawn all the time, only what can be seen is
//! drawn.
//!
//! An object with filters (or `cacheAsBitmap`) is drawn into a picture of its own as big as the
//! object, however much of it is outside the window. That is right for one that only moves: its
//! picture is drawn once. But an effect whose contents move is drawn again in every picture,
//! with its filters over all of it. /elegyofmadness has two spinning rings of 900 and 1,100
//! stage pixels a side, with a glow and a blur: half of them is above and below the stage.
//!
//! What the filters draw at a pixel depends on what is around it, as far as they reach. So the
//! picture is cut to the window plus that reach. It keeps its pixel grid and its own edges, so
//! each pixel that is left is made from the same pixels as before. The parts are only cut from
//! pictures that were drawn again in each of the last frames, and that lose a good deal of
//! their size. When the object then moves without being redrawn and more of it comes into view,
//! it is drawn again, whole; after a few of those it stays whole.
//!
//! Bitmaps, text fields and cached objects are placed at whole pixels, and half a pixel is
//! rounded away from zero, or to an even one: another way in the part than in the whole. So
//! what is drawn into a part is rounded where it would be in the whole (see `snapped`).
//!
//! `RUFFLE_NO_VISIBLE_PART` turns it off, for comparisons.

use ruffle_render::bitmap::PixelSnapping;
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use std::cell::Cell;
use swf::{Point, Twips};

thread_local! {
    /// Where the part being drawn into starts in its picture (0, 0 for a whole one, and for
    /// the window).
    static ORIGIN: Cell<Point<i32>> = const { Cell::new(Point { x: 0, y: 0 }) };
}

/// A picture's part starting at `origin` is drawn into from now on. Returns the last one's.
pub(super) fn enter(origin: Point<i32>) -> Point<i32> {
    ORIGIN.replace(origin)
}

/// Rounds a matrix's place to whole pixels with `snap` as if the picture it's in was drawn
/// whole. `own`: where the part of the object itself that is placed starts.
pub(crate) fn snapped(matrix: &mut Matrix, own: Point<i32>, snap: impl FnOnce(&mut Matrix)) {
    let origin = ORIGIN.get();
    let (x, y) = (
        Twips::from_pixels_i32(origin.x - own.x),
        Twips::from_pixels_i32(origin.y - own.y),
    );
    matrix.tx += x;
    matrix.ty += y;
    snap(matrix);
    matrix.tx -= x;
    matrix.ty -= y;
}

/// `snapped` for a bitmap that the renderer will place by itself (which leaves a whole pixel as
/// it is): nothing to do unless a part is drawn into.
pub(crate) fn snap_bitmap(matrix: &mut Matrix, snapping: PixelSnapping) {
    if ORIGIN.get() != Point::new(0, 0) {
        snapped(matrix, Point::new(0, 0), |matrix| snapping.apply(matrix));
    }
}

/// Smaller pictures than this (in pixels) stay whole.
const MIN_AREA: u64 = 300_000;
/// How many frames in a row it was drawn again in before it is cut.
const FRAMES: u8 = 3;
/// How often more of it may come into view before it stays whole.
const MISSES: u8 = 3;

fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_VISIBLE_PART").is_none())
}

/// Where a picture is seen: its top left corner in the pixels of what it's drawn into, and the
/// size of that.
#[derive(Clone, Copy, Debug)]
pub(super) struct View {
    pub corner: (f64, f64),
    pub window: (u32, u32),
}

/// The part of a picture `full` pixels in size that was drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Part {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    full: (u32, u32),
}

impl Part {
    pub(super) fn origin(part: Option<Self>) -> Point<i32> {
        part.map_or(Point::new(0, 0), |part| {
            Point::new(part.x as i32, part.y as i32)
        })
    }

    /// Whether everything that is needed in `view` is in it.
    pub(super) fn covers(&self, view: View, filters: &[Filter]) -> bool {
        let Some(reach) = reach(filters) else {
            return false;
        };
        let inside = |(from, to): (u32, u32), start: u32, size: u32| {
            from >= to || (from >= start && to <= start + size)
        };
        let x = needed(view.corner.0, self.full.0, view.window.0, reach.0);
        let y = needed(view.corner.1, self.full.1, view.window.1, reach.1);
        // (Out of view one way is out of view.)
        x.0 >= x.1
            || y.0 >= y.1
            || (inside(x, self.x, self.width) && inside(y, self.y, self.height))
    }
}

/// What is known of an object's last redraws.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct History {
    /// The SWF frame of the last one, and how many frames in a row there was one before it.
    frame: u64,
    in_a_row: u8,
    misses: u8,
}

impl History {
    /// More of it came into view than was drawn.
    pub(super) fn missed(&mut self) {
        self.in_a_row = 0;
        self.misses = self.misses.saturating_add(1);
    }

    /// It is drawn again in SWF frame `frame`. Returns the part of it to draw; `None`: all.
    /// (A movie at a lower rate than the stage's skips frames, so every second one will do.)
    pub(super) fn redraw(
        &mut self,
        frame: u64,
        full: (u32, u32),
        view: Option<View>,
        filters: &[Filter],
    ) -> Option<Part> {
        match frame.wrapping_sub(self.frame) {
            0 => {}
            1 | 2 => self.in_a_row = self.in_a_row.saturating_add(1),
            _ => self.in_a_row = 0,
        }
        self.frame = frame;
        if self.in_a_row < FRAMES || self.misses >= MISSES || !enabled() {
            return None;
        }
        part(full, view?, filters)
    }
}

fn part(full: (u32, u32), view: View, filters: &[Filter]) -> Option<Part> {
    let area = u64::from(full.0) * u64::from(full.1);
    if area < MIN_AREA {
        return None;
    }
    let reach = reach(filters)?;
    let (x, width) = stepped(
        needed(view.corner.0, full.0, view.window.0, reach.0),
        full.0,
    );
    let (y, height) = stepped(
        needed(view.corner.1, full.1, view.window.1, reach.1),
        full.1,
    );
    // (Worth a texture of another size only when it saves at least a quarter.)
    (u64::from(width) * u64::from(height) * 4 <= area * 3).then_some(Part {
        x,
        y,
        width,
        height,
        full,
    })
}

/// From where to where a picture `size` pixels wide with its edge at `corner` is needed. Empty
/// if none of it can be seen.
fn needed(corner: f64, size: u32, window: u32, reach: f64) -> (u32, u32) {
    // (Two pixels more: it's placed at a whole pixel.)
    let from = (-corner - reach - 2.0).floor().clamp(0.0, f64::from(size));
    let to = (f64::from(window) - corner + reach + 2.0)
        .ceil()
        .clamp(0.0, f64::from(size));
    (from as u32, to as u32)
}

/// The needed stretch made a little longer, in steps (see `cache_texture_size`), so that an
/// object that turns keeps its textures. It stays inside the picture, whose own edges it keeps.
fn stepped((from, to): (u32, u32), size: u32) -> (u32, u32) {
    let length = to.saturating_sub(from).max(1);
    let step = (length.next_power_of_two() / 8).max(16);
    let length = (length.div_ceil(step) * step).min(size);
    (from.min(size - length), length)
}

/// How far from a pixel (each way, in x and y) what the filters draw there depends on.
/// `None`: not known, or not a distance. (The filters as scaled for the picture.)
fn reach(filters: &[Filter]) -> Option<(f64, f64)> {
    let blur = |x: f64, y: f64, passes: u8| {
        let one = |size: f64| {
            // Turu: (the renderer blurs no wider than this.)
            let size = size.min(255.0);
            if size <= 1.0 {
                return 0.0;
            }
            let reach = (((size - 1.0) / 2.0).ceil() + 1.0) * f64::from(passes);
            // Turu: without the running sums a wide blur is drawn smaller and stretched
            // again, which takes in up to 8 pixels more (see `blur_physical_margin_px`).
            if size > 24.0 { reach + 8.0 } else { reach }
        };
        (one(x), one(y))
    };
    let mut reach = (0.0, 0.0);
    for filter in filters {
        let ((x, y), distance) = match filter {
            Filter::ColorMatrixFilter(_) => ((0.0, 0.0), 0.0),
            Filter::BlurFilter(f) => (
                blur(f.blur_x.to_f64(), f.blur_y.to_f64(), f.num_passes()),
                0.0,
            ),
            Filter::GlowFilter(f) => (
                blur(f.blur_x.to_f64(), f.blur_y.to_f64(), f.num_passes()),
                0.0,
            ),
            Filter::DropShadowFilter(f) => (
                blur(f.blur_x.to_f64(), f.blur_y.to_f64(), f.num_passes()),
                f.distance.to_f64(),
            ),
            Filter::BevelFilter(f) => (
                blur(f.blur_x.to_f64(), f.blur_y.to_f64(), f.num_passes()),
                f.distance.to_f64(),
            ),
            Filter::GradientGlowFilter(f) => (
                blur(f.blur_x.to_f64(), f.blur_y.to_f64(), f.num_passes()),
                f.distance.to_f64(),
            ),
            _ => return None,
        };
        let distance = distance.abs().ceil();
        reach.0 += x + distance;
        reach.1 += y + distance;
    }
    Some(reach)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur(size: f32, passes: u8) -> Filter {
        Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(size),
            blur_y: swf::Fixed16::from_f32(size),
            flags: swf::BlurFilterFlags::from_passes(passes),
        })
    }

    fn view(x: f64, y: f64) -> View {
        View {
            corner: (x, y),
            window: (1920, 1080),
        }
    }

    /// What is drawn into a part lands on the pixel it has in the whole picture.
    #[test]
    fn half_pixels_round_as_in_the_whole_picture() {
        for origin in [Point::new(0, 0), Point::new(7, 582), Point::new(582, 7)] {
            for own in [Point::new(0, 0), Point::new(941, 30)] {
                for twips in [-5230, -30, -10, 0, 10, 11, 30, 5630, 11650] {
                    let place = |origin: Point<i32>, own: Point<i32>| Matrix {
                        tx: Twips::new(twips) + Twips::from_pixels_i32(own.x - origin.x),
                        ty: Twips::new(twips) + Twips::from_pixels_i32(own.y - origin.y),
                        ..Default::default()
                    };
                    let mut whole = place(Point::new(0, 0), Point::new(0, 0));
                    PixelSnapping::Always.apply(&mut whole);
                    let mut part = place(origin, own);
                    let outer = enter(origin);
                    snapped(&mut part, own, |m| PixelSnapping::Always.apply(m));
                    enter(outer);
                    let mut again = part;
                    PixelSnapping::Always.apply(&mut again);
                    assert_eq!(part, again);
                    assert_eq!(part.tx, whole.tx + Twips::from_pixels_i32(own.x - origin.x));
                    assert_eq!(part.ty, whole.ty + Twips::from_pixels_i32(own.y - origin.y));
                }
            }
        }
    }

    /// Drawn again in `frames` frames in a row.
    fn after(frames: u64, full: (u32, u32), at: View, filters: &[Filter]) -> Option<Part> {
        let mut history = History::default();
        (0..frames)
            .map(|n| history.redraw(100 + n, full, Some(at), filters))
            .last()
            .flatten()
    }

    #[test]
    fn only_what_is_redrawn_all_the_time_is_cut() {
        let filters = [blur(10.0, 2)];
        let (full, at) = ((2200, 2200), view(-120.0, -760.0));
        assert_eq!(after(3, full, at, &filters), None);
        let part = after(4, full, at, &filters).expect("a part");
        assert!(part.covers(at, &filters));
        // 760 px are above the window, 360 below it; the blur reaches 12.
        assert!(part.y <= 760 - 12 && part.y + part.height >= 760 + 1080 + 12);
        assert!(u64::from(part.width) * u64::from(part.height) * 4 <= 2200 * 2200 * 3);
        // A pause starts it over.
        let mut history = History::default();
        for n in [100, 101, 102, 110, 111, 112] {
            assert_eq!(history.redraw(n, full, Some(at), &filters), None);
        }
        assert!(history.redraw(113, full, Some(at), &filters).is_some());
    }

    /// Turu: a wide blur also needs the pixels its smaller picture is stretched from.
    #[test]
    fn a_wide_blur_reaches_further() {
        let one = |size, passes| reach(&[blur(size, passes)]).unwrap().0;
        assert_eq!(one(24.0, 2), 26.0);
        assert_eq!(one(25.0, 2), 34.0);
        assert_eq!(one(400.0, 1), one(255.0, 1));
        assert_eq!(one(1.0, 3), 0.0);
    }

    #[test]
    fn small_visible_and_unknown_ones_stay_whole() {
        let filters = [blur(10.0, 2)];
        assert_eq!(after(9, (400, 400), view(-200.0, -200.0), &filters), None);
        assert_eq!(after(9, (1500, 900), view(10.0, 10.0), &filters), None);
        let shader = [Filter::ConvolutionFilter(swf::ConvolutionFilter {
            num_matrix_rows: 1,
            num_matrix_cols: 1,
            matrix: vec![1.0],
            divisor: 1.0,
            bias: 0.0,
            default_color: swf::Color::BLACK,
            flags: swf::ConvolutionFilterFlags::empty(),
        })];
        assert_eq!(after(9, (2200, 2200), view(-120.0, -760.0), &shader), None);
    }

    #[test]
    fn it_keeps_the_pictures_own_edges_and_stays_inside() {
        let filters = [blur(20.0, 1)];
        for y in (-3000..1200).step_by(7) {
            let at = view(-50.0, f64::from(y));
            if let Some(part) = part((1700, 2900), at, &filters) {
                assert!(part.x + part.width <= 1700 && part.y + part.height <= 2900);
                assert!(part.covers(at, &filters), "{y}: {part:?}");
                let (from, to) = needed(at.corner.1, 2900, 1080, 11.0);
                assert!(from > 0 || to == 0 || part.y == 0);
                assert!(to < 2900 || from >= to || part.y + part.height == 2900);
            }
        }
    }

    #[test]
    fn what_comes_into_view_is_noticed() {
        let filters = [blur(10.0, 1)];
        let full = (2200, 2200);
        let part = part(full, view(-120.0, -760.0), &filters).expect("a part");
        assert!(part.covers(view(-118.0, -758.0), &filters) || part.y > 740);
        assert!(!part.covers(view(-120.0, -300.0), &filters));
        // Out of view, nothing is missing.
        assert!(part.covers(view(-120.0, -5000.0), &filters));
        let mut history = History::default();
        for _ in 0..3 {
            history.missed();
        }
        for n in 0..9 {
            assert_eq!(
                history.redraw(n, full, Some(view(-120.0, -760.0)), &filters),
                None
            );
        }
    }

    #[test]
    fn filters_add_up() {
        assert_eq!(reach(&[]), Some((0.0, 0.0)));
        // 11 px wide: 5 each way, and one for the fraction; three times.
        assert_eq!(reach(&[blur(11.0, 3)]), Some((18.0, 18.0)));
        assert_eq!(
            reach(&[blur(11.0, 3), blur(1.0, 3), blur(4.0, 1)]),
            Some((21.0, 21.0))
        );
    }
}
