use crate::avm1::{
    ActivationIdentifier as Avm1ActivationIdentifier, Object as Avm1Object, Value as Avm1Value,
};
use crate::avm2::{
    Activation as Avm2Activation, Avm2, Error as Avm2Error, LoaderInfoObject,
    Multiname as Avm2Multiname, Object as Avm2Object, StageObject as Avm2StageObject, TObject as _,
    Value as Avm2Value,
};
use crate::context::{RenderContext, UpdateContext};
use crate::drawing::Drawing;
use crate::prelude::*;
use crate::string::{AvmString, WString};
use crate::tag_utils::SwfMovie;
use crate::types::{Degrees, Percent};
use crate::vminterface::Instantiator;
use bitflags::bitflags;
use gc_arena::barrier::{Write, unlock};
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_macros::{enum_trait_object, istr};
use ruffle_render::perspective_projection::PerspectiveProjection;
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use ruffle_render::transform::{Transform, TransformStack};
use std::cell::{Cell, OnceCell, Ref, RefCell, RefMut};
use std::fmt::Debug;
use std::hash::Hash;
use std::num::NonZero;
use swf::{ColorTransform, Fixed8};

mod avm1_button;
mod avm2_button;
mod bitmap;
mod container;
mod edit_text;
pub(crate) mod graphic;
mod interactive;
pub mod interp;
mod loader_display;
mod morph_shape;
mod movie_clip;
pub mod pick_notes;
pub mod replay;
mod scroll_window;
pub mod self_check;
mod stage;
mod text;
mod text_line;
mod video;
pub(crate) mod visible_part;

use crate::avm1::Activation;
use crate::display_object::bitmap::BitmapWeak;
pub use crate::display_object::container::{
    DisplayObjectContainer, TDisplayObjectContainer, dispatch_added_event_only,
    dispatch_added_to_stage_event_only,
};
pub use avm1_button::{Avm1Button, ButtonState, ButtonTracking};
pub use avm2_button::Avm2Button;
pub use bitmap::{Bitmap, BitmapClass};
#[allow(unused)]
pub use edit_text::LayoutDebugBoxesFlag;
pub use edit_text::{AutoSizeMode, EditText, TextSelection};
pub use graphic::{Graphic, GraphicSymbol};
pub use interactive::{Avm2MousePick, InteractiveObject, TInteractiveObject};
pub use loader_display::LoaderDisplay;
pub use morph_shape::MorphShape;
pub use movie_clip::{
    GotoInfo, MovieClip, MovieClipHandle, MovieClipWeak, Scene, SpriteSymbol, StopOrPlay,
};
use ruffle_render::backend::{BitmapCacheEntry, RenderBackend};
use ruffle_render::bitmap::{BitmapInfo, PixelSnapping};
use ruffle_render::blend::ExtendedBlendMode;
use ruffle_render::commands::{CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::filters::Filter;
pub use stage::{Stage, StageAlign, StageDisplayState, StageScaleMode, WindowMode};
pub use text::{Text, TextSnapshot};
pub use text_line::TextLine;
pub use video::Video;

use self::loader_display::LoaderDisplayWeak;

/// If a `DisplayObject` is marked `cacheAsBitmap` (via tag or AS),
/// this struct keeps the information required to uphold that cache.
/// A cached Display Object must have its bitmap invalidated when
/// any "visual" change happens, which can include:
/// - Changing the rotation
/// - Changing the scale
/// - Changing the alpha
/// - Changing the color transform
/// - Any "visual" change to children, **including** position changes
///
/// Position changes to the cached Display Object does not regenerate the cache,
/// allowing Display Objects to move freely without being regenerated.
///
/// Flash isn't very good at always recognising when it should be invalidated,
/// and there's cases such as changing the blend mode which don't always trigger it.
///
#[derive(Clone, Debug, Default)]
pub struct BitmapCache {
    /// The `Matrix.a` value that was last used with this cache
    matrix_a: f32,
    /// The `Matrix.b` value that was last used with this cache
    matrix_b: f32,
    /// The `Matrix.c` value that was last used with this cache
    matrix_c: f32,
    /// The `Matrix.d` value that was last used with this cache
    matrix_d: f32,

    /// The width of the original bitmap, pre-filters
    source_width: u32,

    /// The height of the original bitmap, pre-filters
    source_height: u32,

    /// The offset used to draw the final bitmap (i.e. if a filter increases the size)
    draw_offset: Point<i32>,

    /// The current contents of the cache, if any. Values are post-filters.
    bitmap: Option<BitmapInfo>,

    /// Whether we warned that this bitmap was too large to be cached
    warned_for_oversize: bool,

    /// AQW build: sub-pixel phase (twips, 0..20) of the cache's top-left corner relative to the
    /// object's origin, fixed when first drawn (see `stabilize_cache_bounds`).
    aqw_phase: Option<(i32, i32)>,

    /// AQW build: the SWF frame the contents last changed in. With frame interpolation the
    /// contents move between frames, so the cache is redrawn on every draw of that frame.
    aqw_changed_frame: u64,

    /// AQW build: the SWF frame of the last draw of a picture that is in between two frames,
    /// 0 if the last draw wasn't one: its filters, or something in its contents (a transform,
    /// filters, a tween's ratio, those of the cached objects in them included), were drawn
    /// blended part of the way from the previous frame's (see `interp::note_blend`). In that
    /// frame its contents move: it's drawn in every picture. In a later frame it's drawn once
    /// more, where they've got to: the frame's last picture isn't at the end of the way (at
    /// 0.8 of it, the contents rested a fifth of their last step short), and a change made
    /// after it is first drawn, blended, in the next frame's pictures (after a timer moved a
    /// child at the end of a frame, the picture kept it a whole step short).
    aqw_moved_frame: u64,

    /// AQW build: what the picture was drawn from, for `RUFFLE_CACHE_VERIFY` (see
    /// `self_check`; empty without it).
    aqw_verify: self_check::Slot,

    /// AQW build: the part of the object `bitmap` is a picture of (`None`: all of it), and what
    /// is known of its last redraws (see `visible_part`).
    aqw_part: Option<visible_part::Part>,
    aqw_redraws: visible_part::History,

    /// Turu: true when this cache was created automatically for a settled subtree with many
    /// complex blends (e.g. Overlay), rather than by AS3 `cacheAsBitmap` or filters. Hidden from
    /// AS3's `cacheAsBitmap` getter and alpha-mask checks.
    auto_blend: bool,

    /// Turu: consecutive SWF frames an `auto_blend` cache had to redraw; drops the cache and
    /// enters cooldown if it reaches `AUTO_BLEND_MAX_REDRAW_STREAK` so animating clips don't
    /// thrash.
    auto_redraw_streak: u8,

    /// Turu: last SWF frame (`interp::frame()`) that evaluated `auto_redraw_streak`, so
    /// interpolated in-between pictures don't count multiple times per SWF frame.
    auto_last_frame: u64,

    /// Turu: last SWF frame (`interp::frame()`) an `auto_blend` cache was allocated or redrawn;
    /// once it stays clean for `AUTO_BLEND_STABLE_FRAMES`, thrash backoff resets.
    auto_clean_since: u64,
}

/// Turu: per-object settling and cooldown state for automatic complex-blend bitmap caching.
#[derive(Clone, Debug)]
struct AutoBlendState {
    settle: u8,
    cooldown: u16,
    thrash_count: u8,
    last_frame: u64,
    settle_matrix: Option<[f32; 4]>,
    /// Settled, but the wrong size for a cache with `settle_matrix`, and since when
    /// (`replay::from_now`; see `note_unfit`).
    unfit: Option<u32>,
}

impl Default for AutoBlendState {
    fn default() -> Self {
        Self {
            settle: 0,
            cooldown: 0,
            thrash_count: 0,
            last_frame: u64::MAX,
            settle_matrix: None,
            unfit: None,
        }
    }
}

impl AutoBlendState {
    fn reset_settle(&mut self) {
        self.settle = 0;
        self.settle_matrix = None;
        self.unfit = None;
    }

    /// The container settled in this frame (`record_eligible`) with linear transform `matrix`, and
    /// is too big (or empty) for a cache. It isn't measured again until something in it changes
    /// or it is drawn with another linear transform (see `is_unfit`).
    fn note_unfit(&mut self, matrix: [f32; 4]) {
        self.settle = 0;
        self.settle_matrix = Some(matrix);
        self.unfit = Some(replay::from_now());
    }

    /// Whether the container whose marks are `note` is still as it was at `note_unfit`. Not
    /// everything that changes a size gets to `reset_settle` (an AS3 `Shape`'s `graphics` doesn't
    /// invalidate), but all of it is marked for lean render. Without those marks it is only
    /// taken to be the same for `AUTO_BLEND_UNFIT_FRAMES`.
    fn is_unfit(&self, swf_frame: u64, matrix: [f32; 4], note: &replay::Note) -> bool {
        self.settle_matrix == Some(matrix)
            && self.unfit.is_some_and(|since| {
                if replay::lean_tracking() {
                    !note.inside_changed_since(since)
                } else {
                    swf_frame.saturating_sub(self.last_frame) < AUTO_BLEND_UNFIT_FRAMES
                }
            })
    }

    fn reset_backoff(&mut self) {
        self.thrash_count = 0;
    }

    fn enter_cooldown(&mut self, swf_frame: u64) {
        self.reset_settle();
        let shift = self.thrash_count.min(AUTO_BLEND_MAX_BACKOFF_SHIFT);
        self.cooldown = AUTO_BLEND_COOLDOWN_FRAMES << shift;
        self.thrash_count = self
            .thrash_count
            .saturating_add(1)
            .min(AUTO_BLEND_MAX_BACKOFF_SHIFT);
        self.last_frame = swf_frame;
    }

    /// Advances cooldown by at most one step per SWF frame. Returns true if the object is still
    /// in cooldown (so callers should keep walking it under `lean_render` until it exits).
    fn tick_cooldown(&mut self, swf_frame: u64) -> bool {
        if self.cooldown == 0 {
            return false;
        }
        if swf_frame != self.last_frame {
            self.cooldown -= 1;
            self.last_frame = swf_frame;
        }
        true
    }

    /// Records one eligible uncached render on `swf_frame` with linear transform `matrix`.
    /// Returns true when the container has settled for the required SWF frames
    /// (`AUTO_BLEND_SETTLE_FRAMES` for `>= AUTO_BLEND_THRESHOLD` complex blends,
    /// `AUTO_BLEND_LIMB_SETTLE_FRAMES` for the limb tier) without invalidation or linear
    /// transform changes.
    fn record_eligible(&mut self, swf_frame: u64, matrix: [f32; 4], complex_count: usize) -> bool {
        if swf_frame == self.last_frame {
            return false;
        }
        self.last_frame = swf_frame;
        self.unfit = None;
        if self.settle_matrix == Some(matrix) {
            self.settle = self.settle.saturating_add(1);
        } else {
            self.settle = 1;
            self.settle_matrix = Some(matrix);
        }
        if self.settle >= required_settle_frames(complex_count) {
            self.reset_settle();
            true
        } else {
            false
        }
    }
}

/// Turu: minimum complex blends (Overlay/HardLight/etc.) in a settled container's commands to
/// auto-cache it as a bitmap, collapsing dozens of per-frame backdrop copies and render passes
/// into one textured quad.
const AUTO_BLEND_THRESHOLD: usize = 4;
/// Turu: frames a qualifying container must render without invalidation before auto-caching.
const AUTO_BLEND_SETTLE_FRAMES: u8 = 2;
/// Turu: lower complex-blend threshold for individual settled limbs/parts (`2..4` complex
/// blends), paired with a stricter 4-SWF-frame settle window so short 2-3 frame effects never
/// cache while idle/translating outfit limbs do.
const AUTO_BLEND_LIMB_THRESHOLD: usize = 2;
const AUTO_BLEND_LIMB_SETTLE_FRAMES: u8 = 4;

fn required_settle_frames(complex_count: usize) -> u8 {
    if complex_count >= AUTO_BLEND_THRESHOLD {
        AUTO_BLEND_SETTLE_FRAMES
    } else {
        AUTO_BLEND_LIMB_SETTLE_FRAMES
    }
}
/// Turu: consecutive redraws before an auto-cached container drops its cache and backs off.
const AUTO_BLEND_MAX_REDRAW_STREAK: u8 = 4;
/// Turu: base frames to wait before re-evaluating an auto-cached container after thrashing.
const AUTO_BLEND_COOLDOWN_FRAMES: u16 = 30;
/// Turu: maximum power-of-two backoff shift for repeated auto-blend thrashing
/// (`30 -> 60 -> 120 -> 240 -> 480` SWF frames, ~20 s at 24 FPS) so continuously animating
/// clips don't oscillate in and out of bitmap caching every ~1.25 s.
const AUTO_BLEND_MAX_BACKOFF_SHIFT: u8 = 4;
/// Turu: SWF frames an `auto_blend` cache must stay clean before resetting thrash backoff.
const AUTO_BLEND_STABLE_FRAMES: u64 = 30;
/// Turu: SWF frames before a settled container that was the wrong size settles anew, where changes
/// in it aren't marked (see `AutoBlendState::is_unfit`).
const AUTO_BLEND_UNFIT_FRAMES: u64 = 30;
/// Turu: maximum width/height (pixels) eligible for auto blend caching.
const AUTO_BLEND_MAX_DIM: f64 = 1024.0;

/// Turu: whether a container drawn within `bounds` is of a size to be auto-cached.
fn auto_blend_size_fits(bounds: &Rectangle<Twips>) -> bool {
    let fits = |length: Twips| (1.0..=AUTO_BLEND_MAX_DIM).contains(&length.to_pixels().ceil());
    fits(bounds.width()) && fits(bounds.height())
}

/// Turu: auto blend caching is on by default unless `RUFFLE_NO_AUTO_BLEND_CACHE` is set.
fn auto_blend_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_AUTO_BLEND_CACHE").is_none())
}

fn is_complex_blend(mode: &RenderBlendMode) -> bool {
    matches!(
        mode,
        RenderBlendMode::Builtin(
            swf::BlendMode::Overlay
                | swf::BlendMode::HardLight
                | swf::BlendMode::Darken
                | swf::BlendMode::Lighten
                | swf::BlendMode::Difference
                | swf::BlendMode::Invert
        )
    )
}

fn is_unsafe_auto_blend(mode: &RenderBlendMode) -> bool {
    matches!(
        mode,
        RenderBlendMode::Shader(_)
            | RenderBlendMode::Builtin(swf::BlendMode::Alpha | swf::BlendMode::Erase)
    )
}

/// Turu: true when a cached display object's accumulated color transform makes its rendered bitmap
/// completely transparent (`a == 0` for every pixel in `bitmap.wgsl`) under a blend mode where a
/// transparent source is a no-op. Skipping cache rebuilds and draws avoids re-filtering invisible
/// objects (e.g. faded-out cape animations while walking).
fn is_transparent_cache_skippable(
    blend_mode: ExtendedBlendMode,
    color_transform: &ColorTransform,
) -> bool {
    color_transform.a_multiply == Fixed8::ZERO
        && color_transform.a_add == 0
        && !matches!(
            blend_mode,
            ExtendedBlendMode::Alpha | ExtendedBlendMode::Erase | ExtendedBlendMode::Shader
        )
}

/// Turu: physical maximum spread (in pixels) of `ruffle_render_wgpu`'s clamped 255-px box blur
/// kernel, plus a small margin for multi-scale downsample/upsample rounding.
fn blur_physical_margin_px(blur: swf::Fixed16, passes: u8) -> f64 {
    let full = blur.to_f64().clamp(0.0, 255.0);
    if full <= 1.0 || passes == 0 {
        return 0.0;
    }
    let radius = ((full - 1.0) * 0.5).ceil();
    // +8 px covers up to 8x multi-scale bilinear downsample/upsample rounding.
    f64::from(passes) * radius + 8.0
}

fn expand_rect_with_blur(
    source_rect: Rectangle<Twips>,
    blur_x: swf::Fixed16,
    blur_y: swf::Fixed16,
    passes: u8,
) -> Rectangle<Twips> {
    let x = Twips::from_pixels(blur_physical_margin_px(blur_x, passes));
    let y = Twips::from_pixels(blur_physical_margin_px(blur_y, passes));
    Rectangle {
        x_min: source_rect.x_min - x,
        x_max: source_rect.x_max + x,
        y_min: source_rect.y_min - y,
        y_max: source_rect.y_max + y,
    }
}

/// Turu: `rect` and the way to where a filter moves it (a shadow's `distance` and `angle`).
fn moved_blur_rect(
    mut rect: Rectangle<Twips>,
    distance: swf::Fixed16,
    angle: swf::Fixed16,
) -> Rectangle<Twips> {
    let (distance, angle) = (distance.to_f64(), angle.to_f64());
    let x = Twips::from_pixels(angle.cos() * distance);
    let y = Twips::from_pixels(angle.sin() * distance);
    if x < Twips::ZERO {
        rect.x_min += x;
    } else {
        rect.x_max += x;
    }
    if y < Twips::ZERO {
        rect.y_min += y;
    } else {
        rect.y_max += y;
    }
    rect
}

/// Turu: computes the render-cache destination rect for `filter`, intersecting
/// `Filter::calculate_dest_rect` with the physical maximum reach of `blur.rs`'s 255-px kernel so
/// large Retina/HiDPI blurs (e.g. `Blur(142, q=3)` scaled 2-3x) do not allocate 3-6 MP textures
/// full of guaranteed transparent padding. Leaves `swf::BlurFilter::calculate_dest_rect` intact
/// for AS3 `BitmapData.generateFilterRect`.
pub(crate) fn render_filter_dest_rect(
    filter: &Filter,
    source_rect: Rectangle<Twips>,
) -> Rectangle<Twips> {
    let base = filter.calculate_dest_rect(source_rect);
    if !source_rect.is_valid() || !base.is_valid() {
        return base;
    }
    let tight = match filter {
        Filter::BlurFilter(f) => {
            expand_rect_with_blur(source_rect, f.blur_x, f.blur_y, f.num_passes())
        }
        Filter::GlowFilter(f) => {
            expand_rect_with_blur(source_rect, f.blur_x, f.blur_y, f.num_passes())
        }
        Filter::DropShadowFilter(f) => moved_blur_rect(
            expand_rect_with_blur(source_rect, f.blur_x, f.blur_y, f.num_passes()),
            f.distance,
            f.angle,
        ),
        Filter::GradientGlowFilter(f) => moved_blur_rect(
            expand_rect_with_blur(source_rect, f.blur_x, f.blur_y, f.num_passes()),
            f.distance,
            f.angle,
        ),
        Filter::BevelFilter(f) => {
            let mut rect = expand_rect_with_blur(source_rect, f.blur_x, f.blur_y, f.num_passes());
            let distance = f.distance.to_f64();
            let angle = f.angle.to_f64();
            let x = Twips::from_pixels((angle.cos() * distance).abs());
            let y = Twips::from_pixels((angle.sin() * distance).abs());
            rect.x_min -= x;
            rect.x_max += x;
            rect.y_min -= y;
            rect.y_max += y;
            rect
        }
        _ => return base,
    };
    Rectangle {
        x_min: base.x_min.max(tight.x_min),
        x_max: base.x_max.min(tight.x_max),
        y_min: base.y_min.max(tight.y_min),
        y_max: base.y_max.min(tight.y_max),
    }
}

fn scan_auto_blend_commands(
    commands: &[ruffle_render::commands::Command],
    mask_stencil_depth: &mut u32,
    seen_base: &mut bool,
    complex_count: &mut usize,
    isolated_surface: bool,
) -> bool {
    use ruffle_render::commands::Command;
    for command in commands {
        match command {
            Command::PushMask | Command::DeactivateMask => {
                *mask_stencil_depth += 1;
            }
            Command::ActivateMask | Command::PopMask => {
                *mask_stencil_depth = mask_stencil_depth.saturating_sub(1);
            }
            Command::RenderShape { .. }
            | Command::RenderBitmap { .. }
            | Command::DrawRect { .. }
            | Command::DrawLine { .. }
            | Command::DrawLineRect { .. } => {
                if *mask_stencil_depth == 0 {
                    *seen_base = true;
                }
            }
            Command::RenderStage3D { .. } => return false,
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                let mut inner_depth = 0;
                let mut inner_base = false;
                let mut sub_count = 0usize;
                if !scan_auto_blend_commands(
                    &maskee_commands.commands,
                    &mut inner_depth,
                    &mut inner_base,
                    &mut sub_count,
                    true,
                ) {
                    return false;
                }
                inner_depth = 0;
                inner_base = false;
                if !scan_auto_blend_commands(
                    &mask_commands.commands,
                    &mut inner_depth,
                    &mut inner_base,
                    &mut sub_count,
                    true,
                ) {
                    return false;
                }
                if *mask_stencil_depth == 0 {
                    *complex_count += sub_count;
                }
            }
            Command::Blend(sub, mode) => {
                if is_unsafe_auto_blend(mode) {
                    return false;
                }
                // Turu: `Normal` and `Layer` render into an isolated transparent surface and
                // composite onto the parent with associative `over` blending, so their nested
                // complex blends count toward this container and any base draw inside them
                // backs subsequent blends.
                if matches!(
                    mode,
                    RenderBlendMode::Builtin(swf::BlendMode::Normal | swf::BlendMode::Layer)
                ) {
                    let mut sub_depth = 0;
                    let mut sub_base = false;
                    let mut sub_count = 0usize;
                    if !scan_auto_blend_commands(
                        &sub.commands,
                        &mut sub_depth,
                        &mut sub_base,
                        &mut sub_count,
                        true,
                    ) {
                        return false;
                    }
                    if *mask_stencil_depth == 0 {
                        *complex_count += sub_count;
                        if sub_base {
                            *seen_base = true;
                        }
                    }
                } else {
                    if *mask_stencil_depth == 0 {
                        if !isolated_surface && !*seen_base {
                            return false;
                        }
                        if is_complex_blend(mode) {
                            *complex_count += 1;
                        }
                    }
                    let mut sub_depth = 0;
                    let mut sub_base = false;
                    let mut sub_count = 0usize;
                    if !scan_auto_blend_commands(
                        &sub.commands,
                        &mut sub_depth,
                        &mut sub_base,
                        &mut sub_count,
                        true,
                    ) {
                        return false;
                    }
                    if *mask_stencil_depth == 0 {
                        *complex_count += sub_count;
                    }
                }
            }
        }
    }
    true
}

/// Turu: counts complex blends across `commands` (including inside `Layer`/`Normal` child
/// containers and nested blends) and checks that a non-mask normal base draw precedes the first
/// non-isolated backdrop blend (so flattening into a transparent cache texture doesn't lose
/// backdrop pixels) and that no Stage3D, Alpha, Erase, or Shader blend is present anywhere in the
/// subtree.
fn analyze_auto_blend_commands(commands: &[ruffle_render::commands::Command]) -> (usize, bool) {
    let mut mask_stencil_depth = 0;
    let mut seen_base = false;
    let mut complex_count = 0usize;
    if !scan_auto_blend_commands(
        commands,
        &mut mask_stencil_depth,
        &mut seen_base,
        &mut complex_count,
        false,
    ) {
        return (0, false);
    }
    (complex_count, seen_base)
}

fn auto_blend_object_eligible(
    this: DisplayObject<'_>,
    blend_mode: ExtendedBlendMode,
    color_transform: &ColorTransform,
) -> bool {
    blend_mode == ExtendedBlendMode::Normal
        && *color_transform == ColorTransform::IDENTITY
        && this.as_container().is_some()
        && this.as_stage().is_none()
        && !this.is_root()
        && this.parent().is_some_and(|p| p.as_stage().is_none())
        && this.masker().is_none()
        && this.maskee().is_none()
        && this.scroll_rect().is_none()
}

impl BitmapCache {
    /// Forcefully make this BitmapCache invalid and require regeneration.
    /// This should be used for changes that aren't automatically detected, such as children.
    pub fn make_dirty(&mut self) {
        // Setting the old transform to something invalid is a cheap way of making it invalid,
        // without reserving an extra field for.
        self.matrix_a = f32::NAN;
        self.aqw_changed_frame = interp::frame();
    }

    /// Turu: advances per-SWF-frame redraw/stability tracking for an `auto_blend` cache.
    /// Returns `(drop_with_cooldown, reset_backoff)`.
    fn record_auto_blend_frame(
        &mut self,
        swf_frame: u64,
        had_bitmap: bool,
        dirty: bool,
        shapes_pending: bool,
    ) -> (bool, bool) {
        if !self.auto_blend || swf_frame == self.auto_last_frame {
            return (false, false);
        }
        self.auto_last_frame = swf_frame;
        let was_stable = had_bitmap
            && self.auto_clean_since != u64::MAX
            && swf_frame.saturating_sub(self.auto_clean_since) >= AUTO_BLEND_STABLE_FRAMES;
        if dirty {
            if was_stable {
                // Clean for at least `AUTO_BLEND_STABLE_FRAMES` (including frames skipped under
                // `lean_render`), so any prior redraw streak or backoff no longer applies.
                self.auto_redraw_streak = 0;
            }
            // Don't count the initial texture allocation or deferred shape completion as thrashing.
            let drop = if had_bitmap && !shapes_pending {
                self.auto_redraw_streak = self.auto_redraw_streak.saturating_add(1);
                self.auto_redraw_streak >= AUTO_BLEND_MAX_REDRAW_STREAK
            } else {
                false
            };
            self.auto_clean_since = swf_frame;
            (drop, was_stable)
        } else {
            self.auto_redraw_streak = 0;
            (false, was_stable)
        }
    }

    fn is_dirty(&self, other: &Matrix, source_width: u32, source_height: u32) -> bool {
        self.matrix_a != other.a
            || self.matrix_b != other.b
            || self.matrix_c != other.c
            || self.matrix_d != other.d
            || self.source_width != source_width
            || self.source_height != source_height
            || self.bitmap.is_none()
    }

    /// Clear dirtiness and resize as needed. A cache is fresh only when
    /// its draw will use a different handle, not on an ordinary redraw.
    #[expect(clippy::too_many_arguments)]
    fn update(
        &mut self,
        renderer: &mut dyn RenderBackend,
        matrix: Matrix,
        source_width: u32,
        source_height: u32,
        actual_width: u32,
        actual_height: u32,
        draw_offset: Point<i32>,
        acceptable_size: bool,
    ) -> bool {
        self.matrix_a = matrix.a;
        self.matrix_b = matrix.b;
        self.matrix_c = matrix.c;
        self.matrix_d = matrix.d;
        self.source_width = source_width;
        self.source_height = source_height;
        self.draw_offset = draw_offset;
        if acceptable_size
            && let Some(current) = &mut self.bitmap
            && current.width == actual_width
            && current.height == actual_height
        {
            return false;
        }

        if renderer.is_offscreen_supported()
            && let Some(actual_width) = NonZero::new(actual_width)
            && let Some(actual_height) = NonZero::new(actual_height)
            && acceptable_size
            && let Ok(handle) = renderer.create_empty_texture(actual_width, actual_height)
        {
            return self.install(BitmapInfo {
                width: actual_width.get(),
                height: actual_height.get(),
                handle,
            });
        }
        self.bitmap = None;
        false
    }

    fn install(&mut self, bitmap: BitmapInfo) -> bool {
        // Compare while the old handle is still alive, without cloning it
        // on every frame of a pulsing filter.
        let fresh = self
            .bitmap
            .as_ref()
            .is_none_or(|old| old.handle != bitmap.handle);
        self.bitmap = Some(bitmap);
        fresh
    }

    /// Explicitly clears the cached value and drops any resources.
    /// This should only be used in situations where you can't render to the cache and it needs to be
    /// temporarily disabled.
    fn clear(&mut self) {
        self.bitmap = None;
    }

    fn bitmap(&self) -> Option<BitmapInfo> {
        self.bitmap.clone()
    }
}

#[test]
fn cached_bitmap_freshness_follows_handle_identity() {
    use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl};

    #[derive(Debug)]
    struct Texture;
    impl BitmapHandleImpl for Texture {}

    let new_bitmap = || BitmapInfo {
        width: 16,
        height: 12,
        handle: BitmapHandle(std::sync::Arc::new(Texture)),
    };
    let mut cache = BitmapCache::default();
    let original = new_bitmap();
    assert!(cache.install(original.clone()));
    assert!(!cache.install(original));
    assert!(cache.install(new_bitmap()));
    cache.clear();
    assert!(cache.install(new_bitmap()));
}

/// Flash's largest cacheAsBitmap / filter picture: 8191 pixels a side and 16,777,215 pixels in
/// all from SWF 10 on (Flash Player 10), 2880 a side before. (Sizes in screen pixels.)
fn cache_size_acceptable(width: u32, height: u32, swf_version: u8) -> bool {
    if swf_version > 9 {
        let total = u64::from(width) * u64::from(height);
        width < 8191 && height < 8191 && total < 16777215
    } else {
        width < 2880 && height < 2880
    }
}

/// AQW build: filters inside a draw into a bitmap (`BitmapData.draw`).
///
/// Flash draws the drawn object and the objects inside it with their filters (the drawn
/// object's matrix and blend mode are left out, its filters are not: Ruffle's own test
/// `avm2/bitmapdata_draw_filters` has Flash's picture). Ruffle walks such a draw with
/// `use_bitmap_cache` off, and so without any filter. AQW takes such a picture of every wide
/// part of a room's backdrop (`World.rebuildMapBMP`) unless the game's "Smooth Background"
/// option is on: curtains that a color matrix turns red were blue, rooms had no shade
/// (reported against 2.0.2 and 2.0.3; first taken for Flash's size limit).
///
/// With `RUFFLE_SNAPSHOT_FILTERS` (Mugetsu sets it when AQW is played; its `no-snapshot-filters`
/// file turns it off), an object with filters met in such a walk is drawn into a texture of
/// its own, which is given the filters and drawn in its place: what the stage does with a
/// cached object, but for this draw only. Nothing is kept, and the objects' cached pictures
/// on the stage aren't touched. The textures' draws are listed here in the order they have
/// to be carried out (an object inside a filtered one first); `bitmap::operations::draw`
/// carries them out before the bitmap's own.
pub mod snapshot_filters {
    use ruffle_render::bitmap::BitmapHandle;
    use ruffle_render::commands::CommandList;
    use ruffle_render::filters::Filter;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A filtered object's own picture: `commands` drawn into `handle`, then `filters`.
    pub struct Entry {
        pub handle: BitmapHandle,
        pub width: u32,
        pub height: u32,
        pub commands: CommandList,
        pub filters: Vec<Filter>,
    }

    // Turu: stored inside `super::TLS` to share one pthread_key_t on Android.
    pub(super) struct Tls {
        /// In such a walk: how much larger than the movie's pixels the bitmap's are (1, or a
        /// sharp copy's scale). Filters are scaled by it, as by the stage's view matrix on
        /// the stage.
        walk: Cell<Option<(f32, f32)>>,
        entries: RefCell<Vec<Entry>>,
    }

    impl Tls {
        pub(super) const fn new() -> Self {
            Self {
                walk: Cell::new(None),
                entries: RefCell::new(Vec::new()),
            }
        }
    }

    static WALKS: AtomicU64 = AtomicU64::new(0);
    static OBJECTS: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("RUFFLE_SNAPSHOT_FILTERS").is_some())
    }

    /// Before a display object is walked for a draw into a bitmap. `end` must follow.
    pub fn begin(scale: (f32, f32)) {
        if enabled() {
            super::TLS.with(|tls| tls.snapshot_filters.walk.set(Some(scale)));
        }
    }

    /// After the walk: the pictures to draw first, in this order.
    pub fn end() -> Vec<Entry> {
        let entries = super::TLS.with(|tls| {
            if tls.snapshot_filters.walk.take().is_none() {
                return None;
            }
            Some(tls.snapshot_filters.entries.take())
        });
        let Some(entries) = entries else {
            return Vec::new();
        };
        if !entries.is_empty() {
            WALKS.fetch_add(1, Ordering::Relaxed);
            OBJECTS.fetch_add(entries.len() as u64, Ordering::Relaxed);
        }
        entries
    }

    /// The scale of filters, if this is such a walk.
    pub(super) fn scale() -> Option<(f32, f32)> {
        super::TLS.with(|tls| tls.snapshot_filters.walk.get())
    }

    pub(super) fn push(entry: Entry) {
        super::TLS.with(|tls| tls.snapshot_filters.entries.borrow_mut().push(entry));
    }

    /// (Draws into bitmaps that had filtered objects inside, those objects), for the perf log.
    pub fn counts() -> (u64, u64) {
        (
            WALKS.load(Ordering::Relaxed),
            OBJECTS.load(Ordering::Relaxed),
        )
    }
}

/// AQW build, for tests (the exporter's `mugsweep --rasterize`): does to the movie on the
/// stage what AQW's `World.rebuildMapBMP` and `rasterize` do to a room unless the game's
/// "Smooth Background" option is on. Every child of the root that is a visible clip of 960
/// px or more, with fewer than 15 frames, a name without "bmp", "cs" or "bounds" and no
/// button directly inside, is drawn into a bitmap of the stage's size (`BitmapData.draw`,
/// clipped to the stage), hidden, and the bitmap put right above it. (The game also skips
/// clips with members named isSolid, isFloor, isWall, walk, btnSkip or noBmp: not looked for
/// here.) Called again, it draws the same clips into the same bitmaps, 3 px to the
/// right (so that it shows).
/// Returns how many clips were drawn.
pub fn aqw_test_rasterize<'gc>(context: &mut UpdateContext<'gc>) -> usize {
    use crate::bitmap::bitmap_data::{BitmapData, IBitmapDrawable};
    let Some(root) = context.stage.root_clip() else {
        return 0;
    };
    let Some(mut container) = root.as_container() else {
        return 0;
    };
    let (stage_width, stage_height) = context.stage.movie_size();
    let children: Vec<DisplayObject<'gc>> = container.iter_render_list().collect();
    let mut replaced = 0;
    for child in children {
        let Some(clip) = child.as_movie_clip() else {
            continue;
        };
        let name = child
            .name()
            .map(|name| name.to_string().to_lowercase())
            .unwrap_or_default();
        let has_button = child.as_container().is_some_and(|inside| {
            inside
                .iter_render_list()
                .any(|part| part.as_avm2_button().is_some())
        });
        // The bitmap an earlier call put above it.
        let index = container
            .iter_render_list()
            .position(|other| DisplayObject::ptr_eq(other, child))
            .unwrap_or(0);
        let earlier = container
            .iter_render_list()
            .nth(index + 1)
            .filter(|_| !child.visible())
            .and_then(|above| above.as_bitmap())
            .map(|bitmap| bitmap.bitmap_data())
            .filter(|data| data.width() == stage_width && data.height() == stage_height);
        if (!child.visible() && earlier.is_none())
            || child.width() < 960.0
            || clip.header_frames() >= 15
            || ["bmp", "cs", "bounds"]
                .iter()
                .any(|part| name.contains(part))
            || has_button
        {
            continue;
        }
        let Some(origin) = child.global_to_local(Point::ZERO) else {
            continue;
        };
        let own = child.base().matrix();
        let matrix = Matrix {
            a: own.a,
            b: 0.0,
            c: 0.0,
            d: own.d,
            tx: Twips::from_pixels(
                -origin.x.to_pixels() * f64::from(own.a)
                    + if earlier.is_some() { 3.0 } else { 0.0 },
            ),
            ty: Twips::from_pixels(-origin.y.to_pixels() * f64::from(own.d)),
        };
        let transform = Transform {
            matrix,
            color_transform: child.base().color_transform(),
            ..Default::default()
        };
        let clip_rect = Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(f64::from(stage_width)),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(f64::from(stage_height)),
        };
        let bitmap_data = earlier.unwrap_or_else(|| {
            BitmapData::new(context.gc(), stage_width, stage_height, true, 0x999999)
        });
        let quality = context.stage.quality();
        if crate::bitmap::operations::draw(
            context,
            bitmap_data,
            IBitmapDrawable::DisplayObject(child),
            transform,
            false,
            swf::BlendMode::Normal,
            Some(clip_rect),
            quality,
        )
        .is_err()
        {
            continue;
        }
        replaced += 1;
        if earlier.is_some() {
            continue;
        }
        let bitmap = bitmap::Bitmap::new_with_bitmap_data(
            context.gc(),
            0,
            bitmap_data,
            false,
            child.movie(),
        );
        container.insert_at_index(context, bitmap.into(), index + 1);
        child.set_visible(context, false);
    }
    replaced
}

/// AQW build, for tests (the exporter's `mugsweep --snapshot`): draws the movie on the stage
/// into a bitmap of the stage's size (`BitmapData.drawWithQuality`, best quality) and shows
/// that instead of it. Whether it could.
pub fn aqw_test_snapshot<'gc>(context: &mut UpdateContext<'gc>) -> bool {
    use crate::bitmap::bitmap_data::{BitmapData, IBitmapDrawable};
    let Some(root) = context.stage.root_clip() else {
        return false;
    };
    let Some(mut container) = root.as_container() else {
        return false;
    };
    let (width, height) = context.stage.movie_size();
    let bitmap_data = BitmapData::new(context.gc(), width, height, true, 0);
    let source = IBitmapDrawable::DisplayObject(root);
    let quality = ruffle_render::quality::StageQuality::Best;
    let transform = Transform::default();
    let blend = swf::BlendMode::Normal;
    let drawn = crate::bitmap::operations::draw(
        context,
        bitmap_data,
        source,
        transform,
        false,
        blend,
        None,
        quality,
    );
    if drawn.is_err() {
        return false;
    }
    let children: Vec<DisplayObject<'gc>> = container.iter_render_list().collect();
    for child in &children {
        child.set_visible(context, false);
    }
    let bitmap =
        bitmap::Bitmap::new_with_bitmap_data(context.gc(), 0, bitmap_data, false, root.movie());
    container.insert_at_index(context, bitmap.into(), children.len());
    true
}

/// AQW build, for tests (the exporter's `mugsweep --scroll`): moves the biggest list on the
/// stage (the clip with the most children) by `y` pixels, as a script does, behind a window
/// that is as wide as the stage and ends 50 px from its top and bottom. How many rows it has.
pub fn aqw_test_scroll<'gc>(context: &mut UpdateContext<'gc>, y: f64) -> usize {
    fn biggest<'gc>(of: DisplayObject<'gc>) -> (usize, Option<DisplayObject<'gc>>) {
        let Some(container) = of.as_container() else {
            return (0, None);
        };
        let rows = container.iter_render_list().count();
        container
            .iter_render_list()
            .map(biggest)
            .fold(
                (rows, Some(of)),
                |best, it| if it.0 > best.0 { it } else { best },
            )
    }
    let (rows, Some(list)) = biggest(context.stage.into()) else {
        return 0;
    };
    let Some(parent) = list.parent().filter(|parent| parent.as_stage().is_none()) else {
        return 0;
    };
    let (width, height) = context.stage.movie_size();
    parent.set_y(Twips::from_pixels(50.0));
    parent.set_next_scroll_rect(Rectangle {
        x_min: Twips::ZERO,
        x_max: Twips::from_pixels(f64::from(width)),
        y_min: Twips::ZERO,
        y_max: Twips::from_pixels(f64::from(height) - 100.0),
    });
    parent.set_has_scroll_rect(true);
    list.set_y(list.y() + Twips::from_pixels(y));
    rows
}

/// AQW build, for tests (the exporter's `mugsweep --load`): loads a movie as the game does
/// (an AS3 `Loader` on the stage).
pub fn aqw_test_load<'gc>(context: &mut UpdateContext<'gc>, bytes: Vec<u8>) -> bool {
    use crate::avm2::object::ByteArrayObject;
    use crate::avm2::{Activation, FunctionArgs, Value, bytearray::ByteArrayStorage};
    use crate::string::AvmString;
    let domain = context.avm2.stage_domain();
    let mut activation = Activation::from_domain(context, domain);
    let class = activation.avm2().classes().loader;
    let Ok(loader) = class.construct(&mut activation, &[]) else {
        return false;
    };
    let storage = ByteArrayStorage::from_vec(activation.context, bytes);
    let bytes = ByteArrayObject::from_storage(activation.context, storage);
    let load = AvmString::new_utf8(activation.gc(), "loadBytes");
    let add = AvmString::new_utf8(activation.gc(), "addChild");
    let Some(stage) = activation.context.stage.object2() else {
        return false;
    };
    loader
        .call_public_property(
            load,
            FunctionArgs::from_slice(&[bytes.into()]),
            &mut activation,
        )
        .and_then(|_| {
            let args = [loader];
            let args = FunctionArgs::from_slice(&args);
            Value::from(stage).call_public_property(add, args, &mut activation)
        })
        .is_ok()
}

/// AQW build: `this`, met in a draw into a bitmap, drawn into a texture of its own for its
/// filters (see `snapshot_filters`). `None`: it has none to draw, or its picture is too big
/// for Flash's limits (it is then drawn without them, as on the stage).
fn snapshot_cache_info<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    scale: (f32, f32),
) -> Option<DrawCacheInfo> {
    let mut filters: Vec<Filter> = this.filters().to_owned();
    filters.retain(|f| !f.impotent());
    if filters.is_empty() {
        return None;
    }
    let base_transform = context.transform_stack.transform();
    let view_matrix = Matrix::scale(scale.0, scale.1);
    let bounds = this.render_bounds_with_transform(&base_transform.matrix, false, &view_matrix);
    if !bounds.is_valid() {
        return None;
    }
    let width = bounds.width().to_pixels().ceil().max(0.0);
    let height = bounds.height().to_pixels().ceil().max(0.0);
    if width > u16::MAX as f64 || height > u16::MAX as f64 {
        return None;
    }
    let mut filter_rect = Rectangle {
        x_min: Twips::ZERO,
        x_max: Twips::from_pixels_i32(width as i32),
        y_min: Twips::ZERO,
        y_max: Twips::from_pixels_i32(height as i32),
    };
    for filter in &mut filters {
        filter.scale(view_matrix.a, view_matrix.d);
        filter_rect = render_filter_dest_rect(filter, filter_rect);
    }
    let filter_rect = Rectangle {
        x_min: filter_rect.x_min.to_pixels().floor() as i32,
        x_max: filter_rect.x_max.to_pixels().ceil() as i32,
        y_min: filter_rect.y_min.to_pixels().floor() as i32,
        y_max: filter_rect.y_max.to_pixels().ceil() as i32,
    };
    let draw_offset = Point::new(filter_rect.x_min, filter_rect.y_min);
    let texture_width = NonZero::new(filter_rect.width() as u32)?;
    let texture_height = NonZero::new(filter_rect.height() as u32)?;
    if !cache_size_acceptable(
        texture_width.get(),
        texture_height.get(),
        this.swf_version(),
    ) {
        return None;
    }
    let handle = context
        .renderer
        .create_empty_texture(texture_width, texture_height)
        .ok()?;
    let bitmap = BitmapInfo {
        width: texture_width.get(),
        height: texture_height.get(),
        handle,
    };

    // (As `render_base` draws a cached object's picture.)
    let offset_x = bounds.x_min - base_transform.matrix.tx + Twips::from_pixels_i32(draw_offset.x);
    let offset_y = bounds.y_min - base_transform.matrix.ty + Twips::from_pixels_i32(draw_offset.y);
    let mut transform_stack = TransformStack::new();
    transform_stack.push(&Transform {
        color_transform: Default::default(),
        matrix: Matrix {
            tx: -offset_x,
            ty: -offset_y,
            ..base_transform.matrix
        },
        perspective_projection: base_transform.perspective_projection,
        tz: Default::default(),
    });
    let mut offscreen_context = RenderContext {
        layers: None,
        recorder: None,
        renderer: context.renderer,
        commands: CommandList::new(),
        cache_draws: context.cache_draws,
        gc_context: context.gc_context,
        library: context.library,
        ui: context.ui,
        transform_stack: &mut transform_stack,
        is_offscreen: true,
        use_bitmap_cache: false,
        stage: context.stage,
        stencil_mask_depth: 0,
        alpha_or_shader_blend_depth: 0,
    };
    this.render_self(&mut offscreen_context);
    let commands = offscreen_context.commands;
    snapshot_filters::push(snapshot_filters::Entry {
        handle: bitmap.handle.clone(),
        width: bitmap.width,
        height: bitmap.height,
        commands,
        filters,
    });
    Some(DrawCacheInfo {
        bitmap,
        dirty: false,
        fresh: false,
        base_transform,
        bounds,
        draw_offset,
        filters: Vec::new(),
        scale: 1.0,
        part: Point::new(0, 0),
        snapshot: true,
    })
}

// Turu: single TLS slot for display_object and its lightweight submodules to stay within
// Android Bionic's 128 pthread_key_t limit.
struct DisplayObjectTls {
    /// AQW build: the product of the reductions of the cached pictures being drawn into (see
    /// `cache_reduction`): 1 outside them. Their contents are drawn this much smaller than on
    /// screen, so the filters of cached objects inside them are scaled down by it too.
    cache_scale: Cell<f32>,

    /// AQW build: the size of the cached picture being drawn into (`None`: the window's; see
    /// `visible_part`).
    cache_window: Cell<Option<(u32, u32)>>,

    // A clean cache hit doesn't send a filter list to the renderer. Keep
    // only the empty allocation, never shaders, bitmaps or gradient stops.
    filter_scratch: Cell<Vec<Filter>>,

    snapshot_filters: snapshot_filters::Tls,
    pick_matrix_cache: pick_matrix_cache::Tls,
    settle: settle::Tls,
    scroll_window: scroll_window::Tls,
    visible_part_origin: Cell<Point<i32>>,
}

impl DisplayObjectTls {
    const fn new() -> Self {
        Self {
            cache_scale: Cell::new(1.0),
            cache_window: Cell::new(None),
            filter_scratch: Cell::new(Vec::new()),
            snapshot_filters: snapshot_filters::Tls::new(),
            pick_matrix_cache: pick_matrix_cache::Tls::new(),
            settle: settle::Tls::new(),
            scroll_window: scroll_window::Tls::new(),
            visible_part_origin: Cell::new(Point { x: 0, y: 0 }),
        }
    }
}

thread_local! {
    static TLS: DisplayObjectTls = const { DisplayObjectTls::new() };
}

fn copy_cache_filters(source: &[Filter]) -> Vec<Filter> {
    if source.is_empty() || source.len() > 4 {
        return source.to_vec();
    }
    let mut filters = TLS.with(|tls| tls.filter_scratch.take());
    if filters.capacity() < source.len() {
        return source.to_vec();
    }
    filters.extend_from_slice(source);
    filters
}

fn recycle_cache_filters(mut filters: Vec<Filter>) {
    if (1..=4).contains(&filters.capacity()) {
        filters.clear();
        TLS.with(|tls| tls.filter_scratch.set(filters));
    }
}

#[test]
fn replay_filter_scratch_is_empty_and_independent_of_nested_draws() {
    let blur = Filter::BlurFilter(swf::BlurFilter {
        blur_x: swf::Fixed16::from_f32(3.0),
        blur_y: swf::Fixed16::from_f32(5.0),
        flags: swf::BlurFilterFlags::from_passes(1),
    });
    let source = std::slice::from_ref(&blur);
    let mut first = copy_cache_filters(source);
    let address = first.as_ptr();
    first[0].scale(2.0, 3.0);
    recycle_cache_filters(first);
    let outer = copy_cache_filters(source);
    assert_eq!(outer.as_ptr(), address);
    assert_eq!(outer.as_slice(), source);
    let mut inner = copy_cache_filters(source);
    inner[0].scale(3.0, 2.0);
    recycle_cache_filters(inner);
    assert_eq!(outer.as_slice(), source);
    let spare = TLS.with(|tls| tls.filter_scratch.take());
    assert!(spare.is_empty());
    recycle_cache_filters(vec![blur; 5]);
    assert_eq!(TLS.with(|tls| tls.filter_scratch.take().capacity()), 0);
}

/// AQW build: where the drawn part of an object's picture starts (see `visible_part`).
fn part_offset(draw_offset: Point<i32>, part: Option<visible_part::Part>) -> Point<i32> {
    let origin = visible_part::Part::origin(part);
    Point::new(draw_offset.x + origin.x, draw_offset.y + origin.y)
}

/// AQW build: the matrix filters are scaled by (and filter growth is measured with): the
/// stage's view matrix, times the reduction of the cached pictures being drawn into.
fn filter_view_matrix(stage_matrix: Matrix) -> Matrix {
    let scale = TLS.with(|tls| tls.cache_scale.get());
    if scale == 1.0 {
        return stage_matrix;
    }
    Matrix {
        a: stage_matrix.a * scale,
        b: stage_matrix.b * scale,
        c: stage_matrix.c * scale,
        d: stage_matrix.d * scale,
        ..stage_matrix
    }
}

/// AQW build: whether a cached object too big for Flash's limits on a screen bigger than
/// `REFERENCE_VIEW_SCALE` is drawn smaller instead of without its cache and filters (see
/// `cache_reduction`). On with `RUFFLE_CACHE_REDUCTION` (Mugetsu sets it when AQW is played;
/// the file `no-cache-reduction` next to its exe leaves it out).
fn cache_reduction_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_CACHE_REDUCTION").is_some())
}

/// AQW build: the stage scale up to which Flash's limits are followed as they are: what AQW's
/// 960x550 stage is drawn at on a 1920x1080 screen. Up to this size an object too big for the
/// limits is drawn without its filters, as Flash draws it and as players know the room. Only on
/// a bigger screen, and only an object that still has its filters at this size, is drawn
/// smaller to keep them (see `cache_reduction`): a room then looks on a 1440p or 4K screen as it
/// does on a 1080p one.
///
/// Mugetsu 2.0.2 had no such reference: it kept the filters of every object that could be
/// drawn smaller, at any window size. /ultraalteon got a dark layer and /ultradrakath a black
/// ground in windows that had never shown them (those shades are 8 million stage pixels and
/// more: they fit Flash's limits at 960x550 only, and are gone from a stage scale of about
/// 1.4 on).
const REFERENCE_VIEW_SCALE: f32 = 2.0;

/// AQW build: the smallest reduction used. A picture that would have to be drawn smaller than
/// this is skipped as Flash does (such bounds are usually broken, not a real object).
const MIN_CACHE_SCALE: f32 = 0.25;

#[derive(Clone)]
pub struct RenderOptions {
    /// Whether to skip rendering masks.
    ///
    /// Masks are usually skipped when rendering, but when e.g. rendering
    /// the mask itself, it can't be skipped.
    ///
    /// Masks are skipped by default.
    pub skip_masks: bool,

    /// Whether to apply object's base transform.
    ///
    /// For instance, when calling BitmapData.draw, object's transform is not
    /// applied.
    ///
    /// Transform is applied by default.
    pub apply_transform: bool,

    /// Whether to apply base transform's matrix when rendering.
    ///
    /// Sometimes we need to render an object without applying its matrix, but
    /// with applying other parts of its transform (e.g. color transform).
    /// This happens e.g. when rendering alpha masks.
    ///
    /// Matrix is applied by default.
    pub apply_matrix: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            apply_transform: true,
            skip_masks: true,
            apply_matrix: true,
        }
    }
}

#[derive(Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum RenderMask<'gc> {
    /// There's no mask.
    None,

    /// Stencil masks are the classic, default masks used in Flash Player.
    ///
    /// The masker behaves like a stencil, and masks everything outside its
    /// rendered pixels irrespectively of the pixels themselves.
    /// The maskee acts like being masked with the masker's hit test image.
    Stencil(DisplayObject<'gc>),

    /// Alpha masks are the more advanced (and more intuitive) masks used when
    /// CAB is enabled.
    ///
    /// The maskee is being masked based on the value of the masker's alpha
    /// channel.
    Alpha(DisplayObject<'gc>),
}

#[derive(Clone, Collect)]
#[collect(no_drop)]
// Ensure this always has the same alignment as its subclasses (needed for `Gc` casts).
#[repr(align(8))]
pub struct DisplayObjectBase<'gc> {
    cell: RefCell<DisplayObjectBaseMut>,
    parent: Lock<Option<DisplayObject<'gc>>>,
    place_frame: Cell<u16>,
    depth: Cell<Depth>,
    ratio: Cell<u16>,
    name: Lock<Option<AvmString<'gc>>>,
    clip_depth: Cell<Depth>,

    // The transform of this display object.
    // (Split into several fields for easier access)
    matrix: Cell<Matrix>,
    color_transform: Cell<ColorTransform>,
    // A typical flat sprite has none of these properties. Clones must have
    // their own cells, so copy the box (when present) along with the base.
    #[collect(require_static)]
    extra: OnceCell<Box<DisplayExtras>>,

    // Cached transform properties `_xscale`, `_yscale`, `_rotation`.
    // These are expensive to calculate, so they will be calculated and cached
    // when AS requests one of these properties.
    rotation: Cell<Degrees>,
    scale_x: Cell<Percent>,
    scale_y: Cell<Percent>,
    skew: Cell<f64>,

    /// The display object that we are being masked by.
    masker: Lock<Option<DisplayObject<'gc>>>,

    /// The display object we are currently masking.
    maskee: Lock<Option<DisplayObject<'gc>>>,

    meta_data: Lock<Option<Avm2Object<'gc>>>,

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    blend_mode: Cell<ExtendedBlendMode>,

    #[collect(require_static)]

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    opaque_background: Cell<Option<Color>>,

    /// Bit flags for various display object properties.
    flags: Cell<DisplayObjectFlags>,

    /// AQW build: see `settle`.
    #[collect(require_static)]
    settled: settle::SettledMark,

    /// AQW build: the previous frame's transform, for frame interpolation (see `interp`).
    #[collect(require_static)]
    interp: interp::Tracker,

    /// AQW build: for lean render (see `replay::lean_render`).
    #[collect(require_static)]
    render_note: replay::Note,
}

/// Rare, non-GC display properties. Reads of an unset value must stay
/// allocation-free, including during rendering and hit testing.
#[derive(Clone, Default)]
struct DisplayExtras {
    perspective_projection: Cell<Option<PerspectiveProjection>>,
    tz: Cell<f64>,
    sound_transform: Cell<SoundTransform>,
    /// Committed at pre_render, used for rendering and localToGlobal.
    scroll_rect: Cell<Option<Rectangle<Twips>>>,
    /// Immediately visible to the ActionScript scrollRect getter.
    next_scroll_rect: Cell<Rectangle<Twips>>,
    /// AQW build: for frame interpolation.
    window: scroll_window::Window,
    scaling_grid: Cell<Rectangle<Twips>>,
}

#[derive(Clone)]
struct DisplayObjectBaseMut {
    filters: Box<[Filter]>,

    blend_shader: Option<PixelBenderShaderHandle>,

    /// If this Display Object should cacheAsBitmap - and if so, the cache itself.
    /// None means not cached, Some means cached.
    // Most objects never use cacheAsBitmap or filters. Allocate the cache only
    // when recheck_cache_as_bitmap enables it, keeping the common case small.
    cache: Option<Box<BitmapCache>>,

    /// Turu: settling and cooldown state for automatic complex-blend bitmap caching.
    auto_blend: AutoBlendState,
}

impl Default for DisplayObjectBase<'_> {
    fn default() -> Self {
        Self {
            cell: RefCell::new(DisplayObjectBaseMut {
                filters: Default::default(),
                blend_shader: None,
                cache: None,
                auto_blend: Default::default(),
            }),
            parent: Default::default(),
            place_frame: Default::default(),
            depth: Default::default(),
            ratio: Default::default(),
            name: Lock::new(None),
            clip_depth: Default::default(),
            matrix: Default::default(),
            color_transform: Default::default(),
            extra: OnceCell::new(),
            rotation: Cell::new(Degrees::from_radians(0.0)),
            scale_x: Cell::new(Percent::from_unit(1.0)),
            scale_y: Cell::new(Percent::from_unit(1.0)),
            skew: Cell::new(0.0),
            masker: Lock::new(None),
            maskee: Lock::new(None),
            meta_data: Lock::new(None),
            blend_mode: Default::default(),
            opaque_background: Default::default(),
            flags: Cell::new(DisplayObjectFlags::VISIBLE),
            settled: Default::default(),
            interp: Default::default(),
            render_note: Default::default(),
        }
    }
}

impl<'gc> DisplayObjectBase<'gc> {
    fn ensure_extras(&self) -> &DisplayExtras {
        self.extra.get_or_init(Box::default)
    }

    fn contains_flag(&self, flag: DisplayObjectFlags) -> bool {
        self.flags.get().contains(flag)
    }

    fn set_flag(&self, flag: DisplayObjectFlags, value: bool) {
        replay::changed();
        let mut flags = self.flags.get();
        flags.set(flag, value);
        self.flags.set(flags);
    }

    /// Reset all properties that would be adjusted by a movie load.
    fn reset_for_movie_load(&self) {
        let flags_to_keep = self.flags.get() & DisplayObjectFlags::LOCK_ROOT;
        self.flags.set(flags_to_keep | DisplayObjectFlags::VISIBLE);
    }

    fn depth(&self) -> Depth {
        self.depth.get()
    }

    fn set_depth(&self, depth: Depth) {
        replay::changed();
        replay::mark_dirty(self);
        self.depth.set(depth);
    }

    fn place_frame(&self) -> u16 {
        self.place_frame.get()
    }

    fn set_place_frame(&self, frame: u16) {
        self.place_frame.set(frame);
    }

    fn transform(&self, apply_matrix: bool) -> Transform {
        Transform {
            matrix: if apply_matrix {
                self.matrix.get()
            } else {
                Matrix::IDENTITY
            },
            color_transform: self.color_transform.get(),
            perspective_projection: self.perspective_projection(),
            tz: self.z(),
        }
    }

    pub fn matrix(&self) -> Matrix {
        self.matrix.get()
    }

    pub(crate) fn interp_tracker(&self) -> &interp::Tracker {
        &self.interp
    }

    pub fn set_matrix(&self, matrix: Matrix) {
        replay::changed();
        replay::mark_moved(self);
        self.matrix.set(matrix);
        self.set_scale_rotation_cached(false);
        self.pick_moved();
    }

    /// AQW build: this object moved inside its parent (see `pick_notes`: the parent's note
    /// and those above it no longer hold; this object's own note is in its own space).
    fn pick_moved(&self) {
        if let Some(parent) = self.parent.get() {
            pick_notes::mark_from(Some(parent));
        }
    }

    pub fn color_transform(&self) -> ColorTransform {
        self.color_transform.get()
    }

    pub fn set_color_transform(&self, color_transform: ColorTransform) {
        replay::changed();
        replay::mark_moved(self);
        self.color_transform.set(color_transform);
    }

    pub fn perspective_projection(&self) -> Option<PerspectiveProjection> {
        self.extra
            .get()
            .and_then(|e| e.perspective_projection.get())
    }

    pub fn set_perspective_projection(
        &self,
        perspective_projection: Option<PerspectiveProjection>,
    ) -> bool {
        replay::changed();
        replay::mark_dirty(self);
        if perspective_projection.is_none() && self.extra.get().is_none() {
            return false;
        }
        self.ensure_extras()
            .perspective_projection
            .replace(perspective_projection)
            != perspective_projection
    }

    fn x(&self) -> Twips {
        self.matrix.get().tx
    }

    #[inline]
    fn set_x(&self, x: Twips) -> bool {
        self.set_transformed_by_script(true);
        let mut matrix = self.matrix.get();
        if matrix.tx == x {
            return false;
        }
        replay::changed();
        replay::mark_moved(self);
        matrix.tx = x;
        self.matrix.set(matrix);
        self.pick_moved();
        true
    }

    fn y(&self) -> Twips {
        self.matrix.get().ty
    }

    #[inline]
    fn set_y(&self, y: Twips) -> bool {
        self.set_transformed_by_script(true);
        let mut matrix = self.matrix.get();
        if matrix.ty == y {
            return false;
        }
        replay::changed();
        replay::mark_moved(self);
        matrix.ty = y;
        self.matrix.set(matrix);
        self.pick_moved();
        true
    }

    fn z(&self) -> f64 {
        self.extra.get().map_or(0.0, |e| e.tz.get())
    }

    fn set_z(&self, tz: f64) -> bool {
        self.set_transformed_by_script(true);
        // A script can read back the sign of zero. Keep treating NaN as a change.
        if !tz.is_nan() && self.z().to_bits() == tz.to_bits() {
            return false;
        }
        replay::changed();
        replay::mark_dirty(self);
        self.ensure_extras().tz.replace(tz) != tz
    }

    /// Caches the scale and rotation factors for this display object, if necessary.
    /// Calculating these requires heavy trig ops, so we only do it when `_xscale`, `_yscale` or
    /// `_rotation` is accessed.
    fn cache_scale_rotation(&self) {
        if !self.scale_rotation_cached() {
            let Matrix { a, b, c, d, .. } = self.matrix.get();
            let a = f64::from(a);
            let b = f64::from(b);
            let c = f64::from(c);
            let d = f64::from(d);

            // If this object's transform matrix is:
            // [[a c tx]
            //  [b d ty]]
            // After transformation, the X-axis and Y-axis will turn into the column vectors x' = <a, b> and y' = <c, d>.
            // We derive the scale, rotation, and skew values from these transformed axes.
            // The skew value is not exposed by ActionScript, but is remembered internally.
            // xscale = len(x')
            // yscale = len(y')
            // rotation = atan2(b, a)  (the rotation of x' from the normal x-axis).
            // skew = atan2(-c, d) - atan2(b, a)  (the signed difference between y' and x' rotation)

            // This can produce some surprising results due to the overlap between flipping/rotation/skewing.
            // For example, in Flash, using Modify->Transform->Flip Horizontal and then tracing _xscale, _yscale, and _rotation
            // will output 100, 100, and 180. (a horizontal flip could also be a 180 degree skew followed by 180 degree rotation!)
            let rotation_x = f64::atan2(b, a);
            let rotation_y = f64::atan2(-c, d);
            let scale_x = f64::sqrt(a * a + b * b);
            let scale_y = f64::sqrt(c * c + d * d);
            self.rotation.set(Degrees::from_radians(rotation_x));
            self.scale_x.set(Percent::from_unit(scale_x));
            self.scale_y.set(Percent::from_unit(scale_y));
            self.skew.set(rotation_y - rotation_x);
        }
    }

    fn rotation(&self) -> Degrees {
        self.cache_scale_rotation();
        self.rotation.get()
    }

    fn set_rotation(&self, degrees: Degrees) -> bool {
        replay::changed();
        replay::mark_moved(self);
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        let changed = self.rotation.get() != degrees;
        self.rotation.set(degrees);

        // FIXME - this isn't quite correct. In Flash player,
        // trying to set rotation to NaN does nothing if the current
        // matrix 'b' and 'd' terms are both zero. However, if one
        // of those terms is non-zero, then the entire matrix gets
        // modified in a way that depends on its starting values.
        // I haven't been able to figure out how to reproduce those
        // values, so for now, we never modify the matrix if the
        // rotation is NaN. Hopefully, there are no SWFs depending
        // on the weird behavior when b or d is non-zero.
        if degrees.into_radians().is_nan() {
            return changed;
        }

        let skew = self.skew.get();
        let cos_x = f64::cos(degrees.into_radians());
        let sin_x = f64::sin(degrees.into_radians());
        let cos_y = f64::cos(degrees.into_radians() + skew);
        let sin_y = f64::sin(degrees.into_radians() + skew);
        let scale_x = self.scale_x.get().unit();
        let scale_y = self.scale_y.get().unit();
        let mut matrix = self.matrix.get();
        matrix.a = (scale_x * cos_x) as f32;
        matrix.b = (scale_x * sin_x) as f32;
        matrix.c = (scale_y * -sin_y) as f32;
        matrix.d = (scale_y * cos_y) as f32;
        self.matrix.set(matrix);
        self.pick_moved();

        changed
    }

    fn scale_x(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_x.get()
    }

    fn set_scale_x(&self, mut value: Percent) -> bool {
        replay::changed();
        replay::mark_moved(self);
        let changed = self.scale_x.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_x.set(value);

        // Note - in order to match Flash's behavior, the 'scale_x' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let cos = f64::cos(rot);
        let sin = f64::sin(rot);
        let mut matrix = self.matrix.get();
        matrix.a = (cos * value.unit()) as f32;
        matrix.b = (sin * value.unit()) as f32;
        self.matrix.set(matrix);
        self.pick_moved();

        changed
    }

    fn scale_y(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_y.get()
    }

    fn set_scale_y(&self, mut value: Percent) -> bool {
        replay::changed();
        replay::mark_moved(self);
        let changed = self.scale_y.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_y.set(value);

        // Note - in order to match Flash's behavior, the 'scale_y' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let skew = self.skew.get();
        let cos = f64::cos(rot + skew);
        let sin = f64::sin(rot + skew);
        let mut matrix = self.matrix.get();
        matrix.c = (-sin * value.unit()) as f32;
        matrix.d = (cos * value.unit()) as f32;
        self.matrix.set(matrix);
        self.pick_moved();

        changed
    }

    fn name(&self) -> Option<AvmString<'gc>> {
        self.name.get()
    }

    fn set_name(this: &Write<Self>, name: AvmString<'gc>) {
        unlock!(this, Self, name).set(Some(name));
    }

    fn filters(&self) -> Ref<'_, [Filter]> {
        Ref::map(self.cell.borrow(), |c| &*c.filters)
    }

    fn set_filters(&self, filters: Box<[Filter]>) -> bool {
        let mut write = self.cell.borrow_mut();
        let changed = filters != write.filters;
        // Preserve the exact value seen by getters even when equal (e.g.
        // signed zero). Shader and displacement inputs may be mutable.
        write.filters = filters;
        if !changed
            && !write.filters.iter().any(|filter| {
                matches!(
                    filter,
                    Filter::ShaderFilter(_) | Filter::DisplacementMapFilter(_)
                )
            })
        {
            return false;
        }
        drop(write);
        replay::changed();
        replay::mark_dirty(self);
        if changed {
            self.recheck_cache_as_bitmap();
        }
        changed
    }

    fn alpha(&self) -> f64 {
        f64::from(self.color_transform().a_multiply)
    }

    #[inline]
    fn set_alpha(&self, value: f64) -> bool {
        self.set_transformed_by_script(true);
        let value = Fixed8::from_f64(value);
        let mut tf = self.color_transform.get();
        if tf.a_multiply == value {
            return false;
        }
        replay::changed();
        replay::mark_moved(self);
        tf.a_multiply = value;
        self.color_transform.set(tf);
        true
    }

    fn clip_depth(&self) -> Depth {
        self.clip_depth.get()
    }

    fn set_clip_depth(&self, depth: Depth) {
        replay::changed();
        replay::mark_dirty(self);
        self.clip_depth.set(depth);
    }

    fn parent(&self) -> Option<DisplayObject<'gc>> {
        self.parent.get()
    }

    /// You should almost always use `DisplayObject.set_parent` instead, which
    /// properly handles 'orphan' movie clips
    fn set_parent_ignoring_orphan_list(this: &Write<Self>, parent: Option<DisplayObject<'gc>>) {
        replay::changed();
        // AQW build: the branch it leaves and the one it joins change (see `pick_notes`).
        pick_notes::mark_from(this.parent.get());
        pick_notes::mark_from(parent);
        // (And for lean render: itself, the ancestors it had and those it gets.)
        replay::mark_dirty(this);
        replay::mark_dirty_from(parent);
        if parent.is_none() {
            replay::hidden();
        }
        unlock!(this, Self, parent).set(parent)
    }

    fn avm1_removed(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_REMOVED)
    }

    fn avm1_pending_removal(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL)
    }

    pub fn should_skip_next_enter_frame(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME)
    }

    pub fn set_skip_next_enter_frame(&self, skip: bool) {
        self.set_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME, skip);
    }

    fn set_avm1_removed(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::AVM1_REMOVED, value);
    }

    fn set_avm1_pending_removal(&self, value: bool) {
        if value {
            // AQW build: from now on there may be something for `Avm1::remove_pending`.
            settle::note_pending_removal();
        }
        self.set_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL, value);
    }

    fn scale_rotation_cached(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SCALE_ROTATION_CACHED)
    }

    fn set_scale_rotation_cached(&self, set_flag: bool) {
        let flags = if set_flag {
            self.flags.get() | DisplayObjectFlags::SCALE_ROTATION_CACHED
        } else {
            self.flags.get() - DisplayObjectFlags::SCALE_ROTATION_CACHED
        };
        self.flags.set(flags);
    }

    pub fn sound_transform(&self) -> SoundTransform {
        self.extra
            .get()
            .map(|e| e.sound_transform.get())
            .unwrap_or_default()
    }

    pub fn set_sound_transform(&self, sound_transform: SoundTransform) {
        if sound_transform != SoundTransform::default() || self.extra.get().is_some() {
            self.ensure_extras().sound_transform.set(sound_transform);
        }
    }

    fn visible(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::VISIBLE)
    }

    #[inline]
    fn set_visible(&self, value: bool) -> bool {
        // Focus handling still runs in TDisplayObject::set_visible.
        if self.visible() == value {
            return false;
        }
        replay::mark_dirty(self);
        if !value {
            replay::hidden();
        }
        self.set_flag(DisplayObjectFlags::VISIBLE, value);
        true
    }

    fn blend_mode(&self) -> ExtendedBlendMode {
        self.blend_mode.get()
    }

    fn set_blend_mode(&self, value: ExtendedBlendMode) -> bool {
        if self.blend_mode.replace(value) == value {
            return false;
        }
        replay::changed();
        replay::mark_dirty(self);
        true
    }

    fn blend_shader(&self) -> Option<PixelBenderShaderHandle> {
        self.cell.borrow().blend_shader.clone()
    }

    fn set_blend_shader(&self, value: Option<PixelBenderShaderHandle>) {
        replay::changed();
        replay::mark_dirty(self);
        self.cell.borrow_mut().blend_shader = value;
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with this color.
    fn opaque_background(&self) -> Option<Color> {
        self.opaque_background.get()
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    fn set_opaque_background(&self, value: Option<Color>) -> bool {
        let value = value.map(|mut color| {
            color.a = 255;
            color
        });
        if self.opaque_background.replace(value) == value {
            return false;
        }
        replay::changed();
        replay::mark_dirty(self);
        true
    }

    fn is_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::IS_ROOT)
    }

    fn set_is_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::IS_ROOT, value);
    }

    fn lock_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::LOCK_ROOT)
    }

    fn set_lock_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::LOCK_ROOT, value);
    }

    fn transformed_by_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT)
    }

    fn set_transformed_by_script(&self, value: bool) {
        // This flag only affects future timeline placements. Keep the write
        // even for equal x/y/alpha, without invalidating the current picture.
        let mut flags = self.flags.get();
        flags.set(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT, value);
        self.flags.set(flags);
    }

    fn placed_by_avm1_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT)
    }

    fn set_placed_by_avm1_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT, value);
    }

    fn placed_by_avm2_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT)
    }

    fn set_placed_by_avm2_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT, value);
    }

    fn being_removed_by_avm2(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::BEING_REMOVED_BY_AVM2)
    }

    fn set_being_removed_by_avm2(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::BEING_REMOVED_BY_AVM2, value);
    }

    fn manual_frame_construct(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT)
    }

    fn set_manual_frame_construct(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT, value);
    }

    fn is_bitmap_cached_preference(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::CACHE_AS_BITMAP)
    }

    fn set_bitmap_cached_preference(&self, value: bool) {
        replay::changed();
        replay::mark_dirty(self);
        self.set_flag(DisplayObjectFlags::CACHE_AS_BITMAP, value);
        self.recheck_cache_as_bitmap();
    }

    /// Turu (diagnostic): the size of this object's cacheAsBitmap texture, if it has one.
    pub fn aqw_cache_size(&self) -> Option<(u32, u32)> {
        let cell = self.cell.borrow();
        let bitmap = cell.cache.as_ref()?.bitmap.as_ref()?;
        Some((bitmap.width, bitmap.height))
    }

    /// Turu: lets go of this object's cached picture, if it has one: the next draw makes it again,
    /// as its first one did. Its size in pixels. (Nothing the picture shows changed, so nothing is
    /// marked: where it was drawn and how long an automatic cache has been still are kept.)
    pub(crate) fn drop_cached_picture(&self) -> Option<(u32, u32)> {
        let size = self.aqw_cache_size();
        if let Some(cache) = &mut *self.bitmap_cache_mut() {
            cache.clear();
            // (What the self-check keeps of it holds the pictures inside it.)
            cache.aqw_verify = Default::default();
        }
        size
    }

    /// Turu: lets go of how this object's `scrollRect` was drawn: that is kept for frame
    /// interpolation and holds the shapes and cached pictures it showed.
    pub(crate) fn forget_scrolled(&self) {
        if let Some(extra) = self.extra.get() {
            extra.window.forget();
        }
    }

    fn bitmap_cache_mut(&self) -> RefMut<'_, Option<Box<BitmapCache>>> {
        RefMut::map(self.cell.borrow_mut(), |c| &mut c.cache)
    }

    /// Turu: true when a bitmap cache is active for rendering (either explicit Flash
    /// `cacheAsBitmap`/filters or an automatic complex-blend cache).
    fn has_render_bitmap_cache(&self) -> bool {
        self.cell.borrow().cache.is_some()
    }

    /// Turu: true while the bitmap cache is an automatic complex-blend one.
    fn has_auto_blend_cache(&self) -> bool {
        let cell = self.cell.borrow();
        cell.cache.as_ref().is_some_and(|cache| cache.auto_blend)
    }

    /// Turu: gives the automatic cache up: for a while (`AUTO_BLEND_COOLDOWN_FRAMES` from
    /// `cooldown_from`), or until the object can have one again.
    fn drop_auto_blend_cache(&self, cooldown_from: Option<u64>) {
        let mut cell = self.cell.borrow_mut();
        cell.cache = None;
        match cooldown_from {
            Some(swf_frame) => cell.auto_blend.enter_cooldown(swf_frame),
            None => cell.auto_blend.reset_settle(),
        }
    }

    /// Invalidates a cached bitmap, if it exists.
    /// This may only be called once per frame - the first call will return true, regardless of
    /// if there was a cache.
    /// Any subsequent calls will return false, indicating that you do not need to invalidate the ancestors.
    /// This is reset during rendering.
    fn invalidate_cached_bitmap(&self) -> bool {
        replay::changed();
        replay::mark_invalidated(self);
        if self.contains_flag(DisplayObjectFlags::CACHE_INVALIDATED) {
            return false;
        }
        {
            let mut write = self.cell.borrow_mut();
            write.auto_blend.reset_settle();
            if let Some(cache) = &mut write.cache {
                cache.make_dirty();
            }
        }
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, true);
        true
    }

    fn clear_invalidate_flag(&self) {
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, false);
    }

    fn recheck_cache_as_bitmap(&self) {
        let mut write = self.cell.borrow_mut();
        let should_cache = self.is_bitmap_cached_preference() || !write.filters.is_empty();
        if should_cache {
            let cache = write.cache.get_or_insert_default();
            cache.auto_blend = false;
            cache.auto_redraw_streak = 0;
        } else if write.cache.as_ref().is_some_and(|c| !c.auto_blend) {
            write.cache = None;
        }
    }

    fn instantiated_by_timeline(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE)
    }

    fn set_instantiated_by_timeline(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE, value);
    }

    fn has_scroll_rect(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_SCROLL_RECT)
    }

    fn set_has_scroll_rect(&self, value: bool) {
        replay::changed();
        replay::mark_dirty(self);
        // AVM1 can enable the rectangle before supplying its coordinates.
        if value {
            self.ensure_extras();
        }
        self.set_flag(DisplayObjectFlags::HAS_SCROLL_RECT, value);
    }

    fn has_explicit_name(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME)
    }

    fn set_has_explicit_name(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME, value);
    }

    fn masker(&self) -> Option<DisplayObject<'gc>> {
        self.masker.get()
    }

    fn set_masker(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        replay::changed();
        replay::mark_dirty(this);
        unlock!(this, Self, masker).set(node);
    }

    fn maskee(&self) -> Option<DisplayObject<'gc>> {
        self.maskee.get()
    }

    fn set_maskee(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        replay::changed();
        replay::mark_dirty(this);
        unlock!(this, Self, maskee).set(node);
    }

    fn meta_data(&self) -> Option<Avm2Object<'gc>> {
        self.meta_data.get()
    }

    fn set_meta_data(this: &Write<Self>, value: Avm2Object<'gc>) {
        unlock!(this, Self, meta_data).set(Some(value));
    }

    pub fn has_matrix3d_stub(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB)
    }

    pub fn set_has_matrix3d_stub(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB, value)
    }
}

/// Indicates which kind of bounds should be returned by `self_bounds`.
/// In most cases `BoundsMode::Engine` should be used.
#[derive(Copy, Clone, Debug)]
pub enum BoundsMode {
    /// The bounds visible on the stage (e.g. takes MorphShape ratio into
    /// account). Used for hit testing and rendering.
    Engine,

    /// The bounds returned by ActionScript (e.g. doesn't take MorphShape
    /// ratio into account - always uses ratio 0 AKA start shape).
    /// This is used in AVM1 in MovieClip::getBounds(), getRect(), _width, _height, hitTest (object)
    /// Used in AVM2 in DO::getBounds(), width, height, hitTestObject()
    /// Used in both AVM1 and AVM2 for Transform.pixelBounds.
    Script,

    /// Like `BoundsMode::Script`, but excludes drawing and shape strokes from
    /// the final bounds. This is used to implement AVM2 `DisplayObject.getRect`
    ScriptWithoutStrokes,
}

impl BoundsMode {
    pub fn includes_strokes(self) -> bool {
        // All bounds modes except `ScriptWithoutStrokes` include strokes.
        !matches!(self, BoundsMode::ScriptWithoutStrokes)
    }
}

struct DrawCacheInfo {
    bitmap: BitmapInfo,
    dirty: bool,
    /// AQW build: `bitmap` was made for this draw (see `deferred_shapes`).
    fresh: bool,
    /// (With a reduced picture, its matrix is the object's matrix times the reduction.)
    base_transform: Transform,
    bounds: Rectangle<Twips>,
    draw_offset: Point<i32>,
    filters: Vec<Filter>,
    /// AQW build: how much smaller than on screen the picture is drawn (1: the same size).
    scale: f32,
    /// AQW build: where the part `bitmap` shows starts (see `visible_part`).
    part: Point<i32>,
    /// AQW build: a picture made for one draw into a bitmap (see `snapshot_filters`): the
    /// object's cache on the stage has nothing to do with it.
    snapshot: bool,
}

pub fn render_base<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    options: RenderOptions,
) {
    // AQW build: lean render (see `replay::lean_render`).
    let lean = context.recorder.as_deref().is_some_and(|r| r.is_lean());

    if options.skip_masks && this.maskee().is_some() {
        // Skip rendering masks (unless we are rendering one explicitly).
        return;
    }

    // AQW build: with frame interpolation, the walk may be recorded for the next pictures (see
    // `replay`): objects that depend on more than their transform are drawn again in each.
    let island = match context.recorder.as_deref_mut() {
        Some(recorder) => recorder.island_begin(
            &context.commands,
            this,
            &options,
            context.use_bitmap_cache && this.base().has_render_bitmap_cache(),
        ),
        None => false,
    };
    let mut recorded_node = false;
    // (Until its contents are walked.)
    let mut shifted = None;
    // AQW build: taken out of a window and put in again, it's something else (see
    // `scroll_window`).
    let fresh = (scroll_window::in_window() && this.base().interp.take_removed())
        .then(scroll_window::fresh);
    if options.apply_transform {
        let mut transform = this.base().transform(options.apply_matrix);
        let real = context
            .recorder
            .as_deref()
            .is_some_and(|r| r.recording())
            .then(|| transform.clone());
        let mut from = None;
        let mut follows = false;
        if options.apply_matrix {
            if lean
                && real.is_some()
                && let Some(recorder) = context.recorder.as_deref()
            {
                // (It may have been drawn without being walked: see `replay`.)
                recorder.catch_up(this);
            }
            // AQW build: frame interpolation (does nothing unless it's on).
            let place = transform.matrix;
            let scrolled = || is_scrolled_list(this, context.recorder.as_deref());
            let ratio = this.base().ratio.get();
            from = this.base().interp.blend(&mut transform, ratio, scrolled);
            follows = interp::active() && this.base().interp.follows();
            if follows {
                shifted = Some(interp::widen_dragged());
            } else if let Some((before, _)) = &from
                && before.tx == place.tx
                && (before.ty - place.ty).to_pixels().abs() >= interp::SHORT_SCROLL_PX
                && this.transformed_by_script()
                && scrolled()
            {
                let outer = || {
                    this.parent()
                        .map(|p| p.local_to_global_matrix())
                        .unwrap_or_default()
                };
                shifted = interp::widen(outer, (Twips::ZERO, place.ty - before.ty));
            }
        }
        if lean
            && !follows
            && let Some(real) = &real
            && replay::reuse_branch(context, this, &options, real, from)
        {
            // AQW build: nothing in its branch changed; it was drawn from the last recording.
            return;
        }
        if let (Some(real), Some(recorder)) = (real, context.recorder.as_deref_mut()) {
            recorded_node = recorder.push_node(
                &context.commands,
                context.transform_stack,
                real,
                from,
                &transform,
                this,
                options.skip_masks && options.apply_transform && options.apply_matrix,
                follows,
            );
        }
        context.transform_stack.push(&transform);
    }

    let blend_mode = this.blend_mode();
    let original_commands = if blend_mode != ExtendedBlendMode::Normal {
        Some(std::mem::take(&mut context.commands))
    } else {
        None
    };
    // (The list taken is the one drawn into so far.)
    let nested = match (&original_commands, context.recorder.as_deref_mut()) {
        (Some(taken), Some(recorder)) => recorder.nest_begin(taken),
        _ => false,
    };

    let swf_frame = interp::frame();
    let entered_alpha_or_shader = original_commands.is_some()
        && matches!(
            blend_mode,
            ExtendedBlendMode::Alpha | ExtendedBlendMode::Erase | ExtendedBlendMode::Shader
        );
    if entered_alpha_or_shader {
        context.alpha_or_shader_blend_depth += 1;
    }
    // Turu: if an explicit cached object's accumulated color transform makes its output
    // completely transparent under a no-op blend mode (outside any stencil-mask draw and outside
    // any enclosing Alpha/Erase/Shader blend), skip both cache redraw/filtering and drawing it.
    // Leaving any dirty flag intact ensures it redraws fresh the next time its alpha becomes
    // non-zero. Internal `auto_blend` caches are excluded so their eligibility/drop lifecycle
    // runs normally when `color_transform` leaves `IDENTITY`.
    let skip_transparent_cache = context.use_bitmap_cache
        && this.is_bitmap_cached()
        && options.skip_masks
        && context.stencil_mask_depth == 0
        && !context.commands.drawing_mask()
        && context.alpha_or_shader_blend_depth == 0
        && is_transparent_cache_skippable(
            blend_mode,
            &context.transform_stack.transform().color_transform,
        );
    let mut auto_cache_dropped = false;
    let mut draw_cache = !skip_transparent_cache
        && context.use_bitmap_cache
        && this.base().has_render_bitmap_cache();
    if draw_cache && this.base().has_auto_blend_cache() {
        if context.is_offscreen
            || !options.apply_transform
            || !options.apply_matrix
            || !options.skip_masks
            || context.stencil_mask_depth != 0
            || context.commands.drawing_mask()
        {
            // Turu: a draw it isn't for (into another picture, without its transform, or as a
            // mask, whose outline a picture's rectangle would replace).
            draw_cache = false;
        } else if !auto_blend_object_eligible(
            this,
            blend_mode,
            &context.transform_stack.transform().color_transform,
        ) {
            draw_cache = false;
            if !interp::dry() {
                this.base().drop_auto_blend_cache(None);
                auto_cache_dropped = true;
            }
        }
    }
    let cache_info = if draw_cache {
        let mut cache_info: Option<DrawCacheInfo> = None;
        let base_transform = context.transform_stack.transform();
        // AQW build: times the reduction of the cached pictures this one is drawn into.
        let view_matrix = filter_view_matrix(context.stage.view_matrix());
        let name = this.name();
        let opaque_background = this.opaque_background();
        let scrolled = this.scroll_rect().is_some();
        let mut filters = copy_cache_filters(&this.filters());
        let swf_version = this.swf_version();
        filters.retain(|f| !f.impotent());
        // AQW build: with frame interpolation, a glow that pulses is drawn in between too.
        let filters_blended = this.base().interp.blend_filters(&mut filters);
        // AQW build: a picture too big for Flash's limits is drawn smaller (`scale` < 1) and
        // stretched back, instead of the object losing its filters (see `cache_reduction`).
        // `cache_matrix` is the object's matrix times the reduction, `bounds` measured with it.
        let (scale, cache_matrix, bounds) = cache_reduction(
            this,
            &base_transform.matrix,
            &view_matrix,
            &filters,
            opaque_background,
            swf_version,
            context.layers.as_deref_mut(),
        );
        let cache_transform = Transform {
            matrix: cache_matrix,
            ..base_transform.clone()
        };

        // AQW build: logged after the cache borrow ends (it reads the object's filters).
        let mut log_oversize = false;
        let oversize_matrix = base_transform.matrix;
        // Turu: an automatic cache that is redrawn all the time, or can't be made, is given up.
        let mut drop_auto = false;
        let mut auto_stable = false;
        if let Some(cache) = &mut *this.base().bitmap_cache_mut() {
            let base_transform = cache_transform;
            let bounds = stabilize_cache_bounds(cache, bounds, &base_transform.matrix);
            let width = bounds.width().to_pixels().ceil().max(0.0);
            let height = bounds.height().to_pixels().ceil().max(0.0);
            let fits = if cache.auto_blend {
                scale == 1.0
                    && (1.0..=AUTO_BLEND_MAX_DIM).contains(&width)
                    && (1.0..=AUTO_BLEND_MAX_DIM).contains(&height)
            } else {
                width <= u16::MAX as f64 && height <= u16::MAX as f64
            };
            if fits {
                let width = width as u32;
                let height = height as u32;
                let mut filter_rect = Rectangle {
                    x_min: Twips::ZERO,
                    x_max: Twips::from_pixels_i32(width as i32),
                    y_min: Twips::ZERO,
                    y_max: Twips::from_pixels_i32(height as i32),
                };
                let stage_matrix = scaled_matrix(&view_matrix, scale);
                for filter in &mut filters {
                    // Scaling is done by *stage view matrix* only, nothing in-between
                    filter.scale(stage_matrix.a, stage_matrix.d);
                    filter_rect = render_filter_dest_rect(filter, filter_rect);
                }
                let filter_rect = Rectangle {
                    x_min: filter_rect.x_min.to_pixels().floor() as i32,
                    x_max: filter_rect.x_max.to_pixels().ceil() as i32,
                    y_min: filter_rect.y_min.to_pixels().floor() as i32,
                    y_max: filter_rect.y_max.to_pixels().ceil() as i32,
                };
                let draw_offset = Point::new(filter_rect.x_min, filter_rect.y_min);
                let contents_moving = interp::active()
                    && (cache.aqw_changed_frame == interp::frame()
                        || filters_blended
                        || (cache.aqw_moved_frame == interp::frame()
                            && !self_check::fault_as_201()));
                // AQW build: drawn blank, left as it was, or drawn with a cached part that
                // was, because shapes weren't ready (see `deferred_shapes`), and they are now:
                // drawn again. (A cached object this one is drawn into waits for the same
                // shapes, so it's walked again, and this one with it, in the same picture.)
                // AQW build: a self-check's dry walk (see `self_check`) changes no cache: it
                // notes which would be drawn again, and draws what they hold.
                let dry = interp::dry();
                let shapes_pending = cache.bitmap.as_ref().is_some_and(|bitmap| {
                    if dry {
                        graphic::deferred_shapes::cache_pending_done(&bitmap.handle)
                    } else {
                        graphic::deferred_shapes::take_cache_pending(&bitmap.handle)
                    }
                });
                let settling = cache.aqw_moved_frame != 0
                    && cache.aqw_moved_frame != interp::frame()
                    && !self_check::fault_as_201();
                // AQW build: where it's seen (see `visible_part`). Not for one that is placed
                // in another way than by its corner.
                let view = (scale == 1.0
                    && base_transform.tz == 0.0
                    && base_transform.perspective_projection.is_none()
                    && opaque_background.is_none()
                    && !scrolled)
                    .then(|| visible_part::View {
                        corner: (
                            bounds.x_min.to_pixels() + f64::from(draw_offset.x),
                            bounds.y_min.to_pixels() + f64::from(draw_offset.y),
                        ),
                        window: TLS.with(|tls| tls.cache_window.get()).unwrap_or_else(|| {
                            let viewport = context.renderer.viewport_dimensions();
                            (viewport.width, viewport.height)
                        }),
                    });
                let redraw = contents_moving
                    || settling
                    || shapes_pending
                    || cache.is_dirty(&base_transform.matrix, width, height);
                let part_missing = !redraw
                    && cache
                        .aqw_part
                        .is_some_and(|part| view.is_none_or(|view| !part.covers(view, &filters)));
                let redraw = redraw || part_missing;
                if !dry {
                    let had_bitmap = cache.bitmap.is_some();
                    (drop_auto, auto_stable) = cache.record_auto_blend_frame(
                        swf_frame,
                        had_bitmap,
                        redraw,
                        shapes_pending,
                    );
                }
                if dry {
                    if redraw {
                        let why = if contents_moving {
                            "its contents move in this frame"
                        } else if settling {
                            "it was drawn in between two frames"
                        } else if shapes_pending {
                            "its shapes are done"
                        } else if cache.bitmap.is_none() {
                            "it has no picture"
                        } else if cache.source_width != width || cache.source_height != height {
                            "its size changed"
                        } else if cache.matrix_a.is_nan() {
                            "it was invalidated"
                        } else if part_missing {
                            "more of it came into view"
                        } else {
                            "its scale or rotation changed"
                        };
                        self_check::would_redraw(
                            this,
                            cache.bitmap.as_ref().map(|b| &b.handle),
                            why,
                        );
                    }
                    let draw_offset = part_offset(draw_offset, cache.aqw_part);
                    cache_info = cache.bitmap().map(|bitmap| DrawCacheInfo {
                        bitmap,
                        dirty: false,
                        fresh: false,
                        base_transform,
                        bounds,
                        draw_offset,
                        filters,
                        scale,
                        part: visible_part::Part::origin(cache.aqw_part),
                        snapshot: false,
                    });
                } else if drop_auto {
                    cache_info = None;
                } else if redraw {
                    cache.aqw_moved_frame = if filters_blended { interp::frame() } else { 0 };
                    let (texture_width, texture_height) = cache_texture_size(
                        filter_rect.width() as u32,
                        filter_rect.height() as u32,
                        &filters,
                        opaque_background,
                    );
                    // (Flash's limits are about the whole object.)
                    let acceptable =
                        cache_size_acceptable(texture_width, texture_height, swf_version);
                    if part_missing {
                        cache.aqw_redraws.missed();
                    }
                    cache.aqw_part = cache.aqw_redraws.redraw(
                        interp::frame(),
                        (texture_width, texture_height),
                        view,
                        &filters,
                    );
                    let (texture_width, texture_height) = cache
                        .aqw_part
                        .map_or((texture_width, texture_height), |part| {
                            (part.width, part.height)
                        });
                    let draw_offset = part_offset(draw_offset, cache.aqw_part);
                    let fresh = cache.update(
                        context.renderer,
                        base_transform.matrix,
                        width,
                        height,
                        texture_width,
                        texture_height,
                        draw_offset,
                        acceptable,
                    );
                    drop_auto = cache.auto_blend && cache.bitmap.is_none();
                    cache_info = cache.bitmap().map(|bitmap| DrawCacheInfo {
                        fresh,
                        bitmap,
                        dirty: true,
                        base_transform,
                        bounds,
                        draw_offset,
                        filters,
                        scale,
                        part: visible_part::Part::origin(cache.aqw_part),
                        snapshot: false,
                    });
                } else {
                    let draw_offset = part_offset(draw_offset, cache.aqw_part);
                    cache_info = cache.bitmap().map(|bitmap| DrawCacheInfo {
                        bitmap,
                        dirty: false,
                        fresh: false,
                        base_transform,
                        bounds,
                        draw_offset,
                        filters,
                        scale,
                        part: visible_part::Part::origin(cache.aqw_part),
                        snapshot: false,
                    });
                }
            } else if interp::dry() {
                self_check::unsure("a cached object in it is too big to cache");
                cache_info = None;
            } else if cache.auto_blend {
                drop_auto = true;
                cache_info = None;
            } else {
                if !cache.warned_for_oversize {
                    tracing::warn!(
                        "Skipping cacheAsBitmap for incredibly large object {:?} ({width} x {height})",
                        name
                    );
                    cache.warned_for_oversize = true;
                    log_oversize = true;
                }
                cache.clear();
                cache_info = None;
            }
        }
        if auto_stable {
            this.base().cell.borrow_mut().auto_blend.reset_backoff();
        }
        if drop_auto {
            this.base().drop_auto_blend_cache(Some(swf_frame));
            auto_cache_dropped = true;
        }
        if log_oversize {
            // AQW build: say which part of the object has the huge bounds.
            aqw_log_oversize_parts(this, &oversize_matrix, &view_matrix, 0);
        }
        cache_info
    } else if let Some(scale) = snapshot_filters::scale() {
        // AQW build: inside a draw into a bitmap, its filters are drawn (see `snapshot_filters`).
        snapshot_cache_info(this, context, scale)
    } else {
        None
    };

    if auto_cache_dropped {
        replay::changed();
        replay::mark_dirty(&this.base());
    }

    // We can't hold `cache` (which will hold `base`), so this is split up
    if skip_transparent_cache {
        // Nothing to draw; epilogue balances `original_commands`, `transform_stack`, and `replay`.
    } else if let Some(cache_info) = cache_info {
        // In order to render an object to a texture, we need to draw its entire bounds.
        // Calculate the offset from tx/ty in order to accommodate any drawings that extend the bounds
        // negatively
        let offset_x = cache_info.bounds.x_min - cache_info.base_transform.matrix.tx
            + Twips::from_pixels_i32(cache_info.draw_offset.x);
        let offset_y = cache_info.bounds.y_min - cache_info.base_transform.matrix.ty
            + Twips::from_pixels_i32(cache_info.draw_offset.y);
        aqw_trace_cache_placement(this, &cache_info, offset_x, offset_y);

        // AQW build: drawn from its kept picture: is that what its contents draw now?
        if !cache_info.dirty && !cache_info.snapshot && self_check::cache_verify() && !interp::dry()
        {
            aqw_verify_cache(this, context, &cache_info);
        }

        if cache_info.dirty {
            // Each cache starts at its own origin. Borrow spare capacity
            // from this picture's stack, including for nested filtered sprites.
            context.transform_stack.push_root(&Transform {
                color_transform: Default::default(),
                matrix: Matrix {
                    tx: -offset_x,
                    ty: -offset_y,
                    ..cache_info.base_transform.matrix
                },
                perspective_projection: cache_info.base_transform.perspective_projection,
                tz: Default::default(),
            });
            let mut offscreen_context = RenderContext {
                layers: context.layers.take(),
                recorder: None,
                renderer: context.renderer,
                commands: CommandList::new(),
                cache_draws: context.cache_draws,
                gc_context: context.gc_context,
                library: context.library,
                ui: context.ui,
                transform_stack: context.transform_stack,
                is_offscreen: true,
                use_bitmap_cache: true,
                stage: context.stage,
                stencil_mask_depth: 0,
                alpha_or_shader_blend_depth: 0,
            };
            // AQW build: the cached objects walked inside this one list it as an ancestor
            // (see `deferred_shapes`).
            graphic::deferred_shapes::enter_cache(&cache_info.bitmap.handle);
            // AQW build: cached objects inside a reduced picture scale their filters with it.
            let (outer_scale, outer_window) = TLS.with(|tls| {
                (
                    tls.cache_scale
                        .replace(tls.cache_scale.get() * cache_info.scale),
                    tls.cache_window
                        .replace(Some((cache_info.bitmap.width, cache_info.bitmap.height))),
                )
            });
            let outer_part = visible_part::enter(cache_info.part);
            let blends_before = interp::blends();
            replay::layers::draw(this, &mut offscreen_context);
            visible_part::enter(outer_part);
            TLS.with(|tls| {
                tls.cache_scale.set(outer_scale);
                tls.cache_window.set(outer_window);
            });
            let ancestors = graphic::deferred_shapes::leave_cache();
            // AQW build: drawn in between two frames (see `aqw_moved_frame`).
            if interp::blends() != blends_before
                && let Some(cache) = &mut *this.base().bitmap_cache_mut()
            {
                cache.aqw_moved_frame = interp::frame();
            }
            // AQW build: what it's drawn from, for the check (see `self_check`).
            if self_check::cache_verify()
                && let Some(cache) = &mut *this.base().bitmap_cache_mut()
            {
                self_check::drawn(
                    &mut cache.aqw_verify,
                    &cache_info.bitmap.handle,
                    offscreen_context.transform_stack.transform(),
                    &offscreen_context.commands.commands,
                    &cache_info.filters,
                    this.opaque_background().unwrap_or_default(),
                );
            }
            offscreen_context.transform_stack.pop();
            let layers = offscreen_context.layers.take();
            offscreen_context.cache_draws.push(BitmapCacheEntry {
                handle: cache_info.bitmap.handle.clone(),
                commands: offscreen_context.commands,
                clear: this.opaque_background().unwrap_or_default(),
                filters: cache_info.filters,
                fresh: cache_info.fresh,
                ancestors,
            });
            context.layers = layers;
        } else {
            recycle_cache_filters(cache_info.filters);
        }

        // When rendering it back, ensure we're only keeping the translation - scale/rotation is within the image already
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| {
                let region = cache_info.bitmap.full_region();
                let mut matrix = if cache_info.scale == 1.0 {
                    Matrix {
                        tx: context.transform_stack.transform().matrix.tx + offset_x,
                        ty: context.transform_stack.transform().matrix.ty + offset_y,
                        ..Default::default()
                    }
                } else {
                    // AQW build: a reduced picture (its offsets are in its own, smaller pixels)
                    // is stretched back to its size on screen.
                    let inverse = 1.0 / f64::from(cache_info.scale);
                    Matrix {
                        a: inverse as f32,
                        d: inverse as f32,
                        tx: context.transform_stack.transform().matrix.tx
                            + Twips::from_pixels(offset_x.to_pixels() * inverse),
                        ty: context.transform_stack.transform().matrix.ty
                            + Twips::from_pixels(offset_y.to_pixels() * inverse),
                        ..Default::default()
                    }
                };
                visible_part::snapped(&mut matrix, cache_info.part, |matrix| {
                    PixelSnapping::Always.apply(matrix);
                });
                context.commands.render_bitmap(
                    cache_info.bitmap.handle,
                    Transform {
                        matrix,
                        color_transform: cache_info.base_transform.color_transform,
                        perspective_projection: cache_info.base_transform.perspective_projection,
                        tz: cache_info.base_transform.tz,
                    },
                    true,
                    PixelSnapping::Always, // cacheAsBitmap forces pixel snapping
                    region,
                )
            },
            &options,
        );
    } else {
        let cmd_start = context.commands.commands.len();
        if let Some(background) = this.opaque_background() {
            // This is intended for use with cacheAsBitmap, but can be set for non-cached objects too
            // It wants the entire bounding box to be cleared before any draws happen
            let bounds: Rectangle<Twips> = this.render_bounds_with_transform(
                &context.transform_stack.transform().matrix,
                true,
                &filter_view_matrix(context.stage.view_matrix()),
            );
            context
                .commands
                .draw_rect(background, Matrix::create_box_from_rectangle(&bounds));
        }
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| this.render_self(context),
            &options,
        );
        // Turu: auto-cache settled containers with many complex blends (Overlay/HardLight/etc.)
        // so static blend-heavy armors collapse dozens of render passes into one bitmap quad.
        let cur_transform = context.transform_stack.transform();
        if !auto_cache_dropped
            && auto_blend_cache_enabled()
            && context.use_bitmap_cache
            && context.renderer.is_offscreen_supported()
            && !interp::dry()
            && !context.is_offscreen
            && options.apply_transform
            && options.apply_matrix
            && options.skip_masks
            && context.stencil_mask_depth == 0
            && !context.commands.drawing_mask()
            && auto_blend_object_eligible(this, blend_mode, &cur_transform.color_transform)
        {
            let mut needs_replay_dirty = false;
            let mut needs_replay_changed = false;
            let m = cur_transform.matrix;
            let lin = [m.a, m.b, m.c, m.d];
            let (in_cooldown, decided) = {
                let base = this.base();
                let mut cell = base.cell.borrow_mut();
                let in_cooldown = cell.auto_blend.tick_cooldown(swf_frame);
                let decided = cell.cache.is_some()
                    || cell.auto_blend.is_unfit(swf_frame, lin, &base.render_note);
                (in_cooldown, decided)
            };
            if in_cooldown {
                // Keep walking under `lean_render` so cooldown advances while idle instead of
                // freezing permanently in a reused static branch.
                needs_replay_dirty = true;
            } else if !decided {
                let (complex_count, has_base) =
                    analyze_auto_blend_commands(&context.commands.commands[cmd_start..]);
                // (A transform that isn't a number never settles.)
                if complex_count >= AUTO_BLEND_LIMB_THRESHOLD
                    && has_base
                    && lin.iter().all(|value| value.is_finite())
                {
                    let settled = this.base().cell.borrow_mut().auto_blend.record_eligible(
                        swf_frame,
                        lin,
                        complex_count,
                    );
                    // Measured only once it has settled: that goes through everything in the
                    // container, and the containers around this one do it again. Done in every
                    // picture, it took ~15% of the engine thread in a crowded room.
                    let fits = !settled
                        || auto_blend_size_fits(&this.render_bounds_with_transform(
                            &m,
                            false,
                            &filter_view_matrix(context.stage.view_matrix()),
                        ));
                    let base = this.base();
                    let mut cell = base.cell.borrow_mut();
                    if !fits {
                        cell.auto_blend.note_unfit(lin);
                    } else if settled {
                        cell.cache = Some(Box::new(BitmapCache {
                            auto_blend: true,
                            auto_last_frame: u64::MAX,
                            auto_clean_since: u64::MAX,
                            ..Default::default()
                        }));
                        needs_replay_changed = true;
                    }
                    // Without a cache yet too: walk once more on the next SWF frame (even under
                    // lean render) so settling advances — including when cooldown exited on this
                    // same SWF frame and deferred the first settle step.
                    needs_replay_dirty = fits;
                } else {
                    this.base().cell.borrow_mut().auto_blend.reset_settle();
                }
            }
            if needs_replay_changed {
                replay::changed();
            }
            if needs_replay_dirty {
                replay::mark_dirty(&this.base());
            }
        }
    }

    if entered_alpha_or_shader {
        context.alpha_or_shader_blend_depth -= 1;
    }

    if let Some(original_commands) = original_commands {
        let nested_ops = if nested {
            context
                .recorder
                .as_deref_mut()
                .map(|r| r.nest_close(&context.commands))
        } else {
            None
        };
        let sub_commands = std::mem::replace(&mut context.commands, original_commands);
        let render_blend_mode = if let ExtendedBlendMode::Shader = blend_mode {
            // Note - Flash appears to let you set blend mode to shader
            // without having blend shader set.  In this case, Flash seems
            // to fall back to a normal blend.
            if let Some(shader) = this.blend_shader() {
                RenderBlendMode::Shader(shader)
            } else {
                RenderBlendMode::Builtin(swf::BlendMode::Normal)
            }
        } else {
            RenderBlendMode::Builtin(blend_mode.try_into().unwrap())
        };
        let maskers = context.commands.maskers();
        // If there's nothing to draw, throw away the blend entirely.
        if !sub_commands.is_empty() {
            context
                .commands
                .blend(sub_commands, render_blend_mode.clone());
        }
        if let (Some(ops), Some(recorder)) = (nested_ops, context.recorder.as_deref_mut()) {
            recorder.nest_end(&context.commands, ops, render_blend_mode, maskers);
        }
    }

    drop((shifted, fresh));
    if options.apply_transform {
        if recorded_node && let Some(recorder) = context.recorder.as_deref_mut() {
            recorder.pop_node(&context.commands);
        }
        context.transform_stack.pop();
    }
    if island && let Some(recorder) = context.recorder.as_deref_mut() {
        recorder.island_end(&context.commands);
    }
}

/// AQW build: `RUFFLE_CACHE_VERIFY` (see `self_check`): `this` is drawn from its kept picture
/// (`info`); once per SWF frame its contents are walked again, dry, inside the transform they
/// were drawn inside, and compared with what the picture was drawn from.
fn aqw_verify_cache<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    info: &DrawCacheInfo,
) {
    let handle = &info.bitmap.handle;
    if graphic::deferred_shapes::cache_waits(handle) {
        // Waiting for shapes: it keeps its last picture on purpose.
        self_check::waiting();
        return;
    }
    let Some(root) = this
        .base()
        .bitmap_cache_mut()
        .as_mut()
        .and_then(|cache| self_check::due(&mut cache.aqw_verify))
    else {
        return;
    };
    let mut transform_stack = TransformStack::new();
    transform_stack.push(&root);
    let mut scratch = Vec::new();
    let mut offscreen_context = RenderContext {
        layers: None,
        recorder: None,
        renderer: context.renderer,
        commands: CommandList::new(),
        cache_draws: &mut scratch,
        gc_context: context.gc_context,
        library: context.library,
        ui: context.ui,
        transform_stack: &mut transform_stack,
        is_offscreen: true,
        use_bitmap_cache: true,
        stage: context.stage,
        stencil_mask_depth: 0,
        alpha_or_shader_blend_depth: 0,
    };
    interp::dry_begin();
    self_check::dry_scope();
    graphic::deferred_shapes::enter_cache(handle);
    let (outer_scale, outer_window) = TLS.with(|tls| {
        (
            tls.cache_scale.replace(tls.cache_scale.get() * info.scale),
            tls.cache_window
                .replace(Some((info.bitmap.width, info.bitmap.height))),
        )
    });
    let outer_part = visible_part::enter(info.part);
    this.render_self(&mut offscreen_context);
    visible_part::enter(outer_part);
    TLS.with(|tls| {
        tls.cache_scale.set(outer_scale);
        tls.cache_window.set(outer_window);
    });
    graphic::deferred_shapes::leave_cache();
    interp::dry_end();
    let commands = offscreen_context.commands.commands;
    // (Out of the cache while it's judged: the report reads the object.)
    let Some(mut slot) = this
        .base()
        .bitmap_cache_mut()
        .as_mut()
        .map(|cache| std::mem::take(&mut cache.aqw_verify))
    else {
        return;
    };
    self_check::judge(
        this,
        &mut slot,
        &commands,
        &info.filters,
        this.opaque_background().unwrap_or_default(),
    );
    if let Some(cache) = &mut *this.base().bitmap_cache_mut() {
        cache.aqw_verify = slot;
    }
}

/// AQW build: whether `this` is a list that a script scrolls (asked with frame interpolation
/// on, when it moved straight up or down): it's seen through a window, a mask of its own or of
/// its parent's, and what's in it was there in the frame before, at the same place. AQW's
/// quests, factions, options and house are made like that (its shops and inventories are
/// windows, see `scroll_window`). (A list that was filled anew, for another tab, is put back to
/// its start: that is no scrolling.) A map's effect that starts over under a mask is moved by
/// its timeline, and a character isn't masked.
pub(crate) fn is_scrolled_list<'gc>(
    this: DisplayObject<'gc>,
    recorder: Option<&replay::Recorder<'gc>>,
) -> bool {
    if !this.transformed_by_script() {
        return false;
    }
    let window = this.masker().is_some()
        || this.parent().is_some_and(|parent| {
            parent.scroll_rect().is_some()
                || parent.as_container().is_some_and(|siblings| {
                    let depth = this.depth();
                    siblings
                        .iter_render_list()
                        .any(|mask| mask.depth() < depth && depth <= mask.clip_depth())
                })
        });
    window
        && this.as_container().is_some_and(|rows| {
            let mut stayed = false;
            for row in rows.iter_render_list() {
                if let Some(recorder) = recorder {
                    // (It may have been drawn without being walked: see `replay`.)
                    recorder.catch_up(row);
                }
                match row.base().interp.previous_matrix() {
                    // (The mail: the rows go the other way, each with another mail then.)
                    Some(was)
                        if (was.tx, was.ty) != (row.base().matrix().tx, row.base().matrix().ty) =>
                    {
                        return false;
                    }
                    Some(_) => stayed = true,
                    None => {}
                }
            }
            stayed
        })
}

/// AQW build: `this`'s scroll rect as far as its corner is concerned, as it's drawn with frame
/// interpolation.
fn drawn_scroll(this: DisplayObject<'_>) -> Option<(Twips, Twips)> {
    let rect = this.scroll_rect()?;
    let base = this.base();
    let extra = base.extra.get()?;
    Some(extra.window.peek(&rect))
}

/// AQW build: `local_to_global_matrix` with the matrices objects are drawn with during frame
/// interpolation.
fn blended_global_matrix(object: DisplayObject<'_>) -> Matrix {
    let base = object.base();
    let mut matrix = base.interp.peek(base.matrix());
    if let Some((x, y)) = drawn_scroll(object) {
        matrix *= Matrix::translate(-x, -y);
    }
    let mut node = object.parent();
    while let Some(display_object) = node {
        if display_object.as_stage().is_some() {
            break;
        }
        if let Some((x, y)) = drawn_scroll(display_object) {
            matrix = Matrix::translate(-x, -y) * matrix;
        }
        let base = display_object.base();
        matrix = base.interp.peek(base.matrix()) * matrix;
        node = display_object.parent();
    }
    matrix
}

/// This applies the **standard** method of `mask` and `scrollRect`.
///
/// It uses the stencil buffer so that any pixel drawn in the mask will allow the inner contents to show.
/// This is what is used for most cases, except for cacheAsBitmap-on-cacheAsBitmap.
pub fn apply_standard_mask_and_scroll<'gc, F>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    draw: F,
    options: &RenderOptions,
) where
    F: FnOnce(&mut RenderContext<'_, 'gc>),
{
    let scroll_rect_matrix = if let Some(rect) = this.scroll_rect() {
        let cur_transform = context.transform_stack.transform();
        // The matrix we use for actually drawing a rectangle for cropping purposes
        // Note that we do *not* apply the translation yet
        Some(
            cur_transform.matrix
                * Matrix::scale(
                    rect.width().to_pixels() as f32,
                    rect.height().to_pixels() as f32,
                ),
        )
    } else {
        None
    };

    // (Until its contents are walked.)
    let mut _shifted = None;
    let mut _inside = None;
    let mut glide = None;
    let base = this.base();
    let window = base.extra.get().map(|extra| &extra.window);
    let mut object_matrix = Matrix::IDENTITY;
    let rows = || -> Vec<scroll_window::Row> {
        let rows = this.as_container();
        let rows = rows.iter().flat_map(|rows| rows.iter_render_list());
        // (Taken out and put in again, it's another one.)
        let which = |row: DisplayObject<'gc>| {
            row.as_ptr() as usize | usize::from(row.base().interp.was_removed())
        };
        rows.map(|row| (which(row), row.x(), row.y())).collect()
    };
    if let Some(rect) = this.scroll_rect() {
        // AQW build: with frame interpolation, it's scrolled part of the way.
        _inside = Some(scroll_window::Inside::enter());
        if interp::active() {
            object_matrix = context.transform_stack.transform().matrix;
            glide = window.and_then(|window| window.draw(&rect, base.interp.was_drawn(), rows));
        }
        let (x, y) = glide
            .as_ref()
            .map_or((rect.x_min, rect.y_min), |glide| glide.corner);
        if let Some(glide) = &glide {
            let outer = || this.local_to_global_matrix_without_own_scroll_rect();
            _shifted = interp::widen(outer, glide.far);
        }
        // Translate everything that we render (including DisplayObject.mask)
        context.transform_stack.push(&Transform {
            matrix: Matrix::translate(-x, -y),
            color_transform: Default::default(),
            perspective_projection: None,
            tz: 0.0,
        });
    }

    let mask = this.get_render_mask();
    let mut mask_transform = ruffle_render::transform::Transform::default();
    if let RenderMask::Stencil(m) | RenderMask::Alpha(m) = mask {
        if interp::active() {
            // AQW build: with frame interpolation, the mask goes where both are drawn.
            if options.apply_transform {
                mask_transform.matrix = blended_global_matrix(this).inverse().unwrap_or_default();
            }
            mask_transform.matrix *= blended_global_matrix(m);
        } else {
            if options.apply_transform {
                mask_transform.matrix = this.global_to_local_matrix().unwrap_or_default();
            }
            mask_transform.matrix *= m.local_to_global_matrix();
        }
    }
    if let RenderMask::Stencil(m) = mask {
        context.commands.push_mask();
        context.transform_stack.push(&mask_transform);
        context.stencil_mask_depth += 1;
        m.render_self(context);
        context.stencil_mask_depth -= 1;
        context.transform_stack.pop();
        context.commands.activate_mask();
    }

    // There are two parts to 'DisplayObject.scrollRect':
    // a scroll effect (translation), and a crop effect.
    // This scroll is implementing by applying a translation matrix
    // when we defined 'scroll_rect_matrix'.
    // The crop is implemented as a rectangular mask using the height
    // and width provided by 'scrollRect'.

    // Note that this mask is applied *in addition to* a mask defined
    // with 'DisplayObject.mask'. We will end up rendering content that
    // lies in the intersection of the scroll rect and DisplayObject.mask,
    // which is exactly the behavior that we want.
    // AQW build: if some of what it shows on its way isn't there any more, it's drawn in parts.
    let parts = (glide.as_ref().zip(this.scroll_rect()))
        .filter(|(glide, _)| glide.has_strips())
        .map(|(glide, rect)| (glide, (rect.width().to_pixels(), rect.height().to_pixels())));
    let scroll_rect_matrix = match parts {
        // (Nothing at all of what's there: an empty part.)
        Some((glide, size)) => {
            let nothing = object_matrix * Matrix::scale(0.0, 0.0);
            Some(glide.rest(&object_matrix, size).unwrap_or(nothing))
        }
        None => scroll_rect_matrix,
    };
    if let Some(rect_mat) = scroll_rect_matrix {
        context.commands.push_mask();
        // The color doesn't matter, as this is a mask.
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.activate_mask();
    }
    let content_start = context.commands.commands.len();

    if let RenderMask::Alpha(m) = mask {
        let original_commands = std::mem::take(&mut context.commands);

        draw(context);

        let maskee_commands = std::mem::take(&mut context.commands);

        context.transform_stack.push(&mask_transform);
        let options = RenderOptions {
            skip_masks: false,
            apply_matrix: false,
            ..Default::default()
        };
        m.render_with_options(context, options);
        context.transform_stack.pop();

        let mask_commands = std::mem::replace(&mut context.commands, original_commands);

        context
            .commands
            .render_alpha_mask(maskee_commands, mask_commands);
    } else {
        draw(context);
    }

    if glide.is_some()
        && let Some(window) = window
    {
        // AQW build: for when it's scrolled. (Not if it's one cached picture, which will be drawn
        // anew.)
        let usable = matches!(mask, RenderMask::None)
            && !(context.use_bitmap_cache && this.is_bitmap_cached())
            && context.commands.maskers() == 0
            && scroll_window::upright(&object_matrix);
        let matrix = context.transform_stack.transform().matrix;
        let commands = usable.then(|| &context.commands.commands[content_start..]);
        window.keep(matrix, commands, rows);
    }
    if let Some(rect_mat) = scroll_rect_matrix {
        // Draw the rectangle again after deactivating the mask,
        // to reset the stencil buffer.
        context.commands.deactivate_mask();
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.pop_mask();
    }
    if let Some((glide, size)) = parts {
        glide.draw_strips(&object_matrix, size, &mut context.commands);
    }

    if let RenderMask::Stencil(m) = mask {
        context.commands.deactivate_mask();
        context.transform_stack.push(&mask_transform);
        context.stencil_mask_depth += 1;
        m.render_self(context);
        context.stencil_mask_depth -= 1;
        context.transform_stack.pop();
        context.commands.pop_mask();
    }

    if scroll_rect_matrix.is_some() {
        // Remove the translation that we pushed
        context.transform_stack.pop();
    }
}

#[enum_trait_object(
    #[derive(Clone, Collect, Debug, Copy)]
    #[collect(no_drop)]
    pub enum DisplayObject<'gc> {
        Stage(Stage<'gc>),
        Bitmap(Bitmap<'gc>),
        Avm1Button(Avm1Button<'gc>),
        Avm2Button(Avm2Button<'gc>),
        EditText(EditText<'gc>),
        TextLine(TextLine<'gc>),
        Graphic(Graphic<'gc>),
        MorphShape(MorphShape<'gc>),
        MovieClip(MovieClip<'gc>),
        Text(Text<'gc>),
        Video(Video<'gc>),
        LoaderDisplay(LoaderDisplay<'gc>)
    }
)]
pub trait TDisplayObject<'gc>:
    'gc + Clone + Copy + Collect<'gc> + Debug + Into<DisplayObject<'gc>>
{
    fn base(self) -> Gc<'gc, DisplayObjectBase<'gc>>;

    #[no_dynamic]
    fn as_ptr(self) -> *const DisplayObjectPtr {
        Gc::as_ptr(self.base()).cast()
    }

    /// The `SCALE_ROTATION_CACHED` flag should only be set in SWFv5+.
    /// So scaling/rotation values always have to get recalculated from the matrix in SWFv4.
    /// SWF version 0 means non-SWF content (a loaded image); since loading images requires
    /// `loadMovie` (SWFv5+) or `MovieClipLoader` (SWFv6+), this can't occur in a SWFv4 context.
    /// Therefore, loaded images are supposed to work the way SWF >= 5 movies do in this regard,
    /// but the SWF version of the MovieClips created for loaded images can't inherit their
    /// version from the loading movie - they have to be reported as -1 to ActionScript.
    #[no_dynamic]
    fn set_scale_rotation_cached(self) {
        if self.swf_version() == 0 || self.swf_version() >= 5 {
            self.base().set_scale_rotation_cached(true);
        }
    }

    fn id(self) -> CharacterId;

    #[no_dynamic]
    fn depth(self) -> Depth {
        self.base().depth()
    }

    #[no_dynamic]
    fn set_depth(self, depth: Depth) {
        self.base().set_depth(depth)
    }

    /// The untransformed inherent bounding box of this object.
    /// These bounds do **not** include child DisplayObjects.
    /// To get the bounds including children, use `bounds`, `local_bounds`, or `world_bounds`.
    ///
    /// The `mode` parameter indicates which kind of bounds to return:
    /// - `BoundsMode::Engine`: Actual visual bounds (for hit testing, rendering)
    /// - `BoundsMode::Script`: Bounds as reported by ActionScript (some objects like MorphShape
    ///   always return the start shape's bounds)
    ///
    /// Implementors must override this method.
    /// Leaf DisplayObjects should return their bounds.
    /// Composite DisplayObjects that only contain children should return `Default::default()`
    fn self_bounds(self, mode: BoundsMode) -> Rectangle<Twips>;

    /// The untransformed bounding box of this object including children.
    #[no_dynamic]
    fn bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&Matrix::default(), mode)
    }

    /// The local bounding box of this object including children, in its parent's coordinate system.
    #[no_dynamic]
    fn local_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&self.base().matrix(), mode)
    }

    /// The world bounding box of this object including children, relative to the stage.
    ///
    /// For an object with a scroll rect, this is the area of the stage the
    /// scroll rect is visible in.
    #[no_dynamic]
    fn world_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        // `bounds_with_transform` returns the scroll rect's size starting at
        // the origin, so we must not apply the scroll rect's own translation.
        self.bounds_with_transform(&self.local_to_global_matrix_without_own_scroll_rect(), mode)
    }

    /// The world bounding box of this object, as reported by `Transform.pixelBounds`.
    fn pixel_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.world_bounds(mode)
    }

    /// Bounds used for drawing debug rects and picking objects.
    #[no_dynamic]
    fn debug_rect_bounds(self) -> Rectangle<Twips> {
        // Make the rect at least as big as highlight bounds to ensure that anything
        // interactive is also highlighted even if not included in world bounds.
        let highlight_bounds = self
            .as_interactive()
            .map(|int| int.highlight_bounds())
            .unwrap_or_default();
        self.world_bounds(BoundsMode::Engine)
            .union(&highlight_bounds)
    }

    /// Gets the bounds of this object and all children, transformed by a given matrix.
    /// This function recurses down and transforms the AABB each child before adding
    /// it to the bounding box. This gives a tighter AABB then if we simply transformed
    /// the overall AABB.
    ///
    /// The `mode` parameter indicates which kind of bounds to return.
    fn bounds_with_transform(self, matrix: &Matrix, mode: BoundsMode) -> Rectangle<Twips> {
        // A scroll rect completely overrides an object's bounds,
        // and can even grow the bounding box to be larger than the actual content
        if let Some(scroll_rect) = self.scroll_rect() {
            return *matrix
                * Rectangle {
                    x_min: Twips::ZERO,
                    y_min: Twips::ZERO,
                    x_max: scroll_rect.width(),
                    y_max: scroll_rect.height(),
                };
        }

        let mut bounds = *matrix * self.self_bounds(mode);

        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                let matrix = *matrix * child.base().matrix();
                bounds = bounds.union(&child.bounds_with_transform(&matrix, mode));
            }
        }

        bounds
    }

    /// Gets the **render bounds** of this object and all its children.
    /// This differs from the bounds that are exposed to Flash, in two main ways:
    /// - It may be larger if filters are applied which will increase the size of what's shown
    /// - It does not respect scroll rects
    ///
    /// Uses `BoundsMode::Engine` as this is for rendering purposes.
    fn render_bounds_with_transform(
        self,
        matrix: &Matrix,
        include_own_filters: bool,
        view_matrix: &Matrix,
    ) -> Rectangle<Twips> {
        let mut bounds = *matrix * self.self_bounds(BoundsMode::Engine);

        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                let matrix = *matrix * child.base().matrix();
                bounds =
                    bounds.union(&child.render_bounds_with_transform(&matrix, true, view_matrix));
            }
        }

        if include_own_filters {
            for mut filter in self.filters().iter().cloned() {
                filter.scale(view_matrix.a, view_matrix.d);
                bounds = render_filter_dest_rect(&filter, bounds);
            }
        }

        bounds
    }

    #[no_dynamic]
    fn place_frame(self) -> u16 {
        self.base().place_frame()
    }

    #[no_dynamic]
    fn set_place_frame(self, frame: u16) {
        self.base().set_place_frame(frame)
    }

    /// Sets the matrix of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    fn set_matrix(self, matrix: Matrix) {
        self.base().set_matrix(matrix);
    }

    /// Sets the color transform of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    #[no_dynamic]
    fn set_color_transform(self, color_transform: ColorTransform) {
        self.base().set_color_transform(color_transform)
    }

    /// Sets the perspective projection of this object.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_perspective_projection(self, perspective_projection: Option<PerspectiveProjection>) {
        if self
            .base()
            .set_perspective_projection(perspective_projection)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// Returns the matrix for transforming from this object's local space to global stage space,
    /// without applying the translation of this object's own scroll rect.
    #[no_dynamic]
    /// AQW build: whether frame construction and frame scripts are known to be no-ops for this
    /// object and everything below it, for the rest of the current frame (see `settle`).
    #[no_dynamic]
    fn is_settled(self) -> bool {
        self.base().settled.is_set()
    }

    /// AQW build: something about this object changed that frame construction or frame
    /// scripts may have to act on: it and every ancestor stop being settled.
    #[no_dynamic]
    fn unsettle(self) {
        let mut node = Some(self.into());
        while let Some(object) = node {
            let object: DisplayObject<'gc> = object;
            let mark = &object.base().settled;
            // A settled object only has settled descendants, so an unsettled one means all
            // its ancestors are unsettled already.
            if !mark.is_set() {
                break;
            }
            mark.clear();
            node = object.parent();
        }
    }

    /// AQW build: `enter_frame` may have something to do for this object again (it plays, a
    /// tag is queued, its children change, it is to skip a frame): it and every ancestor stop
    /// being idle (see `settle`, `MovieClip::can_idle`).
    #[no_dynamic]
    fn wake(self) {
        let mut node = Some(self.into());
        while let Some(object) = node {
            let object: DisplayObject<'gc> = object;
            let mark = &object.base().settled;
            // An idle object only has idle descendants, so one that isn't means none of its
            // ancestors is either.
            if !mark.is_idle() {
                break;
            }
            mark.clear_idle();
            node = object.parent();
        }
    }

    fn local_to_global_matrix_without_own_scroll_rect(self) -> Matrix {
        // AQW build: during a mouse pick, every visited object asks for its world matrix, and
        // each used to walk all the way up to the stage (thousands of objects in crowded AQW
        // rooms, several levels deep). Nothing can move during a pick, so each object's matrix
        // is computed once from its parent's and cached (see `PickMatrixCache`).
        if let Some(matrix) = pick_matrix_cache::get(self.as_ptr().cast()) {
            return matrix;
        }
        if pick_matrix_cache::active() {
            let matrix = match self.parent() {
                Some(parent) if parent.as_stage().is_none() => {
                    parent.local_to_global_matrix() * self.base().matrix()
                }
                _ => self.base().matrix(),
            };
            pick_matrix_cache::put(self.as_ptr().cast(), matrix);
            return matrix;
        }
        let mut node = self.parent();
        let mut matrix = self.base().matrix();
        while let Some(display_object) = node {
            // We want to transform to Stage-local coordinates,
            // so do *not* apply the Stage's matrix
            if display_object.as_stage().is_some() {
                break;
            }
            if let Some(rect) = display_object.scroll_rect() {
                matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
            }
            matrix = display_object.base().matrix() * matrix;
            node = display_object.parent();
        }
        matrix
    }

    /// Returns the matrix for transforming from this object's local space to global stage space.
    fn local_to_global_matrix(self) -> Matrix {
        let mut matrix = Matrix::IDENTITY;
        if let Some(rect) = self.scroll_rect() {
            matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
        }
        self.local_to_global_matrix_without_own_scroll_rect() * matrix
    }

    /// Returns the matrix for transforming from global stage to this object's local space.
    /// `None` is returned if the object has zero scale.
    #[no_dynamic]
    fn global_to_local_matrix(self) -> Option<Matrix> {
        self.local_to_global_matrix().inverse()
    }

    /// Converts a local position to a global stage position
    #[no_dynamic]
    fn local_to_global(self, local: Point<Twips>) -> Point<Twips> {
        self.local_to_global_matrix() * local
    }

    /// Converts a local position on the stage to a local position on this display object
    /// Returns `None` if the object has zero scale.
    #[no_dynamic]
    fn global_to_local(self, global: Point<Twips>) -> Option<Point<Twips>> {
        self.global_to_local_matrix().map(|matrix| matrix * global)
    }

    /// Whether `global` falls inside this object's `scrollRect` viewport.
    ///
    /// No `scrollRect` means the object does not clip, so this returns `true`.
    /// A singular transform (`global_to_local` is `None`) is treated as outside.
    #[no_dynamic]
    fn global_in_scroll_rect(self, global: Point<Twips>) -> bool {
        let Some(scroll_rect) = self.scroll_rect() else {
            return true;
        };
        self.global_to_local(global)
            .is_some_and(|local| scroll_rect.contains(local))
    }

    /// Converts the mouse position on the stage to a local position on this display object.
    /// If the object has zero scale, then the stage `TWIPS_TO_PIXELS` matrix will be used.
    /// This matches Flash's behavior for `mouseX`/`mouseY` on an object with zero scale.
    #[no_dynamic]
    fn local_mouse_position(self, context: &UpdateContext<'gc>) -> Point<Twips> {
        let stage = context.stage;
        let pixel_ratio = stage.view_matrix().a;
        let virtual_to_device = Matrix::scale(pixel_ratio, pixel_ratio);

        // Get mouse pos in global device pixels
        let global_twips = *context.mouse_position;
        let global_device_twips = virtual_to_device * global_twips;
        let global_device_pixels = Matrix::TWIPS_TO_PIXELS * global_device_twips;

        // Make transformation matrix
        let local_twips_to_global_twips = self.local_to_global_matrix();
        let twips_to_device_pixels = virtual_to_device * Matrix::TWIPS_TO_PIXELS;
        let local_twips_to_global_device_pixels =
            twips_to_device_pixels * local_twips_to_global_twips;
        let global_device_pixels_to_local_twips = local_twips_to_global_device_pixels
            .inverse()
            .unwrap_or(Matrix::IDENTITY);

        // Get local mouse position in twips
        global_device_pixels_to_local_twips * global_device_pixels
    }

    /// The `x` position in pixels of this display object in local space.
    /// Returned by the `_x`/`x` ActionScript properties.
    fn x(self) -> Twips {
        self.base().x()
    }

    /// Sets the `x` position in pixels of this display object in local space.
    /// Set by the `_x`/`x` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_x(self, x: Twips) {
        if self.base().set_x(x)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The `y` position in pixels of this display object in local space.
    /// Returned by the `_y`/`y` ActionScript properties.
    fn y(self) -> Twips {
        self.base().y()
    }

    /// Sets the `y` position in pixels of this display object in local space.
    /// Set by the `_y`/`y` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_y(self, y: Twips) {
        if self.base().set_y(y)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The `z` position in local space.
    /// Returned by the `z` ActionScript properties.
    fn z(self) -> f64 {
        self.base().z()
    }

    /// Sets the `z` position of this display object in local space.
    /// Set by the `z` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_z(self, z: f64) {
        if self.base().set_z(z)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The rotation in degrees this display object in local space.
    /// Returned by the `_rotation`/`rotation` ActionScript properties.
    #[no_dynamic]
    fn rotation(self) -> Degrees {
        let degrees = self.base().rotation();
        self.set_scale_rotation_cached();
        degrees
    }

    /// Sets the rotation in degrees this display object in local space.
    /// Set by the `_rotation`/`rotation` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_rotation(self, radians: Degrees) {
        if self.base().set_rotation(radians) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// The X axis scale for this display object in local space.
    /// Returned by the `_xscale`/`scaleX` ActionScript properties.
    #[no_dynamic]
    fn scale_x(self) -> Percent {
        let percent = self.base().scale_x();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the X axis scale for this display object in local space.
    /// Set by the `_xscale`/`scaleX` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_x(self, value: Percent) {
        if self.base().set_scale_x(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// The Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    #[no_dynamic]
    fn scale_y(self) -> Percent {
        let percent = self.base().scale_y();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_y(self, value: Percent) {
        if self.base().set_scale_y(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// Gets the pixel width of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_width`/`width` properties.
    fn width(self) -> f64 {
        self.local_bounds(BoundsMode::Script).width().to_pixels()
    }

    /// Sets the pixel width of this display object in local space.
    /// The width is based on the AABB of the object.
    /// Set by the ActionScript `_width`/`width` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_width(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_height / object_width;

        let (target_scale_x, target_scale_y) = if object_width != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x = aspect_ratio * (cos * target_scale_x + sin * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));
        let mut new_scale_y =
            (sin * prev_scale_x + aspect_ratio * cos * prev_scale_y) / (aspect_ratio * cos + sin);

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    /// Gets the pixel height of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_height`/`height` properties.
    fn height(self) -> f64 {
        self.local_bounds(BoundsMode::Script).height().to_pixels()
    }

    /// Sets the pixel height of this display object in local space.
    /// Set by the ActionScript `_height`/`height` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_height(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_width / object_height;

        let (target_scale_x, target_scale_y) = if object_height != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x =
            (aspect_ratio * cos * prev_scale_x + sin * prev_scale_y) / (aspect_ratio * cos + sin);
        let mut new_scale_y = aspect_ratio * (sin * target_scale_x + cos * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    #[no_dynamic]
    fn ratio(self) -> u16 {
        self.base().ratio.get()
    }

    #[no_dynamic]
    fn set_ratio(self, context: &mut UpdateContext<'gc>, ratio: u16) {
        self.base().ratio.set(ratio);
        self.invalidate_cached_bitmap();
        self.on_ratio_changed(context, ratio);
    }

    fn on_ratio_changed(self, _context: &mut UpdateContext<'gc>, _new_ratio: u16) {}

    /// The opacity of this display object.
    /// 1 is fully opaque.
    /// Returned by the `_alpha`/`alpha` ActionScript properties.
    #[no_dynamic]
    fn alpha(self) -> f64 {
        self.base().alpha()
    }

    /// Sets the opacity of this display object.
    /// 1 is fully opaque.
    /// Set by the `_alpha`/`alpha` ActionScript properties.
    /// This invalidates any cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_alpha(self, value: f64) {
        if self.base().set_alpha(value)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn name(self) -> Option<AvmString<'gc>> {
        self.base().name()
    }

    #[no_dynamic]
    fn set_name(self, mc: &Mutation<'gc>, name: AvmString<'gc>) {
        DisplayObjectBase::set_name(Gc::write(mc, self.base()), name)
    }

    fn filters(self) -> Ref<'gc, [Filter]> {
        Gc::as_ref(self.base()).filters()
    }

    fn set_filters(self, filters: Box<[Filter]>) {
        if self.base().set_filters(filters) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Returns the dot-syntax path to this display object, e.g. `_level0.foo.clip`
    #[no_dynamic]
    fn path(self) -> WString {
        if let Some(parent) = self.avm1_parent() {
            let mut path = parent.path();
            path.push_byte(b'.');
            if let Some(name) = self.name() {
                path.push_str(&name);
            }
            path
        } else {
            WString::from_utf8_owned(format!("_level{}", self.depth()))
        }
    }

    /// Returns the Flash 4 slash-syntax path to this display object, e.g. `/foo/clip`.
    /// Returned by the `_target` property in AVM1.
    #[no_dynamic]
    fn slash_path(self) -> WString {
        fn build_slash_path(object: DisplayObject<'_>) -> WString {
            if let Some(parent) = object.avm1_parent() {
                let mut path = build_slash_path(parent);
                path.push_byte(b'/');
                if let Some(name) = object.name() {
                    path.push_str(&name);
                }
                path
            } else {
                let level = object.depth();
                if level == 0 {
                    // _level0 does not append its name in slash syntax.
                    WString::new()
                } else {
                    // Other levels do append their name.
                    WString::from_utf8_owned(format!("_level{level}"))
                }
            }
        }

        if self.avm1_parent().is_some() {
            build_slash_path(self)
        } else {
            // _target of _level0 should just be '/'.
            WString::from_unit(b'/'.into())
        }
    }

    #[no_dynamic]
    fn clip_depth(self) -> Depth {
        self.base().clip_depth()
    }

    #[no_dynamic]
    fn set_clip_depth(self, depth: Depth) {
        self.base().set_clip_depth(depth);
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function merely exposes the display object parent,
    /// without any further filtering.
    #[no_dynamic]
    fn parent(self) -> Option<DisplayObject<'gc>> {
        self.base().parent()
    }

    /// Set the parent of this display object.
    #[no_dynamic]
    fn set_parent(self, context: &mut UpdateContext<'gc>, parent: Option<DisplayObject<'gc>>) {
        // AQW build: see `frame_lifecycle::early_scripts`.
        if parent.is_some() {
            crate::frame_lifecycle::early_scripts::changed(*context.frame_phase);
        }
        let had_parent = self.parent().is_some();
        if !had_parent && parent.is_some() {
            // A later detach must register at the end if a goto removed this
            // object's orphan entry in between. Invalidate before any callbacks.
            context.orphan_manager.note_eligibility_change();
        }
        let write = Gc::write(context.gc(), self.base());
        DisplayObjectBase::set_parent_ignoring_orphan_list(write, parent);
        let parent_removed = had_parent && parent.is_none();

        if parent_removed {
            if let Some(int) = self.as_interactive() {
                int.drop_focus(context);
            }

            self.on_parent_removed(context);
        }
    }

    /// This method is called when the parent is removed.
    /// It may be overwritten to inject some implementation-specific behavior.
    fn on_parent_removed(self, _context: &mut UpdateContext<'gc>) {}

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM1. Notably, it disallows access to the `Stage` and to
    /// non-AVM1 DisplayObjects; for an unfiltered concept of parent,
    /// use the `parent` method.
    #[no_dynamic]
    fn avm1_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent()
            .filter(|p| p.as_stage().is_none())
            .filter(|p| !p.movie().is_action_script_3())
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM2. Notably, it disallows access to non-container parents.
    #[no_dynamic]
    fn avm2_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent().filter(|p| p.as_container().is_some())
    }

    #[no_dynamic]
    fn masker(self) -> Option<DisplayObject<'gc>> {
        self.base().masker()
    }

    #[no_dynamic]
    fn set_masker(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_masker = self.base().masker();
            if let Some(old_masker) = old_masker {
                old_masker.set_maskee(mc, None, false);
            }
            if let Some(parent) = self.parent() {
                // Masks are natively handled by cacheAsBitmap - don't invalidate self, only parents
                parent.invalidate_cached_bitmap();
            }
        }
        DisplayObjectBase::set_masker(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn maskee(self) -> Option<DisplayObject<'gc>> {
        self.base().maskee()
    }

    #[no_dynamic]
    fn set_maskee(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_maskee = self.base().maskee();
            if let Some(old_maskee) = old_maskee {
                old_maskee.set_masker(mc, None, false);
            }
            self.invalidate_cached_bitmap();
        }
        DisplayObjectBase::set_maskee(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn get_render_mask(self) -> RenderMask<'gc> {
        match self.masker() {
            None => RenderMask::None,
            Some(mask) if self.is_bitmap_cached() && mask.is_bitmap_cached() => {
                RenderMask::Alpha(mask)
            }
            Some(mask) => RenderMask::Stencil(mask),
        }
    }

    /// High level method for setting the mask. Sets both masker and maskee.
    ///
    /// Equivalent to setting the mask from AVM.
    #[no_dynamic]
    fn set_mask(self, mask: Option<DisplayObject<'gc>>, mc: &Mutation<'gc>) {
        self.set_clip_depth(0);
        self.set_masker(mc, mask, true);
        if let Some(mask) = mask {
            mask.set_clip_depth(0);
            mask.set_maskee(mc, Some(self), true);
        }
    }

    #[no_dynamic]
    fn scroll_rect(self) -> Option<Rectangle<Twips>> {
        self.base().extra.get().and_then(|e| e.scroll_rect.get())
    }

    #[no_dynamic]
    fn next_scroll_rect(self) -> Rectangle<Twips> {
        self.base()
            .extra
            .get()
            .map(|e| e.next_scroll_rect.get())
            .unwrap_or_default()
    }

    #[no_dynamic]
    fn set_next_scroll_rect(self, rectangle: Rectangle<Twips>) {
        self.base().ensure_extras().next_scroll_rect.set(rectangle);

        // Scroll rect is natively handled by cacheAsBitmap - don't invalidate self, only parents
        if let Some(parent) = self.parent() {
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn scaling_grid(self) -> Rectangle<Twips> {
        self.base()
            .extra
            .get()
            .map(|e| e.scaling_grid.get())
            .unwrap_or_default()
    }

    #[no_dynamic]
    fn set_scaling_grid(self, rect: Rectangle<Twips>) {
        // AQW build: its shapes are drawn differently (see `replay::lean_render`).
        replay::mark_dirty(&self.base());
        self.base().ensure_extras().scaling_grid.set(rect);
    }

    #[no_dynamic]
    /// Whether this object has been removed. Only applies to AVM1.
    fn avm1_removed(self) -> bool {
        self.base().avm1_removed()
    }

    #[no_dynamic]
    // Sets whether this object has been removed. Only applies to AVM1
    fn set_avm1_removed(self, value: bool) {
        self.base().set_avm1_removed(value)
    }

    #[no_dynamic]
    /// Is this object waiting to be removed on the start of the next frame
    fn avm1_pending_removal(self) -> bool {
        self.base().avm1_pending_removal()
    }

    #[no_dynamic]
    fn set_avm1_pending_removal(self, value: bool) {
        self.base().set_avm1_pending_removal(value)
    }

    /// Whether this display object is visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn visible(self) -> bool {
        self.base().visible()
    }

    /// Sets whether this display object will be visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn set_visible(self, context: &mut UpdateContext<'gc>, value: bool) {
        if self.base().set_visible(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling if the bitmap is rendered.
            parent.invalidate_cached_bitmap();
        }

        if !value && let Some(int) = self.as_interactive() {
            // The focus is dropped when it's made invisible.
            int.drop_focus(context);
        }
    }

    #[no_dynamic]
    fn meta_data(self) -> Option<Avm2Object<'gc>> {
        self.base().meta_data()
    }

    #[no_dynamic]
    fn set_meta_data(self, mc: &Mutation<'gc>, value: Avm2Object<'gc>) {
        DisplayObjectBase::set_meta_data(Gc::write(mc, self.base()), value);
    }

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn blend_mode(self) -> ExtendedBlendMode {
        self.base().blend_mode()
    }

    /// Sets the blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn set_blend_mode(self, value: ExtendedBlendMode) {
        if self.base().set_blend_mode(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling how the bitmap is rendered.

            // Note that Flash does not always invalidate on changing the blend mode;
            // but that's a bug we don't need to copy :)
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn blend_shader(self) -> Option<PixelBenderShaderHandle> {
        self.base().blend_shader()
    }

    #[no_dynamic]
    fn set_blend_shader(self, value: Option<PixelBenderShaderHandle>) {
        self.base().set_blend_shader(value);
        self.set_blend_mode(ExtendedBlendMode::Shader);
    }

    #[no_dynamic]
    /// The opaque background color of this display object.
    fn opaque_background(self) -> Option<Color> {
        self.base().opaque_background()
    }

    /// Sets the opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    #[no_dynamic]
    fn set_opaque_background(self, value: Option<Color>) {
        if self.base().set_opaque_background(value) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn is_root(self) -> bool {
        self.base().is_root()
    }

    /// Sets whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn set_is_root(self, value: bool) {
        self.base().set_is_root(value);
    }

    /// The sound transform for sounds played inside this display object.
    #[no_dynamic]
    fn set_sound_transform(
        self,
        context: &mut UpdateContext<'gc>,
        sound_transform: SoundTransform,
    ) {
        self.base().set_sound_transform(sound_transform);
        context.set_sound_transforms_dirty();
    }

    /// Whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn lock_root(self) -> bool {
        self.base().lock_root()
    }

    /// Sets whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn set_lock_root(self, value: bool) {
        self.base().set_lock_root(value);
    }

    /// Whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn transformed_by_script(self) -> bool {
        self.base().transformed_by_script()
    }

    /// Sets whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn set_transformed_by_script(self, value: bool) {
        self.base().set_transformed_by_script(value)
    }

    /// Whether this display object prefers to be cached into a bitmap rendering.
    /// This is the PlaceObject `cacheAsBitmap` flag - and may be overridden if filters are applied.
    /// Consider `is_bitmap_cached` for if a bitmap cache is actually in use.
    #[no_dynamic]
    fn is_bitmap_cached_preference(self) -> bool {
        self.base().is_bitmap_cached_preference()
    }

    /// Whether this display object is using a bitmap cache, whether by preference or necessity.
    #[no_dynamic]
    fn is_bitmap_cached(self) -> bool {
        self.base()
            .cell
            .borrow()
            .cache
            .as_ref()
            .is_some_and(|c| !c.auto_blend)
    }

    /// Explicitly sets the preference of this display object to be cached into a bitmap rendering.
    /// Note that the object will still be bitmap cached if a filter is active.
    #[no_dynamic]
    fn set_bitmap_cached_preference(self, value: bool) {
        self.base().set_bitmap_cached_preference(value)
    }

    /// Whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn has_scroll_rect(self) -> bool {
        self.base().has_scroll_rect()
    }

    /// Sets whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn set_has_scroll_rect(self, value: bool) {
        self.base().set_has_scroll_rect(value);
        // AQW build: an object with a scroll rect is not plain for the pick.
        pick_notes::mark_from(Some(self.into()));
    }

    /// Whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn placed_by_avm1_script(self) -> bool {
        self.base().placed_by_avm1_script()
    }

    /// Sets whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn set_placed_by_avm1_script(self, value: bool) {
        self.base().set_placed_by_avm1_script(value);
    }

    /// Whether this display object has been created by ActionScript 3.
    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn placed_by_avm2_script(self) -> bool {
        self.base().placed_by_avm2_script()
    }

    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn set_placed_by_avm2_script(self, value: bool) {
        self.base().set_placed_by_avm2_script(value)
    }

    /// Whether this display object is being removed by `removeChild`,
    /// `removeChildAt` or `removeChildren`.
    #[no_dynamic]
    fn being_removed_by_avm2(self) -> bool {
        self.base().being_removed_by_avm2()
    }

    #[no_dynamic]
    fn set_being_removed_by_avm2(self, value: bool) {
        self.base().set_being_removed_by_avm2(value)
    }

    #[no_dynamic]
    fn manual_frame_construct(&self) -> bool {
        self.base().manual_frame_construct()
    }

    /// When this flag is set, the object will not be instantiated in-line with
    /// normal frame construction by `MovieClip::construct_frame`.
    #[no_dynamic]
    fn set_manual_frame_construct(&self, value: bool) {
        self.base().set_manual_frame_construct(value);
    }

    /// Whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn instantiated_by_timeline(self) -> bool {
        self.base().instantiated_by_timeline()
    }

    /// Sets whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn set_instantiated_by_timeline(self, value: bool) {
        self.base().set_instantiated_by_timeline(value);
    }

    /// Whether this display object was placed by a SWF tag with an explicit
    /// name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn has_explicit_name(self) -> bool {
        self.base().has_explicit_name()
    }

    /// Sets whether this display object was placed by a SWF tag with an
    /// explicit name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn set_has_explicit_name(self, value: bool) {
        self.base().set_has_explicit_name(value);
    }
    fn state(&self) -> Option<ButtonState> {
        None
    }

    fn set_state(self, _context: &mut UpdateContext<'gc>, _state: ButtonState) {}

    /// Run any start-of-frame actions for this display object.
    ///
    /// When fired on `Stage`, this also emits the AVM2 `enterFrame` broadcast.
    fn enter_frame(self, _context: &mut UpdateContext<'gc>) {}

    /// Construct all display objects that the timeline indicates should exist
    /// this frame, and their children.
    ///
    /// This function should ensure the following, from the point of view of
    /// downstream VMs:
    ///
    /// 1. That the object itself has been allocated, if not constructed
    /// 2. That newly created children have been instantiated and are present
    ///    as properties on the class
    fn construct_frame(self, _context: &mut UpdateContext<'gc>) {}

    /// To be called when an AVM2 display object has finished being constructed.
    ///
    /// This function must be called once and ONLY once, after the object's
    /// AVM2 side has been constructed. Typically, this is in construct_frame,
    /// unless your object needs to construct itself earlier or later. When
    /// this function is called on the child, it will fire its add events and,
    /// if possible, set a named property on the parent matching the name of
    /// the object.
    ///
    /// This still needs to be called for objects placed by AVM2, since we
    /// need to stop the underlying MovieClip if the constructed class
    /// does not extend MovieClip.
    ///
    /// Since we construct AVM2 display objects after they are allocated and
    /// placed on the render list, these steps have to be done by the child
    /// object to signal to its parent that it was added.
    #[no_dynamic]
    #[inline(never)]
    fn on_construction_complete(self, context: &mut UpdateContext<'gc>) {
        let placed_by_avm2_script = self.placed_by_avm2_script();
        self.fire_added_events(context);
        // Check `self.placed_by_avm2_script()` before we fire events, since those
        // events might `placed_by_avm2_script`
        if !placed_by_avm2_script {
            self.set_on_parent_field(context);
        }

        if let Some(movie) = self.as_movie_clip() {
            let obj = movie
                .object2()
                .expect("MovieClip object should have been constructed");
            let movieclip_class = context.avm2.classes().movieclip.inner_class_definition();
            // It's possible to have a DefineSprite tag with multiple frames, but have
            // the corresponding `SymbolClass` *not* extend `MovieClip` (e.g. extending `Sprite` directly.)
            // When this occurs, Flash Player will run the first frame, and immediately stop.
            // However, Flash Player runs frames for the root movie clip, even if it doesn't extend `MovieClip`.
            if !obj.is_of_type(movieclip_class) && !movie.is_root() {
                movie.stop(context);
            }
            movie.set_initialized();
        }
    }

    #[no_dynamic]
    fn fire_added_events(self, context: &mut UpdateContext<'gc>) {
        if !self.placed_by_avm2_script() {
            // Since we construct AVM2 display objects after they are
            // allocated and placed on the render list, we have to emit all
            // events after this point.
            //
            // Children added to buttons by the timeline do not emit events.
            if self.parent().and_then(|p| p.as_avm2_button()).is_none() {
                dispatch_added_event_only(self, context);
                if self.avm2_stage(context).is_some() {
                    dispatch_added_to_stage_event_only(self, context);
                }
            }
        }
    }

    #[no_dynamic]
    fn set_on_parent_field(self, context: &mut UpdateContext<'gc>) {
        if self.has_explicit_name()
            && let Some(parent) = self.parent().and_then(|p| p.object2())
        {
            let parent = Avm2Value::from(parent);

            if let Some(child) = self.object2()
                && let Some(name) = self.name()
            {
                let domain = context
                    .library
                    .library_for_movie(self.movie())
                    .unwrap()
                    .avm2_domain();

                let mut activation = Avm2Activation::from_domain(context, domain);
                let multiname = Avm2Multiname::new(activation.avm2().find_public_namespace(), name);
                let set_result = parent.init_property(&multiname, child.into(), &mut activation);

                if let Err(err) = set_result {
                    Avm2::uncaught_error(
                        &mut activation,
                        Some(self),
                        err,
                        &format!("Error setting AVM2 child named \"{}\"", name),
                    );
                }
            }
        }
    }

    /// Run any frame scripts (if they exist and this object needs to run them).
    fn run_frame_scripts(self, context: &mut UpdateContext<'gc>) {
        if let Some(container) = self.as_container() {
            for child in container.iter_render_list() {
                child.run_frame_scripts(context);
            }
        }
    }

    /// Called before the child is about to be rendered.
    /// Note that this happens even if the child is invisible
    /// (as long as the child is still on a render list)
    #[no_dynamic]
    fn pre_render(self, _context: &mut RenderContext<'_, 'gc>) {
        // AQW build: a self-check's dry walk changes nothing (see `self_check`).
        if interp::dry() {
            return;
        }
        let this = self.base();
        this.clear_invalidate_flag();
        if let Some(extra) = this.extra.get() {
            let scroll_rect = this.has_scroll_rect().then(|| extra.next_scroll_rect.get());
            // AQW build: the scroll rect in force changes here (see `pick_notes`).
            if scroll_rect != extra.scroll_rect.get() {
                pick_notes::mark_from(Some(self.into()));
            }
            extra.scroll_rect.set(scroll_rect);
        }
    }

    fn render_self(self, _context: &mut RenderContext<'_, 'gc>) {}

    #[no_dynamic]
    fn render(self, context: &mut RenderContext<'_, 'gc>) {
        self.render_with_options(context, Default::default())
    }

    fn render_with_options(self, context: &mut RenderContext<'_, 'gc>, options: RenderOptions) {
        render_base(self.into(), context, options)
    }

    fn avm1_unload(self, context: &mut UpdateContext<'gc>) {
        // Unload children.
        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                child.avm1_unload(context);
            }
        }

        if let Some(node) = self.maskee() {
            node.set_masker(context.gc(), None, true);
        } else if let Some(node) = self.masker() {
            node.set_maskee(context.gc(), None, true);
        }

        // Unregister any text field variable bindings, and replace them on the unbound list.
        Avm1TextFieldBinding::unregister_bindings(self.into(), context);

        self.set_avm1_removed(true);
    }

    fn avm1_text_field_bindings(&self) -> Option<Ref<'_, [Avm1TextFieldBinding<'gc>]>> {
        None
    }

    fn avm1_text_field_bindings_mut(
        &self,
        _mc: &Mutation<'gc>,
    ) -> Option<RefMut<'_, Vec<Avm1TextFieldBinding<'gc>>>> {
        None
    }

    #[no_dynamic]
    fn apply_place_object(self, context: &mut UpdateContext<'gc>, place_object: &swf::PlaceObject) {
        // PlaceObject tags only apply if this object has not been dynamically moved by AS code.
        if !self.transformed_by_script() {
            if let Some(matrix) = place_object.matrix {
                self.set_matrix(matrix.into());
                if let Some(parent) = self.parent() {
                    // Self-transform changes are automatically handled,
                    // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                    parent.invalidate_cached_bitmap();
                }
            }
            if let Some(color_transform) = &place_object.color_transform {
                self.set_color_transform(*color_transform);
                if let Some(parent) = self.parent() {
                    parent.invalidate_cached_bitmap();
                }
            }
            if let Some(ratio) = place_object.ratio {
                self.set_ratio(context, ratio);
            }
            if let Some(is_bitmap_cached) = place_object.is_bitmap_cached {
                self.set_bitmap_cached_preference(is_bitmap_cached);
            }
            if let Some(blend_mode) = place_object.blend_mode {
                self.set_blend_mode(blend_mode.into());
            }
            if self.swf_version() >= 11 {
                if let Some(visible) = place_object.is_visible {
                    self.set_visible(context, visible);
                }
                if let Some(mut color) = place_object.background_color {
                    let color = if color.a > 0 {
                        // Force opaque background to have no transpranecy.
                        color.a = 255;
                        Some(color)
                    } else {
                        None
                    };
                    self.set_opaque_background(color);
                }
            }
            if let Some(filters) = &place_object.filters {
                self.set_filters(filters.iter().map(Filter::from).collect());
            }
            // Purposely omitted properties:
            // name, clip_depth, clip_actions
            // These properties are only set on initial placement in `MovieClip::instantiate_child`
            // and can not be modified by subsequent PlaceObject tags.
        }
    }

    /// Called when this object should be replaced by a PlaceObject tag.
    fn replace_with(self, _context: &mut UpdateContext<'gc>, _id: CharacterId) {
        // Noop for most symbols; only shapes can replace their innards with another Graphic.
    }

    fn object1(self) -> Option<Avm1Object<'gc>>;

    #[no_dynamic]
    fn object1_or_undef(self) -> Avm1Value<'gc> {
        self.object1()
            .map(|o| o.into())
            .unwrap_or(Avm1Value::Undefined)
    }

    #[no_dynamic]
    fn object1_or_null(self) -> Avm1Value<'gc> {
        self.object1().map(|o| o.into()).unwrap_or(Avm1Value::Null)
    }

    /// Equivalent to `self.object1_or_undef().coerce_to_object_or_bare()`, but avoids
    /// the need for an activation.
    ///
    /// [MOULINS]: Like `coerce_to_object_bare`, I suspect that usages of this method
    /// are incorrect,
    #[no_dynamic]
    fn object1_or_bare(self, mc: &Mutation<'gc>) -> Avm1Object<'gc> {
        self.object1()
            .unwrap_or_else(|| Avm1Object::new_without_proto(mc))
    }

    fn object2(self) -> Option<Avm2StageObject<'gc>>;

    fn set_object2(self, _context: &mut UpdateContext<'gc>, _to: Avm2StageObject<'gc>) {}

    #[no_dynamic]
    fn object2_or_null(self) -> Avm2Value<'gc> {
        self.object2().map(|o| o.into()).unwrap_or(Avm2Value::Null)
    }

    /// Tests if a given stage position point intersects with the world bounds of this object.
    #[no_dynamic]
    fn hit_test_bounds(self, point: Point<Twips>) -> bool {
        self.world_bounds(BoundsMode::Engine).contains(point)
    }

    /// Tests if a given object's world bounds intersects with the world bounds
    /// of this object.
    #[no_dynamic]
    fn hit_test_object(self, other: DisplayObject<'gc>) -> bool {
        // This is only used in ActionScript so it gets a BoundsMode::Script.
        self.world_bounds(BoundsMode::Script)
            .intersects(&other.world_bounds(BoundsMode::Script))
    }

    /// Tests if a given stage position point intersects within this object, considering the art.
    fn hit_test_shape(
        self,
        _context: &mut UpdateContext<'gc>,
        point: Point<Twips>,
        options: HitTestOptions,
    ) -> bool {
        // Default to using bounding box.
        (!options.contains(HitTestOptions::SKIP_INVISIBLE) || self.visible())
            && self.hit_test_bounds(point)
    }

    fn post_instantiation(
        self,
        _context: &mut UpdateContext<'gc>,
        _init_object: Option<Avm1Object<'gc>>,
        _instantiated_by: Instantiator,
        _run_frame: bool,
    ) {
        // Noop.
    }

    /// Return the version of the SWF that created this movie clip.
    fn swf_version(self) -> u8 {
        self.movie().version()
    }

    /// Return the SWF that defines this display object.
    fn movie(self) -> SwfMovie<'gc>;

    fn loader_info(self) -> Option<LoaderInfoObject<'gc>> {
        None
    }

    /// Whether this object can be used as a mask.
    /// If this returns false and this object is used as a mask, the mask will not be applied.
    /// This is used by movie clips to disable the mask when there are no children, for example.
    fn allow_as_mask(self) -> bool {
        true
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy.
    ///
    /// This function implements the AVM1 concept of root clips. For the AVM2
    /// version, see `avm2_root`.
    #[no_dynamic]
    fn avm1_root(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if root.lock_root() {
                break;
            }
            if let Some(parent) = root.avm1_parent() {
                if !parent.movie().is_action_script_3() {
                    root = parent;
                } else {
                    // We've traversed upwards into a loader AVM2 movie, so break.
                    break;
                }
            } else {
                break;
            }
        }
        root
    }

    /// `avm1_root`, but disregards _lockroot
    #[no_dynamic]
    fn avm1_root_no_lock(self) -> DisplayObject<'gc> {
        let mut root = self;
        while let Some(parent) = root.avm1_parent() {
            if !parent.movie().is_action_script_3() {
                root = parent;
            } else {
                // We've traversed upwards into a loader AVM2 movie, so break.
                break;
            }
        }
        root
    }

    /// Obtain the top-most Stage or LoaderDisplay object of the display tree hierarchy, for use in mixed AVM.
    #[no_dynamic]
    fn avm1_stage(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if let Some(parent) = root.parent() {
                if matches!(
                    parent,
                    DisplayObject::LoaderDisplay(_) | DisplayObject::Stage(_)
                ) {
                    return parent;
                }
                root = parent;
            } else {
                return root;
            }
        }
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy, if
    /// a suitable object exists.
    ///
    /// This function implements the AVM2 concept of root clips. For the AVM1
    /// version, see `avm1_root`.
    #[no_dynamic]
    fn avm2_root(self) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.is_root() {
                return parent;
            }
            if let Some(p_parent) = p.parent()
                && !p_parent.movie().is_action_script_3()
            {
                // We've traversed upwards into a loader AVM1 movie, so return the current parent.
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Obtain the root of the display tree hierarchy, if a suitable object
    /// exists.
    ///
    /// This implements the AVM2 concept of `stage`. Notably, it deliberately
    /// will fail to locate the current player's stage for objects that are not
    /// rooted to the DisplayObject hierarchy correctly. If you just want to
    /// access the current player's stage, grab it from the context.
    #[no_dynamic]
    fn avm2_stage(self, _context: &UpdateContext<'gc>) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.as_stage().is_some() {
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Determine if this display object is currently on the stage.
    #[no_dynamic]
    fn is_on_stage(self, context: &UpdateContext<'gc>) -> bool {
        let mut ancestor = self.avm2_parent();
        while let Some(parent) = ancestor {
            if parent.avm2_parent().is_some() {
                ancestor = parent.avm2_parent();
            } else {
                break;
            }
        }

        let ancestor = ancestor.unwrap_or(self);
        DisplayObject::ptr_eq(ancestor, context.stage.into())
    }

    /// Assigns a default instance name `instanceN` to this object.
    #[no_dynamic]
    fn set_default_instance_name(self, context: &mut UpdateContext<'gc>) {
        if self.base().name().is_none() {
            let name = format!("instance{}", *context.instance_counter);
            self.set_name(context.gc(), AvmString::new_utf8(context.gc(), name));
            *context.instance_counter = context.instance_counter.wrapping_add(1);
        }
    }

    /// Assigns a default root name to this object.
    ///
    /// The default root names change based on the AVM configuration of the
    /// clip; AVM2 clips get `rootN` while AVM1 clips get blank strings.
    #[no_dynamic]
    fn set_default_root_name(self, context: &mut UpdateContext<'gc>) {
        if self.movie().is_action_script_3() {
            let name = AvmString::new_utf8(context.gc(), format!("root{}", self.depth() + 1));
            self.set_name(context.gc(), name);
        } else {
            self.set_name(context.gc(), istr!(context, ""));
        }
    }

    /// Inform this object and its ancestors that it has visually changed and must be redrawn.
    /// If this object or any ancestor is marked as cacheAsBitmap, it will invalidate that cache.
    #[no_dynamic]
    fn invalidate_cached_bitmap(self) {
        // AQW build: whatever changed may have changed what a pick can hit here (see
        // `pick_notes`).
        pick_notes::mark_from(Some(self.into()));
        if self.base().invalidate_cached_bitmap() {
            // Don't inform ancestors if we've already done so this frame
            if let Some(parent) = self.parent() {
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// Retrieve a named property from the AVM1 object.
    ///
    /// This is required as some boolean properties in AVM1 can in fact hold any value.
    #[no_dynamic]
    fn get_avm1_boolean_property<F>(
        self,
        name: AvmString<'gc>,
        context: &mut UpdateContext<'gc>,
        default: F,
    ) -> bool
    where
        F: FnOnce(&mut UpdateContext<'gc>) -> bool,
    {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Boolean Property]"),
                self.avm1_root(),
            );
            if let Ok(value) = object.get(name, &mut activation) {
                match value {
                    Avm1Value::Undefined => default(activation.context),
                    _ => value.as_bool(activation.swf_version()),
                }
            } else {
                default(activation.context)
            }
        } else {
            false
        }
    }

    #[no_dynamic]
    fn set_avm1_property(
        self,
        name: AvmString<'gc>,
        value: Avm1Value<'gc>,
        context: &mut UpdateContext<'gc>,
    ) {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Property Set]"),
                self.avm1_root(),
            );
            let _ = object.set(name, value, &mut activation);
        }
    }

    fn as_drawing(&self) -> Option<RefMut<'_, Drawing>> {
        None
    }

    #[no_dynamic]
    fn as_container(self) -> Option<DisplayObjectContainer<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(DisplayObjectContainer::Avm1Button(dobj)),
            Self::LoaderDisplay(dobj) => Some(DisplayObjectContainer::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(DisplayObjectContainer::MovieClip(dobj)),
            Self::Stage(dobj) => Some(DisplayObjectContainer::Stage(dobj)),
            _ => None,
        }
    }
}

pub enum DisplayObjectPtr {}

macro_rules! impl_downcast_methods {
    ($(
        $vis:vis fn $fn_name:ident for $variant:ident;
    )*) => { $(
        #[doc = concat!("Downcast this display object as a `", stringify!($variant), "`.")]
        #[inline(always)]
        $vis fn $fn_name(self) -> Option<$variant<'gc>> {
            if let Self::$variant(obj) = self {
                Some(obj)
            } else {
                None
            }
        }
    )* }
}

impl<'gc> DisplayObject<'gc> {
    pub fn ptr_eq<T: TDisplayObject<'gc>>(a: T, b: T) -> bool {
        std::ptr::eq(a.as_ptr(), b.as_ptr())
    }

    pub fn option_ptr_eq(a: Option<DisplayObject<'gc>>, b: Option<DisplayObject<'gc>>) -> bool {
        a.map(|o| o.as_ptr()) == b.map(|o| o.as_ptr())
    }

    impl_downcast_methods! {
        pub fn as_stage for Stage;
        pub fn as_avm1_button for Avm1Button;
        pub fn as_avm2_button for Avm2Button;
        pub fn as_movie_clip for MovieClip;
        pub fn as_edit_text for EditText;
        pub fn as_text_line for TextLine;
        pub fn as_text for Text;
        pub fn as_morph_shape for MorphShape;
        pub fn as_video for Video;
        pub fn as_bitmap for Bitmap;
    }

    pub fn as_interactive(self) -> Option<InteractiveObject<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(InteractiveObject::Avm1Button(dobj)),
            Self::Avm2Button(dobj) => Some(InteractiveObject::Avm2Button(dobj)),
            Self::EditText(dobj) => Some(InteractiveObject::EditText(dobj)),
            Self::TextLine(dobj) => Some(InteractiveObject::TextLine(dobj)),
            Self::LoaderDisplay(dobj) => Some(InteractiveObject::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(InteractiveObject::MovieClip(dobj)),
            Self::Stage(dobj) => Some(InteractiveObject::Stage(dobj)),
            _ => None,
        }
    }

    pub fn downgrade(self) -> DisplayObjectWeak<'gc> {
        match self {
            DisplayObject::MovieClip(mc) => DisplayObjectWeak::MovieClip(mc.downgrade()),
            DisplayObject::LoaderDisplay(l) => DisplayObjectWeak::LoaderDisplay(l.downgrade()),
            DisplayObject::Bitmap(b) => DisplayObjectWeak::Bitmap(b.downgrade()),
            _ => panic!("Downgrade not yet implemented for {self:?}"),
        }
    }
}

bitflags! {
    /// Bit flags used by `DisplayObject`.
    #[derive(Clone, Copy)]
    struct DisplayObjectFlags: u32 {
        /// Whether this object has been removed from the display list.
        /// Necessary in AVM1 to throw away queued actions from removed movie clips.
        const AVM1_REMOVED             = 1 << 0;

        /// If this object is visible (`_visible` property).
        const VISIBLE                  = 1 << 1;

        /// Whether the `_xscale`, `_yscale` and `_rotation` of the object have been calculated and cached.
        const SCALE_ROTATION_CACHED    = 1 << 2;

        /// Whether this object has been transformed by ActionScript.
        /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
        const TRANSFORMED_BY_SCRIPT    = 1 << 3;

        /// Whether this object has been placed in a container by ActionScript 3.
        /// When this flag is set, changes from SWF `RemoveObject` tags are ignored.
        // TODO [KJ] Can we repurpose it to cover PLACED_BY_AVM1_SCRIPT too?
        const PLACED_BY_AVM2_SCRIPT    = 1 << 4;

        /// Whether this object has been instantiated by a SWF tag.
        /// When this flag is set, attempts to change the object's name from AVM2 throw an exception.
        const INSTANTIATED_BY_TIMELINE = 1 << 5;

        /// Whether this object is a "root", the top-most display object of a loaded SWF or Bitmap.
        /// Used by `MovieClip.getBytesLoaded` in AVM1 and `DisplayObject.root` in AVM2.
        const IS_ROOT                  = 1 << 6;

        /// Whether this object has `_lockroot` set to true, in which case
        /// it becomes the _root of itself and of any children
        const LOCK_ROOT                = 1 << 7;

        /// Whether this object will be cached to bitmap.
        const CACHE_AS_BITMAP          = 1 << 8;

        /// Whether this object has a scroll rectangle applied.
        const HAS_SCROLL_RECT          = 1 << 9;

        /// Whether this object has an explicit name.
        const HAS_EXPLICIT_NAME        = 1 << 10;

        /// Flag set when we should skip running our next 'enterFrame'
        /// for ourself and our children.
        /// This is set for objects constructed from ActionScript,
        /// which are observed to lag behind objects placed by the timeline
        /// (even if they are both placed in the same frame)
        const SKIP_NEXT_ENTER_FRAME    = 1 << 11;

        /// If this object has already had `invalidate_cached_bitmap` called this frame
        const CACHE_INVALIDATED        = 1 << 12;

        /// If this AVM1 object is pending removal (will be removed on the next frame).
        const AVM1_PENDING_REMOVAL     = 1 << 13;

        /// Whether this object has matrix3D (used for stubbing).
        const HAS_MATRIX3D_STUB        = 1 << 14;

        /// Whether this object has been placed by an AVM1 method,
        /// i.e. attachMovie, createEmptyMovieClip, duplicateMovieClip.
        // TODO [KJ] Can this be merged with PLACED_BY_AVM2_SCRIPT?
        const PLACED_BY_AVM1_SCRIPT    = 1 << 15;

        /// Whether this object was placed by the timeline on a `MovieClip`
        /// before the `MovieClip` had its AVM2 object constructed. Such objects
        /// are only instantiated by `Sprite.constructChildren`, which is
        /// usually called when `super()` is called in a `Sprite` subclass.
        /// However, if `super()` (and therefore `Sprite.constructChildren()`)
        /// is never called, the object will never be instantiated. We mark all
        /// objects placed by the timeline on a load frame with this flag to
        /// ensure that `MovieClip::construct_frame` does not instantiate them
        /// (they need to be instantiated "manually" by
        /// `Sprite.constructChildren`).
        const MANUAL_FRAME_CONSTRUCT  = 1 << 16;

        /// Whether this object is being removed by `removeChild`,
        /// `removeChildAt` or `removeChildren`, which dispatch its removal
        /// events before removing it. Removing it again with these methods in
        /// the meantime throws an error.
        const BEING_REMOVED_BY_AVM2   = 1 << 17;
    }
}

bitflags! {
    /// Defines how hit testing should be performed.
    /// Used for mouse picking and ActionScript's hitTestClip functions.
    #[derive(Clone, Copy)]
    pub struct HitTestOptions: u8 {
        /// Ignore objects used as masks (setMask / clipDepth).
        const SKIP_MASK = 1 << 0;

        /// Ignore objects with the ActionScript's visibility flag turned off.
        const SKIP_INVISIBLE = 1 << 1;

        /// Check only the specified object. Ignore any children of that object.
        const SKIP_CHILDREN = 1 << 2;

        /// The options used for `hitTest` calls in ActionScript.
        const AVM_HIT_TEST = Self::SKIP_MASK.bits();

        /// The options used for mouse picking, such as clicking on buttons.
        const MOUSE_PICK = Self::SKIP_MASK.bits() | Self::SKIP_INVISIBLE.bits();
    }
}

/// A binding from a property of an AVM1 StageObject to an EditText text field.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub struct Avm1TextFieldBinding<'gc> {
    pub text_field: EditText<'gc>,
    pub variable_name: AvmString<'gc>,
}

impl<'gc> Avm1TextFieldBinding<'gc> {
    pub fn bind_variables(activation: &mut Activation<'_, 'gc>) {
        // Check all unbound text fields to see if they apply to this object.
        // TODO: Replace with `Vec::drain_filter` when stable.
        let mut i = 0;
        let mut len = activation.context.unbound_text_fields.len();
        while i < len {
            if activation.context.unbound_text_fields[i]
                .try_bind_text_field_variable(activation, false)
            {
                activation.context.unbound_text_fields.swap_remove(i);
                len -= 1;
            } else {
                i += 1;
            }
        }
    }

    /// Registers a text field variable binding for this stage object.
    /// Whenever a property with the given name is changed, we should change the text in the text field.
    pub fn register_binding(self, dobj: DisplayObject<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.push(self);
        }
    }

    /// Removes a text field binding for the given text field.
    /// Does not place the text field on the unbound list.
    /// Caller is responsible for placing the text field on the unbound list, if necessary.
    pub fn clear_binding(dobj: DisplayObject<'gc>, text_field: EditText<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.retain(|b| !DisplayObject::ptr_eq(text_field, b.text_field));
        }
    }

    /// Clears all text field bindings from this stage object, and places the textfields on the unbound list.
    /// This is called when the object is removed from the stage.
    pub fn unregister_bindings(dobj: DisplayObject<'gc>, context: &mut UpdateContext<'gc>) {
        let mc = context.gc();
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            for binding in bindings.drain(..) {
                binding.text_field.clear_bound_display_object(context);
                context.unbound_text_fields.push(binding.text_field);
            }
        }
    }
}

/// Represents the sound transform of sounds played inside a Flash MovieClip.
/// Every value is a percentage (0-100), but out of range values are allowed.
/// In AVM1, this is returned by `Sound.getTransform`.
/// In AVM2, this is returned by `Sprite.soundTransform`.
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub struct SoundTransform {
    pub volume: i32,
    pub left_to_left: i32,
    pub left_to_right: i32,
    pub right_to_left: i32,
    pub right_to_right: i32,
}

impl SoundTransform {
    pub const MAX_VOLUME: i32 = 100;

    /// Applies another SoundTransform on top of this SoundTransform.
    #[must_use]
    pub fn concat(mut self, other: SoundTransform) -> SoundTransform {
        const MAX_VOLUME: i64 = SoundTransform::MAX_VOLUME as i64;

        // It seems like Flash masks the results below to 30-bit integers:
        // * Specifically, 0x40000000, -0x40000000 and -0x80000000 are equivalent to zero.
        // Negative values are equivalent to their absolute value.
        const MASK: i32 = (1 << 30) - 1;

        self.volume =
            (i64::from(self.volume) * i64::from(other.volume) / MAX_VOLUME).abs() as i32 & MASK;

        // This is a 2x2 matrix multiply between the transforms.
        // Done with integer math to match Flash behavior.
        let ll0: i64 = self.left_to_left.into();
        let lr0: i64 = self.left_to_right.into();
        let rl0: i64 = self.right_to_left.into();
        let rr0: i64 = self.right_to_right.into();
        let ll1: i64 = other.left_to_left.into();
        let lr1: i64 = other.left_to_right.into();
        let rl1: i64 = other.right_to_left.into();
        let rr1: i64 = other.right_to_right.into();
        self.left_to_left = ((ll0 * ll1 + rl0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.left_to_right = ((lr0 * ll1 + rr0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_left = ((ll0 * rl1 + rl0 * rr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_right = ((lr0 * rl1 + rr0 * rr1) / MAX_VOLUME) as i32 & MASK;

        self
    }

    /// Returns the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.getPan()`
    pub fn pan(&self) -> i32 {
        // It's not clear why Flash has the weird `abs` behavior, but this
        // matches the values that Flash returns (see `sound` regression test).
        if self.left_to_left != Self::MAX_VOLUME {
            Self::MAX_VOLUME - self.left_to_left.abs()
        } else {
            self.right_to_right.abs() - Self::MAX_VOLUME
        }
    }

    /// Modifies the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.setPan()`.
    #[must_use]
    pub fn with_pan(mut self, pan: i32) -> SoundTransform {
        if pan >= 0 {
            self.left_to_left = Self::MAX_VOLUME - pan;
            self.right_to_right = Self::MAX_VOLUME;
        } else {
            self.left_to_left = Self::MAX_VOLUME;
            self.right_to_right = Self::MAX_VOLUME + pan;
        }
        self.left_to_right = 0;
        self.right_to_left = 0;
        self
    }

    pub fn from_avm2_object(as3_st: Avm2Object<'_>) -> Self {
        let sound_transform = as3_st
            .as_sound_transform()
            .expect("Should pass SoundTransform");

        SoundTransform {
            left_to_left: (sound_transform.left_to_left() * 100.0) as i32,
            left_to_right: (sound_transform.left_to_right() * 100.0) as i32,
            right_to_left: (sound_transform.right_to_left() * 100.0) as i32,
            right_to_right: (sound_transform.right_to_right() * 100.0) as i32,
            volume: (sound_transform.volume() * 100.0) as i32,
        }
    }

    pub fn into_avm2_object<'gc>(
        self,
        activation: &mut Avm2Activation<'_, 'gc>,
    ) -> Result<Avm2Object<'gc>, Avm2Error<'gc>> {
        let as3_st = activation
            .avm2()
            .classes()
            .soundtransform
            .construct(activation, &[])?
            .as_object()
            .unwrap()
            .as_sound_transform()
            .unwrap();

        as3_st.set_left_to_left(self.left_to_left as f64 / 100.0);
        as3_st.set_left_to_right(self.left_to_right as f64 / 100.0);
        as3_st.set_right_to_left(self.right_to_left as f64 / 100.0);
        as3_st.set_right_to_right(self.right_to_right as f64 / 100.0);
        as3_st.set_volume(self.volume as f64 / 100.0);

        Ok(as3_st.into())
    }
}

impl Default for SoundTransform {
    fn default() -> Self {
        Self {
            volume: 100,
            left_to_left: 100,
            left_to_right: 0,
            right_to_left: 0,
            right_to_right: 100,
        }
    }
}

/// A version of `DisplayObject` that holds weak pointers.
/// Currently, this is only used by orphan handling, so we only
/// need two variants. If other use cases arise, feel free
/// to add more variants.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub enum DisplayObjectWeak<'gc> {
    MovieClip(MovieClipWeak<'gc>),
    LoaderDisplay(LoaderDisplayWeak<'gc>),
    Bitmap(BitmapWeak<'gc>),
}

impl<'gc> DisplayObjectWeak<'gc> {
    pub fn as_ptr(&self) -> *const DisplayObjectPtr {
        match self {
            DisplayObjectWeak::MovieClip(mc) => mc.as_ptr(),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.as_ptr(),
            DisplayObjectWeak::Bitmap(b) => b.as_ptr(),
        }
    }

    pub fn upgrade(&self, mc: &Mutation<'gc>) -> Option<DisplayObject<'gc>> {
        match self {
            DisplayObjectWeak::MovieClip(movie) => movie.upgrade(mc).map(|m| m.into()),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.upgrade(mc).map(|ld| ld.into()),
            DisplayObjectWeak::Bitmap(b) => b.upgrade(mc).map(|ld| ld.into()),
        }
    }
}

/// AQW build: world matrices cached for the duration of one mouse pick
/// (see `TDisplayObject::local_to_global_matrix_without_own_scroll_rect`).
pub mod pick_matrix_cache {
    use ruffle_render::matrix::Matrix;
    use std::cell::RefCell;

    // Turu: stored inside `super::TLS` to share one pthread_key_t on Android.
    pub(super) struct Tls {
        cache: RefCell<Option<fnv::FnvHashMap<*const (), Matrix>>>,
    }

    impl Tls {
        pub(super) const fn new() -> Self {
            Self {
                cache: RefCell::new(None),
            }
        }
    }

    /// Caches world matrices until dropped. Only for code during which no display object can
    /// move (mouse picking).
    pub struct PickMatrixCache {
        outer: bool,
    }

    impl PickMatrixCache {
        pub fn new() -> Self {
            let outer = super::TLS.with(|tls| {
                let mut c = tls.pick_matrix_cache.cache.borrow_mut();
                let outer = c.is_none();
                if outer {
                    *c = Some(Default::default());
                }
                outer
            });
            Self { outer }
        }
    }

    impl Drop for PickMatrixCache {
        fn drop(&mut self) {
            if self.outer {
                super::TLS.with(|tls| *tls.pick_matrix_cache.cache.borrow_mut() = None);
            }
        }
    }

    pub(super) fn active() -> bool {
        super::TLS.with(|tls| tls.pick_matrix_cache.cache.borrow().is_some())
    }

    pub(super) fn get(object: *const ()) -> Option<Matrix> {
        super::TLS.with(|tls| {
            tls.pick_matrix_cache
                .cache
                .borrow()
                .as_ref()
                .and_then(|m| m.get(&object).copied())
        })
    }

    pub(super) fn put(object: *const (), matrix: Matrix) {
        super::TLS.with(|tls| {
            if let Some(m) = tls.pick_matrix_cache.cache.borrow_mut().as_mut() {
                m.insert(object, matrix);
            }
        });
    }
}

/// AQW build: skipping the parts of the display list a nested frame can't affect.
///
/// Every `gotoAndStop`/`gotoAndPlay` in AS3 (SWF10+) runs frame construction and frame
/// scripts for the *entire* stage (`run_inner_goto_frame`). AQW calls them dozens of times per
/// frame during fights, with thousands of objects on stage: up to ~40% of the main thread.
/// After the first walk in a frame almost everything is "settled": constructed, with no queued
/// goto and no frame script left to run, so walking it again does nothing.
///
/// A movie clip is marked settled at the end of its `run_frame_scripts` if that is provably
/// so for it and all its children (`MovieClip::mark_if_settled`); `construct_frame` and
/// `run_frame_scripts` skip settled clips. Marks expire at the next frame unless the lean
/// script walk or verification is active. New work (a goto, child change or script update)
/// clears a clip and its ancestors (`unsettle`). Detached button states use the epoch too.
pub mod settle {
    use std::cell::Cell;

    // Turu: stored inside `super::TLS` to share one pthread_key_t on Android.
    pub(super) struct Tls {
        // One-frame mode advances this every frame. Persistent mode advances it
        // only when a watched button state changes. 0 and 1 are reserved below.
        epoch: Cell<u64>,
        ever_pending_removal: Cell<bool>,
        stats: Cell<Stats>,
        verified: [Cell<u64>; 3],
        /// Since the last log line: nested frames (a goto's walks over the whole stage), how
        /// often each of `BLOCKS` kept a walked clip from being settled, and a few of the
        /// clips it was (not for "a child clip that is not settled": that one only passes
        /// another clip's reason up).
        nested: Cell<u64>,
        blocked: [Cell<u64>; 15],
        blocked_samples: std::cell::RefCell<Vec<(usize, String)>>,
        // Measure the upper bound for avoiding idle stage/orphan script walks.
        // Removed clips always run separately. Even an empty walk can refresh
        // settled marks, so this is a diagnostic only.
        script_actions: Cell<u64>,
        quiet_walks: Cell<(u64, u64)>,
    }

    impl Tls {
        pub(super) const fn new() -> Self {
            Self {
                epoch: Cell::new(2),
                ever_pending_removal: Cell::new(false),
                stats: Cell::new(Stats {
                    visited: [0; 3],
                    skipped: [0; 3],
                    frames: 0,
                    violations: 0,
                    work: 0,
                }),
                verified: [const { Cell::new(0) }; 3],
                nested: Cell::new(0),
                blocked: [const { Cell::new(0) }; 15],
                blocked_samples: std::cell::RefCell::new(Vec::new()),
                script_actions: Cell::new(0),
                quiet_walks: Cell::new((0, 0)),
            }
        }
    }

    #[inline]
    fn with_tls<R>(f: impl FnOnce(&Tls) -> R) -> R {
        super::TLS.with(|tls| f(&tls.settle))
    }

    pub fn new_frame() {
        if !keeps_marks() {
            with_tls(|tls| tls.epoch.set(tls.epoch.get() + 1));
        }
        // Turu: (for `RUFFLE_ERRORS_ONCE_AB`'s turns; the epoch above needn't move every frame.)
        crate::avm2::aqw_errors::new_frame(super::interp::frame());
    }

    // The lean walks, OFF unless their switches are set.
    //
    // The first walks of a frame still visited every object: `enter_frame`, then
    // `construct_frame` and `run_frame_scripts`, for a room of tens of thousands of objects of
    // which a handful have anything to do.
    //
    // `RUFFLE_LEAN_SCRIPTS` (a `lean-scripts` file next to the exe): a settled mark is not
    // dropped when the next frame starts; it stays until something unsettles the object. All
    // that can give a settled clip construction or script work again goes through `unsettle`
    // already (a clip that plays unsettles itself when its timeline advances, in
    // `run_frame_internal`), so the first `construct_frame` and `run_frame_scripts` of a frame
    // skip what the nested ones skipped.
    //
    // `RUFFLE_LEAN_FRAMES` (a `lean-frames` file): a second mark, "idle": `enter_frame` has
    // nothing to do for a clip and everything below it (`MovieClip::can_idle`: it isn't
    // playing, has no queued tags, isn't to skip a frame, and its children are idle clips or
    // objects without an `enter_frame`). Set at the end of a clip's `enter_frame`, dropped by
    // `wake` (it plays, a goto, its children change, it is told to skip a frame);
    // `enter_frame` skips idle clips.
    //
    // `RUFFLE_LEAN_VERIFY` keeps both kinds of marks but still walks everything, and checks
    // every clip the lean walks would have skipped: that its conditions still hold, and that
    // the walk did no work in it. What it finds is counted and logged (`violation`); with
    // `RUFFLE_LEAN_VERIFY=panic` it panics, for test runs.

    // Read the process switches together. A single clip walk checks several
    // options, often multiple times per frame.
    struct Options {
        enabled: bool,
        scripts: bool,
        buttons: bool,
        trace_nested: bool,
        orphan_cleanup: bool,
        same_frame: bool,
        frames: bool,
        verify: bool,
    }

    #[inline]
    fn options() -> &'static Options {
        static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();
        OPTIONS.get_or_init(|| {
            let enabled = std::env::var_os("RUFFLE_NO_SETTLE").is_none();
            Options {
                enabled,
                scripts: enabled && std::env::var_os("RUFFLE_LEAN_SCRIPTS").is_some(),
                buttons: std::env::var_os("RUFFLE_NO_BUTTON_SKIP").is_none(),
                trace_nested: std::env::var_os("RUFFLE_TRACE_NESTED").is_some(),
                orphan_cleanup: std::env::var_os("RUFFLE_NO_ORPHAN_SKIP").is_none(),
                same_frame: std::env::var_os("RUFFLE_NO_SAME_FRAME_MARKS").is_none(),
                frames: std::env::var_os("RUFFLE_LEAN_FRAMES").is_some(),
                verify: enabled && std::env::var_os("RUFFLE_LEAN_VERIFY").is_some(),
            }
        })
    }

    pub fn lean_scripts() -> bool {
        options().scripts
    }

    /// A/B only the button change, keeping the other lean walks identical.
    pub fn can_skip_buttons() -> bool {
        let opts = options();
        opts.buttons && (opts.scripts || opts.verify)
    }

    pub fn can_skip_orphan_cleanup() -> bool {
        let opts = options();
        opts.orphan_cleanup && (opts.scripts || opts.verify)
    }

    pub fn keep_same_frame_marks() -> bool {
        let opts = options();
        // Turu: also with the marks of one frame (Safe Drawing turns `RUFFLE_LEAN_SCRIPTS`
        // off): a goto to the frame a clip is on queues nothing with those either.
        opts.same_frame && opts.enabled
    }

    pub fn lean_frames() -> bool {
        options().frames
    }

    pub fn lean_verify() -> bool {
        options().verify
    }

    /// An object was marked "pending removal" (AVM1: taken off by a tag while it has an
    /// unload handler, it stays for a frame). `Avm1::remove_pending` looks through the whole
    /// stage for such objects at the start of every frame; until one was ever marked (never,
    /// in an AS3 game) there is nothing to find, and with `lean_frames` it doesn't look.
    pub fn note_pending_removal() {
        with_tls(|tls| tls.ever_pending_removal.set(true));
    }

    pub fn ever_pending_removal() -> bool {
        with_tls(|tls| tls.ever_pending_removal.get())
    }

    /// Whether settled marks are kept (and so have to be cleared) from frame to frame.
    pub fn keeps_marks() -> bool {
        let opts = options();
        opts.scripts || opts.verify
    }

    /// Whether idle marks are set at all.
    pub fn tracks_idle() -> bool {
        let opts = options();
        opts.frames || opts.verify
    }

    /// What the walks did since the last report: clips visited and branches skipped, per walk
    /// (enter_frame, construct_frame, run_frame_scripts), and what the check found.
    #[derive(Clone, Copy, Default)]
    struct Stats {
        visited: [u64; 3],
        skipped: [u64; 3],
        frames: u64,
        violations: u64,
        /// Things the walks do that a skipped clip must not need (counted for the check).
        work: u64,
    }

    pub const ENTER: usize = 0;
    pub const CONSTRUCT: usize = 1;
    pub const SCRIPTS: usize = 2;

    fn stats(change: impl FnOnce(&mut Stats)) {
        with_tls(|tls| {
            let mut stats = tls.stats.get();
            change(&mut stats);
            tls.stats.set(stats);
        });
    }

    /// (Only counted where a lean walk or the check is on.)
    pub fn visited(walk: usize) {
        if keeps_marks() || tracks_idle() {
            stats(|s| s.visited[walk] += 1);
        }
    }

    pub fn skipped(walk: usize) {
        if keeps_marks() || tracks_idle() {
            stats(|s| s.skipped[walk] += 1);
        }
    }

    /// Skip settled clips and inert leaves before dispatching construction
    /// or scripts. A settled MovieClip has an AS3 object (see `settle_block`).
    ///
    /// Keep the caller's iterator (a render-list snapshot or live button
    /// slots). Read each mark only when we reach that child. Earlier children
    /// can run code and invalidate siblings or replace a state. Flush counts
    /// before returning control.
    #[inline]
    pub(super) fn walk_children<'gc>(
        mut children: impl Iterator<Item = super::DisplayObject<'gc>>,
        phase: usize,
    ) -> impl Iterator<Item = super::DisplayObject<'gc>> {
        use super::{DisplayObject, TDisplayObject};

        debug_assert!(matches!(phase, CONSTRUCT | SCRIPTS));
        let opts = options();
        std::iter::from_fn(move || {
            if !opts.enabled || opts.verify {
                return children.next();
            }

            let mut skipped = 0;
            let next = loop {
                let child = children.next();
                match child {
                    Some(DisplayObject::MovieClip(clip)) if clip.is_settled() => skipped += 1,
                    // The same leaves as in MovieClip::settle_block. No script
                    // walk, and construction only creates a missing AS3 object.
                    // Keep first construction and count only skipped clips.
                    Some(
                        leaf @ (DisplayObject::Graphic(_)
                        | DisplayObject::MorphShape(_)
                        | DisplayObject::Text(_)
                        | DisplayObject::EditText(_)
                        | DisplayObject::Video(_)
                        | DisplayObject::Bitmap(_)),
                    ) if phase == SCRIPTS || leaf.object2().is_some() => {}
                    _ => break child,
                }
            };
            if skipped != 0 && (opts.scripts || opts.frames) {
                stats(|s| s.skipped[phase] += skipped);
            }
            next
        })
    }

    /// What `MovieClip::settle_block` returns, in words.
    pub const BLOCKS: [&str; 15] = [
        "no AS3 object yet",
        "not initialized",
        "a loop queued",
        "inside its own script or construction",
        "a queued goto",
        "still loading",
        "not AS3",
        "its pending-script flag would change",
        "a frame script due",
        "a child clip that is not settled",
        "a shape or text without an AS3 object",
        "a button inside",
        "a loader inside",
        "a text line inside",
        "another kind of object inside",
    ];

    /// A queued goto or a button's one-shot script order was consumed.
    pub fn script_action() {
        with_tls(|tls| {
            tls.script_actions
                .set(tls.script_actions.get().wrapping_add(1))
        });
    }

    pub struct ScriptProbe {
        start: std::time::Instant,
        actions: u64,
        scripts: u64,
    }

    pub fn begin_script_probe() -> Option<ScriptProbe> {
        let opts = options();
        (opts.trace_nested && (opts.scripts || opts.frames || opts.verify)).then(|| ScriptProbe {
            start: std::time::Instant::now(),
            actions: with_tls(|tls| tls.script_actions.get()),
            scripts: crate::frame_lifecycle::early_scripts::all_scripts(),
        })
    }

    impl ScriptProbe {
        pub fn finish(self) {
            with_tls(|tls| {
                if self.actions == tls.script_actions.get()
                    && self.scripts == crate::frame_lifecycle::early_scripts::all_scripts()
                {
                    let (count, nanos) = tls.quiet_walks.get();
                    tls.quiet_walks
                        .set((count + 1, nanos + self.start.elapsed().as_nanos() as u64));
                }
            });
        }
    }

    /// A goto ran the walks for the whole stage (`frame_lifecycle::run_inner_goto_frame`).
    pub fn nested_frame() {
        if keeps_marks() || tracks_idle() {
            with_tls(|tls| tls.nested.set(tls.nested.get() + 1));
        }
    }

    /// A clip the walks went through could not be marked settled, so the next walk in this
    /// frame goes through it again. (`describe`: only called for a few each log line.)
    pub fn blocked(why: usize, describe: impl FnOnce() -> String) {
        if !(keeps_marks() || tracks_idle()) {
            return;
        }
        with_tls(|tls| {
            let count = tls.blocked[why].get() + 1;
            tls.blocked[why].set(count);
            if why != 9 && count <= 3 {
                tls.blocked_samples.borrow_mut().push((why, describe()));
            }
        });
    }

    /// A walk did something for a clip: built its object, ran a frame script or a queued
    /// goto, advanced its timeline, placed a queued child.
    pub fn work() {
        if lean_verify() {
            stats(|s| s.work += 1);
        }
    }

    pub fn work_count() -> u64 {
        with_tls(|tls| tls.stats.get().work)
    }

    /// The check found a clip the lean walks would have skipped although it had work.
    pub fn violation(walk: &str, what: &str, object: String) {
        let count = with_tls(|tls| {
            let mut stats = tls.stats.get();
            stats.violations += 1;
            tls.stats.set(stats);
            stats.violations
        });
        if count <= 40 {
            tracing::warn!(
                target: "ruffle_aqw_perf",
                "LEAN VERIFY: {walk} would have been skipped for {object}, but {what}"
            );
        }
        if std::env::var_os("RUFFLE_LEAN_VERIFY").is_some_and(|v| v == "panic") {
            panic!("LEAN VERIFY: {walk} would have been skipped for {object}, but {what}");
        }
    }

    /// Called when a frame's walks are done: a line in the log now and then.
    pub fn frame_done() {
        if !(keeps_marks() || tracks_idle()) {
            return;
        }
        let stats = with_tls(|tls| {
            let mut stats = tls.stats.get();
            stats.frames += 1;
            tls.stats.set(stats);
            stats
        });
        if stats.frames >= 150 {
            let per = |n: u64| n as f64 / stats.frames as f64;
            tracing::info!(
                target: "ruffle_aqw_perf",
                "lean walks (scripts {}, frames {}, check {}): per frame, clips visited / branches skipped: enter_frame {:.0} / {:.0}, construct_frame {:.0} / {:.0}, frame scripts {:.0} / {:.0}; check: {} found in all",
                if lean_scripts() { "on" } else { "off" },
                if lean_frames() { "on" } else { "off" },
                if lean_verify() { "on" } else { "off" },
                per(stats.visited[ENTER]),
                per(stats.skipped[ENTER]),
                per(stats.visited[CONSTRUCT]),
                per(stats.skipped[CONSTRUCT]),
                per(stats.visited[SCRIPTS]),
                per(stats.skipped[SCRIPTS]),
                stats.violations,
            );
            with_tls(|tls| {
                if lean_verify() {
                    tracing::info!(
                        target: "ruffle_aqw_perf",
                        "settled clips checked in {} frames: construct_frame {}, frame scripts {}",
                        stats.frames,
                        tls.verified[CONSTRUCT].take(),
                        tls.verified[SCRIPTS].take(),
                    );
                }
                // What keeps the walks after a goto from skipping what the first walk did.
                let nested = tls.nested.take();
                if nested > 0 && options().trace_nested {
                    let (quiet, nanos) = tls.quiet_walks.take();
                    tracing::info!(
                        target: "ruffle_aqw_perf",
                        "nested script walks: {quiet} of {nested} ran no scripts, queued jumps or special button orders, {:.1} us per game frame in those walks",
                        per(nanos) / 1000.0,
                    );
                }
                let blocked = std::array::from_fn::<u64, 15, _>(|i| tls.blocked[i].take());
                let samples = tls.blocked_samples.take();
                if nested > 0 {
                    let reasons = BLOCKS
                        .iter()
                        .zip(blocked)
                        .filter(|&(_, n)| n > 0)
                        .map(|(what, n)| format!("{what} {:.0}", per(n)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let samples = samples
                        .iter()
                        .map(|(why, clip)| format!("{}: {clip}", BLOCKS[*why]))
                        .collect::<Vec<_>>()
                        .join("; ");
                    tracing::info!(
                        target: "ruffle_aqw_perf",
                        "nested frames (gotos): {:.1} a frame; walked clips left unsettled, per frame: {reasons}; some of them: {samples}",
                        per(nested),
                    );
                }
                tls.stats.set(Stats {
                    violations: stats.violations,
                    work: stats.work,
                    ..Stats::default()
                });
            });
        }
    }

    /// Exercise the actual nested-frame lifecycle on the load benchmark's stage.
    /// Count only this burst, excluding loading and the preceding game frames.
    #[cfg(test)]
    pub(crate) fn bench_nested(context: &mut crate::context::UpdateContext<'_>, repeats: usize) {
        assert!(keeps_marks() || tracks_idle(), "set RUFFLE_LEAN_SCRIPTS=1");
        let clip = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
        let blocked = || with_tls(|tls| tls.blocked.each_ref().map(Cell::get));
        let before = with_tls(|tls| tls.stats.get());
        let previous = blocked();
        let nested = with_tls(|tls| tls.nested.get());
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            crate::frame_lifecycle::run_inner_goto_frame(context, &[], clip);
        }
        let elapsed = start.elapsed();
        let count = with_tls(|tls| tls.nested.get()) - nested;
        assert!(count >= repeats as u64);
        let after = with_tls(|tls| tls.stats.get());
        println!("  {count} nested frames ({repeats} requested) in {elapsed:.2?}");
        for (phase, name) in [(CONSTRUCT, "construct_frame"), (SCRIPTS, "frame scripts")] {
            let visited = after.visited[phase] - before.visited[phase];
            let skipped = after.skipped[phase] - before.skipped[phase];
            println!("    {name}: {visited} visits, {skipped} branches skipped");
        }
        for ((name, now), old) in BLOCKS.iter().zip(blocked()).zip(previous) {
            if now > old {
                println!("    {name}: {}", now - old);
            }
        }
    }

    /// Run with RUFFLE_LEAN_SCRIPTS=1 and RUFFLE_LEAN_VERIFY=panic. A zero
    /// violation count alone cannot tell us if verification ran at all.
    #[test]
    #[ignore = "requires the lean walk switches"]
    fn verify_walks_settled_clips() {
        use super::TDisplayObject;
        use crate::player::PlayerBuilder;
        use ruffle_common::duration::FloatDuration;

        assert!(lean_scripts() && lean_verify());
        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.mutate_with_update_context(|context| {
            let clip = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
            for same_frame in [true, false] {
                assert!(clip.is_settled());
                if !same_frame {
                    new_frame();
                }
                let before = with_tls(|tls| tls.stats.get());
                let checked = with_tls(|tls| tls.verified.each_ref().map(Cell::get));
                crate::frame_lifecycle::run_inner_goto_frame(context, &[], clip);
                let after = with_tls(|tls| tls.stats.get());
                for walk in [CONSTRUCT, SCRIPTS] {
                    assert!(after.visited[walk] > before.visited[walk]);
                    assert!(with_tls(|tls| tls.verified[walk].get()) > checked[walk]);
                    assert_eq!(after.skipped[walk], before.skipped[walk]);
                }
                assert_eq!(after.violations, 0);
            }
        });
    }

    #[test]
    #[ignore = "requires RUFFLE_LEAN_SCRIPTS=1"]
    fn same_frame_goto_runs_the_lifecycle_with_settled_marks() {
        use super::{GotoInfo, StopOrPlay, TDisplayObject};
        use crate::player::PlayerBuilder;
        use ruffle_common::duration::FloatDuration;

        assert!(keep_same_frame_marks());
        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.mutate_with_update_context(|context| {
            let clip = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
            let frame = clip.current_frame();
            for stop_or_play in [StopOrPlay::Play, StopOrPlay::Stop] {
                assert!(clip.is_settled());
                let nested = with_tls(|tls| tls.nested.get());
                let before = with_tls(|tls| tls.stats.get());
                let checked = with_tls(|tls| tls.verified.each_ref().map(Cell::get));
                clip.goto_frame(
                    context,
                    GotoInfo {
                        frame,
                        stop_or_play,
                    },
                );
                assert_eq!(with_tls(|tls| tls.nested.get()), nested + 1);
                assert_eq!(clip.current_frame(), frame);
                let after = with_tls(|tls| tls.stats.get());
                for walk in [CONSTRUCT, SCRIPTS] {
                    if lean_verify() {
                        assert!(with_tls(|tls| tls.verified[walk].get()) > checked[walk]);
                    } else {
                        assert!(after.skipped[walk] > before.skipped[walk]);
                    }
                }
                assert_eq!(after.violations, before.violations);
            }
            assert!(!clip.playing());
        });
    }

    /// The inactive state has no parent link and old marks could hide new
    /// work from a nested goto. Also exercise the ordinary branch next to it.
    #[test]
    #[ignore = "requires RUFFLE_LEAN_SCRIPTS=1"]
    fn detached_button_state_invalidates_ancestors() {
        use super::{Avm2Button, MovieClip, TDisplayObject, TDisplayObjectContainer};
        use crate::player::PlayerBuilder;
        use ruffle_common::duration::FloatDuration;

        assert!(lean_scripts());
        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.mutate_with_update_context(|context| {
            let root = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
            let movie = root.movie();
            let panel = MovieClip::new(movie, context.gc());
            let other = MovieClip::new(movie, context.gc());
            root.replace_at_depth(context, panel.into(), 1);
            root.replace_at_depth(context, other.into(), 2);
            let tag = swf::Button {
                id: 1,
                is_track_as_menu: false,
                records: vec![],
                actions: vec![],
            };
            let button = Avm2Button::from_swf_tag(&tag, movie, context, true);
            panel.replace_at_depth(context, button.into(), 1);
            let jump = |context: &mut crate::context::UpdateContext<'_>| {
                let root = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
                crate::frame_lifecycle::run_inner_goto_frame(context, &[], root);
            };
            jump(context);
            jump(context);
            assert!(root.is_settled() && panel.is_settled() && other.is_settled());
            let over = button.get_state_child(swf::ButtonState::OVER).unwrap();
            assert!(over.parent().is_none());
            let over = over.as_movie_clip().unwrap();
            let child = MovieClip::new(movie, context.gc());
            over.replace_at_depth(context, child.into(), 1);
            assert!(!root.is_settled() && !panel.is_settled());
            assert!(other.is_settled());
            assert!(child.object2().is_none());
            jump(context);
            assert!(child.object2().is_some());

            // A fresh button can settle again. Replacing its hidden hit state
            // must invalidate the ancestors before any callbacks are run.
            let replacement = Avm2Button::from_swf_tag(&tag, movie, context, true);
            panel.replace_at_depth(context, replacement.into(), 1);
            jump(context);
            jump(context);
            assert!(root.is_settled());
            let hit = MovieClip::new(movie, context.gc());
            replacement.set_state_child(context, swf::ButtonState::HIT_TEST, Some(hit.into()));
            assert!(!root.is_settled() && other.is_settled());
            jump(context);
            assert!(hit.object2().is_some());
            assert_eq!(with_tls(|tls| tls.stats.get().violations), 0);
        });
    }

    #[test]
    fn nested_walk_observes_sibling_changes_without_replacing_the_snapshot() {
        use super::{MovieClip, TDisplayObject, TDisplayObjectContainer};
        use crate::frame_lifecycle::run_inner_goto_frame;
        use crate::player::PlayerBuilder;
        use ruffle_common::duration::FloatDuration;

        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.mutate_with_update_context(|context| {
            let root = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
            let movie = root.movie();
            for phase in [CONSTRUCT, SCRIPTS] {
                let first = MovieClip::new(movie, context.gc());
                let later = MovieClip::new(movie, context.gc());
                for depth in 1..=6 {
                    let clip = match depth {
                        2 => first,
                        5 => later,
                        _ => MovieClip::new(movie, context.gc()),
                    };
                    root.replace_at_depth(context, clip.into(), depth);
                }
                run_inner_goto_frame(context, &[], root);
                run_inner_goto_frame(context, &[], root);
                assert_eq!(later.is_settled(), options().enabled);
                first.unsettle();
                let before = with_tls(|tls| tls.stats.get().skipped[phase]);
                let mut seen = Vec::new();
                let skip = options().enabled && !lean_verify();
                let count = skip && (keeps_marks() || tracks_idle());
                for child in walk_children(root.iter_render_list(), phase) {
                    seen.push(child.depth());
                    if child.depth() == 2 {
                        assert_eq!(
                            with_tls(|tls| tls.stats.get().skipped[phase]) - before,
                            if count { 1 } else { 0 }
                        );
                        // Simulate a script invalidating a later sibling while
                        // also replacing it in the live display list.
                        later.unsettle();
                        let replacement = MovieClip::new(movie, context.gc());
                        root.replace_at_depth(context, replacement.into(), 5);
                    }
                    if child.depth() == 5 {
                        assert_eq!(child.as_ptr(), later.as_ptr());
                    }
                }
                if skip {
                    assert_eq!(seen, [2, 5]);
                } else {
                    assert_eq!(seen, [1, 2, 3, 4, 5, 6]);
                }
                assert_eq!(
                    with_tls(|tls| tls.stats.get().skipped[phase]) - before,
                    if count { 4 } else { 0 }
                );
            }
        });
    }

    #[test]
    fn nested_walk_keeps_unconstructed_children_and_verifies_settled_siblings() {
        use super::{MovieClip, TDisplayObject, TDisplayObjectContainer};
        use crate::frame_lifecycle::run_inner_goto_frame;
        use crate::player::PlayerBuilder;
        use ruffle_common::duration::FloatDuration;

        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.mutate_with_update_context(|context| {
            let root = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
            let movie = root.movie();
            let idle = MovieClip::new(movie, context.gc());
            root.replace_at_depth(context, idle.into(), 1);
            run_inner_goto_frame(context, &[], root);
            run_inner_goto_frame(context, &[], root);
            assert_eq!(idle.is_settled(), options().enabled);

            let manual = MovieClip::new(movie, context.gc());
            manual.set_manual_frame_construct(true);
            root.replace_at_depth(context, manual.into(), 2);
            let before = with_tls(|tls| tls.stats.get());
            let checked = with_tls(|tls| tls.verified.each_ref().map(Cell::get));
            run_inner_goto_frame(context, &[], root);
            assert!(manual.object2().is_none());
            assert!(!manual.is_settled() && !root.is_settled());
            manual.set_manual_frame_construct(false);
            run_inner_goto_frame(context, &[], root);
            assert!(manual.object2().is_some());
            let after = with_tls(|tls| tls.stats.get());
            assert_eq!(after.violations, before.violations);
            for phase in [CONSTRUCT, SCRIPTS] {
                if lean_verify() {
                    assert_eq!(after.skipped[phase], before.skipped[phase]);
                    assert!(with_tls(|tls| tls.verified[phase].get()) >= checked[phase] + 2);
                } else if options().enabled && (keeps_marks() || tracks_idle()) {
                    assert!(after.skipped[phase] >= before.skipped[phase] + 2);
                }
            }
        });
    }

    #[test]
    fn mark_lifetime_matches_walk_mode() {
        let ordinary = SettledMark::default();
        let dependent = SettledMark::default();
        ordinary.set(false);
        dependent.set(true);
        assert_eq!(ordinary.is_set(), options().enabled);
        assert_eq!(dependent.is_set(), options().enabled);
        new_frame();
        assert_eq!(ordinary.is_set(), keeps_marks());
        assert_eq!(dependent.is_set(), keeps_marks());
        if keeps_marks() {
            let button = SettledMark::default();
            assert!(button.watch());
            button.invalidate_buttons();
            assert!(ordinary.is_set() && !dependent.is_set());
            dependent.set(true);
            assert!(!button.watch());
            button.invalidate_buttons();
            assert!(dependent.is_set());
        }
    }

    pub enum Walk {
        Run,
        Skip,
        Verify,
    }

    // Inactive SimpleButton states have no parent link. A state can acquire
    // work while detached, or be shared by buttons. Version just the branches
    // that rely on button states, without retaining any of the display objects.
    #[derive(Clone, Copy, Default)]
    enum Watch {
        #[default]
        New,
        Watching,
        Changed,
    }

    /// Zero means unset. For one-frame marks the stamp is the frame epoch.
    /// For persistent marks it is 1 (ordinary) or the button revision (>= 2).
    /// The watch fits in the original mark's padding on 64-bit builds.
    #[derive(Default)]
    pub struct SettledMark {
        stamp: Cell<u64>,
        idle: Cell<bool>,
        watch: Cell<Watch>,
    }

    impl Clone for SettledMark {
        fn clone(&self) -> Self {
            Self::default()
        }
    }

    impl SettledMark {
        #[inline]
        pub fn is_set(&self) -> bool {
            let stamp = self.stamp.get();
            stamp == 1 || (stamp != 0 && stamp == with_tls(|tls| tls.epoch.get()))
        }

        /// Called for a button and each of its mutable state roots. Replacing
        /// a state or clearing a watched clip must also invalidate detached users.
        /// Once a watched state changes, use the normal walks for it from then
        /// on. An animated button must not invalidate every panel on every tick.
        pub fn watch(&self) -> bool {
            if matches!(self.watch.get(), Watch::Changed) {
                return false;
            }
            self.watch.set(Watch::Watching);
            true
        }

        pub fn invalidate_buttons(&self) {
            if matches!(self.watch.get(), Watch::Watching) {
                self.watch.set(Watch::Changed);
                with_tls(|tls| tls.epoch.set(tls.epoch.get() + 1));
            }
        }

        pub fn depends_on_buttons(&self) -> bool {
            self.stamp.get() > 1
        }

        /// Verify takes precedence even with lean scripts on (the desktop default).
        /// Nested gotos can revisit a mark in the very frame that set it.
        #[inline]
        pub fn walk(&self, phase: usize) -> Walk {
            if !self.is_set() {
                visited(phase);
                Walk::Run
            } else if lean_verify() {
                with_tls(|tls| tls.verified[phase].set(tls.verified[phase].get() + 1));
                visited(phase);
                Walk::Verify
            } else {
                skipped(phase);
                Walk::Skip
            }
        }

        pub fn set(&self, buttons: bool) {
            let opts = options();
            if opts.enabled {
                let permanent = !buttons && (opts.scripts || opts.verify);
                self.stamp.set(if permanent {
                    1
                } else {
                    with_tls(|tls| tls.epoch.get())
                });
            }
        }

        pub fn clear(&self) {
            self.stamp.set(0);
            self.invalidate_buttons();
        }

        pub fn is_idle(&self) -> bool {
            self.idle.get()
        }

        pub fn set_idle(&self) {
            self.idle.set(true);
        }

        pub fn clear_idle(&self) {
            self.idle.set(false);
        }
    }
}

/// AQW build: logs the render bounds of `object` and its descendants that are huge
/// (> 20,000 px), to find what blows up a cacheAsBitmap object's size.
fn aqw_log_oversize_parts<'gc>(
    object: DisplayObject<'gc>,
    matrix: &Matrix,
    view_matrix: &Matrix,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    let own = *matrix * object.self_bounds(BoundsMode::Engine);
    let total = object.render_bounds_with_transform(matrix, true, view_matrix);
    let huge = |r: &Rectangle<Twips>| {
        r.is_valid() && (r.width().to_pixels() > 20000.0 || r.height().to_pixels() > 20000.0)
    };
    if !huge(&total) {
        return;
    }
    let class = object
        .object2()
        .map(|o| o.instance_class().name().local_name().to_string())
        .unwrap_or_default();
    let m = object.base().matrix();
    tracing::warn!(
        "  {}{:?} [{class}] {:?}: own {:?} total {:?}; matrix a {} b {} c {} d {} tx {} ty {}; filters {:?}; scroll_rect {:?}",
        "  ".repeat(depth),
        object.name(),
        format!("{object:?}")
            .split('(')
            .next()
            .unwrap_or_default()
            .to_string(),
        own,
        total,
        m.a,
        m.b,
        m.c,
        m.d,
        m.tx.to_pixels(),
        m.ty.to_pixels(),
        object.filters(),
        object.scroll_rect(),
    );
    if let Some(ctr) = object.as_container() {
        for child in ctr.iter_render_list() {
            let child_matrix = *matrix * child.base().matrix();
            aqw_log_oversize_parts(child, &child_matrix, view_matrix, depth + 1);
        }
    }
}

/// AQW build: `RUFFLE_TRACE_CACHE=<ancestor name>` (e.g. `mcPreview`) logs, every frame, how
/// a cacheAsBitmap object under that ancestor is placed (target `ruffle_aqw_trace`).
fn aqw_trace_cache_placement<'gc>(
    object: DisplayObject<'gc>,
    info: &DrawCacheInfo,
    offset_x: Twips,
    offset_y: Twips,
) {
    static FILTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(filter) = FILTER.get_or_init(|| std::env::var("RUFFLE_TRACE_CACHE").ok()) else {
        return;
    };
    let mut node = Some(object);
    let mut found = false;
    for _ in 0..8 {
        let Some(n) = node else { break };
        if n.name().is_some_and(|name| name.to_string() == *filter) {
            found = true;
            break;
        }
        node = n.parent();
    }
    if !found {
        return;
    }
    let m = &info.base_transform.matrix;
    // (A reduced picture's matrix and offsets are in its own, smaller pixels.)
    let x = (m.tx + offset_x).to_pixels() / f64::from(info.scale);
    let y = (m.ty + offset_y).to_pixels() / f64::from(info.scale);
    tracing::info!(
        target: "ruffle_aqw_trace",
        "cache {:?}: dirty {} bounds x {:.3}..{:.3} y {:.3}..{:.3} tx {:.3} ty {:.3} draw_offset {:?} -> placed at x {:.3} (err {:+.3}) y {:.3} (err {:+.3}) scale {:.4}",
        object.name(),
        info.dirty,
        info.bounds.x_min.to_pixels(),
        info.bounds.x_max.to_pixels(),
        info.bounds.y_min.to_pixels(),
        info.bounds.y_max.to_pixels(),
        m.tx.to_pixels(),
        m.ty.to_pixels(),
        (info.draw_offset.x, info.draw_offset.y),
        x,
        x.round() - x,
        y,
        y.round() - y,
        m.a,
    );
}

/// AQW build: the texture size for a cacheAsBitmap object (with its filters) of `width` x
/// `height` pixels.
///
/// The texture of a cached object (and the pooled textures its draw and filters use, which are
/// the same size) was exactly the object's size. Animated objects with filters (glowing AQW
/// skill effects, weapons, capes) change size every frame, so every frame made new textures:
/// 50-100 per frame in fights, up to ~470 requested. On weak or integrated graphics that's tens
/// of milliseconds per frame, plus memory churn. Rounding each side up in steps of 1/8 of its
/// power-of-two size (100 -> 112, 300 -> 320, at most ~12% more per side) lets an animating
/// object keep its textures. The extra area is at the right and bottom, transparent, and not
/// part of anything the object draws, so it only changes the image where a filter could see it:
/// only outer glows/shadows and blurs are allowed (around their content they already have a
/// transparent margin as wide as the blur), not inner/knockout ones, bevels, color matrices
/// (which can turn transparent pixels visible), convolution, displacement or shaders, and not
/// with an opaque background (which fills the whole texture).
fn cache_texture_size(
    width: u32,
    height: u32,
    filters: &[Filter],
    opaque_background: Option<Color>,
) -> (u32, u32) {
    let steps_allowed = crate::cache_size_steps()
        && opaque_background.is_none()
        && filters.iter().all(|filter| match filter {
            Filter::BlurFilter(_) => true,
            Filter::GlowFilter(glow) => !glow.is_inner() && !glow.is_knockout(),
            Filter::DropShadowFilter(shadow) => !shadow.is_inner() && !shadow.is_knockout(),
            _ => false,
        });
    if !steps_allowed {
        return (width, height);
    }
    let step_up = |size: u32| {
        if size == 0 || size >= 4096 {
            return size;
        }
        let step = (size.next_power_of_two() / 8).max(16);
        size.div_ceil(step) * step
    };
    (step_up(width), step_up(height))
}

/// AQW build: `matrix` with its scale/rotation part times `scale` (its translation kept).
fn scaled_matrix(matrix: &Matrix, scale: f32) -> Matrix {
    if scale == 1.0 {
        return *matrix;
    }
    Matrix {
        a: matrix.a * scale,
        b: matrix.b * scale,
        c: matrix.c * scale,
        d: matrix.d * scale,
        ..*matrix
    }
}

/// AQW build: how much smaller than on screen a cacheAsBitmap object (with its filters) is
/// drawn, the matrix it's drawn with into its picture, and its bounds under that matrix.
///
/// Flash gives a cached or filtered object no picture when that would be over 8191 pixels a
/// side or 16,777,215 pixels in all (2880 a side before SWF 10), counted in screen pixels:
/// the object is then drawn without its filters. AQW draws its 960x550 stage at the window's
/// size, so on a big window (4K: about 3.9 times) a room's backdrop with a color matrix filter
/// (in /sevencircleswar, 1.3 million stage pixels with its parts out of view) crosses it and
/// loses its colors, while a 1080p screen (and the game's launcher) draws it smaller and keeps
/// them. Here such an object's picture is drawn at the largest scale that fits (filters scaled
/// with it) and stretched back: a little softer than the rest of the screen, but with its
/// filters. Only on a stage drawn bigger than `REFERENCE_VIEW_SCALE`, and only for an object
/// whose picture fits the limits at that scale: one that is too big there too is drawn without
/// its filters at every larger size as well, as before. Below `MIN_CACHE_SCALE`, or without
/// `RUFFLE_CACHE_REDUCTION`, Flash's behaviour is kept.
/// Returns scale 1 and `matrix` itself when the picture fits, or is left to Flash's behaviour.
fn cache_reduction<'gc>(
    this: DisplayObject<'gc>,
    matrix: &Matrix,
    view_matrix: &Matrix,
    filters: &[Filter],
    opaque_background: Option<Color>,
    swf_version: u8,
    mut layers: Option<&mut replay::layers::Layers<'gc>>,
) -> (f32, Matrix, Rectangle<Twips>) {
    let mut measure = |scale: f32| {
        let matrix = if scale == 1.0 {
            *matrix
        } else {
            Matrix::scale(scale, scale) * *matrix
        };
        let view = scaled_matrix(view_matrix, scale);
        // (The object's own filters are grown below, as `render_base` does.)
        let bounds = replay::layers::bounds(layers.as_deref_mut(), this, &matrix, &view);
        (matrix, view, bounds)
    };
    // The texture `render_base` would ask for (`margin`: one pixel more each way for
    // `stabilize_cache_bounds`), or `None` past the u16 limit it has.
    let texture_size =
        |view: &Matrix, bounds: &Rectangle<Twips>, margin: f64| -> Option<(u32, u32)> {
            let width = bounds.width().to_pixels().ceil().max(0.0) + margin;
            let height = bounds.height().to_pixels().ceil().max(0.0) + margin;
            if width > u16::MAX as f64 || height > u16::MAX as f64 {
                return None;
            }
            let mut rect = Rectangle {
                x_min: Twips::ZERO,
                x_max: Twips::from_pixels(width),
                y_min: Twips::ZERO,
                y_max: Twips::from_pixels(height),
            };
            for filter in filters {
                let mut filter = filter.clone();
                filter.scale(view.a, view.d);
                rect = render_filter_dest_rect(&filter, rect);
            }
            let width = rect.x_max.to_pixels().ceil() - rect.x_min.to_pixels().floor();
            let height = rect.y_max.to_pixels().ceil() - rect.y_min.to_pixels().floor();
            Some(cache_texture_size(
                width.max(0.0) as u32,
                height.max(0.0) as u32,
                filters,
                opaque_background,
            ))
        };
    let fits = |size: Option<(u32, u32)>| {
        size.is_some_and(|(width, height)| cache_size_acceptable(width, height, swf_version))
    };

    let (full_matrix, full_view, full_bounds) = measure(1.0);
    if !cache_reduction_enabled() || !full_bounds.is_valid() {
        return (1.0, full_matrix, full_bounds);
    }
    // Only what the reference size shows with its filters keeps them on a bigger screen (see
    // `REFERENCE_VIEW_SCALE`). (`view_matrix` is the stage's, times the reduction of the cached
    // pictures this one is drawn into.)
    let view_scale = view_matrix.a.abs().max(view_matrix.d.abs());
    if view_scale <= REFERENCE_VIEW_SCALE {
        return (1.0, full_matrix, full_bounds);
    }
    // Computing the hypothetical full texture below also scales and
    // measures every filter. At or below the reference scale it cannot
    // affect the result. Actual filter sizing still runs in render_base.
    // (Without the margin here: whatever fitted before, before `stabilize_cache_bounds`
    // could only grow it, still gets scale 1 and is drawn exactly as before.)
    let Some((width, height)) = texture_size(&full_view, &full_bounds, 0.0) else {
        return (1.0, full_matrix, full_bounds);
    };
    if cache_size_acceptable(width, height, swf_version) || width == 0 || height == 0 {
        return (1.0, full_matrix, full_bounds);
    }
    let (_, reference_view, reference_bounds) = measure(REFERENCE_VIEW_SCALE / view_scale);
    if !fits(texture_size(&reference_view, &reference_bounds, 0.0)) {
        return (1.0, full_matrix, full_bounds);
    }
    let (max_side, max_total) = if swf_version > 9 {
        (8190.0, 16_777_214.0)
    } else {
        (2879.0, f64::INFINITY)
    };
    let (width, height) = (f64::from(width), f64::from(height));
    let mut scale = (max_side / width)
        .min(max_side / height)
        .min((max_total / (width * height)).sqrt()) as f32;
    // (Filter growth and rounding don't shrink exactly with the scale: a few tries.) The scale
    // is rounded down to 1/128: an animated object whose bounds change a little keeps its scale,
    // so its matrix, and its picture isn't redrawn (and remade at another size) for that alone.
    for _ in 0..8 {
        scale = (scale * 128.0).floor() / 128.0;
        if scale < MIN_CACHE_SCALE {
            break;
        }
        let (matrix, view, bounds) = measure(scale);
        if fits(texture_size(&view, &bounds, 1.0)) {
            return (scale, matrix, bounds);
        }
        scale *= 0.97;
    }
    (1.0, full_matrix, full_bounds)
}

/// AQW build: keeps an animated cacheAsBitmap object from shaking.
///
/// The cached bitmap is placed with `PixelSnapping::Always` at `bounds.x_min` (plus the filter
/// offset), so the content lands off by `round(x) - x`. That's fine for a still object, but an
/// animated one is re-cached every frame with different bounds (e.g. AQW's inventory previews:
/// swinging, particles), and the rounding error jumped between -0.5 and +0.5 px every frame.
/// Here the cache's top-left corner keeps the same sub-pixel phase relative to the object's
/// origin as when it was first drawn (moved out by whole pixels to still cover the bounds), so
/// the error stays constant. The first frame is unchanged.
fn stabilize_cache_bounds(
    cache: &mut BitmapCache,
    bounds: Rectangle<Twips>,
    matrix: &Matrix,
) -> Rectangle<Twips> {
    if !bounds.is_valid() {
        return bounds;
    }
    let rel_x = (bounds.x_min - matrix.tx).get();
    let rel_y = (bounds.y_min - matrix.ty).get();
    let (phase_x, phase_y) = *cache
        .aqw_phase
        .get_or_insert((rel_x.rem_euclid(20), rel_y.rem_euclid(20)));
    // Largest value <= rel that is congruent to the phase (mod one pixel).
    let snap = |rel: i32, phase: i32| rel - (rel - phase).rem_euclid(20);
    Rectangle {
        x_min: matrix.tx + Twips::new(snap(rel_x, phase_x)),
        y_min: matrix.ty + Twips::new(snap(rel_y, phase_y)),
        x_max: bounds.x_max,
        y_max: bounds.y_max,
    }
}

#[cfg(test)]
mod auto_blend_cache_tests {
    use super::*;
    use ruffle_render::commands::Command;

    fn blend_cmd(mode: swf::BlendMode) -> Command {
        Command::Blend(CommandList::new(), RenderBlendMode::Builtin(mode))
    }

    fn base_rect() -> Command {
        Command::DrawRect {
            color: Color::WHITE,
            matrix: Matrix::IDENTITY,
        }
    }

    #[test]
    fn counts_complex_blends_after_base_draw() {
        let cmds = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Multiply),
            blend_cmd(swf::BlendMode::HardLight),
            blend_cmd(swf::BlendMode::Add),
            blend_cmd(swf::BlendMode::Darken),
            blend_cmd(swf::BlendMode::Overlay),
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (4, true));
    }

    #[test]
    fn rejects_complex_blend_before_base_draw() {
        let cmds = vec![
            blend_cmd(swf::BlendMode::Overlay),
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (0, false));
    }

    #[test]
    fn ignores_trivial_blends_only() {
        let cmds = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Multiply),
            blend_cmd(swf::BlendMode::Add),
            blend_cmd(swf::BlendMode::Screen),
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (0, true));
    }

    #[test]
    fn mask_stencil_draws_do_not_count_as_base() {
        let cmds = vec![
            Command::PushMask,
            base_rect(),
            Command::ActivateMask,
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            Command::DeactivateMask,
            base_rect(),
            Command::PopMask,
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (0, false));

        // Nested blends inside stencil-only mask geometry do not inflate `complex_count`.
        let mut stencil_layer = CommandList::new();
        stencil_layer.commands.push(base_rect());
        stencil_layer
            .commands
            .push(blend_cmd(swf::BlendMode::Overlay));
        stencil_layer
            .commands
            .push(blend_cmd(swf::BlendMode::Overlay));
        stencil_layer
            .commands
            .push(blend_cmd(swf::BlendMode::Overlay));
        stencil_layer
            .commands
            .push(blend_cmd(swf::BlendMode::Overlay));
        let stencil_blends = vec![
            Command::PushMask,
            Command::Blend(
                stencil_layer,
                RenderBlendMode::Builtin(swf::BlendMode::Layer),
            ),
            Command::ActivateMask,
            base_rect(),
            Command::DeactivateMask,
            base_rect(),
            Command::PopMask,
        ];
        assert_eq!(analyze_auto_blend_commands(&stencil_blends), (0, true));
    }

    #[test]
    fn base_draw_after_activate_mask_allows_complex_blends() {
        let cmds = vec![
            Command::PushMask,
            base_rect(),
            Command::ActivateMask,
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            Command::DeactivateMask,
            base_rect(),
            Command::PopMask,
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (4, true));
    }

    #[test]
    fn rejects_alpha_and_erase_blends_flat_and_nested() {
        let flat = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Alpha),
        ];
        assert_eq!(analyze_auto_blend_commands(&flat), (0, false));

        let mut inner = CommandList::new();
        inner.commands.push(blend_cmd(swf::BlendMode::Erase));
        let nested = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            Command::Blend(inner, RenderBlendMode::Builtin(swf::BlendMode::Layer)),
        ];
        assert_eq!(analyze_auto_blend_commands(&nested), (0, false));
    }

    #[test]
    fn rejects_nested_stage3d_in_blend_and_alpha_mask() {
        #[derive(Debug)]
        struct DummyBitmap;
        impl ruffle_render::bitmap::BitmapHandleImpl for DummyBitmap {}

        let stage3d = Command::RenderStage3D {
            bitmap: ruffle_render::bitmap::BitmapHandle(std::sync::Arc::new(DummyBitmap)),
            transform: Transform::default(),
        };
        let mut blend_sub = CommandList::new();
        blend_sub.commands.push(stage3d.clone());
        let in_blend = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            Command::Blend(blend_sub, RenderBlendMode::Builtin(swf::BlendMode::Normal)),
        ];
        assert_eq!(analyze_auto_blend_commands(&in_blend), (0, false));

        let mut maskee = CommandList::new();
        maskee.commands.push(stage3d);
        let in_alpha_mask = vec![
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            Command::RenderAlphaMask {
                maskee_commands: maskee,
                mask_commands: CommandList::new(),
            },
        ];
        assert_eq!(analyze_auto_blend_commands(&in_alpha_mask), (0, false));
    }

    #[test]
    fn auto_blend_state_gates_per_swf_frame_and_resets_on_matrix_change() {
        let mut state = AutoBlendState::default();
        let id = [1.0, 0.0, 0.0, 1.0];
        let rot = [0.8, 0.6, -0.6, 0.8];

        // Same SWF frame (interpolated in-between pictures) only counts once.
        assert!(!state.record_eligible(10, id, AUTO_BLEND_THRESHOLD));
        assert!(!state.record_eligible(10, id, AUTO_BLEND_THRESHOLD));
        assert_eq!(state.settle, 1);

        // Changing linear matrix resets settle to 1 instead of settling.
        assert!(!state.record_eligible(11, rot, AUTO_BLEND_THRESHOLD));
        assert_eq!(state.settle, 1);

        // Next SWF frame with same matrix settles and returns true.
        assert!(state.record_eligible(12, rot, AUTO_BLEND_THRESHOLD));
        assert_eq!(state.settle, 0);

        // Cooldown advances at most once per SWF frame.
        state.enter_cooldown(12);
        assert!(state.tick_cooldown(12));
        assert_eq!(state.cooldown, AUTO_BLEND_COOLDOWN_FRAMES);
        assert!(state.tick_cooldown(13));
        assert_eq!(state.cooldown, AUTO_BLEND_COOLDOWN_FRAMES - 1);
        assert!(state.tick_cooldown(13));
        assert_eq!(state.cooldown, AUTO_BLEND_COOLDOWN_FRAMES - 1);

        // Cooldown 1 -> 0 followed by a same-frame walk defers settle to the next SWF frame.
        state.cooldown = 1;
        state.last_frame = 39;
        assert!(state.tick_cooldown(40));
        assert_eq!(state.cooldown, 0);
        assert!(!state.tick_cooldown(40));
        assert!(!state.record_eligible(40, rot, AUTO_BLEND_THRESHOLD));
        assert_eq!(state.settle, 0);
        assert!(!state.record_eligible(41, rot, AUTO_BLEND_THRESHOLD));
        assert_eq!(state.settle, 1);
        assert!(state.record_eligible(42, rot, AUTO_BLEND_THRESHOLD));
    }

    /// Settles `state` in frames `frame` and `frame + 1`, and finds it the wrong size.
    fn settle_unfit(state: &mut AutoBlendState, frame: u64, matrix: [f32; 4]) {
        assert!(!state.record_eligible(frame, matrix, AUTO_BLEND_THRESHOLD));
        assert!(state.record_eligible(frame + 1, matrix, AUTO_BLEND_THRESHOLD));
        state.note_unfit(matrix);
    }

    const ID: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const ROTATED: [f32; 4] = [0.8, 0.6, -0.6, 0.8];

    #[test]
    fn an_unfit_container_is_left_alone_until_it_changes() {
        fn scenario<'gc>(mc: &gc_arena::Mutation<'gc>) {
            let movie = SwfMovie::new(mc, crate::tag_utils::SwfMovieData::empty(10, None));
            let (outer, inner) = (MovieClip::new(movie, mc), MovieClip::new(movie, mc));
            DisplayObjectBase::set_parent_ignoring_orphan_list(
                Gc::write(mc, inner.base()),
                Some(outer.into()),
            );
            let (outer, inner) = (outer.base(), inner.base());
            let note = &outer.render_note;
            let mut state = AutoBlendState::default();
            assert!(!state.is_unfit(0, ID, note));

            // What changed before it was measured doesn't matter, nor how long ago that was, nor
            // where the container is.
            replay::mark_dirty(&inner);
            settle_unfit(&mut state, 1, ID);
            replay::mark_moved(&outer);
            assert!(state.is_unfit(2, ID, note) && state.is_unfit(10_000, ID, note));

            // Something in it changed without `invalidate_cached_bitmap`: it settles again.
            replay::mark_dirty(&inner);
            assert!(!state.is_unfit(10_000, ID, note));
            settle_unfit(&mut state, 10_000, ID);
            assert!(state.is_unfit(10_002, ID, note));

            // With it, too.
            state.reset_settle();
            assert!(!state.is_unfit(10_002, ID, note));

            // Another linear transform may make it fit, and so may going back.
            settle_unfit(&mut state, 10_002, ID);
            assert!(!state.is_unfit(10_004, ROTATED, note));
            assert!(!state.record_eligible(10_004, ROTATED, AUTO_BLEND_THRESHOLD));
            assert!(!state.is_unfit(10_004, ID, note));
        }
        replay::force_lean_tracking(Some(true));
        gc_arena::arena::rootless_mutate(|mc| scenario(mc));
        replay::force_lean_tracking(None);
    }

    /// Without lean render's marks nothing tells that it changed.
    #[test]
    fn without_marks_an_unfit_container_is_left_alone_for_a_while() {
        replay::force_lean_tracking(Some(false));
        let note = replay::Note::default();
        let mut state = AutoBlendState::default();
        settle_unfit(&mut state, 1, ID);
        assert!(state.is_unfit(1 + AUTO_BLEND_UNFIT_FRAMES, ID, &note));
        assert!(!state.is_unfit(2 + AUTO_BLEND_UNFIT_FRAMES, ID, &note));
        settle_unfit(&mut state, 2 + AUTO_BLEND_UNFIT_FRAMES, ID);
        replay::force_lean_tracking(None);
    }

    #[test]
    fn auto_blend_sizes() {
        let bounds = |width: f64, height: f64| Rectangle {
            x_min: Twips::from_pixels(-5.0),
            x_max: Twips::from_pixels(width - 5.0),
            y_min: Twips::from_pixels(7.0),
            y_max: Twips::from_pixels(height + 7.0),
        };
        assert!(auto_blend_size_fits(&bounds(1.0, 1.0)));
        assert!(auto_blend_size_fits(&bounds(AUTO_BLEND_MAX_DIM, 300.0)));
        assert!(!auto_blend_size_fits(&bounds(
            AUTO_BLEND_MAX_DIM + 1.0,
            300.0
        )));
        assert!(!auto_blend_size_fits(&bounds(
            300.0,
            AUTO_BLEND_MAX_DIM + 1.0
        )));
        assert!(!auto_blend_size_fits(&bounds(0.0, 300.0)));
        assert!(!auto_blend_size_fits(&Rectangle::default()));
    }

    #[test]
    fn rolls_up_complex_blends_across_layer_and_normal_children() {
        let make_child = |mode: swf::BlendMode| {
            let mut sub = CommandList::new();
            sub.commands.push(base_rect());
            sub.commands.push(blend_cmd(swf::BlendMode::Overlay));
            sub.commands.push(blend_cmd(swf::BlendMode::HardLight));
            Command::Blend(sub, RenderBlendMode::Builtin(mode))
        };

        let two_layers = vec![
            make_child(swf::BlendMode::Layer),
            make_child(swf::BlendMode::Layer),
        ];
        assert_eq!(analyze_auto_blend_commands(&two_layers), (4, true));

        let layer_and_normal = vec![
            make_child(swf::BlendMode::Layer),
            make_child(swf::BlendMode::Normal),
        ];
        assert_eq!(analyze_auto_blend_commands(&layer_and_normal), (4, true));

        let mut base_layer = CommandList::new();
        base_layer.commands.push(base_rect());
        let layer_then_top_level = vec![
            Command::Blend(base_layer, RenderBlendMode::Builtin(swf::BlendMode::Layer)),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
        ];
        assert_eq!(
            analyze_auto_blend_commands(&layer_then_top_level),
            (4, true)
        );

        let mut later_base_layer = CommandList::new();
        later_base_layer.commands.push(base_rect());
        let unbacked_before_layer = vec![
            blend_cmd(swf::BlendMode::Overlay),
            Command::Blend(
                later_base_layer,
                RenderBlendMode::Builtin(swf::BlendMode::Layer),
            ),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
        ];
        assert_eq!(
            analyze_auto_blend_commands(&unbacked_before_layer),
            (0, false)
        );
    }

    #[test]
    fn limb_tier_requires_four_settled_swf_frames() {
        let mut state = AutoBlendState::default();
        let id = [1.0, 0.0, 0.0, 1.0];
        let rot = [0.8, 0.6, -0.6, 0.8];

        // Limb tier (2..4 complex blends) requires 4 distinct settled SWF frames.
        assert!(!state.record_eligible(1, id, AUTO_BLEND_LIMB_THRESHOLD));
        assert!(!state.record_eligible(2, id, AUTO_BLEND_LIMB_THRESHOLD));
        assert!(!state.record_eligible(3, id, AUTO_BLEND_LIMB_THRESHOLD));
        assert!(state.record_eligible(4, id, AUTO_BLEND_LIMB_THRESHOLD));
        assert_eq!(state.settle, 0);

        // Linear matrix change resets settle to 1.
        assert!(!state.record_eligible(10, id, 3));
        assert!(!state.record_eligible(11, id, 3));
        assert!(!state.record_eligible(12, rot, 3));
        assert_eq!(state.settle, 1);
        assert!(!state.record_eligible(13, rot, 3));
        assert!(!state.record_eligible(14, rot, 3));
        assert!(state.record_eligible(15, rot, 3));
        assert_eq!(state.settle, 0);

        // Full threshold (>= 4 complex blends) still settles in 2 SWF frames.
        assert!(!state.record_eligible(20, rot, AUTO_BLEND_THRESHOLD));
        assert!(state.record_eligible(21, rot, AUTO_BLEND_THRESHOLD));
    }

    #[test]
    fn auto_blend_cooldown_backs_off_exponentially_and_resets_after_stability() {
        let mut state = AutoBlendState::default();
        let expected = [
            AUTO_BLEND_COOLDOWN_FRAMES,
            AUTO_BLEND_COOLDOWN_FRAMES << 1,
            AUTO_BLEND_COOLDOWN_FRAMES << 2,
            AUTO_BLEND_COOLDOWN_FRAMES << 3,
            AUTO_BLEND_COOLDOWN_FRAMES << AUTO_BLEND_MAX_BACKOFF_SHIFT,
            AUTO_BLEND_COOLDOWN_FRAMES << AUTO_BLEND_MAX_BACKOFF_SHIFT,
        ];
        for (i, &want) in expected.iter().enumerate() {
            state.enter_cooldown(10 + i as u64);
            assert_eq!(state.cooldown, want, "thrash #{i}");
        }

        // Once an auto_blend cache stays clean for `AUTO_BLEND_STABLE_FRAMES`, backoff resets.
        state.reset_backoff();
        state.enter_cooldown(100);
        assert_eq!(state.cooldown, AUTO_BLEND_COOLDOWN_FRAMES);

        // Exercise `BitmapCache::record_auto_blend_frame`.
        let mut cache = BitmapCache {
            auto_blend: true,
            auto_last_frame: u64::MAX,
            auto_clean_since: u64::MAX,
            ..Default::default()
        };
        // Initial allocation does not count as thrashing.
        assert_eq!(
            cache.record_auto_blend_frame(10, false, true, false),
            (false, false)
        );
        // Same SWF frame (interpolated in-between picture) is ignored.
        assert_eq!(
            cache.record_auto_blend_frame(10, true, true, false),
            (false, false)
        );
        // Deferred shape completion does not increment the thrash streak.
        assert_eq!(
            cache.record_auto_blend_frame(11, true, true, true),
            (false, false)
        );
        assert_eq!(cache.auto_redraw_streak, 0);
        // Three redraws accumulate streak without dropping yet.
        assert_eq!(
            cache.record_auto_blend_frame(12, true, true, false),
            (false, false)
        );
        assert_eq!(
            cache.record_auto_blend_frame(13, true, true, false),
            (false, false)
        );
        assert_eq!(
            cache.record_auto_blend_frame(14, true, true, false),
            (false, false)
        );
        assert_eq!(cache.auto_redraw_streak, 3);
        // After >= `AUTO_BLEND_STABLE_FRAMES` clean frames (even skipped under lean_render),
        // a single redraw resets the old streak and signals backoff reset instead of dropping.
        assert_eq!(
            cache.record_auto_blend_frame(14 + AUTO_BLEND_STABLE_FRAMES, true, true, false),
            (false, true)
        );
        assert_eq!(cache.auto_redraw_streak, 1);
        // Clean walk after `AUTO_BLEND_STABLE_FRAMES` also signals backoff reset.
        assert_eq!(
            cache.record_auto_blend_frame(14 + AUTO_BLEND_STABLE_FRAMES * 2, true, false, false),
            (false, true)
        );
        assert_eq!(cache.auto_redraw_streak, 0);
        // Consecutive redraws reaching `AUTO_BLEND_MAX_REDRAW_STREAK` drop the cache.
        let base = 200;
        assert_eq!(
            cache.record_auto_blend_frame(base, true, true, false),
            (false, true)
        );
        assert_eq!(
            cache.record_auto_blend_frame(base + 1, true, true, false),
            (false, false)
        );
        assert_eq!(
            cache.record_auto_blend_frame(base + 2, true, true, false),
            (false, false)
        );
        assert_eq!(
            cache.record_auto_blend_frame(base + 3, true, true, false),
            (true, false)
        );
    }

    #[test]
    fn rejects_non_normal_backdrop_blend_before_base_draw() {
        let cmds = vec![
            blend_cmd(swf::BlendMode::Multiply),
            base_rect(),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
            blend_cmd(swf::BlendMode::Overlay),
        ];
        assert_eq!(analyze_auto_blend_commands(&cmds), (0, false));
    }

    #[test]
    fn transparent_cache_skip_respects_alpha_and_blend_mode() {
        let zero_alpha = ColorTransform {
            a_multiply: Fixed8::ZERO,
            a_add: 0,
            ..ColorTransform::IDENTITY
        };
        assert!(is_transparent_cache_skippable(
            ExtendedBlendMode::Normal,
            &zero_alpha
        ));
        assert!(is_transparent_cache_skippable(
            ExtendedBlendMode::Add,
            &zero_alpha
        ));
        assert!(is_transparent_cache_skippable(
            ExtendedBlendMode::Multiply,
            &zero_alpha
        ));
        assert!(!is_transparent_cache_skippable(
            ExtendedBlendMode::Alpha,
            &zero_alpha
        ));
        assert!(!is_transparent_cache_skippable(
            ExtendedBlendMode::Erase,
            &zero_alpha
        ));
        assert!(!is_transparent_cache_skippable(
            ExtendedBlendMode::Shader,
            &zero_alpha
        ));

        let non_zero_add = ColorTransform {
            a_multiply: Fixed8::ZERO,
            a_add: 1,
            ..ColorTransform::IDENTITY
        };
        assert!(!is_transparent_cache_skippable(
            ExtendedBlendMode::Normal,
            &non_zero_add
        ));
        assert!(!is_transparent_cache_skippable(
            ExtendedBlendMode::Normal,
            &ColorTransform::IDENTITY
        ));
    }

    #[test]
    fn render_filter_dest_rect_tightens_oversized_blur_and_preserves_small_ones() {
        let src = Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels_i32(150),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels_i32(150),
        };
        // Scaled Retina Blur(142, 142, q=3) -> blur=283: clamped kernel reach is 3 * 127 + 8 = 389 px
        // instead of PASS_SCALES[2] * 283 = 764 px per side.
        let mut big_blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(142.0),
            blur_y: swf::Fixed16::from_f32(142.0),
            flags: swf::BlurFilterFlags::from_passes(3),
        });
        big_blur.scale(2.0, 2.0);
        let tightened = render_filter_dest_rect(&big_blur, src);
        assert_eq!(tightened.x_min, Twips::from_pixels_i32(-389));
        assert_eq!(tightened.x_max, Twips::from_pixels_i32(150 + 389));
        assert_eq!(tightened.y_min, Twips::from_pixels_i32(-389));
        assert_eq!(tightened.y_max, Twips::from_pixels_i32(150 + 389));

        // Small blurs stay identical to upstream calculate_dest_rect.
        let small_blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(4.0),
            blur_y: swf::Fixed16::from_f32(4.0),
            flags: swf::BlurFilterFlags::from_passes(1),
        });
        assert_eq!(
            render_filter_dest_rect(&small_blur, src),
            small_blur.calculate_dest_rect(src)
        );

        // 1D blur avoids expanding the inactive axis.
        let horizontal_blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(100.0),
            blur_y: swf::Fixed16::from_f32(1.0),
            flags: swf::BlurFilterFlags::from_passes(3),
        });
        let h_rect = render_filter_dest_rect(&horizontal_blur, src);
        assert_eq!(h_rect.y_min, src.y_min);
        assert_eq!(h_rect.y_max, src.y_max);
        assert_eq!(h_rect.x_min, Twips::from_pixels_i32(-(3 * 50 + 8)));

        // DropShadow keeps its distance offset along with tightened blur margin.
        let shadow = Filter::DropShadowFilter(swf::DropShadowFilter {
            color: Color::BLACK,
            blur_x: swf::Fixed16::from_f32(255.0),
            blur_y: swf::Fixed16::from_f32(255.0),
            angle: swf::Fixed16::ZERO,
            distance: swf::Fixed16::from_f32(20.0),
            strength: Fixed8::ONE,
            flags: swf::DropShadowFilterFlags::from_passes(3),
        });
        let s_rect = render_filter_dest_rect(&shadow, src);
        assert_eq!(s_rect.x_min, Twips::from_pixels_i32(-389));
        assert_eq!(s_rect.x_max, Twips::from_pixels_i32(150 + 389 + 20));

        // A gradient glow reaches as far as a shadow.
        let glow = Filter::GradientGlowFilter(swf::GradientFilter {
            colors: Vec::new(),
            blur_x: swf::Fixed16::from_f32(400.0),
            blur_y: swf::Fixed16::from_f32(255.0),
            angle: swf::Fixed16::ZERO,
            distance: swf::Fixed16::from_f32(20.0),
            strength: Fixed8::ONE,
            flags: swf::GradientFilterFlags::from_passes(3),
        });
        assert_eq!(render_filter_dest_rect(&glow, src), s_rect);
    }
}

/// A player that isn't drawn lets go of its cached pictures once its last picture is old enough,
/// and keeps what the next one needs to look the same.
#[test]
fn a_hidden_player_lets_go_of_its_cached_pictures() {
    use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl};
    use std::sync::Arc;

    #[derive(Debug)]
    struct Texture;
    impl BitmapHandleImpl for Texture {}

    let player = crate::PlayerBuilder::new()
        .with_movie(crate::aqw_bench::root_movie())
        .build();
    let mut player = player.lock().unwrap();
    let texture = Arc::new(Texture);
    let handle = BitmapHandle(texture.clone());
    player.mutate_with_update_context(|context| {
        let root = context.stage.root_clip().unwrap();
        let root = root.base();
        root.set_bitmap_cached_preference(true);
        let mut cache = root.bitmap_cache_mut();
        let cache = cache.as_mut().unwrap();
        cache.aqw_phase = Some((3, 7));
        cache.install(BitmapInfo {
            width: 20,
            height: 10,
            handle,
        });
    });
    // (The last picture is as old as the player: no second yet.)
    assert_eq!(player.free_while_hidden(5).pictures, 0);
    assert_eq!(Arc::strong_count(&texture), 2);

    player.set_last_picture_age_for_test(10);
    let freed = player.free_while_hidden(5);
    assert_eq!((freed.pictures, freed.picture_bytes), (1, 800));
    assert_eq!(Arc::strong_count(&texture), 1);
    player.mutate_with_update_context(|context| {
        let root = context.stage.root_clip().unwrap();
        let root = root.base();
        let cache = root.bitmap_cache_mut();
        let cache = cache.as_ref().expect("still a cached object");
        assert_eq!(cache.aqw_phase, Some((3, 7)));
        assert!(cache.is_dirty(&Matrix::default(), 20, 10));
    });
}

/// So do those of a button's states, which no container lists, of a mask that is on no list, and
/// what is kept of a list to scroll it.
#[test]
fn a_hidden_player_lets_go_of_pictures_in_buttons_masks_and_lists() {
    use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl, PixelRegion, PixelSnapping};
    use std::sync::Arc;

    #[derive(Debug)]
    struct Texture;
    impl BitmapHandleImpl for Texture {}

    let player = crate::PlayerBuilder::new()
        .with_movie(crate::aqw_bench::root_movie())
        .build();
    let mut player = player.lock().unwrap();
    let texture = Arc::new(Texture);
    let picture = || BitmapInfo {
        width: 20,
        height: 10,
        handle: BitmapHandle(texture.clone()),
    };
    player.mutate_with_update_context(|context| {
        let mc = context.gc();
        let cached = |object: DisplayObject<'_>| {
            let base = object.base();
            base.set_bitmap_cached_preference(true);
            let mut cache = base.bitmap_cache_mut();
            cache.as_mut().unwrap().install(picture());
        };
        let root = context.stage.root_clip().unwrap();
        let button = Avm2Button::empty_button(context);
        // (The same object in two states counts once.)
        let state: DisplayObject<'_> = Graphic::empty(context).into();
        cached(state);
        button.set_state_child(context, swf::ButtonState::UP, Some(state));
        button.set_state_child(context, swf::ButtonState::OVER, Some(state));
        let mask: DisplayObject<'_> = Graphic::empty(context).into();
        cached(mask);
        root.set_masker(mc, Some(mask), true);
        let mut container = root.as_container().unwrap();
        container.insert_at_index(context, button.into(), 0);

        root.base().ensure_extras().window.show_for_test(vec![
            ruffle_render::commands::Command::RenderBitmap {
                bitmap: picture().handle,
                transform: Default::default(),
                smoothing: false,
                pixel_snapping: PixelSnapping::Never,
                region: PixelRegion::for_whole_size(20, 10),
            },
        ]);
    });
    assert_eq!(Arc::strong_count(&texture), 4);
    let census = player.aqw_cache_census();
    assert!(census.contains("on stage 2 ("), "{census}");

    player.set_last_picture_age_for_test(10);
    assert_eq!(player.free_while_hidden(5).pictures, 2);
    assert_eq!(Arc::strong_count(&texture), 1);
}
