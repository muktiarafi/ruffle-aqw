//! AQW build: batched cacheAsBitmap redraws with filters.
//!
//! Every animated object with a glow/blur/drop shadow (glowing AQW gear, skill effects) is
//! redrawn into its cached texture every frame: drawing its content, then each filter step
//! (blur passes, glow) as separate render passes. Crowds and skill bursts redraw 60-130 such
//! objects per frame, each 5-9 passes. Here objects with the same kind of filter chain are
//! drawn side by side into an atlas page instead (`surface::draw_into_slots`), each filter step
//! runs once per page for all of them (`filters::batch`), and each object's slot is then copied
//! into its own cached texture. The texels are the same as the per-object path: a slot is
//! drawn like the object's own texture (moved by whole pixels, clipped to the slot), and the
//! filter passes clamp their samples to the slot as the sampler clamped them to the texture.
//!
//! Only for: a transparent background, contents without alpha masks/Stage3D whose blends are
//! simple (see `surface::commands::fits_slot`; the sparkles of glowing gear are a shape added to
//! another one, under two glows), and
//! filters that are all blurs, glows, drop shadows or color matrices, or no filters if it is
//! small. Everything else keeps the per-object path (a batch is drawn first when such an object
//! refers to one of its objects). `RUFFLE_NO_CACHE_BATCH` turns this off.

use crate::filters::batch::{MAX_SLOTS, Slot, SlotGlow};
use crate::surface::{LayerRect, fits_slot};
use ruffle_render::backend::BitmapCacheEntry;
use ruffle_render::commands::Command;
use ruffle_render::filters::Filter;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PAGE_WIDTH: u32 = crate::packing::MAX_WIDTH;
pub const PAGE_MAX_HEIGHT: u32 = crate::packing::MAX_HEIGHT;

/// Kinds of filter steps in a chain (pages hold objects with the same chain).
const BLUR: u8 = 0;
const GLOW: u8 = 1;
const SHADOW: u8 = 2;
const COLOR_MATRIX: u8 = 3;

/// The most pixels of an object without filters that is drawn in a page: its pixels are copied
/// once more than when it is drawn by itself, which is only less work than a render pass for a
/// small one.
const MAX_PLAIN_PIXELS: u32 = 128 * 128;

/// `RUFFLE_NO_WIDE_BATCH` keeps objects without filters or with a color matrix out of the pages,
/// for comparisons.
fn wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_WIDE_BATCH").is_none())
}

static ENABLED: AtomicBool = AtomicBool::new(true);

/// AQW build: turns batching on or off at runtime (for A/B comparisons in the same scene).
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    static ENV_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ENABLED.load(Ordering::Relaxed)
        && !*ENV_OFF.get_or_init(|| std::env::var_os("RUFFLE_NO_CACHE_BATCH").is_some())
}

fn key(handle: &ruffle_render::bitmap::BitmapHandle) -> usize {
    Arc::as_ptr(&handle.0) as *const () as usize
}

// Keep ordinary chains inline. Arbitrarily long chains can still spill to the heap.
pub type Signature = smallvec::SmallVec<[u8; 8]>;

/// Objects drawn in pages together: the round they are drawn in, their filter chain, and each
/// object with its size.
pub struct Group {
    round: u32,
    pub signature: Signature,
    pub entries: Vec<(BitmapCacheEntry, (u32, u32))>,
}

/// The filter chain of `entry` if it can be batched (see the module docs).
/// (`sums`: whether running sums make this card's blurs, see `filters::blur_sums`.)
pub fn signature(
    entry: &BitmapCacheEntry,
    width: u32,
    height: u32,
    sums: bool,
) -> Option<Signature> {
    if !enabled()
        || (entry.filters.is_empty() && !(wide() && width * height <= MAX_PLAIN_PIXELS))
        || entry.clear.a != 0
        || width == 0
        || height == 0
        || width > PAGE_WIDTH
        || height > PAGE_MAX_HEIGHT
        || !fits_slot(&entry.commands)
    {
        return None;
    }
    // Turu: leave large-radius blurs unbatched so they use `BlurFilter::apply`'s multi-scale
    // downsample path instead of `batch_blur.wgsl`'s full-res O(N) loop. (Running sums cost the
    // same however wide the blur is.)
    let too_wide = |blur: &swf::BlurFilter| {
        crate::filters::blur::should_downsample(blur, width, height)
            && !(sums && blur.blur_x > swf::Fixed16::ONE && blur.blur_y > swf::Fixed16::ONE)
    };
    entry
        .filters
        .iter()
        .map(|filter| match filter {
            Filter::BlurFilter(f) => (!too_wide(f)).then_some(BLUR),
            Filter::GlowFilter(f) => (!too_wide(&f.inner_blur_filter())).then_some(GLOW),
            Filter::DropShadowFilter(f) => (!too_wide(&f.inner_blur_filter())).then_some(SHADOW),
            Filter::ColorMatrixFilter(_) if wide() => Some(COLOR_MATRIX),
            _ => None,
        })
        .collect()
}

/// Calls `f` with every bitmap the commands draw.
fn each_bitmap(commands: &[Command], f: &mut impl FnMut(usize)) {
    for command in commands {
        match command {
            Command::RenderBitmap { bitmap, .. } | Command::RenderStage3D { bitmap, .. } => {
                f(key(bitmap))
            }
            Command::Blend(list, _) => each_bitmap(&list.commands, f),
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                each_bitmap(&maskee_commands.commands, f);
                each_bitmap(&mask_commands.commands, f);
            }
            _ => {}
        }
    }
}

/// Cached objects waiting to be drawn, grouped by filter chain. An object that draws another
/// one that's waiting (a glowing sword in a glowing hand) is drawn in a later round than it.
#[derive(Default)]
pub struct CacheBatch {
    groups: Vec<Group>,
    /// The first round in which each object's texture may be read, and written again.
    readable: HashMap<usize, u32>,
    writable: HashMap<usize, u32>,
    count: usize,
}

impl CacheBatch {
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn add(&mut self, signature: Signature, entry: BitmapCacheEntry, size: (u32, u32)) {
        let round = self.round(&entry);
        each_bitmap(&entry.commands.commands, &mut |bitmap| {
            let writable = self.writable.entry(bitmap).or_default();
            *writable = (*writable).max(round + 1);
        });
        self.readable.insert(key(&entry.handle), round + 1);
        self.writable.insert(key(&entry.handle), round + 1);
        self.count += 1;
        if let Some(group) = self
            .groups
            .iter_mut()
            .find(|group| group.round == round && group.signature == signature)
        {
            group.entries.push((entry, size));
        } else {
            self.groups.push(Group {
                round,
                signature,
                entries: vec![(entry, size)],
            });
        }
    }

    /// The first round `entry` can be drawn in: after what's waiting and draws into what it
    /// reads, or reads or draws into its own texture.
    fn round(&self, entry: &BitmapCacheEntry) -> u32 {
        if self.count == 0 {
            return 0;
        }
        let mut round = self
            .writable
            .get(&key(&entry.handle))
            .copied()
            .unwrap_or_default();
        each_bitmap(&entry.commands.commands, &mut |bitmap| {
            round = round.max(self.readable.get(&bitmap).copied().unwrap_or_default());
        });
        round
    }

    /// Whether something waiting here has to be drawn before `entry`.
    pub fn holds_up(&self, entry: &BitmapCacheEntry) -> bool {
        self.round(entry) != 0
    }

    /// What's waiting, in the order to draw it in.
    pub fn take(&mut self) -> Vec<Group> {
        self.readable.clear();
        self.writable.clear();
        self.count = 0;
        let mut groups = std::mem::take(&mut self.groups);
        groups.sort_by_key(|group| group.round);
        groups
    }
}

/// Packs the next objects (from the start of `sizes`) into a page (see `crate::packing`).
/// Returns the page size and the slots (one per packed object, in order).
pub fn pack(sizes: &[(u32, u32)]) -> ((u32, u32), Vec<Slot>) {
    let (_, (width, height), positions) = crate::packing::pack(sizes, MAX_SLOTS);
    // (Each filter needs three or four textures of this size: see `common_size`.)
    let page = crate::packing::common_size(width, height);
    let slots = positions
        .into_iter()
        .zip(sizes)
        .map(|((x, y), &(width, height))| Slot {
            x,
            y,
            width,
            height,
        })
        .collect();
    (page, slots)
}

pub fn layer_rect(slot: &Slot) -> LayerRect {
    LayerRect {
        x: slot.x,
        y: slot.y,
        width: slot.width,
        height: slot.height,
    }
}

/// The glow step arguments of filter `filter` (a glow or drop shadow) of one slot.
pub fn glow_step(filter: &Filter) -> (swf::GlowFilter, (f32, f32)) {
    match filter {
        Filter::GlowFilter(glow) => (glow.clone(), (0.0, 0.0)),
        Filter::DropShadowFilter(shadow) => {
            // As `DropShadowFilter::apply`.
            let distance = shadow.distance.to_f32();
            let angle = shadow.angle.to_f32();
            let x = angle.cos() * distance;
            let y = angle.sin() * distance;
            (shadow.inner_glow_filter(), (-x, -y))
        }
        _ => unreachable!("only glows and drop shadows have a glow step"),
    }
}

pub fn is_blur_step(kind: u8) -> bool {
    kind == BLUR
}

pub fn is_color_matrix_step(kind: u8) -> bool {
    kind == COLOR_MATRIX
}

pub fn slot_glows<'a>(
    slots: &'a [Slot],
    glows: &'a [(swf::GlowFilter, (f32, f32))],
) -> impl ExactSizeIterator<Item = SlotGlow<'a>> + 'a {
    slots
        .iter()
        .zip(glows)
        .map(|(slot, (filter, blur_offset))| SlotGlow {
            slot: *slot,
            filter,
            blur_offset: *blur_offset,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl, PixelRegion, PixelSnapping};
    use ruffle_render::commands::{CommandList, RenderBlendMode};
    use ruffle_render::transform::Transform;

    #[derive(Debug)]
    struct Handle;
    impl BitmapHandleImpl for Handle {}

    fn handle() -> BitmapHandle {
        BitmapHandle(Arc::new(Handle))
    }

    /// An object with the texture `handle` that draws `reads`, the last one in a blend.
    fn entry(handle: &BitmapHandle, reads: &[&BitmapHandle]) -> BitmapCacheEntry {
        let mut commands = CommandList::new();
        for (n, read) in reads.iter().enumerate() {
            let command = Command::RenderBitmap {
                bitmap: (*read).clone(),
                transform: Transform::default(),
                smoothing: false,
                pixel_snapping: PixelSnapping::Never,
                region: PixelRegion::for_whole_size(1, 1),
            };
            if n + 1 == reads.len() {
                let mut layer = CommandList::new();
                layer.commands.push(command);
                commands.commands.push(Command::Blend(
                    layer,
                    RenderBlendMode::Builtin(swf::BlendMode::Add),
                ));
            } else {
                commands.commands.push(command);
            }
        }
        BitmapCacheEntry {
            handle: handle.clone(),
            commands,
            clear: swf::Color::TRANSPARENT,
            filters: Vec::new(),
            fresh: false,
            ancestors: Vec::new(),
        }
    }

    fn chain(kind: u8) -> Signature {
        std::iter::once(kind).collect()
    }

    #[test]
    fn what_an_object_draws_is_drawn_in_a_round_before_it() {
        let [sword, hand, ring, player] = std::array::from_fn(|_| handle());
        let mut batch = CacheBatch::default();
        batch.add(chain(GLOW), entry(&sword, &[]), (1, 1));
        batch.add(chain(GLOW), entry(&hand, &[&ring, &sword]), (1, 1));
        batch.add(chain(GLOW), entry(&ring, &[]), (1, 1));
        batch.add(chain(BLUR), entry(&player, &[&hand, &ring]), (1, 1));
        assert!(batch.holds_up(&entry(&handle(), &[&ring])));
        assert!(!batch.holds_up(&entry(&handle(), &[])));
        let order: Vec<Vec<usize>> = batch
            .take()
            .iter()
            .map(|group| {
                group
                    .entries
                    .iter()
                    .map(|(entry, _)| key(&entry.handle))
                    .collect()
            })
            .collect();
        // The hand drew the ring as it was before: the ring changes after it. The player draws
        // the new one.
        assert_eq!(
            order,
            [
                vec![key(&sword)],
                vec![key(&hand)],
                vec![key(&ring)],
                vec![key(&player)]
            ]
        );
        assert!(batch.is_empty() && !batch.holds_up(&entry(&player, &[&hand])));
    }

    #[test]
    fn an_object_drawn_twice_keeps_the_order_of_its_pictures() {
        let [cape, player] = std::array::from_fn(|_| handle());
        let mut batch = CacheBatch::default();
        batch.add(chain(GLOW), entry(&cape, &[]), (1, 1));
        batch.add(chain(GLOW), entry(&player, &[&cape]), (1, 1));
        assert!(batch.holds_up(&entry(&cape, &[])));
        batch.add(chain(GLOW), entry(&cape, &[]), (2, 2));
        let rounds: Vec<_> = batch
            .take()
            .iter()
            .map(|group| (group.round, group.entries[0].1))
            .collect();
        assert_eq!(rounds, [(0, (1, 1)), (1, (1, 1)), (2, (2, 2))]);
    }

    #[test]
    fn signature_defers_large_blurs_to_multiscale_path() {
        let filtered = |filter| {
            let mut entry = entry(&handle(), &[]);
            entry.filters = vec![filter];
            entry
        };
        let large_blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(142.0),
            blur_y: swf::Fixed16::from_f32(142.0),
            flags: swf::BlurFilterFlags::from_passes(3),
        });
        let entry = filtered(large_blur);
        assert_eq!(signature(&entry, 512, 512, false), None);
        // Running sums don't mind a wide blur.
        assert!(signature(&entry, 512, 512, true).is_some());

        let large_glow = Filter::GlowFilter(swf::GlowFilter {
            color: swf::Color::WHITE,
            blur_x: swf::Fixed16::from_f32(64.0),
            blur_y: swf::Fixed16::from_f32(64.0),
            strength: swf::Fixed8::ONE,
            flags: swf::GlowFilterFlags::from_passes(2),
        });
        assert_eq!(signature(&filtered(large_glow), 512, 512, false), None);
    }
}
