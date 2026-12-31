use ruffle_render::backend::{NO_STRETCH, ShapeHandle, Stretch};
use ruffle_render::tessellator::{EdgeMode, edge_mode};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

/// The scale ratio threshold beyond which a graphic or a drawing will be retessellated.
const RETESSELLATION_SCALE_THRESHOLD: f32 = 2.0;

/// The maximum number of retessellated shapes to cache per original shape.
const RETESSELLATION_CACHE_SIZE: usize = 12;

/// AQW build: how many a shape keeps once its stretch isn't looked at any more (see
/// `find_near_and_touch`): it has a great many copies, of all sizes. (One of a cape's shapes
/// needed 13: with room for 12 the one needed next was always the one just pushed out.)
const MANY_COPIES_CACHE_SIZE: usize = 24;

/// AQW build: this many misses for the stretch alone in one second are a shape with far more
/// copies than its cache has room for, all squashed differently (see `find_near_and_touch`).
const STRETCH_MISSES_A_SECOND: u16 = 256;

/// AQW build: how many tessellations a shape keeps: Ruffle's 4, or with Flash-style edges 12,
/// as each copy of a shape drawn squashed differently (a tree made of one branch, rotated and
/// stretched 10 ways) needs its own.
fn capacity() -> usize {
    if ruffle_render::tessellator::edge_aa() {
        RETESSELLATION_CACHE_SIZE
    } else {
        4
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TessellationCache {
    /// AQW build: what each entry was made for (scale and stretch), next to each other: every
    /// lookup compares them all, thousands of times a picture. In no order: `Entry::turn`
    /// tells which was used last. (Moving an entry to the end each time it was drawn cost more
    /// than finding it.)
    measures: Vec<Measure>,
    entries: Vec<Entry>,
    /// The turn of the entry used last.
    turn: u64,
    /// AQW build: the edge mode the entries were tessellated for (see `MadeFor`).
    mode: EdgeMode,
    /// AQW build: in how many different seconds a tessellation was missing only for the
    /// shape's stretch, and the last one (see `find_near_and_touch`).
    stretch_misses: u8,
    stretch_miss_at: u32,
    /// How many there were in that last second.
    stretch_misses_then: u16,
    /// AQW build: which cache this is (see `made_alike`).
    id: u32,
    /// Turu: the entries of the edge mode before `mode` (see `check_mode`).
    parked: Option<Box<Parked>>,
}

/// Turu: a tessellation cache's entries for another edge mode than the current one.
#[derive(Clone, Debug)]
struct Parked {
    mode: EdgeMode,
    /// (As in `TessellationCache`.)
    measures: Vec<Measure>,
    entries: Vec<Entry>,
}

impl Parked {
    fn evict_older_than(&mut self, cutoff: u32) -> usize {
        let before = self.entries.len();
        for index in (0..before).rev() {
            if self.entries[index].drawn < cutoff {
                self.remove(index);
            }
        }
        before - self.entries.len()
    }

    fn remove(&mut self, index: usize) {
        self.entries.swap_remove(index);
        self.measures.swap_remove(index);
    }

    fn replace(&mut self, old: &ShapeHandle, new: Option<ShapeHandle>) {
        let Some(index) = position(&self.entries, old) else {
            return;
        };
        match new {
            Some(new) => {
                if made_for::on() {
                    made_for::pass_on(old, &new);
                }
                self.entries[index].handle = new;
            }
            None => self.remove(index),
        }
    }
}

/// Where the entry holding `handle` (compared by identity) is.
fn position(entries: &[Entry], handle: &ShapeHandle) -> Option<usize> {
    entries
        .iter()
        .position(|entry| std::sync::Arc::ptr_eq(&entry.handle.0, &handle.0))
}

#[derive(Clone, Debug)]
struct Entry {
    handle: ShapeHandle,
    /// AQW build: when it was last drawn (see `clock`).
    drawn: u32,
    /// Higher than that of every entry used before it.
    turn: u64,
}

/// AQW build, for the checks only (`RUFFLE_LEAN_RENDER_VERIFY`, and `self_check`'s): which cache (a
/// shape's, a drawing's) each tessellation was made for.
///
/// The check draws a branch twice in one picture and compares the tessellations. Both times
/// each shape's is looked up, and the second lookup can find another one than the first where
/// the cache changed in between: a shape drawn at more sizes than its cache holds finds none
/// of them again (each lookup makes one and pushes another out, until `find_near_and_touch`
/// gives up on its stretch, from that lookup on, in the middle of a picture); a copy drawn
/// later in the picture at another size has one made that is closer to the first copy's size
/// than the one that was drawn with. A walk alone meets the same from one picture to the next.
/// So two tessellations of one cache are alike: the same shape, at a size its cache took for
/// near enough. (A tessellation of another shape, or of a drawing as it was before it changed,
/// is of another cache.)
mod made_for {
    use ruffle_render::backend::{ShapeHandle, ShapeHandleImpl};
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::sync::{Arc, Weak};

    type Made = (Weak<dyn ShapeHandleImpl>, u32);

    // Turu: stored inside `super::TLS` to share one pthread_key_t on Android.
    pub(super) struct Tls {
        /// By the tessellation's address. (The weak pointer keeps the address from being
        /// given to another one while its entry is here.)
        made: RefCell<HashMap<usize, Made>>,
        next_prune: Cell<usize>,
    }

    impl Default for Tls {
        fn default() -> Self {
            Self {
                made: RefCell::new(HashMap::new()),
                next_prune: Cell::new(4096),
            }
        }
    }

    fn address(handle: &ShapeHandle) -> usize {
        Arc::as_ptr(&handle.0) as *const () as usize
    }

    pub(super) fn on() -> bool {
        crate::display_object::replay::lean_verify() || crate::display_object::self_check::any()
    }

    pub(super) fn note(handle: &ShapeHandle, cache: u32) {
        super::TLS.with(|tls| {
            let mut made = tls.made_for.made.borrow_mut();
            if made.len() >= tls.made_for.next_prune.get() {
                made.retain(|_, entry| entry.0.strong_count() > 0);
                tls.made_for.next_prune.set((made.len() * 2).max(4096));
            }
            made.insert(address(handle), (Arc::downgrade(&handle.0), cache));
        });
    }

    /// `new` takes `old`'s place in its cache (a tessellation made in the background).
    pub(super) fn pass_on(old: &ShapeHandle, new: &ShapeHandle) {
        super::TLS.with(|tls| {
            let mut made = tls.made_for.made.borrow_mut();
            if let Some(cache) = made.get(&address(old)).map(|made| made.1) {
                made.insert(address(new), (Arc::downgrade(&new.0), cache));
            }
        });
    }

    /// The cache `handle` was made for, if known (for the checks' reports).
    pub(super) fn cache_of(handle: &ShapeHandle) -> Option<u32> {
        super::TLS.with(|tls| {
            tls.made_for
                .made
                .borrow()
                .get(&address(handle))
                .map(|made| made.1)
        })
    }

    pub(super) fn alike(a: &ShapeHandle, b: &ShapeHandle) -> bool {
        super::TLS.with(|tls| {
            let made = tls.made_for.made.borrow();
            match (made.get(&address(a)), made.get(&address(b))) {
                (Some(a), Some(b)) => a.1 == b.1,
                _ => false,
            }
        })
    }
}

/// AQW build: whether two tessellations are the same one, or (known to lean render's check
/// only) were made for the same cache, i.e. from the same shape.
pub(crate) fn made_alike(a: &ShapeHandle, b: &ShapeHandle) -> bool {
    std::sync::Arc::ptr_eq(&a.0, &b.0) || made_for::alike(a, b)
}

/// AQW build, for the checks' reports: which cache a tessellation was made for (`None`: not
/// known), and whether it stands in for one still being made.
pub(crate) fn describe_tessellation(handle: &ShapeHandle) -> String {
    format!(
        "{}{}",
        made_for::cache_of(handle)
            .map_or_else(|| "cache unknown".to_string(), |id| format!("cache {id}")),
        if crate::display_object::graphic::deferred_shapes::is_placeholder(handle) {
            ", a stand-in"
        } else {
            ""
        }
    )
}

/// AQW build: what a tessellation was made for. With Flash-style edges, a shape is tessellated
/// for the size it's drawn at and the quality's edge mode (its soft edges are part of it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MadeFor {
    measure: Measure,
    mode: EdgeMode,
}

impl MadeFor {
    pub(crate) fn now(measure: Measure) -> Self {
        Self {
            measure,
            mode: edge_mode(),
        }
    }

    /// Whether it can be drawn at `measure` now.
    pub(crate) fn fits(&self, measure: Measure) -> bool {
        self.mode == edge_mode() && measure.near(&self.measure)
    }

    /// How far `measure`'s scale is from the one it was made for (0: the same).
    pub(crate) fn deviation(&self, measure: Measure) -> f32 {
        (measure.scale / self.measure.scale - 1.0).abs()
    }
}

/// AQW build: the size a shape is drawn at, to tessellate it for: its scale and, with
/// Flash-style edges, how it's squashed (see `Stretch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measure {
    pub scale: f32,
    pub stretch: Stretch,
}

impl Measure {
    /// For a shape drawn with `matrix`. Ruffle's scale, from |a + c| and |b + d|, is fine for
    /// the flattening tolerance, but Flash-style edges (half a pixel wide at the scale
    /// tessellated at) need the size on screen: then the scale is the area's (exact for any
    /// rotation), and a shape squashed more than 1.3x (floor circles and rugs drawn flat) also
    /// gets its stretch, so its edges are half a pixel wide across the squashed direction too
    /// (a flat floor circle's thin line came out dashed). Less squash than that (characters'
    /// animations) counts as none, so animating it doesn't tessellate again.
    pub(crate) fn of(matrix: &ruffle_render::matrix::Matrix) -> Self {
        let scale_x = f32::abs(matrix.a + matrix.c);
        let scale_y = f32::abs(matrix.b + matrix.d);
        let ruffle = ((scale_x * scale_x + scale_y * scale_y) / 2.0).sqrt();
        if !ruffle_render::tessellator::edge_aa() {
            return Self {
                scale: ruffle,
                stretch: NO_STRETCH,
            };
        }
        let (a, b, c, d) = (matrix.a, matrix.b, matrix.c, matrix.d);
        let det = (a * d - b * c).abs();
        let scale = det.sqrt();
        if scale < ruffle * 0.05 {
            // Squashed nearly flat: nothing to see of its edges.
            return Self {
                scale: ruffle,
                stretch: NO_STRETCH,
            };
        }
        // The squash: the ratio of the largest to the smallest scale in any direction.
        let sum = a * a + b * b + c * c + d * d;
        let spread = (sum * sum - 4.0 * det * det).max(0.0).sqrt();
        let squash = ((sum + spread) / (sum - spread).max(f32::EPSILON)).sqrt();
        let detail = ruffle / scale;
        let stretch = if squash > 1.3 {
            [
                (a * a + b * b) / det,
                (a * c + b * d) / det,
                (c * c + d * d) / det,
                detail,
            ]
        } else {
            [1.0, 0.0, 1.0, detail]
        };
        Self { scale, stretch }
    }

    /// AQW build: a detailed shape (`records`) is tessellated for at least `min_size` pixels
    /// across (its larger side, `bounds` in its own coordinates): drawn smaller (an effect
    /// growing from nothing, drawn at 0.01x), it's drawn with that tessellation. Made for its
    /// size, a 1-pixel tessellation of a 3,000-record shape with Flash-style edges (fades half
    /// a pixel wide, wider than the shape) took up to 275 ms and 90,000 vertices, again for
    /// every step it grew by (3.6 ms at full size, 11 ms at 9 px). Simple shapes are cheap at
    /// any size and keep their own tessellation: tiny glowing dots drawn see-through as thinner
    /// than a pixel looked closer to Flash than tessellated bigger.
    ///
    /// The floor was 8 px; it's 32 px now, except on a dedicated graphics card, which keeps
    /// 8 px (see `set_min_size`; `RUFFLE_SHAPE_MIN_PX` sets it, for comparisons). On a laptop
    /// (i7-8565U), three 6,300-record map shapes drawn 9 px across took 73-92 ms EACH on
    /// entering Battleon, and a 6,000-record weapon growing in from 14 to 50 px was
    /// tessellated four times (117, 79, 31 and 22 ms): the cost grows as the size shrinks, and
    /// every step up to the floor is a new size. Made for 32 px, the tiny sizes share one
    /// cheaper tessellation; drawn at 10 px with it, its half-pixel fades are a sixth of a
    /// pixel, i.e. the sprite's edges are a little crisper than Flash's at that size.
    pub(crate) fn at_least_min_size(
        mut self,
        bounds: &swf::Rectangle<swf::Twips>,
        records: usize,
    ) -> Self {
        const DETAILED: usize = 256;
        if records <= DETAILED {
            return self;
        }
        let largest = bounds.width().to_pixels().max(bounds.height().to_pixels()) as f32;
        if largest > 0.0 && largest * self.scale < min_size() {
            self.scale = min_size() / largest;
        }
        self
    }

    /// AQW build: the very same numbers (also where they aren't numbers).
    fn same_bits(&self, other: &Measure) -> bool {
        self.scale.to_bits() == other.scale.to_bits()
            && self.stretch.map(f32::to_bits) == other.stretch.map(f32::to_bits)
    }

    pub(crate) fn near(&self, cached: &Measure) -> bool {
        near_scale(self.scale, cached.scale) && self.near_stretch(cached)
    }

    #[inline]
    fn near_stretch(&self, cached: &Measure) -> bool {
        let [x0, y0, z0, d0] = self.stretch;
        let [x1, y1, z1, d1] = cached.stretch;
        (x0 - x1).abs() + (y0 - y1).abs() + (z0 - z1).abs() < 0.3 && (d0 / d1 - 1.0).abs() < 0.2
    }
}

/// AQW build: the size detailed shapes are tessellated for at least (see `at_least_min_size`):
/// `RUFFLE_SHAPE_MIN_PX` if it's set, else the player's choice (`set_min_size`), else 32 px.
fn min_size() -> f32 {
    static ENV: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        std::env::var("RUFFLE_SHAPE_MIN_PX")
            .ok()
            .and_then(|px| px.parse::<f32>().ok())
            .filter(|px| px.is_finite() && *px >= 1.0)
    })
    .unwrap_or_else(|| f32::from_bits(MIN_SIZE.load(std::sync::atomic::Ordering::Relaxed)))
}

/// AQW build: see `set_min_size` (the f32's bits).
static MIN_SIZE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(32.0f32.to_bits());

/// AQW build: sets the size detailed shapes are tessellated for at least (see
/// `at_least_min_size`), before the first one is. The desktop player keeps the old 8 px on a
/// dedicated graphics card, where tiny detailed sprites then keep Flash's edges, and uses
/// 32 px on anything else (built-in graphics: the stalls were a laptop's). Returns the size in
/// effect (`RUFFLE_SHAPE_MIN_PX` still wins).
pub fn set_min_size(px: f32) -> f32 {
    if px.is_finite() && px >= 1.0 {
        MIN_SIZE.store(px.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }
    min_size()
}

fn scale_threshold() -> f32 {
    if ruffle_render::tessellator::edge_aa() {
        std::f32::consts::SQRT_2
    } else {
        RETESSELLATION_SCALE_THRESHOLD
    }
}

// Turu: single TLS slot to stay within Android Bionic's 128 pthread_key_t limit.
struct TessellationCacheTls {
    /// AQW build: seconds since the player started, as of the last render (see `set_clock`).
    clock: Cell<u32>,
    /// Turu: nothing is drawn: `BitmapData.draw` moves the clock (see `clock_while_hidden`).
    hidden: Cell<bool>,
    /// AQW build: every shared tessellation cache, for `evict_unused`.
    registry: RefCell<Vec<Weak<RefCell<TessellationCache>>>>,
    /// Registry length at which dead entries are next removed (see `new_shared`).
    next_prune: Cell<usize>,
    /// The next cache's number (see `made_alike`).
    next_id: Cell<u32>,
    /// Picture counter for `RUFFLE_TEST_PICTURE_CLOCK`.
    pictures: Cell<u32>,
    made_for: made_for::Tls,
}

impl Default for TessellationCacheTls {
    fn default() -> Self {
        Self {
            clock: Cell::new(0),
            hidden: Cell::new(false),
            registry: RefCell::new(Vec::new()),
            next_prune: Cell::new(4096),
            next_id: Cell::new(0),
            pictures: Cell::new(0),
            made_for: made_for::Tls::default(),
        }
    }
}

thread_local! {
    static TLS: TessellationCacheTls = TessellationCacheTls::default();
}

/// AQW build: whether a tessellation made at `cached` scale can be drawn at `target`. With
/// Flash-style edges its soft edges are half a pixel wide only at the scale it was made at
/// (2x off, they're a pixel or a quarter), so it's kept closer then.
pub(crate) fn near_scale(target: f32, cached: f32) -> bool {
    let threshold = scale_threshold();
    let ratio = f32::abs(target / cached);
    ratio <= threshold && ratio >= 1.0 / threshold
}

/// AQW build: sets the clock shapes are stamped with when drawn (called every render).
/// Testing: with `RUFFLE_TEST_PICTURE_CLOCK` every 15 pictures are a second, however long they
/// took, so that two runs draw the same pictures (what is kept for a stretched shape depends
/// on the second its lookups missed in).
pub(crate) fn set_clock(secs: u32) {
    static BY_PICTURE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let by_picture =
        *BY_PICTURE.get_or_init(|| std::env::var_os("RUFFLE_TEST_PICTURE_CLOCK").is_some());
    TLS.with(|tls| {
        let secs = if by_picture {
            tls.pictures.replace(tls.pictures.get() + 1) / 15
        } else {
            secs
        };
        tls.clock.set(secs);
        tls.hidden.set(false);
    });
}

/// Turu: moves the clock to `now` if the player isn't being drawn (since `evict_while_hidden`,
/// until the next picture). Scripts go on drawing to bitmaps then, and what that uses would count
/// as unused since the last picture: freed by every sweep, and tessellated again.
pub(crate) fn clock_while_hidden(now: impl FnOnce() -> u32) {
    TLS.with(|tls| {
        if tls.hidden.get() {
            tls.clock.set(now());
        }
    });
}

fn clock() -> u32 {
    TLS.with(|tls| tls.clock.get())
}

/// Turu: `evict_unused`'s seconds when memory is short, or the user asked to free it.
const MEMORY_SHORT_SECS: u32 = 30;

/// AQW build: frees the tessellations (GPU geometry) of shapes not drawn in the last
/// `unused_secs` seconds; a shape drawn again later is tessellated again. AQW keeps every
/// gear SWF it ever loaded, so a long session (AFK in a busy town, players coming and going)
/// kept growing ~500 MB of shape geometry an hour, until a 4 GB card ran out (players arriving
/// drawn without their gear). Only used while the GPU's memory is nearly full. Returns how many
/// tessellations were freed.
///
/// Turu: with `MEMORY_SHORT_SECS` or less the shapes' parses go too.
pub fn evict_unused(unused_secs: u32) -> usize {
    evict_unused_at(clock(), unused_secs)
}

/// Turu: `evict_unused` at `now`, for a player that isn't drawn: its clock stands still, so
/// `evict_unused` takes everything in its last picture for just drawn, however long ago that was
/// (see `Player::evict_shapes_while_hidden`).
pub(crate) fn evict_while_hidden(now: u32, unused_secs: u32) -> usize {
    TLS.with(|tls| tls.hidden.set(true));
    evict_unused_at(now, unused_secs)
}

fn evict_unused_at(now: u32, unused_secs: u32) -> usize {
    if unused_secs <= MEMORY_SHORT_SECS {
        crate::display_object::graphic::shared_shapes::drop_all();
    }
    let cutoff = now.saturating_sub(unused_secs);
    TLS.with(|tls| {
        let mut registry = tls.registry.borrow_mut();
        let mut freed = 0;
        registry.retain(|cache| {
            let Some(cache) = cache.upgrade() else {
                return false;
            };
            // A cache in use right now (it can't be, between frames) is just skipped.
            if let Ok(mut cache) = cache.try_borrow_mut() {
                freed += cache.evict_older_than(cutoff);
            }
            true
        });
        freed
    })
}

/// A cache for tessellated shapes at different scales, using a simple LRU eviction policy.
///
/// The cache stores a fixed number of entries, and when it is full, the least recently
/// used entry is evicted to make room for new entries.
///
/// This is used to avoid retessellating shapes at similar scales multiple times, which can be expensive.
impl TessellationCache {
    /// Creates a new, empty tessellation cache.
    pub(crate) fn new() -> Self {
        Self {
            measures: Vec::new(),
            entries: Vec::new(),
            turn: 0,
            mode: edge_mode(),
            stretch_misses: 0,
            stretch_miss_at: u32::MAX,
            stretch_misses_then: 0,
            parked: None,
            id: TLS.with(|tls| {
                let id = tls.next_id.get();
                tls.next_id.set(id.wrapping_add(1));
                id
            }),
        }
    }

    /// AQW build: a new, empty cache to share, registered for `evict_unused`.
    pub(crate) fn new_shared() -> Rc<RefCell<Self>> {
        let cache = Rc::new(RefCell::new(Self::new()));
        TLS.with(|tls| {
            let mut registry = tls.registry.borrow_mut();
            // Dead entries keep their (small) allocation; drop them now and then, so scripts
            // creating many `Shape`s over hours don't pile them up.
            if registry.len() >= tls.next_prune.get() {
                registry.retain(|cache| cache.strong_count() > 0);
                tls.next_prune.set((registry.len() * 2).max(4096));
            }
            registry.push(Rc::downgrade(&cache));
        });
        cache
    }

    /// AQW build: drops the entries when the edge mode has changed (the stage quality, with
    /// Flash-style edges).
    ///
    /// Turu: keeps them aside instead, and takes back those of the new mode if they're the ones
    /// kept aside. AQW's automatic quality switches between Medium and Low every few seconds on
    /// a slow phone (Low makes the game fast enough, so it goes back to Medium), and each switch
    /// tessellated every shape on screen again (about a thousand in Battleon); the shapes not
    /// ready in time were left out of that picture, so the skill bar and the Game Menu
    /// flickered. With two modes' tessellations kept, only the first switch each way costs. (The
    /// kept ones are freed as the others when not drawn for a while: `evict_older_than`.)
    fn check_mode(&mut self) {
        let mode = edge_mode();
        if self.mode != mode {
            let current = Parked {
                mode: self.mode,
                measures: std::mem::take(&mut self.measures),
                entries: std::mem::take(&mut self.entries),
            };
            if let Some(parked) = self.parked.take().filter(|parked| parked.mode == mode) {
                self.measures = parked.measures;
                self.entries = parked.entries;
            }
            self.parked = (!current.entries.is_empty()).then(|| Box::new(current));
            self.mode = mode;
        }
    }

    /// AQW build: drops the entries last drawn before `cutoff`; returns how many.
    fn evict_older_than(&mut self, cutoff: u32) -> usize {
        let before = self.len();
        let mut index = 0;
        while index < self.len() {
            if self.entries[index].drawn >= cutoff {
                index += 1;
            } else {
                self.remove(index);
            }
        }
        let mut evicted = before - self.len();
        // Turu: the other mode's too.
        if let Some(parked) = &mut self.parked {
            evicted += parked.evict_older_than(cutoff);
            if parked.entries.is_empty() {
                self.parked = None;
            }
        }
        evicted
    }

    fn remove(&mut self, index: usize) {
        self.entries.swap_remove(index);
        self.measures.swap_remove(index);
    }

    /// Finds the cached shape handle with the closest scale to the target scale.
    ///
    /// If the closest scale is NOT within the retessellation threshold,
    /// then `None` is returned, indicating that the shape should be retessellated at the target scale.
    ///
    /// AQW build: a shape whose stretch keeps changing (squashed and turning, like a magic
    /// circle spinning on a floor drawn flat) was tessellated again every frame; when it keeps
    /// missing only for the stretch, in 3 different seconds (copies of a shape drawn squashed
    /// differently miss only in the first frame), it's tessellated without one (`target` is
    /// changed to say so; tessellate for it on a miss).
    ///
    /// At once if it misses hundreds of times in one second: a cape made of 2,476 copies of
    /// three shapes had each of them made again some 270 times a picture for its first three
    /// seconds in a room (and no in-between picture could be drawn from a recording).
    pub(crate) fn find_near_and_touch(&mut self, target: &mut Measure) -> Option<ShapeHandle> {
        let unstretched = |target: &mut Measure| {
            target.stretch = [1.0, 0.0, 1.0, target.stretch[3]];
        };
        if self.stretch_misses >= 3 {
            unstretched(target);
        }
        let found = self.find(*target);
        if found.is_none()
            && target.stretch[..3] != NO_STRETCH[..3]
            && self
                .measures
                .iter()
                .any(|cached| near_scale(target.scale, cached.scale))
        {
            let now = clock();
            if self.stretch_miss_at != now {
                self.stretch_miss_at = now;
                self.stretch_misses += 1;
                self.stretch_misses_then = 0;
            }
            self.stretch_misses_then = self.stretch_misses_then.saturating_add(1);
            if self.stretch_misses_then >= STRETCH_MISSES_A_SECOND {
                self.stretch_misses = 3;
            }
            if self.stretch_misses >= 3 {
                unstretched(target);
                return self.find(*target);
            }
        }
        found
    }

    fn find(&mut self, target: Measure) -> Option<ShapeHandle> {
        self.check_mode();
        // The entry with the smallest deviation from the target scale (of two as close, the
        // one used longer ago).
        let turn = |index: usize| self.entries[index].turn;
        let threshold = scale_threshold();
        let mut best_index = None;
        let mut best_deviation = f32::INFINITY;
        for (index, cached) in self.measures.iter().enumerate() {
            // (`Measure::near`, with the ratio it's judged by.)
            let ratio = f32::abs(target.scale / cached.scale);
            if ratio <= threshold && ratio >= 1.0 / threshold && target.near_stretch(cached) {
                let deviation = f32::abs(ratio - 1.0);
                if deviation < best_deviation
                    || deviation == best_deviation
                        && best_index.is_some_and(|best| turn(index) < turn(best))
                {
                    best_deviation = deviation;
                    best_index = Some(index);
                }
            }
        }

        // AQW build, with lean render only (see `replay::lean_render`): a measure that isn't
        // near any, itself included (a shape scaled to nothing, or by something that isn't a
        // number), never found a tessellation: each lookup made a new one and pushed another
        // out, so every picture tessellated the shape again, and its other copies with it
        // once theirs were pushed out. Lean render's check compares a walk's tessellations
        // with those of a second walk of the same picture: such a measure finds the one made
        // for exactly it.
        if best_index.is_none()
            && crate::display_object::replay::lean_tracking()
            && !target.near(&target)
        {
            best_index = (0..self.len())
                .filter(|&index| target.same_bits(&self.measures[index]))
                .min_by_key(|&index| turn(index));
        }

        // If we found a suitable cached entry, it's the most recently used one now.
        best_index.map(|index| self.touch_entry(index))
    }

    /// Inserts a new cached shape handle with the given scale.
    ///
    /// If the cache is full, the least recently used entry will be evicted to make room for the new entry.
    /// We assume that the caller has already checked that the new entry is not too similar to existing entries.
    pub(crate) fn insert(&mut self, measure: Measure, handle: ShapeHandle) {
        self.check_mode();
        if made_for::on() {
            made_for::note(&handle, self.id);
        }
        // If the cache is full, evict the least recently used entry.
        let room = if self.stretch_misses >= 3 {
            MANY_COPIES_CACHE_SIZE.max(capacity())
        } else {
            capacity()
        };
        if self.len() >= room
            && let Some(oldest) = (0..self.len()).min_by_key(|&index| self.entries[index].turn)
        {
            self.remove(oldest);
        }
        self.turn += 1;
        if self.entries.is_empty() {
            // (Most shapes are only ever drawn at one size.)
            self.measures.reserve_exact(1);
            self.entries.reserve_exact(1);
        }
        self.measures.push(measure);
        self.entries.push(Entry {
            handle,
            drawn: clock(),
            turn: self.turn,
        });
    }

    /// AQW build: swaps the entry holding `old` (compared by identity) for `new`, keeping its
    /// scale and position; with `None` the entry is removed. Used to fill in a deferred
    /// tessellation (see `graphic::deferred_shapes`).
    pub(crate) fn replace(&mut self, old: &ShapeHandle, new: Option<ShapeHandle>) {
        let Some(index) = position(&self.entries, old) else {
            // Turu: a tessellation started before the edge mode changed is with the other
            // mode's (`check_mode`).
            if let Some(parked) = &mut self.parked {
                parked.replace(old, new);
            }
            return;
        };
        match new {
            Some(new) => {
                if made_for::on() {
                    made_for::pass_on(old, &new);
                }
                self.entries[index].handle = new;
            }
            None => self.remove(index),
        }
    }

    /// Returns the number of cached entries currently stored in the cache.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Makes the entry at the given index the most recently used one and returns its shape handle.
    fn touch_entry(&mut self, index: usize) -> ShapeHandle {
        self.turn += 1;
        let entry = &mut self.entries[index];
        entry.drawn = clock();
        entry.turn = self.turn;
        entry.handle.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::backend::ShapeHandleImpl;
    use std::sync::Arc;

    #[derive(Debug)]
    struct Tessellation;
    impl ShapeHandleImpl for Tessellation {}

    /// What a tab showed last is freed once it has been hidden for long enough, though the clock
    /// stopped with its last picture.
    #[test]
    fn a_player_that_isnt_drawn_frees_its_last_picture() {
        let cache = TessellationCache::new_shared();
        set_clock(100);
        let measure = Measure {
            scale: 1.0,
            stretch: NO_STRETCH,
        };
        cache
            .borrow_mut()
            .insert(measure, ShapeHandle(Arc::new(Tessellation)));
        assert_eq!(clock(), 100);
        assert_eq!(evict_unused(60), 0);
        clock_while_hidden(|| unreachable!("not hidden yet"));
        assert_eq!(evict_while_hidden(160, 60), 0);
        assert_eq!(evict_while_hidden(161, 60), 1);
        assert_eq!(cache.borrow().len(), 0);

        // What scripts draw to a bitmap meanwhile is used then, not at the last picture.
        clock_while_hidden(|| 170);
        cache
            .borrow_mut()
            .insert(measure, ShapeHandle(Arc::new(Tessellation)));
        assert_eq!(evict_while_hidden(230, 60), 0);
        assert_eq!(evict_while_hidden(231, 60), 1);

        // Drawn again, only pictures move the clock.
        set_clock(240);
        clock_while_hidden(|| unreachable!("shown again"));
    }

    /// A shape scaled to nothing (or by something that isn't a number) never found its
    /// tessellation: every lookup missed, so every picture made a new one. With lean render it
    /// finds the one made for exactly that measure; without, nothing changes.
    #[test]
    fn a_measure_near_nothing_finds_its_own_only_with_lean_render() {
        for lean in [false, true] {
            crate::display_object::replay::force_lean_tracking(Some(lean));
            let mut cache = TessellationCache::new();
            let handle = || ShapeHandle(Arc::new(Tessellation));
            let usual = Measure {
                scale: 1.0,
                stretch: NO_STRETCH,
            };
            let nothing = Measure {
                scale: 0.0,
                stretch: NO_STRETCH,
            };
            let not_a_number = Measure {
                scale: f32::NAN,
                stretch: NO_STRETCH,
            };
            let (for_usual, for_nothing, for_nan) = (handle(), handle(), handle());
            cache.insert(usual, for_usual.clone());
            cache.insert(nothing, for_nothing.clone());
            cache.insert(not_a_number, for_nan.clone());

            let mut found = |mut measure: Measure| cache.find_near_and_touch(&mut measure);
            let is = |found: Option<ShapeHandle>, handle: &ShapeHandle| {
                found.is_some_and(|found| Arc::ptr_eq(&found.0, &handle.0))
            };
            // A usual measure finds the one near it, as ever.
            assert!(is(found(usual), &for_usual));
            let close = Measure {
                scale: 1.2,
                stretch: NO_STRETCH,
            };
            assert!(is(found(close), &for_usual));
            assert_eq!(is(found(nothing), &for_nothing), lean);
            assert_eq!(is(found(not_a_number), &for_nan), lean);
            if !lean {
                assert!(found(nothing).is_none() && found(not_a_number).is_none());
            }
        }
        crate::display_object::replay::force_lean_tracking(None);
    }

    /// The closest entry is found, of two as close the one used longer ago; the least recently
    /// used one makes room; what wasn't drawn lately goes. (As when the entries were kept in
    /// the order they were used in: the same lookups on such a list give the same answers.)
    #[test]
    fn lookups_answer_as_a_list_in_the_order_of_use_did() {
        type Listed = Vec<(Measure, ShapeHandle, u32)>;
        let find = |list: &mut Listed, target: Measure| {
            let mut best: Option<(usize, f32)> = None;
            for (index, (cached, _, _)) in list.iter().enumerate() {
                let deviation = f32::abs(f32::abs(target.scale / cached.scale) - 1.0);
                if target.near(cached) && best.is_none_or(|(_, least)| deviation < least) {
                    best = Some((index, deviation));
                }
            }
            best.map(|(index, _)| {
                let mut entry = list.remove(index);
                entry.2 = clock();
                let handle = entry.1.clone();
                list.push(entry);
                handle
            })
        };
        let mut seed = 7u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        let mut cache = TessellationCache::new();
        let mut list = Listed::new();
        let (mut found, mut made) = (0, 0);
        for step in 0..20_000 {
            set_clock(step / 100);
            let target = Measure {
                // (Few enough sizes that ties happen.)
                scale: 0.25 * 1.1f32.powi(random(30) as i32),
                stretch: [1.0 + random(8) as f32 * 0.25, 0.0, 1.0, 1.0],
            };
            let (a, b) = (cache.find(target), find(&mut list, target));
            assert_eq!(a.is_some(), b.is_some());
            if let (Some(a), Some(b)) = (a, b) {
                assert!(Arc::ptr_eq(&a.0, &b.0));
                found += 1;
            } else {
                let handle = ShapeHandle(Arc::new(Tessellation));
                cache.insert(target, handle.clone());
                if list.len() >= capacity() {
                    list.remove(0);
                }
                list.push((target, handle, clock()));
                made += 1;
            }
            if random(500) == 0 {
                let cutoff = clock().saturating_sub(1);
                let before = list.len();
                list.retain(|entry| entry.2 >= cutoff);
                assert_eq!(cache.evict_older_than(cutoff), before - list.len());
            }
            if random(300) == 0 && !list.is_empty() {
                let (_, handle, _) = list.remove(random(list.len() as u32) as usize);
                cache.replace(&handle, None);
            }
            assert_eq!(cache.len(), list.len());
        }
        assert!(found > 2_000 && made > 200, "{found} found, {made} made");
        set_clock(0);
    }

    /// Copies squashed in more ways than the cache holds make it give up on their stretch at
    /// once; one that only turns slowly, or a few copies, still take three seconds of misses.
    #[test]
    fn far_too_many_stretches_are_given_up_at_once() {
        let handle = || ShapeHandle(Arc::new(Tessellation));
        let squashed = |step: usize| Measure {
            scale: 1.0,
            stretch: [1.4 + step as f32 * 0.4, 0.0, 1.0, 1.0],
        };
        // (The seconds of its misses, and the misses in each.)
        let made = |seconds: u32, copies: usize, pictures: usize| {
            let mut cache = TessellationCache::new();
            let mut made = 0;
            for second in 0..seconds {
                set_clock(100 + second);
                for copy in (0..pictures).flat_map(|_| 0..copies) {
                    let mut target = squashed(copy);
                    if cache.find_near_and_touch(&mut target).is_none() {
                        cache.insert(target, handle());
                        made += 1;
                    }
                }
            }
            set_clock(0);
            (made, cache.stretch_misses)
        };
        // Forty ways, sixty pictures in a second: 2,400 lookups.
        let (many, given_up) = made(1, 40, 60);
        assert!(given_up >= 3 && many < 300, "{many} {given_up}");
        // As many as fit in the cache: each made once, whatever the number of pictures.
        let fit = capacity();
        assert_eq!(made(1, fit, 60), (fit, 1));
        // One more than fits, a few times a second: only in the third second.
        assert_eq!(made(2, fit + 1, 5).1, 2);
        assert_eq!(made(3, fit + 1, 5).1, 3);
    }

    /// What lean render's check takes for the same tessellation: the very one, or one made
    /// for the same cache (from the same shape).
    #[test]
    fn tessellations_of_one_cache_are_alike() {
        let handle = || ShapeHandle(Arc::new(Tessellation));
        let (one, again, elsewhere, unknown) = (handle(), handle(), handle(), handle());
        made_for::note(&one, 7);
        made_for::note(&again, 7);
        made_for::note(&elsewhere, 8);
        assert!(made_alike(&one, &one) && made_alike(&unknown, &unknown));
        assert!(made_alike(&one, &again));
        assert!(!made_alike(&one, &elsewhere));
        assert!(!made_alike(&one, &unknown));
        // One made in the background takes its stand-in's place.
        let made = handle();
        assert!(!made_alike(&made, &one));
        made_for::pass_on(&again, &made);
        assert!(made_alike(&made, &one));
    }
}
