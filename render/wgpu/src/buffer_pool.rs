use crate::descriptors::Descriptors;
use crate::globals::Globals;
use fnv::FnvHashMap;
use std::fmt::{Debug, Formatter};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

type PoolInner<T> = Mutex<Vec<T>>;
type Constructor<Type, Description> = Box<dyn Fn(&Descriptors, &Description) -> Type>;

type TextureBuckets<T> = FnvHashMap<TextureKey, TextureBucket<T>>;

// A texture key already specifies size, format, usage and sample count. Every
// available item in the bucket is interchangeable. Keep the factory on the
// caller's stack instead of boxing another copy of the descriptor per key.
#[derive(Debug)]
struct TextureBucket<T> {
    available: Arc<PoolInner<(T, AlwaysCompatible)>>,
    last_used: u64,
    // Snapshot for the current end_frame only. stats() always reads live data.
    idle_bytes: u64,
    #[cfg(feature = "render_debug_labels")]
    label: Option<String>,
}

impl<T> Default for TextureBucket<T> {
    fn default() -> Self {
        Self {
            available: Arc::default(),
            last_used: 0,
            idle_bytes: 0,
            #[cfg(feature = "render_debug_labels")]
            label: {
                use std::sync::atomic::AtomicU32;
                static ID_COUNT: AtomicU32 = AtomicU32::new(0);
                let id = ID_COUNT.fetch_add(1, Ordering::Relaxed);
                create_debug_label!("Pooled texture {}", id)
            },
        }
    }
}

impl<T> TextureBucket<T> {
    fn idle_count(&self) -> usize {
        self.available.lock().map(|items| items.len()).unwrap_or(0)
    }

    fn take(
        &mut self,
        frame: u64,
        create: impl FnOnce(Option<&str>) -> T,
    ) -> PoolEntry<T, AlwaysCompatible> {
        self.last_used = frame;
        let mut items = self.available.lock().expect("Texture pool lock poisoned");
        let (item, description) = if items.is_empty() {
            #[cfg(feature = "render_debug_labels")]
            let label = self.label.as_deref();
            #[cfg(not(feature = "render_debug_labels"))]
            let label = None;
            (create(label), AlwaysCompatible)
        } else {
            // When every cost is equal BufferPool::take selects index zero.
            items.swap_remove(0)
        };
        PoolEntry {
            item: Some(item),
            description,
            pool: Arc::downgrade(&self.available),
        }
    }
}

#[derive(Debug)]
pub struct TexturePool {
    pools: TextureBuckets<(wgpu::Texture, wgpu::TextureView)>,
    globals_cache: FnvHashMap<GlobalsKey, (Arc<Globals>, u64)>,
    frame: u64,
    /// AQW build: perf counters for textures taken / newly created, if counted.
    counters: Option<(usize, usize)>,
    /// AQW build: this pool's entry in `POOL_IDLE` (see `idle_budget`).
    id: u64,
    /// AQW build: rendered blend layers kept between pictures (see `crate::layer_cache`);
    /// shared by a backend's pools, see `share_layer_cache`.
    layer_cache: Arc<Mutex<crate::layer_cache::LayerCache>>,
    /// AQW build: the buffers of `surface::piles`, used again by every picture.
    pub(crate) piles: crate::surface::piles::Buffers,
    /// AQW build: whether the stage's next picture is drawn in piles (see
    /// `surface::pile_choice`), and how many blends of the last one read their backdrop.
    pub(crate) in_piles: bool,
    pub(crate) readers: std::sync::atomic::AtomicUsize,
}

impl Default for TexturePool {
    fn default() -> Self {
        Self {
            pools: Default::default(),
            globals_cache: Default::default(),
            frame: 0,
            counters: None,
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            layer_cache: Default::default(),
            piles: Default::default(),
            in_piles: false,
            readers: Default::default(),
        }
    }
}

impl TexturePool {
    /// AQW build: the layer cache (see `crate::layer_cache`).
    pub fn layer_cache(&self) -> std::sync::MutexGuard<'_, crate::layer_cache::LayerCache> {
        self.layer_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// AQW build: this pool's layers go into `other`'s cache from now on.
    pub fn share_layer_cache(&mut self, other: &TexturePool) {
        self.layer_cache = other.layer_cache.clone();
    }
}

/// AQW build: whether the GPU shares the system's memory, if known yet (see `INTEGRATED`).
pub(crate) fn is_integrated() -> bool {
    INTEGRATED.get().copied().unwrap_or(false)
}

impl Drop for TexturePool {
    fn drop(&mut self) {
        if let Ok(mut idle) = POOL_IDLE.lock() {
            idle.retain(|(id, _)| *id != self.id);
        }
    }
}

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// AQW build: every live pool's idle bytes, so the pools share one budget (see `idle_budget`).
static POOL_IDLE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// AQW build: whether the GPU shares the system's memory (integrated graphics), known from
/// the first texture any pool makes (the adapter isn't at hand when a pool is made). One
/// answer for the process: it used to be per pool, and the budget line said "no" on an
/// Intel laptop because a pool that had made no texture yet asked first.
static INTEGRATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// AQW build: the idle textures all pools together may keep. Each pool had its own 512 MB
/// limit, and a boss fight filled both the layer pool and the cache pool at once: 1 GB of
/// textures nobody was using. On integrated graphics that is 1 GB of the system's RAM (the
/// GPU shares it), so the budget is far smaller there: it was 256 MB; with 64 MB a laptop's
/// Intel UHD 620 kept 47-71 MB of spare textures instead of 107-240 in the same rooms, made
/// textures for 1.3 ms a picture in a boss fight instead of 0.4-0.8, and held the same 30
/// frames a second (the user's laptop, 2026-11-15). `RUFFLE_POOL_IDLE_MB` overrides it (0 =
/// no limit), for comparisons; while the GPU's memory is nearly full, no more than that is
/// kept on any graphics.
fn idle_budget(integrated: bool) -> u64 {
    const DISCRETE_MB: u64 = 512;
    const INTEGRATED_MB: u64 = 64;
    const PRESSURE_MB: u64 = 64;
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    let limit = match OVERRIDE.get_or_init(|| {
        std::env::var("RUFFLE_POOL_IDLE_MB")
            .ok()
            .and_then(|mb| mb.parse().ok())
    }) {
        Some(mb) => *mb,
        None if integrated => INTEGRATED_MB,
        None => DISCRETE_MB,
    };
    LOGGED.get_or_init(|| {
        tracing::info!(
            target: "ruffle_aqw_perf",
            "idle texture budget: {limit} MB shared by the layer and cache pools (integrated graphics: {})",
            if integrated { "yes" } else { "no" }
        );
    });
    let limit = limit << 20;
    if MEMORY_PRESSURE.load(Ordering::Relaxed) {
        let pressure = PRESSURE_MB << 20;
        if limit == 0 {
            pressure
        } else {
            limit.min(pressure)
        }
    } else {
        limit
    }
}

impl TexturePool {
    pub fn new() -> Self {
        Default::default()
    }

    /// AQW build: a pool that counts its texture requests and creations in the perf log.
    pub fn new_counted(take_counter: usize, new_counter: usize) -> Self {
        let mut pool = Self::default();
        pool.counters = Some((take_counter, new_counter));
        pool
    }

    pub fn get_texture(
        &mut self,
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible> {
        let key = TextureKey {
            size,
            usage,
            format,
            sample_count,
        };
        INTEGRATED.get_or_init(|| {
            descriptors.adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu
        });
        // AQW build: on a GPU that's out of memory (2 GB laptop cards in crowded AQW rooms) the
        // new texture is invalid, and using it was a fatal error. Free this pool's idle
        // textures, let the GPU release them, and try once more.
        let (entry, out_of_memory) =
            crate::catch_out_of_memory(&descriptors.device, || self.take_texture(descriptors, key));
        if out_of_memory {
            tracing::warn!(
                target: "ruffle_aqw_perf",
                "GPU out of memory for a {}x{} layer texture; freeing idle textures and retrying",
                size.width,
                size.height
            );
            // Don't let the invalid texture go back into a pool.
            self.pools.clear();
            drop(entry);
            crate::release_gpu_memory(descriptors);
            return self.take_texture(descriptors, key);
        }
        entry
    }

    fn take_texture(
        &mut self,
        descriptors: &Descriptors,
        key: TextureKey,
    ) -> PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible> {
        let TextureKey {
            size,
            usage,
            format,
            sample_count,
        } = key;
        let counters = self.counters;
        if let Some((take, _)) = counters {
            crate::perf_counters::inc(take);
        }
        let bucket = self.pools.entry(key).or_default();
        bucket.take(self.frame, |label| {
            // Count the actual miss under the same lock used for checkout.
            if let Some((_, created)) = counters {
                crate::perf_counters::inc(created);
            }
            let _timer = crate::perf_counters::timers::Scoped::new(
                crate::perf_counters::timers::TEXTURE_CREATE,
            );
            let texture = crate::texture_kind(crate::TextureKind::Transient, || {
                descriptors.device.create_texture(&wgpu::TextureDescriptor {
                    label,
                    size,
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    view_formats: &[format],
                    usage,
                })
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        })
    }

    pub fn get_globals(
        &mut self,
        descriptors: &Descriptors,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Arc<Globals> {
        let key = GlobalsKey {
            viewport_width,
            viewport_height,
        };
        if let Some((globals, last_used)) = self.globals_cache.get_mut(&key) {
            *last_used = self.frame;
            return globals.clone();
        }
        // AQW build: if the GPU is out of memory for the buffer (phones, whose GPU shares the
        // RAM), frees this pool's idle textures, lets the GPU release them and tries once more.
        // One that still failed is used for this frame (it draws nothing) but not cached, so the
        // next frame tries again.
        let create = || {
            crate::catch_out_of_memory(&descriptors.device, || {
                Globals::new(
                    &descriptors.device,
                    &descriptors.bind_layouts.globals,
                    viewport_width,
                    viewport_height,
                )
            })
        };
        let (mut globals, mut out_of_memory) = create();
        if out_of_memory {
            tracing::warn!(
                target: "ruffle_aqw_perf",
                "GPU out of memory for the globals of a {viewport_width}x{viewport_height} target; freeing idle textures and retrying"
            );
            drop(globals);
            self.clear_idle();
            crate::release_gpu_memory(descriptors);
            (globals, out_of_memory) = create();
        }
        let globals = Arc::new(globals);
        if out_of_memory {
            tracing::warn!(
                target: "ruffle_aqw_perf",
                "GPU still out of memory for the globals of a {viewport_width}x{viewport_height} target"
            );
        } else {
            self.globals_cache
                .insert(key, (globals.clone(), self.frame));
        }
        globals
    }

    /// AQW build: frees the textures (and cached globals) of sizes that weren't used in the
    /// last `max_idle_frames` frames. Pools are keyed by exact size, so without this every
    /// distinct filter/blend layer size ever drawn keeps its textures for the whole session
    /// (gigabytes of VRAM after a while in AQW, plus more resources for wgpu to track).
    /// Textures still in use are unaffected: they're dropped instead of returned to the pool.
    /// AQW build, for the perf log: (sizes, idle pooled textures, their approximate bytes).
    pub fn stats(&self) -> (usize, usize, u64) {
        let mut textures = 0;
        let mut bytes = 0;
        for (key, pool) in &self.pools {
            let idle = pool.idle_count();
            textures += idle;
            bytes += idle_bytes(key, idle);
        }
        (self.pools.len(), textures, bytes)
    }

    /// AQW build: frees every idle pooled texture (textures in use are dropped when released).
    pub fn clear_idle(&mut self) {
        self.pools.clear();
    }

    pub fn end_frame(&mut self, max_idle_frames: u64) {
        let oldest = self.frame.saturating_sub(max_idle_frames);
        self.pools.retain(|_, pool| pool.last_used >= oldest);
        self.globals_cache
            .retain(|_, (_, last_used)| *last_used >= oldest);
        self.limit_idle_bytes();
        self.frame += 1;
    }

    /// AQW build: some AQW effects (e.g. boss fights in ultradrakath) draw ~1800 temporary
    /// textures a second, nearly all of different sizes, so ~1 s of idle textures was up to
    /// 5 GB of VRAM that is almost never reused (filling 4 GB cards). Keeps the idle textures
    /// of all pools together within `idle_budget` by freeing this pool's least recently used
    /// sizes first, never the ones the last two frames used, so steady reuse is unaffected.
    fn limit_idle_bytes(&mut self) {
        // Unknown only while no pool has made a texture: nothing is idle yet either.
        let Some(&integrated) = INTEGRATED.get() else {
            return;
        };
        let budget = idle_budget(integrated);
        let mut total = snapshot_idle(&mut self.pools);
        if budget != 0 {
            // What the other pools keep idle comes out of this pool's share.
            let others: u64 = POOL_IDLE
                .lock()
                .map(|idle| {
                    idle.iter()
                        .filter(|(id, _)| *id != self.id)
                        .map(|(_, bytes)| bytes)
                        .sum()
                })
                .unwrap_or(0);
            let allowed = budget.saturating_sub(others);
            if total > allowed {
                total = trim_idle(
                    &mut self.pools,
                    total,
                    allowed,
                    self.frame.saturating_sub(1),
                );
            }
        }
        if let Ok(mut idle) = POOL_IDLE.lock() {
            match idle.iter_mut().find(|(id, _)| *id == self.id) {
                Some(entry) => entry.1 = total,
                None => idle.push((self.id, total)),
            }
        }
    }
}

/// AQW build: set while the GPU's memory is nearly full (see `set_memory_pressure`).
pub(crate) static MEMORY_PRESSURE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

// Take each lock once. Do not recount late returns when building
// the eviction list for this frame.
fn snapshot_idle<T>(pools: &mut TextureBuckets<T>) -> u64 {
    let mut total = 0;
    for (key, pool) in pools {
        pool.idle_bytes = idle_bytes(key, pool.idle_count());
        total += pool.idle_bytes;
    }
    total
}

// Only allocate the list when over budget. Preserve all entries and the
// previous sort order, including ties and checked-out sizes with zero idle bytes.
fn trim_idle<T>(
    pools: &mut TextureBuckets<T>,
    mut total: u64,
    allowed: u64,
    keep_from: u64,
) -> u64 {
    let mut sizes: Vec<_> = pools
        .iter()
        .map(|(key, pool)| (pool.last_used, *key, pool.idle_bytes))
        .collect();
    sizes.sort_unstable_by_key(|(last_used, _, _)| *last_used);
    for (last_used, key, bytes) in sizes {
        if total <= allowed || last_used >= keep_from {
            break;
        }
        if bytes > 0 {
            pools.remove(&key);
            total -= bytes;
        }
    }
    total
}

/// Approximate bytes of a pool's idle textures.
fn idle_bytes(key: &TextureKey, idle: usize) -> u64 {
    idle as u64
        * key.size.width as u64
        * key.size.height as u64
        * key.format.block_copy_size(None).unwrap_or(4) as u64
        * key.sample_count as u64
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct TextureKey {
    size: wgpu::Extent3d,
    usage: wgpu::TextureUsages,
    format: wgpu::TextureFormat,
    sample_count: u32,
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct GlobalsKey {
    viewport_width: u32,
    viewport_height: u32,
}

pub trait BufferDescription: Clone + Debug {
    type Cost: Ord;

    /// If the potential buffer represented by this description (`self`)
    /// fits another existing buffer and its description (`other`),
    /// return the cost to use that buffer instead of making a new one.
    ///
    /// Cost is an arbitrary unit, but lower is better.
    /// None means that the other buffer cannot be used in place of this one.
    fn cost_to_use(&self, other: &Self) -> Option<Self::Cost>;
}

#[derive(Clone, Debug)]
pub struct AlwaysCompatible;

impl BufferDescription for AlwaysCompatible {
    type Cost = ();

    fn cost_to_use(&self, _other: &Self) -> Option<()> {
        Some(())
    }
}

pub struct BufferPool<Type, Description: BufferDescription> {
    available: Arc<PoolInner<(Type, Description)>>,
    constructor: Constructor<Type, Description>,
}

impl<Type, Description: BufferDescription> Debug for BufferPool<Type, Description> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPool").finish()
    }
}

impl<Type, Description: BufferDescription> BufferPool<Type, Description> {
    pub fn new(constructor: Constructor<Type, Description>) -> Self {
        Self {
            available: Arc::new(Mutex::new(vec![])),
            constructor,
        }
    }

    pub fn take(
        &self,
        descriptors: &Descriptors,
        description: Description,
    ) -> PoolEntry<Type, Description> {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let mut best: Option<(Description::Cost, usize)> = None;
        for i in 0..guard.len() {
            if let Some(cost) = description.cost_to_use(&guard[i].1) {
                if let Some(best) = &mut best {
                    if best.0 > cost {
                        *best = (cost, i);
                    }
                } else if best.is_none() {
                    best = Some((cost, i));
                }
            }
        }

        let (item, used_description) = if let Some((_, best)) = best {
            guard.swap_remove(best)
        } else {
            let item = (self.constructor)(descriptors, &description);
            (item, description)
        };
        PoolEntry {
            item: Some(item),
            description: used_description,
            pool: Arc::downgrade(&self.available),
        }
    }
}

pub struct PoolEntry<Type, Description: BufferDescription> {
    item: Option<Type>,
    description: Description,
    pool: Weak<PoolInner<(Type, Description)>>,
}

impl<Type, Description: BufferDescription> Debug for PoolEntry<Type, Description>
where
    Type: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PoolEntry").field(&self.item).finish()
    }
}

impl<Type, Description: BufferDescription> PoolEntry<Type, Description> {
    /// AQW build: it won't go back to its pool: for what stays in use for long and is of a size
    /// that nothing else is likely to want.
    pub fn keep_out_of_pool(&mut self) {
        self.pool = Weak::new();
    }
}

impl<Type, Description: BufferDescription> Drop for PoolEntry<Type, Description> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take()
            && let Some(pool) = self.pool.upgrade()
        {
            pool.lock()
                .expect("Should not be able to lock recursively")
                .push((item, self.description.clone()))
        }
    }
}

impl<Type, Description: BufferDescription> Deref for PoolEntry<Type, Description> {
    type Target = Type;

    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("Item should exist until dropped")
    }
}

#[cfg(test)]
mod texture_bucket_tests {
    use super::*;

    #[cfg(not(feature = "render_debug_labels"))]
    #[test]
    fn snapshot_fits_inside_the_previous_texture_pool_record() {
        type Previous = (BufferPool<(), AlwaysCompatible>, u64);
        assert!(std::mem::size_of::<TextureBucket<()>>() <= std::mem::size_of::<Previous>());
    }

    #[test]
    fn repeated_bursts_reuse_the_same_items_in_the_same_order() {
        let mut bucket = TextureBucket::default();
        let first = bucket.take(0, |_| 1);
        let second = bucket.take(0, |_| 2);
        let third = bucket.take(0, |_| 3);
        assert_eq!(bucket.idle_count(), 0);
        drop(first);
        drop(second);
        drop(third);

        for frame in 1..=20 {
            let a = bucket.take(frame, |_| panic!("unexpected creation"));
            let b = bucket.take(frame, |_| panic!("unexpected creation"));
            let c = bucket.take(frame, |_| panic!("unexpected creation"));
            assert_eq!((*a, *b, *c), (1, 3, 2));
            assert_eq!(bucket.last_used, frame);
            drop(a);
            drop(c);
            drop(b);
            assert_eq!(bucket.idle_count(), 3);
        }

        let pending = bucket.take(21, |_| panic!("unexpected creation"));
        drop(bucket);
        assert!(pending.pool.upgrade().is_none());
        assert_eq!(*pending, 1);
    }

    #[test]
    fn idle_snapshot_preserves_budget_recent_sizes_and_late_returns() {
        let key = |width| TextureKey {
            size: wgpu::Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            format: wgpu::TextureFormat::Rgba8Unorm,
            sample_count: 1,
        };
        let mut pools = TextureBuckets::default();
        for frame in 1..=4 {
            drop(
                pools
                    .entry(key(frame as u32))
                    .or_default()
                    .take(frame, |_| ()),
            );
        }
        let busy = pools.entry(key(5)).or_default().take(0, |_| ());
        let total = snapshot_idle(&mut pools);
        assert_eq!(total, 40);
        drop(busy);
        // Return after measurement. The zero-byte snapshot must still win.
        let remaining = trim_idle(&mut pools, total, 36, 3);
        assert_eq!(remaining, 36);
        assert!(!pools.contains_key(&key(1)));
        assert!(pools.contains_key(&key(2)));
        assert!(pools.contains_key(&key(5)));

        // Under pressure the two most recent frames remain protected.
        assert_eq!(trim_idle(&mut pools, remaining, 0, 3), 28);
        assert!(!pools.contains_key(&key(2)));
        assert_eq!(snapshot_idle(&mut pools), 48);
        assert_eq!(trim_idle(&mut pools, 48, 0, 3), 28);
        assert_eq!(pools.len(), 2);
        for width in [3, 4] {
            let pool = pools.get_mut(&key(width)).unwrap();
            drop(pool.take(5, |_| panic!("evicted hot size")));
        }
    }
}
