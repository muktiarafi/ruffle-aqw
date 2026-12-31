use crate::buffer_builder::BufferBuilder;
use crate::buffer_pool::{BufferPool, TexturePool};
use crate::context3d::WgpuContext3D;
use crate::dynamic_transforms::DynamicTransforms;
use crate::filters::FilterSource;
use crate::mesh::{GradientCache, GradientKey, Mesh, PendingDraw, SharedGradient};
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::{LayerRef, Surface};
use crate::target::{MaybeOwnedBuffer, TextureTarget};
use crate::target::{RenderTargetFrame, TextureBufferInfo};
use crate::utils::{BufferDimensions, run_copy_pipeline};
use crate::{
    Descriptors, Error, QueueSyncHandle, RenderTarget, SwapChainTarget, Texture, as_texture,
    format_list, get_backend_names,
};
use image::imageops::FilterType;
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
};
use ruffle_render::backend::{NO_STRETCH, RenderBackend, ShapeHandle, Stretch, ViewportDimensions};
use ruffle_render::bitmap::{
    Bitmap, BitmapFormat, BitmapHandle, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle,
};
use ruffle_render::commands::CommandList;
use ruffle_render::error::Error as BitmapError;
use ruffle_render::filters::Filter;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::DistilledShape;
use ruffle_render::tessellator::ShapeTessellator;
use std::any::Any;
use std::borrow::Cow;
use std::cell::Cell;
use std::num::NonZeroU32;
use std::sync::Arc;
use swf::Color;
use tracing::instrument;
use wgpu::SubmissionIndex;
use wgpu_profiler::{GpuProfiler, GpuProfilerSettings};

/// Creates a wgpu instance with Ruffle's required configuration.
///
/// This disables indirect call validation because wgpu's validation runs a compute
/// shader that uses `array<u32>`, which requires the `DYNAMIC_ARRAY_SIZE` feature.
/// However, wgpu runs this shader without first checking if the device supports
/// that feature, causing device creation to fail on GPUs that lack it.
/// Since Ruffle doesn't use indirect draws, disabling this validation has no
/// functional impact.
///
/// See <https://github.com/gfx-rs/wgpu/issues/8799>
pub fn create_wgpu_instance(
    backends: wgpu::Backends,
    backend_options: wgpu::BackendOptions,
    display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
) -> wgpu::Instance {
    let descriptor = match display {
        Some(display) => wgpu::InstanceDescriptor::new_with_display_handle(display),
        None => wgpu::InstanceDescriptor::new_without_display_handle(),
    };
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        // AQW build: no debug names on driver objects (only graphics debuggers show them, and
        // naming every per-pass command list/buffer showed up in DirectX 12 profiles), unless
        // this is a `render_debug_labels` build.
        flags: wgpu::InstanceFlags::default()
            .difference(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL)
            .union(if cfg!(feature = "render_debug_labels") {
                wgpu::InstanceFlags::empty()
            } else {
                wgpu::InstanceFlags::DISCARD_HAL_LABELS
            })
            .with_env(),
        backend_options,
        // AQW build: `RUFFLE_TEST_GPU_BUDGET_PERCENT=7` makes allocations fail once video memory
        // use passes that share of the GPU's budget (7% of a 32 GB card ~ a 2 GB laptop GPU),
        // to test running out of GPU memory.
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
            for_resource_creation: std::env::var("RUFFLE_TEST_GPU_BUDGET_PERCENT")
                .ok()
                .and_then(|v| v.parse().ok()),
            for_device_loss: None,
        },
        ..descriptor
    })
}

/// AQW build: returns the graphics-memory budget and current usage exposed by the native API.
/// (Not on Windows, where `video_memory` asks DXGI.)
#[cfg(not(windows))]
pub fn adapter_memory(adapter: &wgpu::Adapter) -> Option<(u64, u64)> {
    unsafe {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            // Turu (R5): check Vulkan first on both Linux and Android (`VK_EXT_memory_budget`),
            // then fall back to OpenGL / GLES (GL G3: `GL_NVX_gpu_memory_info`, `GL_ATI_meminfo`;
            // OpenGL ES has no extension for this so it returns `None`).
            return adapter
                .as_hal::<wgpu::hal::api::Vulkan>()
                .and_then(|adapter| adapter.memory_budget())
                .or_else(|| {
                    adapter
                        .as_hal::<wgpu::hal::api::Gles>()
                        .and_then(|adapter| adapter.memory_budget())
                });
        }
        #[cfg(target_os = "macos")]
        {
            return adapter
                .as_hal::<wgpu::hal::api::Metal>()
                .and_then(|adapter| adapter.memory_budget());
        }
        #[allow(unreachable_code)]
        None
    }
}

/// Turu: what waits for one submission (`WgpuRenderBackend::aqw_trim_memory_later`).
struct Retiring {
    /// The GPU has finished it, and everything submitted before it.
    done: Arc<std::sync::atomic::AtomicBool>,
    meshes: crate::arena::RetiredRanges,
    uniforms: crate::arena::RetiredRanges,
}

pub struct WgpuRenderBackend<T: RenderTarget> {
    pub(crate) descriptors: Arc<Descriptors>,
    /// Turu: shapes' memory `aqw_trim_memory_later` lets go of when the GPU is done with it.
    retiring: Vec<Retiring>,
    /// Turu: `aqw_finish_trim` still has spare command encoders to let go of for it.
    trim_encoders: bool,
    /// AQW build: shape vertices/indices and gradient uniforms (see `crate::arena`). Per
    /// backend, not in the shared `Descriptors`: freed ranges are reused after this backend's
    /// own frames have finished on the GPU.
    mesh_arena: crate::arena::BufferArena,
    uniform_arena: crate::arena::BufferArena,
    /// AQW build: gradient textures shared between shapes (see `GradientCache`).
    gradient_cache: GradientCache,
    /// AQW build: shapes being tessellated in the background (see `start_shapes`).
    background_shapes: BackgroundShapes,
    target: T,
    surface: Surface,
    /// AQW build: what is kept of the stage from picture to picture (see `surface::still`).
    still_stage: Option<crate::surface::StillStage>,
    /// AQW build: whether the stage's blends are drawn in piles.
    pile_choice: crate::surface::pile_choice::Choice,
    meshes: Vec<Mesh>,
    shape_tessellator: ShapeTessellator,
    // This is currently unused - we just store it to report in
    // `get_viewport_dimensions`
    viewport_scale_factor: f64,
    texture_pool: TexturePool,
    offscreen_texture_pool: TexturePool,
    /// AQW build: freed cacheAsBitmap textures, reused at the same size (see `TextureRecycler`).
    cab_recycler: Arc<crate::TextureRecycler>,
    pub(crate) offscreen_buffer_pool: Arc<BufferPool<wgpu::Buffer, BufferDimensions>>,
    dynamic_transforms: DynamicTransforms,
    active_frame: ActiveFrame,
    profiler: GpuProfiler,
    /// Turu: the GPU's time per frame, with `RUFFLE_GPU_TIMING` (see `gpu_timing`).
    gpu_timer: Option<crate::gpu_timing::GpuTimer>,
    /// Turu: writes the pictures to a file, with `RUFFLE_RECORD_FRAMES` (see `recorder`).
    pub(crate) recorder: Option<Box<crate::recorder::Recorder>>,
}

impl<T: RenderTarget> WgpuRenderBackend<T> {
    /// AQW build, for the perf log: live shape/bitmap counts and the GPU allocator totals.
    pub fn aqw_memory_report(&self) -> String {
        const MB: f64 = 1024.0 * 1024.0;
        // AQW build: rendered blend layers kept between pictures (see `crate::layer_cache`).
        let (lc_pages, lc_bytes, lc_layers) = self.texture_pool.layer_cache().stats();
        let lc_mb = lc_bytes as f64 / MB;
        let (meshes, mesh_bytes, bitmaps, bitmap_bytes) = crate::perf_counters::live();
        let (cabs, cab_live_bytes) = crate::perf_counters::live_cab();
        let gpu = self
            .descriptors
            .device
            .generate_allocator_report()
            .map(|r| {
                // What the GPU memory is, by allocation label with numbers removed (labels need
                // the `render_debug_labels` feature; without it: unlabeled textures vs buffers).
                let mut by_label: std::collections::HashMap<String, (u32, u64)> =
                    Default::default();
                for allocation in &r.allocations {
                    let label: String = allocation
                        .name
                        .chars()
                        .map(|c| if c.is_ascii_digit() { '#' } else { c })
                        .collect();
                    let entry = by_label.entry(label).or_default();
                    entry.0 += 1;
                    entry.1 += allocation.size;
                }
                let mut by_label: Vec<_> = by_label.into_iter().collect();
                by_label.sort_by_key(|(_, (_, bytes))| std::cmp::Reverse(*bytes));
                let top = by_label
                    .iter()
                    .take(10)
                    .map(|(label, (count, bytes))| {
                        format!("{label}: {count} ({:.0} MB)", *bytes as f64 / MB)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                // Blocks by texture kind (each kind has its own allocator): count, used/size.
                // (An empty block counts as "other".)
                let mut kinds = [(0u32, 0u64, 0u64); 3];
                for block in &r.blocks {
                    let allocations = r.allocations.get(block.allocations.clone()).unwrap_or(&[]);
                    let kind = match allocations.first().map(|a| a.name.as_str()) {
                        Some(name) if name.starts_with("Transient") => 0,
                        Some(name) if name.starts_with("Cached") => 1,
                        _ => 2,
                    };
                    kinds[kind].0 += 1;
                    kinds[kind].1 += allocations.iter().map(|a| a.size).sum::<u64>();
                    kinds[kind].2 += block.size;
                }
                let kinds = ["pooled", "cached", "other"]
                    .iter()
                    .zip(kinds)
                    .map(|(name, (blocks, used, size))| {
                        format!(
                            "{name}: {blocks} blocks, {:.0}/{:.0} MB",
                            used as f64 / MB,
                            size as f64 / MB
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                format!(
                    "{:.0} MB used / {:.0} MB reserved in {} allocations, {} blocks ({kinds}) [by label: {top}]",
                    r.total_allocated_bytes as f64 / MB,
                    r.total_reserved_bytes as f64 / MB,
                    r.allocations.len(),
                    r.blocks.len(),
                )
            })
            .unwrap_or_else(|| "n/a".to_string());
        let (pool_sizes, pool_textures, pool_bytes) = self.texture_pool.stats();
        let (mesh_chunks, mesh_reserved, mesh_used) = self.mesh_arena.stats();
        let (uniform_chunks, uniform_reserved, uniform_used) = self.uniform_arena.stats();
        let (cab_sizes, cab_textures, cab_bytes) = self.offscreen_texture_pool.stats();
        let mut gradient_ramps = self.gradient_cache.live().to_string();
        // AQW build: with shapes uploaded apart, the gradients are kept there (see
        // `crate::shape_uploads`).
        if let Some(uploads) = &self.active_frame.uploads {
            let (live, belts_dropped) = crate::shape_uploads::lock(uploads).stats();
            gradient_ramps = format!("{live} (uploads apart, {belts_dropped} bursts)");
        }
        let hal = self.descriptors.device.get_internal_counters().hal;
        #[cfg(not(target_family = "wasm"))]
        let command_buffers = wgpu_core::aqw_command_buffers();
        #[cfg(target_family = "wasm")]
        let command_buffers = 0usize;
        #[cfg(not(target_family = "wasm"))]
        let (pools_replaced, early_resets) = wgpu_core::aqw_pool_stats();
        #[cfg(target_family = "wasm")]
        let (pools_replaced, early_resets) = (0usize, 0usize);
        #[cfg(not(target_family = "wasm"))]
        let gpu = match wgpu_core::aqw_blocks() {
            [(0, ..), _] => gpu,
            [(made, ms, longest), (freed, freed_ms, freed_longest)] => format!(
                "{gpu}, {made} blocks made in {ms:.1} ms (longest {longest:.2} ms), {freed} given back in {freed_ms:.1} ms (longest {freed_longest:.2} ms)"
            ),
        };
        let gpu = format!(
            "{gpu}; vulkan objects: {} buffers, {} textures, {} views, {} bind groups, {} samplers, {} command encoders ({} command buffers in their pools; {} pools replaced, {} reset early), {} pipelines, {} memory allocations",
            hal.buffers.read(),
            hal.textures.read(),
            hal.texture_views.read(),
            hal.bind_groups.read(),
            hal.samplers.read(),
            hal.command_encoders.read(),
            command_buffers,
            pools_replaced,
            early_resets,
            hal.render_pipelines.read(),
            hal.memory_allocations.read(),
        );
        format!(
            "{meshes} shapes ({:.0} MB), {bitmaps} bitmaps ({:.0} MB; cacheAsBitmap {cabs}, {:.0} MB), shape buffers: {mesh_chunks} geometry chunks ({:.0}/{:.0} MB used), {uniform_chunks} uniform chunks ({:.1}/{:.0} MB), {gradient_ramps} gradient ramps, layer pool: {pool_textures} textures in {pool_sizes} sizes ({:.0} MB), cache pool: {cab_textures} textures in {cab_sizes} sizes ({:.0} MB), layer cache: {lc_pages} pages ({lc_mb:.0} MB, {lc_layers} layers); gpu allocator: {gpu}",
            mesh_bytes as f64 / MB,
            bitmap_bytes as f64 / MB,
            cab_live_bytes as f64 / MB,
            mesh_used as f64 / MB,
            mesh_reserved as f64 / MB,
            uniform_used as f64 / MB,
            uniform_reserved as f64 / MB,
            pool_bytes as f64 / MB,
            cab_bytes as f64 / MB,
        )
    }
}

impl WgpuRenderBackend<SwapChainTarget> {
    #[cfg(target_family = "wasm")]
    pub async fn for_canvas(
        canvas: web_sys::HtmlCanvasElement,
        webgpu: bool,
    ) -> Result<Self, Error> {
        let backends = if webgpu {
            wgpu::Backends::BROWSER_WEBGPU
        } else {
            wgpu::Backends::GL
        };
        let instance = create_wgpu_instance(
            backends,
            wgpu::BackendOptions {
                gl: wgpu::GlBackendOptions {
                    // See <https://github.com/gfx-rs/wgpu/releases/tag/v25.0.0>
                    fence_behavior: wgpu::GlFenceBehavior::AutoFinish,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        );
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))?;
        let (adapter, device, queue) = request_adapter_and_device(
            backends,
            &instance,
            Some(&surface),
            wgpu::PowerPreference::HighPerformance,
        )
        .await?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target =
            SwapChainTarget::new(surface, &descriptors.adapter, (1, 1), &descriptors.device);
        Self::new(Arc::new(descriptors), target)
    }

    /// # Safety
    ///  See [`wgpu::SurfaceTargetUnsafe`] variants for safety requirements.
    ///
    /// Since wgpu 29, a display handle is needed at instance creation time:
    /// pass one via `display`, or make sure the `window` target carries a raw
    /// display handle (note that `SurfaceTargetUnsafe::from_window` does not
    /// provide one). Prefer passing `display` - some backends (e.g. GL via
    /// EGL) select their platform when the instance is created, before the
    /// target's display handle is seen.
    #[cfg(not(target_family = "wasm"))]
    pub unsafe fn for_window_unsafe(
        window: wgpu::SurfaceTargetUnsafe,
        size: (u32, u32),
        backend: wgpu::Backends,
        power_preference: wgpu::PowerPreference,
        display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
    ) -> Result<Self, Error> {
        if wgpu::Backends::SECONDARY.contains(backend) {
            tracing::warn!(
                "{} graphics backend support may not be fully supported.",
                format_list(&get_backend_names(backend), "and")
            );
        }
        let instance = create_wgpu_instance(backend, wgpu::BackendOptions::default(), display);
        let surface = unsafe { instance.create_surface_unsafe(window)? };
        let (adapter, device, queue) = futures::executor::block_on(request_adapter_and_device(
            backend,
            &instance,
            Some(&surface),
            power_preference,
        ))?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target = SwapChainTarget::new(surface, &descriptors.adapter, size, &descriptors.device);
        Self::new(Arc::new(descriptors), target)
    }

    /// # Safety
    ///  See [`wgpu::SurfaceTargetUnsafe`] variants for safety requirements.
    #[cfg(not(target_family = "wasm"))]
    pub unsafe fn recreate_surface_unsafe(
        &mut self,
        window: wgpu::SurfaceTargetUnsafe,
        size: (u32, u32),
    ) -> Result<(), Error> {
        let descriptors = &self.descriptors;
        let surface = unsafe { descriptors.wgpu_instance.create_surface_unsafe(window)? };
        self.target =
            SwapChainTarget::new(surface, &descriptors.adapter, size, &descriptors.device);
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
impl WgpuRenderBackend<crate::target::TextureTarget> {
    pub fn for_offscreen(
        size: (u32, u32),
        backend: wgpu::Backends,
        power_preference: wgpu::PowerPreference,
    ) -> Result<Self, Error> {
        if wgpu::Backends::SECONDARY.contains(backend) {
            tracing::warn!(
                "{} graphics backend support may not be fully supported.",
                format_list(&get_backend_names(backend), "and")
            );
        }
        let instance = create_wgpu_instance(backend, wgpu::BackendOptions::default(), None);
        let (adapter, device, queue) = futures::executor::block_on(request_adapter_and_device(
            backend,
            &instance,
            None,
            power_preference,
        ))?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target = crate::target::TextureTarget::new(&descriptors.device, size)?;
        Self::new(Arc::new(descriptors), target)
    }

    pub fn capture_frame(&self) -> Option<image::RgbaImage> {
        use crate::utils::buffer_to_image;
        if let Some(buffer) = &self.target.buffer {
            let (buffer, dimensions) = buffer.buffer.inner();
            Some(buffer_to_image(
                &self.descriptors.device,
                buffer,
                dimensions,
                None,
                self.target.size,
            ))
        } else {
            None
        }
    }
}

impl<T: RenderTarget> WgpuRenderBackend<T> {
    pub fn new(descriptors: Arc<Descriptors>, target: T) -> Result<Self, Error> {
        if target.width() > descriptors.limits.max_texture_dimension_2d
            || target.height() > descriptors.limits.max_texture_dimension_2d
        {
            return Err(format!(
                "Render target texture cannot be larger than {}px on either dimension (requested {} x {})",
                descriptors.limits.max_texture_dimension_2d,
                target.width(),
                target.height()
            )
                .into());
        }

        // AQW build: on DirectX 12 (Turu: and OpenGL), build the render pipelines in the
        // background now.
        descriptors.warm_up(target.format());

        crate::surface::set_stage_edge_mode(StageQuality::Low);
        let surface = Surface::new(
            &descriptors,
            StageQuality::Low,
            target.width(),
            target.height(),
            target.format(),
        );

        let offscreen_buffer_pool = BufferPool::new(Box::new(
            |descriptors: &Descriptors, dimensions: &BufferDimensions| {
                descriptors.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: dimensions.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            },
        ));

        let transforms = DynamicTransforms::new(&descriptors);
        let active_frame = ActiveFrame::new(&descriptors);

        let profiler_settings = GpuProfilerSettings {
            enable_timer_queries: cfg!(feature = "profile-with-tracy"),
            enable_debug_groups: cfg!(feature = "render_debug_labels"),
            ..Default::default()
        };
        #[cfg(feature = "profile-with-tracy")]
        let profiler = GpuProfiler::new_with_tracy_client(
            profiler_settings,
            descriptors.backend,
            &descriptors.device,
            &descriptors.queue,
        )?;
        #[cfg(not(feature = "profile-with-tracy"))]
        let profiler = GpuProfiler::new(&descriptors.device, profiler_settings)?;
        // Turu: `RUFFLE_GPU_TIMING` (see `gpu_timing`).
        let gpu_timer = crate::gpu_timing::GpuTimer::new(&descriptors);

        let uniform_alignment = descriptors.limits.min_uniform_buffer_offset_alignment as u64;
        let pile_choice = crate::surface::pile_choice::Choice::new(descriptors.integrated);
        let mut this = Self {
            descriptors,
            target,
            surface,
            retiring: Vec::new(),
            trim_encoders: false,
            still_stage: None,
            pile_choice,
            meshes: Vec::new(),
            shape_tessellator: ShapeTessellator::new(),
            viewport_scale_factor: 1.0,
            texture_pool: TexturePool::new_counted(
                crate::perf_counters::LAYER_POOL_TAKE,
                crate::perf_counters::LAYER_POOL_NEW,
            ),
            offscreen_texture_pool: TexturePool::new_counted(
                crate::perf_counters::CACHE_POOL_TAKE,
                crate::perf_counters::CACHE_POOL_NEW,
            ),
            cab_recycler: Default::default(),
            mesh_arena: crate::arena::BufferArena::new(
                "Shape geometry",
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
                4,
                // `RUFFLE_NO_SHARED_SHAPES`: one buffer per shape again, for A/B comparisons.
                if std::env::var_os("RUFFLE_NO_SHARED_SHAPES").is_some() {
                    4
                } else {
                    8 << 20
                },
            ),
            uniform_arena: crate::arena::BufferArena::new(
                "Shape uniforms",
                wgpu::BufferUsages::UNIFORM,
                uniform_alignment,
                1 << 20,
            ),
            gradient_cache: GradientCache::default(),
            background_shapes: BackgroundShapes::new(),
            offscreen_buffer_pool: Arc::new(offscreen_buffer_pool),
            dynamic_transforms: transforms,
            active_frame,
            profiler,
            gpu_timer,
            recorder: crate::recorder::Recorder::new().map(Box::new),
        };
        // AQW build: both pools' blend layers go into one cache (see `crate::layer_cache`).
        this.offscreen_texture_pool
            .share_layer_cache(&this.texture_pool);
        // AQW build: new shapes uploaded apart from the frame (off by default).
        if crate::shape_uploads::enabled() {
            this.upload_shapes_apart();
        }
        Ok(this)
    }

    /// AQW build: from now on new shapes are uploaded through an encoder of their own (see
    /// `crate::shape_uploads`).
    pub(crate) fn upload_shapes_apart(&mut self) {
        if self.active_frame.uploads.is_none() {
            self.active_frame.uploads = Some(
                crate::shape_uploads::ShapeUploader::new(
                    self.descriptors.clone(),
                    self.mesh_arena.clone(),
                    self.uniform_arena.clone(),
                )
                .shared(),
            );
            self.background_shapes
                .upload_on_workers(self.active_frame.uploads.clone(), &self.descriptors);
        }
    }

    /// AQW build: what new shapes are uploaded through, when that is apart from the frame.
    pub fn shape_uploader(&self) -> Option<crate::shape_uploads::SharedUploader> {
        self.active_frame.uploads.clone()
    }

    /// AQW build: frees every spare pooled texture and lets the GPU release the memory, for
    /// when the GPU's memory is nearly full (see Mugetsu's memory watch).
    ///
    /// Turu: waits for the GPU, however long it takes, which stops the thread the game runs on;
    /// see `aqw_trim_memory_later`.
    pub fn aqw_trim_memory(&mut self) {
        self.drop_spare_textures();
        if self.release_on_lost_device() {
            return;
        }
        // AQW build (Turu): when evicted shapes are queued in `mesh_arena`/`uniform_arena`,
        // submit any pending uploads/draws and wait for the GPU to finish so empty arena chunks
        // are released right away (including on hidden tabs that never call `submit_frame`:
        // TURU-DESKTOP-6). Skip the extra submit/poll when nothing is pending.
        self.retire_shapes();
        crate::release_gpu_memory(&self.descriptors);
        // With what an earlier `aqw_trim_memory_later` left: the GPU is done with that too.
        if self.release_retired() > 0 {
            // The chunks that left empty.
            crate::release_gpu_memory(&self.descriptors);
        }
        self.trim_encoders = false;
    }

    /// The part of trimming that never waits.
    fn drop_spare_textures(&mut self) {
        self.still_stage = None;
        self.texture_pool.layer_cache().clear();
        self.cab_recycler.clear();
        self.texture_pool.clear_idle();
        self.offscreen_texture_pool.clear_idle();
    }

    /// Turu: `aqw_trim_memory` without waiting for the GPU, for when nothing needs the memory
    /// right now (a phone's tab lost its window): the game's thread also reads its sockets, and a
    /// GPU that is slow to finish held those up too. The memory is released once the GPU is done,
    /// as `aqw_finish_trim` sees, or the next picture's end.
    ///
    /// (With the present thread, which a phone doesn't use, it does wait for the last window
    /// frame to be on its way; behind a render thread, ask `render_thread::idle` first.)
    pub fn aqw_trim_memory_later(&mut self) {
        self.drop_spare_textures();
        if !self.release_on_lost_device() {
            self.trim_encoders = true;
            self.retire_shapes();
        }
    }

    /// Sets the freed shapes' ranges aside until the GPU is done with everything recorded so far,
    /// which is submitted ([`Self::release_retired`]).
    fn retire_shapes(&mut self) {
        if !(self.mesh_arena.has_pending() || self.uniform_arena.has_pending()) {
            return;
        }
        // Before the submit: whatever recorded something with these ranges did so before they
        // were freed, so it's in this submission or an earlier one. (One a worker frees from now
        // on may be in an encoder that isn't submitted yet: it waits for the next time.)
        let meshes = self.mesh_arena.retire_pending();
        let uniforms = self.uniform_arena.retire_pending();
        let _ = self.active_frame.submit_direct(&self.descriptors);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let when_done = done.clone();
        self.descriptors.queue.on_submitted_work_done(move || {
            when_done.store(true, std::sync::atomic::Ordering::Release);
        });
        self.retiring.push(Retiring {
            done,
            meshes,
            uniforms,
        });
    }

    /// Whether the device is lost. Nothing finishes on it, nor reads what waited for it, and no
    /// picture's end comes any more: all that waits goes.
    fn release_on_lost_device(&mut self) -> bool {
        if crate::device_lost().is_none() {
            return false;
        }
        self.release_retired();
        self.mesh_arena.release_all_pending();
        self.uniform_arena.release_all_pending();
        self.trim_encoders = false;
        true
    }

    /// Turu: lets go of what the GPU has finished with since `aqw_trim_memory_later`, without
    /// waiting for it. For now and then while no pictures are drawn, as wgpu itself looks only at
    /// a submit or a poll.
    pub fn aqw_finish_trim(&mut self) {
        if self.release_on_lost_device() {
            return;
        }
        let _ = self.descriptors.device.poll(wgpu::PollType::Poll);
        if self.release_retired() > 0 {
            // The chunks that left empty.
            let _ = self.descriptors.device.poll(wgpu::PollType::Poll);
        }
        // Once, when no submission is in flight and wgpu's drop thread has given every encoder
        // back (while pictures are drawn, they are reused).
        #[cfg(not(target_family = "wasm"))]
        if self.trim_encoders && wgpu_core::aqw_stats() == (0, 0) {
            self.trim_encoders = false;
            wgpu_core::aqw_trim_command_encoders(crate::TRIM_FREE_ENCODERS);
        }
    }

    /// How much of the shapes' arenas is in use, in bytes (geometry, gradients): what waits for
    /// the GPU too.
    #[cfg(test)]
    pub(crate) fn shape_bytes(&self) -> (u64, u64) {
        (self.mesh_arena.stats().2, self.uniform_arena.stats().2)
    }

    /// Every shape in a buffer of its own from now on, freed with it.
    #[cfg(test)]
    pub(crate) fn separate_shape_buffers(&mut self) {
        self.active_frame.uploads = None;
        self.mesh_arena = crate::arena::BufferArena::new(
            "Shape geometry",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
            4,
            4,
        );
    }

    /// Reuses the ranges the GPU is done with (all of them once the device is lost). How many.
    fn release_retired(&mut self) -> usize {
        let lost = crate::device_lost().is_some();
        let done = self.retiring.extract_if(.., |retiring| {
            lost || retiring.done.load(std::sync::atomic::Ordering::Acquire)
        });
        let mut released = 0;
        for retiring in done {
            released += self.mesh_arena.release(retiring.meshes);
            released += self.uniform_arena.release(retiring.uniforms);
        }
        released
    }

    /// Turu: the GPU is out of memory: lets go of every idle texture (the pools' and the cached
    /// objects' old ones) and lets the GPU release them.
    fn free_idle_textures(&mut self) {
        self.cab_recycler.clear();
        self.texture_pool.clear_idle();
        self.offscreen_texture_pool.clear_idle();
        crate::release_gpu_memory(&self.descriptors);
    }

    /// AQW build: creates a texture; if the GPU is out of memory (2 GB laptop cards in crowded
    /// AQW rooms), frees every idle pooled texture, lets the GPU release them, and tries once
    /// more. `None` if it still doesn't fit: callers treat that like a too-large bitmap (a
    /// cacheAsBitmap object is then drawn without its cache) instead of a fatal error.
    fn create_texture_making_room(
        &mut self,
        desc: &wgpu::TextureDescriptor,
    ) -> Option<wgpu::Texture> {
        let scope = self
            .descriptors
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = crate::perf_counters::timers::time(
            crate::perf_counters::timers::TEXTURE_CREATE,
            || self.descriptors.device.create_texture(desc),
        );
        if !crate::aqw_out_of_memory(scope) {
            return Some(texture);
        }
        drop(texture);
        if !crate::gpu_oom::should_make_room() {
            crate::gpu_oom::warn_resource_skipped(crate::gpu_oom::OomResource::Bitmap);
            return None;
        }
        tracing::warn!(
            target: "ruffle_aqw_perf",
            "GPU out of memory for a {}x{} bitmap; freeing idle textures and retrying",
            desc.size.width,
            desc.size.height
        );
        self.free_idle_textures();
        let scope = self
            .descriptors
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = self.descriptors.device.create_texture(desc);
        if !crate::aqw_out_of_memory(scope) {
            return Some(texture);
        }
        crate::gpu_oom::warn_resource_skipped(crate::gpu_oom::OomResource::Bitmap);
        None
    }

    /// AQW build: uploads a shape's uniforms, vertices and indices into the shared arenas. If
    /// the GPU is out of memory for a new arena chunk, frees every idle pooled texture, lets the
    /// GPU release them, and tries once more; `None` if it still fails.
    #[allow(clippy::type_complexity)]
    fn alloc_shape_buffers(
        &mut self,
        vertices: &[u8],
        indices: &[u8],
    ) -> Option<(
        Option<crate::arena::ArenaSlice>,
        Option<crate::arena::ArenaSlice>,
    )> {
        for attempt in 0..2 {
            let device = &self.descriptors.device;
            let frame = &mut self.active_frame;
            let result = (|| {
                Ok::<_, crate::arena::ArenaOutOfMemory>((
                    // (A multiple of both vertex sizes, see `CommandRenderer::render_shape`.)
                    self.mesh_arena.alloc_at_multiple(
                        device,
                        &mut frame.staging_belt,
                        &mut frame.command_encoder,
                        vertices,
                        crate::surface::commands::VERTEX_BASE_MULTIPLE,
                    )?,
                    self.mesh_arena.alloc(
                        device,
                        &mut frame.staging_belt,
                        &mut frame.command_encoder,
                        indices,
                    )?,
                ))
            })();
            match result {
                Ok(slices) => return Some(slices),
                Err(_) if attempt == 0 && crate::gpu_oom::should_make_room() => {
                    tracing::warn!(
                        target: "ruffle_aqw_perf",
                        "GPU out of memory for shape buffers; freeing idle textures and retrying"
                    );
                    self.free_idle_textures();
                }
                Err(_) => break,
            }
        }
        crate::gpu_oom::warn_resource_skipped(crate::gpu_oom::OomResource::ShapeBuffers);
        None
    }

    /// Draws a cached object into its own texture, with its filters.
    fn draw_cache_entry(&mut self, entry: BitmapCacheEntry) {
        let texture = as_texture(&entry.handle);
        let surface = Surface::new(
            &self.descriptors,
            self.surface.quality(),
            texture.texture.width(),
            texture.texture.height(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        if entry.filters.is_empty() {
            surface.draw_commands(
                RenderTargetMode::ExistingWithColor(
                    texture.texture.clone(),
                    wgpu::Color {
                        r: f64::from(entry.clear.r) / 255.0,
                        g: f64::from(entry.clear.g) / 255.0,
                        b: f64::from(entry.clear.b) / 255.0,
                        a: f64::from(entry.clear.a) / 255.0,
                    },
                ),
                &self.descriptors,
                &self.meshes,
                entry.commands,
                &mut self.active_frame.staging_belt,
                &self.dynamic_transforms,
                &mut self
                    .profiler
                    .scope("Draw to CAB", &mut self.active_frame.command_encoder),
                LayerRef::None,
                &mut self.offscreen_texture_pool,
            );
        } else {
            let mut scope = self
                .profiler
                .scope("Filters", &mut self.active_frame.command_encoder);
            // We're relying on there being no impotent filters here,
            // so that we can safely start by using the actual CAB texture.
            // It's guaranteed that at least one filter would have used it and moved the target to something else,
            // letting us safely copy back to it later.
            let mut target = surface.draw_commands(
                RenderTargetMode::ExistingWithColor(
                    texture.texture.clone(),
                    wgpu::Color {
                        r: f64::from(entry.clear.r) / 255.0,
                        g: f64::from(entry.clear.g) / 255.0,
                        b: f64::from(entry.clear.b) / 255.0,
                        a: f64::from(entry.clear.a) / 255.0,
                    },
                ),
                &self.descriptors,
                &self.meshes,
                entry.commands,
                &mut self.active_frame.staging_belt,
                &self.dynamic_transforms,
                &mut scope.scope("Draw to CAB"),
                LayerRef::None,
                &mut self.offscreen_texture_pool,
            );
            for filter in entry.filters {
                target = self.descriptors.filters.apply(
                    &self.descriptors,
                    &mut scope.scope(filter.name()),
                    &mut self.offscreen_texture_pool,
                    &mut self.active_frame.staging_belt,
                    FilterSource::for_entire_texture(target.color_texture()),
                    filter,
                );
            }
            run_copy_pipeline(
                &self.descriptors,
                texture.texture.format(),
                &texture.texture.create_view(&Default::default()),
                target.color_view(),
                target.globals(),
                target.color_texture().sample_count(),
                &mut scope.scope("Copy filtered to CAB"),
            );
        }
    }

    /// AQW build: draws the cached objects waiting in `batch` (see `cache_batch`), a page at a
    /// time: their contents side by side, each filter step once for the whole page, then each
    /// slot copied into the object's own texture.
    fn flush_cache_batch(&mut self, batch: &mut crate::cache_batch::CacheBatch) {
        use crate::cache_batch as cb;
        use crate::filters::batch::Channels;
        if batch.is_empty() {
            return;
        }
        for group in batch.take() {
            let cb::Group {
                signature, entries, ..
            } = group;
            if signature.is_empty() && entries.len() == 1 {
                // (Nothing to share a pass with.)
                for (entry, _) in entries {
                    self.draw_cache_entry(entry);
                }
                continue;
            }
            // Each page packs a prefix. Collect the sizes once for the group,
            // then advance both slices together without revisiting the tail.
            let sizes: Vec<_> = entries.iter().map(|(_, size)| *size).collect();
            let mut queue = entries.into_iter();
            while !queue.as_slice().is_empty() {
                let (page, slots) = cb::pack(&sizes[sizes.len() - queue.len()..]);
                crate::perf_counters::count_page(
                    page,
                    slots.iter().map(|slot| (slot.width, slot.height)),
                );
                debug_assert!(!slots.is_empty());
                let mut lists = Vec::with_capacity(slots.len());
                let mut handles = Vec::with_capacity(slots.len());
                let mut filters = Vec::with_capacity(slots.len());
                for slot in &slots {
                    let (entry, _) = queue.next().expect("one entry per slot");
                    for filter in &entry.filters {
                        crate::filters::count_filter(filter);
                    }
                    lists.push((entry.commands, cb::layer_rect(slot)));
                    handles.push(entry.handle);
                    filters.push(entry.filters);
                }
                crate::perf_counters::inc(crate::perf_counters::CAB_PAGES);
                crate::perf_counters::add(crate::perf_counters::CAB_BATCHED, slots.len() as u32);

                let surface = Surface::new(
                    &self.descriptors,
                    self.surface.quality(),
                    page.0,
                    page.1,
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let mut scope = self
                    .profiler
                    .scope("Batched filters", &mut self.active_frame.command_encoder);
                let content = crate::surface::draw_into_slots(
                    &surface,
                    &self.descriptors,
                    &self.meshes,
                    &mut self.active_frame.staging_belt,
                    &self.dynamic_transforms,
                    &mut scope,
                    &mut self.offscreen_texture_pool,
                    page.0,
                    page.1,
                    lists,
                );
                // Every target stays alive until the copies below are recorded.
                let mut targets = vec![content];
                let batched = &self.descriptors.filters.batch;
                for (step, &kind) in signature.iter().enumerate() {
                    // The page already owns the default view of its resolved texture.
                    let source = targets.last().expect("the content").color_view();
                    if cb::is_blur_step(kind) {
                        let blur_slots: Vec<_> = slots
                            .iter()
                            .zip(&filters)
                            .map(|(slot, filters)| match &filters[step] {
                                Filter::BlurFilter(blur) => (*slot, Some(blur.clone())),
                                _ => unreachable!("same filter chain"),
                            })
                            .collect();
                        if let Some(blurred) = batched.blur(
                            &self.descriptors,
                            &mut self.offscreen_texture_pool,
                            &mut scope,
                            &mut self.active_frame.staging_belt,
                            source,
                            page,
                            &blur_slots,
                            Channels::All,
                        ) {
                            targets.push(blurred);
                        }
                    } else if cb::is_color_matrix_step(kind) {
                        let matrices = slots.iter().zip(&filters).map(|(slot, filters)| {
                            match &filters[step] {
                                Filter::ColorMatrixFilter(matrix) => (*slot, matrix),
                                _ => unreachable!("same filter chain"),
                            }
                        });
                        let colored = batched.color_matrix(
                            &self.descriptors,
                            &mut self.offscreen_texture_pool,
                            &mut scope,
                            &mut self.active_frame.staging_belt,
                            source,
                            page,
                            matrices,
                        );
                        targets.push(colored);
                    } else {
                        let glows: Vec<_> = filters
                            .iter()
                            .map(|filters| cb::glow_step(&filters[step]))
                            .collect();
                        let blur_slots: Vec<_> = slots
                            .iter()
                            .zip(&glows)
                            .map(|(slot, (glow, _))| (*slot, Some(glow.inner_blur_filter())))
                            .collect();
                        let channels = batched.glow_channels(&self.descriptors);
                        let blurred = batched.blur(
                            &self.descriptors,
                            &mut self.offscreen_texture_pool,
                            &mut scope,
                            &mut self.active_frame.staging_belt,
                            source,
                            page,
                            &blur_slots,
                            channels,
                        );
                        let blurred_view =
                            blurred.as_ref().map_or((source, Channels::All), |target| {
                                (target.color_view(), channels)
                            });
                        let glowed = batched.glow(
                            &self.descriptors,
                            &mut self.offscreen_texture_pool,
                            &mut scope,
                            &mut self.active_frame.staging_belt,
                            source,
                            blurred_view,
                            page,
                            cb::slot_glows(&slots, &glows),
                        );
                        // Only grow the list after both borrowed views are consumed.
                        targets.extend(blurred);
                        targets.push(glowed);
                    }
                }
                let result = targets.last().expect("the content").color_texture();
                for (handle, slot) in handles.iter().zip(&slots) {
                    scope.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: result,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: slot.x,
                                y: slot.y,
                                z: 0,
                            },
                            aspect: Default::default(),
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &as_texture(handle).texture,
                            mip_level: 0,
                            origin: Default::default(),
                            aspect: Default::default(),
                        },
                        wgpu::Extent3d {
                            width: slot.width,
                            height: slot.height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                drop(targets);
                drop(scope);
                crate::segments::cut_now(&self.descriptors, &mut self.active_frame.command_encoder);
            }
        }
    }

    fn register_shape_internal(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
        stretch: Stretch,
    ) -> Mesh {
        let shape_id = shape.id;
        let bounds = shape.shape_bounds.clone();
        let lyon_mesh =
            self.shape_tessellator
                .tessellate_shape_stretched(shape, bitmap_source, scale, stretch);
        self.upload_shape(shape_id, bounds, lyon_mesh, bitmap_source)
    }

    /// The GPU half of `register_shape_internal`: builds the draws for a tessellated shape and
    /// uploads its geometry. Must run on the thread that owns the frame (main thread).
    pub(crate) fn upload_shape(
        &mut self,
        shape_id: swf::CharacterId,
        bounds: swf::Rectangle<swf::Twips>,
        lyon_mesh: ruffle_render::tessellator::Mesh,
        bitmap_source: &dyn BitmapSource,
    ) -> Mesh {
        // AQW build: through the uploads' own encoder, without the wait below (see
        // `crate::shape_uploads`; off by default).
        if let Some(uploads) = self.active_frame.uploads.clone() {
            let descriptors = self.descriptors.clone();
            let mut host = BackendUploadHost {
                backend: self,
                source: bitmap_source,
            };
            return crate::shape_uploads::upload_shape(
                &uploads,
                &descriptors,
                bounds,
                lyon_mesh,
                &mut host,
            );
        }
        // Turu: see `crate::recorder`.
        let mut kept = crate::recorder::KeptShape::new(&bounds, &lyon_mesh);
        let bounds = crate::mesh::with_geometry(bounds, &lyon_mesh);
        // AQW build: the arena may hand out a range the last frame still reads.
        self.ensure_presented();
        let mut vertex_buffer = BufferBuilder::new(&self.descriptors.limits, 0);
        let mut index_buffer = BufferBuilder::new(&self.descriptors.limits, 0);
        // AQW build: gradients are shared between shapes (see `GradientCache`); a new one is a
        // small texture plus its uniforms. If the GPU is out of memory, free idle pooled
        // textures, let the GPU release them, and try once more (see
        // `create_texture_making_room`). If it still fails, the shape draws nothing.
        let mut gradients = self.shared_gradients(&lyon_mesh.gradients);
        if gradients.is_none() && crate::gpu_oom::should_make_room() {
            tracing::warn!(
                target: "ruffle_aqw_perf",
                "GPU out of memory for shape gradients; freeing idle textures and retrying"
            );
            self.free_idle_textures();
            gradients = self.shared_gradients(&lyon_mesh.gradients);
        }
        let Some(gradients) = gradients else {
            crate::gpu_oom::warn_resource_skipped(crate::gpu_oom::OomResource::ShapeGradients);
            return Mesh {
                draws: Vec::new(),
                bounds,
                live: crate::perf_counters::LiveMesh::new(0),
                vertices: None,
                indices: None,
                gradients: Vec::new(),
                id: Mesh::new_id(),
                bitmaps: Vec::new(),
                kept: None,
            };
        };

        let mut draws = Vec::with_capacity(lyon_mesh.draws.len());
        let mut bitmaps = Vec::new();
        for draw in lyon_mesh.draws {
            if let Some(draw) = PendingDraw::new(
                self,
                bitmap_source,
                draw,
                &mut vertex_buffer,
                &mut index_buffer,
                &mut kept,
            ) {
                if let crate::mesh::PendingDrawType::Bitmap { handle, .. } = &draw.draw_type
                    && !bitmaps.contains(handle)
                {
                    bitmaps.push(handle.clone());
                }
                draws.push(draw);
            }
        }

        // AQW build: slices of the shared shape buffers instead of three buffers per shape
        // (see `crate::arena`).
        let _ = shape_id;
        let (vertices, indices, draws) =
            match self.alloc_shape_buffers(vertex_buffer.bytes(), index_buffer.bytes()) {
                Some((vertices, indices)) => (vertices, indices, draws),
                // Out of GPU memory even after freeing idle textures: the shape draws nothing.
                None => (None, None, Vec::new()),
            };
        let vertex_base = vertices.as_ref().map_or(0, |s| s.offset());
        let index_base = indices.as_ref().map_or(0, |s| s.offset());

        let draws = draws
            .into_iter()
            .map(|d| d.finish(vertex_base, index_base, &gradients))
            .collect();

        let bytes =
            vertices.as_ref().map_or(0, |s| s.size()) + indices.as_ref().map_or(0, |s| s.size());
        Mesh {
            draws,
            bounds,
            live: crate::perf_counters::LiveMesh::new(bytes),
            vertices,
            indices,
            gradients,
            id: Mesh::new_id(),
            bitmaps,
            kept,
        }
    }

    /// AQW build: the shared GPU gradients for a tessellated shape's gradients, making the
    /// ones not live yet (see `GradientCache`). `None` if the GPU is out of memory.
    fn shared_gradients(
        &mut self,
        gradients: &[ruffle_render::tessellator::Gradient],
    ) -> Option<Vec<Arc<SharedGradient>>> {
        let mut shared = Vec::with_capacity(gradients.len());
        for gradient in gradients {
            let key = GradientKey::of(gradient);
            if let Some(found) = self.gradient_cache.get(&key) {
                shared.push(found);
                continue;
            }
            let descriptors = &self.descriptors;
            let frame = &mut self.active_frame;
            let uniforms = self
                .uniform_arena
                .alloc(
                    &descriptors.device,
                    &mut frame.staging_belt,
                    &mut frame.command_encoder,
                    key.uniform_bytes(),
                )
                .ok()?
                .expect("gradient uniforms aren't empty");
            let (made, out_of_memory) = crate::catch_out_of_memory(&descriptors.device, || {
                SharedGradient::new(descriptors, &key, uniforms)
            });
            if out_of_memory {
                return None;
            }
            let made = Arc::new(made);
            self.gradient_cache.insert(key, &made);
            shared.push(made);
        }
        Some(shared)
    }

    fn clamp_bitmap(&self, bitmap: &mut Bitmap) -> bool {
        let max_size = self.descriptors.limits.max_texture_dimension_2d;
        if bitmap.width() > max_size || bitmap.height() > max_size {
            let image =
                image::RgbaImage::from_raw(bitmap.width(), bitmap.height(), bitmap.data().to_vec())
                    .expect("Width and height of bitmap must match bitmap data");

            let ratio = bitmap.width() as f32 / bitmap.height() as f32;
            let mut width = bitmap.width();
            let mut height = bitmap.height();
            if width > max_size {
                width = max_size;
                height = (max_size as f32 / ratio) as u32;
            }
            if height > max_size {
                height = max_size;
                width = (max_size as f32 * ratio) as u32;
            }
            let resized = image::imageops::resize(&image, width, height, FilterType::CatmullRom);
            *bitmap = Bitmap::new(width, height, BitmapFormat::Rgba, resized.into_raw());
            true
        } else {
            false
        }
    }

    pub fn descriptors(&self) -> &Arc<Descriptors> {
        &self.descriptors
    }

    pub fn target(&self) -> &T {
        &self.target
    }

    /// AQW build: frames are submitted and shown from `present` from now on (see
    /// `crate::present`).
    pub fn set_present_thread(&mut self, present: Arc<crate::present::PresentThread>) {
        self.active_frame.present = Some(present);
    }

    /// AQW build: waits until the last frame handed to the present thread has been submitted
    /// (see `ActiveFrame::ensure_presented`): before anything that writes GPU memory the
    /// frame may read.
    pub fn ensure_presented(&mut self) {
        self.active_frame.ensure_presented();
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.descriptors.device
    }

    pub fn make_queue_sync_handle(
        &self,
        target: TextureTarget,
        index: Option<SubmissionIndex>,
        destination: BitmapHandle,
        copy_area: PixelRegion,
    ) -> Box<QueueSyncHandle> {
        match target.take_buffer() {
            None => Box::new(QueueSyncHandle::NotCopied {
                handle: destination,
                copy_area,
                descriptors: self.descriptors.clone(),
                pool: self.offscreen_buffer_pool.clone(),
            }),
            Some(TextureBufferInfo {
                buffer: MaybeOwnedBuffer::Borrowed(buffer, copy_dimensions),
                ..
            }) => Box::new(QueueSyncHandle::AlreadyCopied {
                index,
                buffer,
                copy_dimensions,
                descriptors: self.descriptors.clone(),
            }),
            Some(TextureBufferInfo {
                buffer: MaybeOwnedBuffer::Owned(..),
                ..
            }) => unreachable!("Buffer must be Borrowed as it was set to be Borrowed earlier"),
        }
    }
}

impl<T: RenderTarget + 'static> RenderBackend for WgpuRenderBackend<T> {
    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        ruffle_render::held::let_go(self);
        // Avoid panics from creating 0-sized framebuffers.
        // TODO: find a way to bubble an error when the size is too large
        let width = std::cmp::max(
            std::cmp::min(
                dimensions.width,
                self.descriptors.limits.max_texture_dimension_2d,
            ),
            1,
        );
        let height = std::cmp::max(
            std::cmp::min(
                dimensions.height,
                self.descriptors.limits.max_texture_dimension_2d,
            ),
            1,
        );
        self.target.resize(&self.descriptors.device, width, height);

        crate::surface::set_stage_edge_mode(self.surface.quality());
        self.surface = Surface::new(
            &self.descriptors,
            self.surface.quality(),
            width,
            height,
            self.target.format(),
        );

        self.viewport_scale_factor = dimensions.scale_factor;
        self.texture_pool = TexturePool::new_counted(
            crate::perf_counters::LAYER_POOL_TAKE,
            crate::perf_counters::LAYER_POOL_NEW,
        );
        // Turu: keep `offscreen_texture_pool` sharing `texture_pool`'s `LayerCache` across
        // viewport resizes so `end_picture`, `aqw_trim_memory`, and stats still cover offscreen
        // blend layers instead of leaving them orphaned in the old cache.
        self.offscreen_texture_pool
            .share_layer_cache(&self.texture_pool);
    }

    fn create_context3d(
        &mut self,
        profile: Context3DProfile,
    ) -> Result<Box<dyn Context3D>, BitmapError> {
        ruffle_render::held::let_go(self);
        Ok(Box::new(WgpuContext3D::new(
            self.descriptors.clone(),
            profile,
        )))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        let mut result = vec![];
        result.push("Renderer: wgpu".to_string());

        let info = self.descriptors.adapter.get_info();
        result.push(format!("Adapter Backend: {:?}", info.backend));
        result.push(format!("Adapter Name: {:?}", info.name));
        result.push(format!("Adapter Device Type: {:?}", info.device_type));
        result.push(format!("Adapter Driver Name: {:?}", info.driver));
        result.push(format!("Adapter Driver Info: {:?}", info.driver_info));

        let enabled_features = self.descriptors.device.features();
        let available_features = self.descriptors.adapter.features() - enabled_features;
        let current_limits = &self.descriptors.limits;

        result.push(format!("Enabled features: {enabled_features:?}"));
        result.push(format!("Available features: {available_features:?}"));
        result.push(format!("Current limits: {current_limits:?}"));
        result.push(format!("Surface quality: {}", self.surface.quality()));
        result.push(format!("Surface samples: {}", self.surface.sample_count()));
        result.push(format!("Surface size: {:?}", self.surface.size()));

        Cow::Owned(result.join("\n"))
    }

    fn name(&self) -> &'static str {
        if cfg!(target_family = "wasm") {
            let info = self.descriptors.adapter.get_info();
            if info.backend == wgpu::Backend::BrowserWebGpu {
                "webgpu"
            } else {
                "wgpu-webgl"
            }
        } else {
            "wgpu"
        }
    }

    fn set_quality(&mut self, quality: StageQuality) {
        ruffle_render::held::let_go(self);
        // AQW build: layers made of bitmaps or rectangles only would keep the old edge
        // smoothing for as long as they're on screen (see `crate::layer_cache`).
        self.still_stage = None;
        self.texture_pool.layer_cache().clear();
        crate::surface::set_stage_edge_mode(quality);
        self.surface = Surface::new(
            &self.descriptors,
            quality,
            self.surface.size().width,
            self.surface.size().height,
            self.target.format(),
        );
    }

    fn viewport_dimensions(&self) -> ViewportDimensions {
        ViewportDimensions {
            width: self.target.width(),
            height: self.target.height(),
            scale_factor: self.viewport_scale_factor,
        }
    }

    #[instrument(level = "debug", skip_all)]
    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        let start = std::time::Instant::now();
        let mesh = self.register_shape_internal(shape, bitmap_source, 1.0, NO_STRETCH);
        crate::perf_counters::inc(crate::perf_counters::SHAPES_SINGLE);
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::add(crate::perf_counters::SHAPE_REGISTER_US, micros as u32);
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        ShapeHandle(Arc::new(mesh))
    }

    #[instrument(level = "debug", skip_all)]
    fn register_shape_with_scale(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
    ) -> ShapeHandle {
        self.register_shape_stretched(shape, bitmap_source, scale, NO_STRETCH)
    }

    fn waited_micros(&self) -> u64 {
        self.active_frame.waited_micros
    }

    fn register_shape_stretched(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
        stretch: Stretch,
    ) -> ShapeHandle {
        let start = std::time::Instant::now();
        let mesh = self.register_shape_internal(shape, bitmap_source, scale, stretch);
        crate::perf_counters::inc(crate::perf_counters::SHAPES_RESCALED);
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::add(crate::perf_counters::SHAPE_REGISTER_US, micros as u32);
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        ShapeHandle(Arc::new(mesh))
    }

    /// AQW build: tessellates the shapes on all cores, then uploads them in order on this
    /// thread. Tessellation is deterministic and only asks the bitmap source for bitmap sizes,
    /// which are looked up here first, so the meshes are identical to `register_shape`'s.
    /// `RUFFLE_SERIAL_TESSELLATION` tessellates one at a time instead.
    fn register_shapes(
        &mut self,
        shapes: &[&swf::Shape],
        bitmap_source: &dyn BitmapSource,
    ) -> Vec<ShapeHandle> {
        use rayon::prelude::*;
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let serial =
            *SERIAL.get_or_init(|| std::env::var_os("RUFFLE_SERIAL_TESSELLATION").is_some());
        if serial || shapes.len() < 2 {
            return shapes
                .iter()
                .map(|shape| self.register_shape((*shape).into(), bitmap_source))
                .collect();
        }

        let start = std::time::Instant::now();
        let sizes = BitmapSizes::new(shapes, bitmap_source);
        let meshes: Vec<_> = shapes
            .par_iter()
            .map_init(ShapeTessellator::new, |tessellator, shape| {
                let shape: DistilledShape = (*shape).into();
                let id = shape.id;
                let bounds = shape.shape_bounds.clone();
                (id, bounds, tessellator.tessellate_shape(shape, &sizes))
            })
            .collect();
        let handles = meshes
            .into_iter()
            .map(|(id, bounds, lyon_mesh)| {
                ShapeHandle(Arc::new(self.upload_shape(
                    id,
                    bounds,
                    lyon_mesh,
                    bitmap_source,
                )))
            })
            .collect();
        crate::perf_counters::add(crate::perf_counters::SHAPES_BATCHED, shapes.len() as u32);
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::add(crate::perf_counters::SHAPE_REGISTER_US, micros as u32);
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        handles
    }

    /// AQW build: tessellates the shapes on all cores, then uploads them in order on this
    /// thread, like `register_shapes` (same meshes as `register_shape_with_scale` for each).
    fn register_shapes_with_scales(
        &mut self,
        jobs: &[(&swf::Shape, f32, Stretch, &dyn BitmapSource)],
    ) -> Vec<ShapeHandle> {
        use rayon::prelude::*;
        if jobs.len() < 2 {
            return jobs
                .iter()
                .map(|(shape, scale, stretch, source)| {
                    self.register_shape_stretched((*shape).into(), *source, *scale, *stretch)
                })
                .collect();
        }

        let start = std::time::Instant::now();
        let sizes: Vec<BitmapSizes> = jobs
            .iter()
            .map(|(shape, _, _, source)| BitmapSizes::new(&[*shape], *source))
            .collect();
        // The bitmap sources aren't `Sync`; tessellation only needs the sizes.
        let work: Vec<(&swf::Shape, f32, Stretch)> = jobs
            .iter()
            .map(|(shape, scale, stretch, _)| (*shape, *scale, *stretch))
            .collect();
        let tessellating = crate::perf_counters::timers::Scoped::new(
            crate::perf_counters::timers::SHAPE_TESSELLATE,
        );
        let meshes: Vec<_> = work
            .par_iter()
            .zip(sizes.par_iter())
            .map_init(
                ShapeTessellator::new,
                |tessellator, ((shape, scale, stretch), sizes)| {
                    let shape: DistilledShape = (*shape).into();
                    let id = shape.id;
                    let bounds = shape.shape_bounds.clone();
                    let mesh =
                        tessellator.tessellate_shape_stretched(shape, sizes, *scale, *stretch);
                    (id, bounds, mesh)
                },
            )
            .collect();
        drop(tessellating);
        let _uploading =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::SHAPE_UPLOAD);
        let handles = meshes
            .into_iter()
            .zip(jobs)
            .map(|((id, bounds, lyon_mesh), (_, _, _, source))| {
                ShapeHandle(Arc::new(self.upload_shape(id, bounds, lyon_mesh, *source)))
            })
            .collect();
        crate::perf_counters::add(crate::perf_counters::SHAPES_RESCALED, jobs.len() as u32);
        crate::perf_counters::add(crate::perf_counters::SHAPES_BATCHED, jobs.len() as u32);
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::add(crate::perf_counters::SHAPE_REGISTER_US, micros as u32);
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        handles
    }

    /// AQW build: each shape tessellated on its own on the thread pool (see
    /// `BackgroundShapes`), with its bitmap sizes looked up here first, as in
    /// `register_shapes_with_scales` (same meshes).
    fn start_shapes(
        &mut self,
        jobs: Vec<(
            u64,
            ruffle_render::backend::ShapeJob,
            f32,
            Stretch,
            &dyn BitmapSource,
        )>,
    ) -> Vec<(u64, ruffle_render::backend::TessellatedShape)> {
        self.background_shapes.start(jobs)
    }

    fn start_needed_shape(
        &mut self,
        ticket: u64,
        shape: ruffle_render::backend::ShapeJob,
        scale: f32,
        stretch: Stretch,
        source: &dyn BitmapSource,
    ) -> Option<ruffle_render::backend::TessellatedShape> {
        self.background_shapes
            .start_needed(ticket, shape, scale, stretch, source);
        None
    }

    fn collect_shapes(
        &mut self,
        deadline: Option<std::time::Instant>,
        wait_for: &[u64],
        needed: &[u64],
    ) -> Vec<(u64, ruffle_render::backend::TessellatedShape)> {
        self.background_shapes.collect(deadline, wait_for, needed)
    }

    fn upload_tessellated(
        &mut self,
        shape: ruffle_render::backend::TessellatedShape,
        bitmap_source: &dyn BitmapSource,
    ) -> Option<ShapeHandle> {
        let shape = shape.data.downcast::<Tessellated>().ok()?;
        let start = std::time::Instant::now();
        let Tessellated {
            id, bounds, mesh, ..
        } = *shape;
        let mesh = match mesh {
            Tessellation::Uploaded(mesh, _) => mesh.0,
            Tessellation::Mesh(mesh) => self.upload_shape(id, bounds, mesh, bitmap_source),
        };
        let handle = ShapeHandle(Arc::new(mesh));
        crate::perf_counters::add(crate::perf_counters::SHAPES_RESCALED, 1);
        crate::perf_counters::add(crate::perf_counters::SHAPES_BATCHED, 1);
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::add(crate::perf_counters::SHAPE_REGISTER_US, micros as u32);
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        crate::perf_counters::timers::add_micros(
            crate::perf_counters::timers::SHAPE_UPLOAD,
            micros,
        );
        Some(handle)
    }

    #[instrument(level = "debug", skip_all)]
    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        ruffle_render::held::let_go(self);
        // AQW build: the last frame must reach the queue before this one's work (see
        // `crate::present`). Recording it isn't work for the queue: everything it writes goes
        // through the staging belt and its own encoders, so it goes on while the present thread
        // still finishes the last frame, and the wait comes before this one is handed over (or
        // before a flush in the middle of it, see `ActiveFrame::submit_direct`).
        if !record_ahead() {
            self.ensure_presented();
        }
        // AQW build: the GPU dropped the device (`crate::device_lost`): nothing drawn would show,
        // and every pass would only make errors.
        if crate::device_lost().is_some() {
            return;
        }
        // AQW build: an allocation ran out of GPU memory since the last frame (see
        // `crate::gpu_oom`): make room before drawing this one.
        if crate::gpu_oom::take_pending() {
            self.ensure_presented();
            self.still_stage = None;
            self.texture_pool.layer_cache().clear();
            self.free_idle_textures();
        }
        let Some(frame_output) = self.target.get_next_texture() else {
            // Attempt to recreate the swap chain in this case.
            self.ensure_presented();
            self.target.resize(
                &self.descriptors.device,
                self.target.width(),
                self.target.height(),
            );
            return;
        };

        // Turu: the picture is written before it is drawn, with what its textures hold now.
        let mut recorder = self.recorder.take();
        if let Some(recorder) = &mut recorder {
            let stage = crate::recorder::Stage::new(
                self.target.width(),
                self.target.height(),
                self.surface.quality(),
            );
            recorder.check(stage);
            if recorder.running() {
                let descriptors = self.descriptors.clone();
                recorder.before(
                    &descriptors,
                    stage,
                    clear,
                    &commands,
                    &cache_entries,
                    || {
                        self.ensure_presented();
                        self.active_frame.submit_direct(&descriptors);
                    },
                );
            }
        }
        let drawn = recorder
            .as_ref()
            .filter(|recorder| recorder.wants_drawn())
            .map(|_| frame_output.view().texture().clone());

        // Turu: the frame's first GPU timestamp, before any of its commands.
        if let Some(timer) = &mut self.gpu_timer {
            let size = self.surface.size();
            timer.begin_frame(
                &self.descriptors,
                &mut self.active_frame.command_encoder,
                (size.width, size.height),
                self.surface.sample_count(),
            );
        }

        // AQW build: see the segment cut at the end of the loop.
        const CAB_ENTRIES_PER_SEGMENT: usize = 8;
        let mut cab_entries = 0usize;
        let cache_timer =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::CACHE_DRAWS);
        let mut batch = crate::cache_batch::CacheBatch::default();
        let sums = self.descriptors.filters.batch.blur_sums(&self.descriptors);
        for entry in cache_entries {
            let texture = as_texture(&entry.handle);
            // AQW build: drawn into below (now, batched, or cleared): see `Texture::written`.
            texture.written();
            crate::perf_counters::inc(crate::perf_counters::CAB_ENTRIES);
            crate::perf_counters::add(
                crate::perf_counters::CAB_KPX,
                (texture.texture.width() * texture.texture.height()).div_ceil(1000),
            );
            // AQW build: batched filter redraws (see `cache_batch`).
            let size = (texture.texture.width(), texture.texture.height());
            if let Some(signature) = crate::cache_batch::signature(&entry, size.0, size.1, sums) {
                batch.add(signature, entry, size);
                if batch.len() >= 4 * crate::filters::batch::MAX_SLOTS {
                    self.flush_cache_batch(&mut batch);
                }
                continue;
            }
            // Whatever this object draws must already be up to date, so a batch it refers to is
            // drawn first.
            if batch.holds_up(&entry) {
                self.flush_cache_batch(&mut batch);
            }
            self.draw_cache_entry(entry);
            // AQW build: glow/blur-heavy skills redraw hundreds of cached objects per frame
            // (each several filter passes), all recorded into one encoder that a single core
            // then had to finish (~70% of 100 ms frames). Cut it into parallel segments too.
            cab_entries += 1;
            if cab_entries % CAB_ENTRIES_PER_SEGMENT == 0 {
                crate::segments::cut_now(&self.descriptors, &mut self.active_frame.command_encoder);
            }
            // Periodically flush GPU work to prevent OOM when many cache entries
            // accumulate (e.g. when a large container's cacheAsBitmap is skipped
            // but its hundreds of children each have their own bitmap caches).
            self.active_frame.maybe_flush(&self.descriptors);
        }
        self.flush_cache_batch(&mut batch);
        drop(cache_timer);
        if let Some(timer) = &self.gpu_timer {
            timer.mark_cache_done(&mut self.active_frame.command_encoder);
        }

        // AQW build: whether in piles, and what that takes (see `pile_choice`).
        let readers = std::mem::take(self.texture_pool.readers.get_mut());
        self.texture_pool.in_piles = self.descriptors.can_pile(self.target.format(), readers)
            && self.pile_choice.begin(
                &self.descriptors.device,
                &self.descriptors.queue,
                &mut self.active_frame.command_encoder,
                readers,
            );
        let main_timer =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::MAIN_DRAW);
        self.surface.draw_stage(
            frame_output.view(),
            clear,
            &self.descriptors,
            &mut self.active_frame.staging_belt,
            &self.dynamic_transforms,
            &mut self
                .profiler
                .scope("Frame commands", &mut self.active_frame.command_encoder),
            &self.meshes,
            commands,
            &mut self.texture_pool,
            &mut self.still_stage,
        );
        drop(main_timer);
        self.pile_choice
            .end(&self.descriptors, &mut self.active_frame.command_encoder);
        if let Some(timer) = &mut self.gpu_timer {
            timer.end_frame(&mut self.active_frame.command_encoder);
        }
        self.profiler
            .resolve_queries(&mut self.active_frame.command_encoder);

        // AQW build: from the present thread when there is one (see `crate::present`). (It
        // finishes the staging belt itself, once the last frame's buffers are recalled.)
        self.active_frame
            .submit_for_target(&self.descriptors, &self.target, frame_output);
        if let Some(timer) = &mut self.gpu_timer {
            timer.submitted();
        }
        if let Some(mut recorder) = recorder {
            if drawn.is_some() {
                self.ensure_presented();
            }
            recorder.after(&self.descriptors, drawn.as_ref());
            self.recorder = Some(recorder);
        }
        // AQW build: this pool (cacheAsBitmap and their filters) used to be thrown away every
        // frame, recreating ~150 textures per frame in crowded AQW rooms. Besides the CPU cost,
        // the graphics driver leaked host memory on that churn (10-90 MB/s). Keep it across
        // frames like the main pool. Cached objects change size as they animate (thousands of
        // distinct sizes), so sizes unused for ~1 s at 24 fps are freed.
        static FRESH_CACHE_POOL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FRESH_CACHE_POOL.get_or_init(|| std::env::var_os("RUFFLE_FRESH_CACHE_POOL").is_some()) {
            // Stock behavior, for A/B comparisons (only the pool: its layers still go into the
            // one layer cache, as they do otherwise).
            self.offscreen_texture_pool = TexturePool::new_counted(
                crate::perf_counters::CACHE_POOL_TAKE,
                crate::perf_counters::CACHE_POOL_NEW,
            );
            self.offscreen_texture_pool
                .share_layer_cache(&self.texture_pool);
        } else {
            self.offscreen_texture_pool.end_frame(24);
        }
        // AQW build: the picture is recorded: forget stale cached layers (see `layer_cache`).
        self.texture_pool
            .layer_cache()
            .end_picture(crate::buffer_pool::is_integrated());
        // AQW build: free layer/filter textures of sizes unused for ~10 s at 24 fps.
        self.texture_pool.end_frame(240);
        // AQW build: cacheAsBitmap textures not reused within ~1 s, and within 64 MB (16 MB
        // while the GPU's memory is nearly full; Android always says so).
        let recycle_mb =
            if crate::buffer_pool::MEMORY_PRESSURE.load(std::sync::atomic::Ordering::Relaxed) {
                16
            } else {
                64
            };
        self.cab_recycler.end_frame(24, recycle_mb << 20);
        self.mesh_arena.end_frame();
        self.uniform_arena.end_frame();
        self.release_retired();
        self.profiler
            .end_frame()
            .expect("Frame should end successfully");
        let timestamp_period = self.descriptors.queue.get_timestamp_period();
        self.profiler.process_finished_frame(timestamp_period);
    }

    #[instrument(level = "debug", skip_all)]
    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, BitmapError> {
        let mut bitmap = bitmap.to_rgba();

        self.clamp_bitmap(&mut bitmap);

        let extent = wgpu::Extent3d {
            width: bitmap.width(),
            height: bitmap.height(),
            depth_or_array_layers: 1,
        };

        let texture_label = create_debug_label!("Bitmap");
        crate::perf_counters::inc(crate::perf_counters::BITMAP_NEW);
        let texture = self
            .create_texture_making_room(&wgpu::TextureDescriptor {
                label: texture_label.as_deref(),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
            })
            .ok_or(BitmapError::TooLarge)?;

        let _upload_timer =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::UPLOAD);
        self.descriptors.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Default::default(),
                aspect: wgpu::TextureAspect::All,
            },
            bitmap.data(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * extent.width),
                rows_per_image: None,
            },
            extent,
        );

        let handle = BitmapHandle(Arc::new(Texture {
            recycle: None,
            _live: Some(crate::perf_counters::LiveBitmap::new(&texture)),
            texture,
            repeating_linear: Default::default(),
            repeating_nearest: Default::default(),
            clamped_linear: Default::default(),
            clamped_nearest: Default::default(),
            copy_count: Cell::new(0),
            id: Texture::new_id(),
            version: Default::default(),
        }));

        Ok(handle)
    }

    #[instrument(level = "debug", skip_all)]
    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        mut region: PixelRegion,
    ) -> Result<(), BitmapError> {
        ruffle_render::held::let_go(self);
        if region.width() == 0 || region.height() == 0 {
            // Nothing to do. It's important to bail out now, as the
            // write_texture call panics when the source buffer is of zero size.
            return Ok(());
        }

        // AQW build: the last frame may still read this texture (see `crate::present`).
        self.ensure_presented();
        let texture = as_texture(handle);
        texture.written();

        let mut bitmap = bitmap.to_rgba();
        if self.clamp_bitmap(&mut bitmap) {
            // If we're updating a resized texture, just redo the whole thing.
            // We can't trivially map pixel regions as we use a filter to resize.
            region = PixelRegion::for_whole_size(bitmap.width(), bitmap.height());
        }

        let extent = wgpu::Extent3d {
            width: region.width(),
            height: region.height(),
            depth_or_array_layers: 1,
        };

        self.active_frame.submit_direct(&self.descriptors);
        let _upload_timer =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::UPLOAD);
        self.descriptors.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: region.x_min,
                    y: region.y_min,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &bitmap.data()[(region.y_min * texture.texture.width() * 4) as usize
                ..(region.y_max * texture.texture.width() * 4) as usize],
            wgpu::TexelCopyBufferLayout {
                offset: (region.x_min * 4) as wgpu::BufferAddress,
                bytes_per_row: Some(4 * texture.texture.width()),
                rows_per_image: None,
            },
            extent,
        );

        Ok(())
    }

    #[instrument(level = "debug", skip_all)]
    fn holds_draws(&self) -> bool {
        true
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        ruffle_render::held::let_go(self);
        // AQW build: the last frame may still read this texture (see `crate::present`).
        self.ensure_presented();
        crate::perf_counters::inc(crate::perf_counters::OFFSCREEN);
        let texture = as_texture(&handle);
        texture.written();

        let extent = wgpu::Extent3d {
            width: texture.texture.width(),
            height: texture.texture.height(),
            depth_or_array_layers: 1,
        };

        let mut target = TextureTarget {
            size: extent,
            texture: texture.texture.clone(),
            format: wgpu::TextureFormat::Rgba8Unorm,
            buffer: None,
        };

        let frame_output = target
            .get_next_texture()
            .expect("TextureTargetFrame.get_next_texture is infallible");

        let surface = Surface::new(
            &self.descriptors,
            quality,
            texture.texture.width(),
            texture.texture.height(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        surface.draw_commands_and_copy_to(
            frame_output.view(),
            RenderTargetMode::FreshWithTexture(target.get_texture()),
            &self.descriptors,
            &mut self.active_frame.staging_belt,
            &self.dynamic_transforms,
            &mut self
                .profiler
                .scope("Offscreen commands", &mut self.active_frame.command_encoder),
            &self.meshes,
            commands,
            LayerRef::Current,
            &mut self.offscreen_texture_pool,
        );

        self.active_frame.maybe_flush(&self.descriptors);
        Some(self.make_queue_sync_handle(target, None, handle, bounds))
    }

    fn is_filter_supported(&self, filter: &Filter) -> bool {
        filter_supported(filter)
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        source_point: (u32, u32),
        source_size: (u32, u32),
        destination: BitmapHandle,
        dest_point: (i32, i32),
        filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        ruffle_render::held::let_go(self);
        // AQW build: the last frame may still read these textures (see `crate::present`).
        self.ensure_presented();
        let source_texture = as_texture(&source);
        let dest_texture = as_texture(&destination);
        dest_texture.written();

        let copy_area = PixelRegion::for_whole_size(
            dest_texture.texture.width(),
            dest_texture.texture.height(),
        );

        let target = TextureTarget {
            size: wgpu::Extent3d {
                width: dest_texture.texture.width(),
                height: dest_texture.texture.height(),
                depth_or_array_layers: 1,
            },
            texture: dest_texture.texture.clone(),
            format: wgpu::TextureFormat::Rgba8Unorm,
            buffer: None,
        };

        let applied_filter = self.descriptors.filters.apply(
            &self.descriptors,
            &mut self.active_frame.command_encoder,
            &mut self.offscreen_texture_pool,
            &mut self.active_frame.staging_belt,
            FilterSource {
                texture: &source_texture.texture,
                point: source_point,
                size: source_size,
            },
            filter,
        );

        let (dest_x, dest_y) = dest_point;

        let src_offset_x = dest_x.min(0).unsigned_abs();
        let src_offset_y = dest_y.min(0).unsigned_abs();

        let final_dest_x = dest_x.max(0) as u32;
        let final_dest_y = dest_y.max(0) as u32;

        let available_width = applied_filter.width().saturating_sub(src_offset_x);
        let available_height = applied_filter.height().saturating_sub(src_offset_y);
        let dest_available_width = dest_texture.texture.width().saturating_sub(final_dest_x);
        let dest_available_height = dest_texture.texture.height().saturating_sub(final_dest_y);

        let copy_width = available_width.min(dest_available_width);
        let copy_height = available_height.min(dest_available_height);

        if copy_width == 0 || copy_height == 0 {
            return None;
        }

        self.active_frame.command_encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: applied_filter.color_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: src_offset_x,
                    y: src_offset_y,
                    z: 0,
                },
                aspect: Default::default(),
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dest_texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: final_dest_x,
                    y: final_dest_y,
                    z: 0,
                },
                aspect: Default::default(),
            },
            wgpu::Extent3d {
                width: copy_width,
                height: copy_height,
                depth_or_array_layers: 1,
            },
        );

        self.active_frame.maybe_flush(&self.descriptors);
        Some(self.make_queue_sync_handle(target, None, destination, copy_area))
    }

    fn compile_pixelbender_shader(
        &mut self,
        shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, BitmapError> {
        self.compile_pixelbender_shader_impl(shader)
    }

    fn run_pixelbender_shader(
        &mut self,
        shader: PixelBenderShaderHandle,
        arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, BitmapError> {
        ruffle_render::held::let_go(self);
        // AQW build: it writes textures the last frame may still read (see `crate::present`).
        self.ensure_presented();
        let output_channels = shader
            .0
            .parsed_shader()
            .output_channels()
            .expect("No output parameter");
        let has_padding = output_channels == 3;

        let texture_format =
            crate::pixel_bender::temporary_texture_format_for_channels(output_channels as u32);

        let target_handle = match target {
            PixelBenderTarget::Bitmap(handle) => {
                // AQW build: drawn into by the shader (see `Texture::written`).
                as_texture(handle).written();
                handle.clone()
            }
            PixelBenderTarget::Bytes { width, height } => {
                let extent = wgpu::Extent3d {
                    width: *width,
                    height: *height,
                    depth_or_array_layers: 1,
                };
                // FIXME - cache this texture somehow. We might also want to consider using
                // a compute shader
                let texture_label = create_debug_label!("Temporary pixelbender output texture");
                let texture = self
                    .descriptors
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: texture_label.as_deref(),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: texture_format,
                        view_formats: &[texture_format],
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                    });
                BitmapHandle(Arc::new(Texture {
                    recycle: None,
                    _live: Some(crate::perf_counters::LiveBitmap::new(&texture)),
                    texture,
                    repeating_linear: Default::default(),
                    repeating_nearest: Default::default(),
                    clamped_linear: Default::default(),
                    clamped_nearest: Default::default(),
                    copy_count: Cell::new(0),
                    id: Texture::new_id(),
                    version: Default::default(),
                }))
            }
        };

        let target_texture = as_texture(&target_handle);

        let extent = wgpu::Extent3d {
            width: target_texture.texture.width(),
            height: target_texture.texture.height(),
            depth_or_array_layers: 1,
        };

        let copy_dimensions = BufferDimensions::new(
            target_texture.texture.width() as usize,
            target_texture.texture.height() as usize,
            target_texture.texture.format(),
        );
        let buffer_info = Some(TextureBufferInfo {
            buffer: MaybeOwnedBuffer::Borrowed(
                self.offscreen_buffer_pool
                    .take(&self.descriptors, copy_dimensions.clone()),
                copy_dimensions,
            ),
            copy_area: PixelRegion::for_whole_size(
                target_texture.texture.width(),
                target_texture.texture.height(),
            ),
        });

        let mut texture_target = TextureTarget {
            size: extent,
            texture: target_texture.texture.clone(),
            format: target_texture.texture.format(),
            buffer: buffer_info,
        };

        let frame_output = texture_target
            .get_next_texture()
            .expect("TextureTargetFrame.get_next_texture is infallible");

        run_pixelbender_shader_impl(
            &self.descriptors,
            shader,
            ShaderMode::ShaderJob,
            arguments,
            &target_texture.texture,
            &mut self.active_frame.command_encoder,
            Some(wgpu::RenderPassColorAttachment {
                view: frame_output.view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            }),
            1,
            // When running a standalone shader, we always process the entire image
            &FilterSource::for_entire_texture(&target_texture.texture),
        )?;

        let index =
            self.active_frame
                .submit_for_target(&self.descriptors, &texture_target, frame_output);

        let sync_handle = self.make_queue_sync_handle(
            texture_target,
            index,
            target_handle,
            PixelRegion::for_whole_size(extent.width, extent.height),
        );

        match target {
            PixelBenderTarget::Bitmap(_) => Ok(PixelBenderOutput::Bitmap(sync_handle)),
            PixelBenderTarget::Bytes { width, .. } => {
                let mut output = None;
                self.resolve_sync_handle(
                    sync_handle,
                    Box::new(|raw_pixels, buffer_width| {
                        let width = *width as usize;

                        if buffer_width as usize
                            != width * output_channels * std::mem::size_of::<f32>()
                        {
                            let mut new_pixels = Vec::new();
                            for row in raw_pixels.chunks(buffer_width as usize) {
                                let actual_row = &row[0..(width * std::mem::size_of::<[f32; 4]>())];

                                for pixel in actual_row
                                    .as_chunks::<{ std::mem::size_of::<[f32; 4]>() }>()
                                    .0
                                {
                                    if has_padding {
                                        // Take the first three channels
                                        new_pixels.extend_from_slice(
                                            &pixel[0..(3 * std::mem::size_of::<f32>())],
                                        );
                                    } else {
                                        // Copy the pixel as-is
                                        new_pixels.extend_from_slice(pixel);
                                    }
                                }
                            }
                            output = Some(new_pixels);
                        } else {
                            output = Some(raw_pixels.to_vec());
                        };
                    }),
                )?;
                Ok(PixelBenderOutput::Bytes(output.unwrap()))
            }
        }
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, BitmapError> {
        let width = width.get();
        let height = height.get();

        if width > self.descriptors.limits.max_texture_dimension_2d
            || height > self.descriptors.limits.max_texture_dimension_2d
        {
            return Err(BitmapError::TooLarge);
        }

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let texture_label = create_debug_label!("Bitmap");
        // AQW build: only cacheAsBitmap uses this; those pictures are remade whenever their
        // object changes size and freed with it, so they get GPU memory of their own, and a
        // freed one of the same size is reused (`TextureRecycler`). Its old picture doesn't
        // matter: a cache redraw clears or overwrites the whole texture.
        let recycled = self.cab_recycler.take(width, height);
        crate::perf_counters::inc(if recycled.is_some() {
            crate::perf_counters::CAB_TEXTURE_REUSED
        } else {
            crate::perf_counters::CAB_TEXTURE_NEW
        });
        let texture = match recycled {
            Some(texture) => texture,
            None => crate::texture_kind(crate::TextureKind::Cached, || {
                self.create_texture_making_room(&wgpu::TextureDescriptor {
                    label: texture_label.as_deref(),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC,
                })
            })
            .ok_or(BitmapError::TooLarge)?,
        };
        Ok(BitmapHandle(Arc::new(Texture {
            recycle: Some(self.cab_recycler.clone()),
            _live: Some(crate::perf_counters::LiveBitmap::new_cab(&texture)),
            texture,
            repeating_linear: Default::default(),
            repeating_nearest: Default::default(),
            clamped_linear: Default::default(),
            clamped_nearest: Default::default(),
            copy_count: Cell::new(0),
            id: Texture::new_id(),
            version: Default::default(),
        })))
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), ruffle_render::error::Error> {
        ruffle_render::held::let_go(self);
        let handle = Box::<dyn Any>::downcast::<QueueSyncHandle>(handle).unwrap();
        handle.capture(with_rgba, &mut self.active_frame);
        Ok(())
    }
}

pub async fn request_adapter_and_device(
    backend: wgpu::Backends,
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    power_preference: wgpu::PowerPreference,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Error> {
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference,
        compatible_surface: surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }).await
        .map_err(|_e| {
            let names = get_backend_names(backend);
            if names.is_empty() {
                "Ruffle requires hardware acceleration, but no compatible graphics device was found (no backend provided?)".to_string()
            } else if cfg!(target_vendor = "apple") {
                "Ruffle does not support OpenGL on macOS/iOS.".to_string()
            } else {
                format!("Ruffle requires hardware acceleration, but no compatible graphics device was found supporting {}", format_list(&names, "or"))
            }
        })?;

    let (device, queue) = request_device(&adapter).await?;
    crate::gpu_oom::install_error_handler(&device);
    Ok((adapter, device, queue))
}

// We try to request the highest limits we can get away with
async fn request_device(
    adapter: &wgpu::Adapter,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    // We start off with the lowest limits we actually need - basically GL-ES 3.0
    let mut limits = wgpu::Limits::downlevel_webgl2_defaults();
    // Then we increase parts of it to the maximum supported by the adapter, to take advantage of
    // more powerful hardware or capabilities
    limits = limits.using_resolution(adapter.limits());
    limits = limits.using_alignment(adapter.limits());
    limits.max_uniform_buffer_binding_size = adapter.limits().max_uniform_buffer_binding_size;
    limits.max_inter_stage_shader_variables = adapter.limits().max_inter_stage_shader_variables;
    // AQW build: what `filters::blur_sums` needs (nothing where there are no compute shaders).
    let has = adapter.limits();
    limits.max_compute_workgroup_storage_size = has.max_compute_workgroup_storage_size;
    limits.max_compute_invocations_per_workgroup = has.max_compute_invocations_per_workgroup;
    limits.max_compute_workgroup_size_x = has.max_compute_workgroup_size_x;
    limits.max_compute_workgroup_size_y = has.max_compute_workgroup_size_y;
    limits.max_compute_workgroup_size_z = has.max_compute_workgroup_size_z;
    limits.max_compute_workgroups_per_dimension = has.max_compute_workgroups_per_dimension;
    limits.max_storage_buffers_per_shader_stage = has.max_storage_buffers_per_shader_stage.min(2);
    // (And `surface::piles`: a page of layers is a texture. D3D12 has 128 at least.)
    limits.max_sampled_textures_per_shader_stage =
        has.max_sampled_textures_per_shader_stage.clamp(16, 48);
    limits.max_storage_textures_per_shader_stage = has.max_storage_textures_per_shader_stage.min(1);
    limits.max_storage_buffer_binding_size = has.max_storage_buffer_binding_size;
    // This will be a default limit in a future wgpu version (down from 8).
    // It's required for some WebGL devices to be supported.
    limits.max_color_attachments = 4;

    let mut features = Default::default();

    let optional_features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        | wgpu::Features::TEXTURE_COMPRESSION_BC
        | wgpu::Features::FLOAT32_FILTERABLE
        | GpuProfiler::ALL_WGPU_TIMER_FEATURES;

    features |= optional_features & adapter.features();

    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: features,
            required_limits: limits,
            // AQW build: smaller GPU memory blocks (8-64 MB instead of 128-256 MB). Textures
            // come and go all the time in AQW (layers, cached bitmaps, filters) and left the big
            // blocks mostly empty: 6-10 GB reserved for ~2 GB used after a session.
            // `RUFFLE_GPU_MEMORY_HINTS=performance` restores the old block sizes.
            memory_hints: if std::env::var("RUFFLE_GPU_MEMORY_HINTS")
                .is_ok_and(|v| v.eq_ignore_ascii_case("performance"))
            {
                wgpu::MemoryHints::Performance
            } else {
                wgpu::MemoryHints::MemoryUsage
            },
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
}

/// The filters this backend applies (`RenderBackend::is_filter_supported`; needs nothing of
/// the backend, see `crate::render_thread`).
pub fn filter_supported(filter: &Filter) -> bool {
    matches!(
        filter,
        Filter::BlurFilter(_)
            | Filter::GlowFilter(_)
            | Filter::DropShadowFilter(_)
            | Filter::ColorMatrixFilter(_)
            | Filter::ShaderFilter(_)
            | Filter::BevelFilter(_)
            | Filter::DisplacementMapFilter(_)
            | Filter::GradientGlowFilter(_)
    )
}

/// Determines how we choose our frame buffer
#[derive(Clone)]
pub enum RenderTargetMode {
    // Construct a new frame buffer, clearng it with the provided color.
    // This is used when rendering to the actual display,
    // or when applying a filter. In both cases, we have a fixed background color,
    // and don't need to blend with anything else
    FreshWithColor(wgpu::Color),
    // Construct a new frame buffer, cleared with an existing texture.
    // we will blend with the previous contents of the texture.
    // This is used in `render_offscreen`, as we need to blend with the previous
    // contents of our `BitmapData` texture
    FreshWithTexture(wgpu::Texture),
    // Use the provided texture as our frame buffer, and clear it with the given color.
    ExistingWithColor(wgpu::Texture, wgpu::Color),
    // AQW build: use the provided (single-sampled) texture, and draw over what's in it.
    ExistingAsIs(wgpu::Texture),
}

impl RenderTargetMode {
    pub fn color(&self) -> Option<wgpu::Color> {
        match self {
            RenderTargetMode::FreshWithColor(color) => Some(*color),
            RenderTargetMode::FreshWithTexture(_) => None,
            RenderTargetMode::ExistingWithColor(_, color) => Some(*color),
            RenderTargetMode::ExistingAsIs(_) => None,
        }
    }
}

/// AQW build: `RenderBackend::create_empty_texture`'s texture, made without the backend: the
/// render thread's proxy makes a cached object's texture itself, while a picture is being
/// recorded (see `crate::render_thread`). One attempt: `None` if the GPU is out of memory
/// (the backend then frees idle textures and tries again, as it does without the thread).
pub(crate) fn empty_texture_apart(
    descriptors: &Descriptors,
    width: u32,
    height: u32,
) -> Option<BitmapHandle> {
    // (As `create_empty_texture` and `create_texture_making_room`.)
    let texture_label = create_debug_label!("Bitmap");
    let texture = crate::texture_kind(crate::TextureKind::Cached, || {
        let scope = descriptors
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = crate::perf_counters::timers::time(
            crate::perf_counters::timers::TEXTURE_CREATE,
            || {
                descriptors.device.create_texture(&wgpu::TextureDescriptor {
                    label: texture_label.as_deref(),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC,
                })
            },
        );
        (!crate::aqw_out_of_memory(scope)).then_some(texture)
    })?;
    Some(BitmapHandle(Arc::new(Texture {
        _live: Some(crate::perf_counters::LiveBitmap::new_cab(&texture)),
        texture,
        repeating_linear: Default::default(),
        repeating_nearest: Default::default(),
        clamped_linear: Default::default(),
        clamped_nearest: Default::default(),
        copy_count: Cell::new(0),
        id: Texture::new_id(),
        version: Default::default(),
        // Turu: not reused: the backend's `TextureRecycler` is out of reach here.
        recycle: None,
    })))
}

/// AQW build: what `crate::shape_uploads::upload_shape` asks the backend for.
pub(crate) struct BackendUploadHost<'a, T: RenderTarget> {
    pub(crate) backend: &'a mut WgpuRenderBackend<T>,
    pub(crate) source: &'a dyn BitmapSource,
}

impl<T: RenderTarget> crate::shape_uploads::UploadHost for BackendUploadHost<'_, T> {
    fn bitmap_fill(
        &mut self,
        bitmap: ruffle_render::tessellator::Bitmap,
    ) -> Option<crate::mesh::PendingDrawType> {
        crate::mesh::PendingDrawType::bitmap(bitmap, self.source, self.backend)
    }

    fn make_room(&mut self) -> crate::shape_uploads::Room {
        // Turu: (at most once a second, see there.)
        if !crate::gpu_oom::should_make_room() {
            return crate::shape_uploads::Room::None;
        }
        tracing::warn!(
            target: "ruffle_aqw_perf",
            "GPU out of memory for a shape; freeing idle textures and retrying"
        );
        // (The last frame may hold the textures let go of here until it is submitted.)
        self.backend.ensure_presented();
        self.backend.free_idle_textures();
        crate::shape_uploads::Room::Made
    }
}

pub struct ActiveFrame {
    pub staging_belt: wgpu::util::StagingBelt,
    pub command_encoder: wgpu::CommandEncoder,
    draws_since_flush: u32,
    /// AQW build: frames submitted to the GPU and possibly not finished yet (shared with the
    /// present thread's jobs, see `submit_for_target`).
    in_flight: Arc<std::sync::Mutex<std::collections::VecDeque<SubmissionIndex>>>,
    /// AQW build: the thread frames are submitted from, if any (see `crate::present`), and
    /// the ticket of the frame handed to it and not known to be submitted yet (see
    /// `ensure_presented`).
    present: Option<Arc<crate::present::PresentThread>>,
    pending: Option<u64>,
    /// AQW build: all the time spent in `ensure_presented`'s wait so far (see
    /// `RenderBackend::waited_micros`).
    waited_micros: u64,
    /// AQW build: new shapes' uploads, recorded apart from the frame and submitted ahead of
    /// it (see `crate::shape_uploads`; off by default).
    uploads: Option<crate::shape_uploads::SharedUploader>,
}

/// AQW build: whether a picture is recorded while the present thread still finishes and
/// submits the last one (see `WgpuRenderBackend::submit_frame`). `RUFFLE_NO_RECORD_AHEAD`
/// waits for it first, for comparisons.
fn record_ahead() -> bool {
    static AHEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var_os("RUFFLE_NO_RECORD_AHEAD").is_none())
}

impl ActiveFrame {
    const MAX_DRAWS_PER_FLUSH: u32 = 100;

    pub fn new(descriptors: &Descriptors) -> Self {
        Self {
            command_encoder: descriptors
                .device
                .create_command_encoder(&Default::default()),
            staging_belt: wgpu::util::StagingBelt::new(descriptors.device.clone(), 65536),
            draws_since_flush: 0,
            in_flight: Default::default(),
            present: None,
            pending: None,
            waited_micros: 0,
            uploads: None,
        }
    }

    /// AQW build: waits until the frame handed to the present thread has been submitted (see
    /// `crate::present`): before anything that writes GPU memory the frame may read, submits
    /// work of its own, or recalls the staging belt (its buffers are the frame's: recalled
    /// first, they'd be mapped when the frame is submitted, a fatal error). Every submit of
    /// this frame waits here itself. The next frame may be recorded meanwhile, its buffers
    /// still open: only the submitted frame's are closed, so only those are recalled. The wait
    /// is timed as `present_wait`.
    pub fn ensure_presented(&mut self) {
        if let (Some(present), Some(ticket)) = (&self.present, self.pending.take()) {
            let started = std::time::Instant::now();
            present.wait_for(ticket);
            crate::perf_counters::timers::add_micros(
                crate::perf_counters::timers::PRESENT_WAIT,
                started.elapsed().as_micros() as u64,
            );
            self.staging_belt.recall();
            // (With the recall: the frame's upkeep, not the work of whoever got here first.)
            self.waited_micros += started.elapsed().as_micros() as u64;
        }
    }

    /// Finishes and submits the frame. AQW build: with a present thread, and a target that
    /// allows it, that happens on the thread (see `crate::present`): then there's no index
    /// yet, and the staging belt is recalled once it's done (see `ensure_presented`).
    pub fn submit_for_target<T: RenderTarget>(
        &mut self,
        descriptors: &Arc<Descriptors>,
        target: &T,
        frame: T::Frame,
    ) -> Option<SubmissionIndex> {
        self.ensure_presented();
        self.draws_since_flush = 0;
        self.staging_belt.finish();
        let draw_encoder = std::mem::replace(
            &mut self.command_encoder,
            descriptors
                .device
                .create_command_encoder(&Default::default()),
        );
        // AQW build: the new shapes' uploads go ahead of the frame (see `shape_uploads`).
        let uploads = crate::shape_uploads::take(&self.uploads);
        use crate::perf_counters::timers;
        let frame = match &self.present {
            Some(present) => match target.submit_later(&descriptors.device, frame) {
                Ok(submit) => {
                    let encoders = crate::shape_uploads::ahead_of(
                        uploads,
                        crate::segments::take_all(draw_encoder),
                    );
                    let descriptors = descriptors.clone();
                    let in_flight = self.in_flight.clone();
                    let job = move || {
                        let command_buffers = timers::time(timers::PRESENT_FINISH, || {
                            crate::segments::finish_encoders(encoders)
                        });
                        let index = timers::time(timers::PRESENT_SUBMIT, || {
                            submit(&descriptors.queue, command_buffers)
                        });
                        Self::limit_in_flight(
                            &descriptors,
                            &in_flight,
                            index,
                            timers::PRESENT_GPU_WAIT,
                        );
                    };
                    self.pending = Some(present.run(Box::new(job)));
                    return None;
                }
                Err(frame) => frame,
            },
            None => frame,
        };
        let command_buffers = timers::time(timers::FINISH, || match uploads {
            // Turu: in batches (see `segments::SEGMENTS_PER_SUBMIT`).
            Some(uploads) => crate::segments::finish_in_batches(
                descriptors,
                crate::shape_uploads::ahead_of(
                    Some(uploads),
                    crate::segments::take_all(draw_encoder),
                ),
            ),
            None => crate::segments::finish_all(descriptors, draw_encoder),
        });
        let index = timers::time(timers::SUBMIT, || {
            // AQW build: (with the render thread: see `render_thread::submitting`.)
            let _gate = crate::render_thread::submitting();
            target.submit(
                &descriptors.device,
                &descriptors.queue,
                command_buffers,
                frame,
            )
        });
        self.staging_belt.recall();
        Self::limit_in_flight(
            descriptors,
            &self.in_flight,
            index.clone(),
            timers::GPU_WAIT,
        );
        Some(index)
    }

    /// AQW build: when the GPU is the bottleneck (2000+ passes of full-screen layers),
    /// nothing made the CPU wait for it, so submitted frames queued up without limit, and
    /// so did everything they hold (process memory grew ~90 MB/s). Keep at most
    /// MAX_FRAMES_IN_FLIGHT frames queued, like games do; this never delays a frame the
    /// GPU keeps up with, and shortens the queue (latency) when it doesn't. The wait is timed
    /// as `wait_timer` (`GPU_WAIT`, or `PRESENT_GPU_WAIT` on the present thread).
    fn limit_in_flight(
        descriptors: &Descriptors,
        in_flight: &std::sync::Mutex<std::collections::VecDeque<SubmissionIndex>>,
        index: SubmissionIndex,
        wait_timer: usize,
    ) {
        use crate::perf_counters::timers;
        const MAX_FRAMES_IN_FLIGHT: usize = 2;
        let mut in_flight = in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        in_flight.push_back(index);
        while in_flight.len() > MAX_FRAMES_IN_FLIGHT {
            let oldest = in_flight.pop_front().expect("queue is not empty");
            let start = std::time::Instant::now();
            timers::time(wait_timer, || {
                let _ = descriptors.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(oldest),
                    timeout: Some(std::time::Duration::from_secs(2)),
                });
            });
            crate::perf_counters::add(
                crate::perf_counters::GPU_WAIT_MS,
                start.elapsed().as_millis() as u32,
            );
        }
    }

    pub fn submit_direct(&mut self, descriptors: &Descriptors) -> SubmissionIndex {
        self.ensure_presented();
        self.draws_since_flush = 0;
        self.staging_belt.finish();
        let draw_encoder = std::mem::replace(
            &mut self.command_encoder,
            descriptors
                .device
                .create_command_encoder(&Default::default()),
        );
        // AQW build: the new shapes' uploads go ahead of the frame (see `shape_uploads`).
        let command_buffers = match crate::shape_uploads::take(&self.uploads) {
            // Turu: in batches (see `segments::SEGMENTS_PER_SUBMIT`).
            Some(uploads) => crate::segments::finish_in_batches(
                descriptors,
                crate::shape_uploads::ahead_of(
                    Some(uploads),
                    crate::segments::take_all(draw_encoder),
                ),
            ),
            None => crate::segments::finish_all(descriptors, draw_encoder),
        };
        let index = {
            // AQW build: (with the render thread: see `render_thread::submitting`.)
            let _gate = crate::render_thread::submitting();
            descriptors.queue.submit(command_buffers)
        };
        self.staging_belt.recall();
        index
    }

    pub fn maybe_flush(&mut self, descriptors: &Descriptors) {
        // [NA] This is kind of a hack.
        // If we do "too much" during one frame, the submission ends up being way too large and goes OutOfMemory.
        // What it is that we're OOMing on is likely buffers and temporary textures and such from render_offscreen
        // Hard to track that though... so let's just flush it out if we do more than X draws per frame
        self.draws_since_flush += 1;

        if self.draws_since_flush > Self::MAX_DRAWS_PER_FLUSH {
            self.submit_direct(descriptors);
        }
    }
}

/// AQW build: the sizes of every bitmap a batch of shapes fills with, looked up up front so
/// tessellation (which only needs `bitmap_size`) can run on worker threads.
pub(crate) enum BitmapSizes {
    Empty,
    One(u16, Option<ruffle_render::bitmap::BitmapSize>),
    Many(std::collections::HashMap<u16, Option<ruffle_render::bitmap::BitmapSize>>),
}

/// AQW build: a shape tessellated on the thread pool (see `RenderBackend::start_shapes`):
/// what `upload_shape` needs, and how long it took (for the log).
pub(crate) struct Tessellated {
    pub(crate) id: swf::CharacterId,
    pub(crate) bounds: swf::Rectangle<swf::Twips>,
    pub(crate) mesh: Tessellation,
    /// How long tessellating it took.
    pub(crate) micros: u64,
}

/// What a worker made of a shape.
pub(crate) enum Tessellation {
    /// To be uploaded by whoever wants it.
    Mesh(ruffle_render::tessellator::Mesh),
    /// Uploaded by the worker (see `WorkerUploads`); its vertex and index counts.
    Uploaded(UploadedMesh, (usize, usize)),
}

/// A mesh uploaded by a worker, on its way to the thread that draws.
pub(crate) struct UploadedMesh(pub(crate) Mesh);

// SAFETY: `WorkerUploads::upload` makes these, of meshes without bitmap fills only. Such a mesh
// is made of wgpu objects, arena slices (behind the arena's mutex) and counters, all of which
// are `Send`; what isn't is in a bitmap fill: the bitmap's handle and its lazily made bind group.
unsafe impl Send for UploadedMesh {}

/// With shapes uploaded apart from the picture (see `crate::shape_uploads`), the worker that
/// tessellated a shape uploads it too: the copies are in the uploader's encoder before the
/// shape is received, so before it can be drawn with. `None` once the backend is gone: no
/// worker may use the device after that.
#[derive(Clone, Default)]
struct WorkerUploads(
    Arc<std::sync::RwLock<Option<(crate::shape_uploads::SharedUploader, Arc<Descriptors>)>>>,
);

impl WorkerUploads {
    fn set(&self, uploads: Option<(crate::shape_uploads::SharedUploader, Arc<Descriptors>)>) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = uploads;
    }

    /// `mesh`, uploaded if that can be done here. If the GPU is out of memory it can't: only
    /// the backend can make room, and so it's tessellated `again` for it.
    fn upload(
        &self,
        bounds: &swf::Rectangle<swf::Twips>,
        mesh: ruffle_render::tessellator::Mesh,
        again: impl FnOnce() -> ruffle_render::tessellator::Mesh,
    ) -> Tessellation {
        /// Notes that room was asked for.
        struct Worker(bool);

        impl crate::shape_uploads::UploadHost for Worker {
            fn bitmap_fill(
                &mut self,
                _: ruffle_render::tessellator::Bitmap,
            ) -> Option<crate::mesh::PendingDrawType> {
                unreachable!("shapes with bitmap fills aren't uploaded by workers")
            }

            fn make_room(&mut self) -> crate::shape_uploads::Room {
                // Turu: without `gpu_oom::should_make_room`, whose one go a second is for the
                // backend: used up here, it would free nothing and the shape stay empty.
                self.0 = true;
                crate::shape_uploads::Room::Elsewhere
            }
        }

        use ruffle_render::tessellator::DrawType;
        // (Held until it's uploaded: see `set`.)
        let uploads = self.0.read().unwrap_or_else(|e| e.into_inner());
        let bitmaps = || {
            mesh.draws
                .iter()
                .any(|d| matches!(d.draw_type, DrawType::Bitmap(_)))
        };
        let Some((uploader, descriptors)) = uploads.as_ref().filter(|_| !bitmaps()) else {
            return Tessellation::Mesh(mesh);
        };
        let size = mesh_size(&mesh);
        let mut host = Worker(false);
        let uploaded = crate::shape_uploads::upload_shape(
            uploader,
            descriptors,
            bounds.clone(),
            mesh,
            &mut host,
        );
        if host.0 {
            return Tessellation::Mesh(again());
        }
        Tessellation::Uploaded(UploadedMesh(uploaded), size)
    }
}

/// `RUFFLE_NO_WORKER_UPLOADS`: the shapes made by workers are uploaded by the thread that wants
/// them (for comparisons).
fn worker_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_WORKER_UPLOADS").is_none())
}

fn mesh_size(mesh: &ruffle_render::tessellator::Mesh) -> (usize, usize) {
    mesh.draws.iter().fold((0, 0), |(vertices, indices), draw| {
        (vertices + draw.vertices.len(), indices + draw.indices.len())
    })
}

impl Tessellated {
    /// Its vertex and index counts (for the log).
    fn size(&self) -> (usize, usize) {
        match &self.mesh {
            Tessellation::Mesh(mesh) => mesh_size(mesh),
            Tessellation::Uploaded(_, size) => *size,
        }
    }
}

// These are monotonically assigned local job numbers.
type Tickets = fnv::FnvHashSet<u64>;

/// During a collect call the running set can only shrink. A wait list is
/// nonempty exactly while its first unfinished ticket is still running.
/// Finished and unrelated tickets are passed at most once, in any result
/// order. The required and deadline-limited lists may share tickets.
struct ShapeWait<'a> {
    remaining: std::slice::Iter<'a, u64>,
    current: Option<u64>,
}

impl<'a> ShapeWait<'a> {
    fn new(tickets: &'a [u64], running: &Tickets) -> Self {
        let mut wait = Self {
            remaining: tickets.iter(),
            current: None,
        };
        wait.advance(running);
        wait
    }

    fn advance(&mut self, running: &Tickets) {
        self.current = if running.is_empty() {
            None
        } else {
            self.remaining.find(|id| running.contains(*id)).copied()
        };
    }

    #[inline]
    fn received(&mut self, ticket: u64, running: &Tickets) {
        if self.current == Some(ticket) {
            self.advance(running);
        }
    }
}

/// AQW build: shapes being tessellated on the thread pool: each sends its result here when
/// done; `running` are the tickets not received yet.
pub(crate) struct BackgroundShapes {
    sender: std::sync::mpsc::Sender<(u64, Tessellated)>,
    receiver: std::sync::mpsc::Receiver<(u64, Tessellated)>,
    running: Tickets,
    /// The shapes started with `start_needed` since the last `collect`: whoever takes one
    /// first makes it, a worker or `collect`.
    needed: Vec<Arc<std::sync::Mutex<Option<NeededShape>>>>,
    uploads: WorkerUploads,
}

impl Drop for BackgroundShapes {
    fn drop(&mut self) {
        // Waits for the uploads in progress, and lets no other begin.
        self.uploads.set(None);
    }
}

struct NeededShape {
    ticket: u64,
    shape: ruffle_render::backend::ShapeJob,
    sizes: BitmapSizes,
    scale: f32,
    stretch: Stretch,
    uploads: WorkerUploads,
}

impl NeededShape {
    fn make(self) -> (u64, Tessellated) {
        thread_local! {
            static TESSELLATOR: std::cell::RefCell<ShapeTessellator> =
                std::cell::RefCell::new(ShapeTessellator::new());
        }
        let start = std::time::Instant::now();
        // (Its parse, if it isn't held any more, is read here.)
        let shape = self.shape.shape();
        let tessellate = || {
            TESSELLATOR.with_borrow_mut(|tessellator| {
                let shape = (&*shape).into();
                tessellator.tessellate_shape_stretched(shape, &self.sizes, self.scale, self.stretch)
            })
        };
        let (id, bounds) = (shape.id, shape.shape_bounds.clone());
        let mesh = tessellate();
        let micros = start.elapsed().as_micros() as u64;
        let mesh = self.uploads.upload(&bounds, mesh, tessellate);
        (
            self.ticket,
            Tessellated {
                id,
                bounds,
                mesh,
                micros,
            },
        )
    }
}

/// Optional timing for large background batches. One report per batch, even if
/// jobs span several frames. These times overlap and are not a measure of stalls.
#[derive(Default)]
struct WorkerTimings {
    first: u64,
    jobs: usize,
    total: [std::time::Duration; 4],
    max: [std::time::Duration; 4],
}

impl WorkerTimings {
    fn for_batch(len: usize, first: u64) -> Option<Arc<std::sync::Mutex<Self>>> {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        (len >= 200 && *TRACE.get_or_init(|| std::env::var_os("RUFFLE_TRACE_SHAPES").is_some()))
            .then(|| {
                Arc::new(std::sync::Mutex::new(Self {
                    first,
                    ..Self::default()
                }))
            })
    }

    fn record(&mut self, stages: [std::time::Duration; 4]) {
        self.jobs += 1;
        for (i, time) in stages.into_iter().enumerate() {
            self.total[i] += time;
            self.max[i] = self.max[i].max(time);
        }
    }
}

impl Drop for WorkerTimings {
    fn drop(&mut self) {
        if self.jobs == 0 {
            return;
        }
        let mean = self.total.map(|t| t.as_secs_f64() * 1e6 / self.jobs as f64);
        let peak = self.max.map(|t| t.as_secs_f64() * 1e6);
        tracing::info!(
            target: "ruffle_aqw_perf",
            "shape workers {}: {} jobs, mean/max microseconds per job, queue {:.1}/{:.1}, read {:.1}/{:.1}, paths {:.1}/{:.1}, tessellate {:.1}/{:.1}",
            self.first, self.jobs,
            mean[0], peak[0], mean[1], peak[1], mean[2], peak[2], mean[3], peak[3],
        );
    }
}

impl BackgroundShapes {
    pub(crate) fn new() -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        Self {
            sender,
            receiver,
            running: Default::default(),
            uploads: WorkerUploads::default(),
            needed: Vec::new(),
        }
    }

    /// Workers upload the shapes they make through `uploads` from now on (see
    /// `WorkerUploads`).
    pub(crate) fn upload_on_workers(
        &mut self,
        uploads: Option<crate::shape_uploads::SharedUploader>,
        descriptors: &Arc<Descriptors>,
    ) {
        let uploads = uploads.filter(|_| worker_uploads());
        self.uploads
            .set(uploads.map(|uploads| (uploads, descriptors.clone())));
    }

    /// `RenderBackend::start_needed_shape`.
    pub(crate) fn start_needed(
        &mut self,
        ticket: u64,
        shape: ruffle_render::backend::ShapeJob,
        scale: f32,
        stretch: Stretch,
        source: &dyn BitmapSource,
    ) {
        let sizes = BitmapSizes::of_job(&shape, source);
        let slot = Arc::new(std::sync::Mutex::new(Some(NeededShape {
            ticket,
            shape,
            sizes,
            scale,
            stretch,
            uploads: self.uploads.clone(),
        })));
        self.running.insert(ticket);
        self.needed.push(slot.clone());
        let done = self.sender.clone();
        rayon::spawn(move || {
            let shape = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(shape) = shape {
                // (The receiver is gone only when the backend is.)
                let _ = done.send(shape.make());
            }
        });
    }

    /// `RenderBackend::start_shapes`.
    pub(crate) fn start(
        &mut self,
        jobs: Vec<(
            u64,
            ruffle_render::backend::ShapeJob,
            f32,
            Stretch,
            &dyn BitmapSource,
        )>,
    ) -> Vec<(u64, ruffle_render::backend::TessellatedShape)> {
        use std::time::Instant;

        let timing = jobs
            .first()
            .and_then(|job| WorkerTimings::for_batch(jobs.len(), job.0));
        self.running.reserve(jobs.len());
        for (ticket, shape, scale, stretch, source) in jobs {
            // (A lazy shape knows its bitmaps without its parse, which the worker gets.)
            let sizes = BitmapSizes::of_job(&shape, source);
            let done = self.sender.clone();
            let uploads = self.uploads.clone();
            self.running.insert(ticket);
            let run = move |trace: Option<(&std::sync::Mutex<WorkerTimings>, Instant)>| {
                let begin = trace.map(|_| Instant::now());
                let shape = shape.shape();
                let read = trace.map(|_| Instant::now());
                let distilled: DistilledShape = (&*shape).into();
                let id = distilled.id;
                let bounds = distilled.shape_bounds.clone();
                let start = Instant::now();
                let mesh = ShapeTessellator::new()
                    .tessellate_shape_stretched(distilled, &sizes, scale, stretch);
                let elapsed = start.elapsed();
                let micros = elapsed.as_micros() as u64;
                let mesh = uploads.upload(&bounds, mesh, || {
                    ShapeTessellator::new().tessellate_shape_stretched(
                        (&*shape).into(),
                        &sizes,
                        scale,
                        stretch,
                    )
                });
                // (The receiver is gone only when the backend is.)
                let _ = done.send((
                    ticket,
                    Tessellated {
                        id,
                        bounds,
                        mesh,
                        micros,
                    },
                ));
                // Send first. Tracing must never hold up delivery of this result.
                if let (Some((timing, queued)), Some(begin), Some(read)) = (trace, begin, read)
                    && let Ok(mut stats) = timing.lock()
                {
                    stats.record([begin - queued, read - begin, start - read, elapsed]);
                }
            };
            if let Some(timing) = &timing {
                let timing = Arc::clone(timing);
                let queued = Instant::now();
                rayon::spawn(move || run(Some((&timing, queued))));
            } else {
                // No extra clocks, reference counts or locks in ordinary worker jobs.
                rayon::spawn(move || run(None));
            }
        }
        Vec::new()
    }

    /// `RenderBackend::collect_shapes`.
    pub(crate) fn collect(
        &mut self,
        deadline: Option<std::time::Instant>,
        wait_for: &[u64],
        needed: &[u64],
    ) -> Vec<(u64, ruffle_render::backend::TessellatedShape)> {
        let start = std::time::Instant::now();
        let shapes = self;
        let mut done = Vec::new();
        let take = |running: &mut Tickets,
                    done: &mut Vec<(u64, ruffle_render::backend::TessellatedShape)>,
                    (ticket, shape): (u64, Tessellated)| {
            running.remove(&ticket);
            let (micros, (vertices, indices)) = (shape.micros, shape.size());
            let data = Box::new(shape);
            let shape = ruffle_render::backend::TessellatedShape {
                data,
                micros,
                vertices,
                indices,
            };
            done.push((ticket, shape));
        };
        while let Ok(received) = shapes.receiver.try_recv() {
            take(&mut shapes.running, &mut done, received);
        }
        // What no worker has begun yet is made here instead of waited for (the last first: the
        // workers take them from the front).
        for slot in std::mem::take(&mut shapes.needed).into_iter().rev() {
            let shape = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(shape) = shape {
                take(&mut shapes.running, &mut done, shape.make());
            }
        }
        // Advance each list only when its current ticket finishes. Restarting
        // from the front for each result made ordered room loads quadratic.
        let mut awaited = ShapeWait::new(wait_for, &shapes.running);
        let mut needed = ShapeWait::new(needed, &shapes.running);
        loop {
            let waiting_for_needed = needed.current.is_some();
            if !waiting_for_needed && awaited.current.is_none() {
                break;
            }
            let received = match deadline {
                Some(deadline) if !waiting_for_needed => {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        break;
                    }
                    shapes.receiver.recv_timeout(deadline - now).ok()
                }
                _ => shapes.receiver.recv().ok(),
            };
            match received {
                Some(received) => {
                    let ticket = received.0;
                    take(&mut shapes.running, &mut done, received);
                    awaited.received(ticket, &shapes.running);
                    needed.received(ticket, &shapes.running);
                }
                None => break,
            }
        }
        let micros = start.elapsed().as_micros() as u64;
        crate::perf_counters::timers::add_micros(crate::perf_counters::timers::SHAPES, micros);
        crate::perf_counters::timers::add_micros(
            crate::perf_counters::timers::SHAPE_TESSELLATE,
            micros,
        );
        done
    }
}

impl BitmapSizes {
    pub(crate) fn new(shapes: &[&swf::Shape], bitmap_source: &dyn BitmapSource) -> Self {
        let mut sizes = std::collections::HashMap::new();
        let mut add = |styles: &swf::ShapeStyles| {
            let fills = styles.fill_styles.iter();
            let lines = styles.line_styles.iter().map(|line| line.fill_style());
            for fill in fills.chain(lines) {
                if let swf::FillStyle::Bitmap { id, .. } = fill {
                    sizes
                        .entry(*id)
                        .or_insert_with(|| bitmap_source.bitmap_size(*id));
                }
            }
        };
        for shape in shapes {
            add(&shape.styles);
            for record in &shape.shape {
                if let swf::ShapeRecord::StyleChange(change) = record
                    && let Some(styles) = &change.new_styles
                {
                    add(styles);
                }
            }
        }
        Self::Many(sizes)
    }

    /// Of a shape that isn't parsed yet, or is.
    fn of_job(shape: &ruffle_render::backend::ShapeJob, source: &dyn BitmapSource) -> Self {
        use ruffle_render::backend::ShapeJob;
        match shape {
            ShapeJob::Parsed(shape) => Self::new(&[&**shape], source),
            ShapeJob::Lazy(lazy) => Self::of_ids(lazy.bitmap_ids(), source),
        }
    }

    /// Lazy shapes already have a deduplicated list. Keep the zero- and
    /// one-bitmap cases inline, including an unresolved bitmap.
    pub(crate) fn of_ids(ids: &[swf::CharacterId], bitmap_source: &dyn BitmapSource) -> Self {
        match ids {
            [] => Self::Empty,
            &[id] => Self::One(id, bitmap_source.bitmap_size(id)),
            _ => Self::Many(
                ids.iter()
                    .map(|id| (*id, bitmap_source.bitmap_size(*id)))
                    .collect(),
            ),
        }
    }
}

impl BitmapSource for BitmapSizes {
    fn bitmap_size(&self, id: u16) -> Option<ruffle_render::bitmap::BitmapSize> {
        match self {
            Self::One(key, size) if *key == id => *size,
            Self::Empty | Self::One(..) => None,
            Self::Many(sizes) => sizes.get(&id).copied().flatten(),
        }
    }

    fn bitmap_handle(&self, _id: u16, _renderer: &mut dyn RenderBackend) -> Option<BitmapHandle> {
        unreachable!("tessellation only asks for bitmap sizes")
    }
}

#[cfg(test)]
mod background_shapes_tests {
    use super::{BackgroundShapes, BitmapSizes, Tessellated};
    use ruffle_render::bitmap::{BitmapSize, BitmapSource};
    use std::time::{Duration, Instant};

    #[test]
    fn inline_sizes_respect_missing_and_unrelated_ids() {
        let source = BitmapSizes::One(
            7,
            Some(BitmapSize {
                width: 8,
                height: 13,
            }),
        );
        assert!(BitmapSizes::of_ids(&[], &source).bitmap_size(7).is_none());
        assert!(BitmapSizes::of_ids(&[3], &source).bitmap_size(3).is_none());
        for ids in [&[7][..], &[3, 7]] {
            let sizes = BitmapSizes::of_ids(ids, &source);
            let size = sizes.bitmap_size(7).unwrap();
            assert_eq!((size.width, size.height), (8, 13));
            assert!(sizes.bitmap_size(3).is_none());
            assert!(sizes.bitmap_size(5).is_none());
        }
    }

    fn result(ticket: u64) -> (u64, Tessellated) {
        let mesh = ruffle_render::tessellator::Mesh {
            draws: Vec::new(),
            gradients: Vec::new(),
        };
        let mesh = super::Tessellation::Mesh(mesh);
        (
            ticket,
            Tessellated {
                id: 0,
                bounds: Default::default(),
                mesh,
                micros: 0,
            },
        )
    }

    fn running(tickets: std::ops::Range<u64>) -> BackgroundShapes {
        let mut shapes = BackgroundShapes::new();
        shapes.running.extend(tickets);
        shapes
    }

    fn tickets(done: &[(u64, ruffle_render::backend::TessellatedShape)]) -> Vec<u64> {
        let mut tickets: Vec<u64> = done.iter().map(|(ticket, _)| *ticket).collect();
        tickets.sort_unstable();
        tickets
    }

    /// Sends `tickets`' results after `delay`, in order.
    fn send_later(shapes: &BackgroundShapes, tickets: Vec<u64>, delay: Duration) {
        let sender = shapes.sender.clone();
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            for ticket in tickets {
                let _ = sender.send(result(ticket));
            }
        });
    }

    #[test]
    fn wait_lists_match_full_membership_for_every_completion_order() {
        use super::{ShapeWait, Tickets};

        fn visit(order: &mut [u64], split: usize) {
            if split < order.len() {
                for i in split..order.len() {
                    order.swap(split, i);
                    visit(order, split + 1);
                    order.swap(split, i);
                }
                return;
            }

            // 9 is already complete, 4 belongs to another frame, and the
            // mask ticket 3 is also in the ordinary list. Include duplicates.
            let mut running: Tickets = order.iter().copied().collect();
            let ordinary = [9, 0, 0, 1, 3, 1];
            let masks = [3, 9, 2, 2];
            let mut awaited = ShapeWait::new(&ordinary, &running);
            let mut needed = ShapeWait::new(&masks, &running);
            for &id in order.iter() {
                assert_eq!(
                    awaited.current,
                    ordinary.iter().copied().find(|t| running.contains(t))
                );
                assert_eq!(
                    needed.current,
                    masks.iter().copied().find(|t| running.contains(t))
                );
                running.remove(&id);
                awaited.received(id, &running);
                needed.received(id, &running);
            }
            assert_eq!((awaited.current, needed.current), (None, None));
        }

        visit(&mut [0, 1, 2, 3, 4], 0);
    }

    #[test]
    fn waits_for_all_without_a_deadline() {
        let mut shapes = running(0..5);
        send_later(&shapes, (0..5).collect(), Duration::from_millis(30));
        let done = shapes.collect(None, &[0, 1, 2, 3, 4], &[]);
        assert_eq!(tickets(&done), [0, 1, 2, 3, 4]);
        assert!(shapes.running.is_empty());
    }

    #[test]
    fn a_deadline_leaves_the_unfinished_running() {
        let mut shapes = running(0..3);
        shapes.sender.send(result(0)).unwrap();
        shapes.sender.send(result(1)).unwrap();
        let start = Instant::now();
        let done = shapes.collect(Some(start + Duration::from_millis(30)), &[0, 1, 2], &[]);
        assert_eq!(tickets(&done), [0, 1]);
        assert!(start.elapsed() >= Duration::from_millis(30));
        assert!(shapes.running.contains(&2) && shapes.running.len() == 1);
        // The next frame gets it.
        shapes.sender.send(result(2)).unwrap();
        assert_eq!(tickets(&shapes.collect(None, &[], &[])), [2]);
    }

    #[test]
    fn a_needed_shape_is_waited_for_past_the_deadline() {
        let mut shapes = running(0..3);
        shapes.sender.send(result(0)).unwrap();
        send_later(&shapes, vec![2], Duration::from_millis(80));
        let start = Instant::now();
        let done = shapes.collect(Some(start + Duration::from_millis(10)), &[0, 1, 2], &[2]);
        // 2 was needed (and came after the deadline); 1 was not, and is left running.
        assert_eq!(tickets(&done), [0, 2]);
        assert!(start.elapsed() >= Duration::from_millis(80));
        assert!(shapes.running.contains(&1) && shapes.running.len() == 1);
    }

    #[test]
    fn tickets_that_are_not_running_are_not_waited_for() {
        let mut shapes = running(0..1);
        // 7 and 8 were never started (or are done already); 0 is running but not asked for.
        let start = Instant::now();
        let done = shapes.collect(None, &[7], &[8]);
        assert!(done.is_empty());
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(shapes.running.contains(&0));
    }

    #[test]
    fn another_frames_result_does_not_end_the_wait() {
        let mut shapes = running(0..3);
        // 0 is an earlier frame's (not waited for); it comes first.
        send_later(&shapes, vec![0, 1, 2], Duration::from_millis(30));
        let done = shapes.collect(None, &[1, 2], &[2]);
        assert_eq!(tickets(&done), [0, 1, 2]);
    }

    /// A room's first picture: thousands of new shapes whose results come in while the
    /// frame waits, in the order they were started. Asking the whole list after every result
    /// made this take the square of their number (30,000: minutes without optimizations).
    #[test]
    fn many_results_in_order_are_taken_quickly() {
        const COUNT: u64 = 30_000;
        let mut shapes = running(0..COUNT);
        let all: Vec<u64> = (0..COUNT).collect();
        send_later(&shapes, all.clone(), Duration::from_millis(50));
        let start = Instant::now();
        let done = shapes.collect(None, &all, &[]);
        assert_eq!(done.len() as u64, COUNT);
        assert!(shapes.running.is_empty());
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "took {:?}",
            start.elapsed()
        );
    }
}
