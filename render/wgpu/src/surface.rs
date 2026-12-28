pub(crate) mod commands;
pub(crate) mod pile_choice;
pub(crate) mod piles;
mod schedule;
pub(crate) mod still;
pub mod target;

use crate::backend::RenderTargetMode;
use crate::blend::ComplexBlend;
use crate::buffer_builder::BufferBuilder;
use crate::buffer_pool::TexturePool;
use crate::dynamic_transforms::DynamicTransforms;
use crate::filters::FilterSource;
use crate::mesh::Mesh;
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::commands::{AtlasPage, Chunk, CommandRenderer, DrawCommand, draw_chunks};
use crate::surface::target::PoolOrArcTexture;
use crate::utils::run_copy_pipeline;
use crate::utils::supported_sample_count;
use crate::{Descriptors, MaskState, Pipelines};
use ruffle_render::commands::CommandList;
use ruffle_render::pixel_bender_support::{ImageInputTexture, PixelBenderShaderArgument};
use ruffle_render::quality::StageQuality;
use std::sync::Arc;
use target::CommandTarget;
use tracing::instrument;
use wgpu_profiler::Scope;

pub use crate::surface::commands::LayerRef;
pub(crate) use crate::surface::commands::{LayerRect, draw_into_slots, fits_slot};

use self::commands::ChunkBlendMode;

type StageTexture = crate::buffer_pool::PoolEntry<
    (wgpu::Texture, wgpu::TextureView),
    crate::buffer_pool::AlwaysCompatible,
>;

/// AQW build: what is kept of the stage from picture to picture (see `still`).
pub(crate) struct StillStage {
    key: (u32, u32, StageQuality, wgpu::TextureFormat, swf::Color),
    still: still::Still,
    /// The base, and the last picture drawn over it.
    textures: Option<(StageTexture, StageTexture)>,
    /// Where those two may differ.
    differs: Vec<schedule::Area>,
}

fn still_area(size: wgpu::Extent3d) -> schedule::Area {
    schedule::Area {
        x0: 0,
        y0: 0,
        x1: size.width,
        y1: size.height,
    }
}

/// Testing: `RUFFLE_TEST_ALWAYS_SORT_AND_KEEP` sorts every list's passes and keeps the still part of
/// every stage, however little that saves and without waiting, so that a comparison of pictures
/// tests them in small rooms too.
fn always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_TEST_ALWAYS_SORT_AND_KEEP").is_some())
}

/// `RUFFLE_NO_STILL` draws the whole stage for every picture, for comparisons.
fn still_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_STILL").is_none())
}

#[derive(Debug)]
pub struct Surface {
    size: wgpu::Extent3d,
    quality: StageQuality,
    sample_count: u32,
    pipelines: Arc<Pipelines>,
    format: wgpu::TextureFormat,
}

/// AQW build: the soft edges shapes are tessellated with, from the stage's quality. Turu: only
/// the stage's surface sets it (`WgpuRenderBackend`'s own, made at start, on a resize and on a
/// quality change), not every surface: the mode is one for the whole process, and each
/// tessellation cache puts aside what it holds when the mode changes (`TessellationCache`).
/// When an offscreen draw (`BitmapData.draw` at another quality than the stage's, which AQW
/// does every few seconds) set it, the next frame re-tessellated every shape on screen, about a
/// thousand in Battleon, and did so again when the stage's mode came back; on a phone the
/// shapes not ready in time were left out of those frames, so the skill bar and the Game Menu
/// flickered. Offscreen draws now take the stage's edges.
pub fn set_stage_edge_mode(quality: StageQuality) {
    let flash_aa = ruffle_render::tessellator::flash_aa_switch();
    // (Logged when it changes.)
    {
        static LAST: std::sync::Mutex<Option<(bool, StageQuality)>> = std::sync::Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if *last != Some((flash_aa, quality)) {
            *last = Some((flash_aa, quality));
            tracing::info!(
                target: "ruffle_aqw_perf",
                "Edge smoothing: {} ({quality:?} quality)",
                if flash_aa { "Flash-style" } else { "MSAA" }
            );
        }
    }
    ruffle_render::tessellator::set_edge_mode(match quality {
        _ if !flash_aa => ruffle_render::tessellator::EdgeMode::Off,
        StageQuality::Low => ruffle_render::tessellator::EdgeMode::Lines,
        StageQuality::Medium => ruffle_render::tessellator::EdgeMode::Outlines,
        _ => ruffle_render::tessellator::EdgeMode::Soft,
    });
}

impl Surface {
    pub fn new(
        descriptors: &Descriptors,
        quality: StageQuality,
        width: u32,
        height: u32,
        frame_buffer_format: wgpu::TextureFormat,
    ) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        // AQW build: with Flash-style edge smoothing, shapes get soft edges of their own (on
        // Medium, with fewer triangles, and up; shapes are tessellated again for the new
        // quality), so nothing is drawn with MSAA.
        let flash_aa = ruffle_render::tessellator::flash_aa_switch();
        let sample_count = supported_sample_count(
            &descriptors.adapter,
            if flash_aa {
                1
            } else {
                // `RUFFLE_TEST_SAMPLES`: another MSAA sample count (reference images).
                std::env::var("RUFFLE_TEST_SAMPLES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(quality.sample_count())
            },
            frame_buffer_format,
        );
        let pipelines = descriptors.pipelines(sample_count, frame_buffer_format);
        Self {
            size,
            quality,
            sample_count,
            pipelines,
            format: frame_buffer_format,
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands_and_copy_to<'encoder, 'global: 'encoder>(
        &self,
        frame_view: &wgpu::TextureView,
        render_target_mode: RenderTargetMode,
        descriptors: &'global Descriptors,
        staging_belt: &'global mut wgpu::util::StagingBelt,
        dynamic_transforms: &'global DynamicTransforms,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'global Vec<Mesh>,
        commands: CommandList,
        layer: LayerRef<'encoder>,
        texture_pool: &'global mut TexturePool,
    ) {
        let target = self.draw_commands(
            render_target_mode,
            descriptors,
            meshes,
            commands,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            layer,
            texture_pool,
        );

        run_copy_pipeline(
            descriptors,
            self.format,
            frame_view,
            target.color_view(),
            target.globals(),
            1,
            draw_encoder,
        );
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands<'encoder, 'global: 'encoder>(
        &self,
        render_target_mode: RenderTargetMode,
        descriptors: &'encoder Descriptors,
        meshes: &'encoder Vec<Mesh>,
        commands: CommandList,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        dynamic_transforms: &'encoder DynamicTransforms,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> CommandTarget {
        let opaque_target = render_target_mode
            .color()
            .is_some_and(|color| color.a >= 1.0);
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            self.sample_count,
            render_target_mode,
            draw_encoder,
        );
        self.draw_onto(
            &target,
            opaque_target,
            None,
            descriptors,
            meshes,
            commands,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            nearest_layer,
            texture_pool,
        );
        target
    }

    /// Draws a list onto what `target` holds.
    #[expect(clippy::too_many_arguments)]
    fn draw_onto<'encoder, 'global: 'encoder>(
        &self,
        target: &CommandTarget,
        opaque_target: bool,
        placed: Option<commands::Placed>,
        descriptors: &'encoder Descriptors,
        meshes: &'encoder Vec<Mesh>,
        commands: CommandList,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        dynamic_transforms: &'encoder DynamicTransforms,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) {
        if std::env::var_os("RUFFLE_EAGER_RESOLVE").is_none() {
            target.set_lazy_resolve();
        }

        // AQW build: chunks are drawn as soon as they're complete (see `ChunkSink`), instead of
        // collecting every chunk of this target first and drawing them afterwards.
        let sink = ChunkSink {
            pipelines: &self.pipelines,
            target,
            blend_parent: nearest_layer,
            num_masks: 0,
            mask_state: MaskState::NoMask,
            pending_blend: None,
            page_binds: Vec::new(),
            backdrop_pixels: 0,
        };
        draw_chunks(
            commands,
            placed,
            descriptors,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            meshes,
            self.quality,
            target.width(),
            target.height(),
            match nearest_layer {
                LayerRef::Current => LayerRef::Parent(target),
                layer => layer,
            },
            texture_pool,
            opaque_target,
            sink,
        );

        // If nothing happened, ensure it's cleared so we don't operate on garbage data
        target.ensure_cleared(draw_encoder);
        target.resolve(draw_encoder);
    }

    /// AQW build: draws the stage, only what moves where the rest is known (see `still`).
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn draw_stage<'global>(
        &self,
        frame_view: &wgpu::TextureView,
        clear: swf::Color,
        descriptors: &'global Descriptors,
        staging_belt: &'global mut wgpu::util::StagingBelt,
        dynamic_transforms: &'global DynamicTransforms,
        draw_encoder: &mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'global Vec<Mesh>,
        mut commands: CommandList,
        texture_pool: &'global mut TexturePool,
        stage: &mut Option<StillStage>,
    ) {
        use still::{Decision, Still, to_rect};
        let color = wgpu::Color {
            r: f64::from(clear.r) / 255.0,
            g: f64::from(clear.g) / 255.0,
            b: f64::from(clear.b) / 255.0,
            a: f64::from(clear.a) / 255.0,
        };
        let key = (
            self.size.width,
            self.size.height,
            self.quality,
            self.format,
            clear,
        );
        if stage.as_ref().is_some_and(|stage| stage.key != key) {
            *stage = None;
        }
        let picture = if still_enabled() && self.sample_count == 1 && clear.a == 255 {
            let stage = stage.get_or_insert_with(|| StillStage {
                key,
                still: Still::new(self.size.width, self.size.height, descriptors.integrated),
                textures: None,
                differs: Vec::new(),
            });
            let now = std::time::Instant::now();
            if stage.still.wants(commands.commands.len(), now) {
                let units =
                    commands::stage_units(&commands.commands, self.size.width, self.size.height);
                match stage.still.picture(&units, now) {
                    Decision::Whole => None,
                    Decision::Over(picture) => Some((stage, units, picture)),
                }
            } else {
                None
            }
        } else {
            *stage = None;
            None
        };
        let Some((stage, units, picture)) = picture else {
            self.draw_commands_and_copy_to(
                frame_view,
                RenderTargetMode::FreshWithColor(color),
                descriptors,
                staging_belt,
                dynamic_transforms,
                draw_encoder,
                meshes,
                commands,
                LayerRef::None,
                texture_pool,
            );
            return;
        };

        let whole = still_area(self.size);
        if stage.textures.is_none() {
            let mut texture = || {
                texture_pool.get_texture(
                    descriptors,
                    self.size,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    self.format,
                    1,
                )
            };
            stage.textures = Some((texture(), texture()));
            stage.differs = vec![whole];
        }
        let (base, frame) = stage.textures.as_ref().expect("made above");
        crate::perf_counters::inc(crate::perf_counters::STILL_PICTURES);
        // Lists of the chosen parts, with their clips. A command is taken when `last` (this is
        // the last list it is in, and it's in it once), otherwise copied.
        let mut list = |clears: &[schedule::Area], parts: &[still::Part], last: bool| {
            let mut drawn = CommandList::new();
            let mut placed = commands::Placed {
                clears: clears.len(),
                clips: Vec::with_capacity(parts.len() + clears.len()),
                areas: Vec::with_capacity(parts.len() + clears.len()),
            };
            for &area in clears {
                drawn
                    .commands
                    .push(ruffle_render::commands::Command::DrawRect {
                        color: clear,
                        matrix: ruffle_render::matrix::Matrix::scale(
                            self.size.width as f32,
                            self.size.height as f32,
                        ),
                    });
                placed.clips.push(Some(to_rect(area)));
                placed.areas.push(area);
            }
            for part in parts {
                let unit = &units[part.unit as usize];
                let clip = part.clip.map(|n| to_rect(clears[n as usize]));
                for command in &mut commands.commands[unit.start as usize..=unit.end as usize] {
                    drawn.commands.push(if last && clip.is_none() {
                        std::mem::replace(command, ruffle_render::commands::Command::PopMask)
                    } else {
                        command.clone()
                    });
                    placed.clips.push(clip);
                    placed.areas.push(unit.area);
                }
            }
            (drawn, placed)
        };
        if let Some((clears, parts)) = &picture.base {
            crate::perf_counters::inc(crate::perf_counters::STILL_REPAIRS);
            let new = clears.as_slice() == [whole];
            let (drawn, placed) = list(if new { &[] } else { clears }, parts, false);
            let target = CommandTarget::new(
                descriptors,
                texture_pool,
                self.size,
                self.format,
                1,
                if new {
                    RenderTargetMode::ExistingWithColor(base.0.clone(), color)
                } else {
                    RenderTargetMode::ExistingAsIs(base.0.clone())
                },
                draw_encoder,
            );
            self.draw_onto(
                &target,
                true,
                Some(placed),
                descriptors,
                meshes,
                drawn,
                staging_belt,
                dynamic_transforms,
                draw_encoder,
                LayerRef::None,
                texture_pool,
            );
            if new {
                stage.differs = vec![whole];
            } else {
                stage.differs.extend_from_slice(clears);
            }
        }
        // The frame is the base again, where the last picture drew over it.
        for area in still::without_overlaps(std::mem::take(&mut stage.differs)) {
            let origin = wgpu::Origin3d {
                x: area.x0,
                y: area.y0,
                z: 0,
            };
            let part = |texture| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            };
            draw_encoder.copy_texture_to_texture(
                part(&base.0),
                part(&frame.0),
                wgpu::Extent3d {
                    width: area.x1 - area.x0,
                    height: area.y1 - area.y0,
                    depth_or_array_layers: 1,
                },
            );
        }
        stage.differs = stage.still.touched();
        let (drawn, placed) = list(&picture.clears, &picture.parts, true);
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            1,
            RenderTargetMode::ExistingAsIs(frame.0.clone()),
            draw_encoder,
        );
        self.draw_onto(
            &target,
            true,
            Some(placed),
            descriptors,
            meshes,
            drawn,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            LayerRef::None,
            texture_pool,
        );
        run_copy_pipeline(
            descriptors,
            self.format,
            frame_view,
            target.color_view(),
            target.globals(),
            1,
            draw_encoder,
        );
    }

    pub fn quality(&self) -> StageQuality {
        self.quality
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }
}

/// AQW build: draws the chunks of one target as they are produced.
///
/// Stock Ruffle first turned a whole command list into chunks (rendering every blended
/// child into its own offscreen texture along the way) and only then drew the chunks. All of
/// those textures were alive at once: crowded AQW frames hold 500+ full-screen textures
/// (7-8 GB of VRAM), allocated in a burst on room entry. Drawing each chunk as soon as it is
/// complete returns its textures to the pool right away, so later blends reuse them.
///
/// The render passes are the same ones, in the same order relative to the textures they read;
/// only *when* each chunk is recorded moves earlier. A complex blend waits for the next chunk
/// so the following draws can still be merged into its pass.
pub(crate) struct ChunkSink<'a> {
    pipelines: &'a Pipelines,
    target: &'a CommandTarget,
    /// The `nearest_layer` this target was drawn with (Alpha/Erase blends composite onto it).
    blend_parent: LayerRef<'a>,
    num_masks: u32,
    mask_state: MaskState,
    /// A complex blend waiting for the next chunk, which may be merged into its pass.
    /// (Its texture, mode, whether it needs the stencil, where it goes, what it's clipped to.)
    #[expect(clippy::type_complexity)]
    pending_blend: Option<(
        PoolOrArcTexture,
        ComplexBlend,
        bool,
        Option<LayerRect>,
        Option<LayerRect>,
    )>,
    /// The bind groups (this target's blend buffer, an atlas page) of the blends read from
    /// pages so far (`DrawCommand::BlendAtlas`): a handful of pages for hundreds of blends.
    page_binds: Vec<(Arc<AtlasPage>, wgpu::BindGroup)>,
    backdrop_pixels: u64,
}

impl ChunkSink<'_> {
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn push(
        &mut self,
        chunk: Chunk<'_>,
        descriptors: &Descriptors,
        staging_belt: &mut wgpu::util::StagingBelt,
        dynamic_transforms: &DynamicTransforms,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        match chunk {
            Chunk::Draw {
                chunk,
                needs_stencil,
                transforms,
                vertices,
            } => {
                if let Some((texture, blend_mode, blend_needs_stencil, rect, clip)) =
                    self.pending_blend.take()
                {
                    // (A chunk with a blend from a page needs its backdrop copied
                    // before its pass begins: it can't go on in this blend's pass.)
                    if blend_needs_stencil == needs_stencil
                        && pass_merge_enabled()
                        && page_blends(chunk).next().is_none()
                        && !matches!(chunk.first(), Some(DrawCommand::Pile { .. }))
                    {
                        transforms.copy_to(staging_belt, draw_encoder, &dynamic_transforms.buffer);
                        vertices.copy_to(
                            staging_belt,
                            draw_encoder,
                            &dynamic_transforms.vertex_buffer,
                        );
                        crate::perf_counters::inc(crate::perf_counters::PASS_MERGED);
                        self.complex_blend(
                            texture,
                            blend_mode,
                            blend_needs_stencil,
                            rect,
                            clip,
                            Some(chunk),
                            descriptors,
                            dynamic_transforms,
                            draw_encoder,
                            texture_pool,
                        );
                        return;
                    }
                    self.complex_blend(
                        texture,
                        blend_mode,
                        blend_needs_stencil,
                        rect,
                        clip,
                        None,
                        descriptors,
                        dynamic_transforms,
                        draw_encoder,
                        texture_pool,
                    );
                }
                self.draw(
                    chunk,
                    needs_stencil,
                    transforms,
                    vertices,
                    descriptors,
                    staging_belt,
                    dynamic_transforms,
                    draw_encoder,
                    texture_pool,
                );
            }
            Chunk::Blend {
                texture,
                blend_mode,
                needs_stencil,
                rect,
                clip,
            } => {
                self.flush(descriptors, dynamic_transforms, draw_encoder, texture_pool);
                match blend_mode {
                    ChunkBlendMode::Shader(shader) => self.shader_blend(
                        texture,
                        shader,
                        needs_stencil,
                        descriptors,
                        draw_encoder,
                        texture_pool,
                    ),
                    ChunkBlendMode::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                        if matches!(self.blend_parent, LayerRef::None) =>
                    {
                        // An Alpha or Erase with no Layer above it should be ignored
                    }
                    ChunkBlendMode::Complex(blend_mode) => {
                        self.pending_blend = Some((texture, blend_mode, needs_stencil, rect, clip));
                    }
                }
            }
        }
    }

    /// Draws a complex blend still waiting for a following chunk.
    pub(crate) fn flush(
        &mut self,
        descriptors: &Descriptors,
        dynamic_transforms: &DynamicTransforms,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        // One counter update per target, not one for every overlay in a crowd.
        if self.backdrop_pixels != 0 {
            let pixels = std::mem::take(&mut self.backdrop_pixels);
            crate::perf_counters::add(
                crate::perf_counters::PAGE_BACKDROP_KPX,
                ((pixels + 500) / 1000) as u32,
            );
        }
        if let Some((texture, blend_mode, needs_stencil, rect, clip)) = self.pending_blend.take() {
            self.complex_blend(
                texture,
                blend_mode,
                needs_stencil,
                rect,
                clip,
                None,
                descriptors,
                dynamic_transforms,
                draw_encoder,
                texture_pool,
            );
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        chunk: &[DrawCommand],
        needs_stencil: bool,
        transforms: &BufferBuilder,
        vertices: &BufferBuilder,
        descriptors: &Descriptors,
        staging_belt: &mut wgpu::util::StagingBelt,
        dynamic_transforms: &DynamicTransforms,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        transforms.copy_to(staging_belt, draw_encoder, &dynamic_transforms.buffer);
        vertices.copy_to(
            staging_belt,
            draw_encoder,
            &dynamic_transforms.vertex_buffer,
        );
        // One transform upload can feed multiple passes. Each leading overlay must be
        // drawn before taking the next backdrop, including any pending MSAA resolve.
        let mut pending = chunk;
        while let [
            first,
            DrawCommand::BlendAtlas {
                separate_pass: true,
                ..
            },
            ..,
        ] = pending
        {
            debug_assert!(!needs_stencil && matches!(first, DrawCommand::BlendAtlas { .. }));
            self.draw_pass(
                std::slice::from_ref(first),
                false,
                descriptors,
                dynamic_transforms,
                draw_encoder,
                texture_pool,
            );
            crate::segments::maybe_cut(descriptors, draw_encoder);
            pending = &pending[1..];
        }
        if pending.len() != chunk.len() {
            crate::perf_counters::add(
                crate::perf_counters::OVERLAY_UPLOADS_SAVED,
                (chunk.len() - pending.len()) as u32,
            );
        }
        self.draw_pass(
            pending,
            needs_stencil,
            descriptors,
            dynamic_transforms,
            draw_encoder,
            texture_pool,
        );
    }

    fn draw_pass(
        &mut self,
        chunk: &[DrawCommand],
        needs_stencil: bool,
        descriptors: &Descriptors,
        dynamic_transforms: &DynamicTransforms,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        let target = self.target;
        // AQW build: a blend read from an atlas page: what is under it goes to the blend
        // buffer now, before the pass that draws it (and what follows it) begins.
        // The batch decision guarantees that no earlier draw writes any of these
        // pixels. The first copy still resolves pending MSAA writes. Keep a binding
        // for each blend in draw order, even when the page changes within a pass.
        // (A pile's is copied for all its tiles at once.)
        if let Some(DrawCommand::Pile { data, copies, .. }) = chunk.first() {
            for &rect in &data.copies[copies.start as usize..copies.end as usize] {
                self.backdrop_pixels += u64::from(rect.width) * u64::from(rect.height);
                target.blend_backdrop(descriptors, texture_pool, draw_encoder, rect);
            }
        }
        let mut bindings = smallvec::SmallVec::<[usize; commands::MAX_OVERLAY_BATCH]>::new();
        for (page, rect) in page_blends(chunk) {
            self.backdrop_pixels += u64::from(rect.width) * u64::from(rect.height);
            let backdrop = target.blend_backdrop(descriptors, texture_pool, draw_encoder, rect);
            let index = if let Some(&last) = bindings.last()
                && Arc::ptr_eq(&self.page_binds[last].0, page)
            {
                last
            } else if let Some(index) = self
                .page_binds
                .iter()
                .position(|(known, _)| Arc::ptr_eq(known, page))
            {
                index
            } else {
                let binds = descriptors
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: create_debug_label!("Complex blend binds (page)").as_deref(),
                        layout: &descriptors.bind_layouts.blend,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(backdrop.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(page.texture.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(
                                    descriptors.bitmap_samplers.get_sampler(false, false),
                                ),
                            },
                        ],
                    });
                let index = self.page_binds.len();
                self.page_binds.push((page.clone(), binds));
                index
            };
            bindings.push(index);
        }
        if !bindings.is_empty() {
            // A leading trivial composite also saves the split before the first blend.
            let prefix = matches!(chunk.first(), Some(DrawCommand::RenderAtlas { .. }));
            let saved = bindings.len() - usize::from(!prefix);
            if saved != 0 {
                crate::perf_counters::add(crate::perf_counters::OVERLAY_PASSES_SAVED, saved as u32);
            }
            if chunk.len() > bindings.len() && !prefix {
                crate::perf_counters::inc(crate::perf_counters::PASS_MERGED);
            }
        }
        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let label = if needs_stencil {
            "Chunked draw calls (with stencil)"
        } else {
            "Chunked draw calls (Stencilless)"
        };
        let pass = wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[target.color_attachments()],
            depth_stencil_attachment: if needs_stencil {
                target.stencil_attachment(descriptors, texture_pool)
            } else {
                None
            },
            ..Default::default()
        };
        // Match the profiler settings in the backend. Even with both features off,
        // wgpu-profiler owns a String and queues a completed query for each scope.
        #[cfg(any(feature = "profile-with-tracy", feature = "render_debug_labels"))]
        let mut render_pass = draw_encoder.scoped_render_pass(label, pass);
        #[cfg(not(any(feature = "profile-with-tracy", feature = "render_debug_labels")))]
        let mut render_pass = draw_encoder.begin_render_pass(&pass);
        render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
        render_pass.set_bind_group(1, &dynamic_transforms.bind_group, &[]);
        let mut renderer = CommandRenderer::new(
            self.pipelines,
            descriptors,
            &dynamic_transforms.vertex_buffer,
            self.num_masks,
            self.mask_state,
            needs_stencil,
        );
        renderer.set_page_blend_binds(&self.page_binds, &bindings);

        crate::perf_counters::add_draws(chunk.len());
        for command in chunk {
            #[cfg(any(feature = "profile-with-tracy", feature = "render_debug_labels"))]
            renderer.execute(&mut render_pass.scope(command.name()), command);
            #[cfg(not(any(feature = "profile-with-tracy", feature = "render_debug_labels")))]
            renderer.execute(&mut render_pass, command);
        }
        renderer.flush(&mut render_pass);

        self.num_masks = renderer.num_masks();
        self.mask_state = renderer.mask_state();
    }

    fn shader_blend(
        &mut self,
        texture: PoolOrArcTexture,
        shader: ruffle_render::pixel_bender::PixelBenderShaderHandle,
        needs_stencil: bool,
        descriptors: &Descriptors,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        let target = self.target;
        assert!(!needs_stencil, "Shader blend mode not implemented in masks");
        let parent_blend_buffer =
            target.update_blend_buffer(descriptors, texture_pool, draw_encoder);
        run_pixelbender_shader_impl(
            descriptors,
            shader,
            ShaderMode::Filter,
            &[
                PixelBenderShaderArgument::ImageInput {
                    index: 0,
                    channels: 0xFF,
                    name: "background".to_string(),
                    texture: Some(ImageInputTexture::TextureRef(parent_blend_buffer.texture())),
                },
                PixelBenderShaderArgument::ImageInput {
                    index: 1,
                    channels: 0xff,
                    name: "foreground".to_string(),
                    texture: Some(ImageInputTexture::TextureRef(texture.texture())),
                },
            ],
            parent_blend_buffer.texture(),
            draw_encoder,
            target.color_attachments(),
            target.sample_count(),
            &FilterSource::for_entire_texture(texture.texture()),
        )
        .expect("Failed to run PixelBender blend mode");
    }

    #[expect(clippy::too_many_arguments)]
    fn complex_blend(
        &mut self,
        texture: PoolOrArcTexture,
        blend_mode: ComplexBlend,
        needs_stencil: bool,
        rect: Option<LayerRect>,
        clip: Option<LayerRect>,
        merged_draw: Option<&[DrawCommand]>,
        descriptors: &Descriptors,
        dynamic_transforms: &DynamicTransforms,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        texture_pool: &mut TexturePool,
    ) {
        let target = self.target;
        let parent = match blend_mode {
            ComplexBlend::Alpha | ComplexBlend::Erase => match self.blend_parent {
                LayerRef::None => return,
                LayerRef::Current => target,
                LayerRef::Parent(layer) => layer,
            },
            _ => target,
        };

        // AQW build: a bounded layer blends with just its rectangle of the parent (the same
        // size as the layer, so the shaders' coordinates line up), drawn through a viewport.
        let region;
        let parent_view = match rect {
            Some(rect) => {
                region = parent.blend_region(descriptors, texture_pool, draw_encoder, rect);
                &region.1
            }
            None => parent
                .update_blend_buffer(descriptors, texture_pool, draw_encoder)
                .view(),
        };

        let blend_bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!(
                    "Complex blend binds {:?} {}",
                    blend_mode,
                    if needs_stencil {
                        "(with stencil)"
                    } else {
                        "(Stencilless)"
                    }
                )
                .as_deref(),
                layout: &descriptors.bind_layouts.blend,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(parent_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(texture.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
            });

        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!(
                "Complex blend {:?} {}",
                blend_mode,
                if needs_stencil {
                    "(with stencil)"
                } else {
                    "(Stencilless)"
                }
            )
            .as_deref(),
            color_attachments: &[target.color_attachments()],
            depth_stencil_attachment: if needs_stencil {
                target.stencil_attachment(descriptors, texture_pool)
            } else {
                None
            },
            ..Default::default()
        });
        render_pass.set_bind_group(0, target.globals().bind_group(), &[]);

        if needs_stencil {
            match self.mask_state {
                MaskState::NoMask => {}
                MaskState::DrawMaskStencil => {
                    render_pass.set_stencil_reference(self.num_masks - 1);
                }
                MaskState::DrawMaskedContent => {
                    render_pass.set_stencil_reference(self.num_masks);
                }
                MaskState::ClearMaskStencil => {
                    render_pass.set_stencil_reference(self.num_masks);
                }
            }
            render_pass.set_pipeline(
                self.pipelines.complex_blends[blend_mode].pipeline_for(self.mask_state),
            );
        } else {
            render_pass
                .set_pipeline(self.pipelines.complex_blends[blend_mode].stencilless_pipeline());
        }

        render_pass.set_bind_group(2, &blend_bind_group, &[]);

        render_pass.set_vertex_buffer(0, descriptors.quad.vertices_pos.slice(..));
        render_pass.set_index_buffer(
            descriptors.quad.indices.slice(..),
            wgpu::IndexFormat::Uint32,
        );

        if let Some(rect) = rect {
            render_pass.set_viewport(
                rect.x as f32,
                rect.y as f32,
                rect.width as f32,
                rect.height as f32,
                0.0,
                1.0,
            );
        }
        if let Some(clip) = clip {
            render_pass.set_scissor_rect(clip.x, clip.y, clip.width, clip.height);
        }
        render_pass.draw_indexed(0..6, 0, 0..1);
        if clip.is_some() {
            render_pass.set_scissor_rect(0, 0, target.width(), target.height());
        }
        if rect.is_some() {
            render_pass.set_viewport(
                0.0,
                0.0,
                target.width() as f32,
                target.height() as f32,
                0.0,
                1.0,
            );
        }

        if let Some(chunk) = merged_draw {
            crate::perf_counters::add_draws(chunk.len());
            render_pass.set_bind_group(1, &dynamic_transforms.bind_group, &[]);
            let mut renderer = CommandRenderer::new(
                self.pipelines,
                descriptors,
                &dynamic_transforms.vertex_buffer,
                self.num_masks,
                self.mask_state,
                needs_stencil,
            );
            for command in chunk {
                renderer.execute(&mut render_pass, command);
            }
            renderer.flush(&mut render_pass);
            self.num_masks = renderer.num_masks();
            self.mask_state = renderer.mask_state();
        }
    }
}

/// Blends only occur among the atlas composites a chunk begins with (with scissors between
/// them). Later ordinary draws need no scan.
fn page_blends(chunk: &[DrawCommand]) -> impl Iterator<Item = (&Arc<AtlasPage>, LayerRect)> {
    chunk
        .iter()
        .take_while(|draw| {
            matches!(
                draw,
                DrawCommand::BlendAtlas { .. }
                    | DrawCommand::RenderAtlas { .. }
                    | DrawCommand::Scissor(_)
            )
        })
        .filter_map(|draw| match draw {
            DrawCommand::BlendAtlas { page, rect, .. } => Some((page, *rect)),
            _ => None,
        })
}

/// `RUFFLE_NO_PASS_MERGE` turns off continuing the next draw chunk inside a complex blend's
/// pass, for A/B comparisons.
fn pass_merge_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_PASS_MERGE").is_none())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::utils::{BufferDimensions, buffer_to_image};
    use ruffle_render::commands::{Command, CommandHandler, RenderBlendMode};
    use ruffle_render::matrix::Matrix;
    use swf::{BlendMode, Color, Twips};

    const W: u32 = 256;
    const H: u32 = 128;
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const BLACK: Color = Color::from_rgb(0, 255);
    const RED: Color = Color::from_rgb(0xFF0000, 255);
    const GREEN: Color = Color::from_rgb(0x00FF00, 255);
    const BLUE: Color = Color::from_rgb(0x0000FF, 255);
    const WHOLE: LayerRect = rect(0, 0, W, H);
    const A: LayerRect = rect(16, 16, 16, 16);
    const B: LayerRect = rect(64, 32, 16, 16);
    /// Over all of `A` and a part of `B`, and small enough for an atlas page.
    const LAYER: LayerRect = rect(10, 10, 60, 40);

    const fn rect(x: u32, y: u32, width: u32, height: u32) -> LayerRect {
        LayerRect {
            x,
            y,
            width,
            height,
        }
    }

    fn holds(rect: LayerRect, x: u32, y: u32) -> bool {
        (rect.x..rect.x + rect.width).contains(&x) && (rect.y..rect.y + rect.height).contains(&y)
    }

    #[derive(Clone, Copy, Debug)]
    enum Step {
        /// Paints everything the clip lets it.
        Fill(Color),
        /// Paints `LAYER`, through a layer in an atlas page.
        Layer(Color),
        /// A blend that is dropped: there is no layer above it to act on.
        Dropped(BlendMode),
        /// A blend that changes nothing, but ends the pass.
        Break,
    }

    fn paint(color: Color, area: LayerRect) -> CommandList {
        let mut list = CommandList::new();
        list.draw_rect(
            color,
            Matrix::translate(
                Twips::from_pixels_i32(area.x as i32),
                Twips::from_pixels_i32(area.y as i32),
            ) * Matrix::scale(area.width as f32, area.height as f32),
        );
        list
    }

    fn list(steps: &[Step]) -> CommandList {
        let blend =
            |color, area, mode| Command::Blend(paint(color, area), RenderBlendMode::Builtin(mode));
        let mut list = CommandList::new();
        list.commands.extend(steps.iter().map(|&step| match step {
            Step::Fill(color) => paint(color, WHOLE).commands.remove(0),
            Step::Layer(color) => blend(color, LAYER, BlendMode::Layer),
            Step::Dropped(mode) => blend(RED, WHOLE, mode),
            Step::Break => blend(BLACK, WHOLE, BlendMode::Difference),
        }));
        list
    }

    /// What the last of `steps` that paints it makes of a pixel.
    fn painted(steps: &[Step], x: u32, y: u32) -> Option<Color> {
        steps.iter().rev().find_map(|&step| match step {
            Step::Fill(color) => Some(color),
            Step::Layer(color) if holds(LAYER, x, y) => Some(color),
            _ => None,
        })
    }

    fn size() -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        }
    }

    fn assert_picture(
        found: &image::RgbaImage,
        wanted: impl Fn(u32, u32) -> Color,
        what: &dyn std::fmt::Debug,
    ) {
        let wrong = found
            .enumerate_pixels()
            .filter(|&(x, y, pixel)| {
                let color = wanted(x, y);
                pixel.0 != [color.r, color.g, color.b, color.a]
            })
            .count();
        assert_eq!(wrong, 0, "wrong pixels of {} drawing {what:?}", W * H);
    }

    /// The picture on the target `draw` returns.
    fn picture(
        descriptors: &Descriptors,
        draw: impl FnOnce(
            &Surface,
            &mut wgpu::util::StagingBelt,
            &DynamicTransforms,
            &mut Scope<'_, wgpu::CommandEncoder>,
            &mut TexturePool,
        ) -> CommandTarget,
    ) -> image::RgbaImage {
        let device = &descriptors.device;
        let surface = Surface::new(descriptors, StageQuality::Low, W, H, FORMAT);
        let mut texture_pool = TexturePool::new();
        let mut staging_belt = wgpu::util::StagingBelt::new(device.clone(), 1 << 16);
        let dynamic_transforms = DynamicTransforms::new(descriptors);
        let mut encoder = device.create_command_encoder(&Default::default());
        // (As the backend's: drawing may cut the stream within a scope.)
        let settings = wgpu_profiler::GpuProfilerSettings {
            enable_timer_queries: false,
            enable_debug_groups: false,
            ..Default::default()
        };
        let profiler = wgpu_profiler::GpuProfiler::new(device, settings).unwrap();
        let dimensions = BufferDimensions::new(W as usize, H as usize, FORMAT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(dimensions.padded_bytes_per_row) * u64::from(H),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        {
            let mut scope = profiler.scope("Test", &mut encoder);
            let target = draw(
                &surface,
                &mut staging_belt,
                &dynamic_transforms,
                &mut scope,
                &mut texture_pool,
            );
            scope.copy_texture_to_buffer(
                target.take_color_texture().texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(dimensions.padded_bytes_per_row),
                        rows_per_image: None,
                    },
                },
                size(),
            );
        }
        staging_belt.finish();
        // (An error would only leave the picture empty where another test ran out of memory: see
        // `gpu_oom`.)
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let commands = crate::segments::finish_all(descriptors, encoder);
        let index = descriptors.queue.submit(commands);
        if let Some(error) = crate::pop_scope(errors) {
            panic!("the drawing wasn't submitted: {error}");
        }
        buffer_to_image(device, &buffer, &dimensions, Some(index), size())
    }

    /// Each command is clipped as it says, whatever the ones before it were clipped to and
    /// whether they drew anything. (A dropped blend left what followed it clipped to the tile
    /// drawn before it.)
    #[test]
    fn a_dropped_blend_leaves_no_clip_behind() {
        use Step::{Break, Dropped, Fill, Layer};
        let Some((_one_at_a_time, descriptors)) = crate::shape_uploads::tests::descriptors() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        for mode in [BlendMode::Alpha, BlendMode::Erase] {
            let dropped = Dropped(mode);
            let lists: [&[_]; 7] = [
                &[
                    (Some(A), Fill(RED)),
                    (Some(B), dropped),
                    (None, Fill(GREEN)),
                ],
                // Two layers of one page, the second in more than the first's clip.
                &[
                    (Some(A), Layer(RED)),
                    (Some(B), dropped),
                    (None, Layer(GREEN)),
                ],
                // The clip was set again in the pass after a break.
                &[
                    (Some(A), Fill(RED)),
                    (Some(A), Break),
                    (Some(A), Fill(BLUE)),
                    (Some(B), dropped),
                    (None, Fill(GREEN)),
                ],
                // The break comes after the dropped blend.
                &[
                    (Some(A), Fill(RED)),
                    (Some(B), dropped),
                    (None, Break),
                    (None, Fill(GREEN)),
                    (Some(B), Fill(BLUE)),
                ],
                // Back to the clip that is still in force, and out of it again.
                &[
                    (Some(A), Fill(RED)),
                    (Some(B), dropped),
                    (Some(A), Fill(BLUE)),
                    (None, Fill(GREEN)),
                    (Some(A), Fill(RED)),
                ],
                // From one tile to another, nothing unclipped between.
                &[
                    (Some(A), Fill(RED)),
                    (None, dropped),
                    (Some(B), Layer(BLUE)),
                ],
                &[
                    (Some(B), dropped),
                    (None, Fill(GREEN)),
                    (Some(A), Fill(RED)),
                ],
            ];
            for steps in lists {
                let (clips, drawn): (Vec<_>, Vec<_>) = steps.iter().copied().unzip();
                let _ = crate::perf_counters::take();
                let found = picture(&descriptors, |surface, belt, transforms, scope, pool| {
                    let target = CommandTarget::new(
                        &descriptors,
                        pool,
                        size(),
                        FORMAT,
                        surface.sample_count(),
                        RenderTargetMode::FreshWithColor(wgpu::Color::BLACK),
                        scope,
                    );
                    surface.draw_onto(
                        &target,
                        true,
                        Some(commands::Placed {
                            clears: 0,
                            clips: clips.clone(),
                            areas: vec![still_area(size()); clips.len()],
                        }),
                        &descriptors,
                        &Vec::new(),
                        list(&drawn),
                        belt,
                        transforms,
                        scope,
                        LayerRef::None,
                        pool,
                    );
                    target
                });
                let pages = crate::perf_counters::take()[crate::perf_counters::ATLAS_PAGES];
                let layers = drawn.iter().any(|step| matches!(step, Layer(_)));
                assert_eq!(pages, u32::from(layers), "atlas pages drawing {steps:?}");
                assert_picture(
                    &found,
                    |x, y| {
                        let here: Vec<_> = steps
                            .iter()
                            .filter(|(clip, _)| clip.is_none_or(|clip| holds(clip, x, y)))
                            .map(|&(_, step)| step)
                            .collect();
                        painted(&here, x, y).unwrap_or(BLACK)
                    },
                    &steps,
                );
            }
        }
    }

    /// Lists drawn side by side into a page stay in their slots, also next to one that draws
    /// nothing, with and without layers of their own.
    #[test]
    fn lists_stay_in_their_slots() {
        use Step::{Dropped, Fill, Layer};
        let Some((_one_at_a_time, descriptors)) = crate::shape_uploads::tests::descriptors() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let slots = [
            rect(0, 0, 80, 64),
            rect(80, 0, 80, 64),
            rect(160, 0, 80, 64),
            rect(0, 64, 80, 64),
        ];
        let lists: [[&[Step]; 4]; 2] = [
            [&[Fill(RED)], &[], &[Fill(GREEN)], &[Fill(BLUE), Fill(RED)]],
            [
                &[Fill(RED), Layer(BLUE)],
                &[Dropped(BlendMode::Alpha)],
                &[Dropped(BlendMode::Erase), Layer(GREEN)],
                &[Fill(BLUE)],
            ],
        ];
        for steps in lists {
            let found = picture(&descriptors, |surface, belt, transforms, scope, pool| {
                draw_into_slots(
                    surface,
                    &descriptors,
                    &Vec::new(),
                    belt,
                    transforms,
                    scope,
                    pool,
                    W,
                    H,
                    steps.iter().map(|steps| list(steps)).zip(slots).collect(),
                )
            });
            assert_picture(
                &found,
                |x, y| {
                    slots
                        .iter()
                        .zip(steps)
                        .find(|(slot, _)| holds(**slot, x, y))
                        .and_then(|(slot, steps)| painted(steps, x - slot.x, y - slot.y))
                        .unwrap_or(Color::TRANSPARENT)
                },
                &steps,
            );
        }
    }
}
