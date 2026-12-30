use super::target::PoolOrArcTexture;
use crate::backend::RenderTargetMode;
use crate::blend::TrivialBlend;
use crate::blend::{BlendType, ComplexBlend};
use crate::buffer_builder::BufferBuilder;
use crate::buffer_pool::TexturePool;
use crate::dynamic_transforms::DynamicTransforms;
use crate::mesh::{DrawType, Mesh, as_mesh};
use crate::surface::target::CommandTarget;
use crate::surface::{ChunkSink, Surface};
use crate::{
    Descriptors, MaskState, Pipelines, PosColorVertex, PosUvVertex, Transforms, as_texture,
};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion, PixelSnapping};
use ruffle_render::commands::{Command, CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::lines::{emulate_line, emulate_line_rect};
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::Transform;
use std::cell::Cell;
use std::sync::Arc;
use swf::{BlendMode, Color, ColorTransform, Fixed8, Twips};
use wgpu::Backend;
use wgpu_profiler::Scope;

/// AQW build: shape vertices start at a multiple of this in the shared shape buffers (and of
/// their own size within a shape), a multiple of both vertex sizes, so every draw from a buffer
/// can use one binding of the whole buffer (see `CommandRenderer::render_shape`).
pub const VERTEX_BASE_MULTIPLE: wgpu::BufferAddress = 60;
const _: () = assert!(
    VERTEX_BASE_MULTIPLE % std::mem::size_of::<PosColorVertex>() as u64 == 0
        && VERTEX_BASE_MULTIPLE % std::mem::size_of::<PosUvVertex>() as u64 == 0
);

pub struct CommandRenderer<'encoder> {
    pipelines: &'encoder Pipelines,
    descriptors: &'encoder Descriptors,
    num_masks: u32,
    mask_state: MaskState,
    needs_stencil: bool,
    dynamic_vertex_buffer: &'encoder wgpu::Buffer,
    /// Backdrop bindings for the target, with one index per page blend in this pass.
    page_blend_binds: &'encoder [(Arc<AtlasPage>, wgpu::BindGroup)],
    page_blend_indices: &'encoder [usize],
    /// AQW build: what's set in the render pass, so each draw only sets what changes: wgpu
    /// validates and translates every call, even one repeating the last (thousands of draws a
    /// picture, mostly the same pipeline and shared shape buffers).
    bound: Bound<'encoder>,
}

#[derive(Default)]
struct Bound<'encoder> {
    pipeline: Cell<Option<&'encoder wgpu::RenderPipeline>>,
    group2: Cell<Option<&'encoder wgpu::BindGroup>>,
    vertices: Cell<Option<wgpu::BufferSlice<'encoder>>>,
    /// (Shapes with 16-bit and 32-bit indices share buffers: the format is part of it.)
    indices: Cell<Option<(wgpu::BufferSlice<'encoder>, wgpu::IndexFormat)>>,
    stencil: Cell<Option<u32>>,
    /// The last draw, not in the pass yet. The next one often draws the same geometry with the
    /// next transform (a clip full of copies of a feather, a chain, a brick) and nothing set
    /// in between: then it's one draw of several instances, which are drawn in order, as the
    /// draws would be. Given to the pass before anything is set in it (see `flush`).
    waiting: Cell<Option<Waiting>>,
    counts: DrawCounts,
    /// Turu, a measurement (see `perf_counters::DRAWS_COLOR`): the kind of the draw being made.
    kind: Cell<usize>,
}

#[derive(Clone, Copy)]
struct Waiting {
    first_index: u32,
    base_vertex: i32,
    num_indices: u32,
    instance: u32,
    instances: u32,
}

/// `RUFFLE_NO_INSTANCING`: every copy is a draw of its own, for comparisons.
fn instancing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_INSTANCING").is_none())
}

/// One renderer lives for a draw chunk. Publish statistics once per chunk
/// instead of contending on global atomics for each indexed draw. Segment
/// cutting uses its own command count, recorded separately in Surface.
#[derive(Default)]
struct DrawCounts {
    draws: Cell<u32>,
    repeats: Cell<u32>,
    /// Turu, a measurement (see `perf_counters::DRAWS_COLOR`): draws by kind (in that order),
    /// those with nothing set since the one before, of these the solid-colour ones, and their
    /// indices.
    kinds: [Cell<u32>; 4],
    same_state: Cell<u32>,
    same_state_color: Cell<u32>,
    same_state_color_indices: Cell<u32>,
}

impl DrawCounts {
    fn count_kind(&self, kind: usize, same_state: bool, num_indices: u32) {
        use crate::perf_counters::DRAWS_COLOR;
        let add = |count: &Cell<u32>, n: u32| count.set(count.get().wrapping_add(n));
        // (0: not set, which no draw leaves it at.)
        if let Some(count) = self.kinds.get(kind.wrapping_sub(DRAWS_COLOR)) {
            add(count, 1);
        }
        if same_state {
            add(&self.same_state, 1);
            if kind == DRAWS_COLOR {
                add(&self.same_state_color, 1);
                add(&self.same_state_color_indices, num_indices);
            }
        }
    }
}

impl Drop for DrawCounts {
    fn drop(&mut self) {
        use crate::perf_counters::{DRAWS, DRAWS_REPEAT, add};
        if self.draws.get() != 0 {
            add(DRAWS, self.draws.get());
        }
        if self.repeats.get() != 0 {
            add(DRAWS_REPEAT, self.repeats.get());
        }
        use crate::perf_counters as counters;
        for (index, count) in self.kinds.iter().enumerate() {
            if count.get() != 0 {
                add(counters::DRAWS_COLOR + index, count.get());
            }
        }
        if self.same_state.get() != 0 {
            add(counters::DRAWS_SAME_STATE, self.same_state.get());
            add(
                counters::DRAWS_SAME_STATE_COLOR,
                self.same_state_color.get(),
            );
            add(
                counters::SAME_STATE_COLOR_INDICES,
                self.same_state_color_indices.get(),
            );
        }
    }
}

impl<'encoder> CommandRenderer<'encoder> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pipelines: &'encoder Pipelines,
        descriptors: &'encoder Descriptors,
        dynamic_vertex_buffer: &'encoder wgpu::Buffer,
        num_masks: u32,
        mask_state: MaskState,
        needs_stencil: bool,
    ) -> Self {
        Self {
            pipelines,
            num_masks,
            mask_state,
            descriptors,
            needs_stencil,
            dynamic_vertex_buffer,
            page_blend_binds: &[],
            page_blend_indices: &[],
            bound: Bound::default(),
        }
    }

    pub fn set_page_blend_binds(
        &mut self,
        binds: &'encoder [(Arc<AtlasPage>, wgpu::BindGroup)],
        indices: &'encoder [usize],
    ) {
        self.page_blend_binds = binds;
        self.page_blend_indices = indices;
    }

    /// Gives the pass the draw that waits for the next one (see `Bound::waiting`). To be called
    /// after the last command.
    pub fn flush(&self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        if let Some(draw) = self.bound.waiting.take() {
            render_pass.draw_indexed(
                draw.first_index..draw.first_index + draw.num_indices,
                draw.base_vertex,
                draw.instance..draw.instance + draw.instances,
            );
        }
    }

    fn set_pipeline(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        pipeline: &'encoder wgpu::RenderPipeline,
    ) {
        if self.bound.pipeline.get() != Some(pipeline) {
            self.flush(render_pass);
            render_pass.set_pipeline(pipeline);
            self.bound.pipeline.set(Some(pipeline));
            // (Set again after another pipeline: they don't all have a group 2.)
            self.bound.group2.set(None);
        }
    }

    fn set_group2(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.bound.group2.get() != Some(bind_group) {
            self.flush(render_pass);
            render_pass.set_bind_group(2, bind_group, &[]);
            self.bound.group2.set(Some(bind_group));
        }
    }

    fn set_stencil(&self, render_pass: &mut wgpu::RenderPass<'encoder>, reference: u32) {
        if self.bound.stencil.get() != Some(reference) {
            self.flush(render_pass);
            render_pass.set_stencil_reference(reference);
            self.bound.stencil.set(Some(reference));
        }
    }

    pub fn execute(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        command: &'encoder DrawCommand,
    ) {
        if self.needs_stencil {
            match self.mask_state {
                MaskState::NoMask => {}
                MaskState::DrawMaskStencil => {
                    self.set_stencil(render_pass, self.num_masks - 1);
                }
                MaskState::DrawMaskedContent => {
                    self.set_stencil(render_pass, self.num_masks);
                }
                MaskState::ClearMaskStencil => {
                    self.set_stencil(render_pass, self.num_masks);
                }
            }
        }

        match command {
            DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset,
                smoothing,
                blend_mode,
                render_stage3d,
            } => self.render_bitmap(
                render_pass,
                bitmap,
                *instance_index,
                *smoothing,
                *blend_mode,
                *render_stage3d,
                *vertex_offset,
            ),
            DrawCommand::RenderTexture {
                _texture,
                binds,
                instance_index,
                blend_mode,
            } => self.render_texture(render_pass, *instance_index, binds, *blend_mode),
            DrawCommand::RenderShape {
                shape,
                instance_index,
            } => self.render_shape(render_pass, shape, *instance_index),
            DrawCommand::DrawRect { instance_index } => {
                self.draw_rect(render_pass, *instance_index)
            }
            DrawCommand::DrawLine { instance_index } => {
                self.draw_lines::<false>(render_pass, *instance_index)
            }
            DrawCommand::DrawLineRect { instance_index } => {
                self.draw_lines::<true>(render_pass, *instance_index)
            }
            DrawCommand::PushMask => self.push_mask(render_pass),
            DrawCommand::ActivateMask => self.activate_mask(render_pass),
            DrawCommand::DeactivateMask => self.deactivate_mask(render_pass),
            DrawCommand::PopMask => self.pop_mask(render_pass),
            DrawCommand::RenderAlphaMask {
                maskee,
                mask,
                binds,
                instance_index,
            } => self.render_alpha_mask(render_pass, maskee, mask, binds, *instance_index),
            DrawCommand::Scissor(rect) => {
                self.flush(render_pass);
                render_pass.set_scissor_rect(rect.x, rect.y, rect.width, rect.height);
            }
            DrawCommand::RenderAtlas {
                page,
                instance_index,
                vertex_offset,
                blend_mode,
                ..
            } => {
                self.prep_bitmap(render_pass, &page.binds, *blend_mode, false);
                self.draw(
                    render_pass,
                    self.dynamic_vertex_buffer.slice(*vertex_offset..),
                    self.descriptors.quad.indices.slice(..),
                    6,
                    *instance_index,
                );
            }
            DrawCommand::BlendAtlas {
                page,
                instance_index,
                blend_mode,
                ..
            } => {
                let pipeline = self
                    .pipelines
                    .complex_blend_page(self.descriptors, *blend_mode);
                self.set_pipeline(
                    render_pass,
                    if self.needs_stencil {
                        pipeline.pipeline_for(self.mask_state)
                    } else {
                        pipeline.stencilless_pipeline()
                    },
                );
                let (&index, remaining) = self
                    .page_blend_indices
                    .split_first()
                    .expect("a page blend must have its backdrop and page bound");
                self.page_blend_indices = remaining;
                let (source, binds) = &self.page_blend_binds[index];
                debug_assert!(Arc::ptr_eq(source, page));
                self.set_group2(render_pass, binds);
                self.draw(
                    render_pass,
                    self.descriptors.quad.vertices_pos_uv.slice(..),
                    self.descriptors.quad.indices.slice(..),
                    6,
                    *instance_index,
                );
            }
            DrawCommand::Pile { data, tiles, .. } => {
                let pipeline = self.pipelines.pile(self.descriptors);
                self.set_pipeline(
                    render_pass,
                    if self.needs_stencil {
                        pipeline.pipeline_for(self.mask_state)
                    } else {
                        pipeline.stencilless_pipeline()
                    },
                );
                self.set_group2(render_pass, &data.binds);
                self.flush(render_pass);
                render_pass.set_vertex_buffer(0, data.tiles.slice(..));
                self.bound.vertices.set(None);
                render_pass.draw(0..6, tiles.clone());
            }
        }
    }

    pub fn prep_color(&self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.color.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(render_pass, self.pipelines.color.stencilless_pipeline());
        }
    }

    pub fn prep_lines(&self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.lines.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(render_pass, self.pipelines.lines.stencilless_pipeline());
        }
    }

    pub fn prep_gradient(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.gradients.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(render_pass, self.pipelines.gradients.stencilless_pipeline());
        }

        self.set_group2(render_pass, bind_group);
    }

    pub fn prep_bitmap(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
        blend_mode: TrivialBlend,
        render_stage3d: bool,
    ) {
        match (self.needs_stencil, render_stage3d) {
            (true, true) => {
                self.set_pipeline(render_pass, &self.pipelines.bitmap_opaque_dummy_stencil);
            }
            (true, false) => {
                self.set_pipeline(
                    render_pass,
                    self.pipelines
                        .bitmap(blend_mode)
                        .pipeline_for(self.mask_state),
                );
            }
            (false, true) => {
                self.set_pipeline(render_pass, &self.pipelines.bitmap_opaque);
            }
            (false, false) => {
                self.set_pipeline(
                    render_pass,
                    self.pipelines.bitmap(blend_mode).stencilless_pipeline(),
                );
            }
        }

        self.set_group2(render_pass, bind_group);
    }

    pub fn prep_alpha_mask(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.stencilless_pipeline(),
            );
        }

        self.set_group2(render_pass, bind_group);
    }

    pub fn draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        vertices: wgpu::BufferSlice<'encoder>,
        indices: wgpu::BufferSlice<'encoder>,
        num_indices: u32,
        instance_index: u32,
    ) {
        self.bound.kind.set(crate::perf_counters::DRAWS_QUAD);
        self.draw_at(
            render_pass,
            vertices,
            (indices, wgpu::IndexFormat::Uint32),
            0,
            0,
            num_indices,
            instance_index,
        );
    }

    /// `draw`, from `first_index` in `indices` (of the given format) and with `base_vertex`
    /// added to them.
    #[allow(clippy::too_many_arguments)]
    fn draw_at(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        vertices: wgpu::BufferSlice<'encoder>,
        indices: (wgpu::BufferSlice<'encoder>, wgpu::IndexFormat),
        first_index: u32,
        base_vertex: i32,
        num_indices: u32,
        instance_index: u32,
    ) {
        if self.bound.vertices.get() != Some(vertices) {
            self.flush(render_pass);
            render_pass.set_vertex_buffer(0, vertices);
            self.bound.vertices.set(Some(vertices));
        }
        if self.bound.indices.get() != Some(indices) {
            self.flush(render_pass);
            render_pass.set_index_buffer(indices.0, indices.1);
            self.bound.indices.set(Some(indices));
        }
        let counts = &self.bound.counts;
        counts.draws.set(counts.draws.get().wrapping_add(1));
        counts.count_kind(
            self.bound.kind.get(),
            self.bound.waiting.get().is_some(),
            num_indices,
        );
        // (One still waiting: nothing was set since.)
        if let Some(draw) = self.bound.waiting.get()
            && (draw.first_index, draw.base_vertex, draw.num_indices)
                == (first_index, base_vertex, num_indices)
            && draw.instance + draw.instances == instance_index
            && instancing()
        {
            counts.repeats.set(counts.repeats.get().wrapping_add(1));
            self.bound.waiting.set(Some(Waiting {
                instances: draw.instances + 1,
                ..draw
            }));
            return;
        }
        self.flush(render_pass);
        self.bound.waiting.set(Some(Waiting {
            first_index,
            base_vertex,
            num_indices,
            instance: instance_index,
            instances: 1,
        }));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_bitmap(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bitmap: &'encoder BitmapHandle,
        instance_index: u32,
        smoothing: bool,
        blend_mode: TrivialBlend,
        render_stage3d: bool,
        vertex_offset: Option<wgpu::BufferAddress>,
    ) {
        let texture = as_texture(bitmap);

        let descriptors = self.descriptors;
        let bind = texture.bind_group(
            false,
            smoothing,
            &descriptors.device,
            &descriptors.bind_layouts.bitmap,
            bitmap,
            &descriptors.bitmap_samplers,
        );
        self.prep_bitmap(render_pass, &bind.bind_group, blend_mode, render_stage3d);

        let vertex_slice = if let Some(vertex_offset) = vertex_offset {
            self.dynamic_vertex_buffer.slice(vertex_offset..)
        } else {
            self.descriptors.quad.vertices_pos_uv.slice(..)
        };

        self.draw(
            render_pass,
            vertex_slice,
            self.descriptors.quad.indices.slice(..),
            6,
            instance_index,
        );
    }

    pub fn render_texture(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instance_index: u32,
        bind_group: &'encoder wgpu::BindGroup,
        blend_mode: TrivialBlend,
    ) {
        self.prep_bitmap(render_pass, bind_group, blend_mode, false);

        self.draw(
            render_pass,
            self.descriptors.quad.vertices_pos_uv.slice(..),
            self.descriptors.quad.indices.slice(..),
            6,
            instance_index,
        );
    }

    pub fn render_shape(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        shape: &'encoder ShapeHandle,
        instance_index: u32,
    ) {
        let mesh = as_mesh(shape);
        for draw in &mesh.draws {
            let num_indices = if self.mask_state != MaskState::DrawMaskStencil
                && self.mask_state != MaskState::ClearMaskStencil
            {
                draw.num_indices
            } else {
                // Omit strokes when drawing a mask stencil.
                draw.num_mask_indices
            };
            if num_indices == 0 {
                continue;
            }

            match &draw.draw_type {
                DrawType::Color => {
                    self.prep_color(render_pass);
                    self.bound.kind.set(crate::perf_counters::DRAWS_COLOR);
                }
                DrawType::Gradient { bind_group, .. } => {
                    self.prep_gradient(render_pass, bind_group);
                    self.bound.kind.set(crate::perf_counters::DRAWS_GRADIENT);
                }
                DrawType::Bitmap { binds, .. } => {
                    self.prep_bitmap(render_pass, &binds.bind_group, TrivialBlend::Normal, false);
                    self.bound.kind.set(crate::perf_counters::DRAWS_BITMAP_FILL);
                }
            }

            let (Some(vertices), Some(indices)) = (&mesh.vertices, &mesh.indices) else {
                continue;
            };
            // AQW build: the whole shared buffer bound once for all draws from it, each draw
            // starting at its vertices and indices in it (they start at multiples of the vertex
            // size there, see `VERTEX_BASE_MULTIPLE`; a shape made otherwise binds its own).
            let stride = match draw.draw_type {
                DrawType::Color => std::mem::size_of::<PosColorVertex>(),
                _ => std::mem::size_of::<PosUvVertex>(),
            } as wgpu::BufferAddress;
            let index_size = draw.index_format.byte_size() as wgpu::BufferAddress;
            let base_vertex = draw.vertices.start / stride;
            let first_index = draw.indices.start / index_size;
            // Turu: not on a driver without `base_vertex` (OpenGL ES 3.0 and 3.1).
            if self.descriptors.base_vertex
                && draw.vertices.start % stride == 0
                && draw.indices.start % index_size == 0
                && base_vertex <= i32::MAX as u64
                && first_index + u64::from(num_indices) <= u32::MAX as u64
            {
                self.draw_at(
                    render_pass,
                    vertices.buffer().slice(..),
                    (indices.buffer().slice(..), draw.index_format),
                    first_index as u32,
                    base_vertex as i32,
                    num_indices,
                    instance_index,
                );
            } else {
                self.draw_at(
                    render_pass,
                    vertices.buffer().slice(draw.vertices.clone()),
                    (
                        indices.buffer().slice(draw.indices.clone()),
                        draw.index_format,
                    ),
                    0,
                    0,
                    num_indices,
                    instance_index,
                );
            }
        }
    }

    pub fn render_alpha_mask(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        _maskee: &PoolOrArcTexture,
        _mask: &PoolOrArcTexture,
        bind_group: &'encoder wgpu::BindGroup,
        instance_index: u32,
    ) {
        if cfg!(feature = "render_debug_labels") {
            render_pass.push_debug_group("render_alpha_mask");
        }

        self.prep_alpha_mask(render_pass, bind_group);

        self.draw(
            render_pass,
            self.descriptors.quad.vertices_pos.slice(..),
            self.descriptors.quad.indices.slice(..),
            6,
            instance_index,
        );

        if cfg!(feature = "render_debug_labels") {
            render_pass.pop_debug_group();
        }
    }

    pub fn draw_rect(&self, render_pass: &mut wgpu::RenderPass<'encoder>, instance_index: u32) {
        self.prep_color(render_pass);

        self.draw(
            render_pass,
            self.descriptors.quad.vertices_pos_color.slice(..),
            self.descriptors.quad.indices.slice(..),
            6,
            instance_index,
        );
    }

    pub fn draw_lines<const RECT: bool>(
        &self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instance_index: u32,
    ) {
        self.prep_lines(render_pass);

        self.draw(
            render_pass,
            self.descriptors.quad.vertices_pos_color.slice(..),
            if RECT {
                self.descriptors.quad.indices_line_rect.slice(..)
            } else {
                self.descriptors.quad.indices_line.slice(..)
            },
            if RECT { 5 } else { 2 },
            instance_index,
        );
    }

    pub fn push_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(
            self.mask_state == MaskState::NoMask || self.mask_state == MaskState::DrawMaskedContent
        );
        self.num_masks += 1;
        self.mask_state = MaskState::DrawMaskStencil;
        self.set_stencil(render_pass, self.num_masks - 1);
    }

    pub fn activate_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::DrawMaskStencil);
        self.mask_state = MaskState::DrawMaskedContent;
        self.set_stencil(render_pass, self.num_masks);
    }

    pub fn deactivate_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::DrawMaskedContent);
        self.mask_state = MaskState::ClearMaskStencil;
        self.set_stencil(render_pass, self.num_masks);
    }

    pub fn pop_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::ClearMaskStencil);
        self.num_masks -= 1;
        self.set_stencil(render_pass, self.num_masks);
        if self.num_masks == 0 {
            self.mask_state = MaskState::NoMask;
        } else {
            self.mask_state = MaskState::DrawMaskedContent;
        };
    }

    pub fn num_masks(&self) -> u32 {
        self.num_masks
    }

    pub fn mask_state(&self) -> MaskState {
        self.mask_state
    }
}

pub enum Chunk<'a> {
    Draw {
        chunk: &'a [DrawCommand],
        needs_stencil: bool,
        transforms: &'a BufferBuilder,
        vertices: &'a BufferBuilder,
    },
    Blend {
        texture: PoolOrArcTexture,
        blend_mode: ChunkBlendMode,
        needs_stencil: bool,
        /// AQW build: where the (bounded) layer goes; `None` = full-size.
        rect: Option<LayerRect>,
        /// AQW build: only this part of it is drawn (see `super::still`).
        clip: Option<LayerRect>,
    },
}

#[derive(Debug)]
pub enum ChunkBlendMode {
    Complex(ComplexBlend),
    Shader(PixelBenderShaderHandle),
}

#[derive(Debug)]
pub enum DrawCommand {
    RenderBitmap {
        bitmap: BitmapHandle,
        instance_index: u32,
        vertex_offset: Option<wgpu::BufferAddress>,
        smoothing: bool,
        blend_mode: TrivialBlend,
        render_stage3d: bool,
    },
    RenderTexture {
        _texture: PoolOrArcTexture,
        binds: wgpu::BindGroup,
        instance_index: u32,
        blend_mode: TrivialBlend,
    },
    RenderAlphaMask {
        maskee: PoolOrArcTexture,
        mask: PoolOrArcTexture,
        binds: wgpu::BindGroup,
        instance_index: u32,
    },
    RenderShape {
        shape: ShapeHandle,
        instance_index: u32,
    },
    DrawRect {
        instance_index: u32,
    },
    DrawLine {
        instance_index: u32,
    },
    DrawLineRect {
        instance_index: u32,
    },
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    /// AQW build: clip the following draws to an atlas slot.
    Scissor(LayerRect),
    /// AQW build: composite a layer from its atlas slot (`vertex_offset`: the slot's quad).
    RenderAtlas {
        page: Arc<AtlasPage>,
        /// Entire destination quad, including padding.
        rect: LayerRect,
        instance_index: u32,
        vertex_offset: wgpu::BufferAddress,
        blend_mode: TrivialBlend,
    },
    /// AQW build: blend a layer from its atlas slot with the backdrop in `rect`.
    /// The transform places the shared unit quad and supplies its texel endpoints (`rect` is
    /// smaller than it where the blend is clipped).
    BlendAtlas {
        page: Arc<AtlasPage>,
        instance_index: u32,
        blend_mode: ComplexBlend,
        rect: LayerRect,
        /// Shares only the preceding overlay's transform upload, never its backdrop.
        separate_pass: bool,
    },
    /// AQW build: blend all the layers over some tiles (see `super::piles`), after copying those
    /// rectangles of the backdrop. Always the first of its pass.
    Pile {
        data: Arc<super::piles::Drawn>,
        tiles: std::ops::Range<u32>,
        copies: std::ops::Range<u32>,
    },
}

#[cfg(any(feature = "profile-with-tracy", feature = "render_debug_labels"))]
impl DrawCommand {
    pub fn name(&self) -> &'static str {
        match self {
            DrawCommand::RenderBitmap { .. } => "render bitmap",
            DrawCommand::RenderShape { .. } => "render shape",
            DrawCommand::RenderTexture { .. } => "render texture",
            DrawCommand::DrawRect { .. } => "draw rect",
            DrawCommand::DrawLine { .. } => "draw line",
            DrawCommand::DrawLineRect { .. } => "draw line rect",
            DrawCommand::PushMask => "push mask",
            DrawCommand::ActivateMask => "activate mask",
            DrawCommand::DeactivateMask => "deactivate mask",
            DrawCommand::PopMask => "pop mask",
            DrawCommand::RenderAlphaMask { .. } => "render alpha mask",
            DrawCommand::Scissor(..) => "scissor",
            DrawCommand::RenderAtlas { .. } => "render atlas",
            DrawCommand::BlendAtlas { .. } => "blend atlas",
            DrawCommand::Pile { .. } => "pile",
        }
    }
}

#[derive(Copy, Clone)]
pub enum LayerRef<'a> {
    None,
    Current,
    Parent(&'a CommandTarget),
}

/// Replaces every blend with a RenderBitmap, with the subcommands rendered out to a temporary texture
/// Every complex blend will be its own item, but every other draw will be chunked together.
/// AQW build: each chunk goes to `sink` (which draws it) as soon as it is complete.
#[expect(clippy::too_many_arguments)]
pub fn draw_chunks<'encoder, 'global: 'encoder>(
    commands: CommandList,
    placed: Option<Placed>,
    descriptors: &'encoder Descriptors,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    dynamic_transforms: &'encoder DynamicTransforms,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    meshes: &'encoder Vec<Mesh>,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef,
    texture_pool: &'encoder mut TexturePool,
    opaque_target: bool,
    sink: ChunkSink<'encoder>,
) {
    WgpuCommandHandler::new(
        descriptors,
        staging_belt,
        dynamic_transforms,
        draw_encoder,
        meshes,
        quality,
        width,
        height,
        nearest_layer,
        texture_pool,
        opaque_target,
        sink,
    )
    .chunk_blends(commands, placed)
}

/// AQW build: for each command of a list, the part of the target it is clipped to and where it
/// may draw (for a mask, at its `PushMask`; empty if that isn't known yet): see `super::still`
/// and `draw_into_slots`.
pub struct Placed {
    /// The first so many commands clear their part of the target to a color.
    pub(super) clears: usize,
    pub(super) clips: Vec<Option<LayerRect>>,
    pub(super) areas: Vec<super::schedule::Area>,
}

/// AQW build: the most blended-child textures one draw chunk holds before it is drawn.
const MAX_TEXTURES_PER_CHUNK: usize = 16;

/// AQW build: where a blend layer sits in its parent target, in whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// AQW build: layer sizes are rounded up to this, so animated content reuses pooled textures.
const LAYER_GRANULARITY: u32 = 64;
/// AQW build: margin around the content bounds (antialiasing, hairlines, bitmap smoothing,
/// pixel snapping, curve flattening).
const LAYER_PADDING: f64 = 4.0;

/// AQW build: `RUFFLE_FULL_LAYERS` keeps every blend layer full-size, for A/B comparisons.
fn bounded_layers_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_FULL_LAYERS").is_none())
}

/// Screen-space bounds in pixels, from `origin` on (whole pixels).
struct PixelBounds {
    origin: (Twips, Twips),
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl PixelBounds {
    fn empty() -> Self {
        Self {
            origin: (Twips::ZERO, Twips::ZERO),
            x0: f64::INFINITY,
            y0: f64::INFINITY,
            x1: f64::NEG_INFINITY,
            y1: f64::NEG_INFINITY,
        }
    }

    /// Adds the rectangle (x0, y0)-(x1, y1) in local pixels, transformed by `matrix`.
    fn add(&mut self, matrix: &Matrix, x0: f64, y0: f64, x1: f64, y1: f64) {
        let (a, b, c, d) = (
            matrix.a as f64,
            matrix.b as f64,
            matrix.c as f64,
            matrix.d as f64,
        );
        let (tx, ty) = (
            (matrix.tx - self.origin.0).to_pixels(),
            (matrix.ty - self.origin.1).to_pixels(),
        );
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            let sx = a * x + c * y + tx;
            let sy = b * x + d * y + ty;
            self.x0 = self.x0.min(sx);
            self.y0 = self.y0.min(sy);
            self.x1 = self.x1.max(sx);
            self.y1 = self.y1.max(sy);
        }
    }
}

/// Adds the screen bounds of everything `commands` draws. Returns false if some bounds are
/// unknown (the layer must then stay full-size).
fn content_bounds(commands: &[Command], bounds: &mut PixelBounds) -> bool {
    for command in commands {
        match command {
            Command::RenderBitmap {
                transform, region, ..
            } => {
                if transform.perspective_projection.is_some() {
                    return false;
                }
                bounds.add(
                    &transform.matrix,
                    0.0,
                    0.0,
                    region.width() as f64,
                    region.height() as f64,
                );
            }
            Command::RenderShape { shape, transform } => {
                if transform.perspective_projection.is_some() {
                    return false;
                }
                let shape_bounds = &as_mesh(shape).bounds;
                if !shape_bounds.is_valid() {
                    continue;
                }
                bounds.add(
                    &transform.matrix,
                    shape_bounds.x_min.to_pixels(),
                    shape_bounds.y_min.to_pixels(),
                    shape_bounds.x_max.to_pixels(),
                    shape_bounds.y_max.to_pixels(),
                );
            }
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => {
                bounds.add(matrix, 0.0, 0.0, 1.0, 1.0);
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                if !content_bounds(&maskee_commands.commands, bounds)
                    || !content_bounds(&mask_commands.commands, bounds)
                {
                    return false;
                }
            }
            Command::Blend(commands, _) => {
                if !content_bounds(&commands.commands, bounds) {
                    return false;
                }
            }
            Command::RenderStage3D { .. } => return false,
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
    true
}

/// Moves everything `commands` draws by (-x, -y) pixels.
fn translate_commands(commands: &mut [Command], x: u32, y: u32) {
    let (dx, dy) = (Twips::from_pixels(x as f64), Twips::from_pixels(y as f64));
    let shift = |matrix: &mut Matrix| {
        matrix.tx -= dx;
        matrix.ty -= dy;
    };
    for command in commands {
        match command {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => shift(&mut transform.matrix),
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => shift(matrix),
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                translate_commands(&mut maskee_commands.commands, x, y);
                translate_commands(&mut mask_commands.commands, x, y);
            }
            Command::Blend(commands, _) => translate_commands(&mut commands.commands, x, y),
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

/// AQW build: the part of a `target_width` x `target_height` target that a blend layer needs.
///
/// Stock Ruffle made every blend layer as big as its target: in crowded AQW rooms that is
/// 700+ full-screen multisampled layers per frame (each cleared, drawn, resolved and
/// composited), most of them for one small avatar part, and the GPU becomes the bottleneck.
/// A layer covering just its content's bounds (padded, in whole pixels so rasterization is
/// identical) produces the same image: outside its content a layer is transparent, which
/// every blend mode handled here leaves unchanged.
///
/// `None` keeps the layer full-size: bounds unknown (Stage3D, 3D projection), or the layer
/// would cover most of the target anyway.
///
/// Also returns the padded content bounds before rounding up (what the atlas uses).
fn layer_rect_and_exact_size(
    commands: &CommandList,
    target_width: u32,
    target_height: u32,
) -> Option<(LayerRect, LayerRect)> {
    let target = LayerRect {
        x: 0,
        y: 0,
        width: target_width,
        height: target_height,
    };
    let (rect, exact) = layer_rects_within(commands, target)?;
    let most =
        (rect.width as u64 * rect.height as u64) * 2 > target_width as u64 * target_height as u64;
    // (A layer that draws nothing is never full-size.)
    (!most || exact.width == 0).then_some((rect, exact))
}

/// `layer_rect_and_exact_size` for the part `target` of a page that stands for a target of its
/// own (see `draw_into_slots`), however much of it the layer covers.
fn layer_rects_within(commands: &CommandList, target: LayerRect) -> Option<(LayerRect, LayerRect)> {
    if !bounded_layers_enabled() {
        return None;
    }
    // (From the corner of its own target on, so that it's rounded the same wherever in the page
    // that is.)
    let mut bounds = PixelBounds::empty();
    bounds.origin = (
        Twips::from_pixels_i32(target.x as i32),
        Twips::from_pixels_i32(target.y as i32),
    );
    if !content_bounds(&commands.commands, &mut bounds) {
        return None;
    }
    let smallest = LayerRect {
        x: target.x,
        y: target.y,
        width: LAYER_GRANULARITY.min(target.width),
        height: LAYER_GRANULARITY.min(target.height),
    };
    if bounds.x0 > bounds.x1 || bounds.y0 > bounds.y1 {
        // Draws nothing.
        return Some((
            smallest,
            LayerRect {
                width: 0,
                height: 0,
                ..smallest
            },
        ));
    }
    // Far-off coordinates (or NaN) stay full-size, so shifting the commands can't overflow.
    if ![bounds.x0, bounds.y0, bounds.x1, bounds.y1]
        .iter()
        .all(|v| v.is_finite() && v.abs() < 1.0e6)
    {
        return None;
    }
    let x0 = (bounds.x0 - LAYER_PADDING).floor().max(0.0);
    let y0 = (bounds.y0 - LAYER_PADDING).floor().max(0.0);
    let x1 = (bounds.x1 + LAYER_PADDING).ceil().min(target.width as f64);
    let y1 = (bounds.y1 + LAYER_PADDING).ceil().min(target.height as f64);
    if x1 <= x0 || y1 <= y0 {
        // Entirely outside the target.
        return Some((
            smallest,
            LayerRect {
                width: 0,
                height: 0,
                ..smallest
            },
        ));
    }
    let exact = LayerRect {
        x: target.x + x0 as u32,
        y: target.y + y0 as u32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    let round_up = |v: u32| v.div_ceil(LAYER_GRANULARITY) * LAYER_GRANULARITY;
    let width = round_up((x1 - x0) as u32).min(target.width);
    let height = round_up((y1 - y0) as u32).min(target.height);
    // Rounding up may push the layer past the right/bottom edge; slide it back inside.
    Some((
        LayerRect {
            x: target.x + (x0 as u32).min(target.width - width),
            y: target.y + (y0 as u32).min(target.height - height),
            width,
            height,
        },
        exact,
    ))
}

/// AQW build: the shared layer atlas.
///
/// Every blend layer used to be its own offscreen target: a pooled texture, at least one render
/// pass to draw its content (plus a resolve pass with MSAA), and a bind group to composite it.
/// Crowded AQW rooms have ~400 such layers per frame (avatar parts with Multiply/Add/Overlay),
/// so most of a frame's render passes were per-layer overhead. Now the content of the next
/// batch of layers whose content has no blends of its own ("leaf" layers) is drawn side by side
/// into one shared page texture: a handful of passes and one resolve for the whole batch, then
/// each layer is composited from its slot.
///
/// Same image: a layer's content is moved by whole pixels into its slot (rasterization is
/// identical, with or without MSAA) and clipped to the slot with a scissor rectangle (as the
/// layer's own texture edges clipped it). Trivial blends composite a quad sampling the slot
/// texel for texel; complex blends (Overlay etc.) copy the slot into a texture of the layer's
/// size and blend exactly as before. Layers that aren't leaves, aren't bounded, or don't fit a
/// page use the old path. At most two pages per target level are alive at a time (the chunk
/// holding composites from the previous page is drawn before the next page is rendered).
/// `RUFFLE_NO_ATLAS` turns this off, for A/B comparisons.
const ATLAS_PAGE_WIDTH: u32 = 2048;
const ATLAS_PAGE_MAX_HEIGHT: u32 = 1024;
const ATLAS_MAX_LAYERS_PER_PAGE: usize = 256;

fn atlas_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_ATLAS").is_none())
        && crate::ATLAS_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// AQW build, OFF unless `RUFFLE_PAGE_BLENDS` is set (a `page-blends` file next to the exe):
/// a complex blend (overlay, hard light...) of a layer in the atlas reads the layer straight
/// from its page and the backdrop from the target's one blend buffer, as a draw at the start
/// of the next chunk (`DrawCommand::BlendAtlas`). Was, per blend: the slot copied to a pooled
/// texture, the backdrop copied to another, a bind group made for the two. The same pixels
/// are read and written; a crowded room has 150 to 280 of these in every picture.
pub(crate) fn page_blends_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var_os("RUFFLE_PAGE_BLENDS").is_some();
        if enabled {
            tracing::info!(
                target: "ruffle_aqw_perf",
                "complex blends read their layers from the atlas pages (RUFFLE_PAGE_BLENDS)"
            );
        }
        enabled
    })
}

/// AQW build: `RUFFLE_NO_PASS_SORT` keeps every list in its own order, for comparisons.
fn schedule_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_PASS_SORT").is_none())
}

/// `drawn_area` of a shape: the same box, without going through its corners.
#[inline]
fn shape_area(
    shape: &ShapeHandle,
    transform: &Transform,
    target: super::schedule::Area,
) -> super::schedule::Area {
    if transform.perspective_projection.is_some() {
        return target;
    }
    let bounds = &as_mesh(shape).bounds;
    if !bounds.is_valid() {
        return super::schedule::Area::EMPTY;
    }
    const TWIP: f32 = 1.0 / 20.0;
    let (x0, x1) = (
        bounds.x_min.get() as f32 * TWIP,
        bounds.x_max.get() as f32 * TWIP,
    );
    let (y0, y1) = (
        bounds.y_min.get() as f32 * TWIP,
        bounds.y_max.get() as f32 * TWIP,
    );
    let m = &transform.matrix;
    let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    let (hx, hy) = ((x1 - x0) * 0.5, (y1 - y0) * 0.5);
    let x = m.a * cx + m.c * cy + m.tx.get() as f32 * TWIP;
    let y = m.b * cx + m.d * cy + m.ty.get() as f32 * TWIP;
    // (A pixel more than a layer's margin, for what `f32` rounds.)
    let margin = LAYER_PADDING as f32 + 1.0;
    let ex = m.a.abs() * hx + m.c.abs() * hy + margin;
    let ey = m.b.abs() * hx + m.d.abs() * hy + margin;
    if !(x.abs() + ex < 1.0e6 && y.abs() + ey < 1.0e6) {
        return target;
    }
    let area = super::schedule::Area {
        x0: (x - ex).max(0.0) as u32,
        y0: (y - ey).max(0.0) as u32,
        x1: ((x + ex).max(0.0) as u32 + 1).min(target.x1),
        y1: ((y + ey).max(0.0) as u32 + 1).min(target.y1),
    };
    if x + ex <= 0.0 || y + ey <= 0.0 {
        super::schedule::Area::EMPTY
    } else {
        area
    }
}

/// Whether `schedule` can move a command that isn't a layer in the atlas or part of a mask.
fn movable(command: Option<&Command>) -> bool {
    matches!(
        command,
        Some(
            Command::RenderShape { .. }
                | Command::RenderBitmap { .. }
                | Command::DrawRect { .. }
                | Command::DrawLine { .. }
                | Command::DrawLineRect { .. }
                | Command::RenderAlphaMask { .. }
        )
    )
}

enum MaskPart {
    Push,
    Activate,
    Deactivate,
    Pop,
    /// Something drawn, and where (`None`: it can't be told, or moved).
    Draw(Option<super::schedule::Area>),
}

/// The `PopMask` of the `PushMask` at `index`, and where the mask and all that's in it may
/// draw: its color is what is drawn between `ActivateMask` and `DeactivateMask`, where the
/// mask is. (The end of the list and `None`, if it isn't closed there.)
fn mask_extent(
    count: usize,
    index: usize,
    part: impl Fn(usize) -> MaskPart,
) -> (usize, Option<super::schedule::Area>) {
    use super::schedule::Area;
    struct Mask {
        shape: Area,
        content: Area,
        masking: bool,
    }
    let mut masks: Vec<Mask> = Vec::new();
    let mut known = true;
    for at in index..count {
        match part(at) {
            MaskPart::Push => masks.push(Mask {
                shape: Area::EMPTY,
                content: Area::EMPTY,
                masking: true,
            }),
            MaskPart::Activate => {
                if let Some(mask) = masks.last_mut() {
                    mask.masking = false;
                }
            }
            MaskPart::Deactivate => {
                if let Some(mask) = masks.last_mut() {
                    mask.masking = true;
                }
            }
            MaskPart::Pop => {
                let Some(mask) = masks.pop() else { break };
                let area = mask.content.intersect(mask.shape);
                let area = if area.is_empty() { Area::EMPTY } else { area };
                match masks.last_mut() {
                    Some(outer) if outer.masking => outer.shape = outer.shape.union(area),
                    Some(outer) => outer.content = outer.content.union(area),
                    None => return (at, known.then_some(area)),
                }
            }
            MaskPart::Draw(area) => match (area, masks.last_mut()) {
                (Some(area), Some(mask)) if mask.masking => mask.shape = mask.shape.union(area),
                (Some(area), Some(mask)) => mask.content = mask.content.union(area),
                _ => known = false,
            },
        }
    }
    (count - 1, None)
}

/// `look` at every command: at its mesh or texture, most of which aren't in the processor's
/// caches, so with thousands of them that is done on several cores.
///
/// # Safety
///
/// What isn't `Sync` in a command is behind its handles: a texture's cells (its bind groups, how
/// often it was copied) and those of its wgpu objects. So `look` may only read the plain fields
/// of commands, meshes and textures (ids, bounds, sizes, transforms) and a texture's version,
/// which is atomic: it must neither touch a cell nor clone or drop a handle.
unsafe fn look_at<T, R: Send>(commands: &[T], look: impl Fn(&T) -> R + Sync) -> Vec<R> {
    const SHARE: usize = 1024;
    if commands.len() <= 2 * SHARE {
        return commands.iter().map(look).collect();
    }
    struct Looked<'a, T>(&'a [T]);
    // SAFETY: the caller's promise; the list isn't changed while it is borrowed here.
    unsafe impl<T> Sync for Looked<'_, T> {}
    impl<T> Looked<'_, T> {
        fn at(&self, index: usize) -> &T {
            &self.0[index]
        }
    }
    use rayon::prelude::*;
    let count = commands.len();
    let commands = Looked(commands);
    (0..count)
        .into_par_iter()
        .with_min_len(SHARE)
        .map(|index| look(commands.at(index)))
        .collect()
}

/// AQW build: the commands of the stage as `super::still` looks at them.
pub(super) fn stage_units(
    commands: &[Command],
    width: u32,
    height: u32,
) -> Vec<super::still::Unit> {
    use super::schedule::Area;
    use super::still::{Mixer, Unit};
    let target = Area {
        x0: 0,
        y0: 0,
        x1: width,
        y1: height,
    };
    let area_of = |command: &Command| -> Option<Area> {
        Some(match command {
            Command::RenderShape { shape, transform } => shape_area(shape, transform, target),
            Command::Blend(list, RenderBlendMode::Builtin(_)) => drawn_area(&list.commands, target),
            Command::RenderAlphaMask {
                maskee_commands, ..
            } => drawn_area(&maskee_commands.commands, target),
            Command::RenderBitmap { .. }
            | Command::DrawRect { .. }
            | Command::DrawLine { .. }
            | Command::DrawLineRect { .. } => drawn_area(std::slice::from_ref(command), target),
            // (They may read or change anything.)
            _ => return None,
        })
    };
    let look = |command: &Command| -> (Option<u64>, Option<Area>) {
        let area = area_of(command);
        let mut mixer = Mixer::new(1);
        let hash = mix_command(command, &mut mixer).map(|()| mixer.finish());
        (hash, area)
    };
    // SAFETY: ids, bounds, sizes, transforms and versions are all it reads.
    let looks = unsafe { look_at(commands, look) };
    let mut units = Vec::with_capacity(commands.len());
    let mut index = 0;
    while index < commands.len() {
        if !matches!(commands[index], Command::PushMask) {
            let (hash, area) = looks[index];
            units.push(Unit {
                start: index as u32,
                end: index as u32,
                hash: area.and(hash),
                area: area.unwrap_or(target),
            });
            index += 1;
            continue;
        }
        let (end, area) = mask_extent(commands.len(), index, |at| match &commands[at] {
            Command::PushMask => MaskPart::Push,
            Command::ActivateMask => MaskPart::Activate,
            Command::DeactivateMask => MaskPart::Deactivate,
            Command::PopMask => MaskPart::Pop,
            _ => MaskPart::Draw(looks[at].1),
        });
        let mut mixer = Mixer::new(2);
        let hash = area
            .and_then(|_| {
                looks[index..=end].iter().try_for_each(|&(hash, _)| {
                    mixer.add(hash?);
                    Some(())
                })
            })
            .map(|()| mixer.finish());
        units.push(Unit {
            start: index as u32,
            end: end as u32,
            hash,
            area: area.unwrap_or(target),
        });
        index = end + 1;
    }
    units
}

/// Adds everything that decides what a command draws. `None`: that can't be told.
fn mix_command(command: &Command, mixer: &mut super::still::Mixer) -> Option<()> {
    use super::still::Mixer;
    fn matrix(m: &Matrix, mixer: &mut Mixer) {
        mixer.add(u64::from(m.a.to_bits()) << 32 | u64::from(m.b.to_bits()));
        mixer.add(u64::from(m.c.to_bits()) << 32 | u64::from(m.d.to_bits()));
        mixer.add(u64::from(m.tx.get() as u32) << 32 | u64::from(m.ty.get() as u32));
    }
    fn transform(t: &Transform, mixer: &mut Mixer) -> Option<()> {
        if t.perspective_projection.is_some() {
            return None;
        }
        matrix(&t.matrix, mixer);
        mixer.add(t.tz.to_bits());
        let c = &t.color_transform;
        let pack = |a: i16, b: i16, c: i16, d: i16| {
            u64::from(a as u16) << 48
                | u64::from(b as u16) << 32
                | u64::from(c as u16) << 16
                | u64::from(d as u16)
        };
        mixer.add(pack(
            c.r_multiply.get(),
            c.g_multiply.get(),
            c.b_multiply.get(),
            c.a_multiply.get(),
        ));
        mixer.add(pack(c.r_add, c.g_add, c.b_add, c.a_add));
        Some(())
    }
    fn list(commands: &CommandList, mixer: &mut Mixer) -> Option<()> {
        mixer.add(commands.commands.len() as u64);
        commands
            .commands
            .iter()
            .try_for_each(|c| mix_command(c, mixer))
    }
    match command {
        Command::RenderShape {
            shape,
            transform: t,
        } => {
            let mesh = as_mesh(shape);
            mixer.add(mesh.id << 4 | 1);
            for bitmap in &mesh.bitmaps {
                let (id, version) = as_texture(bitmap).stamp();
                mixer.add(id);
                mixer.add(version);
            }
            transform(t, mixer)?;
        }
        Command::RenderBitmap {
            bitmap,
            transform: t,
            smoothing,
            pixel_snapping,
            region,
        } => {
            let (id, version) = as_texture(bitmap).stamp();
            mixer.add(id << 4 | 2);
            mixer.add(version);
            transform(t, mixer)?;
            mixer.add(u64::from(*smoothing) << 8 | *pixel_snapping as u64);
            mixer.add(u64::from(region.x_min) << 32 | u64::from(region.y_min));
            mixer.add(u64::from(region.x_max) << 32 | u64::from(region.y_max));
        }
        Command::DrawRect { color, matrix: m }
        | Command::DrawLine { color, matrix: m }
        | Command::DrawLineRect { color, matrix: m } => {
            let kind = match command {
                Command::DrawRect { .. } => 3,
                Command::DrawLine { .. } => 4,
                _ => 5,
            };
            mixer.add(
                u64::from(u32::from_le_bytes([color.r, color.g, color.b, color.a])) << 4 | kind,
            );
            matrix(m, mixer);
        }
        Command::PushMask => mixer.add(6),
        Command::ActivateMask => mixer.add(7),
        Command::DeactivateMask => mixer.add(8),
        Command::PopMask => mixer.add(9),
        Command::Blend(commands, RenderBlendMode::Builtin(mode)) => {
            mixer.add((*mode as u64) << 4 | 10);
            list(commands, mixer)?;
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => {
            mixer.add(11);
            list(maskee_commands, mixer)?;
            list(mask_commands, mixer)?;
        }
        Command::RenderStage3D { .. } | Command::Blend(_, RenderBlendMode::Shader(_)) => {
            return None;
        }
    }
    Some(())
}

/// Where `commands` may draw (with the margin a layer gets), or all of `target` if that isn't
/// known.
fn drawn_area(commands: &[Command], target: super::schedule::Area) -> super::schedule::Area {
    let mut bounds = PixelBounds::empty();
    if !content_bounds(commands, &mut bounds) {
        return target;
    }
    if bounds.x0 > bounds.x1 || bounds.y0 > bounds.y1 {
        // (Draws nothing.)
        return super::schedule::Area::EMPTY;
    }
    if ![bounds.x0, bounds.y0, bounds.x1, bounds.y1]
        .iter()
        .all(|v| v.is_finite())
    {
        return target;
    }
    let clip = |v: f64, max: u32| v.clamp(0.0, f64::from(max)) as u32;
    super::schedule::Area {
        x0: clip((bounds.x0 - LAYER_PADDING).floor(), target.x1),
        y0: clip((bounds.y0 - LAYER_PADDING).floor(), target.y1),
        x1: clip((bounds.x1 + LAYER_PADDING).ceil(), target.x1),
        y1: clip((bounds.y1 + LAYER_PADDING).ceil(), target.y1),
    }
}

/// Whether something in the list blends with a target above it (Alpha, Erase, a shader):
/// drawing the list then changes or reads more than its own layer.
fn acts_on_parent(list: &CommandList) -> bool {
    list.commands.iter().any(|command| match command {
        Command::Blend(list, mode) => {
            matches!(
                BlendType::from(mode.clone()),
                BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                    | BlendType::Shader(_)
            ) || acts_on_parent(list)
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => acts_on_parent(maskee_commands) || acts_on_parent(mask_commands),
        _ => false,
    })
}

/// Bound the pairwise checks even for a very long run of tiny overlays.
pub(super) const MAX_OVERLAY_BATCH: usize = 16;

fn overlay_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_OVERLAY_BATCH").is_none())
}

fn interleaved_overlays_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_INTERLEAVED_OVERLAYS").is_none())
}

#[derive(Clone, Copy)]
enum AtlasDraw<Id> {
    Overlay(Id, LayerRect),
    Trivial(LayerRect),
    Barrier,
}

/// A page shader reads one backdrop texel at the destination pixel. Compare the
/// full rounded quad with every earlier draw, including any trivial composites.
/// A trivial draw reads the live attachment, so it can overlap its predecessors.
/// Keep a pixel of separation even at touching edges.
fn overlay_batch_fits<Id: Eq>(
    mut previous: impl ExactSizeIterator<Item = AtlasDraw<Id>>,
    page: Id,
    rect: LayerRect,
    stencil: bool,
    scissor: bool,
    interleaved: bool,
) -> bool {
    !stencil
        && !scissor
        && (1..MAX_OVERLAY_BATCH).contains(&previous.len())
        && previous.all(|draw| match draw {
            AtlasDraw::Overlay(other, area) => {
                (interleaved || other == page) && separated(area, rect)
            }
            AtlasDraw::Trivial(area) => interleaved && separated(area, rect),
            AtlasDraw::Barrier => false,
        })
}

// All rectangles are clipped to the target in layer_rect_and_exact_size.
fn separated(a: LayerRect, b: LayerRect) -> bool {
    a.x + a.width < b.x || b.x + b.width < a.x || a.y + a.height < b.y || b.y + b.height < a.y
}

/// Consider only consecutive, standalone overlays. The next one must also force a
/// pass break, so the last overlay stays on the ordinary path. That preserves its
/// ability to merge with later draws, masks or a disjoint run, without changing
/// when an offscreen child can read its parent or how much buffer space it has.
fn overlay_upload_fits(
    len: usize,
    previous: LayerRect,
    prior_shared: bool,
    rect: LayerRect,
    next: Option<LayerRect>,
) -> bool {
    (1..MAX_OVERLAY_BATCH).contains(&len)
        && (len == 1 || prior_shared)
        && !separated(previous, rect)
        && next.is_some_and(|following| !separated(rect, following))
}

fn overlay_slot(command: &DrawCommand) -> AtlasDraw<*const AtlasPage> {
    match command {
        DrawCommand::BlendAtlas {
            page,
            rect,
            blend_mode: ComplexBlend::Overlay,
            separate_pass: false,
            ..
        } => AtlasDraw::Overlay(Arc::as_ptr(page), *rect),
        DrawCommand::RenderAtlas { rect, .. } => AtlasDraw::Trivial(*rect),
        _ => AtlasDraw::Barrier,
    }
}

/// A rendered atlas page (resolved), with its bind group for compositing.
#[derive(Debug)]
pub struct AtlasPage {
    pub(crate) texture: PoolOrArcTexture,
    binds: wgpu::BindGroup,
    width: u32,
    height: u32,
}

impl AtlasPage {
    /// AQW build: for the layer cache's budget (see `crate::layer_cache`).
    pub fn bytes(&self) -> u64 {
        self.area() * 4
    }

    pub fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

/// A leaf blend layer of the current target that can go into the atlas.
#[derive(Clone)]
struct AtlasCandidate {
    /// Where the layer goes in the target: its exact padded bounds for trivial blends, the
    /// rounded `layer_rect` for complex blends (whose composite path pools textures by size).
    rect: LayerRect,
    /// The part of `rect` that anything is drawn in (its padded bounds).
    exact: LayerRect,
    blend_type: BlendType,
    /// The perf counter `blend` would have counted.
    counter: usize,
}

struct AtlasPlacement {
    page: Arc<AtlasPage>,
    x: u32,
    y: u32,
}

/// The atlas state of one target's command list, indexed like its commands.
#[derive(Default)]
struct AtlasLevel {
    candidates: Vec<Option<AtlasCandidate>>,
    placements: Vec<Option<AtlasPlacement>>,
    /// AQW build: each candidate's layer-cache key (see `crate::layer_cache`), and whether a
    /// miss is rendered into a page that is kept (its key repeated) or a page of this picture.
    keys: Vec<Option<u64>>,
    kept: Vec<bool>,
}

/// AQW build: moves everything `commands` draws by (dx, dy) pixels.
fn offset_commands(commands: &mut [Command], dx: i32, dy: i32) {
    let shift = |matrix: &mut Matrix| {
        matrix.tx += Twips::from_pixels_i32(dx);
        matrix.ty += Twips::from_pixels_i32(dy);
    };
    for command in commands {
        match command {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => shift(&mut transform.matrix),
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => shift(matrix),
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                offset_commands(&mut maskee_commands.commands, dx, dy);
                offset_commands(&mut mask_commands.commands, dx, dy);
            }
            Command::Blend(list, _) => offset_commands(&mut list.commands, dx, dy),
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

/// AQW build: draws each command list into its slot of a new `width` x `height` page (cleared
/// transparent), like drawing it into its own texture of the slot's size: moved by whole pixels
/// and clipped to the slot. Only for lists that `fits_slot` takes: the blend layers in them go
/// into the atlas together, and blends of different slots share passes (see `super::schedule`).
/// Returns the resolved page. Used for batched cacheAsBitmap filters (see `crate::cache_batch`).
#[expect(clippy::too_many_arguments)]
pub(crate) fn draw_into_slots<'global>(
    surface: &Surface,
    descriptors: &Descriptors,
    meshes: &Vec<Mesh>,
    staging_belt: &mut wgpu::util::StagingBelt,
    dynamic_transforms: &DynamicTransforms,
    draw_encoder: &mut Scope<'global, wgpu::CommandEncoder>,
    texture_pool: &mut TexturePool,
    width: u32,
    height: u32,
    slots: Vec<(CommandList, LayerRect)>,
) -> CommandTarget {
    let target = CommandTarget::new(
        descriptors,
        texture_pool,
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        wgpu::TextureFormat::Rgba8Unorm,
        surface.sample_count(),
        RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
        draw_encoder,
    );
    target.set_lazy_resolve();
    {
        let sink = ChunkSink {
            pipelines: &surface.pipelines,
            target: &target,
            blend_parent: LayerRef::None,
            num_masks: 0,
            mask_state: MaskState::NoMask,
            pending_blend: None,
            page_binds: Vec::new(),
            backdrop_pixels: 0,
        };
        let mut handler = WgpuCommandHandler::new(
            descriptors,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            meshes,
            surface.quality(),
            width,
            height,
            LayerRef::None,
            texture_pool,
            false,
            sink,
        );
        if slots.iter().all(|(list, _)| is_leaf(list)) {
            for (mut list, slot) in slots {
                offset_commands(&mut list.commands, slot.x as i32, slot.y as i32);
                // Chunks are drawn as soon as they're complete, so no pass is open here.
                crate::segments::maybe_cut(handler.descriptors, handler.draw_encoder);
                handler.clip_to(Some(slot));
                list.execute(&mut handler);
            }
            handler.finish();
        } else {
            let count = slots.iter().map(|(list, _)| list.commands.len()).sum();
            let mut commands = Vec::with_capacity(count);
            let mut clips = Vec::with_capacity(count);
            for (mut list, slot) in slots {
                offset_commands(&mut list.commands, slot.x as i32, slot.y as i32);
                clips.resize(clips.len() + list.commands.len(), Some(slot));
                commands.extend(list.commands.into_iter().map(Some));
            }
            let checks = handler.plan_atlas(&mut commands, &clips);
            let placed = Placed {
                clears: 0,
                clips,
                areas: Vec::new(),
            };
            handler.draw_placed(commands, checks, Some(placed));
        }
    }
    target.ensure_cleared(draw_encoder);
    target.resolve(draw_encoder);
    target
}

/// Whether a layer's content has no blends, alpha masks or Stage3D of its own.
pub(crate) fn is_leaf(commands: &CommandList) -> bool {
    !commands.commands.iter().any(|command| {
        matches!(
            command,
            Command::Blend(..) | Command::RenderAlphaMask { .. } | Command::RenderStage3D { .. }
        )
    })
}

/// Whether `draw_into_slots` can draw the list like in a texture of its own: leaf content, and
/// blends of leaf content that go into the atlas.
pub(crate) fn fits_slot(commands: &CommandList) -> bool {
    commands.commands.iter().all(|command| match command {
        Command::RenderAlphaMask { .. } | Command::RenderStage3D { .. } => false,
        Command::Blend(list, mode) => {
            blend_slots_enabled()
                && match BlendType::from(mode.clone()) {
                    BlendType::Trivial(_) => true,
                    BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                    | BlendType::Shader(_) => false,
                    BlendType::Complex(_) => page_blends_enabled(),
                }
                && is_leaf(list)
        }
        _ => true,
    })
}

/// `RUFFLE_NO_BLEND_SLOTS` draws each cached object with a blend in it by itself, for
/// comparisons.
fn blend_slots_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_BLEND_SLOTS").is_none()) && atlas_enabled()
}

/// AQW build: how to draw a list so that its blends share passes.
enum Order {
    /// Its commands in this order (see `super::schedule`).
    List(Vec<(u32, super::schedule::Step)>),
    Piles(super::piles::Plan),
}

/// AQW build: the clip of the draws being put together. Turu: what is wanted is kept apart from
/// what the chunk has set, as a command may draw nothing after all (an Alpha blend with no layer
/// above it): with only a mark for "not set yet", the clip of the draw before it stayed in force,
/// and what followed unclipped was cut to that one tile.
#[derive(Default)]
struct Scissor {
    /// What the next draw is clipped to (`None`: the whole target), also in later chunks.
    wanted: Option<LayerRect>,
    /// What the last `DrawCommand::Scissor` of this chunk set (`None`: the whole target, as at
    /// the start of every chunk).
    set: Option<LayerRect>,
}

impl Scissor {
    /// A new chunk begins, with nothing clipped.
    fn next_chunk(&mut self) {
        self.set = None;
    }

    /// The rectangle to set before the next draw, if another one is in force.
    #[inline]
    fn before_draw(&mut self, width: u32, height: u32) -> Option<LayerRect> {
        if self.set == self.wanted {
            return None;
        }
        self.set = self.wanted;
        Some(self.wanted.unwrap_or(LayerRect {
            x: 0,
            y: 0,
            width,
            height,
        }))
    }
}

struct WgpuCommandHandler<'encoder, 'global: 'encoder> {
    descriptors: &'encoder Descriptors,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef<'encoder>,
    meshes: &'encoder Vec<Mesh>,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    dynamic_transforms: &'encoder DynamicTransforms,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    texture_pool: &'encoder mut TexturePool,
    emulate_lines: bool,
    /// The target is fully opaque (cleared with an opaque color), so every pixel's alpha
    /// stays 1: all trivial blends composite alpha with OVER.
    opaque_target: bool,

    sink: ChunkSink<'encoder>,
    /// Layer textures held by `current` (see `MAX_TEXTURES_PER_CHUNK`).
    current_textures: usize,
    /// AQW build: atlas candidates and placements of the command list being chunked.
    atlas: AtlasLevel,
    /// AQW build: what is drawn is clipped to (an atlas slot, a part of the stage).
    scissor: Scissor,
    /// A rectangle clears (see `Placed::clears`).
    clearing: bool,
    /// AQW build: the page blend being drawn is part of a schedule (see `super::schedule`):
    /// whether it goes on in the pass of the blends before it.
    scheduled_blend: Option<bool>,
    current: Vec<DrawCommand>,
    transforms: BufferBuilder,
    vertices: BufferBuilder,
    needs_stencil: bool,
    num_masks: i32,
}

impl<'encoder, 'global: 'encoder> WgpuCommandHandler<'encoder, 'global> {
    #[expect(clippy::too_many_arguments)]
    fn new(
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        dynamic_transforms: &'encoder DynamicTransforms,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'encoder Vec<Mesh>,
        quality: StageQuality,
        width: u32,
        height: u32,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
        opaque_target: bool,
        sink: ChunkSink<'encoder>,
    ) -> Self {
        let transforms = Self::new_transforms(descriptors, dynamic_transforms);
        let vertices = Self::new_vertices(descriptors, dynamic_transforms);

        // DirectX does support drawing lines, but it's very inconsistent.
        // With MSAA, lines have 1.4px thickness, which makes them too thick.
        // Without MSAA, lines have 1px thickness, but their placement is sometimes off.
        let emulate_lines = descriptors.backend == Backend::Dx12;

        Self {
            descriptors,
            quality,
            width,
            height,
            nearest_layer,
            meshes,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            texture_pool,
            emulate_lines,
            opaque_target,

            sink,
            current_textures: 0,
            atlas: AtlasLevel::default(),
            scissor: Scissor::default(),
            clearing: false,
            scheduled_blend: None,
            current: vec![],
            transforms,
            vertices,
            needs_stencil: false,
            num_masks: 0,
        }
    }

    fn new_transforms(
        descriptors: &'encoder Descriptors,
        dynamic_transforms: &'encoder DynamicTransforms,
    ) -> BufferBuilder {
        let mut transforms = BufferBuilder::new(&descriptors.limits, 0);
        transforms.set_buffer_limit(dynamic_transforms.buffer.size());
        transforms
    }

    fn new_vertices(
        descriptors: &'encoder Descriptors,
        dynamic_transforms: &'encoder DynamicTransforms,
    ) -> BufferBuilder {
        let mut vertices = BufferBuilder::new(&descriptors.limits, 0);
        vertices.set_buffer_limit(dynamic_transforms.vertex_buffer.size());
        vertices
    }

    /// Replaces every blend with a RenderBitmap, with the subcommands rendered out to a temporary texture
    /// Every complex blend will be its own item, but every other draw will be chunked together
    fn chunk_blends(mut self, commands: CommandList, placed: Option<Placed>) {
        let layers = atlas_enabled()
            && commands
                .commands
                .iter()
                .any(|command| matches!(command, Command::Blend(..)));
        if layers || placed.is_some() {
            let mut commands: Vec<Option<Command>> =
                commands.commands.into_iter().map(Some).collect();
            let checks = if layers {
                self.plan_atlas(&mut commands, &[])
            } else {
                self.atlas = AtlasLevel {
                    candidates: vec![None; commands.len()],
                    placements: commands.iter().map(|_| None).collect(),
                    keys: vec![None; commands.len()],
                    kept: vec![false; commands.len()],
                };
                Vec::new()
            };
            self.draw_placed(commands, checks, placed);
        } else {
            commands.execute(&mut self);
            self.finish();
        }
    }

    /// AQW build: draws a list whose atlas layers are planned (see `plan_atlas`).
    fn draw_placed(
        mut self,
        mut commands: Vec<Option<Command>>,
        checks: Vec<(usize, AtlasPlacement, String)>,
        placed: Option<Placed>,
    ) {
        let order = self.schedule(&commands, placed.as_ref());
        let order = match order {
            Some(Order::Piles(plan)) => {
                self.draw_piles(commands, checks, plan, placed);
                self.finish();
                return;
            }
            Some(Order::List(order)) => Some(order),
            None => None,
        };
        if order.is_some() || placed.is_some() {
            let order = order.unwrap_or_else(|| {
                (0..commands.len() as u32)
                    .map(|i| (i, super::schedule::Step::Fixed))
                    .collect()
            });
            self.draw_scheduled(commands, checks, order, placed);
            self.finish();
            return;
        }
        let mut checks = checks.into_iter().peekable();
        for i in 0..commands.len() {
            let candidate_size = self.atlas.candidates[i]
                .as_ref()
                .map(|candidate| (candidate.rect.width, candidate.rect.height));
            if let Some((width, height)) = candidate_size {
                // No render pass is open between commands: a safe point to start a new
                // parallel-encoding segment (as `blend` does for the old path).
                crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
                if commands[i].is_some()
                    && self.atlas.placements[i].is_none()
                    && width > 0
                    && height > 0
                {
                    self.render_atlas_page(i, &mut commands);
                }
                if let Some((_, cached, summary)) = checks.next_if(|&(index, ..)| index == i) {
                    self.queue_layer_check(i, cached, summary);
                }
                self.atlas_composite(i);
            } else if let Some(command) = commands[i].take() {
                command.dispatch(&mut self);
            }
        }
        self.finish();
    }

    /// AQW build: the order that lets blends which don't touch each other share a pass (see
    /// `super::schedule`), or `None` to keep the list's.
    fn schedule(&self, commands: &[Option<Command>], placed: Option<&Placed>) -> Option<Order> {
        use super::schedule::{Area, Item, let_be, plan, worth_planning};
        if !schedule_enabled() || !page_blends_enabled() || self.scissor.wanted.is_some() {
            return None;
        }
        let blends = self
            .atlas
            .candidates
            .iter()
            .flatten()
            .filter(|c| matches!(c.blend_type, BlendType::Complex(_)))
            .take(3)
            .count();
        if blends < 3 {
            return None;
        }
        let target = Area {
            x0: 0,
            y0: 0,
            x1: self.width,
            y1: self.height,
        };
        let of_layer = |rect: LayerRect| Area {
            x0: rect.x,
            y0: rect.y,
            x1: rect.x + rect.width,
            y1: rect.y + rect.height,
        };
        // A command by itself: what it may touch, or `None` if it has to stay where it is.
        let alone = |index: usize| -> Option<Area> {
            if let Some(candidate) = &self.atlas.candidates[index] {
                return matches!(candidate.blend_type, BlendType::Trivial(_))
                    .then(|| of_layer(candidate.rect));
            }
            match commands[index].as_ref()? {
                Command::Blend(list, mode) => {
                    let native = self.descriptors.native_blends;
                    let plain = match BlendType::from(mode.clone()).native(native) {
                        BlendType::Trivial(_) => true,
                        BlendType::Complex(ComplexBlend::Multiply) => {
                            self.opaque_target && fast_multiply_enabled()
                        }
                        _ => false,
                    };
                    (plain && !acts_on_parent(list)).then(|| drawn_area(&list.commands, target))
                }
                Command::RenderShape { shape, transform } => {
                    Some(shape_area(shape, transform, target))
                }
                command @ (Command::RenderBitmap { .. }
                | Command::DrawRect { .. }
                | Command::DrawLine { .. }
                | Command::DrawLineRect { .. }) => {
                    Some(drawn_area(std::slice::from_ref(command), target))
                }
                Command::RenderAlphaMask {
                    maskee_commands, ..
                } => Some(drawn_area(&maskee_commands.commands, target)),
                Command::RenderStage3D { .. } => Some(target),
                Command::PushMask
                | Command::ActivateMask
                | Command::DeactivateMask
                | Command::PopMask => None,
            }
        };
        let integrated = self.descriptors.integrated;
        // (The stage's own list is there again in the next picture, much the same.)
        let stage = self.opaque_target && placed.is_none();
        if stage && !worth_planning(commands.len()) {
            return None;
        }
        let known = placed.map(|p| &p.areas).filter(|areas| !areas.is_empty());
        let areas = known.is_none().then(|| {
            // SAFETY: bounds and transforms are all it reads.
            unsafe {
                look_at(commands, |command| match command {
                    Some(Command::RenderShape { shape, transform }) => {
                        shape_area(shape, transform, target)
                    }
                    Some(command) if movable(Some(command)) => {
                        drawn_area(std::slice::from_ref(command), target)
                    }
                    _ => Area::EMPTY,
                })
            }
        });
        let areas = known.map_or_else(|| areas.as_deref().unwrap_or_default(), |known| known);
        let clipped = |index: usize, area: Area| match placed.and_then(|p| p.clips[index]) {
            Some(clip) => area.intersect(of_layer(clip)),
            None => area,
        };
        let can_pile = self.can_pile();
        if can_pile {
            let readers = self.atlas.candidates.iter().flatten();
            let readers = readers.filter(|c| matches!(c.blend_type, BlendType::Complex(_)));
            let count = readers.count();
            self.texture_pool
                .readers
                .fetch_max(count, std::sync::atomic::Ordering::Relaxed);
        }
        if can_pile && self.texture_pool.in_piles {
            use super::piles::Part;
            let of_clip = |index: usize| placed.and_then(|p| p.clips[index]).map(of_layer);
            let mut parts = Vec::with_capacity(commands.len());
            let mut index = 0;
            while index < commands.len() {
                let mut end = index;
                let part = if let Some(candidate) = &self.atlas.candidates[index] {
                    let reads = matches!(candidate.blend_type, BlendType::Complex(_));
                    let rect = if reads {
                        candidate.exact
                    } else {
                        candidate.rect
                    };
                    Part::Layer {
                        area: clipped(index, of_layer(rect)),
                        reads,
                    }
                } else {
                    let (whole, group);
                    if matches!(commands[index], Some(Command::PushMask)) {
                        (end, whole) =
                            mask_extent(commands.len(), index, |at| match &commands[at] {
                                Some(Command::PushMask) => MaskPart::Push,
                                Some(Command::ActivateMask) => MaskPart::Activate,
                                Some(Command::DeactivateMask) => MaskPart::Deactivate,
                                Some(Command::PopMask) => MaskPart::Pop,
                                _ => MaskPart::Draw(alone(at)),
                            });
                        group = commands[index..=end].iter().all(|command| {
                            !matches!(
                                command,
                                None | Some(
                                    Command::Blend(..)
                                        | Command::RenderAlphaMask { .. }
                                        | Command::RenderStage3D { .. }
                                )
                            )
                        });
                    } else {
                        whole = match movable(commands[index].as_ref()) {
                            true => Some(areas[index]),
                            false => alone(index),
                        };
                        group = matches!(
                            commands[index],
                            Some(
                                Command::RenderShape { .. }
                                    | Command::RenderBitmap { .. }
                                    | Command::DrawRect { .. }
                                    | Command::DrawLine { .. }
                                    | Command::DrawLineRect { .. }
                            )
                        );
                    }
                    let end = end as u32;
                    match whole {
                        Some(whole) => {
                            let area = clipped(index, whole);
                            Part::Draw {
                                end,
                                area,
                                whole,
                                group,
                                clip: of_clip(index),
                            }
                        }
                        None => Part::Fixed { end },
                    }
                };
                parts.push((index as u32, part));
                index = end + 1;
            }
            let layers = self.atlas.candidates.iter().flatten();
            let pixels = layers
                .map(|c| u64::from(c.rect.width) * u64::from(c.rect.height))
                .sum();
            if let Some(plan) = super::piles::plan(&parts, self.width, self.height) {
                if plan.fits(
                    pixels,
                    self.descriptors
                        .bind_layouts
                        .piles
                        .as_ref()
                        .map_or(0, |p| p.1),
                ) {
                    return Some(Order::Piles(plan));
                }
                plan.done();
            }
        }
        let order = plan(
            commands.len(),
            self.width,
            self.height,
            integrated,
            |index, needed| {
                if let Some(candidate) = &self.atlas.candidates[index]
                    && matches!(candidate.blend_type, BlendType::Complex(_))
                {
                    return Item::Backdrop {
                        area: clipped(index, of_layer(candidate.exact)),
                    };
                }
                if !matches!(commands[index], Some(Command::PushMask)) {
                    // (Known already, if it can move at all.)
                    if !needed && movable(commands[index].as_ref()) {
                        return Item::Draw {
                            end: index,
                            area: Area::EMPTY,
                        };
                    }
                    let area = if movable(commands[index].as_ref()) {
                        Some(areas[index])
                    } else {
                        alone(index)
                    };
                    return match area {
                        Some(area) => Item::Draw {
                            end: index,
                            area: clipped(index, area),
                        },
                        None => Item::Fixed { end: index },
                    };
                }
                let mask = mask_extent(commands.len(), index, |at| match &commands[at] {
                    Some(Command::PushMask) => MaskPart::Push,
                    Some(Command::ActivateMask) => MaskPart::Activate,
                    Some(Command::DeactivateMask) => MaskPart::Deactivate,
                    Some(Command::PopMask) => MaskPart::Pop,
                    // (`None`: a blend that reads its backdrop, inside the mask.)
                    _ => MaskPart::Draw(alone(at)),
                });
                match mask {
                    (end, Some(area)) => Item::Draw {
                        end,
                        area: clipped(index, area),
                    },
                    (end, None) => Item::Fixed { end },
                }
            },
        );
        if stage && order.is_none() {
            let_be(commands.len());
        }
        order.map(Order::List)
    }

    /// Whether `super::piles` can draw onto this target: it is opaque, in 8 bits, with one
    /// sample a pixel, and no mask is being drawn.
    fn can_pile(&self) -> bool {
        self.opaque_target
            && self.num_masks == 0
            && self.sink.target.sample_count() == 1
            && self.descriptors.bind_layouts.piles.is_some()
    }

    /// AQW build: draws the list as `super::piles` planned it.
    fn draw_piles(
        &mut self,
        mut commands: Vec<Option<Command>>,
        mut checks: Vec<(usize, AtlasPlacement, String)>,
        plan: super::piles::Plan,
        placed: Option<Placed>,
    ) {
        use super::piles::{Drawn, LayerData, Op, mode_of};
        use crate::perf_counters as pc;
        // The groups become layers like the others (and stay in the cache like them).
        let whole = LayerRect {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        };
        for group in &plan.groups {
            let start = group.start as usize;
            let mut list = CommandList::new();
            list.commands = commands[start..=group.end as usize]
                .iter_mut()
                .filter_map(Option::take)
                .collect();
            let rect = LayerRect {
                x: group.whole.x0,
                y: group.whole.y0,
                width: group.whole.x1 - group.whole.x0,
                height: group.whole.y1 - group.whole.y0,
            };
            self.atlas.candidates[start] = Some(AtlasCandidate {
                rect,
                exact: rect,
                blend_type: BlendType::Trivial(TrivialBlend::Normal),
                counter: pc::PILE_GROUPS,
            });
            if crate::layer_cache::enabled()
                && let Some(key) = crate::layer_cache::layer_key(
                    &list,
                    whole,
                    self.quality,
                    self.opaque_target,
                    rect,
                    false,
                )
            {
                self.atlas.keys[start] = Some(key);
                let mut cache = self.texture_pool.layer_cache();
                if let Some(cached) =
                    cache.lookup(key, rect.width, rect.height, std::time::Instant::now())
                {
                    pc::inc(pc::ATLAS_HIT);
                    let placement = AtlasPlacement {
                        page: cached.page,
                        x: cached.x,
                        y: cached.y,
                    };
                    if !cache.should_check(key) {
                        self.atlas.placements[start] = Some(placement);
                        continue;
                    }
                    checks.push((start, placement, crate::layer_cache::describe(&list)));
                } else {
                    pc::inc(pc::ATLAS_MISS);
                    self.atlas.kept[start] = cache.admit(key);
                }
            }
            commands[start] = Some(Command::Blend(
                list,
                RenderBlendMode::Builtin(BlendMode::Normal),
            ));
        }
        checks.sort_by_key(|&(index, ..)| index);
        self.render_pages(&mut commands, checks);

        // What the shader has to know of each layer.
        let mut pages: Vec<Arc<AtlasPage>> = Vec::new();
        let mut last = 0;
        let mut layers: Vec<LayerData> = plan
            .layers
            .iter()
            .map(|&index| {
                let index = index as usize;
                let Some(Some(candidate)) = self.atlas.candidates.get(index) else {
                    // (Number 0.)
                    return LayerData::default();
                };
                pc::inc(candidate.counter);
                pc::inc(pc::ATLAS_LEAF);
                // (A layer that draws nothing changes nothing.)
                let Some(placement) = &self.atlas.placements[index] else {
                    return LayerData::default();
                };
                if pages
                    .get(last)
                    .is_none_or(|page| !Arc::ptr_eq(page, &placement.page))
                {
                    last = pages
                        .iter()
                        .position(|page| Arc::ptr_eq(page, &placement.page))
                        .unwrap_or_else(|| {
                            pages.push(placement.page.clone());
                            pages.len() - 1
                        });
                }
                let (rect, exact) = (candidate.rect, candidate.exact);
                let clip = placed
                    .as_ref()
                    .and_then(|p| p.clips[index])
                    .unwrap_or(whole);
                LayerData {
                    rect: [
                        exact.x.max(clip.x) as i32,
                        exact.y.max(clip.y) as i32,
                        (exact.x + exact.width).min(clip.x + clip.width) as i32,
                        (exact.y + exact.height).min(clip.y + clip.height) as i32,
                    ],
                    to_page: [
                        placement.x as i32 - rect.x as i32,
                        placement.y as i32 - rect.y as i32,
                    ],
                    page: last as u32,
                    mode: mode_of(&candidate.blend_type).expect("a blend that can be in a pile"),
                }
            })
            .collect();
        pc::add(pc::PILE_PAGES, pages.len() as u32);
        pc::add(pc::PILE_TILES, plan.tiles.len() as u32);
        pc::add(pc::PILE_ENTRIES, plan.links.len() as u32 * 4);
        let descriptors = self.descriptors;
        let (layout, room) = descriptors
            .bind_layouts
            .piles
            .as_ref()
            .expect("asked in can_pile");
        let gathered = self.gather_pages(
            &mut pages,
            &mut layers,
            super::piles::pages_to_use(*room) as usize,
        );
        let data = (!plan.tiles.is_empty()).then(|| {
            let mut write = |which, bytes: &[u8]| {
                self.texture_pool.piles.write(
                    which,
                    bytes,
                    &descriptors.device,
                    self.staging_belt,
                    self.draw_encoder,
                )
            };
            let links = write(0, bytemuck::cast_slice(&plan.links));
            let layers: Vec<[u32; 4]> = layers.iter().map(LayerData::packed).collect();
            let layers = write(1, bytemuck::cast_slice(&layers));
            let tiles = write(2, bytemuck::cast_slice(&plan.tiles));
            let backdrop = self
                .sink
                .target
                .blend_buffer(descriptors, self.texture_pool);
            let views = pages.iter().map(|page| &page.texture).chain(&gathered);
            let views = views.map(PoolOrArcTexture::view);
            // (No binding may be empty.)
            let spare = std::iter::repeat(backdrop.view());
            let binds: Vec<wgpu::BindGroupEntry<'_>> = [
                wgpu::BindingResource::TextureView(backdrop.view()),
                links.as_entire_binding(),
                layers.as_entire_binding(),
            ]
            .into_iter()
            .chain(
                views
                    .chain(spare)
                    .take(*room as usize)
                    .map(wgpu::BindingResource::TextureView),
            )
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
            Arc::new(Drawn {
                binds: descriptors
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: create_debug_label!("Pile of blends").as_deref(),
                        layout,
                        entries: &binds,
                    }),
                tiles,
                gathered,
                copies: plan
                    .copies
                    .iter()
                    .map(|copy| LayerRect {
                        x: copy.x0,
                        y: copy.y0,
                        width: copy.x1.min(self.width) - copy.x0,
                        height: copy.y1.min(self.height) - copy.y0,
                    })
                    .collect(),
            })
        });

        for op in &plan.ops {
            match op.clone() {
                Op::Draw { start, end } => {
                    for index in start as usize..=end as usize {
                        if let Some(placed) = &placed {
                            self.clip_to(placed.clips[index]);
                            self.clearing = index < placed.clears;
                        }
                        if self.atlas.candidates[index].is_some() {
                            crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
                            self.atlas_composite(index);
                        } else if let Some(command) = commands[index].take() {
                            command.dispatch(self);
                        }
                    }
                }
                Op::Pile { tiles, copies } => {
                    crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
                    self.clip_to(None);
                    if !self.current.is_empty() {
                        self.emit_draw();
                    }
                    self.needs_stencil = self.num_masks > 0;
                    pc::inc(pc::PILES);
                    let data = data.clone().expect("a pile has tiles");
                    self.current.push(DrawCommand::Pile {
                        data,
                        tiles,
                        copies,
                    });
                }
            }
        }
        plan.done();
    }

    /// With more pages than there is room for in a pile's bind group, copies the layers of
    /// those with the least on them into new pages. Returns the new pages' textures.
    fn gather_pages(
        &mut self,
        pages: &mut Vec<Arc<AtlasPage>>,
        layers: &mut [super::piles::LayerData],
        room: usize,
    ) -> Vec<PoolOrArcTexture> {
        if pages.len() <= room {
            return Vec::new();
        }
        let gathered = super::piles::gather(layers, pages.len(), room);
        let mut textures = Vec::with_capacity(gathered.new_pages);
        for _ in 0..gathered.new_pages {
            // (Always of one size, so the next picture can have them again.)
            textures.push(PoolOrArcTexture::Pool(self.texture_pool.get_texture(
                self.descriptors,
                wgpu::Extent3d {
                    width: crate::packing::MAX_WIDTH,
                    height: crate::packing::MAX_HEIGHT,
                    depth_or_array_layers: 1,
                },
                wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                wgpu::TextureFormat::Rgba8Unorm,
                1,
            )));
        }
        for copy in &gathered.moves {
            let at = |texture, (x, y)| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            };
            self.draw_encoder.copy_texture_to_texture(
                at(pages[copy.page].texture.texture(), copy.from),
                at(textures[copy.new_page].texture(), copy.to),
                wgpu::Extent3d {
                    width: copy.size.0,
                    height: copy.size.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        let mut kept = gathered.kept.iter();
        pages.retain(|_| *kept.next().expect("one for each page"));
        textures
    }

    /// Renders the pages of all atlas layers that have none yet.
    fn render_pages(
        &mut self,
        commands: &mut [Option<Command>],
        checks: Vec<(usize, AtlasPlacement, String)>,
    ) {
        let mut checks = checks.into_iter().peekable();
        for index in 0..commands.len() {
            if self.atlas.candidates[index]
                .as_ref()
                .is_some_and(|c| c.rect.width > 0 && c.rect.height > 0)
                && commands[index].is_some()
                && self.atlas.placements[index].is_none()
            {
                crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
                self.render_atlas_page(index, commands);
            }
            if let Some((_, cached, summary)) = checks.next_if(|&(at, ..)| at == index) {
                self.queue_layer_check(index, cached, summary);
            }
        }
    }

    /// AQW build: draws the list in the order of `schedule`. The pages of all its layers are
    /// rendered first: they are used in a different order than they would be made in.
    fn draw_scheduled(
        &mut self,
        mut commands: Vec<Option<Command>>,
        checks: Vec<(usize, AtlasPlacement, String)>,
        order: Vec<(u32, super::schedule::Step)>,
        placed: Option<Placed>,
    ) {
        use super::schedule::Step;
        self.render_pages(&mut commands, checks);
        for (index, step) in order {
            let index = index as usize;
            if let Some(placed) = &placed {
                self.clip_to(placed.clips[index]);
                self.clearing = index < placed.clears;
            }
            if self.atlas.candidates[index].is_some() {
                crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
                self.scheduled_blend = match step {
                    Step::First => Some(false),
                    Step::Next => Some(true),
                    Step::Draw | Step::Fixed => None,
                };
                self.atlas_composite(index);
                self.scheduled_blend = None;
            } else if let Some(command) = commands[index].take() {
                command.dispatch(self);
            }
        }
    }

    /// Draws what's left and any complex blend still waiting.
    fn finish(mut self) {
        if !self.current.is_empty() {
            self.emit_draw();
        }
        self.sink.flush(
            self.descriptors,
            self.dynamic_transforms,
            self.draw_encoder,
            self.texture_pool,
        );
    }

    /// The sink records draws and copies the bytes into staging before returning.
    /// Only pending blends escape the call, and those own their textures. Reuse
    /// the three CPU allocations across pass breaks for this target only.
    fn emit_draw(&mut self) {
        self.current_textures = 0;
        self.scissor.next_chunk();
        self.sink.push(
            Chunk::Draw {
                chunk: &self.current,
                needs_stencil: self.needs_stencil,
                transforms: &self.transforms,
                vertices: &self.vertices,
            },
            self.descriptors,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            self.texture_pool,
        );
        self.current.clear();
        self.transforms.clear_scratch(64 * 1024);
        self.vertices.clear_scratch(64 * 1024);
    }

    /// AQW build: clips what follows to `clip`, or no longer, also in later chunks. (The next
    /// draw sets it, in the pass it is in then: see `set_scissor`.)
    fn clip_to(&mut self, clip: Option<LayerRect>) {
        self.scissor.wanted = clip;
    }

    /// AQW build: finds the blend layers of this command list that can go into the atlas, and
    /// which of them were rendered before and can be composited again (see
    /// `crate::layer_cache`): those get their placement here and their command is taken.
    /// Returns just the sampled cache hits in command order. Ordinary draws need no
    /// comparison storage. Each sample is rendered fresh too, then shown from cache.
    /// `slots`: for each command, the part of a page it is drawn in like in a texture of its
    /// own (see `draw_into_slots`); empty if the target is one picture.
    fn plan_atlas(
        &mut self,
        commands: &mut [Option<Command>],
        slots: &[Option<LayerRect>],
    ) -> Vec<(usize, AtlasPlacement, String)> {
        let slot = |index: usize| slots.get(index).copied().flatten();
        let candidates: Vec<Option<AtlasCandidate>> = commands
            .iter()
            .enumerate()
            .map(|(index, command)| match command {
                Some(Command::Blend(list, blend_mode)) => {
                    self.atlas_candidate(list, blend_mode, slot(index))
                }
                _ => None,
            })
            .collect();
        let mut placements: Vec<Option<AtlasPlacement>> = commands.iter().map(|_| None).collect();
        let mut keys: Vec<Option<u64>> = vec![None; commands.len()];
        let mut kept = vec![false; commands.len()];
        let mut checks = Vec::new();
        if crate::layer_cache::enabled() {
            // (Timed as `layer_keys`: hashing every leaf layer's list, every picture.)
            let started = std::time::Instant::now();
            let mut cache = self.texture_pool.layer_cache();
            for (index, candidate) in candidates.iter().enumerate() {
                let Some(candidate) = candidate else { continue };
                let Some(Command::Blend(list, _)) = &commands[index] else {
                    continue;
                };
                if candidate.rect.width == 0 || candidate.rect.height == 0 {
                    continue;
                }
                // (A slot is somewhere else in every picture: what's in it is the same.)
                let whole = slot(index).unwrap_or(LayerRect {
                    x: 0,
                    y: 0,
                    width: self.width,
                    height: self.height,
                });
                let Some(key) = crate::layer_cache::layer_key(
                    list,
                    whole,
                    self.quality,
                    self.opaque_target,
                    candidate.rect,
                    matches!(candidate.blend_type, BlendType::Complex(_)),
                ) else {
                    continue;
                };
                keys[index] = Some(key);
                if let Some(cached) =
                    cache.lookup(key, candidate.rect.width, candidate.rect.height, started)
                {
                    crate::perf_counters::inc(crate::perf_counters::ATLAS_HIT);
                    let placement = AtlasPlacement {
                        page: cached.page,
                        x: cached.x,
                        y: cached.y,
                    };
                    if cache.should_check(key) {
                        // Rendered fresh too (into a page of this picture, not kept), for the
                        // comparison; composited from the cache as usual.
                        checks.push((index, placement, crate::layer_cache::describe(list)));
                    } else {
                        placements[index] = Some(placement);
                        commands[index] = None;
                    }
                } else {
                    crate::perf_counters::inc(crate::perf_counters::ATLAS_MISS);
                    kept[index] = cache.admit(key);
                }
            }
            drop(cache);
            crate::perf_counters::timers::add_nanos(
                crate::perf_counters::timers::LAYER_KEYS,
                started.elapsed().as_nanos() as u64,
            );
        }
        self.atlas = AtlasLevel {
            candidates,
            placements,
            keys,
            kept,
        };
        checks
    }

    /// AQW build, check mode: copies the cached and the fresh slot of candidate `index` into
    /// a buffer for `LayerCache::run_checks`, and shows the cached one.
    fn queue_layer_check(&mut self, index: usize, cached: AtlasPlacement, summary: String) {
        let Some(fresh) = self.atlas.placements[index].take() else {
            self.atlas.placements[index] = Some(cached);
            return;
        };
        let Some(candidate) = &self.atlas.candidates[index] else {
            self.atlas.placements[index] = Some(cached);
            return;
        };
        let (width, height) = (candidate.rect.width, candidate.rect.height);
        let padded_row = (width * 4).div_ceil(256) * 256;
        let buffer = self
            .descriptors
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("layer cache check"),
                size: padded_row as u64 * height as u64 * 2,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        for (half, placement) in [(0u64, &cached), (1u64, &fresh)] {
            self.draw_encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: placement.page.texture.texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: placement.x,
                        y: placement.y,
                        z: 0,
                    },
                    aspect: Default::default(),
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: half * padded_row as u64 * height as u64,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let mut cache = self.texture_pool.layer_cache();
        let recorded = cache.picture();
        cache.queue_check(crate::layer_cache::PendingCheck {
            key: self.atlas.keys[index].unwrap_or(0),
            summary,
            buffer,
            width,
            height,
            padded_row,
            recorded,
            mapped: Default::default(),
            map_requested: false,
        });
        drop(cache);
        self.atlas.placements[index] = Some(cached);
    }

    /// AQW build: how `blend` would draw this layer, if it can go into the atlas.
    fn atlas_candidate(
        &self,
        commands: &CommandList,
        blend_mode: &RenderBlendMode,
        slot: Option<LayerRect>,
    ) -> Option<AtlasCandidate> {
        use crate::perf_counters as pc;
        let is_layer = matches!(blend_mode, RenderBlendMode::Builtin(BlendMode::Layer));
        // The same choices as `blend`.
        let native = self.descriptors.native_blends;
        let (blend_type, counter) = match BlendType::from(blend_mode.clone()).native(native) {
            BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
            | BlendType::Shader(_) => {
                return None;
            }
            BlendType::Complex(ComplexBlend::Multiply)
                if self.opaque_target && fast_multiply_enabled() =>
            {
                (
                    BlendType::Trivial(TrivialBlend::MultiplyOntoOpaque),
                    pc::MULTIPLY_FAST,
                )
            }
            blend_type => {
                let counter = match &blend_type {
                    _ if is_layer => pc::BLEND_LAYER,
                    BlendType::Complex(mode) => {
                        pc::COMPLEX_BASE + enum_map::Enum::into_usize(*mode)
                    }
                    BlendType::Trivial(mode) if mode.is_native() => pc::NATIVE_BLENDS,
                    _ => pc::BLEND_TRIVIAL,
                };
                (blend_type, counter)
            }
        };
        let rects = match slot {
            Some(slot) => layer_rects_within(commands, slot),
            None => layer_rect_and_exact_size(commands, self.width, self.height),
        };
        let Some((rounded, exact)) = rects else {
            pc::inc(pc::ATLAS_FULL);
            return None;
        };
        if !is_leaf(commands) {
            pc::inc(pc::ATLAS_NESTED);
            return None;
        }
        let rect = if matches!(blend_type, BlendType::Complex(_)) {
            rounded
        } else {
            exact
        };
        if rect.width > ATLAS_PAGE_WIDTH || rect.height > ATLAS_PAGE_MAX_HEIGHT {
            pc::inc(pc::ATLAS_TOO_BIG);
            return None;
        }
        Some(AtlasCandidate {
            rect,
            exact,
            blend_type,
            counter,
        })
    }

    /// AQW build: renders the content of the atlas candidates from `start` on (as many as fit
    /// one page) into a new page, in rows left to right.
    fn render_atlas_page(&mut self, start: usize, commands: &mut [Option<Command>]) {
        // The current chunk may hold composites from the previous page: draw it first, so that
        // page goes back to the pool before this one is taken.
        if !self.current.is_empty() {
            self.emit_draw();
        }

        // The next candidates in order (as many as one page could hold), packed tightly.
        // AQW build: only those not found in the layer cache, and of the same kind as the
        // first: a page that is kept holds only layers that repeat (see `crate::layer_cache`).
        let keep = self.atlas.kept[start];
        let mut upcoming: Vec<(usize, LayerRect)> = Vec::new();
        for (index, command) in commands.iter().enumerate().skip(start) {
            let Some(candidate) = &self.atlas.candidates[index] else {
                continue;
            };
            if command.is_none()
                || self.atlas.placements[index].is_some()
                || self.atlas.kept[index] != keep
                || candidate.rect.width == 0
                || candidate.rect.height == 0
            {
                continue;
            }
            upcoming.push((index, candidate.rect));
            if upcoming.len() >= ATLAS_MAX_LAYERS_PER_PAGE {
                break;
            }
        }
        if upcoming.is_empty() {
            return;
        }
        let sizes: Vec<(u32, u32)> = upcoming
            .iter()
            .map(|(_, rect)| (rect.width, rect.height))
            .collect();
        let (count, (width, height), positions) =
            crate::packing::pack(&sizes, ATLAS_MAX_LAYERS_PER_PAGE);
        // (A page for this picture only: one of a few sizes, so that the next picture finds it
        // in the pool, however its layers move. With every size there is, a room of stacked
        // blends kept 200 MB of pages lying about.)
        let (width, height) = match keep {
            true => (width, height),
            false => crate::packing::common_size(width, height),
        };
        crate::perf_counters::count_page(
            (width, height),
            upcoming[..count]
                .iter()
                .map(|(_, rect)| (rect.width, rect.height)),
        );
        let layers: Vec<(usize, LayerRect, u32, u32)> = upcoming[..count]
            .iter()
            .zip(positions)
            .map(|(&(index, rect), (x, y))| (index, rect, x, y))
            .collect();

        let surface = Surface::new(
            self.descriptors,
            self.quality,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target = CommandTarget::new(
            self.descriptors,
            self.texture_pool,
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            wgpu::TextureFormat::Rgba8Unorm,
            surface.sample_count(),
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.draw_encoder,
        );
        target.set_lazy_resolve();
        {
            let sink = ChunkSink {
                pipelines: &surface.pipelines,
                target: &target,
                blend_parent: LayerRef::None,
                num_masks: 0,
                mask_state: MaskState::NoMask,
                pending_blend: None,
                page_binds: Vec::new(),
                backdrop_pixels: 0,
            };
            // Like the layer's own target: cleared transparent, so not opaque.
            let mut handler = WgpuCommandHandler::new(
                self.descriptors,
                self.staging_belt,
                self.dynamic_transforms,
                self.draw_encoder,
                self.meshes,
                self.quality,
                width,
                height,
                LayerRef::None,
                self.texture_pool,
                false,
                sink,
            );
            for &(index, rect, slot_x, slot_y) in &layers {
                let Some(Command::Blend(mut list, _)) = commands[index].take() else {
                    unreachable!("atlas candidates are blends");
                };
                offset_commands(
                    &mut list.commands,
                    slot_x as i32 - rect.x as i32,
                    slot_y as i32 - rect.y as i32,
                );
                // Chunks are drawn as soon as they're complete, so no pass is open here.
                crate::segments::maybe_cut(handler.descriptors, handler.draw_encoder);
                handler.clip_to(Some(LayerRect {
                    x: slot_x,
                    y: slot_y,
                    width: rect.width,
                    height: rect.height,
                }));
                list.execute(&mut handler);
            }
            handler.finish();
        }
        target.ensure_cleared(self.draw_encoder);
        target.resolve(self.draw_encoder);

        let mut texture = target.take_color_texture();
        if keep && let PoolOrArcTexture::Pool(texture) = &mut texture {
            texture.keep_out_of_pool();
        }
        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.bitmap,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });
        let page = Arc::new(AtlasPage {
            texture,
            binds,
            width,
            height,
        });
        crate::perf_counters::inc(crate::perf_counters::ATLAS_PAGES);
        let mut cache = keep.then(|| (self.texture_pool.layer_cache(), std::time::Instant::now()));
        for (index, rect, slot_x, slot_y) in layers {
            // AQW build: a kept page's layers are found again by the next pictures.
            if let Some((cache, now)) = cache.as_mut()
                && let Some(key) = self.atlas.keys[index]
            {
                cache.insert(
                    key,
                    page.clone(),
                    slot_x,
                    slot_y,
                    rect.width,
                    rect.height,
                    *now,
                );
            }
            self.atlas.placements[index] = Some(AtlasPlacement {
                page: page.clone(),
                x: slot_x,
                y: slot_y,
            });
        }
    }

    fn share_overlay_upload(&self, index: usize, rect: LayerRect) -> bool {
        let Some(DrawCommand::BlendAtlas {
            rect: previous,
            blend_mode: ComplexBlend::Overlay,
            separate_pass,
            ..
        }) = self.current.last()
        else {
            return false;
        };
        if self.needs_stencil || self.num_masks != 0 || self.scissor.wanted.is_some() {
            return false;
        }
        // A placement is already available. No page generation or nested drawing can
        // intervene before the following overlay splits the pass.
        let next = match self.atlas.candidates.get(index + 1) {
            Some(Some(AtlasCandidate {
                blend_type: BlendType::Complex(ComplexBlend::Overlay),
                exact,
                ..
            })) if self.atlas.placements[index + 1].is_some() => Some(*exact),
            _ => None,
        };
        overlay_upload_fits(self.current.len(), *previous, *separate_pass, rect, next)
    }

    /// AQW build: composites atlas candidate `index` from its page, like `blend` composites a
    /// layer from its own texture.
    fn atlas_composite(&mut self, index: usize) {
        let candidate = self.atlas.candidates[index]
            .clone()
            .expect("an atlas candidate");
        crate::perf_counters::inc(candidate.counter);
        crate::perf_counters::inc(crate::perf_counters::ATLAS_LEAF);
        // A layer that draws nothing changes nothing.
        let Some(placement) = self.atlas.placements[index].take() else {
            return;
        };
        let rect = candidate.rect;
        match candidate.blend_type {
            BlendType::Trivial(blend_mode) => {
                let page = placement.page;
                let (page_width, page_height) = (page.width as f32, page.height as f32);
                let u0 = placement.x as f32 / page_width;
                let v0 = placement.y as f32 / page_height;
                let u1 = (placement.x + rect.width) as f32 / page_width;
                let v1 = (placement.y + rect.height) as f32 / page_height;
                let vertices = [
                    PosUvVertex::new(0.0, 0.0, u0, v0, 1.0),
                    PosUvVertex::new(1.0, 0.0, u1, v0, 1.0),
                    PosUvVertex::new(1.0, 1.0, u1, v1, 1.0),
                    PosUvVertex::new(0.0, 1.0, u0, v1, 1.0),
                ];
                let matrix = Matrix::translate(
                    Twips::from_pixels(rect.x as f64),
                    Twips::from_pixels(rect.y as f64),
                ) * Matrix::scale(rect.width as f32, rect.height as f32);
                self.add_to_current_with_vertices(
                    matrix,
                    0.0,
                    Default::default(),
                    Some(&vertices),
                    |instance_index, vertex_offset| DrawCommand::RenderAtlas {
                        page,
                        rect,
                        instance_index,
                        vertex_offset: vertex_offset.expect("atlas quads have vertices"),
                        blend_mode,
                    },
                );
            }
            BlendType::Complex(blend_mode)
                if page_blends_enabled()
                    && !matches!(blend_mode, ComplexBlend::Alpha | ComplexBlend::Erase) =>
            {
                // Only the part with something in it: outside it the layer is transparent and
                // the blend changes nothing, so its backdrop needn't be copied either. (The
                // layer keeps its whole slot: moving it would round its edges differently.)
                let exact = candidate.exact;
                let (slot_x, slot_y) = (
                    placement.x + (exact.x - rect.x),
                    placement.y + (exact.y - rect.y),
                );
                let rect = exact;
                // (Of a clipped blend, only that part of the backdrop is read.)
                let backdrop = match self.scissor.wanted {
                    Some(clip) => {
                        let (x, y) = (rect.x.max(clip.x), rect.y.max(clip.y));
                        let right = (rect.x + rect.width).min(clip.x + clip.width);
                        let bottom = (rect.y + rect.height).min(clip.y + clip.height);
                        if right <= x || bottom <= y {
                            return;
                        }
                        LayerRect {
                            x,
                            y,
                            width: right - x,
                            height: bottom - y,
                        }
                    }
                    None => rect,
                };
                // A prior draw normally has to land before we can take the backdrop.
                // Keep pending complex merges and nested parent reads on the original path.
                // (In a scheduled list, `Step` says which blends share a pass.)
                let append = if let Some(append) = self.scheduled_blend {
                    append && !self.current.is_empty()
                } else {
                    matches!(blend_mode, ComplexBlend::Overlay)
                        && overlay_batch_fits(
                            self.current.iter().map(overlay_slot),
                            Arc::as_ptr(&placement.page),
                            rect,
                            self.needs_stencil || self.num_masks != 0,
                            self.scissor.wanted.is_some(),
                            !self.current.is_empty()
                                && matches!(self.nearest_layer, LayerRef::None)
                                && self.sink.pending_blend.is_none()
                                && !(matches!(
                                    self.current.first(),
                                    Some(DrawCommand::RenderAtlas { .. })
                                ) && self.sink.target.needs_clear_pass())
                                && interleaved_overlays_enabled(),
                        )
                        && overlay_batch_enabled()
                };
                let separate_pass = !append
                    && self.scheduled_blend.is_none()
                    && matches!(blend_mode, ComplexBlend::Overlay)
                    && self.descriptors.share_overlay_uploads
                    && self.share_overlay_upload(index, rect);
                if !append && !separate_pass {
                    if !self.current.is_empty() {
                        self.emit_draw();
                    }
                    self.needs_stencil = self.num_masks > 0;
                }
                let page = placement.page;
                self.add_transformed(
                    page_blend_transform(rect, slot_x, slot_y),
                    None,
                    |instance_index, _| DrawCommand::BlendAtlas {
                        page,
                        instance_index,
                        blend_mode,
                        rect: backdrop,
                        separate_pass,
                    },
                );
            }
            BlendType::Complex(blend_mode) => {
                let size = wgpu::Extent3d {
                    width: rect.width,
                    height: rect.height,
                    depth_or_array_layers: 1,
                };
                let texture = self.texture_pool.get_texture(
                    self.descriptors,
                    size,
                    wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC,
                    wgpu::TextureFormat::Rgba8Unorm,
                    1,
                );
                self.draw_encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: placement.page.texture.texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: placement.x,
                            y: placement.y,
                            z: 0,
                        },
                        aspect: Default::default(),
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture.0,
                        mip_level: 0,
                        origin: Default::default(),
                        aspect: Default::default(),
                    },
                    size,
                );
                if !self.current.is_empty() {
                    self.emit_draw();
                }
                self.emit_blend(Chunk::Blend {
                    texture: PoolOrArcTexture::Pool(texture),
                    blend_mode: ChunkBlendMode::Complex(blend_mode),
                    needs_stencil: self.num_masks > 0,
                    rect: Some(rect),
                    clip: self.scissor.wanted,
                });
                self.needs_stencil = self.num_masks > 0;
            }
            BlendType::Shader(_) => unreachable!("shader blends aren't atlas candidates"),
        }
    }

    fn emit_blend(&mut self, chunk: Chunk<'_>) {
        self.sink.push(
            chunk,
            self.descriptors,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            self.texture_pool,
        );
    }

    fn add_to_current(
        &mut self,
        matrix: Matrix,
        tz: f64,
        color_transform: ColorTransform,
        command_builder: impl FnOnce(u32) -> DrawCommand,
    ) {
        self.add_to_current_with_vertices(matrix, tz, color_transform, None, |instance_index, _| {
            command_builder(instance_index)
        })
    }

    #[inline]
    fn add_to_current_with_vertices(
        &mut self,
        matrix: Matrix,
        tz: f64,
        color_transform: ColorTransform,
        vertices: Option<&[PosUvVertex]>,
        command_builder: impl FnOnce(u32, Option<wgpu::BufferAddress>) -> DrawCommand,
    ) {
        let transform = Transforms {
            world_matrix: [
                [matrix.a, matrix.b, 0.0, 0.0],
                [matrix.c, matrix.d, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [
                    matrix.tx.to_pixels() as f32,
                    matrix.ty.to_pixels() as f32,
                    tz as f32,
                    1.0,
                ],
            ],
            mult_color: color_transform.mult_rgba_normalized(),
            add_color: color_transform.add_rgba_normalized(),
        };
        self.add_transformed(transform, vertices, command_builder);
    }

    /// AQW build: before a draw: the pass being put together clips as it has to.
    #[inline]
    fn set_scissor(&mut self) {
        if let Some(rect) = self.scissor.before_draw(self.width, self.height) {
            self.current.push(DrawCommand::Scissor(rect));
        }
    }

    fn add_transformed(
        &mut self,
        transform: Transforms,
        vertices: Option<&[PosUvVertex]>,
        command_builder: impl FnOnce(u32, Option<wgpu::BufferAddress>) -> DrawCommand,
    ) {
        self.set_scissor();
        if let (Ok(transform_range), Ok(vertices_range)) = (
            self.transforms.add(&[transform]),
            vertices.map(|v| self.vertices.add(v)).transpose(),
        ) {
            self.current.push(command_builder(
                (transform_range.start as usize / size_of::<Transforms>()) as u32,
                vertices_range.map(|v| v.start),
            ));
        } else {
            self.emit_draw();
            self.set_scissor();
            let transform_range = self
                .transforms
                .add(&[transform])
                .expect("Buffer must be able to fit a new thing, it was just emptied");
            let vertices_range = vertices.map(|v| {
                self.vertices
                    .add(v)
                    .expect("Buffer must be able to fit a new thing, it was just emptied")
            });
            self.current.push(command_builder(
                (transform_range.start as usize / size_of::<Transforms>()) as u32,
                vertices_range.map(|v| v.start),
            ));
        }
    }
}

/// Page blends have no color transform. Store their two original texel endpoints
/// in that uniform space. The vertex shader selects a component for each corner
/// of the shared quad. No new vertex data or per-fragment arithmetic is needed.
fn page_blend_transform(rect: LayerRect, slot_x: u32, slot_y: u32) -> Transforms {
    let (u, v) = (slot_x as f32, slot_y as f32);
    let (w, h) = (rect.width as f32, rect.height as f32);
    Transforms {
        // Integer-pixel translation and scale of the original destination quad.
        world_matrix: [
            [w, 0.0, 0.0, 0.0],
            [0.0, h, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [rect.x as f32, rect.y as f32, 0.0, 1.0],
        ],
        mult_color: [u, v, u + w, v + h],
        add_color: [0.0; 4],
    }
}

/// Whole textures already have matching positions and UVs in the shared quad.
/// Compare against the GPU texture itself so crops and atlas glyphs keep their UVs.
#[inline]
fn bitmap_vertices(
    region: PixelRegion,
    texture_width: u32,
    texture_height: u32,
) -> Option<[PosUvVertex; 4]> {
    if region == PixelRegion::for_whole_size(texture_width, texture_height) {
        return None;
    }

    let u0 = region.x_min as f32 / texture_width as f32;
    let u1 = region.x_max as f32 / texture_width as f32;
    let v0 = region.y_min as f32 / texture_height as f32;
    let v1 = region.y_max as f32 / texture_height as f32;
    Some([
        PosUvVertex::new(0.0, 0.0, u0, v0, 1.0),
        PosUvVertex::new(1.0, 0.0, u1, v0, 1.0),
        PosUvVertex::new(1.0, 1.0, u1, v1, 1.0),
        PosUvVertex::new(0.0, 1.0, u0, v1, 1.0),
    ])
}

impl CommandHandler for WgpuCommandHandler<'_, '_> {
    fn blend(&mut self, commands: CommandList, blend_mode: RenderBlendMode) {
        // No render pass is open while blends are being chunked, so this is a safe point to
        // start a new parallel-encoding segment.
        crate::segments::maybe_cut(self.descriptors, self.draw_encoder);
        let is_layer = matches!(blend_mode, RenderBlendMode::Builtin(BlendMode::Layer));
        let native = self.descriptors.native_blends;
        let blend_type = match BlendType::from(blend_mode.clone()).native(native) {
            // AQW build: an Alpha or Erase blend with no Layer above it is dropped when the
            // chunks are drawn (see `Surface::draw_commands`), so don't render its contents
            // into an offscreen surface first.
            BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                if matches!(self.nearest_layer, LayerRef::None) =>
            {
                crate::perf_counters::inc(crate::perf_counters::ALPHA_ERASE_SKIPPED);
                return;
            }
            // AQW build: crowded AQW scenes hit hundreds of Multiply blends per frame, each a
            // complex blend (blend-buffer copy plus extra render passes). Onto an opaque
            // target it is exactly expressible with fixed-function blending.
            BlendType::Complex(ComplexBlend::Multiply)
                if self.opaque_target && fast_multiply_enabled() =>
            {
                crate::perf_counters::inc(crate::perf_counters::MULTIPLY_FAST);
                BlendType::Trivial(TrivialBlend::MultiplyOntoOpaque)
            }
            blend_type => {
                crate::perf_counters::inc(match &blend_type {
                    _ if is_layer => crate::perf_counters::BLEND_LAYER,
                    BlendType::Complex(mode) => {
                        crate::perf_counters::COMPLEX_BASE + enum_map::Enum::into_usize(*mode)
                    }
                    BlendType::Trivial(mode) if mode.is_native() => {
                        crate::perf_counters::NATIVE_BLENDS
                    }
                    _ => crate::perf_counters::BLEND_TRIVIAL,
                });
                blend_type
            }
        };
        // AQW build: size the layer to its content where the blend allows it (see `layer_rect_and_exact_size`).
        // Alpha/Erase change their parent outside their own content, shader blends read the
        // whole parent: those stay full-size.
        let rect_and_size = match &blend_type {
            BlendType::Trivial(_) => layer_rect_and_exact_size(&commands, self.width, self.height),
            BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase) => None,
            BlendType::Complex(_) => layer_rect_and_exact_size(&commands, self.width, self.height),
            BlendType::Shader(_) => None,
        };
        let rect = rect_and_size.map(|(rect, _)| rect);
        let mut commands = commands;
        let (layer_width, layer_height) = match rect {
            Some(rect) => {
                translate_commands(&mut commands.commands, rect.x, rect.y);
                crate::perf_counters::inc(crate::perf_counters::BOUNDED_LAYERS);
                (rect.width, rect.height)
            }
            None => (self.width, self.height),
        };
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            layer_width,
            layer_height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target_layer = if is_layer {
            LayerRef::Current
        } else {
            self.nearest_layer
        };
        let clear_color = blend_type.default_color();
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(clear_color),
            self.descriptors,
            self.meshes,
            commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            target_layer,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);

        // We currently do not support shader blends in masks. In order not to
        // break other parts of the scene, we just fall back to a normal blend.
        //
        // TODO Add support for shader blends in masks.
        let is_shader_blend_in_mask =
            self.num_masks > 0 && matches!(blend_type, BlendType::Shader(_));
        let blend_type = if is_shader_blend_in_mask {
            BlendType::Trivial(TrivialBlend::Normal)
        } else {
            blend_type
        };

        match blend_type {
            BlendType::Trivial(blend_mode) => {
                let offset = rect.map_or(Matrix::IDENTITY, |rect| {
                    Matrix::translate(
                        Twips::from_pixels(rect.x as f64),
                        Twips::from_pixels(rect.y as f64),
                    )
                });
                let transform = Transform {
                    matrix: offset * Matrix::scale(target.width() as f32, target.height() as f32),
                    tz: 0.0,
                    color_transform: Default::default(),
                    perspective_projection: None,
                };
                let texture = target.take_color_texture();
                let bind_group =
                    self.descriptors
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &self.descriptors.bind_layouts.bitmap,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(texture.view()),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(
                                        self.descriptors.bitmap_samplers.get_sampler(false, false),
                                    ),
                                },
                            ],
                            label: None,
                        });
                self.add_to_current(
                    transform.matrix,
                    transform.tz,
                    transform.color_transform,
                    |instance_index| DrawCommand::RenderTexture {
                        _texture: texture,
                        binds: bind_group,
                        instance_index,
                        blend_mode,
                    },
                );
                // AQW build: a chunk keeps its blended children's textures until it is drawn;
                // past a few, draw it now so they return to the pool (costs one extra pass).
                self.current_textures += 1;
                if self.current_textures >= MAX_TEXTURES_PER_CHUNK {
                    self.emit_draw();
                }
            }
            blend_type => {
                if !self.current.is_empty() {
                    self.emit_draw();
                }
                let chunk_blend_mode = match blend_type {
                    BlendType::Complex(complex) => ChunkBlendMode::Complex(complex),
                    BlendType::Shader(shader) => ChunkBlendMode::Shader(shader),
                    _ => unreachable!(),
                };
                self.emit_blend(Chunk::Blend {
                    texture: target.take_color_texture(),
                    blend_mode: chunk_blend_mode,
                    needs_stencil: self.num_masks > 0,
                    rect,
                    clip: self.scissor.wanted,
                });
                self.needs_stencil = self.num_masks > 0;
            }
        }
    }

    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        let texture = as_texture(&bitmap);

        let mut matrix = transform.matrix;
        pixel_snapping.apply(&mut matrix);
        matrix *= Matrix::scale(region.width() as f32, region.height() as f32);

        let vertices = bitmap_vertices(region, texture.texture.width(), texture.texture.height());

        self.add_to_current_with_vertices(
            matrix,
            transform.tz,
            transform.color_transform,
            vertices.as_ref().map(|quad| quad.as_slice()),
            |instance_index, vertex_offset| DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset,
                smoothing,
                blend_mode: TrivialBlend::Normal,
                render_stage3d: false,
            },
        );
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, transform: Transform) {
        let mut matrix = transform.matrix;
        {
            let texture = as_texture(&bitmap);
            matrix *= Matrix::scale(
                texture.texture.width() as f32,
                texture.texture.height() as f32,
            );
        }
        self.add_to_current(
            matrix,
            transform.tz,
            transform.color_transform,
            |instance_index| DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset: None,
                smoothing: false,
                blend_mode: TrivialBlend::Normal,
                render_stage3d: true,
            },
        );
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        self.add_to_current(
            transform.matrix,
            transform.tz,
            transform.color_transform,
            |instance_index| DrawCommand::RenderShape {
                shape,
                instance_index,
            },
        );
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        let color = if self.clearing {
            // AQW build: exactly the color, as the start of a pass clears to it (a multiplier
            // has 256 steps: 153 became 152).
            ColorTransform {
                r_multiply: Fixed8::ZERO,
                g_multiply: Fixed8::ZERO,
                b_multiply: Fixed8::ZERO,
                a_multiply: Fixed8::ZERO,
                r_add: color.r.into(),
                g_add: color.g.into(),
                b_add: color.b.into(),
                a_add: color.a.into(),
            }
        } else {
            ColorTransform::multiply_from(color)
        };
        self.add_to_current(matrix, 0.0, color, |instance_index| DrawCommand::DrawRect {
            instance_index,
        });
    }

    fn draw_line(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            self.add_to_current(
                matrix,
                0.0,
                ColorTransform::multiply_from(color),
                |instance_index| DrawCommand::DrawLine { instance_index },
            );
        }
    }

    fn draw_line_rect(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line_rect(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            self.add_to_current(
                matrix,
                0.0,
                ColorTransform::multiply_from(color),
                |instance_index| DrawCommand::DrawLineRect { instance_index },
            );
        }
    }

    fn push_mask(&mut self) {
        self.needs_stencil = true;
        self.num_masks += 1;
        self.current.push(DrawCommand::PushMask);
    }

    fn activate_mask(&mut self) {
        self.needs_stencil = true;
        self.current.push(DrawCommand::ActivateMask);
    }

    fn deactivate_mask(&mut self) {
        self.needs_stencil = true;
        self.current.push(DrawCommand::DeactivateMask);
    }

    fn pop_mask(&mut self) {
        self.needs_stencil = true;
        self.num_masks -= 1;
        self.current.push(DrawCommand::PopMask);
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            self.width,
            self.height,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let maskee = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            maskee_commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        maskee.ensure_cleared(self.draw_encoder);
        let matrix = Matrix::scale(maskee.width() as f32, maskee.height() as f32);
        let maskee = maskee.take_color_texture();

        let mask = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            mask_commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        mask.ensure_cleared(self.draw_encoder);
        let mask = mask.take_color_texture();

        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.alpha_mask,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(maskee.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });

        self.add_to_current(matrix, 0.0, Default::default(), |instance_index| {
            DrawCommand::RenderAlphaMask {
                maskee,
                mask,
                binds,
                instance_index,
            }
        });
    }
}

/// `RUFFLE_SLOW_MULTIPLY` turns the opaque-target Multiply fast path off, for A/B comparisons.
fn fast_multiply_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_SLOW_MULTIPLY").is_none())
}

#[test]
fn overlay_batch_requires_disjoint_padded_quads_across_the_whole_run() {
    let tile = |x, y| LayerRect {
        x,
        y,
        width: 64,
        height: 64,
    };
    let previous = [
        AtlasDraw::Overlay(1, tile(80, 80)),
        AtlasDraw::Overlay(1, tile(240, 240)),
    ];
    let fits = |x, y| overlay_batch_fits(previous.into_iter(), 1, tile(x, y), false, false, true);
    assert!(!fits(80, 80)); // same quad as the first, disjoint from the last
    assert!(!fits(143, 143)); // one pixel of padded corner overlap
    assert!(!fits(144, 80)); // touching fringe
    assert!(!fits(80, 16));
    assert!(!fits(239, 239));
    assert!(fits(145, 80));
    assert!(fits(15, 80));
    assert!(fits(80, 145));
    assert!(fits(80, 15));
    assert!(fits(240, 80)); // separated on a different axis from each
}

#[test]
fn overlay_batch_opt_out_requires_a_single_unmasked_uninterrupted_page() {
    let area = LayerRect {
        x: 0,
        y: 0,
        width: 64,
        height: 64,
    };
    let next = LayerRect { x: 160, ..area };
    let slot = AtlasDraw::Overlay(1, area);
    let fits = |prior: &[AtlasDraw<u32>], stencil, scissor| {
        overlay_batch_fits(prior.iter().copied(), 1, next, stencil, scissor, false)
    };
    assert!(fits(&[slot], false, false));
    assert!(!fits(&[], false, false));
    assert!(!fits(&[slot], true, false));
    assert!(!fits(&[slot], false, true));
    assert!(!fits(&[AtlasDraw::Overlay(2, area)], false, false));
    assert!(!fits(&[AtlasDraw::Trivial(area)], false, false));
    assert!(!fits(&[slot; MAX_OVERLAY_BATCH], false, false));
    for command in [
        DrawCommand::DrawRect { instance_index: 0 },
        DrawCommand::Scissor(area),
        DrawCommand::PushMask,
        DrawCommand::ActivateMask,
        DrawCommand::DeactivateMask,
        DrawCommand::PopMask,
    ] {
        assert!(matches!(overlay_slot(&command), AtlasDraw::Barrier));
    }
}

#[test]
fn interleaved_overlay_requires_all_earlier_quads_to_be_disjoint_from_the_new_one() {
    use AtlasDraw::{Barrier, Overlay, Trivial};
    let tile = |x| LayerRect {
        x,
        y: 0,
        width: 8,
        height: 8,
    };
    let fits = |prior: &[AtlasDraw<u32>], x, stencil, scissor| {
        overlay_batch_fits(prior.iter().copied(), 2, tile(x), stencil, scissor, true)
    };
    let first = Overlay(1, tile(0));
    let middle = Trivial(tile(6)); // overlapping the preceding draw is fine
    assert!(fits(&[first], 15, false, false)); // cached page change
    assert!(fits(&[middle], 15, false, false)); // leading trivial draw
    assert!(fits(&[first, middle], 15, false, false));
    assert!(!fits(&[first, middle], 14, false, false)); // touching
    assert!(!fits(&[first, middle], 10, false, false)); // overlaps only middle
    assert!(!fits(&[first, Trivial(tile(30))], 0, false, false));
    assert!(!fits(&[first, Barrier, middle], 15, false, false));
    assert!(!fits(&[middle], 15, true, false));
    assert!(!fits(&[middle], 15, false, true));
    assert!(fits(&[middle; MAX_OVERLAY_BATCH - 1], 15, false, false));
    assert!(!fits(&[middle; MAX_OVERLAY_BATCH], 15, false, false));
}

/// Model a two-sample target. First draw happened before the batch, so its samples
/// must be resolved before reading any backdrop. The third overlay overlaps the
/// first, and must read its output even though the second draw was elsewhere.
#[test]
fn overlay_batch_preserves_backdrop_reads_between_resolves() {
    let render = |batch: bool| {
        let mut target = [[10u16, 40], [7, 7], [16, 48]];
        let mut snapshot = [0; 3];
        let mut run = Vec::new();
        let mut resolves = 0;
        for x in [0, 2, 0] {
            let rect = LayerRect {
                x,
                y: 0,
                width: 1,
                height: 1,
            };
            if !batch || !overlay_batch_fits(run.iter().copied(), 1, rect, false, false, true) {
                snapshot = target.map(|[a, b]| (a + b) / 2);
                resolves += 1;
                run.clear();
            }
            run.push(AtlasDraw::Overlay(1, rect));
            let pixel = x as usize;
            // Any destination-dependent operation will reveal a stale snapshot.
            target[pixel] = [snapshot[pixel] + 1; 2];
        }
        (target, resolves)
    };
    let reference = render(false);
    assert_eq!(reference, ([[27, 27], [7, 7], [33, 33]], 3));
    assert_eq!(render(true), (reference.0, 2));
}

#[test]
fn overlay_uploads_stop_before_disjoint_runs_or_barriers() {
    let tile = |x| LayerRect {
        x,
        y: 0,
        width: 64,
        height: 64,
    };
    let fits = |len, prior_shared, previous, next: Option<u32>| {
        overlay_upload_fits(len, tile(previous), prior_shared, tile(75), next.map(tile))
    };
    assert!(fits(1, false, 75, Some(75)));
    assert!(fits(2, true, 20, Some(130)));
    assert!(fits(MAX_OVERLAY_BATCH - 1, true, 75, Some(75)));
    assert!(!fits(MAX_OVERLAY_BATCH, true, 75, Some(75)));
    assert!(!fits(2, false, 75, Some(75))); // already sharing a disjoint pass
    assert!(!fits(1, false, 10, Some(75))); // disjoint predecessor
    assert!(!fits(1, false, 75, Some(140))); // keep next disjoint batch intact
    assert!(!fits(1, false, 75, None)); // end, mask, normal draw, or page break
}

#[test]
fn overlay_uploads_leave_the_last_pass_independent() {
    let rect = LayerRect {
        x: 1,
        y: 1,
        width: 64,
        height: 64,
    };
    for n in 1..=4 * MAX_OVERLAY_BATCH {
        let mut run = 1;
        let mut uploads = 1;
        for i in 1..n {
            if overlay_upload_fits(run, rect, run > 1, rect, (i + 1 < n).then_some(rect)) {
                run += 1;
            } else {
                uploads += 1;
                run = 1;
            }
        }
        assert_eq!(run, 1);
        assert_eq!(uploads, (n - 1).div_ceil(MAX_OVERLAY_BATCH) + 1);
    }
}

#[test]
fn page_blend_static_quad_preserves_positions_and_texel_endpoints() {
    // Include a one-pixel slot, a clipped edge, a padded tile, and a full page.
    for (x, y, width, height, slot_x, slot_y) in [
        (0, 0, 1, 1, 2047, 1023),
        (16351, 16373, 33, 11, 2015, 1013),
        (801, 256, 64, 128, 223, 319),
        (73, 89, ATLAS_PAGE_WIDTH, ATLAS_PAGE_MAX_HEIGHT, 0, 0),
    ] {
        let rect = LayerRect {
            x,
            y,
            width,
            height,
        };
        let transform = page_blend_transform(rect, slot_x, slot_y);
        let old = Matrix::translate(Twips::from_pixels(x as f64), Twips::from_pixels(y as f64))
            * Matrix::scale(width as f32, height as f32);
        let reference = [
            [old.a, old.b, 0.0, 0.0],
            [old.c, old.d, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [
                old.tx.to_pixels() as f32,
                old.ty.to_pixels() as f32,
                0.0,
                1.0,
            ],
        ];
        assert_eq!(transform.world_matrix, reference);
        let [u0, v0, u1, v1] = transform.mult_color;
        let left = slot_x as f32;
        let top = slot_y as f32;
        let right = left + width as f32;
        let bottom = top + height as f32;
        assert_eq!(
            [[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
            [[left, top], [right, top], [right, bottom], [left, bottom]],
        );
    }
}

#[test]
fn only_whole_bitmaps_use_the_static_quad() {
    assert!(bitmap_vertices(PixelRegion::for_whole_size(1, 1), 1, 1).is_none());
    let full = PixelRegion::for_whole_size(4, 2);
    assert!(bitmap_vertices(full, 4, 2).is_none());
    assert!(bitmap_vertices(full, 8, 2).is_some());
    assert!(bitmap_vertices(full, 4, 4).is_some());
    let glyph = PixelRegion::for_pixel(1, 0);
    let vertices = bitmap_vertices(glyph, 4, 2).expect("cropped glyph");
    assert_eq!(
        vertices.map(|v| v.position),
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    );
    assert_eq!(
        vertices.map(|v| v.uv),
        [
            [0.25, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [0.5, 0.5, 1.0],
            [0.25, 0.5, 1.0],
        ]
    );
    let shifted = PixelRegion { x_min: 1, ..full };
    assert!(bitmap_vertices(shifted, 4, 2).is_some());
}

/// Commands that draw nothing never reach `before_draw`, so a clip wanted only for them must
/// neither be set nor hide that another one is still in force.
#[test]
fn the_scissor_follows_what_is_drawn() {
    let tile = |x| LayerRect {
        x,
        y: 0,
        width: 16,
        height: 16,
    };
    let (a, b) = (tile(16), tile(32));
    let whole = LayerRect {
        width: 320,
        height: 128,
        ..tile(0)
    };
    let mut scissor = Scissor::default();
    let draw = |scissor: &mut Scissor| scissor.before_draw(whole.width, whole.height);
    // Unclipped from the start: nothing to set.
    assert_eq!(draw(&mut scissor), None);

    scissor.wanted = Some(a);
    assert_eq!(draw(&mut scissor), Some(a));
    assert_eq!(draw(&mut scissor), None);
    // Nothing is drawn in `b`: `a` is still in force, and has to be taken back.
    scissor.wanted = Some(b);
    scissor.wanted = None;
    assert_eq!(draw(&mut scissor), Some(whole));
    assert_eq!(draw(&mut scissor), None);

    // Back to the clip in force: nothing to set.
    scissor.wanted = Some(a);
    assert_eq!(draw(&mut scissor), Some(a));
    scissor.wanted = Some(b);
    scissor.wanted = Some(a);
    assert_eq!(draw(&mut scissor), None);

    // The next chunk starts unclipped: what is wanted is set again, and only that.
    scissor.next_chunk();
    assert_eq!(draw(&mut scissor), Some(a));
    scissor.next_chunk();
    scissor.wanted = None;
    assert_eq!(draw(&mut scissor), None);
}
