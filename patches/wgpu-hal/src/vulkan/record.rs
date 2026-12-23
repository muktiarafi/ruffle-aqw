//! Turu: recorded Vulkan command buffers.
//!
//! `wgpu-core` encodes every render pass into its own HAL command buffer (plus a `"Pre Pass"`
//! command buffer for resource-transition barriers inserted before it), and Ruffle records
//! dozens of passes per segment in crowded AQW scenes. Recording each pass directly into a
//! native `VkCommandBuffer` produced 50–98 `VkCommandBuffer`s per segment; on Qualcomm Adreno
//! (`vulkan.adreno.so`) each command buffer allocates 64 KB chunks via `calloc` -> Scudo
//! secondary (3 kernel VMAs each), driving map-count exhaustion (`TURU-ANDROID-1G` / `1H`) and
//! high per-pass `vkBeginCommandBuffer` / `vkEndCommandBuffer` / `vkQueueSubmit` overhead.
//!
//! Modeled on D3D12's `dx12::record`, this module records HAL commands into compact POD ops
//! (`size_of::<Op>() <= 32`) with recycled side buffers, and `CommandEncoder::merge_command_buffers`
//! replays consecutive recorded buffers in order into a single native `VkCommandBuffer` while
//! eliding empty buffers (such as empty `"(wgpu internal) Transit"` passes) and deduplicating
//! redundant inter-pass Vulkan dynamic/pipeline state via [`ReplayState`].
//!
//! All Vulkan handles stored here (`vk::Buffer`, `vk::Image`, `vk::Pipeline`, `vk::DescriptorSet`,
//! `vk::RenderPass`, `vk::Framebuffer`, `vk::QueryPool`, etc.) are plain `Copy` values; `wgpu-core`
//! keeps the referenced resources alive until GPU execution completes, and `framebuffers` /
//! `temp_texture_views` remain owned by `vulkan::CommandEncoder` until `reset_all`.

use alloc::{boxed::Box, ffi::CString, vec::Vec};
use core::fmt;

use ash::vk;

use super::command::DST_IMAGE_LAYOUT;

/// Side-buffer entry for [`Op::BeginRenderPass`].
#[derive(Clone, Copy, Debug)]
pub(super) struct RenderPassBeginOp {
    pub render_pass: vk::RenderPass,
    pub framebuffer: vk::Framebuffer,
    pub extent: vk::Extent2D,
    pub clear_start: u32,
    pub clear_len: u32,
}

#[derive(Debug)]
pub(super) struct CopyImageOp {
    pub src: vk::Image,
    pub src_layout: vk::ImageLayout,
    pub dst: vk::Image,
    pub dst_layout: vk::ImageLayout,
    pub start: u32,
    pub len: u32,
}

#[derive(Debug)]
pub(super) struct CopyImageToBufferOp {
    pub src: vk::Image,
    pub src_layout: vk::ImageLayout,
    pub dst: vk::Buffer,
    pub start: u32,
    pub len: u32,
}

#[derive(Debug)]
pub(super) struct CopyQueryResultsOp {
    pub pool: vk::QueryPool,
    pub first_query: u32,
    pub query_count: u32,
    pub dst: vk::Buffer,
    pub dst_offset: vk::DeviceSize,
    pub stride: vk::DeviceSize,
}

#[derive(Debug)]
pub(super) struct BindDescriptorSetLargeOp {
    pub bind_point: vk::PipelineBindPoint,
    pub layout: vk::PipelineLayout,
    pub first_set: u32,
    pub set: vk::DescriptorSet,
    pub dyn_start: u32,
    pub dyn_len: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum IndirectCountKind {
    Draw,
    DrawIndexed,
    DrawMeshTasks,
}

#[derive(Debug)]
pub(super) struct DrawIndirectCountOp {
    pub kind: IndirectCountKind,
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    pub count_buffer: vk::Buffer,
    pub count_offset: vk::DeviceSize,
    pub max_count: u32,
    pub stride: u32,
}

/// Compact recorded Vulkan command (<= 32 bytes).
#[derive(Debug)]
pub(super) enum Op {
    PipelineBufferBarriers {
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        start: u32,
        len: u32,
    },
    PipelineImageBarriers {
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        start: u32,
        len: u32,
    },
    PipelineMemoryBarrier {
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    },
    FillBuffer {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    },
    CopyBuffer {
        src: vk::Buffer,
        dst: vk::Buffer,
        start: u32,
        len: u32,
    },
    CopyImage(Box<CopyImageOp>),
    CopyBufferToImage {
        src: vk::Buffer,
        dst: vk::Image,
        start: u32,
        len: u32,
    },
    CopyImageToBuffer(Box<CopyImageToBufferOp>),
    BeginQuery {
        pool: vk::QueryPool,
        index: u32,
    },
    EndQuery {
        pool: vk::QueryPool,
        index: u32,
    },
    WriteTimestamp {
        pool: vk::QueryPool,
        index: u32,
    },
    ResetQueryPool {
        pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
    },
    CopyQueryResults(Box<CopyQueryResultsOp>),
    /// Index into [`RecordedOps::render_passes`].
    BeginRenderPass(u32),
    EndRenderPass,
    /// Inline bind-descriptor-set fast path (fits `<= 24` bytes payload).
    BindDescriptorSet {
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        first_set: u16,
        bind_point: u8,
        dyn_len: u8,
        dyn_start: u32,
    },
    BindDescriptorSetLarge(Box<BindDescriptorSetLargeOp>),
    PushConstants {
        layout: vk::PipelineLayout,
        offset: u32,
        start: u32,
        len: u32,
    },
    InsertDebugLabel(CString),
    BeginDebugLabel(CString),
    EndDebugLabel,
    BindPipeline {
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
    },
    BindIndexBuffer {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
    },
    BindVertexBuffer {
        binding: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
    },
    SetViewport(vk::Viewport),
    SetScissor(vk::Rect2D),
    SetStencilReference(u32),
    SetBlendConstants([f32; 4]),
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DrawMeshTasks([u32; 3]),
    DrawIndirect {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    },
    DrawMeshTasksIndirect {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    },
    DrawIndirectCount(Box<DrawIndirectCountOp>),
    Dispatch([u32; 3]),
    DispatchIndirect {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
    },
}

const _: () = assert!(size_of::<Op>() <= 32);

const BIND_POINT_GRAPHICS: u8 = 0;
const BIND_POINT_COMPUTE: u8 = 1;
const BIND_POINT_RAY_TRACING: u8 = 2;

fn encode_bind_point(bind_point: vk::PipelineBindPoint) -> Option<u8> {
    if bind_point == vk::PipelineBindPoint::GRAPHICS {
        Some(BIND_POINT_GRAPHICS)
    } else if bind_point == vk::PipelineBindPoint::COMPUTE {
        Some(BIND_POINT_COMPUTE)
    } else if bind_point == vk::PipelineBindPoint::RAY_TRACING_KHR {
        Some(BIND_POINT_RAY_TRACING)
    } else {
        None
    }
}

fn decode_bind_point(encoded: u8) -> vk::PipelineBindPoint {
    match encoded {
        BIND_POINT_GRAPHICS => vk::PipelineBindPoint::GRAPHICS,
        BIND_POINT_COMPUTE => vk::PipelineBindPoint::COMPUTE,
        BIND_POINT_RAY_TRACING => vk::PipelineBindPoint::RAY_TRACING_KHR,
        other => unreachable!("invalid encoded Vulkan bind point {other}"),
    }
}

/// Recorded Vulkan ops paired with their recycled POD side buffers.
#[derive(Default)]
pub(super) struct RecordedOps {
    ops: Vec<Op>,
    buffer_barriers: Vec<vk::BufferMemoryBarrier<'static>>,
    image_barriers: Vec<vk::ImageMemoryBarrier<'static>>,
    buffer_copies: Vec<vk::BufferCopy>,
    image_copies: Vec<vk::ImageCopy>,
    buffer_image_copies: Vec<vk::BufferImageCopy>,
    render_passes: Vec<RenderPassBeginOp>,
    clear_values: Vec<vk::ClearValue>,
    dynamic_offsets: Vec<u32>,
    push_words: Vec<u32>,
}

impl fmt::Debug for RecordedOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordedOps")
            .field("ops_len", &self.ops.len())
            .field("render_passes_len", &self.render_passes.len())
            .finish()
    }
}

impl RecordedOps {
    pub(super) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Whether this buffer's allocations are small enough to keep in the encoder's free list
    /// without retaining one-off spikes (matches D3D12's `recycle_ops` pattern).
    pub(super) fn can_recycle(&self) -> bool {
        const MAX_OPS_CAP: usize = 256;
        const MAX_SIDE_CAP: usize = 64;
        const MAX_WORDS_CAP: usize = 128;
        self.ops.capacity() <= MAX_OPS_CAP
            && self.buffer_barriers.capacity() <= MAX_SIDE_CAP
            && self.image_barriers.capacity() <= MAX_SIDE_CAP
            && self.buffer_copies.capacity() <= MAX_SIDE_CAP
            && self.image_copies.capacity() <= MAX_SIDE_CAP
            && self.buffer_image_copies.capacity() <= MAX_SIDE_CAP
            && self.render_passes.capacity() <= MAX_SIDE_CAP
            && self.clear_values.capacity() <= MAX_SIDE_CAP
            && self.dynamic_offsets.capacity() <= MAX_WORDS_CAP
            && self.push_words.capacity() <= MAX_WORDS_CAP
    }

    pub(super) fn clear(&mut self) {
        self.ops.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
        self.buffer_copies.clear();
        self.image_copies.clear();
        self.buffer_image_copies.clear();
        self.render_passes.clear();
        self.clear_values.clear();
        self.dynamic_offsets.clear();
        self.push_words.clear();
    }
}

fn push_range<T>(buf: &mut Vec<T>, iter: impl IntoIterator<Item = T>) -> Option<(u32, u32)> {
    let start = u32::try_from(buf.len()).expect("recorded Vulkan side-buffer offset overflow");
    buf.extend(iter);
    let len = u32::try_from(buf.len())
        .expect("recorded Vulkan side-buffer end overflow")
        .checked_sub(start)
        .expect("recorded Vulkan side-buffer length underflow");
    if len == 0 {
        None
    } else {
        Some((start, len))
    }
}

fn slice_range<T>(buf: &[T], start: u32, len: u32) -> &[T] {
    let start = start as usize;
    let end = start + len as usize;
    &buf[start..end]
}

/// Accumulates Vulkan commands into a [`RecordedOps`] buffer without touching the Vulkan driver.
#[derive(Debug)]
pub(super) struct Recorder {
    recorded: RecordedOps,
}

impl Recorder {
    pub(super) fn new(recorded: RecordedOps) -> Self {
        Self { recorded }
    }

    pub(super) fn into_ops(self) -> RecordedOps {
        self.recorded
    }

    #[inline]
    fn push(&mut self, op: Op) {
        self.recorded.ops.push(op);
    }

    pub(super) fn pipeline_buffer_barriers(
        &mut self,
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        barriers: &[vk::BufferMemoryBarrier<'static>],
    ) {
        if let Some((start, len)) =
            push_range(&mut self.recorded.buffer_barriers, barriers.iter().copied())
        {
            self.push(Op::PipelineBufferBarriers {
                src_stages,
                dst_stages,
                start,
                len,
            });
        }
    }

    pub(super) fn pipeline_image_barriers(
        &mut self,
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        barriers: &[vk::ImageMemoryBarrier<'static>],
    ) {
        if let Some((start, len)) =
            push_range(&mut self.recorded.image_barriers, barriers.iter().copied())
        {
            self.push(Op::PipelineImageBarriers {
                src_stages,
                dst_stages,
                start,
                len,
            });
        }
    }

    pub(super) fn pipeline_memory_barrier(
        &mut self,
        src_stages: vk::PipelineStageFlags,
        dst_stages: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) {
        self.push(Op::PipelineMemoryBarrier {
            src_stages,
            dst_stages,
            src_access,
            dst_access,
        });
    }

    pub(super) fn fill_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        self.push(Op::FillBuffer {
            buffer,
            offset,
            size,
        });
    }

    pub(super) fn copy_buffer(
        &mut self,
        src: vk::Buffer,
        dst: vk::Buffer,
        regions: impl IntoIterator<Item = vk::BufferCopy>,
    ) {
        if let Some((start, len)) = push_range(&mut self.recorded.buffer_copies, regions) {
            self.push(Op::CopyBuffer {
                src,
                dst,
                start,
                len,
            });
        }
    }

    pub(super) fn copy_image(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: impl IntoIterator<Item = vk::ImageCopy>,
    ) {
        if let Some((start, len)) = push_range(&mut self.recorded.image_copies, regions) {
            self.push(Op::CopyImage(Box::new(CopyImageOp {
                src,
                src_layout,
                dst,
                dst_layout,
                start,
                len,
            })));
        }
    }

    pub(super) fn copy_buffer_to_image(
        &mut self,
        src: vk::Buffer,
        dst: vk::Image,
        regions: impl IntoIterator<Item = vk::BufferImageCopy>,
    ) {
        if let Some((start, len)) = push_range(&mut self.recorded.buffer_image_copies, regions) {
            self.push(Op::CopyBufferToImage {
                src,
                dst,
                start,
                len,
            });
        }
    }

    pub(super) fn copy_image_to_buffer(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Buffer,
        regions: impl IntoIterator<Item = vk::BufferImageCopy>,
    ) {
        if let Some((start, len)) = push_range(&mut self.recorded.buffer_image_copies, regions) {
            self.push(Op::CopyImageToBuffer(Box::new(CopyImageToBufferOp {
                src,
                src_layout,
                dst,
                start,
                len,
            })));
        }
    }

    pub(super) fn begin_query(&mut self, pool: vk::QueryPool, index: u32) {
        self.push(Op::BeginQuery { pool, index });
    }

    pub(super) fn end_query(&mut self, pool: vk::QueryPool, index: u32) {
        self.push(Op::EndQuery { pool, index });
    }

    pub(super) fn write_timestamp(&mut self, pool: vk::QueryPool, index: u32) {
        self.push(Op::WriteTimestamp { pool, index });
    }

    pub(super) fn reset_query_pool(
        &mut self,
        pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        self.push(Op::ResetQueryPool {
            pool,
            first_query,
            query_count,
        });
    }

    pub(super) fn copy_query_results(
        &mut self,
        pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
        dst: vk::Buffer,
        dst_offset: vk::DeviceSize,
        stride: vk::DeviceSize,
    ) {
        self.push(Op::CopyQueryResults(Box::new(CopyQueryResultsOp {
            pool,
            first_query,
            query_count,
            dst,
            dst_offset,
            stride,
        })));
    }

    pub(super) fn begin_render_pass(
        &mut self,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_values: &[vk::ClearValue],
    ) {
        let (clear_start, clear_len) = push_range(
            &mut self.recorded.clear_values,
            clear_values.iter().copied(),
        )
        .unwrap_or((0, 0));
        let idx = u32::try_from(self.recorded.render_passes.len())
            .expect("recorded Vulkan render pass index overflow");
        self.recorded.render_passes.push(RenderPassBeginOp {
            render_pass,
            framebuffer,
            extent,
            clear_start,
            clear_len,
        });
        self.push(Op::BeginRenderPass(idx));
    }

    pub(super) fn end_render_pass(&mut self) {
        self.push(Op::EndRenderPass);
    }

    pub(super) fn bind_descriptor_set(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        set: vk::DescriptorSet,
        dynamic_offsets: &[u32],
    ) {
        let (dyn_start, dyn_len) = push_range(
            &mut self.recorded.dynamic_offsets,
            dynamic_offsets.iter().copied(),
        )
        .unwrap_or((0, 0));
        if let (Some(bp), Ok(first_set_u16), Ok(dyn_len_u8)) = (
            encode_bind_point(bind_point),
            u16::try_from(first_set),
            u8::try_from(dyn_len),
        ) {
            self.push(Op::BindDescriptorSet {
                layout,
                set,
                first_set: first_set_u16,
                bind_point: bp,
                dyn_len: dyn_len_u8,
                dyn_start,
            });
        } else {
            self.push(Op::BindDescriptorSetLarge(Box::new(
                BindDescriptorSetLargeOp {
                    bind_point,
                    layout,
                    first_set,
                    set,
                    dyn_start,
                    dyn_len,
                },
            )));
        }
    }

    pub(super) fn push_constants(&mut self, layout: vk::PipelineLayout, offset: u32, data: &[u32]) {
        if let Some((start, len)) = push_range(&mut self.recorded.push_words, data.iter().copied())
        {
            self.push(Op::PushConstants {
                layout,
                offset,
                start,
                len,
            });
        }
    }

    pub(super) fn insert_debug_label(&mut self, label: CString) {
        self.push(Op::InsertDebugLabel(label));
    }

    pub(super) fn begin_debug_label(&mut self, label: CString) {
        self.push(Op::BeginDebugLabel(label));
    }

    pub(super) fn end_debug_label(&mut self) {
        self.push(Op::EndDebugLabel);
    }

    pub(super) fn bind_pipeline(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
    ) {
        self.push(Op::BindPipeline {
            bind_point,
            pipeline,
        });
    }

    pub(super) fn bind_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
    ) {
        self.push(Op::BindIndexBuffer {
            buffer,
            offset,
            index_type,
        });
    }

    pub(super) fn bind_vertex_buffer(
        &mut self,
        binding: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
    ) {
        self.push(Op::BindVertexBuffer {
            binding,
            buffer,
            offset,
        });
    }

    pub(super) fn set_viewport(&mut self, viewport: vk::Viewport) {
        self.push(Op::SetViewport(viewport));
    }

    pub(super) fn set_scissor(&mut self, rect: vk::Rect2D) {
        self.push(Op::SetScissor(rect));
    }

    pub(super) fn set_stencil_reference(&mut self, value: u32) {
        self.push(Op::SetStencilReference(value));
    }

    pub(super) fn set_blend_constants(&mut self, color: [f32; 4]) {
        self.push(Op::SetBlendConstants(color));
    }

    pub(super) fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.push(Op::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
    }

    pub(super) fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        self.push(Op::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        });
    }

    pub(super) fn draw_mesh_tasks(&mut self, count: [u32; 3]) {
        self.push(Op::DrawMeshTasks(count));
    }

    pub(super) fn draw_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        self.push(Op::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
    }

    pub(super) fn draw_indexed_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        self.push(Op::DrawIndexedIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
    }

    pub(super) fn draw_mesh_tasks_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        self.push(Op::DrawMeshTasksIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
    }

    pub(super) fn draw_indirect_count(
        &mut self,
        kind: IndirectCountKind,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        max_count: u32,
        stride: u32,
    ) {
        self.push(Op::DrawIndirectCount(Box::new(DrawIndirectCountOp {
            kind,
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_count,
            stride,
        })));
    }

    pub(super) fn dispatch(&mut self, count: [u32; 3]) {
        self.push(Op::Dispatch(count));
    }

    pub(super) fn dispatch_indirect(&mut self, buffer: vk::Buffer, offset: vk::DeviceSize) {
        self.push(Op::DispatchIndirect { buffer, offset });
    }
}

/// Tracks Vulkan dynamic and pipeline state across merged command buffers so consecutive
/// render passes in one `VkCommandBuffer` skip redundant driver calls.
///
/// Every `wgpu-hal` Vulkan graphics pipeline declares `VIEWPORT`, `SCISSOR`, `BLEND_CONSTANTS`,
/// and `STENCIL_REFERENCE` as dynamic states, and Vulkan preserves these plus bound pipelines
/// across `vkCmdEndRenderPass` / `vkCmdBeginRenderPass`.
#[derive(Default)]
pub(super) struct ReplayState {
    graphics_pipeline: Option<vk::Pipeline>,
    compute_pipeline: Option<vk::Pipeline>,
    viewport: Option<[u32; 6]>,
    scissor: Option<[i32; 4]>,
    stencil_ref: Option<u32>,
    blend_constants: Option<[u32; 4]>,
}

#[inline]
fn viewport_bits(vp: &vk::Viewport) -> [u32; 6] {
    [
        vp.x.to_bits(),
        vp.y.to_bits(),
        vp.width.to_bits(),
        vp.height.to_bits(),
        vp.min_depth.to_bits(),
        vp.max_depth.to_bits(),
    ]
}

#[inline]
fn scissor_key(r: &vk::Rect2D) -> [i32; 4] {
    [
        r.offset.x,
        r.offset.y,
        r.extent.width as i32,
        r.extent.height as i32,
    ]
}

#[inline]
fn blend_bits(color: &[f32; 4]) -> [u32; 4] {
    [
        color[0].to_bits(),
        color[1].to_bits(),
        color[2].to_bits(),
        color[3].to_bits(),
    ]
}

impl ReplayState {
    #[inline]
    fn should_bind_pipeline(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
    ) -> bool {
        if bind_point == vk::PipelineBindPoint::GRAPHICS {
            if self.graphics_pipeline == Some(pipeline) {
                return false;
            }
            self.graphics_pipeline = Some(pipeline);
        } else if bind_point == vk::PipelineBindPoint::COMPUTE {
            if self.compute_pipeline == Some(pipeline) {
                return false;
            }
            self.compute_pipeline = Some(pipeline);
        }
        true
    }

    #[inline]
    fn should_set_viewport(&mut self, vp: &vk::Viewport) -> bool {
        let key = viewport_bits(vp);
        if self.viewport == Some(key) {
            return false;
        }
        self.viewport = Some(key);
        true
    }

    #[inline]
    fn should_set_scissor(&mut self, rect: &vk::Rect2D) -> bool {
        let key = scissor_key(rect);
        if self.scissor == Some(key) {
            return false;
        }
        self.scissor = Some(key);
        true
    }

    #[inline]
    fn should_set_stencil_ref(&mut self, value: u32) -> bool {
        if self.stencil_ref == Some(value) {
            return false;
        }
        self.stencil_ref = Some(value);
        true
    }

    #[inline]
    fn should_set_blend_constants(&mut self, color: &[f32; 4]) -> bool {
        let key = blend_bits(color);
        if self.blend_constants == Some(key) {
            return false;
        }
        self.blend_constants = Some(key);
        true
    }
}

/// Replays every op in `recorded` into `raw_cb`, skipping redundant inter-pass state binds.
///
/// # Safety
///
/// - `raw_cb` must be a valid `VkCommandBuffer` in the Vulkan "recording" state belonging to
///   `device`.
/// - All Vulkan handles referenced inside `recorded` must remain valid until `raw_cb` finishes
///   executing on the GPU.
pub(super) unsafe fn replay(
    recorded: &RecordedOps,
    device: &super::DeviceShared,
    raw_cb: vk::CommandBuffer,
    state: &mut ReplayState,
) {
    let raw = &device.raw;
    for op in &recorded.ops {
        match op {
            Op::PipelineBufferBarriers {
                src_stages,
                dst_stages,
                start,
                len,
            } => {
                let barriers = slice_range(&recorded.buffer_barriers, *start, *len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles in `barriers` are valid.
                unsafe {
                    raw.cmd_pipeline_barrier(
                        raw_cb,
                        *src_stages,
                        *dst_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        barriers,
                        &[],
                    );
                }
            }
            Op::PipelineImageBarriers {
                src_stages,
                dst_stages,
                start,
                len,
            } => {
                let barriers = slice_range(&recorded.image_barriers, *start, *len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles in `barriers` are valid.
                unsafe {
                    raw.cmd_pipeline_barrier(
                        raw_cb,
                        *src_stages,
                        *dst_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        barriers,
                    );
                }
            }
            Op::PipelineMemoryBarrier {
                src_stages,
                dst_stages,
                src_access,
                dst_access,
            } => {
                // SAFETY: caller guarantees `raw_cb` is recording.
                unsafe {
                    raw.cmd_pipeline_barrier(
                        raw_cb,
                        *src_stages,
                        *dst_stages,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(*src_access)
                            .dst_access_mask(*dst_access)],
                        &[],
                        &[],
                    );
                }
            }
            Op::FillBuffer {
                buffer,
                offset,
                size,
            } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `buffer` is valid.
                unsafe {
                    raw.cmd_fill_buffer(raw_cb, *buffer, *offset, *size, 0);
                }
            }
            Op::CopyBuffer {
                src,
                dst,
                start,
                len,
            } => {
                let regions = slice_range(&recorded.buffer_copies, *start, *len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_copy_buffer(raw_cb, *src, *dst, regions);
                }
            }
            Op::CopyImage(copy) => {
                let regions = slice_range(&recorded.image_copies, copy.start, copy.len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_copy_image(
                        raw_cb,
                        copy.src,
                        copy.src_layout,
                        copy.dst,
                        copy.dst_layout,
                        regions,
                    );
                }
            }
            Op::CopyBufferToImage {
                src,
                dst,
                start,
                len,
            } => {
                let regions = slice_range(&recorded.buffer_image_copies, *start, *len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_copy_buffer_to_image(raw_cb, *src, *dst, DST_IMAGE_LAYOUT, regions);
                }
            }
            Op::CopyImageToBuffer(copy) => {
                let regions = slice_range(&recorded.buffer_image_copies, copy.start, copy.len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_copy_image_to_buffer(
                        raw_cb,
                        copy.src,
                        copy.src_layout,
                        copy.dst,
                        regions,
                    );
                }
            }
            Op::BeginQuery { pool, index } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `pool` is valid.
                unsafe {
                    raw.cmd_begin_query(raw_cb, *pool, *index, vk::QueryControlFlags::empty());
                }
            }
            Op::EndQuery { pool, index } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `pool` is valid.
                unsafe {
                    raw.cmd_end_query(raw_cb, *pool, *index);
                }
            }
            Op::WriteTimestamp { pool, index } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `pool` is valid.
                unsafe {
                    raw.cmd_write_timestamp(
                        raw_cb,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        *pool,
                        *index,
                    );
                }
            }
            Op::ResetQueryPool {
                pool,
                first_query,
                query_count,
            } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `pool` is valid.
                unsafe {
                    raw.cmd_reset_query_pool(raw_cb, *pool, *first_query, *query_count);
                }
            }
            Op::CopyQueryResults(copy) => {
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_copy_query_pool_results(
                        raw_cb,
                        copy.pool,
                        copy.first_query,
                        copy.query_count,
                        copy.dst,
                        copy.dst_offset,
                        copy.stride,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    );
                }
            }
            Op::BeginRenderPass(idx) => {
                let rp = &recorded.render_passes[*idx as usize];
                let clear_values =
                    slice_range(&recorded.clear_values, rp.clear_start, rp.clear_len);
                let render_area = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: rp.extent,
                };
                let vk_info = vk::RenderPassBeginInfo::default()
                    .render_pass(rp.render_pass)
                    .framebuffer(rp.framebuffer)
                    .render_area(render_area)
                    .clear_values(clear_values);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_begin_render_pass(raw_cb, &vk_info, vk::SubpassContents::INLINE);
                }
            }
            Op::EndRenderPass => {
                // SAFETY: caller guarantees `raw_cb` is inside a render pass.
                unsafe {
                    raw.cmd_end_render_pass(raw_cb);
                }
            }
            Op::BindDescriptorSet {
                layout,
                set,
                first_set,
                bind_point,
                dyn_len,
                dyn_start,
            } => {
                let sets = [*set];
                let dynamic_offsets =
                    slice_range(&recorded.dynamic_offsets, *dyn_start, u32::from(*dyn_len));
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_bind_descriptor_sets(
                        raw_cb,
                        decode_bind_point(*bind_point),
                        *layout,
                        u32::from(*first_set),
                        &sets,
                        dynamic_offsets,
                    );
                }
            }
            Op::BindDescriptorSetLarge(bind) => {
                let sets = [bind.set];
                let dynamic_offsets =
                    slice_range(&recorded.dynamic_offsets, bind.dyn_start, bind.dyn_len);
                // SAFETY: caller guarantees `raw_cb` is recording and handles are valid.
                unsafe {
                    raw.cmd_bind_descriptor_sets(
                        raw_cb,
                        bind.bind_point,
                        bind.layout,
                        bind.first_set,
                        &sets,
                        dynamic_offsets,
                    );
                }
            }
            Op::PushConstants {
                layout,
                offset,
                start,
                len,
            } => {
                let words = slice_range(&recorded.push_words, *start, *len);
                // SAFETY: caller guarantees `raw_cb` is recording and `layout` is valid.
                unsafe {
                    raw.cmd_push_constants(
                        raw_cb,
                        *layout,
                        vk::ShaderStageFlags::ALL,
                        *offset,
                        bytemuck::cast_slice(words),
                    );
                }
            }
            Op::InsertDebugLabel(label) => {
                if let Some(ext) = device.extension_fns.debug_utils.as_ref() {
                    let vk_label = vk::DebugUtilsLabelEXT::default().label_name(label.as_c_str());
                    // SAFETY: `debug_utils` is enabled and `raw_cb` is recording.
                    unsafe { ext.cmd_insert_debug_utils_label(raw_cb, &vk_label) };
                }
            }
            Op::BeginDebugLabel(label) => {
                if let Some(ext) = device.extension_fns.debug_utils.as_ref() {
                    let vk_label = vk::DebugUtilsLabelEXT::default().label_name(label.as_c_str());
                    // SAFETY: `debug_utils` is enabled and `raw_cb` is recording.
                    unsafe { ext.cmd_begin_debug_utils_label(raw_cb, &vk_label) };
                }
            }
            Op::EndDebugLabel => {
                if let Some(ext) = device.extension_fns.debug_utils.as_ref() {
                    // SAFETY: `debug_utils` is enabled and `raw_cb` is recording.
                    unsafe { ext.cmd_end_debug_utils_label(raw_cb) };
                }
            }
            Op::BindPipeline {
                bind_point,
                pipeline,
            } => {
                if state.should_bind_pipeline(*bind_point, *pipeline) {
                    // SAFETY: caller guarantees `raw_cb` is recording and `pipeline` is valid.
                    unsafe {
                        raw.cmd_bind_pipeline(raw_cb, *bind_point, *pipeline);
                    }
                }
            }
            Op::BindIndexBuffer {
                buffer,
                offset,
                index_type,
            } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `buffer` is valid.
                unsafe {
                    raw.cmd_bind_index_buffer(raw_cb, *buffer, *offset, *index_type);
                }
            }
            Op::BindVertexBuffer {
                binding,
                buffer,
                offset,
            } => {
                let buffers = [*buffer];
                let offsets = [*offset];
                // SAFETY: caller guarantees `raw_cb` is recording and `buffer` is valid.
                unsafe {
                    raw.cmd_bind_vertex_buffers(raw_cb, *binding, &buffers, &offsets);
                }
            }
            Op::SetViewport(vp) => {
                if state.should_set_viewport(vp) {
                    // SAFETY: caller guarantees `raw_cb` is recording.
                    unsafe {
                        raw.cmd_set_viewport(raw_cb, 0, core::slice::from_ref(vp));
                    }
                }
            }
            Op::SetScissor(rect) => {
                if state.should_set_scissor(rect) {
                    // SAFETY: caller guarantees `raw_cb` is recording.
                    unsafe {
                        raw.cmd_set_scissor(raw_cb, 0, core::slice::from_ref(rect));
                    }
                }
            }
            Op::SetStencilReference(value) => {
                if state.should_set_stencil_ref(*value) {
                    // SAFETY: caller guarantees `raw_cb` is recording.
                    unsafe {
                        raw.cmd_set_stencil_reference(
                            raw_cb,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            *value,
                        );
                    }
                }
            }
            Op::SetBlendConstants(color) => {
                if state.should_set_blend_constants(color) {
                    // SAFETY: caller guarantees `raw_cb` is recording.
                    unsafe {
                        raw.cmd_set_blend_constants(raw_cb, color);
                    }
                }
            }
            Op::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                // SAFETY: caller guarantees `raw_cb` is inside a render pass.
                unsafe {
                    raw.cmd_draw(
                        raw_cb,
                        *vertex_count,
                        *instance_count,
                        *first_vertex,
                        *first_instance,
                    );
                }
            }
            Op::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                // SAFETY: caller guarantees `raw_cb` is inside a render pass.
                unsafe {
                    raw.cmd_draw_indexed(
                        raw_cb,
                        *index_count,
                        *instance_count,
                        *first_index,
                        *base_vertex,
                        *first_instance,
                    );
                }
            }
            Op::DrawMeshTasks(count) => {
                let ext = device
                    .extension_fns
                    .mesh_shading
                    .as_ref()
                    .expect("Feature `MESH_SHADING` not enabled");
                // SAFETY: caller guarantees `raw_cb` is inside a render pass.
                unsafe {
                    ext.cmd_draw_mesh_tasks(raw_cb, count[0], count[1], count[2]);
                }
            }
            Op::DrawIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => {
                // SAFETY: caller guarantees `raw_cb` is inside a render pass and `buffer` is valid.
                unsafe {
                    raw.cmd_draw_indirect(raw_cb, *buffer, *offset, *draw_count, *stride);
                }
            }
            Op::DrawIndexedIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => {
                // SAFETY: caller guarantees `raw_cb` is inside a render pass and `buffer` is valid.
                unsafe {
                    raw.cmd_draw_indexed_indirect(raw_cb, *buffer, *offset, *draw_count, *stride);
                }
            }
            Op::DrawMeshTasksIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => {
                let ext = device
                    .extension_fns
                    .mesh_shading
                    .as_ref()
                    .expect("Feature `MESH_SHADING` not enabled");
                // SAFETY: caller guarantees `raw_cb` is inside a render pass and `buffer` is valid.
                unsafe {
                    ext.cmd_draw_mesh_tasks_indirect(
                        raw_cb,
                        *buffer,
                        *offset,
                        *draw_count,
                        *stride,
                    );
                }
            }
            Op::DrawIndirectCount(draw) => match draw.kind {
                IndirectCountKind::Draw => {
                    let ext = device
                        .extension_fns
                        .draw_indirect_count
                        .as_ref()
                        .expect("Feature `DRAW_INDIRECT_COUNT` not enabled");
                    // SAFETY: caller guarantees `raw_cb` is inside a render pass and buffers are valid.
                    unsafe {
                        ext.cmd_draw_indirect_count(
                            raw_cb,
                            draw.buffer,
                            draw.offset,
                            draw.count_buffer,
                            draw.count_offset,
                            draw.max_count,
                            draw.stride,
                        );
                    }
                }
                IndirectCountKind::DrawIndexed => {
                    let ext = device
                        .extension_fns
                        .draw_indirect_count
                        .as_ref()
                        .expect("Feature `DRAW_INDIRECT_COUNT` not enabled");
                    // SAFETY: caller guarantees `raw_cb` is inside a render pass and buffers are valid.
                    unsafe {
                        ext.cmd_draw_indexed_indirect_count(
                            raw_cb,
                            draw.buffer,
                            draw.offset,
                            draw.count_buffer,
                            draw.count_offset,
                            draw.max_count,
                            draw.stride,
                        );
                    }
                }
                IndirectCountKind::DrawMeshTasks => {
                    let ext = device
                        .extension_fns
                        .mesh_shading
                        .as_ref()
                        .expect("Feature `MESH_SHADING` not enabled");
                    // SAFETY: caller guarantees `raw_cb` is inside a render pass and buffers are valid.
                    unsafe {
                        ext.cmd_draw_mesh_tasks_indirect_count(
                            raw_cb,
                            draw.buffer,
                            draw.offset,
                            draw.count_buffer,
                            draw.count_offset,
                            draw.max_count,
                            draw.stride,
                        );
                    }
                }
            },
            Op::Dispatch(count) => {
                // SAFETY: caller guarantees `raw_cb` is recording.
                unsafe {
                    raw.cmd_dispatch(raw_cb, count[0], count[1], count[2]);
                }
            }
            Op::DispatchIndirect { buffer, offset } => {
                // SAFETY: caller guarantees `raw_cb` is recording and `buffer` is valid.
                unsafe {
                    raw.cmd_dispatch_indirect(raw_cb, *buffer, *offset);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn recorded_ops_empty_and_side_buffer_ranges() {
        let mut rec = Recorder::new(RecordedOps::default());
        assert!(rec.recorded.is_empty());

        // Empty slices produce no ops.
        rec.pipeline_buffer_barriers(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            &[],
        );
        rec.pipeline_image_barriers(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            &[],
        );
        rec.copy_buffer(vk::Buffer::null(), vk::Buffer::null(), core::iter::empty());
        assert!(rec.recorded.is_empty());

        // Non-empty ops populate side buffers and keep exact slices.
        rec.copy_buffer(
            vk::Buffer::from_raw(1),
            vk::Buffer::from_raw(2),
            [
                vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 16,
                    size: 32,
                },
                vk::BufferCopy {
                    src_offset: 64,
                    dst_offset: 80,
                    size: 48,
                },
            ],
        );
        rec.bind_descriptor_set(
            vk::PipelineBindPoint::GRAPHICS,
            vk::PipelineLayout::from_raw(3),
            1,
            vk::DescriptorSet::from_raw(4),
            &[256, 512],
        );
        rec.begin_render_pass(
            vk::RenderPass::from_raw(5),
            vk::Framebuffer::from_raw(6),
            vk::Extent2D {
                width: 800,
                height: 600,
            },
            &[vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.25, 0.5, 1.0],
                },
            }],
        );
        rec.end_render_pass();

        let mut ops = rec.into_ops();
        assert!(!ops.is_empty());
        assert_eq!(ops.ops.len(), 4);
        assert_eq!(ops.buffer_copies.len(), 2);
        assert_eq!(ops.dynamic_offsets, [256, 512]);
        assert_eq!(ops.render_passes.len(), 1);
        assert_eq!(ops.clear_values.len(), 1);
        assert!(ops.can_recycle());

        ops.clear();
        assert!(ops.is_empty());
        assert!(ops.buffer_copies.is_empty());
        assert!(ops.dynamic_offsets.is_empty());
        assert!(ops.render_passes.is_empty());
    }

    #[test]
    fn can_recycle_rejects_oversized_buffers() {
        let mut ops = RecordedOps::default();
        assert!(ops.can_recycle());
        ops.ops.reserve(512);
        assert!(!ops.can_recycle());

        let mut side = RecordedOps::default();
        side.buffer_barriers.reserve(128);
        assert!(!side.can_recycle());
    }

    #[test]
    fn replay_state_deduplicates_and_tracks_changes() {
        let mut state = ReplayState::default();
        let gfx_a = vk::Pipeline::from_raw(10);
        let gfx_b = vk::Pipeline::from_raw(11);
        let cmp_a = vk::Pipeline::from_raw(20);

        assert!(state.should_bind_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx_a));
        assert!(!state.should_bind_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx_a));
        // Compute pipeline binding does not disturb graphics pipeline cache.
        assert!(state.should_bind_pipeline(vk::PipelineBindPoint::COMPUTE, cmp_a));
        assert!(!state.should_bind_pipeline(vk::PipelineBindPoint::COMPUTE, cmp_a));
        assert!(!state.should_bind_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx_a));
        assert!(state.should_bind_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx_b));

        // Bit-exact float viewport & blend checks (-0.0 != +0.0).
        let vp_pos = vk::Viewport {
            x: 0.0,
            y: 100.0,
            width: 200.0,
            height: -100.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let vp_neg_zero = vk::Viewport { x: -0.0, ..vp_pos };
        assert!(state.should_set_viewport(&vp_pos));
        assert!(!state.should_set_viewport(&vp_pos));
        assert!(state.should_set_viewport(&vp_neg_zero));

        let rect_a = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 800,
                height: 600,
            },
        };
        let rect_b = vk::Rect2D {
            offset: vk::Offset2D { x: 10, y: 0 },
            ..rect_a
        };
        assert!(state.should_set_scissor(&rect_a));
        assert!(!state.should_set_scissor(&rect_a));
        assert!(state.should_set_scissor(&rect_b));

        assert!(state.should_set_stencil_ref(0));
        assert!(!state.should_set_stencil_ref(0));
        assert!(state.should_set_stencil_ref(1));

        assert!(state.should_set_blend_constants(&[0.0, 0.0, 0.0, 1.0]));
        assert!(!state.should_set_blend_constants(&[0.0, 0.0, 0.0, 1.0]));
        assert!(state.should_set_blend_constants(&[-0.0, 0.0, 0.0, 1.0]));
    }
}
