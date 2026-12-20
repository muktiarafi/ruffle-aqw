//! AQW build: blur and glow passes for many cacheAsBitmap objects at once.
//!
//! The objects' contents are drawn side by side into an atlas page (see `crate::cache_batch`);
//! these passes then run each filter step over every slot of the page in one render pass, each
//! slot with its own arguments (instanced quads). Per slot, the math and the sampled texels are
//! the same as `BlurFilter`/`GlowFilter` on the object's own texture: samples are clamped to the
//! slot as the sampler clamped them to the texture's edges.

use crate::backend::RenderTargetMode;
use crate::buffer_pool::TexturePool;
use crate::descriptors::Descriptors;
use crate::filters::FilterVertex;
use crate::surface::target::CommandTarget;
use bytemuck::{Pod, Zeroable};
use std::sync::OnceLock;
use swf::{
    BlurFilter as BlurFilterArgs, ColorMatrixFilter as ColorMatrixFilterArgs,
    GlowFilter as GlowFilterArgs,
};
use wgpu::util::StagingBelt;
use wgpu::vertex_attr_array;

/// The most slots one page (and one instanced draw) holds.
pub const MAX_SLOTS: usize = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BlurInstance {
    rect: [f32; 4],
    page_dir: [f32; 4],
    params: [f32; 4],
    params2: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GlowInstance {
    rect: [f32; 4],
    page_offset: [f32; 4],
    color: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ColorMatrixInstance {
    rect: [f32; 4],
    page: [f32; 4],
    /// What red, green, blue and alpha are made of, and what is added to them.
    channels: [[f32; 4]; 4],
    extra: [f32; 4],
}

const COLOR_MATRIX_ATTRIBUTES: [wgpu::VertexAttribute; 7] = vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
];

/// The most bytes one slot's instance takes.
const INSTANCE_SIZE: usize = size_of::<ColorMatrixInstance>();
const _: () = assert!(
    INSTANCE_SIZE >= size_of::<BlurInstance>() && INSTANCE_SIZE >= size_of::<GlowInstance>()
);

const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 4] = vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
];

/// A slot of the page: where it is, in texels.
#[derive(Copy, Clone, Debug)]
pub struct Slot {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Slot {
    fn rect(&self) -> [f32; 4] {
        [
            self.x as f32,
            self.y as f32,
            self.width as f32,
            self.height as f32,
        ]
    }
}

/// The glow step of one slot (a glow, or a drop shadow's glow with its offset).
pub struct SlotGlow<'a> {
    pub slot: Slot,
    pub filter: &'a GlowFilterArgs,
    pub blur_offset: (f32, f32),
}

/// A slot switches from its blur kernel to an identity copy at its pass limit.
/// Between these boundaries the instance bytes for each axis are identical.
struct BlurPlan {
    passes: [u8; 2],
    refresh: u32,
}

struct BlurDraw {
    /// Number of instance records to upload before drawing, zero to reuse.
    upload: usize,
    /// Byte offset of this axis in the existing vertex buffer.
    offset: u64,
}

impl BlurPlan {
    fn new(slots: &[(Slot, Option<BlurFilterArgs>)]) -> Self {
        let mut passes = [0, 0];
        let mut refresh = 1; // Always initialize the first active draw.
        for filter in slots.iter().filter_map(|(_, filter)| filter.as_ref()) {
            let count = filter.num_passes();
            let active_x = filter.blur_x > swf::Fixed16::ONE;
            let active_y = filter.blur_y > swf::Fixed16::ONE;
            if active_x {
                passes[0] = passes[0].max(count);
            }
            if active_y {
                passes[1] = passes[1].max(count);
            }
            if active_x || active_y {
                // SWF encodes the pass count in five bits, so even 31 fits.
                refresh |= 1u32 << count;
            }
        }
        Self { passes, refresh }
    }

    fn draw(&self, pass: u8, horizontal: bool, slots: usize) -> BlurDraw {
        let both = pass < self.passes[0].min(self.passes[1]);
        if both && slots > MAX_SLOTS / 2 {
            // A full page only has room for one direction. As before, overwrite
            // the buffer between draws while both axes are active.
            return BlurDraw {
                upload: slots,
                offset: 0,
            };
        }
        if both && !horizontal {
            // The horizontal draw staged both arrays together.
            return BlurDraw {
                upload: 0,
                offset: (slots * size_of::<BlurInstance>()) as u64,
            };
        }
        // The first single-axis pass after a pair is also a refresh boundary.
        // The remaining direction can therefore always start at byte zero.
        let upload = if self.refresh & (1u32 << pass) == 0 {
            0
        } else if both {
            2 * slots
        } else {
            slots
        };
        BlurDraw { upload, offset: 0 }
    }
}

fn blur_instances(
    slots: &[(Slot, Option<BlurFilterArgs>)],
    page: (u32, u32),
    pass: u8,
    horizontal: bool,
) -> impl ExactSizeIterator<Item = BlurInstance> + '_ {
    slots.iter().map(move |(slot, filter)| {
        let full_size = filter.as_ref().and_then(|f| {
            (pass < f.num_passes()).then(|| {
                if horizontal {
                    f.blur_x.to_f32()
                } else {
                    f.blur_y.to_f32()
                }
                .min(255.0)
            })
        });
        let mut instance = BlurInstance {
            rect: slot.rect(),
            page_dir: [
                page.0 as f32,
                page.1 as f32,
                if horizontal { 1.0 } else { 0.0 },
                if horizontal { 0.0 } else { 1.0 },
            ],
            params: [1.0, 0.0, 0.0, 0.0],
            params2: [0.0, 0.0, 1.0, 0.0],
        };
        // Same arguments as `BlurFilter::apply`; a width of 1 or less is skipped there.
        if let Some(full_size) = full_size.filter(|&s| s > 1.0) {
            let radius = (full_size - 1.0) / 2.0;
            let m = radius.ceil() - 1.0;
            let alpha = ((radius - m) * 255.0).floor() / 255.0;
            let last_offset = 1.0 / ((1.0 / alpha) + 1.0);
            let last_weight = alpha + 1.0;
            instance.params = [full_size, m, m * 2.0, alpha];
            instance.params2 = [last_offset, last_weight, 0.0, 0.0];
        }
        instance
    })
}

impl BlurDraw {
    fn write(
        &self,
        dest: wgpu::WriteOnly<'_, [u8]>,
        slots: &[(Slot, Option<BlurFilterArgs>)],
        page: (u32, u32),
        pass: u8,
        horizontal: bool,
    ) {
        debug_assert!(self.upload == slots.len() || self.upload == 2 * slots.len());
        let first = blur_instances(slots, page, pass, horizontal);
        if self.upload == slots.len() {
            write_instances(dest, first);
        } else {
            debug_assert!(horizontal);
            write_instances(dest, first.chain(blur_instances(slots, page, pass, false)));
        }
    }
}

/// One blur invocation alternates between at most two scratch targets. A bind group
/// references the view and remains valid when a later pass overwrites the target.
/// Keep the binding with its target until this invocation returns it to the pool.
struct BlurTargets<T, B> {
    input: Option<(T, Option<B>)>,
    output: Option<(T, Option<B>)>,
}

impl<T, B> BlurTargets<T, B> {
    fn new() -> Self {
        Self {
            input: None,
            output: None,
        }
    }

    /// Call once per actual draw, after skipping inactive axes. The first draw reads
    /// the original source. Subsequent draws read the preceding draw's output.
    fn begin_pass<'a>(
        &'a mut self,
        source: &'a B,
        allocate: impl FnOnce() -> T,
        bind: impl FnOnce(&T) -> B,
    ) -> (&'a B, &'a T) {
        std::mem::swap(&mut self.input, &mut self.output);
        let input: &B = match &mut self.input {
            None => source,
            Some((target, group)) => group.get_or_insert_with(|| bind(target)),
        };
        let (output, _) = self.output.get_or_insert_with(|| (allocate(), None));
        (input, output)
    }

    fn finish(self) -> Option<T> {
        self.output.map(|(target, _)| target)
    }
}

/// What a blurred page holds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Channels {
    All,
    /// Only the alpha (see `alpha_fragment` in the shader). A glow and a drop shadow read
    /// nothing else of the blur they are made from, and the page is a quarter of the size:
    /// blurs are mostly reading and writing pages.
    Alpha,
}

impl Channels {
    pub(super) fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::All => wgpu::TextureFormat::Rgba8Unorm,
            Self::Alpha => wgpu::TextureFormat::R8Unorm,
        }
    }
}

pub struct FilterBatch {
    blur_layout: wgpu::BindGroupLayout,
    blur_pipeline_layout: wgpu::PipelineLayout,
    blur_pipeline: OnceLock<wgpu::RenderPipeline>,
    /// For `Channels::Alpha`: reading a page of alpha, and reading the picture itself.
    alpha_blur_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    glow_layout: wgpu::BindGroupLayout,
    glow_pipeline_layout: wgpu::PipelineLayout,
    /// Reading a blurred picture, and reading a page of alpha.
    glow_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    color_matrix_layout: wgpu::BindGroupLayout,
    color_matrix_pipeline_layout: wgpu::PipelineLayout,
    color_matrix_pipeline: OnceLock<wgpu::RenderPipeline>,
    instances: wgpu::Buffer,
    /// (Also for blurs outside a page, see `BlurFilter::apply`.)
    pub(super) sums: super::blur_sums::BlurSums,
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

// The staging view is write-only and need not be aligned for the instance type.
// Write each record in slot order, including identity copies in a mixed blur pass.
fn write_instances<T: Pod>(mut dest: wgpu::WriteOnly<'_, [u8]>, values: impl Iterator<Item = T>) {
    for value in values {
        let (mut record, rest) = dest.split_at(size_of::<T>());
        record.copy_from_slice(bytemuck::bytes_of(&value));
        dest = rest;
    }
}

impl FilterBatch {
    pub fn new(device: &wgpu::Device, adapter: &wgpu::Adapter) -> Self {
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: create_debug_label!("Batched blur binds").as_deref(),
            entries: &[texture_entry(0, true), sampler_entry(1, true)],
        });
        let glow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: create_debug_label!("Batched glow binds").as_deref(),
            entries: &[
                texture_entry(0, false),
                sampler_entry(1, false),
                texture_entry(2, false),
            ],
        });
        let blur_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&blur_layout)],
            immediate_size: 0,
        });
        let glow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&glow_layout)],
            immediate_size: 0,
        });
        let color_matrix_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: create_debug_label!("Batched color matrix binds").as_deref(),
                entries: &[texture_entry(0, false), sampler_entry(1, false)],
            });
        let color_matrix_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&color_matrix_layout)],
                immediate_size: 0,
            });
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: create_debug_label!("Batched filter instances").as_deref(),
            size: (MAX_SLOTS * INSTANCE_SIZE) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            blur_layout,
            blur_pipeline_layout,
            blur_pipeline: OnceLock::new(),
            alpha_blur_pipelines: Default::default(),
            glow_layout,
            glow_pipeline_layout,
            glow_pipelines: Default::default(),
            color_matrix_layout,
            color_matrix_pipeline_layout,
            color_matrix_pipeline: OnceLock::new(),
            instances,
            sums: super::blur_sums::BlurSums::new(device, adapter),
        }
    }

    fn pipeline(
        descriptors: &Descriptors,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        attributes: &[wgpu::VertexAttribute],
        (entry_point, constants): (&str, &[(&str, f64)]),
        format: wgpu::TextureFormat,
        label: &str,
    ) -> wgpu::RenderPipeline {
        let _timer =
            crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::PIPELINE);
        descriptors
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: create_debug_label!("{label}").as_deref(),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("main_vertex"),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<FilterVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x2],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            // (Four floats each.)
                            array_stride: 16 * attributes.len() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes,
                        }),
                    ],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::default(),
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry_point),
                    targets: &[Some(format.into())],
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    /// Builds the pipelines ahead of time (see `Descriptors::warm_up`).
    pub fn warm_up(&self, descriptors: &Descriptors) {
        self.blur_pipeline(descriptors);
        let glows = self.glow_channels(descriptors);
        if glows == Channels::Alpha {
            self.alpha_blur_pipeline(descriptors, true);
            self.alpha_blur_pipeline(descriptors, false);
        }
        self.glow_pipeline(descriptors, Channels::All);
        self.glow_pipeline(descriptors, glows);
        self.color_matrix_pipeline(descriptors);
        self.sums.warm_up(descriptors, glows);
    }

    fn blur_pipeline(&self, descriptors: &Descriptors) -> &wgpu::RenderPipeline {
        self.blur_pipeline.get_or_init(|| {
            Self::pipeline(
                descriptors,
                &self.blur_pipeline_layout,
                &descriptors.shaders.batch_blur_filter,
                &INSTANCE_ATTRIBUTES,
                ("main_fragment", &[]),
                Channels::All.format(),
                "Batched blur filter",
            )
        })
    }

    fn alpha_blur_pipeline(
        &self,
        descriptors: &Descriptors,
        from_color: bool,
    ) -> &wgpu::RenderPipeline {
        self.alpha_blur_pipelines[usize::from(from_color)].get_or_init(|| {
            Self::pipeline(
                descriptors,
                &self.blur_pipeline_layout,
                &descriptors.shaders.batch_blur_filter,
                &INSTANCE_ATTRIBUTES,
                (
                    "alpha_fragment",
                    &[("from_color", f64::from(u8::from(from_color)))],
                ),
                Channels::Alpha.format(),
                "Batched alpha blur filter",
            )
        })
    }

    fn glow_pipeline(&self, descriptors: &Descriptors, blurred: Channels) -> &wgpu::RenderPipeline {
        let alpha = blurred == Channels::Alpha;
        self.glow_pipelines[usize::from(alpha)].get_or_init(|| {
            Self::pipeline(
                descriptors,
                &self.glow_pipeline_layout,
                &descriptors.shaders.batch_glow_filter,
                &INSTANCE_ATTRIBUTES,
                (
                    "main_fragment",
                    &[("blurred_is_alpha", f64::from(u8::from(alpha)))],
                ),
                wgpu::TextureFormat::Rgba8Unorm,
                "Batched glow filter",
            )
        })
    }

    fn color_matrix_pipeline(&self, descriptors: &Descriptors) -> &wgpu::RenderPipeline {
        self.color_matrix_pipeline.get_or_init(|| {
            Self::pipeline(
                descriptors,
                &self.color_matrix_pipeline_layout,
                &descriptors.shaders.batch_color_matrix_filter,
                &COLOR_MATRIX_ATTRIBUTES,
                ("main_fragment", &[]),
                wgpu::TextureFormat::Rgba8Unorm,
                "Batched color matrix filter",
            )
        })
    }

    fn new_page_target(
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> CommandTarget {
        CommandTarget::new(
            descriptors,
            texture_pool,
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            format,
            1,
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            draw_encoder,
        )
    }

    /// Turu: `None` where the GPU has no staging buffer to give; that picture may draw wrong.
    fn stage_instances<T: Pod>(
        &self,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        count: usize,
    ) -> Option<wgpu::BufferViewMut> {
        debug_assert!((1..=MAX_SLOTS).contains(&count));
        let size =
            wgpu::BufferSize::new((count * size_of::<T>()) as u64).expect("at least one slot");
        crate::utils::try_staging_write(staging_belt, draw_encoder, &self.instances, 0, size)
    }

    /// One render pass drawing `count` instances (already written) over `target`.
    #[expect(clippy::too_many_arguments)]
    fn draw_instances(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        target: &CommandTarget,
        count: usize,
        offset: u64,
        label: &str,
    ) {
        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let _ = label;
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("{label}").as_deref(),
            color_attachments: &[target.color_attachments()],
            ..Default::default()
        });
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.set_vertex_buffer(0, descriptors.quad.filter_vertices.slice(..));
        render_pass.set_vertex_buffer(1, self.instances.slice(offset..));
        render_pass.set_index_buffer(
            descriptors.quad.indices.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(0..6, 0, 0..count as u32);
    }

    /// Turu: whether blurs are made with running sums (see `super::blur_sums`).
    pub fn blur_sums(&self, descriptors: &Descriptors) -> bool {
        self.sums.enabled(descriptors, Channels::All)
    }

    /// What a glow's blur is made with. (`RUFFLE_COLOR_GLOWS`, a file `color-glows` next to
    /// the player: all channels, as before.)
    pub fn glow_channels(&self, descriptors: &Descriptors) -> Channels {
        static COLOR: OnceLock<bool> = OnceLock::new();
        let sums = |channels| self.sums.enabled(descriptors, channels);
        if *COLOR.get_or_init(|| std::env::var_os("RUFFLE_COLOR_GLOWS").is_some())
            // Where running sums make the blurs, but can't write a page of alpha, they win.
            || (sums(Channels::All) && !sums(Channels::Alpha))
        {
            Channels::All
        } else {
            Channels::Alpha
        }
    }

    /// Blurs every slot of `source` with its own blur arguments (`None`: leave it as it is),
    /// like `BlurFilter::apply` on each slot's own texture (into a page with the `channels`
    /// asked for). Returns `None` if no slot needed a
    /// single pass (`BlurFilter::apply` returns `None` then too).
    #[expect(clippy::too_many_arguments)]
    pub fn blur(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &wgpu::TextureView,
        page: (u32, u32),
        slots: &[(Slot, Option<BlurFilterArgs>)],
        channels: Channels,
    ) -> Option<CommandTarget> {
        debug_assert!(slots.len() <= MAX_SLOTS);
        let plan = BlurPlan::new(slots);
        let [x_passes, y_passes] = plan.passes;
        let max_passes = x_passes.max(y_passes);
        if max_passes == 0 {
            return None;
        }
        if x_passes > 0 && y_passes > 0 && self.sums.enabled(descriptors, channels) {
            return Some(self.sums.blur(
                descriptors,
                texture_pool,
                draw_encoder,
                staging_belt,
                source,
                page,
                slots,
                channels,
            ));
        }

        let mut first = true;
        let bind = |view: &wgpu::TextureView| {
            descriptors
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: create_debug_label!("Batched blur group").as_deref(),
                    layout: &self.blur_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(
                                descriptors.bitmap_samplers.get_sampler(false, true),
                            ),
                        },
                    ],
                })
        };
        let source_group = bind(source);
        let mut targets = BlurTargets::<CommandTarget, wgpu::BindGroup>::new();
        for pass in 0..max_passes {
            for (horizontal, passes) in [(true, x_passes), (false, y_passes)] {
                if pass >= passes {
                    continue;
                }
                let (bind_group, target) = targets.begin_pass(
                    &source_group,
                    || {
                        let format = channels.format();
                        Self::new_page_target(descriptors, texture_pool, draw_encoder, page, format)
                    },
                    |input| bind(input.color_view()),
                );
                let pipeline = match channels {
                    Channels::All => self.blur_pipeline(descriptors),
                    Channels::Alpha => self.alpha_blur_pipeline(descriptors, first),
                };
                first = false;
                let draw = plan.draw(pass, horizontal, slots.len());
                if draw.upload != 0
                    && let Some(mut view) = self.stage_instances::<BlurInstance>(
                        draw_encoder,
                        staging_belt,
                        draw.upload,
                    )
                {
                    draw.write(view.slice(..), slots, page, pass, horizontal);
                }
                self.draw_instances(
                    descriptors,
                    draw_encoder,
                    pipeline,
                    bind_group,
                    target,
                    slots.len(),
                    draw.offset,
                    "Batched blur",
                );
            }
        }
        targets.finish()
    }

    /// The glow step for every slot, like `GlowFilter::apply` after its blur: `source` is the
    /// page before the filter, `blurred` the blurred page and what it holds (or `source` if
    /// nothing was blurred).
    #[expect(clippy::too_many_arguments)]
    pub fn glow<'a>(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &wgpu::TextureView,
        (blurred, channels): (&wgpu::TextureView, Channels),
        page: (u32, u32),
        slots: impl ExactSizeIterator<Item = SlotGlow<'a>>,
    ) -> CommandTarget {
        let pipeline = self.glow_pipeline(descriptors, channels);
        let instances = slots.map(|glow| {
            let filter = glow.filter;
            let flag = |set: bool| if set { 1.0 } else { 0.0 };
            GlowInstance {
                rect: glow.slot.rect(),
                page_offset: [
                    page.0 as f32,
                    page.1 as f32,
                    glow.blur_offset.0,
                    glow.blur_offset.1,
                ],
                color: [
                    f32::from(filter.color.r) / 255.0,
                    f32::from(filter.color.g) / 255.0,
                    f32::from(filter.color.b) / 255.0,
                    f32::from(filter.color.a) / 255.0,
                ],
                params: [
                    filter.strength.to_f32(),
                    flag(filter.is_inner()),
                    flag(filter.is_knockout()),
                    flag(filter.composite_source()),
                ],
            }
        });
        let count = instances.len();
        if let Some(mut view) =
            self.stage_instances::<GlowInstance>(draw_encoder, staging_belt, count)
        {
            write_instances(view.slice(..), instances);
        }
        let target = Self::new_page_target(
            descriptors,
            texture_pool,
            draw_encoder,
            page,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Batched glow group").as_deref(),
                layout: &self.glow_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(blurred),
                    },
                ],
            });
        self.draw_instances(
            descriptors,
            draw_encoder,
            pipeline,
            &bind_group,
            &target,
            count,
            0,
            "Batched glow",
        );
        target
    }

    /// The color matrix step for every slot, like `ColorMatrixFilter::apply` on each slot's own
    /// texture.
    #[expect(clippy::too_many_arguments)]
    pub fn color_matrix<'a>(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &wgpu::TextureView,
        page: (u32, u32),
        slots: impl ExactSizeIterator<Item = (Slot, &'a ColorMatrixFilterArgs)>,
    ) -> CommandTarget {
        let pipeline = self.color_matrix_pipeline(descriptors);
        let instances = slots.map(|(slot, filter)| {
            let row = |n: usize| &filter.matrix[n * 5..n * 5 + 5];
            ColorMatrixInstance {
                rect: slot.rect(),
                page: [page.0 as f32, page.1 as f32, 0.0, 0.0],
                channels: std::array::from_fn(|n| std::array::from_fn(|from| row(n)[from])),
                extra: std::array::from_fn(|n| row(n)[4]),
            }
        });
        let count = instances.len();
        if let Some(mut view) =
            self.stage_instances::<ColorMatrixInstance>(draw_encoder, staging_belt, count)
        {
            write_instances(view.slice(..), instances);
        }
        let target = Self::new_page_target(
            descriptors,
            texture_pool,
            draw_encoder,
            page,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Batched color matrix group").as_deref(),
                layout: &self.color_matrix_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
            });
        self.draw_instances(
            descriptors,
            draw_encoder,
            pipeline,
            &bind_group,
            &target,
            count,
            0,
            "Batched color matrix",
        );
        target
    }
}

#[test]
fn blur_targets_reuse_only_the_binding_for_the_last_written_texture() {
    // Use texture IDs as fake bindings. 0 is the original source, 1 and 2
    // are the pages allocated on demand. Include the longest two-axis blur.
    for draws in 0usize..=62 {
        let source = 0usize;
        let mut targets = BlurTargets::<usize, usize>::new();
        let mut allocations = 0usize;
        let mut bindings = [0usize; 2];
        let mut last = source;
        for _ in 0..draws {
            let (read, write) = targets.begin_pass(
                &source,
                || {
                    allocations += 1;
                    allocations
                },
                |page| {
                    bindings[*page - 1] += 1;
                    *page
                },
            );
            assert_eq!(*read, last);
            assert_ne!(read, write);
            last = *write;
        }
        assert_eq!(targets.finish(), (draws != 0).then_some(last));
        assert_eq!(allocations, draws.min(2));
        assert_eq!(bindings, [(draws >= 2) as usize, (draws >= 3) as usize]);
    }
}

#[test]
fn staged_filter_instances_match_the_packed_array() {
    fn compare<T: Pod>(values: &[T]) {
        let expected: &[u8] = bytemuck::cast_slice(values);
        // Guard bytes also make the destination unaligned for either struct.
        let mut bytes = vec![0xa5; expected.len() + 2];
        write_instances(
            wgpu::WriteOnly::from_mut(&mut bytes[1..1 + expected.len()]),
            values.iter().copied(),
        );
        assert_eq!(&bytes[1..1 + expected.len()], expected);
        assert_eq!(bytes[0], 0xa5);
        assert_eq!(bytes[1 + expected.len()], 0xa5);
    }

    for count in [1, 3, MAX_SLOTS] {
        let blurs: Vec<_> = (0..count)
            .map(|i| BlurInstance {
                rect: [i as f32, 8.0, 16.0, 32.0],
                page_dir: [2048.0, 512.0, 1.0, 0.0],
                params: [1.0, 0.0, 0.0, 0.0],
                params2: [0.0, 0.0, 1.0, 0.0],
            })
            .collect();
        let glows: Vec<_> = blurs
            .iter()
            .map(|blur| GlowInstance {
                rect: blur.rect,
                page_offset: [2048.0, 512.0, -3.5, 2.0],
                color: [0.25, 0.5, 0.75, 1.0],
                params: [1.5, 1.0, 0.0, 1.0],
            })
            .collect();
        compare(&blurs);
        compare(&glows);
    }
}

#[test]
fn blur_passes_keep_the_longest_active_slot_on_each_axis() {
    let blur_passes = |slots: &[_]| BlurPlan::new(slots).passes;
    let slot = Slot {
        x: 0,
        y: 0,
        width: 4,
        height: 8,
    };
    let blur = |x: f32, y: f32, passes| {
        (
            slot,
            Some(BlurFilterArgs {
                blur_x: swf::Fixed16::from_f32(x),
                blur_y: swf::Fixed16::from_f32(y),
                flags: swf::BlurFilterFlags::from_passes(passes),
            }),
        )
    };
    assert_eq!(blur_passes(&[]), [0, 0]);
    assert_eq!(blur_passes(&[(slot, None), blur(1.0, 0.0, 3)]), [0, 0]);
    assert_eq!(blur_passes(&[blur(5.0, 1.0, 1)]), [1, 0]);
    assert_eq!(blur_passes(&[blur(1.0, 1.5, 1)]), [0, 1]);
    assert_eq!(
        blur_passes(&[blur(2.0, 0.0, 3), blur(2.0, 4.0, 1), blur(4.0, 5.0, 0)]),
        [3, 1],
    );
}

#[test]
fn packed_blurs_reproduce_every_per_draw_upload() {
    fn check(slots: &[(Slot, Option<BlurFilterArgs>)]) -> (usize, usize) {
        let plan = BlurPlan::new(slots);
        let [x, y] = plan.passes;
        let page = (4096, 128);
        let stride = size_of::<BlurInstance>();
        let mut buffer = vec![0xa5; MAX_SLOTS * stride];
        let mut writes = 0;
        let mut records = 0;
        for pass in 0..x.max(y) {
            for (horizontal, passes) in [(true, x), (false, y)] {
                if pass >= passes {
                    continue;
                }
                let step = plan.draw(pass, horizontal, slots.len());
                if step.upload > 0 {
                    writes += 1;
                    records += step.upload;
                    let dest = &mut buffer[..step.upload * stride];
                    step.write(
                        wgpu::WriteOnly::from_mut(dest),
                        slots,
                        page,
                        pass,
                        horizontal,
                    );
                }
                // The previous path generated a fresh array for every active draw.
                let expected: Vec<_> = blur_instances(slots, page, pass, horizontal).collect();
                let start = step.offset as usize;
                let actual = &buffer[start..start + slots.len() * stride];
                assert_eq!(actual, bytemuck::cast_slice::<_, u8>(&expected));
            }
        }
        (writes, records)
    }

    let blur = |x: f32, y: f32, count| {
        Some(BlurFilterArgs {
            blur_x: swf::Fixed16::from_f32(x),
            blur_y: swf::Fixed16::from_f32(y),
            flags: swf::BlurFilterFlags::from_passes(count),
        })
    };
    let slot = Slot {
        x: 0,
        y: 1,
        width: 8,
        height: 9,
    };
    let pair = (slot, blur(2.5, 7.0, 3));
    assert_eq!(check(&[]), (0, 0));
    assert_eq!(check(&[(slot, None), (slot, blur(0.0, 1.0, 31))]), (0, 0));
    assert_eq!(check(&[(slot, blur(1.25, 3.5, 1))]), (1, 2));
    assert_eq!(check(std::slice::from_ref(&pair)), (1, 2));
    // One active slot becomes an identity copy after the first draw on each axis.
    assert_eq!(check(&[pair.clone(), (slot, blur(2.0, 3.0, 1))]), (2, 8));
    assert_eq!(check(&[(slot, blur(1.0, 3.0, 31))]), (1, 1));
    assert_eq!(check(&[(slot, blur(7.0, 1.0, 31))]), (1, 1));

    // Check the exact capacity boundary and both directions of the transition
    // from two active axes to one. Shorter blurs must become identity copies.
    for len in [3, MAX_SLOTS / 2, MAX_SLOTS / 2 + 1, MAX_SLOTS] {
        let mut slots = vec![pair.clone(); len];
        for (i, (rect, _)) in slots.iter_mut().enumerate() {
            rect.x = i as u32 * 8;
        }
        if len <= MAX_SLOTS / 2 {
            assert_eq!(check(&slots), (1, 2 * len));
        } else {
            assert_eq!(check(&slots), (6, 6 * len));
        }
        for (x, y) in [(1.0, 300.0), (300.0, 1.0)] {
            slots[0].1 = blur(x, y, 31);
            slots[1].1 = blur(3.25, 4.0, 1);
            slots[2].1 = None;
            check(&slots);
        }
    }
}
