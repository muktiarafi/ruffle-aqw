use crate::backend::RenderTargetMode;
use crate::buffer_pool::TexturePool;
use crate::descriptors::Descriptors;
use crate::filters::{FilterSource, FilterVertex, VERTEX_BUFFERS_DESCRIPTION_FILTERS};
use crate::surface::target::CommandTarget;
use crate::utils::SampleCountMap;
use bytemuck::{Pod, Zeroable};
use std::sync::OnceLock;
use swf::BlurFilter as BlurFilterArgs;
use wgpu::util::StagingBelt;
use wgpu::{BufferSlice, CommandEncoder, RenderPipeline, TextureView};

/// Turu: blur widths above this (in pixels) downsample per axis before running the separable box
/// blur and bilinear-upsample back (`RUFFLE_NO_FAST_BLUR=1` disables it). At 24 px the full-res
/// shader only takes 13 texture samples/pixel; at 255 px it takes 128 samples/pixel over huge
/// textures, stalling desktop and mobile GPUs.
const FAST_BLUR_THRESHOLD: f32 = 24.0;
const MIN_DOWNSAMPLED_DIM: u32 = 32;

pub(crate) fn fast_blur_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_FAST_BLUR").is_none())
}

/// Turu: computes the power-of-two downsample factor (1, 2, 4, or 8) for one axis of a blur pass.
/// Caps 1-pass box blurs at 4x (sharper box edge) and allows 8x for multi-pass blurs (smooth
/// tent/cubic B-spline response), while keeping the downsampled dimension >= `MIN_DOWNSAMPLED_DIM`.
pub(crate) fn axis_downsample_factor(blur: f32, passes: u8, dim: u32) -> u32 {
    if !fast_blur_enabled() || passes == 0 || dim < MIN_DOWNSAMPLED_DIM * 2 {
        return 1;
    }
    let full = blur.min(255.0);
    let max_ds = if passes >= 2 { 8 } else { 4 };
    let mut ds = if full > 120.0 {
        8
    } else if full > 56.0 {
        4
    } else if full > FAST_BLUR_THRESHOLD {
        2
    } else {
        1
    }
    .min(max_ds);
    while ds > 1 && dim / ds < MIN_DOWNSAMPLED_DIM {
        ds /= 2;
    }
    ds
}

/// Turu: true when `BlurFilter::apply` will take the multi-scale downsample path for this filter.
pub(crate) fn should_downsample(filter: &BlurFilterArgs, width: u32, height: u32) -> bool {
    let passes = filter.num_passes();
    axis_downsample_factor(filter.blur_x.to_f32(), passes, width) > 1
        || axis_downsample_factor(filter.blur_y.to_f32(), passes, height) > 1
}

/// This is a 1:1 match of `struct Filter` in `blur.wgsl`. See that, and the usage below, for more info.
/// Since WebGL requires 16 byte struct size (alignment), some of these fields (namely m2 and last_weight)
/// are passed in precomputed, even though they are trivial to get (addition/multiplication by constant).
/// The struct would have to be padded with dummy data otherwise anyway - these are at least useful.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
struct BlurUniform {
    direction: [f32; 2],
    full_size: f32,
    m: f32,
    m2: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
}

pub struct BlurFilter {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    vertex_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    vertices_size: wgpu::BufferSize,
    uniform_size: wgpu::BufferSize,
    pipelines: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
}

impl BlurFilter {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let sampling = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_size = std::mem::size_of::<BlurUniform>() as u64;
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[
                texture,
                sampling,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_size),
                    },
                    count: None,
                },
            ],
            label: create_debug_label!("Blur filter binds (with buffer)").as_deref(),
        });

        let vertices_size = std::mem::size_of::<[FilterVertex; 4]>() as u64;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: vertices_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        Self {
            pipelines: Default::default(),
            pipeline_layout,
            vertex_buffer,
            uniform_buffer,
            bind_group_layout,
            vertices_size: wgpu::BufferSize::new(vertices_size).expect("Definitely not zero."),
            uniform_size: wgpu::BufferSize::new(uniform_size).expect("Definitely not zero."),
        }
    }

    pub(crate) fn pipeline(
        &self,
        descriptors: &Descriptors,
        msaa_sample_count: u32,
    ) -> &wgpu::RenderPipeline {
        self.pipelines.get_or_init(msaa_sample_count, || {
            let _timer =
                crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::PIPELINE);
            let label = create_debug_label!("Blur Filter ({} msaa)", msaa_sample_count);
            descriptors
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: label.as_deref(),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &descriptors.shaders.blur_filter,
                        entry_point: Some("main_vertex"),
                        buffers: &VERTEX_BUFFERS_DESCRIPTION_FILTERS,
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
                    multisample: wgpu::MultisampleState {
                        count: msaa_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &descriptors.shaders.blur_filter,
                        entry_point: Some("main_fragment"),
                        targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    pub fn apply(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &FilterSource,
        filter: &BlurFilterArgs,
    ) -> Option<CommandTarget> {
        // A glow or shadow can still need its composite with a zero-width blur.
        // Return the same no-blur result without preparing either scratch texture.
        if filter.impotent() {
            return None;
        }
        let sample_count = source.texture.sample_count();
        let format = source.texture.format();

        // AQW build: with running sums where that's faster (see `filters::blur_sums`).
        let sums = &descriptors.filters.batch.sums;
        if sample_count == 1
            && format == wgpu::TextureFormat::Rgba8Unorm
            && source.point == (0, 0)
            && source.size == (source.texture.width(), source.texture.height())
            && filter.blur_x > swf::Fixed16::ONE
            && filter.blur_y > swf::Fixed16::ONE
            // (A dispatch takes 65,535 workgroups of 64 x 64 pixels at most.)
            && source.size.0.max(source.size.1) <= 8192
            && sums.enabled(descriptors, super::batch::Channels::All)
        {
            let (width, height) = source.size;
            let slot = super::batch::Slot {
                x: 0,
                y: 0,
                width,
                height,
            };
            return Some(sums.blur(
                descriptors,
                texture_pool,
                draw_encoder,
                staging_belt,
                &source.texture.create_view(&Default::default()),
                source.size,
                &[(slot, Some(filter.clone()))],
                super::batch::Channels::All,
            ));
        }
        let pipeline = self.pipeline(descriptors, sample_count);

        let mut previous: Option<CommandTarget> = None;
        let mut next = None;

        crate::utils::staging_write(
            &mut *staging_belt,
            draw_encoder,
            &self.vertex_buffer,
            0,
            self.vertices_size,
        )
        .copy_from_slice(bytemuck::cast_slice(&[source.vertices()]));

        let source_view = source.texture.create_view(&Default::default());

        // Turu: for large blur radii on full-texture single-sampled sources (all CAB/filter
        // paths), step down 2x per pass with hardware bilinear filtering, run the separable box
        // blur at reduced resolution, and bilinear-upsample back. Reduces GPU work by ~64-500x.
        let num_passes = filter.num_passes();
        let is_full_texture = source.point == (0, 0)
            && source.size == (source.texture.width(), source.texture.height());
        let blur_x = filter.blur_x.to_f32().min(255.0);
        let blur_y = filter.blur_y.to_f32().min(255.0);
        let (ds_x, ds_y) = if is_full_texture && sample_count == 1 {
            (
                axis_downsample_factor(blur_x, num_passes, source.size.0),
                axis_downsample_factor(blur_y, num_passes, source.size.1),
            )
        } else {
            (1, 1)
        };
        let downsampled = ds_x > 1 || ds_y > 1;
        // What the blur is made at.
        let (mut width, mut height) = source.size;
        let (mut left_x, mut left_y) = (ds_x, ds_y);
        while left_x > 1 || left_y > 1 {
            if left_x > 1 {
                left_x /= 2;
                width = width.div_ceil(2).max(1);
            }
            if left_y > 1 {
                left_y /= 2;
                height = height.div_ceil(2).max(1);
            }
            let reduced = CommandTarget::new(
                descriptors,
                texture_pool,
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                format,
                sample_count,
                RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
                draw_encoder,
            );
            let from = previous
                .as_ref()
                .map_or(&source_view, |target: &CommandTarget| target.color_view());
            Self::blit_linear(
                descriptors,
                format,
                sample_count,
                &reduced,
                from,
                draw_encoder,
            );
            previous = Some(reduced);
        }
        let strength_x = blur_x * width as f32 / source.size.0 as f32;
        let strength_y = blur_y * height as f32 / source.size.1 as f32;

        for _ in 0..(num_passes as usize) {
            for i in 0..2 {
                let horizontal = i % 2 == 0;
                let full_size = if horizontal { strength_x } else { strength_y };
                if full_size <= 1.0 {
                    // A width of 1 or less is a noop (it'd just sample itself and nothing else)
                    continue;
                }

                let (previous_view, previous_vertices, previous_width, previous_height) =
                    if let Some(input) = &previous {
                        (
                            input.color_view(),
                            descriptors.quad.filter_vertices.slice(..),
                            input.width() as f32,
                            input.height() as f32,
                        )
                    } else {
                        (
                            &source_view,
                            self.vertex_buffer.slice(..),
                            source.texture.width() as f32,
                            source.texture.height() as f32,
                        )
                    };
                // A single active direction with one pass needs only one target.
                // Keep the previous input alive while allocating the next output.
                let target = next.get_or_insert_with(|| {
                    CommandTarget::new(
                        descriptors,
                        texture_pool,
                        wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        format,
                        sample_count,
                        RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
                        draw_encoder,
                    )
                });

                // See this article for additional information on the fractional blur algorithm, as this
                // implementation was inspired by it: https://fgiesen.wordpress.com/2012/08/01/fast-blurs-2/

                // This is how much the blur "extends past" the center pixel to either side.
                let radius = (full_size - 1.0) / 2.0;

                // This is how many simple double-1 weighted pixel pairs we can sample in the center.
                // Note how we're not using floor() here. This is to guarantee that alpha is not 0 when
                // radius is a whole number: That would cause the division below to end the universe,
                // and more importantly, also waste at least one sampling of the texture (the first one).
                // This way, alpha is 1 instead in those cases (with m being one smaller), and the last
                // two samplings can be fused into one, at the right place and with the right weight.
                let m = radius.ceil() - 1.0;
                // Not the transparency kind. It's almost the fractional part of radius.
                // If radius is a whole number, however, it's 1 instead of 0.
                // The rounding is done to imitate the fixed-point calculations in Flash Player,
                // improving emulation accuracy somewhat.
                let alpha = ((radius - m) * 255.0).floor() / 255.0;

                // These control how and where the last pair of pixels are to be sampled,
                // so that the next-to-last will end up with an effective weight of 1.0,
                // and the last one with a weight of alpha. Note that the offset is relative
                // to the center of the next-to-last sampled pixel, in the range of 0 to 0.5.
                let last_offset = 1.0 / ((1.0 / alpha) + 1.0);
                let last_weight = alpha + 1.0;

                let uniform = BlurUniform {
                    direction: if horizontal {
                        [1.0 / previous_width, 0.0]
                    } else {
                        [0.0, 1.0 / previous_height]
                    },
                    full_size,
                    m,
                    m2: m * 2.0,
                    first_weight: alpha,
                    last_offset,
                    last_weight,
                };
                crate::utils::staging_write(
                    &mut *staging_belt,
                    draw_encoder,
                    &self.uniform_buffer,
                    0,
                    self.uniform_size,
                )
                .copy_from_slice(bytemuck::cast_slice(&[uniform]));

                self.render_with_uniform_buffers(
                    descriptors,
                    draw_encoder,
                    pipeline,
                    target,
                    previous_view,
                    previous_vertices,
                );

                std::mem::swap(&mut previous, &mut next);
            }
        }

        if !downsampled {
            return previous;
        }
        let output = CommandTarget::new(
            descriptors,
            texture_pool,
            wgpu::Extent3d {
                width: source.size.0,
                height: source.size.1,
                depth_or_array_layers: 1,
            },
            format,
            sample_count,
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            draw_encoder,
        );
        Self::blit_linear(
            descriptors,
            format,
            sample_count,
            &output,
            previous.as_ref()?.color_view(),
            draw_encoder,
        );
        Some(output)
    }

    /// Turu: bilinear full-quad copy used for multi-scale blur downsample/upsample steps.
    fn blit_linear(
        descriptors: &Descriptors,
        format: wgpu::TextureFormat,
        sample_count: u32,
        destination: &CommandTarget,
        source: &TextureView,
        draw_encoder: &mut CommandEncoder,
    ) {
        let copy_bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &descriptors.bind_layouts.bitmap,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, true),
                        ),
                    },
                ],
                label: create_debug_label!("Blur linear blit bind group").as_deref(),
            });
        let pipeline = descriptors.copy_pipeline(format, sample_count);
        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Blur linear blit").as_deref(),
            color_attachments: &[destination.color_attachments()],
            ..Default::default()
        });
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(0, destination.globals().bind_group(), &[]);
        render_pass.set_bind_group(2, &copy_bind_group, &[]);
        render_pass.set_vertex_buffer(0, descriptors.quad.vertices_pos_uv.slice(..));
        render_pass.set_index_buffer(
            descriptors.quad.indices.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(0..6, 0, 0..1);
    }

    fn render_with_uniform_buffers(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut CommandEncoder,
        pipeline: &RenderPipeline,
        destination: &CommandTarget,
        source: &TextureView,
        vertices: BufferSlice,
    ) {
        let filter_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Filter group").as_deref(),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, true),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                ],
            });

        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Blur filter").as_deref(),
            color_attachments: &[destination.color_attachments()],
            ..Default::default()
        });
        render_pass.set_pipeline(pipeline);

        render_pass.set_bind_group(0, &filter_group, &[]);

        render_pass.set_vertex_buffer(0, vertices);
        render_pass.set_index_buffer(
            descriptors.quad.indices.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(0..6, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use swf::{BlurFilterFlags, Fixed16};

    #[test]
    fn axis_downsample_factor_scales_by_blur_passes_and_dim() {
        // Small blurs stay at full resolution.
        assert_eq!(axis_downsample_factor(0.0, 3, 1024), 1);
        assert_eq!(axis_downsample_factor(10.0, 3, 1024), 1);
        assert_eq!(axis_downsample_factor(24.0, 3, 1024), 1);
        // Zero passes never downsample.
        assert_eq!(axis_downsample_factor(255.0, 0, 1024), 1);
        // Progressive steps for multi-pass blurs.
        assert_eq!(axis_downsample_factor(32.0, 3, 1024), 2);
        assert_eq!(axis_downsample_factor(80.0, 3, 1024), 4);
        assert_eq!(axis_downsample_factor(142.0, 3, 1024), 8);
        assert_eq!(axis_downsample_factor(255.0, 2, 1024), 8);
        // 1-pass box blur caps at 4x to keep sharper box edges.
        assert_eq!(axis_downsample_factor(255.0, 1, 1024), 4);
        // Never shrinks below MIN_DOWNSAMPLED_DIM.
        assert_eq!(axis_downsample_factor(255.0, 3, 128), 4);
        assert_eq!(axis_downsample_factor(255.0, 3, 64), 2);
        assert_eq!(axis_downsample_factor(255.0, 3, 48), 1);
    }

    #[test]
    fn should_downsample_handles_isotropic_and_1d_blurs() {
        let small = BlurFilterArgs {
            blur_x: Fixed16::from_f32(12.0),
            blur_y: Fixed16::from_f32(12.0),
            flags: BlurFilterFlags::from_passes(3),
        };
        assert!(!should_downsample(&small, 512, 512));

        let horizontal = BlurFilterArgs {
            blur_x: Fixed16::from_f32(128.0),
            blur_y: Fixed16::from_f32(0.0),
            flags: BlurFilterFlags::from_passes(3),
        };
        assert!(should_downsample(&horizontal, 512, 128));
        assert_eq!(axis_downsample_factor(0.0, 3, 128), 1);
        assert_eq!(axis_downsample_factor(128.0, 3, 512), 8);
    }
}
