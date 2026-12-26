//! AQW build: blurs with running sums, on the compute side of the graphics card.
//!
//! `blur.wgsl` adds up every texel in reach for every texel it draws, so a wide blur costs more
//! than a narrow one, and the glows and blurs of a crowd or a boss are half of all the work an
//! integrated graphics card does. Along a line, though, two neighbouring sums differ by one
//! texel that comes in and one that leaves: each texel then costs two reads however wide the
//! blur is. That takes a program that walks along a line, which only a compute shader can be.
//!
//! The rounds, their order, the weights and the rounding are those of `BlurFilter::apply`. The
//! sums are exact here, where the drawn ones are off by what the card's texture filter rounds
//! away, so a result can differ by a level or two (and no longer depends on the card).
//!
//! Slots that need fewer rounds than others on their page are left alone once they're done,
//! instead of being copied from page to page.
//!
//! Only on integrated graphics, where a crowd or a boss gets 16 to 21% more pictures a second
//! from it. On a fast graphics card it changes nothing but the memory in use (these pages can't
//! be shared with those that are drawn into). `RUFFLE_NO_BLUR_SUMS` turns it off,
//! `RUFFLE_BLUR_SUMS` on for every card.
//!
//! Turu: not with OpenGL, unless `RUFFLE_BLUR_SUMS` asks for it (see `worth_it`).

use crate::buffer_pool::TexturePool;
use crate::descriptors::Descriptors;
use crate::filters::batch::{Channels, Slot};
use crate::surface::target::CommandTarget;
use bytemuck::{Pod, Zeroable};
use std::sync::{Mutex, OnceLock};
use swf::BlurFilter as BlurFilterArgs;
use wgpu::util::StagingBelt;

/// Texels along a line, and lines, one workgroup works on (`SPAN` in the shader).
const SPAN: u32 = 64;
/// Slots on a page, each with a job per direction (a tile has 12 bits for its job's number).
const MAX_JOBS: usize = 4096;

/// `Job` in the shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Job {
    rect: [u32; 4],
    params: [f32; 4],
}

/// What the workgroups of every round do.
struct Plan {
    /// A horizontal job for each slot, then a vertical one for each.
    jobs: Vec<Job>,
    /// The horizontal and the vertical tiles, those of the slots with the most rounds first.
    tiles: [Vec<u32>; 2],
    /// For each round, how many of the tiles (horizontal, vertical) have it.
    rounds: Vec<[u32; 2]>,
}

/// Whether a blur does anything in either direction (a width of 1 or less does nothing).
fn blurs(filter: &BlurFilterArgs) -> bool {
    filter.num_passes() > 0
        && (filter.blur_x > swf::Fixed16::ONE || filter.blur_y > swf::Fixed16::ONE)
}

impl Plan {
    fn new(slots: &[(Slot, Option<BlurFilterArgs>)]) -> Self {
        // (A slot that isn't blurred is copied, in the first round.)
        let rounds_of = |filter: &Option<BlurFilterArgs>| {
            filter
                .as_ref()
                .filter(|filter| blurs(filter))
                .map_or(1, |filter| filter.num_passes())
        };
        let mut order: Vec<_> = slots.iter().collect();
        order.sort_by_key(|(_, filter)| std::cmp::Reverse(rounds_of(filter)));
        let most = order.first().map_or(0, |(_, filter)| rounds_of(filter));
        let mut plan = Self {
            jobs: Vec::with_capacity(order.len() * 2),
            tiles: Default::default(),
            rounds: vec![[0; 2]; usize::from(most)],
        };
        for vertical in [false, true] {
            let d = usize::from(vertical);
            for (slot, filter) in &order {
                let job = plan.jobs.len() as u32;
                let full_size = filter
                    .as_ref()
                    .filter(|filter| blurs(filter))
                    .map_or(1.0, |f| {
                        if vertical { f.blur_y } else { f.blur_x }
                            .to_f32()
                            .min(255.0)
                    });
                // As in `BlurFilter::apply`; a width of 1 or less leaves a texel as it is.
                let params = if full_size > 1.0 {
                    let radius = (full_size - 1.0) / 2.0;
                    let m = radius.ceil() - 1.0;
                    [
                        full_size,
                        m,
                        ((radius - m) * 255.0).floor() / 255.0,
                        f32::from(vertical),
                    ]
                } else {
                    [1.0, 0.0, 0.0, f32::from(vertical)]
                };
                plan.jobs.push(Job {
                    rect: [slot.x, slot.y, slot.width, slot.height],
                    params,
                });
                let (along, across) = if vertical {
                    (slot.height, slot.width)
                } else {
                    (slot.width, slot.height)
                };
                for line in 0..across.div_ceil(SPAN) {
                    for stretch in 0..along.div_ceil(SPAN) {
                        plan.tiles[d].push(job | stretch << 12 | line << 22);
                    }
                }
                for round in &mut plan.rounds[..usize::from(rounds_of(filter))] {
                    round[d] = plan.tiles[d].len() as u32;
                }
            }
        }
        plan
    }
}

/// What it takes to write a page with some channels.
struct Variant {
    channels: Channels,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    /// Reading a page like the one it writes, and (`Channels::Alpha`) the picture itself.
    pipelines: [OnceLock<wgpu::ComputePipeline>; 2],
}

pub struct BlurSums {
    supported: bool,
    all: Variant,
    /// For `Channels::Alpha`, where the card's compute shaders can write such a page.
    alpha: Option<Variant>,
    /// The jobs and tiles of the page being blurred, written again for each; made anew when
    /// a page needs more room.
    buffer: Mutex<wgpu::Buffer>,
}

fn make_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: create_debug_label!("Blur jobs").as_deref(),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The shader, with what its text leaves open filled in.
fn shader(channels: Channels, from_color: bool) -> String {
    let (format, texel, pick, stored) = match channels {
        Channels::All => ("rgba8unorm", "vec4<f32>", "texel", "value"),
        Channels::Alpha => (
            "r8unorm",
            "f32",
            if from_color { "texel.a" } else { "texel.r" },
            "vec4<f32>(value, 0.0, 0.0, 1.0)",
        ),
    };
    let rest = include_str!("../../shaders/filter/blur_sums.wgsl").replace(
        "texture_storage_2d<FORMAT",
        &format!("texture_storage_2d<{format}"),
    );
    format!(
        "alias Texel = {texel};\n\
         fn pick(texel: vec4<f32>) -> Texel {{ return {pick}; }}\n\
         fn stored(value: Texel) -> vec4<f32> {{ return {stored}; }}\n\
         {rest}"
    )
}

impl Variant {
    fn pipeline(&self, descriptors: &Descriptors, from_color: bool) -> &wgpu::ComputePipeline {
        self.pipelines[usize::from(from_color)].get_or_init(|| {
            let _timer =
                crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::PIPELINE);
            let module = descriptors
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: create_debug_label!("Shader filter/blur_sums.wgsl").as_deref(),
                    source: wgpu::ShaderSource::Wgsl(shader(self.channels, from_color).into()),
                });
            descriptors
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: create_debug_label!("Blur sums").as_deref(),
                    layout: Some(&self.pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        })
    }
}

/// Whether blurs are made with running sums on a card that can.
///
/// Turu: never with OpenGL. A Galaxy S24 FE's driver (Xclipse 940, OpenGL ES) crashes in
/// `glDispatchCompute` every time, and OpenGL is what is left where nothing else starts, so it
/// keeps to what is known to work: wide blurs are shrunk instead (`blur::should_downsample`).
fn worth_it(backend: wgpu::Backend, integrated: bool) -> bool {
    integrated && backend != wgpu::Backend::Gl
}

impl BlurSums {
    pub fn new(device: &wgpu::Device, adapter: &wgpu::Adapter) -> Self {
        let limits = device.limits();
        let supported = limits.max_storage_textures_per_shader_stage >= 1
            && limits.max_storage_buffers_per_shader_stage >= 2
            && limits.max_compute_invocations_per_workgroup >= SPAN
            && limits.max_compute_workgroup_size_x >= SPAN
            && limits.max_compute_workgroups_per_dimension >= 65535
            && std::env::var_os("RUFFLE_NO_BLUR_SUMS").is_none();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let list = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let variant = |channels: Channels| {
            let entries = [
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        multisampled: false,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: channels.format(),
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
                entry(2, list),
                entry(3, list),
            ];
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: create_debug_label!("Blur sums binds").as_deref(),
                // (Nothing a card without compute shaders would refuse.)
                entries: if supported { &entries } else { &[] },
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            Variant {
                channels,
                layout,
                pipeline_layout,
                pipelines: Default::default(),
            }
        };
        let writes_alpha = supported
            && device
                .features()
                .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && adapter
                .get_texture_format_features(Channels::Alpha.format())
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING);
        let usage = if supported { 64 * 1024 } else { 16 };
        let buffer = if supported {
            make_buffer(device, usage)
        } else {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: usage,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            supported,
            all: variant(Channels::All),
            alpha: writes_alpha.then(|| variant(Channels::Alpha)),
            buffer: Mutex::new(buffer),
        }
    }

    /// Whether this card's blurs are made here.
    pub fn enabled(&self, descriptors: &Descriptors, channels: Channels) -> bool {
        static EVERYWHERE: OnceLock<bool> = OnceLock::new();
        self.supported
            && (channels == Channels::All || self.alpha.is_some())
            && (worth_it(descriptors.backend, descriptors.integrated)
                || *EVERYWHERE.get_or_init(|| std::env::var_os("RUFFLE_BLUR_SUMS").is_some()))
    }

    /// Builds the pipeline ahead of time (see `Descriptors::warm_up`).
    pub fn warm_up(&self, descriptors: &Descriptors, glows: Channels) {
        if self.enabled(descriptors, Channels::All) {
            self.all.pipeline(descriptors, false);
        }
        if let Some(alpha) = &self.alpha
            && glows == Channels::Alpha
            && self.enabled(descriptors, Channels::Alpha)
        {
            alpha.pipeline(descriptors, true);
            alpha.pipeline(descriptors, false);
        }
    }

    /// Blurs every slot of `source` with its own arguments (`None`: copied as it is) into a new
    /// page of that size. What's between the slots there is undefined.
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
    ) -> CommandTarget {
        debug_assert!(self.supported && !slots.is_empty() && slots.len() * 2 <= MAX_JOBS);
        let device = &descriptors.device;
        let variant = match (channels, &self.alpha) {
            (Channels::Alpha, Some(alpha)) => alpha,
            _ => &self.all,
        };
        debug_assert_eq!(variant.channels, channels);
        let plan = Plan::new(slots);

        // The jobs, then the horizontal tiles, then the vertical ones.
        let parts: [&[u8]; 3] = [
            bytemuck::cast_slice(&plan.jobs),
            bytemuck::cast_slice(&plan.tiles[0]),
            bytemuck::cast_slice(&plan.tiles[1]),
        ];
        let align = u64::from(descriptors.limits.min_storage_buffer_offset_alignment);
        let mut offsets = [0u64; 3];
        let mut size = 0;
        for (offset, part) in offsets.iter_mut().zip(parts) {
            *offset = size;
            size = (size + part.len() as u64).next_multiple_of(align);
        }
        let buffer = {
            let mut buffer = self.buffer.lock().expect("blur jobs");
            if buffer.size() < size {
                *buffer = make_buffer(device, size.next_power_of_two());
            }
            buffer.clone()
        };
        for (offset, part) in offsets.into_iter().zip(parts) {
            let length = wgpu::BufferSize::new(part.len() as u64).expect("at least one slot");
            crate::utils::staging_write(staging_belt, draw_encoder, &buffer, offset, length)
                .copy_from_slice(part);
        }

        let size = wgpu::Extent3d {
            width: page.0,
            height: page.1,
            depth_or_array_layers: 1,
        };
        let across = CommandTarget::new_written(descriptors, texture_pool, size, channels.format());
        let result = CommandTarget::new_written(descriptors, texture_pool, size, channels.format());
        let bind = |from: &wgpu::TextureView, to: &wgpu::TextureView, vertical: usize| {
            let part = |i: usize| {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: offsets[i],
                    size: wgpu::BufferSize::new(parts[i].len() as u64),
                })
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Blur sums group").as_deref(),
                layout: &variant.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(from),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(to),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: part(0),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: part(1 + vertical),
                    },
                ],
            })
        };
        let first = bind(source, across.color_view(), 0);
        let down = bind(across.color_view(), result.color_view(), 1);
        let again =
            (plan.rounds.len() > 1).then(|| bind(result.color_view(), across.color_view(), 0));

        crate::perf_counters::inc(crate::perf_counters::RENDER_PASS);
        let mut pass = draw_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: create_debug_label!("Blur sums").as_deref(),
            timestamp_writes: None,
        });
        let from_color = channels == Channels::Alpha;
        pass.set_pipeline(variant.pipeline(descriptors, from_color));
        for (n, [horizontal, vertical]) in plan.rounds.iter().enumerate() {
            pass.set_bind_group(
                0,
                if n == 0 {
                    &first
                } else {
                    again.as_ref().expect("more rounds")
                },
                &[],
            );
            pass.dispatch_workgroups(*horizontal, 1, 1);
            if n == 0 && from_color {
                pass.set_pipeline(variant.pipeline(descriptors, false));
            }
            pass.set_bind_group(0, &down, &[]);
            pass.dispatch_workgroups(*vertical, 1, 1);
        }
        drop(pass);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur(x: f32, y: f32, passes: u8) -> Option<BlurFilterArgs> {
        Some(BlurFilterArgs {
            blur_x: swf::Fixed16::from_f32(x),
            blur_y: swf::Fixed16::from_f32(y),
            flags: swf::BlurFilterFlags::from_passes(passes),
        })
    }

    #[test]
    fn only_integrated_graphics_without_opengl_run_sums() {
        use wgpu::Backend;
        for backend in [Backend::Vulkan, Backend::Dx12, Backend::Metal] {
            assert!(worth_it(backend, true), "{backend:?}");
            assert!(!worth_it(backend, false), "{backend:?}");
        }
        assert!(!worth_it(Backend::Gl, true));
        assert!(!worth_it(Backend::Gl, false));
    }

    #[test]
    fn shaders_are_valid() {
        for (channels, from_color) in [
            (Channels::All, false),
            (Channels::Alpha, false),
            (Channels::Alpha, true),
        ] {
            let source = shader(channels, from_color);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{channels:?}: {}", e.emit_to_string(&source)));
        }
    }

    /// Every round of a slot covers each of its texels once in both directions, and rounds it
    /// doesn't have leave it alone.
    #[test]
    fn every_texel_is_blurred_once_a_round() {
        let slot = |x, width, height| Slot {
            x,
            y: 3,
            width,
            height,
        };
        let slots = [
            (slot(0, 1, 1), None),
            (slot(10, 64, 65), blur(4.0, 4.0, 1)),
            (slot(100, 200, 63), blur(9.5, 1.0, 3)),
            (slot(400, 130, 129), blur(1.0, 0.0, 3)),
            (slot(600, 33, 300), blur(300.0, 2.0, 2)),
            (slot(700, 5, 5), blur(8.0, 8.0, 0)),
        ];
        let plan = Plan::new(&slots);
        assert_eq!(plan.jobs.len(), 2 * slots.len());
        assert_eq!(plan.rounds.len(), 3);
        for (n, round) in plan.rounds.iter().enumerate() {
            for (d, &count) in round.iter().enumerate() {
                let mut seen = std::collections::HashMap::<u32, usize>::new();
                for tile in &plan.tiles[d][..count as usize] {
                    let job = plan.jobs[(tile & 0xfff) as usize];
                    assert_eq!(job.params[3], d as f32);
                    let [x, _, width, height] = job.rect;
                    let (along, across) = if d == 1 {
                        (height, width)
                    } else {
                        (width, height)
                    };
                    let (stretch, line) = (((tile >> 12) & 0x3ff) * SPAN, (tile >> 22) * SPAN);
                    assert!(stretch < along && line < across);
                    let texels = (along - stretch).min(SPAN) * (across - line).min(SPAN);
                    *seen.entry(x).or_default() += texels as usize;
                }
                for (slot, filter) in &slots {
                    // (Not blurred: copied in the first round.)
                    let rounds = match filter {
                        Some(filter) if blurs(filter) => usize::from(filter.num_passes()),
                        _ => 1,
                    };
                    let texels = (slot.width * slot.height) as usize;
                    assert_eq!(seen.get(&slot.x).copied(), (n < rounds).then_some(texels));
                }
            }
        }
        // The widest a blur gets, and a width that does nothing.
        let job = |x| plan.jobs.iter().filter(move |job| job.rect[0] == x);
        assert!(job(600).any(|job| job.params[..2] == [255.0, 126.0]));
        assert!(job(400).all(|job| job.params[..3] == [1.0, 0.0, 0.0]));
    }

    /// The weights add up to the blur's width.
    #[test]
    fn the_weights_add_up() {
        for width in [1.5f32, 2.0, 3.0, 4.0, 5.8, 17.25, 255.0] {
            let slot = Slot {
                x: 0,
                y: 0,
                width: 9,
                height: 9,
            };
            let [full_size, m, weight, _] =
                Plan::new(&[(slot, blur(width, width, 1))]).jobs[0].params;
            // (In 65536ths.)
            assert!((full_size - width).abs() < 1.0 / 32768.0);
            assert!((2.0 * m + 1.0 + 2.0 * weight - width).abs() <= 2.1 / 255.0);
        }
    }
}
