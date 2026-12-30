use crate::backend::WgpuRenderBackend;
use crate::target::RenderTarget;
use crate::{Descriptors, GradientUniforms, PosColorVertex, PosUvVertex, as_texture};
use fnv::FnvHashMap;
use std::any::Any;
use std::ops::Range;
use std::sync::{Arc, Weak};
use wgpu::util::DeviceExt;

use crate::buffer_builder::BufferBuilder;
use ruffle_render::backend::{ShapeHandle, ShapeHandleImpl};
use ruffle_render::bitmap::{BitmapHandle, BitmapSource};
use ruffle_render::tessellator::{Bitmap, Draw as LyonDraw, DrawType as TessDrawType, Gradient};
use swf::GradientInterpolation;

/// How big to make gradient textures. Larger will keep more detail, but be slower and use more memory.
const GRADIENT_SIZE: usize = 256;

/// AQW build: a shape's bounds as its file declares them, made larger where its geometry goes
/// beyond them. Some of AQW's art declares too little (a drop of the Slime armor by 28 px):
/// blend layers cut such a shape off, and it showed through what stood in front of it when
/// only the moving part of the stage was drawn (see `surface::still`).
pub fn with_geometry(
    declared: swf::Rectangle<swf::Twips>,
    mesh: &ruffle_render::tessellator::Mesh,
) -> swf::Rectangle<swf::Twips> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for vertex in mesh.draws.iter().flat_map(|draw| &draw.vertices) {
        x0 = x0.min(vertex.x);
        y0 = y0.min(vertex.y);
        x1 = x1.max(vertex.x);
        y1 = y1.max(vertex.y);
    }
    if x0 > x1 || y0 > y1 {
        return declared;
    }
    let twips = |pixels: f32| swf::Twips::new((pixels * swf::Twips::TWIPS_PER_PIXEL as f32) as i32);
    let one = swf::Twips::new(1);
    let drawn = swf::Rectangle {
        x_min: twips(x0) - one,
        y_min: twips(y0) - one,
        x_max: twips(x1) + one,
        y_max: twips(y1) + one,
    };
    if !declared.is_valid() {
        return drawn;
    }
    swf::Rectangle {
        x_min: declared.x_min.min(drawn.x_min),
        y_min: declared.y_min.min(drawn.y_min),
        x_max: declared.x_max.max(drawn.x_max),
        y_max: declared.y_max.max(drawn.y_max),
    }
}

#[derive(Debug)]
pub struct Mesh {
    pub draws: Vec<Draw>,
    /// AQW build: slices of the shared shape buffers (see `crate::arena`); draw ranges are
    /// absolute offsets into them. `None` for a shape without geometry.
    pub vertices: Option<crate::arena::ArenaSlice>,
    pub indices: Option<crate::arena::ArenaSlice>,
    /// AQW build: the gradient ramps its draws use, shared between shapes (see
    /// `GradientCache`); kept alive for the draws' bind groups.
    pub gradients: Vec<Arc<SharedGradient>>,
    /// AQW build: counted in the perf log until the shape is freed.
    pub live: crate::perf_counters::LiveMesh,
    /// AQW build: the shape's bounds (in its own coordinates, including strokes), used to size
    /// blend layers to their content (see `surface::commands::layer_rect_and_exact_size`).
    pub bounds: swf::Rectangle<swf::Twips>,
    /// AQW build: a process-wide id, never reused (see `layer_cache`; a mesh is never changed
    /// in place, so the id alone identifies its geometry), and the bitmaps its draws sample
    /// (their contents can change in place: see `Texture::stamp`).
    pub id: u64,
    pub bitmaps: Vec<BitmapHandle>,
    /// Turu: its triangles again, while `crate::recorder` is on.
    pub kept: Option<crate::recorder::KeptShape>,
}

impl Mesh {
    /// AQW build: the next mesh id (see the `id` field).
    pub fn new_id() -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

impl ShapeHandleImpl for Mesh {}

pub fn as_mesh(handle: &ShapeHandle) -> &Mesh {
    <dyn Any>::downcast_ref(&*handle.0).expect("Shape handle must be a WGPU ShapeData")
}

#[derive(Debug)]
pub struct PendingDraw {
    pub draw_type: PendingDrawType,
    pub vertices: Range<wgpu::BufferAddress>,
    pub indices: Range<wgpu::BufferAddress>,
    pub index_format: wgpu::IndexFormat,
    pub num_indices: u32,
    pub num_mask_indices: u32,
}

/// AQW build: a draw's indices are 16-bit when its vertices fit (nearly every shape): half the
/// index memory, and indices were the larger part of a shape's GPU geometry (each vertex is
/// used by several triangles). Shape geometry is what grows over a long AQW session.
fn index_format(vertex_count: usize) -> wgpu::IndexFormat {
    if vertex_count <= 1 << 16 {
        wgpu::IndexFormat::Uint16
    } else {
        wgpu::IndexFormat::Uint32
    }
}

impl PendingDraw {
    pub fn finish(
        self,
        vertex_base: wgpu::BufferAddress,
        index_base: wgpu::BufferAddress,
        gradients: &[Arc<SharedGradient>],
    ) -> Draw {
        Draw {
            draw_type: self.draw_type.finish(gradients),
            vertices: self.vertices.start + vertex_base..self.vertices.end + vertex_base,
            indices: self.indices.start + index_base..self.indices.end + index_base,
            index_format: self.index_format,
            num_indices: self.num_indices,
            num_mask_indices: self.num_mask_indices,
        }
    }
}

#[derive(Debug)]
pub struct Draw {
    pub draw_type: DrawType,
    pub vertices: Range<wgpu::BufferAddress>,
    pub indices: Range<wgpu::BufferAddress>,
    /// AQW build: 16-bit or 32-bit (see `index_format`).
    pub index_format: wgpu::IndexFormat,
    pub num_indices: u32,
    pub num_mask_indices: u32,
}

impl PendingDraw {
    pub fn new<T: RenderTarget>(
        backend: &mut WgpuRenderBackend<T>,
        source: &dyn BitmapSource,
        draw: LyonDraw,
        vertex_buffer: &mut BufferBuilder,
        index_buffer: &mut BufferBuilder,
        kept: &mut Option<crate::recorder::KeptShape>,
    ) -> Option<Self> {
        Self::new_with(draw, vertex_buffer, index_buffer, |bitmap| {
            let fill = PendingDrawType::bitmap(bitmap, source, backend);
            if let Some(kept) = kept {
                kept.add_texture(fill.as_ref().and_then(PendingDrawType::texture));
            }
            fill
        })
    }

    /// AQW build: `new`, with a bitmap fill's texture and bind group looked up by
    /// `bitmap_fill` (see `crate::shape_uploads`: there the backend isn't always at hand).
    pub fn new_with(
        draw: LyonDraw,
        vertex_buffer: &mut BufferBuilder,
        index_buffer: &mut BufferBuilder,
        bitmap_fill: impl FnOnce(Bitmap) -> Option<PendingDrawType>,
    ) -> Option<Self> {
        let index_format = index_format(draw.vertices.len());
        let vertices = draw.vertices.into_iter();
        let vertices = match &draw.draw_type {
            TessDrawType::Color => vertex_buffer
                .add_strided_bytes::<{ size_of::<PosColorVertex>() }>(
                    vertices.map(|v| bytemuck::cast(PosColorVertex::from(v))),
                ),
            TessDrawType::Gradient { matrix, .. } | TessDrawType::Bitmap(Bitmap { matrix, .. }) => {
                vertex_buffer.add_strided_bytes::<{ size_of::<PosUvVertex>() }>(
                    vertices.map(|v| bytemuck::cast(PosUvVertex::from_tessellator(v, matrix))),
                )
            }
        }
        .expect("Mesh vertex buffer was too large!");

        // Each draw's indices start at a multiple of their own size, so a draw can be bound
        // with its offset (see `CommandRenderer::render_shape`).
        let indices = match index_format {
            wgpu::IndexFormat::Uint16 => index_buffer
                .add_strided_bytes(draw.indices.iter().map(|&i| (i as u16).to_ne_bytes())),
            wgpu::IndexFormat::Uint32 => index_buffer.add_strided(&draw.indices),
        }
        .expect("Mesh index buffer was too large!");

        let index_count = draw.indices.len() as u32;
        let draw_type = match draw.draw_type {
            TessDrawType::Color => PendingDrawType::color(),
            TessDrawType::Gradient {
                matrix: _,
                gradient,
            } => PendingDrawType::gradient(gradient),
            TessDrawType::Bitmap(bitmap) => bitmap_fill(bitmap)?,
        };
        Some(PendingDraw {
            draw_type,
            vertices,
            indices,
            index_format,
            num_indices: index_count,
            num_mask_indices: draw.mask_index_count,
        })
    }
}

#[derive(Debug)]
pub enum PendingDrawType {
    Color,
    Gradient {
        gradient_index: usize,
    },
    Bitmap {
        binds: BitmapBinds,
        /// AQW build: the bitmap sampled, for the mesh's `bitmaps`.
        handle: BitmapHandle,
    },
}

/// Converts an RGBA color from sRGB space to linear color space.
fn srgb_to_linear(color: f32) -> f32 {
    if color <= 0.04045 {
        color / 12.92
    } else {
        f32::powf((color + 0.055) / 1.055, 2.4)
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

impl PendingDrawType {
    pub fn color() -> Self {
        PendingDrawType::Color
    }

    pub fn gradient(gradient_index: usize) -> Self {
        PendingDrawType::Gradient { gradient_index }
    }

    pub fn bitmap<T: RenderTarget>(
        bitmap: Bitmap,
        source: &dyn BitmapSource,
        backend: &mut WgpuRenderBackend<T>,
    ) -> Option<Self> {
        let handle = source.bitmap_handle(bitmap.bitmap_id, backend)?;
        let texture = as_texture(&handle);
        let binds = texture.bind_group(
            bitmap.is_repeating,
            bitmap.is_smoothed,
            &backend.descriptors.device,
            &backend.descriptors.bind_layouts.bitmap,
            &handle,
            &backend.descriptors.bitmap_samplers,
        );

        Some(PendingDrawType::Bitmap {
            binds: binds.clone(),
            handle,
        })
    }

    /// Turu: the bitmap a bitmap fill samples.
    pub fn texture(&self) -> Option<BitmapHandle> {
        match self {
            PendingDrawType::Bitmap { handle, .. } => Some(handle.clone()),
            _ => None,
        }
    }

    pub fn finish(self, gradients: &[Arc<SharedGradient>]) -> DrawType {
        match self {
            PendingDrawType::Color => DrawType::Color,
            PendingDrawType::Gradient { gradient_index } => DrawType::Gradient {
                bind_group: gradients[gradient_index].bind_group.clone(),
            },
            PendingDrawType::Bitmap { binds, .. } => DrawType::Bitmap { binds },
        }
    }
}

#[derive(Debug)]
pub enum DrawType {
    Color,
    Gradient { bind_group: wgpu::BindGroup },
    Bitmap { binds: BitmapBinds },
}

/// AQW build: what a gradient's GPU side is made of: its 256-pixel ramp and its uniforms
/// (type, focal point, interpolation, repeat). Two fills with the same key draw exactly the
/// same, so they share one `SharedGradient`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct GradientKey {
    colors: [u8; GRADIENT_SIZE * 4],
    uniforms: [u8; std::mem::size_of::<GradientUniforms>()],
}

impl GradientKey {
    pub fn of(gradient: &Gradient) -> Self {
        let uniforms = *bytemuck::bytes_of(&GradientUniforms::from(gradient))
            .first_chunk()
            .expect("GradientUniforms bytes");
        Self {
            colors: ramp(gradient),
            uniforms,
        }
    }

    /// The uniforms, as uploaded.
    pub fn uniform_bytes(&self) -> &[u8] {
        &self.uniforms
    }
}

/// The gradient's 256-pixel RGBA ramp (what stock Ruffle made a texture of per gradient).
fn ramp(gradient: &Gradient) -> [u8; GRADIENT_SIZE * 4] {
    ramp_of(&gradient.records, gradient.interpolation)
}

/// AQW build: `ramp` of the records alone (also the lookup table of a gradient glow filter,
/// see `filters::gradient_glow`).
pub(crate) fn ramp_of(
    records: &[swf::GradientRecord],
    interpolation: GradientInterpolation,
) -> [u8; GRADIENT_SIZE * 4] {
    if records.is_empty() {
        [0; GRADIENT_SIZE * 4]
    } else {
        let mut colors = [0; GRADIENT_SIZE * 4];
        let mut last = 0;
        let mut next = 1.min(records.len() - 1);

        let convert = if interpolation == GradientInterpolation::LinearRgb {
            |c| srgb_to_linear(c / 255.0) * 255.0
        } else {
            |c| c
        };

        // Convert each stop once. Linear RGB uses a power function per channel.
        // Advance at most one stop per pixel, even for repeated or unsorted ratios.
        let rgb = |c: swf::Color| [c.r, c.g, c.b].map(|v| convert(v as f32));
        let mut left = rgb(records[0].color);
        let mut right = if next == last {
            left
        } else {
            rgb(records[next].color)
        };
        for t in 0..GRADIENT_SIZE {
            if last + 1 < records.len() && t > records[next].ratio as usize {
                last += 1;
                next = (last + 1).min(records.len() - 1);
                left = right;
                if next != last {
                    right = rgb(records[next].color);
                }
            }

            let last_record = &records[last];
            let next_record = &records[next];

            let a = if t <= last_record.ratio as usize || last_record.ratio == next_record.ratio {
                // We are before the first gradient record,
                // or this record's ratio is equal to the next one,
                // meaning we need to do a full stop of this color for 1 pixel.
                0.0
            } else if t > next_record.ratio as usize {
                // We are after the last record
                1.0
            } else {
                (t as f32 - last_record.ratio as f32)
                    / (next_record.ratio as f32 - last_record.ratio as f32)
            };

            for channel in 0..3 {
                colors[t * 4 + channel] = lerp(left[channel], right[channel], a) as u8;
            }
            colors[(t * 4) + 3] =
                lerp(last_record.color.a as f32, next_record.color.a as f32, a) as u8;
        }

        colors
    }
}

/// AQW build: a gradient's texture, uniforms and bind group, shared by every tessellation of
/// every shape whose gradient has the same `GradientKey`. Stock Ruffle made all three per
/// gradient per tessellation: a long AQW session had thousands of tiny textures (each taking
/// an allocator page), views and bind groups, most of them identical. The texture and its
/// contents are the same as before, so shapes draw the same.
#[derive(Debug)]
pub struct SharedGradient {
    pub bind_group: wgpu::BindGroup,
    _texture_view: wgpu::TextureView,
    _uniforms: crate::arena::ArenaSlice,
}

impl SharedGradient {
    /// `uniforms` holds `key.uniform_bytes()`, uploaded.
    pub fn new(
        descriptors: &Descriptors,
        key: &GradientKey,
        uniforms: crate::arena::ArenaSlice,
    ) -> Self {
        let texture = descriptors.device.create_texture_with_data(
            &descriptors.queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: GRADIENT_SIZE as u32,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &key.colors[..],
        );
        let texture_view = texture.create_view(&Default::default());
        let bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &descriptors.bind_layouts.gradient,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniforms.buffer(),
                            offset: uniforms.offset(),
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<GradientUniforms>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, true),
                        ),
                    },
                ],
                label: create_debug_label!("Gradient bindgroup").as_deref(),
            });
        Self {
            bind_group,
            _texture_view: texture_view,
            _uniforms: uniforms,
        }
    }
}

/// AQW build: the live `SharedGradient`s by key. Entries are weak: a gradient lives exactly as
/// long as some shape uses it, as before; a shape made later with the same gradient reuses it.
#[derive(Default)]
pub struct GradientCache {
    // Borrow the temporary ramp on lookup. Only retained keys need a heap
    // allocation, and growing the table moves pointers rather than ramps.
    entries: FnvHashMap<Box<GradientKey>, Weak<SharedGradient>>,
    /// Entry count at which dead entries are next removed.
    next_prune: usize,
}

impl GradientCache {
    pub fn get(&self, key: &GradientKey) -> Option<Arc<SharedGradient>> {
        self.entries.get(key).and_then(Weak::upgrade)
    }

    pub fn insert(&mut self, key: GradientKey, gradient: &Arc<SharedGradient>) {
        // Dead entries keep their key (1 KB each); drop them now and then.
        if self.entries.len() >= self.next_prune.max(1024) {
            self.entries.retain(|_, weak| weak.strong_count() > 0);
            self.next_prune = self.entries.len() * 2;
        }
        self.entries.insert(Box::new(key), Arc::downgrade(gradient));
    }

    /// For the perf log: how many gradients are live.
    pub fn live(&self) -> usize {
        self.entries
            .values()
            .filter(|weak| weak.strong_count() > 0)
            .count()
    }
}

#[derive(Debug, Clone)]
pub struct BitmapBinds {
    pub bind_group: wgpu::BindGroup,
}

impl BitmapBinds {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        texture_view: wgpu::TextureView,
        label: Option<String>,
    ) -> Self {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
            label: label.as_deref(),
        });
        Self { bind_group }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::tessellator::Vertex;

    #[test]
    fn bounds_cover_the_geometry() {
        use ruffle_render::tessellator::{Draw, DrawType, Mesh, Vertex};
        let px = swf::Twips::from_pixels;
        let declared = swf::Rectangle {
            x_min: px(0.0),
            y_min: px(0.0),
            x_max: px(10.0),
            y_max: px(10.0),
        };
        let mesh = |points: &[(f32, f32)]| Mesh {
            draws: vec![Draw {
                draw_type: DrawType::Color,
                vertices: points
                    .iter()
                    .map(|&(x, y)| Vertex {
                        x,
                        y,
                        color: swf::Color::BLACK,
                    })
                    .collect(),
                indices: Vec::new(),
                mask_index_count: 0,
            }],
            gradients: Vec::new(),
        };
        // (Inside: as declared, and nothing drawn changes nothing.)
        assert_eq!(
            super::with_geometry(declared.clone(), &mesh(&[(2.0, 3.0), (9.0, 9.0)])),
            declared
        );
        assert_eq!(super::with_geometry(declared.clone(), &mesh(&[])), declared);
        let larger = super::with_geometry(declared.clone(), &mesh(&[(2.0, -28.5), (9.0, 12.0)]));
        assert!(larger.y_min <= px(-28.5) && larger.y_max >= px(12.0));
        assert!(larger.x_min == declared.x_min && larger.x_max == declared.x_max);
        let undeclared =
            super::with_geometry(swf::Rectangle::default(), &mesh(&[(1.0, 2.0), (3.0, 4.0)]));
        assert!(undeclared.is_valid() && undeclared.x_max >= px(3.0));
    }

    #[test]
    fn ramp_keeps_pixel_order_and_linear_conversion() {
        use swf::{Color, GradientRecord};
        let records = [
            GradientRecord {
                ratio: 9,
                color: Color::from_rgb(0x120109, 41),
            },
            GradientRecord {
                ratio: 57,
                color: Color::from_rgb(0xAFF201, 173),
            },
            GradientRecord {
                ratio: 57,
                color: Color::from_rgb(0x0104FF, 255),
            },
            GradientRecord {
                ratio: 53,
                color: Color::from_rgb(0x000A0B, 0),
            },
            GradientRecord {
                ratio: 212,
                color: Color::from_rgb(0xFEBCCA, 109),
            },
        ];
        for mode in [GradientInterpolation::Rgb, GradientInterpolation::LinearRgb] {
            assert_eq!(ramp_of(&[], mode), [0; GRADIENT_SIZE * 4]);
            for end in 1..=records.len() {
                let stops = &records[..end];
                let ramp = ramp_of(stops, mode);
                // Reference path converts both colors independently at every pixel.
                let mut i = 0;
                for (t, pixel) in ramp.chunks_exact(4).enumerate() {
                    if i + 1 < end && t > stops[i + 1].ratio as usize {
                        i += 1;
                    }
                    let l = stops[i];
                    let r = stops[(i + 1).min(end - 1)];
                    let a = if t <= l.ratio as usize || l.ratio == r.ratio {
                        0.0
                    } else if t > r.ratio as usize {
                        1.0
                    } else {
                        (t as f32 - l.ratio as f32) / (r.ratio as f32 - l.ratio as f32)
                    };
                    let rgb = |v: u8| match mode {
                        GradientInterpolation::Rgb => v as f32,
                        GradientInterpolation::LinearRgb => {
                            srgb_to_linear(v as f32 / 255.0) * 255.0
                        }
                    };
                    let (x, y) = (l.color, r.color);
                    let expected = [
                        lerp(rgb(x.r), rgb(y.r), a) as u8,
                        lerp(rgb(x.g), rgb(y.g), a) as u8,
                        lerp(rgb(x.b), rgb(y.b), a) as u8,
                        lerp(x.a as f32, y.a as f32, a) as u8,
                    ];
                    assert_eq!(pixel, &expected[..], "{mode:?}, stops={end}, pixel={t}");
                }
            }
        }
    }

    #[test]
    fn mixed_draws_keep_vertex_and_index_layout() {
        let limits = wgpu::Limits::default();
        let mut vertices = BufferBuilder::new(&limits, 0);
        let mut indices = BufferBuilder::new(&limits, 0);
        let v = Vertex {
            x: -3.25,
            y: 2.5,
            color: swf::Color::from_rgb(0x112233, 127),
        };
        let solid = LyonDraw {
            draw_type: TessDrawType::Color,
            vertices: vec![v.clone(); 65_536],
            indices: vec![0, 1, 65_535],
            mask_index_count: 3,
        };
        let matrix = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 4.0, 1.0]];
        let gradient = LyonDraw {
            draw_type: TessDrawType::Gradient {
                matrix,
                gradient: 0,
            },
            vertices: vec![v.clone(); 65_537],
            indices: vec![65_536, 1, 0],
            mask_index_count: 0,
        };
        let a = PendingDraw::new_with(solid, &mut vertices, &mut indices, |_| unreachable!())
            .expect("solid");
        let b = PendingDraw::new_with(gradient, &mut vertices, &mut indices, |_| unreachable!())
            .expect("gradient");
        assert_eq!((a.num_indices, a.num_mask_indices), (3, 3));
        assert_eq!((b.num_indices, b.num_mask_indices), (3, 0));
        assert_eq!(a.index_format, wgpu::IndexFormat::Uint16);
        assert_eq!(b.index_format, wgpu::IndexFormat::Uint32);
        assert_eq!(a.indices, 0..6);
        assert_eq!(b.indices, 8..20);
        let mut expected = bytemuck::cast_slice::<_, u8>(&[0u16, 1, 65_535, 0]).to_vec();
        expected.extend_from_slice(bytemuck::cast_slice(&[65_536u32, 1, 0]));
        assert_eq!(indices.bytes(), expected.as_slice());

        let color = PosColorVertex::from(v.clone());
        let uv = PosUvVertex::from_tessellator(v, &matrix);
        // Growing the builder for the second draw must preserve the first draw.
        let color_end = 12 * 65_536;
        let uv_start = color_end + 8; // Next multiple of 20.
        assert_eq!(a.vertices, 0..color_end);
        assert_eq!(b.vertices, uv_start..uv_start + 20 * 65_537);
        let bytes = vertices.bytes();
        assert_eq!(bytes.len() as u64, b.vertices.end);
        assert_eq!(&bytes[..12], bytemuck::bytes_of(&color));
        assert_eq!(&bytes[color_end as usize..uv_start as usize], &[0; 8]);
        assert_eq!(&bytes[bytes.len() - 20..], bytemuck::bytes_of(&uv));
    }

    #[test]
    fn rejected_draw_leaves_no_padding() {
        let mut buffer = BufferBuilder::new(&wgpu::Limits::default(), 0);
        buffer.set_buffer_limit(11);
        buffer.add_strided(&[1u16, 2, 3]).unwrap();
        let result = buffer.add_strided_bytes(std::iter::once(42u32.to_ne_bytes()));
        assert!(result.is_err());
        assert_eq!(buffer.bytes(), bytemuck::cast_slice::<_, u8>(&[1u16, 2, 3]));
    }
}
