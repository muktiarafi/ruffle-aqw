pub mod null;

use crate::bitmap::{Bitmap, BitmapHandle, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle};
use crate::commands::CommandList;
use crate::error::Error;
use crate::filters::Filter;
use crate::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use crate::pixel_bender_support::PixelBenderShaderArgument;
use crate::quality::StageQuality;
use crate::shape_utils::DistilledShape;
use ruffle_wstr::{FromWStr, WStr};
use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use swf::{Color, Rectangle, Twips};

pub struct BitmapCacheEntry {
    pub handle: BitmapHandle,
    pub commands: CommandList,
    pub clear: Color,
    pub filters: Vec<Filter>,
    /// AQW build: the texture is new, with no picture of this object in it yet (see core's
    /// `deferred_shapes`).
    pub fresh: bool,
    /// AQW build: the textures of the cached objects this one is drawn into in this picture
    /// (innermost first; entries are listed before the entries that sample them), so that
    /// when this object can't be drawn whole yet, they are drawn again with it (see core's
    /// `deferred_shapes`). Renderers ignore it.
    pub ancestors: Vec<BitmapHandle>,
}

/// AQW build: how a shape is squashed on screen beyond its scale: the symmetric matrix
/// MᵀM / |det M| (xx, xy, yy) of its transform's linear part M (`[1, 0, 1]` when it's only
/// scaled and rotated), and how much more detail it needs than its scale says (Ruffle's
/// scale over it). With Flash-style edges (see the tessellator's `edge_aa`) the soft edges
/// are made half a pixel wide on screen in every direction from it, and curves are flattened
/// as finely as Ruffle does.
pub type Stretch = [f32; 4];

pub const NO_STRETCH: Stretch = [1.0, 0.0, 1.0, 1.0];

/// AQW build: a shape for `RenderBackend::start_shapes`: its parse, or what gives it.
#[derive(Clone)]
pub enum ShapeJob {
    Parsed(Arc<swf::Shape>),
    /// Read from the movie's data on the thread that tessellates it, when the parse isn't
    /// held any more (see `ruffle_core`'s `shared_shapes::LazyShape`).
    Lazy(Arc<dyn LazyShapeSource>),
}

impl ShapeJob {
    /// The slow-job report only needs the summary. Fetching the outline here
    /// could parse it again on the frame thread after the worker released it.
    pub fn record_count_and_bounds(&self) -> (usize, &Rectangle<Twips>) {
        match self {
            ShapeJob::Parsed(shape) => (shape.shape.len(), &shape.shape_bounds),
            ShapeJob::Lazy(lazy) => lazy.record_count_and_bounds(),
        }
    }

    pub fn shape(&self) -> Arc<swf::Shape> {
        match self {
            ShapeJob::Parsed(shape) => shape.clone(),
            ShapeJob::Lazy(lazy) => lazy.shape(),
        }
    }
}

/// AQW build: a shape whose parse is made when asked for (see `ShapeJob`).
pub trait LazyShapeSource: Send + Sync {
    /// The parse (made now if it isn't held).
    fn shape(&self) -> Arc<swf::Shape>;
    /// Metadata available without decoding the outline.
    fn record_count_and_bounds(&self) -> (usize, &Rectangle<Twips>);
    /// The ids of the bitmaps its fills and lines use (what a tessellation asks the sizes of).
    fn bitmap_ids(&self) -> &[swf::CharacterId];
}

/// AQW build: the ids of the bitmaps a shape's fills and lines use, each once.
pub fn shape_bitmap_ids(shape: &swf::Shape) -> Vec<swf::CharacterId> {
    let mut ids = Vec::new();
    let mut add = |styles: &swf::ShapeStyles| {
        let fills = styles.fill_styles.iter();
        let lines = styles.line_styles.iter().map(|line| line.fill_style());
        for fill in fills.chain(lines) {
            if let swf::FillStyle::Bitmap { id, .. } = fill
                && !ids.contains(id)
            {
                ids.push(*id);
            }
        }
    };
    add(&shape.styles);
    for record in &shape.shape {
        if let swf::ShapeRecord::StyleChange(change) = record
            && let Some(styles) = &change.new_styles
        {
            add(styles);
        }
    }
    ids
}

pub trait RenderBackend: Any {
    fn viewport_dimensions(&self) -> ViewportDimensions;
    // Do not call this method directly - use `player.set_viewport_dimensions`,
    // which will ensure that the stage is properly updated as well.
    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions);
    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle;

    fn register_shape_with_scale(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        _scale: f32,
    ) -> ShapeHandle {
        // Default implementation ignores scale
        self.register_shape(shape, bitmap_source)
    }

    /// AQW build: `register_shape_with_scale` for a shape drawn squashed (see `Stretch`).
    fn register_shape_stretched(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
        _stretch: Stretch,
    ) -> ShapeHandle {
        self.register_shape_with_scale(shape, bitmap_source, scale)
    }

    /// AQW build: how long this backend has waited (not worked) inside its calls so far, in
    /// microseconds: with the wgpu backend's present thread, for the last frame's submit
    /// before a shape upload (up to a refresh). Taking its change off a timed registration
    /// leaves the work alone (see core's `MorphShapeShared`).
    fn waited_micros(&self) -> u64 {
        0
    }

    /// AQW build: registers several shapes at once, in order (backends may tessellate them in
    /// parallel). Same results as calling `register_shape` for each.
    fn register_shapes(
        &mut self,
        shapes: &[&swf::Shape],
        bitmap_source: &dyn BitmapSource,
    ) -> Vec<ShapeHandle> {
        shapes
            .iter()
            .map(|shape| self.register_shape((*shape).into(), bitmap_source))
            .collect()
    }

    /// AQW build: registers several shapes, each at its own scale and stretch and with its
    /// own bitmap source, in order (backends may tessellate them in parallel). Same results as
    /// calling `register_shape_stretched` for each.
    fn register_shapes_with_scales(
        &mut self,
        jobs: &[(&swf::Shape, f32, Stretch, &dyn BitmapSource)],
    ) -> Vec<ShapeHandle> {
        jobs.iter()
            .map(|(shape, scale, stretch, source)| {
                self.register_shape_stretched((*shape).into(), *source, *scale, *stretch)
            })
            .collect()
    }

    /// AQW build: starts tessellating shapes (each `(ticket, shape, scale, stretch, bitmap
    /// source)`) in the background; their results come back from `collect_shapes` by ticket,
    /// to be uploaded with `upload_tessellated`. A backend without background tessellation
    /// does them now and returns them here.
    fn start_shapes(
        &mut self,
        jobs: Vec<(u64, ShapeJob, f32, Stretch, &dyn BitmapSource)>,
    ) -> Vec<(u64, TessellatedShape)> {
        jobs.into_iter()
            .map(|(ticket, shape, scale, stretch, source)| {
                let shape = shape.shape();
                let handle =
                    self.register_shape_stretched((&*shape).into(), source, scale, stretch);
                let data = Box::new(handle);
                (
                    ticket,
                    TessellatedShape {
                        data,
                        micros: 0,
                        vertices: 0,
                        indices: 0,
                    },
                )
            })
            .collect()
    }

    /// AQW build: `start_shapes` for one shape the picture being put together can't do without:
    /// it begins now, and `collect_shapes` does what hasn't begun by then itself. `Some`: it
    /// was done at once (a backend without background tessellation).
    fn start_needed_shape(
        &mut self,
        ticket: u64,
        shape: ShapeJob,
        scale: f32,
        stretch: Stretch,
        bitmap_source: &dyn BitmapSource,
    ) -> Option<TessellatedShape> {
        self.start_shapes(vec![(ticket, shape, scale, stretch, bitmap_source)])
            .pop()
            .map(|(_, shape)| shape)
    }

    /// AQW build: the background tessellations finished so far (see `start_shapes`), waiting
    /// for those in `wait_for` until `deadline` (`None`: until they're done), and in any case
    /// until every ticket in `needed` is done. Others still running aren't waited for.
    fn collect_shapes(
        &mut self,
        _deadline: Option<std::time::Instant>,
        _wait_for: &[u64],
        _needed: &[u64],
    ) -> Vec<(u64, TessellatedShape)> {
        Vec::new()
    }

    /// AQW build: uploads a tessellation from `start_shapes`/`collect_shapes`.
    fn upload_tessellated(
        &mut self,
        shape: TessellatedShape,
        _bitmap_source: &dyn BitmapSource,
    ) -> Option<ShapeHandle> {
        shape
            .data
            .downcast::<ShapeHandle>()
            .ok()
            .map(|handle| *handle)
    }

    /// AQW build: whether draws into bitmaps may be held back: it calls `held::let_go` first in
    /// everything that reads or writes a texture that exists.
    fn holds_draws(&self) -> bool {
        false
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>>;

    /// Applies the given filter with a `BitmapHandle` source onto a destination `BitmapHandle`.
    /// The `destination_rect` must be calculated by the caller and is assumed to be correct.
    /// Both `source_rect` and `destination_rect` must be valid (`BoundingBox::valid`).
    /// `source` may equal `destination`, in which case a temporary buffer is used internally.
    ///
    /// Returns None if the backend does not support this filter.
    fn apply_filter(
        &mut self,
        _source: BitmapHandle,
        _source_point: (u32, u32),
        _source_size: (u32, u32),
        _destination: BitmapHandle,
        _dest_point: (i32, i32),
        _filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        None
    }

    fn is_filter_supported(&self, _filter: &Filter) -> bool {
        false
    }

    fn is_offscreen_supported(&self) -> bool {
        false
    }

    fn submit_frame(
        &mut self,
        clear: swf::Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    );

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error>;

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error>;
    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        region: PixelRegion,
    ) -> Result<(), Error>;

    fn create_context3d(&mut self, profile: Context3DProfile) -> Result<Box<dyn Context3D>, Error>;

    fn debug_info(&self) -> Cow<'static, str>;
    /// An internal name that is used to identify the render-backend.
    fn name(&self) -> &'static str;

    fn set_quality(&mut self, quality: StageQuality);

    fn compile_pixelbender_shader(
        &mut self,
        shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error>;

    fn run_pixelbender_shader(
        &mut self,
        handle: PixelBenderShaderHandle,
        arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error>;

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error>;
}

pub enum PixelBenderTarget {
    // The shader will write to the provided bitmap texture,
    // producing a `PixelBenderOutput::Bitmap` with the corresponding
    // `SyncHandle`
    Bitmap(BitmapHandle),
    // The shader will write to a temporary texture, which will then
    // be immediately read back as bytes (in `PixelBenderOutput::Bytes`)
    Bytes { width: u32, height: u32 },
}

pub enum PixelBenderOutput {
    Bitmap(Box<dyn SyncHandle>),
    Bytes(Vec<u8>),
}

pub trait IndexBuffer: Any {}
pub trait VertexBuffer: Any {}

pub trait ShaderModule: Any {}

pub trait Texture: Any + Debug {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
}

pub trait RawTexture: Any + Debug {
    fn equals(&self, other: &dyn RawTexture) -> bool;
}

#[cfg(feature = "wgpu")]
impl RawTexture for wgpu::Texture {
    fn equals(&self, other: &dyn RawTexture) -> bool {
        if let Some(other_texture) = (other as &dyn Any).downcast_ref::<wgpu::Texture>() {
            std::ptr::eq(self, other_texture)
        } else {
            false
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Context3DTextureFormat {
    Bgra,
    BgraPacked,
    BgrPacked,
    Compressed,
    CompressedAlpha,
    RgbaHalfFloat,
}

impl FromWStr for Context3DTextureFormat {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"bgra" {
            Ok(Context3DTextureFormat::Bgra)
        } else if s == b"bgraPacked4444" {
            Ok(Context3DTextureFormat::BgraPacked)
        } else if s == b"bgrPacked565" {
            Ok(Context3DTextureFormat::BgrPacked)
        } else if s == b"compressed" {
            Ok(Context3DTextureFormat::Compressed)
        } else if s == b"compressedAlpha" {
            Ok(Context3DTextureFormat::CompressedAlpha)
        } else if s == b"rgbaHalfFloat" {
            Ok(Context3DTextureFormat::RgbaHalfFloat)
        } else {
            Err(())
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Context3DBlendFactor {
    DestinationAlpha,
    DestinationColor,
    One,
    OneMinusDestinationAlpha,
    OneMinusDestinationColor,
    OneMinusSourceAlpha,
    OneMinusSourceColor,
    SourceAlpha,
    SourceColor,
    Zero,
}

impl FromWStr for Context3DBlendFactor {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"destinationAlpha" {
            Ok(Context3DBlendFactor::DestinationAlpha)
        } else if s == b"destinationColor" {
            Ok(Context3DBlendFactor::DestinationColor)
        } else if s == b"one" {
            Ok(Context3DBlendFactor::One)
        } else if s == b"oneMinusDestinationAlpha" {
            Ok(Context3DBlendFactor::OneMinusDestinationAlpha)
        } else if s == b"oneMinusDestinationColor" {
            Ok(Context3DBlendFactor::OneMinusDestinationColor)
        } else if s == b"oneMinusSourceAlpha" {
            Ok(Context3DBlendFactor::OneMinusSourceAlpha)
        } else if s == b"oneMinusSourceColor" {
            Ok(Context3DBlendFactor::OneMinusSourceColor)
        } else if s == b"sourceAlpha" {
            Ok(Context3DBlendFactor::SourceAlpha)
        } else if s == b"sourceColor" {
            Ok(Context3DBlendFactor::SourceColor)
        } else if s == b"zero" {
            Ok(Context3DBlendFactor::Zero)
        } else {
            Err(())
        }
    }
}

pub enum BufferUsage {
    DynamicDraw,
    StaticDraw,
}

pub enum ProgramType {
    Vertex,
    Fragment,
}

impl FromWStr for ProgramType {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"vertex" {
            Ok(ProgramType::Vertex)
        } else if s == b"fragment" {
            Ok(ProgramType::Fragment)
        } else {
            Err(())
        }
    }
}

pub trait Context3D: Any {
    fn profile(&self) -> Context3DProfile;
    // The BitmapHandle for the texture we're rendering to
    fn bitmap_handle(&self) -> BitmapHandle;
    // The BitmapHandle for the current back buffer texture, or `None` if the back
    // buffer hasn't been configured yet. Unlike `bitmap_handle` (which is the front
    // buffer, shown after `present`), this holds the content rendered since the
    // last `present`.
    fn back_buffer_handle(&self) -> Option<BitmapHandle>;
    // The (width, height) of the back buffer, or `None` before it is configured.
    fn back_buffer_size(&self) -> Option<(u32, u32)>;
    // Whether every buffer has been cleared since the last `present` (or since
    // the context was created). Flash requires a clear each frame before
    // drawing, so `Context3D.drawToBitmapData` throws Error #3692 when false.
    fn buffers_cleared(&self) -> bool;
    // Whether or not we should actually render the texture
    // as part of stage rendering
    fn should_render(&self) -> bool;

    // Get a 'disposed' handle - this is what we store in all IndexBuffer3D
    // objects after dispose() has been called.
    fn disposed_index_buffer_handle(&self) -> Rc<dyn IndexBuffer>;

    // Get a 'disposed' handle - this is what we store in all VertexBuffer3D
    // objects after dispose() has been called.
    fn disposed_vertex_buffer_handle(&self) -> Rc<dyn VertexBuffer>;

    fn create_index_buffer(&mut self, usage: BufferUsage, num_indices: u32)
    -> Box<dyn IndexBuffer>;
    fn create_vertex_buffer(
        &mut self,
        usage: BufferUsage,
        num_vertices: u32,
        data_32_per_vertex: u8,
    ) -> Rc<dyn VertexBuffer>;

    fn create_texture(
        &mut self,
        width: u32,
        height: u32,
        format: Context3DTextureFormat,
        optimize_for_render_to_texture: bool,
        streaming_levels: u32,
    ) -> Result<Rc<dyn Texture>, Error>;
    fn create_cube_texture(
        &mut self,
        size: u32,
        format: Context3DTextureFormat,
        optimize_for_render_to_texture: bool,
        streaming_levels: u32,
    ) -> Result<Rc<dyn Texture>, Error>;

    fn upload_shaders(
        &mut self,
        module: &RefCell<Option<Rc<dyn ShaderModule>>>,
        vertex_shader_agal: Vec<u8>,
        fragment_shader_agal: Vec<u8>,
    ) -> Result<(), naga_agal::AgalError>;

    fn process_command(&mut self, command: Context3DCommand<'_>);

    fn present(&mut self);
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DVertexBufferFormat {
    Float1,
    Float2,
    Float3,
    Float4,
    Bytes4,
}

impl FromWStr for Context3DVertexBufferFormat {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"float1" {
            Ok(Context3DVertexBufferFormat::Float1)
        } else if s == b"float2" {
            Ok(Context3DVertexBufferFormat::Float2)
        } else if s == b"float3" {
            Ok(Context3DVertexBufferFormat::Float3)
        } else if s == b"float4" {
            Ok(Context3DVertexBufferFormat::Float4)
        } else if s == b"bytes4" {
            Ok(Context3DVertexBufferFormat::Bytes4)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DTriangleFace {
    None,
    Back,
    Front,
    FrontAndBack,
}

impl FromWStr for Context3DTriangleFace {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"none" {
            Ok(Context3DTriangleFace::None)
        } else if s == b"back" {
            Ok(Context3DTriangleFace::Back)
        } else if s == b"front" {
            Ok(Context3DTriangleFace::Front)
        } else if s == b"frontAndBack" {
            Ok(Context3DTriangleFace::FrontAndBack)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DProfile {
    Baseline,
    BaselineConstrained,
    BaselineExtended,
    Standard,
    StandardConstrained,
    StandardExtended,
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DCompareMode {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl FromWStr for Context3DCompareMode {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"never" {
            Ok(Context3DCompareMode::Never)
        } else if s == b"less" {
            Ok(Context3DCompareMode::Less)
        } else if s == b"equal" {
            Ok(Context3DCompareMode::Equal)
        } else if s == b"lessEqual" {
            Ok(Context3DCompareMode::LessEqual)
        } else if s == b"greater" {
            Ok(Context3DCompareMode::Greater)
        } else if s == b"notEqual" {
            Ok(Context3DCompareMode::NotEqual)
        } else if s == b"greaterEqual" {
            Ok(Context3DCompareMode::GreaterEqual)
        } else if s == b"always" {
            Ok(Context3DCompareMode::Always)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DStencilAction {
    DecrementSaturate,
    DecrementWrap,
    IncrementSaturate,
    IncrementWrap,
    Invert,
    Keep,
    Set,
    Zero,
}

impl FromWStr for Context3DStencilAction {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"decrementSaturate" {
            Ok(Context3DStencilAction::DecrementSaturate)
        } else if s == b"decrementWrap" {
            Ok(Context3DStencilAction::DecrementWrap)
        } else if s == b"incrementSaturate" {
            Ok(Context3DStencilAction::IncrementSaturate)
        } else if s == b"incrementWrap" {
            Ok(Context3DStencilAction::IncrementWrap)
        } else if s == b"invert" {
            Ok(Context3DStencilAction::Invert)
        } else if s == b"keep" {
            Ok(Context3DStencilAction::Keep)
        } else if s == b"set" {
            Ok(Context3DStencilAction::Set)
        } else if s == b"zero" {
            Ok(Context3DStencilAction::Zero)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DWrapMode {
    Clamp,
    ClampURepeatV,
    Repeat,
    RepeatUClampV,
}

impl FromWStr for Context3DWrapMode {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"clamp" {
            Ok(Context3DWrapMode::Clamp)
        } else if s == b"clamp_u_repeat_v" {
            Ok(Context3DWrapMode::ClampURepeatV)
        } else if s == b"repeat" {
            Ok(Context3DWrapMode::Repeat)
        } else if s == b"repeat_u_clamp_v" {
            Ok(Context3DWrapMode::RepeatUClampV)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DTextureFilter {
    Anisotropic16X,
    Anisotropic2X,
    Anisotropic4X,
    Anisotropic8X,
    Linear,
    Nearest,
}

impl FromWStr for Context3DTextureFilter {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"anisotropic16x" {
            Ok(Context3DTextureFilter::Anisotropic16X)
        } else if s == b"anisotropic2x" {
            Ok(Context3DTextureFilter::Anisotropic2X)
        } else if s == b"anisotropic4x" {
            Ok(Context3DTextureFilter::Anisotropic4X)
        } else if s == b"anisotropic8x" {
            Ok(Context3DTextureFilter::Anisotropic8X)
        } else if s == b"linear" {
            Ok(Context3DTextureFilter::Linear)
        } else if s == b"nearest" {
            Ok(Context3DTextureFilter::Nearest)
        } else {
            Err(())
        }
    }
}
pub enum Context3DCommand<'a> {
    Clear {
        red: f64,
        green: f64,
        blue: f64,
        alpha: f64,
        depth: f64,
        stencil: u32,
        mask: u32,
    },
    ConfigureBackBuffer {
        width: u32,
        height: u32,
        anti_alias: u32,
        depth_and_stencil: bool,
        wants_best_resolution: bool,
        wants_best_resolution_on_browser_zoom: bool,
    },
    SetRenderToTexture {
        texture: Rc<dyn Texture>,
        enable_depth_and_stencil: bool,
        anti_alias: u32,
        surface_selector: u32,
    },
    SetRenderToBackBuffer,

    UploadToIndexBuffer {
        buffer: &'a mut dyn IndexBuffer,
        start_offset: usize,
        data: &'a [u8],
    },

    UploadToVertexBuffer {
        buffer: Rc<dyn VertexBuffer>,
        start_vertex: usize,
        data32_per_vertex: u8,
        data: &'a [u8],
    },

    DrawTriangles {
        index_buffer: &'a dyn IndexBuffer,
        first_index: usize,
        num_triangles: isize,
    },

    SetVertexBufferAt {
        index: u32,
        buffer: Option<(Rc<dyn VertexBuffer>, Context3DVertexBufferFormat)>,
        buffer_offset: u32,
    },

    SetShaders {
        module: Option<Rc<dyn ShaderModule>>,
    },
    SetProgramConstants {
        program_type: ProgramType,
        first_register: u32,
        matrix_raw_data_column_major: &'a [[u8; 4]],
    },
    SetCulling {
        face: Context3DTriangleFace,
    },
    CopyBitmapToTexture {
        source: &'a [u8],
        source_width: u32,
        source_height: u32,
        dest: Rc<dyn Texture>,
        layer: u32,
    },
    SetTextureAt {
        sampler: u32,
        texture: Option<Rc<dyn Texture>>,
        cube: bool,
    },
    SetColorMask {
        red: bool,
        green: bool,
        blue: bool,
        alpha: bool,
    },
    SetDepthTest {
        depth_mask: bool,
        pass_compare_mode: Context3DCompareMode,
    },
    SetBlendFactors {
        source_factor: Context3DBlendFactor,
        destination_factor: Context3DBlendFactor,
    },
    SetSamplerStateAt {
        sampler: u32,
        wrap: Context3DWrapMode,
        filter: Context3DTextureFilter,
    },
    SetScissorRectangle {
        rect: Option<Rectangle<Twips>>,
    },
    SetStencilActions {
        triangle_face: Context3DTriangleFace,
        compare_mode: Context3DCompareMode,
        on_both_pass: Context3DStencilAction,
        on_depth_fail: Context3DStencilAction,
        on_depth_pass_stencil_fail: Context3DStencilAction,
    },
    SetStencilReferenceValue {
        reference_value: u32,
        read_mask: u32,
        write_mask: u32,
    },
}

#[derive(Clone, Debug)]
pub struct ShapeHandle(pub Arc<dyn ShapeHandleImpl>);

/// AQW build: a shape tessellated in the background, not uploaded yet (see
/// `RenderBackend::start_shapes`); what's inside is up to the backend. With how long it took
/// and its vertex and index counts, for the log.
pub struct TessellatedShape {
    pub data: Box<dyn Any>,
    pub micros: u64,
    pub vertices: usize,
    pub indices: usize,
}

pub trait ShapeHandleImpl: Any + Debug {}

#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ViewportDimensions {
    /// The dimensions of the stage's containing viewport.
    pub width: u32,
    pub height: u32,

    /// The scale factor of the containing viewport from standard-size pixels
    /// to device-scale pixels.
    pub scale_factor: f64,
}
