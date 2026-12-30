//! Turu: records what the renderer is asked to draw, so the same pictures can be drawn again
//! without the game: by this renderer on another device (Turu's `tools/framereplay`), or by
//! another renderer to compare with it.
//!
//! `RUFFLE_RECORD_FRAMES=<folder>` turns it on from the start (each shape then keeps a copy of its
//! triangles). A file called `record` in that folder starts a recording: it says `<name> <frames>`,
//! and the pictures end up in `<name>.aqwframes`.
//!
//! A recording is a run of pictures, not a single one: this renderer keeps much from picture to
//! picture (`surface::still`, `layer_cache`), so one picture drawn over and over says nothing about
//! what the game costs. Shapes and textures are written before the first picture that needs them,
//! and their end is written too. A texture that something else than a picture changed
//! (`BitmapData`, `render_offscreen`, a filter on request) is written again with its new contents:
//! that work is left out of a replay.
//!
//! Recordings hold what was on screen, players' names included: don't publish them.
//!
//! The format, little-endian: `MAGIC`, then chunks of a kind (`u8`), a length (`u32`) and as many
//! bytes. `Chunk` says what each holds.

use crate::backend::WgpuRenderBackend;
use crate::mesh::as_mesh;
use crate::perf_counters;
use crate::target::RenderTarget;
use crate::utils::{BufferDimensions, capture_image};
use crate::{Descriptors, as_texture};
use ruffle_render::backend::{BitmapCacheEntry, RenderBackend, ShapeHandle, ShapeHandleImpl};
use ruffle_render::bitmap::{
    Bitmap as Pixels, BitmapFormat, BitmapHandle, BitmapHandleImpl, BitmapSize, BitmapSource,
    PixelRegion, PixelSnapping,
};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use ruffle_render::perspective_projection::PerspectiveProjection;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::GradientType;
use ruffle_render::tessellator::{Bitmap, Draw, DrawType, Gradient, Mesh, Vertex};
use ruffle_render::transform::Transform;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;
use swf::{Color, ColorTransform, Fixed8, Rectangle, Twips};

const MAGIC: &[u8; 8] = b"AQWFRM01";
/// The file in the recording folder that starts a recording.
const TRIGGER: &str = "record";
/// How much texture data is read back from the GPU at a time.
const READ_BACK_BYTES: u64 = 64 << 20;

/// Where recordings go, if recording is on.
fn folder() -> Option<&'static Path> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("RUFFLE_RECORD_FRAMES").map(PathBuf::from))
        .as_deref()
}

/// What the texture the game is drawn into needs besides its own uses, for a recording to keep how
/// its first and last pictures looked. Without it they are left out.
pub fn picture_usage() -> wgpu::TextureUsages {
    match folder() {
        Some(_) => wgpu::TextureUsages::COPY_SRC,
        None => wgpu::TextureUsages::empty(),
    }
}

pub type Result<T> = std::result::Result<T, String>;

/// One part of a recording.
pub enum Chunk {
    /// The first chunk: the size of the picture and how it is drawn.
    Stage(Stage),
    /// A shape's triangles, under an id never used before.
    Shape(u64, RecordedShape),
    /// A texture's size and contents (premultiplied RGBA), under a new id or one whose contents
    /// changed. Without contents, a picture's cached object is about to be drawn into it.
    Texture {
        id: u64,
        width: u32,
        height: u32,
        pixels: Option<Vec<u8>>,
    },
    /// The game let go of these.
    FreeShape(u64),
    FreeTexture(u64),
    /// What to draw.
    Picture(Picture),
    /// The picture just drawn as it looked (RGBA, `Stage`'s size), after the first and last ones.
    Drawn(Vec<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    pub width: u32,
    pub height: u32,
    pub quality: StageQuality,
    /// Flash-style soft edges, made of triangles, instead of MSAA (`tessellator::flash_aa_switch`).
    pub soft_edges: bool,
}

impl Stage {
    pub fn new(width: u32, height: u32, quality: StageQuality) -> Self {
        Self {
            width,
            height,
            quality,
            soft_edges: ruffle_render::tessellator::flash_aa_switch(),
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct RecordedShape {
    /// The bounds the file declares.
    pub bounds: Rectangle<Twips>,
    pub mesh: RecordedMesh,
    /// The texture of each bitmap fill, in the order of the draws that use them (a draw's
    /// `bitmap_id` is an index into it); `None` where the game had none, and nothing is drawn.
    pub textures: Vec<Option<u64>>,
}

/// A `tessellator::Mesh` (which can't be compared or printed).
pub struct RecordedMesh(pub Mesh);

impl std::fmt::Debug for RecordedMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordedMesh({} draws)", self.0.draws.len())
    }
}

impl PartialEq for RecordedMesh {
    fn eq(&self, other: &Self) -> bool {
        let bytes = |mesh: &Mesh| {
            let mut out = Vec::new();
            mesh.put(&mut out);
            out
        };
        bytes(&self.0) == bytes(&other.0)
    }
}

pub struct Picture {
    /// Since the recording began.
    pub micros: u64,
    pub clear: Color,
    pub entries: Vec<PictureEntry>,
    pub commands: Vec<PictureCommand>,
}

/// A `BitmapCacheEntry`.
pub struct PictureEntry {
    pub texture: u64,
    pub fresh: bool,
    pub clear: Color,
    pub filters: Vec<Filter>,
    pub commands: Vec<PictureCommand>,
}

/// A `Command`, with ids for its shapes and textures.
pub enum PictureCommand {
    Bitmap {
        texture: u64,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    },
    Shape(u64, Transform),
    AlphaMask(Vec<PictureCommand>, Vec<PictureCommand>),
    Rect(Color, Matrix),
    Line(Color, Matrix),
    LineRect(Color, Matrix),
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    Blend(Vec<PictureCommand>, swf::BlendMode),
}

/// A shape's triangles as the tessellator made them, kept while recording is on.
#[derive(Debug)]
pub struct KeptShape {
    /// The bounds and mesh, as written.
    bytes: Vec<u8>,
    textures: Vec<Option<BitmapHandle>>,
}

impl KeptShape {
    /// Copies a mesh about to be uploaded, or `None` when recording is off.
    pub fn new(bounds: &Rectangle<Twips>, mesh: &Mesh) -> Option<Self> {
        folder()?;
        Some(Self::copy(bounds, mesh))
    }

    fn copy(bounds: &Rectangle<Twips>, mesh: &Mesh) -> Self {
        let mut bytes = Vec::new();
        bounds.put(&mut bytes);
        mesh.put(&mut bytes);
        Self {
            bytes,
            textures: Vec::new(),
        }
    }

    /// The next bitmap fill's texture (called for each, in order).
    pub fn add_texture(&mut self, texture: Option<BitmapHandle>) {
        self.textures.push(texture);
    }
}

/// Where the frontends log what ruffle-aqw measures.
const LOG: &str = "ruffle_aqw_perf";

/// Watches for the file that starts a recording, and writes the recording.
pub struct Recorder {
    folder: PathBuf,
    running: Option<Running>,
}

struct Running {
    file: BufWriter<File>,
    path: PathBuf,
    stage: Stage,
    frames: u32,
    left: u32,
    start: Instant,
    /// The passes and draws counted when it started.
    drawn_before: (u64, u64),
    shapes: HashMap<u64, Weak<dyn ShapeHandleImpl>>,
    /// With the version (`Texture::stamp`) whose contents a replay has at this point.
    textures: HashMap<u64, (Weak<dyn BitmapHandleImpl>, u64)>,
}

impl Recorder {
    /// `None` when recording is off.
    pub fn new() -> Option<Self> {
        let folder = folder()?.to_owned();
        tracing::info!(target: LOG, "Recording pictures into {} on request", folder.display());
        Some(Self {
            folder,
            running: None,
        })
    }

    pub fn running(&self) -> bool {
        self.running.is_some()
    }

    /// Starts a recording if one is asked for.
    pub fn check(&mut self, stage: Stage) {
        let trigger = self.folder.join(TRIGGER);
        if self.running.is_some() {
            return;
        }
        let Ok(text) = std::fs::read_to_string(&trigger) else {
            return;
        };
        let _ = std::fs::remove_file(&trigger);
        let mut words = text.split_whitespace();
        let (name, frames) = (words.next(), words.next().and_then(|n| n.parse().ok()));
        let (Some(name), Some(frames @ 1..)) = (name, frames) else {
            tracing::warn!(target: LOG, "Recording: expected `<name> <frames>`, not {text:?}");
            return;
        };
        match Running::start(&self.folder.join(name), stage, frames) {
            Ok(running) => {
                tracing::info!(target: LOG, "Recording {frames} pictures as {name}");
                self.running = Some(running);
            }
            Err(e) => tracing::warn!(target: LOG, "Recording {name}: {e}"),
        }
    }

    /// Before a picture is drawn: writes it, after what it needs. `flush` makes the GPU do what it
    /// was already asked to, so textures can be read back.
    pub fn before(
        &mut self,
        descriptors: &Descriptors,
        stage: Stage,
        clear: Color,
        commands: &CommandList,
        entries: &[BitmapCacheEntry],
        flush: impl FnMut(),
    ) {
        if let Some(running) = &mut self.running
            && let Err(e) =
                running.write_picture(descriptors, stage, clear, commands, entries, flush)
        {
            tracing::warn!(target: LOG, "Recording stopped: {e}");
            self.running = None;
        }
    }

    /// Whether the picture being drawn is one whose looks are kept.
    pub fn wants_drawn(&self) -> bool {
        let running = self.running.as_ref();
        running.is_some_and(|r| r.left == 1 || r.left == r.frames)
    }

    /// After it was submitted. `drawn`: the texture it was drawn into, for the first and last.
    pub fn after(&mut self, descriptors: &Descriptors, drawn: Option<&wgpu::Texture>) {
        let Some(running) = &mut self.running else {
            return;
        };
        match running.finish_picture(descriptors, drawn) {
            Ok(()) if running.left > 0 => {}
            Ok(()) => {
                let running = self.running.take().expect("it is running");
                let (passes, draws) = running.drawn_before;
                match running.finish() {
                    // A replay should need as many (less what drew into textures between pictures,
                    // which a recording keeps as contents).
                    Ok(path) => tracing::info!(
                        target: LOG,
                        "Recorded {}: {} passes, {} draws",
                        path.display(),
                        perf_counters::total_passes() - passes,
                        perf_counters::total_draws() - draws
                    ),
                    Err(e) => tracing::warn!(target: LOG, "Recording: {e}"),
                }
            }
            Err(e) => {
                tracing::warn!(target: LOG, "Recording stopped: {e}");
                self.running = None;
            }
        }
    }
}

impl Running {
    fn start(path: &Path, stage: Stage, frames: u32) -> Result<Self> {
        let path = path.with_extension("aqwframes");
        // Under another name until it is whole.
        let file = File::create(path.with_extension("part")).map_err(|e| e.to_string())?;
        let mut running = Self {
            file: BufWriter::with_capacity(1 << 20, file),
            path,
            stage,
            frames,
            left: frames,
            start: Instant::now(),
            drawn_before: (perf_counters::total_passes(), perf_counters::total_draws()),
            shapes: HashMap::new(),
            textures: HashMap::new(),
        };
        running.file.write_all(MAGIC).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        stage.width.put(&mut out);
        stage.height.put(&mut out);
        (stage.quality as u8).put(&mut out);
        stage.soft_edges.put(&mut out);
        running.write(kind::STAGE, &out)?;
        Ok(running)
    }

    fn write(&mut self, kind: u8, bytes: &[u8]) -> Result<()> {
        let len = u32::try_from(bytes.len()).map_err(|_| "a part is over 4 GB")?;
        self.file
            .write_all(&[kind])
            .and_then(|()| self.file.write_all(&len.to_le_bytes()))
            .and_then(|()| self.file.write_all(bytes))
            .map_err(|e| e.to_string())
    }

    fn write_picture(
        &mut self,
        descriptors: &Descriptors,
        stage: Stage,
        clear: Color,
        commands: &CommandList,
        entries: &[BitmapCacheEntry],
        flush: impl FnMut(),
    ) -> Result<()> {
        if stage != self.stage {
            return Err("the window's size or the quality changed".into());
        }
        self.write_freed()?;

        // What the picture needs, in the order it is drawn.
        let mut needs = Needs::default();
        for entry in entries {
            needs.list(&entry.commands);
            needs.draws_into(&entry.handle);
        }
        needs.list(commands);
        self.write_textures(descriptors, &needs, flush)?;
        for shape in &needs.shapes {
            let mesh = as_mesh(shape);
            if self.shapes.contains_key(&mesh.id) {
                continue;
            }
            self.shapes.insert(mesh.id, Arc::downgrade(&shape.0));
            let mut out = Vec::new();
            mesh.id.put(&mut out);
            match &mesh.kept {
                Some(kept) => {
                    out.extend_from_slice(&kept.bytes);
                    let id = |t: &Option<BitmapHandle>| t.as_ref().map(|t| as_texture(t).id);
                    put_all(&mut out, kept.textures.iter().map(id));
                }
                None => return Err("a shape has no copy (the GPU ran out of memory)".into()),
            }
            self.write(kind::SHAPE, &out)?;
        }

        let mut out = Vec::new();
        (self.start.elapsed().as_micros() as u64).put(&mut out);
        clear.put(&mut out);
        (entries.len() as u32).put(&mut out);
        for entry in entries {
            as_texture(&entry.handle).id.put(&mut out);
            entry.fresh.put(&mut out);
            entry.clear.put(&mut out);
            (entry.filters.len() as u32).put(&mut out);
            for filter in &entry.filters {
                put_filter(filter, &mut out)?;
            }
            put_commands(&entry.commands, &mut out)?;
        }
        put_commands(commands, &mut out)?;
        self.write(kind::PICTURE, &out)
    }

    fn write_freed(&mut self) -> Result<()> {
        let mut freed = Vec::new();
        self.shapes.retain(|id, shape| {
            let live = shape.strong_count() > 0;
            if !live {
                freed.push((kind::FREE_SHAPE, *id));
            }
            live
        });
        self.textures.retain(|id, (texture, _)| {
            let live = texture.strong_count() > 0;
            if !live {
                freed.push((kind::FREE_TEXTURE, *id));
            }
            live
        });
        for (kind, id) in freed {
            self.write(kind, &id.to_le_bytes())?;
        }
        Ok(())
    }

    /// Writes the textures a replay doesn't have, or not with these contents.
    fn write_textures(
        &mut self,
        descriptors: &Descriptors,
        needs: &Needs,
        mut flush: impl FnMut(),
    ) -> Result<()> {
        let mut read = Vec::new();
        for (handle, contents) in &needs.textures {
            let texture = as_texture(handle);
            let (id, version) = texture.stamp();
            let known = self.textures.get(&id).map(|(_, version)| *version);
            // One only drawn into has no contents a replay needs.
            if known == Some(version) || (known.is_some() && !contents) {
                continue;
            }
            let entry = (Arc::downgrade(&handle.0), version);
            self.textures.insert(id, entry);
            if *contents {
                read.push(handle);
            } else {
                let size = texture.texture.size();
                self.write(kind::TEXTURE, &texture_header(id, size, false))?;
            }
        }
        if read.is_empty() {
            return Ok(());
        }
        flush();
        let bytes = |handle: &BitmapHandle| dimensions(&as_texture(handle).texture).size();
        let mut read = &read[..];
        while !read.is_empty() {
            let mut total = 0;
            let fits = read.iter().take_while(|handle| {
                total += bytes(handle);
                total <= READ_BACK_BYTES
            });
            let (now, later) = read.split_at(fits.count().max(1));
            read = later;
            let textures: Vec<_> = now.iter().map(|h| &as_texture(h).texture).collect();
            for (handle, pixels) in now.iter().zip(read_back(descriptors, &textures)?) {
                let texture = as_texture(handle);
                let mut out = texture_header(texture.id, texture.texture.size(), true);
                out.extend_from_slice(&pixels);
                self.write(kind::TEXTURE, &out)?;
            }
        }
        Ok(())
    }

    fn finish_picture(
        &mut self,
        descriptors: &Descriptors,
        drawn: Option<&wgpu::Texture>,
    ) -> Result<()> {
        // What this picture drew into them, a replay draws too.
        for (handle, version) in self.textures.values_mut() {
            if let Some(handle) = handle.upgrade() {
                *version = as_texture(&BitmapHandle(handle)).stamp().1;
            }
        }
        let readable = |t: &&wgpu::Texture| t.usage().contains(wgpu::TextureUsages::COPY_SRC);
        if let Some(drawn) = drawn.filter(readable) {
            let mut pixels = read_back(descriptors, &[drawn])?.remove(0);
            match drawn.format() {
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {}
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
                    pixels
                        .chunks_exact_mut(4)
                        .for_each(|pixel| pixel.swap(0, 2));
                }
                format => return Err(format!("pictures in {format:?} can't be read")),
            }
            self.write(kind::DRAWN, &pixels)?;
        }
        self.left -= 1;
        Ok(())
    }

    fn finish(mut self) -> Result<PathBuf> {
        self.file.flush().map_err(|e| e.to_string())?;
        std::fs::rename(self.path.with_extension("part"), &self.path).map_err(|e| e.to_string())?;
        Ok(self.path)
    }
}

/// The shapes and textures a picture needs, each once.
#[derive(Default)]
struct Needs {
    shapes: Vec<ShapeHandle>,
    seen_shapes: HashSet<u64>,
    /// With whether its contents matter (it is sampled before the picture draws into it).
    textures: Vec<(BitmapHandle, bool)>,
    seen_textures: HashSet<u64>,
}

impl Needs {
    fn list(&mut self, list: &CommandList) {
        for command in &list.commands {
            match command {
                Command::RenderBitmap { bitmap, .. } | Command::RenderStage3D { bitmap, .. } => {
                    self.samples(bitmap);
                }
                Command::RenderShape { shape, .. } => {
                    let mesh = as_mesh(shape);
                    if self.seen_shapes.insert(mesh.id) {
                        mesh.bitmaps.iter().for_each(|bitmap| self.samples(bitmap));
                        self.shapes.push(shape.clone());
                    }
                }
                Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => {
                    self.list(maskee_commands);
                    self.list(mask_commands);
                }
                Command::Blend(commands, _) => self.list(commands),
                _ => {}
            }
        }
    }

    fn samples(&mut self, texture: &BitmapHandle) {
        if self.seen_textures.insert(as_texture(texture).id) {
            self.textures.push((texture.clone(), true));
        }
    }

    fn draws_into(&mut self, texture: &BitmapHandle) {
        if self.seen_textures.insert(as_texture(texture).id) {
            self.textures.push((texture.clone(), false));
        }
    }
}

fn dimensions(texture: &wgpu::Texture) -> BufferDimensions {
    BufferDimensions::new(
        texture.width() as usize,
        texture.height() as usize,
        texture.format(),
    )
}

/// The textures' contents (4 bytes a pixel), without the padding between rows.
pub fn read_back(descriptors: &Descriptors, textures: &[&wgpu::Texture]) -> Result<Vec<Vec<u8>>> {
    let device = &descriptors.device;
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut copies = Vec::with_capacity(textures.len());
    for texture in textures {
        if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return Err("a texture can't be read back".into());
        }
        let dimensions = dimensions(texture);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Recorded texture"),
            size: dimensions.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(dimensions.padded_bytes_per_row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        copies.push((buffer, dimensions));
    }
    let index = descriptors.queue.submit([encoder.finish()]);
    let read = |(buffer, dimensions): &(wgpu::Buffer, BufferDimensions)| {
        capture_image(
            device,
            buffer,
            dimensions,
            Some(index.clone()),
            |rgba, padded| {
                let rows = rgba.chunks_exact(padded as usize);
                rows.flat_map(|row| &row[..dimensions.unpadded_bytes_per_row])
                    .copied()
                    .collect()
            },
        )
    };
    Ok(copies.iter().map(read).collect())
}

mod kind {
    pub const STAGE: u8 = 1;
    pub const SHAPE: u8 = 2;
    pub const TEXTURE: u8 = 3;
    pub const FREE_SHAPE: u8 = 4;
    pub const FREE_TEXTURE: u8 = 5;
    pub const PICTURE: u8 = 6;
    pub const DRAWN: u8 = 7;
}

/// Writing: each value after the other.
trait Put {
    fn put(&self, out: &mut Vec<u8>);
}

macro_rules! put_numbers {
    ($($number:ty),*) => {$(
        impl Put for $number {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
put_numbers!(u8, i16, u32, i32, u64, f32, f64);

impl Put for bool {
    fn put(&self, out: &mut Vec<u8>) {
        u8::from(*self).put(out);
    }
}

impl<T: Put> Put for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        if let Some(value) = self {
            value.put(out);
        }
    }
}

fn put_all<T: Put>(out: &mut Vec<u8>, values: impl ExactSizeIterator<Item = T>) {
    (values.len() as u32).put(out);
    values.for_each(|value| value.put(out));
}

impl Put for Color {
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[self.r, self.g, self.b, self.a]);
    }
}

impl Put for Rectangle<Twips> {
    fn put(&self, out: &mut Vec<u8>) {
        for side in [self.x_min, self.y_min, self.x_max, self.y_max] {
            side.get().put(out);
        }
    }
}

impl Put for Matrix {
    fn put(&self, out: &mut Vec<u8>) {
        for value in [self.a, self.b, self.c, self.d] {
            value.put(out);
        }
        self.tx.get().put(out);
        self.ty.get().put(out);
    }
}

impl Put for Transform {
    fn put(&self, out: &mut Vec<u8>) {
        self.matrix.put(out);
        self.tz.put(out);
        let color = &self.color_transform;
        for multiply in [
            color.r_multiply,
            color.g_multiply,
            color.b_multiply,
            color.a_multiply,
        ] {
            multiply.get().put(out);
        }
        for add in [color.r_add, color.g_add, color.b_add, color.a_add] {
            add.put(out);
        }
        self.perspective_projection.is_some().put(out);
        if let Some(projection) = &self.perspective_projection {
            projection.field_of_view.put(out);
            projection.center.0.put(out);
            projection.center.1.put(out);
        }
    }
}

impl Put for [[f32; 3]; 3] {
    fn put(&self, out: &mut Vec<u8>) {
        self.iter().flatten().for_each(|value| value.put(out));
    }
}

impl Put for Mesh {
    fn put(&self, out: &mut Vec<u8>) {
        (self.gradients.len() as u32).put(out);
        for gradient in &self.gradients {
            let kind: u8 = match gradient.gradient_type {
                GradientType::Linear => 0,
                GradientType::Radial => 1,
                GradientType::Focal => 2,
            };
            kind.put(out);
            (gradient.repeat_mode as u8).put(out);
            (gradient.interpolation as u8).put(out);
            gradient.focal_point.get().put(out);
            (gradient.records.len() as u32).put(out);
            for record in &gradient.records {
                record.ratio.put(out);
                record.color.put(out);
            }
        }
        (self.draws.len() as u32).put(out);
        for draw in &self.draws {
            match &draw.draw_type {
                DrawType::Color => 0u8.put(out),
                DrawType::Gradient { matrix, gradient } => {
                    1u8.put(out);
                    matrix.put(out);
                    (*gradient as u32).put(out);
                }
                DrawType::Bitmap(bitmap) => {
                    2u8.put(out);
                    bitmap.matrix.put(out);
                    bitmap.is_smoothed.put(out);
                    bitmap.is_repeating.put(out);
                }
            }
            draw.mask_index_count.put(out);
            (draw.vertices.len() as u32).put(out);
            out.reserve(draw.vertices.len() * 12 + draw.indices.len() * 4 + 4);
            for vertex in &draw.vertices {
                vertex.x.put(out);
                vertex.y.put(out);
                vertex.color.put(out);
            }
            (draw.indices.len() as u32).put(out);
            draw.indices.iter().for_each(|index| index.put(out));
        }
    }
}

fn texture_header(id: u64, size: wgpu::Extent3d, contents: bool) -> Vec<u8> {
    let mut out = Vec::new();
    id.put(&mut out);
    size.width.put(&mut out);
    size.height.put(&mut out);
    contents.put(&mut out);
    out
}

fn put_filter(filter: &Filter, out: &mut Vec<u8>) -> Result<()> {
    let filter = match filter.clone() {
        Filter::BevelFilter(filter) => swf::Filter::BevelFilter(Box::new(filter)),
        Filter::BlurFilter(filter) => swf::Filter::BlurFilter(Box::new(filter)),
        Filter::ColorMatrixFilter(filter) => swf::Filter::ColorMatrixFilter(Box::new(filter)),
        Filter::ConvolutionFilter(filter) => swf::Filter::ConvolutionFilter(Box::new(filter)),
        Filter::DropShadowFilter(filter) => swf::Filter::DropShadowFilter(Box::new(filter)),
        Filter::GlowFilter(filter) => swf::Filter::GlowFilter(Box::new(filter)),
        Filter::GradientBevelFilter(filter) => swf::Filter::GradientBevelFilter(Box::new(filter)),
        Filter::GradientGlowFilter(filter) => swf::Filter::GradientGlowFilter(Box::new(filter)),
        Filter::DisplacementMapFilter(_) | Filter::ShaderFilter(_) => {
            return Err(format!("the {} filter can't be recorded", filter.name()));
        }
    };
    let mut bytes = Vec::new();
    swf::write::write_filter(&filter, SWF_VERSION, &mut bytes).map_err(|e| e.to_string())?;
    (bytes.len() as u32).put(out);
    out.extend_from_slice(&bytes);
    Ok(())
}

/// Filters are written as in a SWF file of this version (none reads them differently).
const SWF_VERSION: u8 = 43;

mod command {
    pub const BITMAP: u8 = 0;
    pub const SHAPE: u8 = 1;
    pub const ALPHA_MASK: u8 = 2;
    pub const RECT: u8 = 3;
    pub const LINE: u8 = 4;
    pub const LINE_RECT: u8 = 5;
    pub const PUSH_MASK: u8 = 6;
    pub const ACTIVATE_MASK: u8 = 7;
    pub const DEACTIVATE_MASK: u8 = 8;
    pub const POP_MASK: u8 = 9;
    pub const BLEND: u8 = 10;
}

fn put_commands(list: &CommandList, out: &mut Vec<u8>) -> Result<()> {
    (list.commands.len() as u32).put(out);
    for one in &list.commands {
        match one {
            Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                pixel_snapping,
                region,
            } => {
                command::BITMAP.put(out);
                as_texture(bitmap).id.put(out);
                transform.put(out);
                smoothing.put(out);
                let snapping: u8 = match pixel_snapping {
                    PixelSnapping::Always => 0,
                    PixelSnapping::Auto => 1,
                    PixelSnapping::Never => 2,
                };
                snapping.put(out);
                for side in [region.x_min, region.y_min, region.x_max, region.y_max] {
                    side.put(out);
                }
            }
            Command::RenderStage3D { .. } => return Err("Stage3D can't be recorded".into()),
            Command::RenderShape { shape, transform } => {
                command::SHAPE.put(out);
                as_mesh(shape).id.put(out);
                transform.put(out);
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                command::ALPHA_MASK.put(out);
                put_commands(maskee_commands, out)?;
                put_commands(mask_commands, out)?;
            }
            Command::DrawRect { color, matrix } => {
                command::RECT.put(out);
                color.put(out);
                matrix.put(out);
            }
            Command::DrawLine { color, matrix } => {
                command::LINE.put(out);
                color.put(out);
                matrix.put(out);
            }
            Command::DrawLineRect { color, matrix } => {
                command::LINE_RECT.put(out);
                color.put(out);
                matrix.put(out);
            }
            Command::PushMask => command::PUSH_MASK.put(out),
            Command::ActivateMask => command::ACTIVATE_MASK.put(out),
            Command::DeactivateMask => command::DEACTIVATE_MASK.put(out),
            Command::PopMask => command::POP_MASK.put(out),
            Command::Blend(commands, RenderBlendMode::Builtin(blend)) => {
                command::BLEND.put(out);
                (*blend as u8).put(out);
                put_commands(commands, out)?;
            }
            Command::Blend(_, RenderBlendMode::Shader(_)) => {
                return Err("a shader's blend can't be recorded".into());
            }
        }
    }
    Ok(())
}

/// Draws a recording again on this renderer: the shapes and textures it has so far.
#[derive(Default)]
pub struct Replay {
    shapes: HashMap<u64, ShapeHandle>,
    textures: HashMap<u64, BitmapHandle>,
}

/// A picture ready for `RenderBackend::submit_frame`.
pub struct ReadyPicture {
    pub clear: Color,
    pub commands: CommandList,
    pub entries: Vec<BitmapCacheEntry>,
}

/// Gives a shape its recorded textures.
struct FillTextures<'a>(&'a [Option<BitmapHandle>]);

impl BitmapSource for FillTextures<'_> {
    fn bitmap_size(&self, id: u16) -> Option<BitmapSize> {
        let texture = &as_texture(self.0.get(usize::from(id))?.as_ref()?).texture;
        Some(BitmapSize {
            width: texture.width(),
            height: texture.height(),
        })
    }

    fn bitmap_handle(&self, id: u16, _renderer: &mut dyn RenderBackend) -> Option<BitmapHandle> {
        self.0.get(usize::from(id))?.clone()
    }
}

impl Replay {
    /// Uploads a shape or a texture, or lets go of one. Pictures are for `picture`.
    pub fn apply<T: RenderTarget>(
        &mut self,
        renderer: &mut WgpuRenderBackend<T>,
        chunk: &Chunk,
    ) -> Result<()> {
        match chunk {
            Chunk::Shape(id, shape) => {
                let textures = shape.textures.iter().map(|id| match id {
                    Some(id) => self.texture(*id).map(Some),
                    None => Ok(None),
                });
                let textures = textures.collect::<Result<Vec<_>>>()?;
                // (A copy: a mesh is used up by its upload.)
                let mut bytes = Vec::new();
                shape.mesh.0.put(&mut bytes);
                let mesh = Input(&bytes).mesh()?;
                let source = FillTextures(&textures);
                let mesh = renderer.upload_shape(0, shape.bounds.clone(), mesh, &source);
                self.shapes.insert(*id, ShapeHandle(Arc::new(mesh)));
            }
            Chunk::Texture {
                id,
                width,
                height,
                pixels,
            } => {
                let fail = |e| format!("texture {id}: {e}");
                let Some(pixels) = pixels else {
                    let side = |len| NonZeroU32::new(len).ok_or("an empty texture");
                    let texture = renderer.create_empty_texture(side(*width)?, side(*height)?);
                    self.textures.insert(*id, texture.map_err(fail)?);
                    return Ok(());
                };
                let format = BitmapFormat::Rgba;
                let bitmap = Pixels::new(*width, *height, format, &pixels[..]);
                if let Some(texture) = self.textures.get(id) {
                    let whole = PixelRegion::for_whole_size(*width, *height);
                    let updated = renderer.update_texture(texture, bitmap, whole);
                    updated.map_err(fail)?;
                } else {
                    let texture = renderer.register_bitmap(bitmap).map_err(fail)?;
                    self.textures.insert(*id, texture);
                }
            }
            Chunk::FreeShape(id) => drop(self.shapes.remove(id)),
            Chunk::FreeTexture(id) => drop(self.textures.remove(id)),
            Chunk::Stage(_) | Chunk::Picture(_) | Chunk::Drawn(_) => {}
        }
        Ok(())
    }

    pub fn picture(&self, picture: &Picture) -> Result<ReadyPicture> {
        let entry = |entry: &PictureEntry| {
            Ok(BitmapCacheEntry {
                handle: self.texture(entry.texture)?,
                commands: self.commands(&entry.commands)?,
                clear: entry.clear,
                filters: entry.filters.clone(),
                fresh: entry.fresh,
                ancestors: Vec::new(),
            })
        };
        Ok(ReadyPicture {
            clear: picture.clear,
            commands: self.commands(&picture.commands)?,
            entries: picture.entries.iter().map(entry).collect::<Result<_>>()?,
        })
    }

    fn texture(&self, id: u64) -> Result<BitmapHandle> {
        let texture = self.textures.get(&id).cloned();
        texture.ok_or_else(|| format!("texture {id} is missing"))
    }

    fn commands(&self, commands: &[PictureCommand]) -> Result<CommandList> {
        let mut list = CommandList::new();
        for command in commands {
            list.commands.push(match command {
                PictureCommand::Bitmap {
                    texture,
                    transform,
                    smoothing,
                    pixel_snapping,
                    region,
                } => Command::RenderBitmap {
                    bitmap: self.texture(*texture)?,
                    transform: transform.clone(),
                    smoothing: *smoothing,
                    pixel_snapping: *pixel_snapping,
                    region: *region,
                },
                PictureCommand::Shape(id, transform) => {
                    let shape = self.shapes.get(id).cloned();
                    Command::RenderShape {
                        shape: shape.ok_or_else(|| format!("shape {id} is missing"))?,
                        transform: transform.clone(),
                    }
                }
                PictureCommand::AlphaMask(maskee, mask) => Command::RenderAlphaMask {
                    maskee_commands: self.commands(maskee)?,
                    mask_commands: self.commands(mask)?,
                },
                PictureCommand::Rect(color, matrix) => Command::DrawRect {
                    color: *color,
                    matrix: *matrix,
                },
                PictureCommand::Line(color, matrix) => Command::DrawLine {
                    color: *color,
                    matrix: *matrix,
                },
                PictureCommand::LineRect(color, matrix) => Command::DrawLineRect {
                    color: *color,
                    matrix: *matrix,
                },
                PictureCommand::PushMask => Command::PushMask,
                PictureCommand::ActivateMask => Command::ActivateMask,
                PictureCommand::DeactivateMask => Command::DeactivateMask,
                PictureCommand::PopMask => Command::PopMask,
                PictureCommand::Blend(commands, blend) => {
                    let blend = RenderBlendMode::Builtin(*blend);
                    Command::Blend(self.commands(commands)?, blend)
                }
            });
        }
        Ok(list)
    }
}

/// Reads a recording, chunk by chunk.
pub struct Recording<'a>(Input<'a>);

impl<'a> Recording<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self> {
        match bytes.strip_prefix(MAGIC) {
            Some(chunks) => Ok(Self(Input(chunks))),
            None => Err("not a recording this version reads".into()),
        }
    }
}

impl Iterator for Recording<'_> {
    type Item = Result<Chunk>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.0.is_empty() {
            return None;
        }
        let chunk = read_chunk(&mut self.0);
        if chunk.is_err() {
            // What follows can't be found any more.
            self.0.0 = &[];
        }
        Some(chunk)
    }
}

fn read_chunk(file: &mut Input) -> Result<Chunk> {
    let kind = file.u8()?;
    let len = file.u32()? as usize;
    let mut chunk = Input(file.bytes(len)?);
    let input = &mut chunk;
    Ok(match kind {
        kind::STAGE => Chunk::Stage(Stage {
            width: input.u32()?,
            height: input.u32()?,
            quality: input.quality()?,
            soft_edges: input.bool()?,
        }),
        kind::SHAPE => Chunk::Shape(
            input.u64()?,
            RecordedShape {
                bounds: input.rectangle()?,
                mesh: RecordedMesh(input.mesh()?),
                textures: input.list(|input| input.option(Input::u64))?,
            },
        ),
        kind::TEXTURE => {
            let (id, width, height) = (input.u64()?, input.u32()?, input.u32()?);
            let pixels = if input.bool()? {
                let len = width as usize * height as usize * 4;
                Some(input.bytes(len)?.to_vec())
            } else {
                None
            };
            Chunk::Texture {
                id,
                width,
                height,
                pixels,
            }
        }
        kind::FREE_SHAPE => Chunk::FreeShape(input.u64()?),
        kind::FREE_TEXTURE => Chunk::FreeTexture(input.u64()?),
        kind::PICTURE => Chunk::Picture(Picture {
            micros: input.u64()?,
            clear: input.color()?,
            entries: input.list(|input| {
                Ok(PictureEntry {
                    texture: input.u64()?,
                    fresh: input.bool()?,
                    clear: input.color()?,
                    filters: input.list(Input::filter)?,
                    commands: input.commands()?,
                })
            })?,
            commands: input.commands()?,
        }),
        kind::DRAWN => Chunk::Drawn(input.0.to_vec()),
        kind => return Err(format!("unknown part {kind}")),
    })
}

/// Reading: what `Put` wrote.
struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self
            .0
            .split_at_checked(len)
            .ok_or("the recording is cut short")?;
        self.0 = rest;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.bytes(N)?;
        Ok(bytes.try_into().expect("as long as asked for"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn i16(&mut self) -> Result<i16> {
        self.array().map(i16::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn i32(&mut self) -> Result<i32> {
        self.array().map(i32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn f32(&mut self) -> Result<f32> {
        self.array().map(f32::from_le_bytes)
    }

    fn f64(&mut self) -> Result<f64> {
        self.array().map(f64::from_le_bytes)
    }

    fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        if self.bool()? {
            read(self).map(Some)
        } else {
            Ok(None)
        }
    }

    fn list<T>(&mut self, mut read: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let len = self.u32()?;
        (0..len).map(|_| read(self)).collect()
    }

    fn quality(&mut self) -> Result<StageQuality> {
        use StageQuality::*;
        let all = [
            Low,
            Medium,
            High,
            Best,
            High8x8,
            High8x8Linear,
            High16x16,
            High16x16Linear,
        ];
        let quality = self.u8()?;
        let mut all = all.into_iter();
        all.find(|q| *q as u8 == quality)
            .ok_or_else(|| format!("unknown quality {quality}"))
    }

    fn color(&mut self) -> Result<Color> {
        let [r, g, b, a] = self.array()?;
        Ok(Color { r, g, b, a })
    }

    fn rectangle(&mut self) -> Result<Rectangle<Twips>> {
        let mut side = || self.i32().map(Twips::new);
        let (x_min, y_min, x_max, y_max) = (side()?, side()?, side()?, side()?);
        Ok(Rectangle {
            x_min,
            x_max,
            y_min,
            y_max,
        })
    }

    fn matrix(&mut self) -> Result<Matrix> {
        Ok(Matrix {
            a: self.f32()?,
            b: self.f32()?,
            c: self.f32()?,
            d: self.f32()?,
            tx: Twips::new(self.i32()?),
            ty: Twips::new(self.i32()?),
        })
    }

    fn transform(&mut self) -> Result<Transform> {
        let matrix = self.matrix()?;
        let tz = self.f64()?;
        let mut multiply = || self.i16().map(Fixed8::from_bits);
        let (r_multiply, g_multiply, b_multiply, a_multiply) =
            (multiply()?, multiply()?, multiply()?, multiply()?);
        Ok(Transform {
            matrix,
            tz,
            color_transform: ColorTransform {
                r_multiply,
                g_multiply,
                b_multiply,
                a_multiply,
                r_add: self.i16()?,
                g_add: self.i16()?,
                b_add: self.i16()?,
                a_add: self.i16()?,
            },
            perspective_projection: self.option(|input| {
                Ok(PerspectiveProjection {
                    field_of_view: input.f64()?,
                    center: (input.f64()?, input.f64()?),
                })
            })?,
        })
    }

    fn fill_matrix(&mut self) -> Result<[[f32; 3]; 3]> {
        let mut matrix = [[0.0; 3]; 3];
        for value in matrix.iter_mut().flatten() {
            *value = self.f32()?;
        }
        Ok(matrix)
    }

    fn mesh(&mut self) -> Result<Mesh> {
        let gradients = self.list(|input| {
            Ok(Gradient {
                gradient_type: match input.u8()? {
                    0 => GradientType::Linear,
                    1 => GradientType::Radial,
                    2 => GradientType::Focal,
                    kind => return Err(format!("unknown gradient {kind}")),
                },
                repeat_mode: swf::GradientSpread::from_u8(input.u8()?)
                    .ok_or("unknown gradient spread")?,
                interpolation: swf::GradientInterpolation::from_u8(input.u8()?)
                    .ok_or("unknown gradient interpolation")?,
                focal_point: Fixed8::from_bits(input.i16()?),
                records: input.list(|input| {
                    Ok(swf::GradientRecord {
                        ratio: input.u8()?,
                        color: input.color()?,
                    })
                })?,
            })
        })?;
        let mut bitmaps = 0;
        let draws = self.list(|input| {
            let draw_type = match input.u8()? {
                0 => DrawType::Color,
                1 => {
                    let matrix = input.fill_matrix()?;
                    let gradient = input.u32()? as usize;
                    if gradient >= gradients.len() {
                        return Err("a gradient is missing".into());
                    }
                    DrawType::Gradient { matrix, gradient }
                }
                2 => {
                    let bitmap = Bitmap {
                        matrix: input.fill_matrix()?,
                        // Its place among the shape's bitmap fills (`RecordedShape::textures`).
                        bitmap_id: bitmaps,
                        is_smoothed: input.bool()?,
                        is_repeating: input.bool()?,
                    };
                    bitmaps += 1;
                    DrawType::Bitmap(bitmap)
                }
                kind => return Err(format!("unknown fill {kind}")),
            };
            Ok(Draw {
                draw_type,
                mask_index_count: input.u32()?,
                vertices: input.list(|input| {
                    Ok(Vertex {
                        x: input.f32()?,
                        y: input.f32()?,
                        color: input.color()?,
                    })
                })?,
                indices: input.list(Self::u32)?,
            })
        })?;
        Ok(Mesh { draws, gradients })
    }

    fn filter(&mut self) -> Result<Filter> {
        let len = self.u32()? as usize;
        let filter = swf::read::Reader::new(self.bytes(len)?, SWF_VERSION).read_filter();
        Ok(Filter::from(&filter.map_err(|e| e.to_string())?))
    }

    fn commands(&mut self) -> Result<Vec<PictureCommand>> {
        self.list(|input| {
            Ok(match input.u8()? {
                command::BITMAP => PictureCommand::Bitmap {
                    texture: input.u64()?,
                    transform: input.transform()?,
                    smoothing: input.bool()?,
                    pixel_snapping: match input.u8()? {
                        0 => PixelSnapping::Always,
                        1 => PixelSnapping::Auto,
                        _ => PixelSnapping::Never,
                    },
                    region: PixelRegion {
                        x_min: input.u32()?,
                        y_min: input.u32()?,
                        x_max: input.u32()?,
                        y_max: input.u32()?,
                    },
                },
                command::SHAPE => PictureCommand::Shape(input.u64()?, input.transform()?),
                command::ALPHA_MASK => {
                    PictureCommand::AlphaMask(input.commands()?, input.commands()?)
                }
                command::RECT => PictureCommand::Rect(input.color()?, input.matrix()?),
                command::LINE => PictureCommand::Line(input.color()?, input.matrix()?),
                command::LINE_RECT => PictureCommand::LineRect(input.color()?, input.matrix()?),
                command::PUSH_MASK => PictureCommand::PushMask,
                command::ACTIVATE_MASK => PictureCommand::ActivateMask,
                command::DEACTIVATE_MASK => PictureCommand::DeactivateMask,
                command::POP_MASK => PictureCommand::PopMask,
                command::BLEND => {
                    let blend = swf::BlendMode::from_u8(input.u8()?).ok_or("unknown blend")?;
                    PictureCommand::Blend(input.commands()?, blend)
                }
                kind => return Err(format!("unknown command {kind}")),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape_uploads::tests::descriptors;
    use crate::target::TextureTarget;
    use ruffle_render::commands::CommandHandler;

    const STAGE: Stage = Stage {
        width: 96,
        height: 64,
        quality: StageQuality::High,
        soft_edges: false,
    };

    fn renderer(descriptors: &Arc<Descriptors>) -> WgpuRenderBackend<TextureTarget> {
        let size = (STAGE.width, STAGE.height);
        let target = TextureTarget::new(&descriptors.device, size).expect("target");
        let mut renderer = WgpuRenderBackend::new(descriptors.clone(), target).expect("renderer");
        renderer.set_quality(STAGE.quality);
        renderer
    }

    /// A square with a plain, a gradient and a bitmap fill, one beside the other.
    fn mesh() -> Mesh {
        let matrix = [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 1.0]];
        let square = |draw_type, x: f32, color| Draw {
            draw_type,
            vertices: [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
                .map(|(dx, y)| Vertex {
                    x: x + dx,
                    y,
                    color,
                })
                .to_vec(),
            indices: vec![0, 1, 2, 0, 2, 3],
            mask_index_count: 6,
        };
        let stop = |ratio, color| swf::GradientRecord {
            ratio,
            color: Color::from_rgb(color, 255),
        };
        Mesh {
            draws: vec![
                square(DrawType::Color, 0.0, Color::from_rgb(0x3366cc, 200)),
                square(
                    DrawType::Gradient {
                        matrix,
                        gradient: 0,
                    },
                    20.0,
                    Color::WHITE,
                ),
                square(
                    DrawType::Bitmap(Bitmap {
                        matrix,
                        bitmap_id: 0,
                        is_smoothed: false,
                        is_repeating: true,
                    }),
                    40.0,
                    Color::WHITE,
                ),
            ],
            gradients: vec![Gradient {
                gradient_type: GradientType::Radial,
                repeat_mode: swf::GradientSpread::Reflect,
                focal_point: Fixed8::from_f32(0.25),
                interpolation: swf::GradientInterpolation::LinearRgb,
                records: vec![stop(0, 0xff0000), stop(255, 0x00ff00)],
            }],
        }
    }

    fn at(x: f64, y: f64) -> Transform {
        Transform {
            matrix: Matrix::translate(Twips::from_pixels(x), Twips::from_pixels(y)),
            ..Default::default()
        }
    }

    /// The pictures of a small scene: a cached object with a glow, a bitmap that changes between
    /// pictures, a mask and an Overlay.
    fn draw_scene(renderer: &mut WgpuRenderBackend<TextureTarget>, pictures: u8) {
        let checks = |seed: u8| {
            let pixel = |i: u8| [i.wrapping_mul(seed), 255 - i * 8, seed, 255];
            Pixels::new(
                4,
                4,
                BitmapFormat::Rgba,
                (0..16).flat_map(pixel).collect::<Vec<_>>(),
            )
        };
        let texture = renderer.register_bitmap(checks(3)).expect("bitmap");
        let bounds = Rectangle {
            x_min: Twips::ZERO,
            y_min: Twips::ZERO,
            x_max: Twips::from_pixels(60.0),
            y_max: Twips::from_pixels(20.0),
        };
        let mut kept = KeptShape::copy(&bounds, &mesh());
        kept.add_texture(Some(texture.clone()));
        let textures = [Some(texture.clone())];
        let mut uploaded = renderer.upload_shape(0, bounds, mesh(), &FillTextures(&textures));
        uploaded.kept = Some(kept);
        let shape = ShapeHandle(Arc::new(uploaded));
        let side = |len| NonZeroU32::new(len).expect("not 0");
        let cached = renderer
            .create_empty_texture(side(70), side(30))
            .expect("cached");

        for picture in 0..pictures {
            if picture > 0 {
                let whole = PixelRegion::for_whole_size(4, 4);
                let changed = renderer.update_texture(&texture, checks(3 + picture), whole);
                changed.expect("changed");
            }
            let mut inside = CommandList::new();
            inside.render_shape(shape.clone(), at(5.0, 5.0));
            let glow = swf::GlowFilter {
                color: Color::from_rgb(0xffee00, 255),
                blur_x: swf::Fixed16::from_f32(4.0),
                blur_y: swf::Fixed16::from_f32(4.0),
                strength: Fixed8::from_f32(1.5),
                flags: swf::GlowFilterFlags::COMPOSITE_SOURCE
                    | swf::GlowFilterFlags::from_passes(1),
            };
            let entry = BitmapCacheEntry {
                handle: cached.clone(),
                commands: inside,
                clear: Color::TRANSPARENT,
                filters: vec![Filter::GlowFilter(glow)],
                fresh: picture == 0,
                ancestors: Vec::new(),
            };
            let mut over = CommandList::new();
            over.render_shape(shape.clone(), at(10.0, 12.0 + f64::from(picture)));
            let mut commands = CommandList::new();
            commands.draw_rect(Color::from_rgb(0x808080, 255), Matrix::scale(96.0, 40.0));
            commands.render_bitmap(
                cached.clone(),
                at(f64::from(picture), 2.0),
                true,
                PixelSnapping::Always,
                PixelRegion::for_whole_size(70, 30),
            );
            commands.push_mask();
            commands.render_shape(shape.clone(), at(0.0, 30.0));
            commands.activate_mask();
            commands.draw_rect(Color::from_rgb(0xaa2200, 180), Matrix::scale(50.0, 60.0));
            commands.deactivate_mask();
            commands.render_shape(shape.clone(), at(0.0, 30.0));
            commands.pop_mask();
            commands.blend(over, RenderBlendMode::Builtin(swf::BlendMode::Overlay));
            renderer.submit_frame(Color::from_rgb(0x102030, 255), commands, vec![entry]);
        }
    }

    #[test]
    fn a_replay_draws_what_was_recorded() {
        let Some((_guard, descriptors)) = descriptors() else {
            return;
        };
        let folder = std::env::temp_dir().join(format!("aqw-recorder-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("folder");
        std::fs::write(folder.join(TRIGGER), "scene 3").expect("trigger");
        let mut live = renderer(&descriptors);
        live.recorder = Some(Box::new(Recorder {
            folder: folder.clone(),
            running: None,
        }));
        draw_scene(&mut live, 3);
        let bytes = std::fs::read(folder.join("scene.aqwframes")).expect("a recording");
        std::fs::remove_dir_all(&folder).expect("removed");

        let mut again = renderer(&descriptors);
        let mut replay = Replay::default();
        let mut pictures = 0;
        let mut compared = 0;
        for chunk in Recording::new(&bytes).expect("readable") {
            match chunk.expect("whole") {
                Chunk::Stage(stage) => assert_eq!(stage, STAGE),
                Chunk::Picture(picture) => {
                    let ready = replay.picture(&picture).expect("complete");
                    again.submit_frame(ready.clear, ready.commands, ready.entries);
                    pictures += 1;
                }
                Chunk::Drawn(expected) => {
                    let texture = again.target().get_texture();
                    let drawn = read_back(&descriptors, &[&texture]).expect("read back");
                    assert!(expected.iter().any(|&byte| byte != expected[0]), "it drew");
                    assert!(drawn[0] == expected, "picture {pictures} differs");
                    compared += 1;
                }
                other => replay.apply(&mut again, &other).expect("applied"),
            }
        }
        assert_eq!((pictures, compared), (3, 2));
    }

    #[test]
    fn a_recording_cut_short_is_an_error() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&[kind::STAGE, 9, 0, 0, 0, 1, 2]);
        let mut recording = Recording::new(&bytes).expect("readable");
        assert!(recording.next().is_some_and(|chunk| chunk.is_err()));
        assert!(recording.next().is_none());
        assert!(Recording::new(b"something else").is_err());
    }
}
