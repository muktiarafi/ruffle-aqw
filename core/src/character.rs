use std::borrow::Cow;
use std::cell::OnceCell;

use crate::backend::audio::SoundHandle;
use crate::binary_data::BinaryData;
use crate::display_object::{
    Avm1Button, Avm2Button, BitmapClass, EditText, GraphicSymbol, MorphShape, MovieClip,
    SpriteSymbol, Text, Video,
};
use crate::font::Font;
use crate::tag_utils::SwfSlice;
use gc_arena::barrier::unlock;
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_render::backend::RenderBackend;
use ruffle_render::bitmap::{Bitmap as RenderBitmap, BitmapHandle, BitmapSize};
use ruffle_render::error::Error as RenderError;
use swf::DefineBitsLossless;

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum Character<'gc> {
    EditText(EditText<'gc>),
    Graphic(GraphicSymbol<'gc>),
    /// A sprite the movie defines.
    Sprite(SpriteSymbol<'gc>),
    /// The movie's own timeline (a symbol class given to an id that no character has).
    MovieClip(MovieClip<'gc>),
    Bitmap(Gc<'gc, BitmapCharacter<'gc>>),
    Avm1Button(Avm1Button<'gc>),
    Avm2Button(Avm2Button<'gc>),
    Font(Font<'gc>),
    MorphShape(MorphShape<'gc>),
    Text(Text<'gc>),
    Sound(#[collect(require_static)] SoundHandle),
    Video(Video<'gc>),
    BinaryData(Gc<'gc, BinaryData>),
}

#[derive(Collect, Debug)]
#[collect(no_drop)]
pub struct BitmapCharacter<'gc> {
    #[collect(require_static)]
    compressed: CompressedBitmap,
    /// A lazily constructed GPU handle, used when performing fills with this bitmap
    #[collect(require_static)]
    handle: OnceCell<BitmapHandle>,
    /// The bitmap class set by `SymbolClass` - this is used when we instantaite
    /// a `Bitmap` displayobject.
    avm2_class: Lock<BitmapClass<'gc>>,
}

impl<'gc> BitmapCharacter<'gc> {
    pub fn new(compressed: CompressedBitmap) -> Self {
        Self {
            compressed,
            handle: OnceCell::default(),
            avm2_class: Lock::new(BitmapClass::NoSubclass),
        }
    }

    pub fn compressed(&self) -> &CompressedBitmap {
        &self.compressed
    }

    pub fn avm2_class(&self) -> BitmapClass<'gc> {
        self.avm2_class.get()
    }

    pub fn set_avm2_class(this: Gc<'gc, Self>, bitmap_class: BitmapClass<'gc>, mc: &Mutation<'gc>) {
        unlock!(Gc::write(mc, this), Self, avm2_class).set(bitmap_class);
    }

    pub fn bitmap_handle(
        &self,
        backend: &mut dyn RenderBackend,
    ) -> Result<BitmapHandle, RenderError> {
        // FIXME - use `OnceCell::get_or_try_init` when stabilized.
        if let Some(handle) = self.handle.get() {
            return Ok(handle.clone());
        }
        let decoded = self.compressed.decode()?;
        let new_handle = backend.register_bitmap(decoded)?;
        // FIXME - do we ever want to release this handle, to avoid taking up GPU memory?
        self.handle.set(new_handle.clone()).unwrap();
        Ok(new_handle)
    }
}

/// Embedded bitmaps live in the movie library, which already keeps the movie bytes
/// alive. Keep a range into that same buffer. Reassembled JPEGs can own their bytes.
#[derive(Clone)]
pub enum BitmapBytes {
    Embedded(SwfSlice),
    Owned(Vec<u8>),
}

impl BitmapBytes {
    pub fn from_tag(swf: &SwfSlice, data: Cow<'_, [u8]>) -> Self {
        if let Cow::Borrowed(bytes) = &data
            && !bytes.is_empty()
        {
            // to_subslice returns an empty range if the source is outside this clip.
            let slice = swf.to_subslice(bytes);
            if slice.len() == bytes.len() && slice.end <= swf.end {
                return Self::Embedded(slice);
            }
        }
        Self::Owned(data.into_owned())
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Embedded(slice) => slice.data(),
            Self::Owned(data) => data,
        }
    }

    fn jpeg_parts(&self, alpha_offset: Option<usize>) -> (&[u8], Option<&[u8]>) {
        match alpha_offset {
            Some(offset) => {
                let (image, alpha) = self.bytes().split_at(offset);
                (image, Some(alpha))
            }
            None => (self.bytes(), None),
        }
    }
}

// SwfSlice's derived Debug includes the entire movie.
impl std::fmt::Debug for BitmapBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} compressed bytes", self.bytes().len())
    }
}

/// Holds a bitmap from an SWF tag, plus the decoded width/height.
/// We avoid decompressing the image until it's actually needed - some pathological SWFS
/// like 'House' have thousands of highly-compressed (mostly empty) bitmaps, which can
/// take over 10GB of ram if we decompress them all during preloading.
#[derive(Clone, Debug)]
pub enum CompressedBitmap {
    Jpeg {
        data: BitmapBytes,
        alpha_offset: Option<usize>,
        width: u32,
        height: u32,
    },
    Lossless {
        data: BitmapBytes,
        version: u8,
        id: swf::CharacterId,
        format: swf::BitmapFormat,
        width: u16,
        height: u16,
    },
}

impl CompressedBitmap {
    pub fn size(&self) -> BitmapSize {
        match self {
            Self::Jpeg { width, height, .. } => BitmapSize {
                width: *width,
                height: *height,
            },
            Self::Lossless { width, height, .. } => BitmapSize {
                width: (*width).into(),
                height: (*height).into(),
            },
        }
    }

    pub fn decode(&self) -> Result<RenderBitmap<'static>, RenderError> {
        match self {
            Self::Jpeg {
                data, alpha_offset, ..
            } => {
                let (image, alpha) = data.jpeg_parts(*alpha_offset);
                ruffle_render::utils::decode_define_bits_jpeg(image, alpha)
            }
            Self::Lossless {
                data,
                version,
                id,
                format,
                width,
                height,
            } => ruffle_render::utils::decode_define_bits_lossless(&DefineBitsLossless {
                version: *version,
                id: *id,
                format: *format,
                width: *width,
                height: *height,
                data: Cow::Borrowed(data.bytes()),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_utils::{SwfMovie, SwfMovieData};

    #[test]
    fn embedded_bitmap_shares_only_its_range_and_keeps_empty_alpha_distinct() {
        let bytes = gc_arena::arena::rootless_mutate(|mc| {
            let movie = SwfMovieData::fake_with_compressed_data(10, None, vec![0, 1, 2, 3, 4, 5]);
            let swf = SwfSlice::from(SwfMovie::new(mc, movie));
            let payload = &swf.data()[1..5];
            let bytes = BitmapBytes::from_tag(&swf, Cow::Borrowed(payload));
            assert_eq!(bytes.bytes().as_ptr(), payload.as_ptr());

            let other = BitmapBytes::from_tag(&swf, Cow::Borrowed(&[8, 9]));
            assert_eq!(other.bytes(), &[8, 9]);
            let owned = vec![6, 7];
            let ptr = owned.as_ptr();
            let glued = BitmapBytes::from_tag(&swf, Cow::Owned(owned));
            assert_eq!(glued.bytes().as_ptr(), ptr);
            bytes
        });
        assert_eq!(bytes.jpeg_parts(None), (&[1, 2, 3, 4][..], None));
        assert_eq!(bytes.jpeg_parts(Some(2)), (&[1, 2][..], Some(&[3, 4][..])));
        assert_eq!(
            bytes.jpeg_parts(Some(4)),
            (&[1, 2, 3, 4][..], Some(&[][..]))
        );
    }
}
