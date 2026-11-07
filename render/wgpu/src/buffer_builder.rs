use bytemuck::{AnyBitPattern, NoUninit};
use std::ops::Range;
use wgpu::BufferAddress;

pub struct BufferBuilder {
    inner: Vec<u8>,
    align_mask: usize,
    limit: u64,
}

#[derive(Debug, Copy, Clone)]
pub struct BufferFull;

impl BufferBuilder {
    pub fn new(limits: &wgpu::Limits, alignment: u32) -> Self {
        Self {
            inner: Vec::new(),
            align_mask: if alignment > 0 {
                assert!(alignment.is_power_of_two());
                (alignment - 1) as usize
            } else {
                0
            },
            limit: limits.max_buffer_size,
        }
    }

    pub fn set_buffer_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    pub fn add<T: NoUninit + AnyBitPattern>(
        &mut self,
        value: &[T],
    ) -> Result<Range<wgpu::BufferAddress>, BufferFull> {
        let start_pos = if !self.inner.is_empty() {
            if self.align_mask > 0 {
                // Pad the internal buffer to match alignment requirements
                // Pad on creation so that we don't wastefully pad the end of the buffer
                (self.inner.len() + self.align_mask) & !self.align_mask
            } else {
                self.inner.len()
            }
        } else {
            0
        };

        let slice = bytemuck::cast_slice(value);
        if (start_pos + slice.len()) as u64 > self.limit {
            return Err(BufferFull);
        }

        if start_pos > 0 && self.align_mask > 0 {
            self.inner.resize(start_pos, 0);
        }

        self.inner.extend_from_slice(slice);
        Ok((start_pos as wgpu::BufferAddress)..(self.inner.len() as wgpu::BufferAddress))
    }

    /// AQW build: `add`, starting at a multiple of the element size (vertices: see
    /// `CommandRenderer::render_shape`).
    pub fn add_strided<T: NoUninit + AnyBitPattern>(
        &mut self,
        value: &[T],
    ) -> Result<Range<wgpu::BufferAddress>, BufferFull> {
        let start = self.start_strided(size_of::<T>(), value.len())?;
        self.inner.extend_from_slice(bytemuck::cast_slice(value));
        Ok(start..self.inner.len() as BufferAddress)
    }

    /// Write converted vertices or indices straight into the upload buffer. Fixed-size
    /// arrays give Vec::extend an exact byte count to reserve. This also avoids forming
    /// typed references into a possibly unaligned byte buffer.
    pub fn add_strided_bytes<const STRIDE: usize>(
        &mut self,
        values: impl ExactSizeIterator<Item = [u8; STRIDE]>,
    ) -> Result<Range<BufferAddress>, BufferFull> {
        let start = self.start_strided(STRIDE, values.len())?;
        self.inner.extend(values.flatten());
        Ok(start..self.inner.len() as BufferAddress)
    }

    #[inline]
    fn start_strided(&mut self, stride: usize, count: usize) -> Result<BufferAddress, BufferFull> {
        let start = self
            .inner
            .len()
            .checked_next_multiple_of(stride.max(1))
            .ok_or(BufferFull)?;
        let bytes = count.checked_mul(stride).ok_or(BufferFull)?;
        let end = start.checked_add(bytes).ok_or(BufferFull)?;
        if end as u64 > self.limit || end > isize::MAX as usize {
            return Err(BufferFull);
        }
        if start > self.inner.len() {
            // Grow once for the padding and the data that follows.
            self.inner.reserve(end - self.inner.len());
            self.inner.resize(start, 0);
        }
        Ok(start as BufferAddress)
    }

    /// Discard the previous shape's data. Never pin a large room's CPU-side
    /// upload buffers just to pack subsequent small shapes.
    pub(crate) fn clear_scratch(&mut self, max_capacity: usize) {
        if self.inner.capacity() > max_capacity {
            self.inner = Vec::new();
        } else {
            self.inner.clear();
        }
    }

    /// AQW build: the bytes added so far (see `crate::arena`).
    pub fn bytes(&self) -> &[u8] {
        &self.inner
    }

    pub fn finish(
        self,
        device: &wgpu::Device,
        label: Option<String>,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        // AQW build: without wgpu's panic when the GPU is out of memory.
        crate::utils::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: label.as_deref(),
                contents: &self.inner,
                usage,
            },
        )
    }

    pub fn copy_to(
        &self,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
    ) {
        if let Some(length) = wgpu::BufferSize::new(self.inner.len() as u64) {
            let mut view = crate::utils::staging_write(
                &mut *staging_belt,
                encoder,
                buffer,
                BufferAddress::default(),
                length,
            );
            view.copy_from_slice(&self.inner);
        }
    }
}

#[test]
fn shape_scratch_keeps_only_small_empty_buffers() {
    let mut buffer = BufferBuilder::new(&wgpu::Limits::default(), 0);
    buffer.add_strided(&[1u8; 16]).unwrap();
    let capacity = buffer.inner.capacity();
    buffer.clear_scratch(capacity);
    assert!(buffer.bytes().is_empty());
    assert_eq!(buffer.inner.capacity(), capacity);
    assert_eq!(buffer.add_strided(&[2u8; 8]).unwrap(), 0..8);
    assert_eq!(buffer.bytes(), &[2; 8]);
    buffer.clear_scratch(capacity - 1);
    assert_eq!(buffer.inner.capacity(), 0);
}
