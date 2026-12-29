//! AQW build: shape geometry and uniforms packed into a few large shared GPU buffers.
//!
//! Stock Ruffle gives every shape its own vertex, index and uniform buffer. AQW keeps every
//! gear SWF it has loaded, so a long session reached ~160,000 tiny buffers: each a separate
//! driver object with its own overhead, scattered over GPU memory blocks (7.4 GB reserved for
//! 2.5 GB used). Here shapes get slices of large chunks instead, and give them back when freed.

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

/// A slice of an arena chunk, returned to the arena when dropped.
#[derive(Debug)]
pub struct ArenaSlice {
    buffer: wgpu::Buffer,
    /// What was allocated (returned when dropped), and where the data starts in it.
    range: Range<wgpu::BufferAddress>,
    data_start: wgpu::BufferAddress,
    chunk: usize,
    arena: Weak<Mutex<ArenaInner>>,
}

impl ArenaSlice {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Where this slice's data starts in `buffer()`.
    pub fn offset(&self) -> wgpu::BufferAddress {
        self.data_start
    }

    pub fn size(&self) -> wgpu::BufferAddress {
        self.range.end - self.data_start
    }

    /// Turu: an error if the GPU has no staging buffer to give. The caller drops the slice,
    /// which gives the range back, then frees idle textures and retries.
    fn write(
        &self,
        belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        data: &[u8],
    ) -> Result<(), ArenaOutOfMemory> {
        let size = self.range.end - self.range.start;
        let mut view = crate::utils::try_staging_write(
            belt,
            encoder,
            &self.buffer,
            self.range.start,
            wgpu::BufferSize::new(size).expect("nonempty reservation"),
        )
        .ok_or(ArenaOutOfMemory)?;
        if data.len() as u64 == size {
            view.copy_from_slice(data);
        } else {
            write_padded(
                view.slice(..),
                (self.data_start - self.range.start) as usize,
                data,
            );
        }
        Ok(())
    }
}

impl Drop for ArenaSlice {
    fn drop(&mut self) {
        if let Some(arena) = self.arena.upgrade()
            && let Ok(mut arena) = arena.lock()
        {
            // Commands recorded (or submitted but unfinished) may still read this range, so
            // it is only reused once that work is done (see `BufferArena::end_frame`).
            arena.pending.push(self.chunk, self.range.clone());
        }
    }
}

/// The GPU had no memory left for a new arena chunk.
#[derive(Debug)]
pub struct ArenaOutOfMemory;

/// Frames a freed range waits before reuse: the frame it was freed in may still be recorded
/// or submitted, plus the frames the GPU may still be working on (`MAX_FRAMES_IN_FLIGHT`).
const REUSE_DELAY_FRAMES: usize = 4;

type FreedRange = (usize, Range<wgpu::BufferAddress>);

/// A slot is detached only after a full turn. Drops and frame advances run
/// under the same arena lock, so each slot preserves the original drop order.
#[derive(Debug, Default)]
struct DeferredRanges {
    slots: [Vec<FreedRange>; REUSE_DELAY_FRAMES],
    current: usize,
}

impl DeferredRanges {
    fn push(&mut self, chunk: usize, range: Range<wgpu::BufferAddress>) {
        self.slots[self.current].push((chunk, range));
    }

    fn advance(&mut self) -> Vec<FreedRange> {
        self.current = (self.current + 1) % REUSE_DELAY_FRAMES;
        std::mem::take(&mut self.slots[self.current])
    }

    /// Turu: whether nothing waits.
    fn is_empty(&self) -> bool {
        self.slots.iter().all(Vec::is_empty)
    }

    /// Turu: everything that waits, whatever its frame.
    fn take_all(&mut self) -> Vec<FreedRange> {
        self.slots.iter_mut().flat_map(std::mem::take).collect()
    }

    fn recycle(&mut self, empty: Vec<FreedRange>) {
        debug_assert!(empty.is_empty() && self.slots[self.current].is_empty());
        // Reuse small lists. Release storage from a large unload immediately.
        if empty.capacity() <= 256 {
            self.slots[self.current] = empty;
        }
    }
}

/// Coalesce without inserting and removing the same element on an adjacent free.
fn return_range(free: &mut Vec<Range<u64>>, range: Range<u64>) {
    let at = free.partition_point(|r| r.start < range.start);
    let left = at > 0 && free[at - 1].end == range.start;
    let right = at < free.len() && free[at].start == range.end;
    match (left, right) {
        (true, true) => {
            let next = free.remove(at);
            free[at - 1].end = next.end;
        }
        (true, false) => free[at - 1].end = range.end,
        (false, true) => free[at].start = range.start,
        (false, false) => free.insert(at, range),
    }
}

#[derive(Debug)]
struct Chunk {
    buffer: wgpu::Buffer,
    /// Free ranges, sorted and coalesced.
    free: Vec<Range<wgpu::BufferAddress>>,
    used: wgpu::BufferAddress,
    /// Made for a single allocation larger than a normal chunk; dropped when that is freed.
    dedicated: bool,
}

#[derive(Debug)]
struct ArenaInner {
    label: &'static str,
    usage: wgpu::BufferUsages,
    alignment: wgpu::BufferAddress,
    chunk_size: wgpu::BufferAddress,
    chunks: Vec<Option<Chunk>>,
    pending: DeferredRanges,
    /// Debug builds: every allocated range, to catch overlaps.
    #[cfg(debug_assertions)]
    live: std::collections::BTreeMap<(usize, wgpu::BufferAddress), wgpu::BufferAddress>,
}

impl ArenaInner {
    fn release(&mut self, chunk_index: usize, range: Range<wgpu::BufferAddress>) {
        #[cfg(debug_assertions)]
        assert_eq!(
            self.live.remove(&(chunk_index, range.start)),
            Some(range.end),
            "arena: releasing a range that isn't allocated"
        );
        let Some(chunk) = self.chunks.get_mut(chunk_index).and_then(Option::as_mut) else {
            return;
        };
        chunk.used -= range.end - range.start;
        if chunk.used != 0 {
            return_range(&mut chunk.free, range);
            return;
        }
        // No other allocation (including a deferred one) still uses this chunk.
        // Avoid growing the free list of a buffer we are about to drop.
        if chunk.dedicated
            || self
                .chunks
                .iter()
                .enumerate()
                .any(|(i, c)| i != chunk_index && c.as_ref().is_some_and(|c| !c.dedicated))
        {
            self.chunks[chunk_index] = None;
        } else {
            let chunk = self.chunks[chunk_index].as_mut().expect("shared chunk");
            chunk.free.clear();
            chunk.free.push(0..chunk.buffer.size());
        }
    }
}

/// Turu: ranges of one arena waiting for the GPU, apart from its frames
/// ([`BufferArena::retire_pending`]).
#[derive(Debug)]
#[must_use = "dropped, the ranges are never reused"]
pub struct RetiredRanges(Vec<FreedRange>);

#[derive(Debug, Clone)]
pub struct BufferArena {
    inner: Arc<Mutex<ArenaInner>>,
}

/// The staging belt can hand us memory from an earlier upload. Write the
/// whole reservation, including both gaps, without an intermediate Vec.
#[inline]
fn write_padded(view: wgpu::WriteOnly<'_, [u8]>, prefix_len: usize, data: &[u8]) {
    let (mut prefix, tail) = view.split_at(prefix_len);
    let (mut payload, mut suffix) = tail.split_at(data.len());
    prefix.fill(0);
    payload.copy_from_slice(data);
    suffix.fill(0);
}

// The two reservations stay independent, with all their original padding.
// Never copy through a hole. Another live shape may occupy even a four-byte gap.
fn adjacent_size(
    vertices: &Range<u64>,
    indices: &Range<u64>,
    same_chunk: bool,
    limit: u64,
) -> Option<wgpu::BufferSize> {
    if !same_chunk || vertices.end != indices.start {
        return None;
    }
    wgpu::BufferSize::new(indices.end - vertices.start).filter(|size| size.get() <= limit)
}

fn write_geometry(
    view: wgpu::WriteOnly<'_, [u8]>,
    vertex_size: usize,
    prefix: usize,
    vertices: &[u8],
    indices: &[u8],
) {
    let (vertex_view, index_view) = view.split_at(vertex_size);
    write_padded(vertex_view, prefix, vertices);
    write_padded(index_view, 0, indices);
}

impl BufferArena {
    pub fn new(
        label: &'static str,
        usage: wgpu::BufferUsages,
        alignment: wgpu::BufferAddress,
        chunk_size: wgpu::BufferAddress,
    ) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ArenaInner {
                label,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                alignment: alignment.max(wgpu::COPY_BUFFER_ALIGNMENT),
                chunk_size,
                chunks: Vec::new(),
                pending: DeferredRanges::default(),
                #[cfg(debug_assertions)]
                live: Default::default(),
            })),
        }
    }

    /// Reserves room for `data` and records its upload into `encoder` (through
    /// `staging_belt`), so it is ordered with the draws recorded around it. (`queue.write_buffer`
    /// runs before the whole next submission, and a shared buffer is also read by commands
    /// recorded earlier: those reads and the write raced.) `None` for empty data; an error
    /// if a new chunk was needed and the GPU is out of memory.
    pub fn alloc(
        &self,
        device: &wgpu::Device,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        data: &[u8],
    ) -> Result<Option<ArenaSlice>, ArenaOutOfMemory> {
        self.alloc_at_multiple(device, staging_belt, encoder, data, 1)
    }

    /// `alloc`, with the data starting at a multiple of `multiple` bytes in the buffer (for
    /// vertices: draws can then share one binding of the whole buffer, see
    /// `CommandRenderer::render_shape`).
    pub fn alloc_at_multiple(
        &self,
        device: &wgpu::Device,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        data: &[u8],
        multiple: wgpu::BufferAddress,
    ) -> Result<Option<ArenaSlice>, ArenaOutOfMemory> {
        let slice = self.reserve(device, data.len(), multiple)?;
        if let Some(slice) = &slice {
            slice.write(staging_belt, encoder, data)?;
        }
        Ok(slice)
    }

    /// Allocate in vertex-then-index order using the ordinary first-fit policy.
    /// Only adjacent destinations share a staging write. Both slices still own
    /// their original ranges. If the index reservation fails the vertex slice
    /// drops normally before the existing out-of-memory retry.
    pub(crate) fn alloc_geometry(
        &self,
        device: &wgpu::Device,
        belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        vertices: &[u8],
        indices: &[u8],
        limit: u64,
    ) -> Result<(ArenaSlice, ArenaSlice, bool), ArenaOutOfMemory> {
        let v = self
            .reserve(
                device,
                vertices.len(),
                crate::surface::commands::VERTEX_BASE_MULTIPLE,
            )?
            .expect("nonempty vertices");
        let i = self
            .reserve(device, indices.len(), 1)?
            .expect("nonempty indices");
        if let Some(size) = adjacent_size(&v.range, &i.range, v.chunk == i.chunk, limit) {
            let mut view =
                crate::utils::try_staging_write(belt, encoder, &v.buffer, v.range.start, size)
                    .ok_or(ArenaOutOfMemory)?;
            write_geometry(
                view.slice(..),
                (v.range.end - v.range.start) as usize,
                (v.data_start - v.range.start) as usize,
                vertices,
                indices,
            );
            Ok((v, i, true))
        } else {
            v.write(belt, encoder, vertices)?;
            i.write(belt, encoder, indices)?;
            Ok((v, i, false))
        }
    }

    fn reserve(
        &self,
        device: &wgpu::Device,
        len: usize,
        multiple: wgpu::BufferAddress,
    ) -> Result<Option<ArenaSlice>, ArenaOutOfMemory> {
        if len == 0 {
            return Ok(None);
        }
        let mut inner = self.inner.lock().expect("arena lock");
        let size = (len as wgpu::BufferAddress + multiple - 1).next_multiple_of(inner.alignment);

        // First fit in an existing shared chunk. Every allocation is a multiple of the
        // alignment, so free ranges always start aligned.
        let found = inner.chunks.iter().enumerate().find_map(|(index, chunk)| {
            let chunk = chunk.as_ref()?;
            if chunk.dedicated {
                return None;
            }
            let at = chunk.free.iter().position(|r| r.end - r.start >= size)?;
            Some((index, at))
        });
        let (chunk_index, start) = match found {
            Some((index, at)) => {
                let chunk = inner.chunks[index].as_mut().expect("found above");
                let start = chunk.free[at].start;
                chunk.free[at].start += size;
                if chunk.free[at].start == chunk.free[at].end {
                    chunk.free.remove(at);
                }
                chunk.used += size;
                (index, start)
            }
            None => {
                let dedicated = size > inner.chunk_size / 2;
                let chunk_bytes = if dedicated { size } else { inner.chunk_size };
                let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(inner.label),
                    size: chunk_bytes,
                    usage: inner.usage,
                    mapped_at_creation: false,
                });
                if crate::aqw_out_of_memory(scope) {
                    return Err(ArenaOutOfMemory);
                }
                let chunk = Chunk {
                    buffer,
                    free: if dedicated {
                        vec![]
                    } else {
                        vec![size..chunk_bytes]
                    },
                    used: size,
                    dedicated,
                };
                let index = match inner.chunks.iter().position(Option::is_none) {
                    Some(index) => {
                        inner.chunks[index] = Some(chunk);
                        index
                    }
                    None => {
                        inner.chunks.push(Some(chunk));
                        inner.chunks.len() - 1
                    }
                };
                (index, 0)
            }
        };
        #[cfg(debug_assertions)]
        {
            let overlap = inner
                .live
                .range((chunk_index, 0)..(chunk_index, start + size))
                .any(|(&(_, s), &e)| s < start + size && start < e);
            assert!(
                !overlap,
                "arena: overlapping allocation at {chunk_index}:{start}+{size}"
            );
            inner.live.insert((chunk_index, start), start + size);
        }
        let buffer = inner.chunks[chunk_index]
            .as_ref()
            .expect("chunk exists")
            .buffer
            .clone();
        drop(inner);

        Ok(Some(ArenaSlice {
            buffer,
            range: start..start + size,
            data_start: start.next_multiple_of(multiple),
            chunk: chunk_index,
            arena: Arc::downgrade(&self.inner),
        }))
    }

    /// Call once per rendered frame (after submitting it): ranges freed long enough ago
    /// become reusable, and empty chunks are released.
    pub fn end_frame(&self) {
        let mut inner = self.inner.lock().expect("arena lock");
        let mut ready = inner.pending.advance();
        for (chunk, range) in ready.drain(..) {
            inner.release(chunk, range);
        }
        inner.pending.recycle(ready);
    }

    /// AQW build (Turu): whether any freed ranges are waiting in `pending`.
    pub fn has_pending(&self) -> bool {
        !self.inner.lock().expect("arena lock").pending.is_empty()
    }

    /// AQW build (Turu): drains every pending release immediately, freeing empty GPU chunks.
    ///
    /// Call only after every recorded command referencing this arena has been submitted and the
    /// GPU has finished executing them (e.g. `ActiveFrame::submit_direct` followed by
    /// `release_gpu_memory`). Needed for `aqw_trim_memory` on hidden tabs that do not render
    /// frames (and thus never call `end_frame`) as well as immediate VRAM reclamation under
    /// pressure (Sentry TURU-DESKTOP-6).
    pub fn release_all_pending(&self) -> usize {
        self.release(self.retire_pending())
    }

    /// Turu: takes what waits for its frame out of the arena, to [`BufferArena::release`] once
    /// the GPU has finished the commands recorded so far (which the caller submits). Still
    /// allocated until then: nothing else gets these ranges.
    pub fn retire_pending(&self) -> RetiredRanges {
        RetiredRanges(self.inner.lock().expect("arena lock").pending.take_all())
    }

    /// Turu: the GPU is done with `retired`: reusable from now on, and chunks left empty are freed.
    /// Answers how many ranges that was.
    pub fn release(&self, retired: RetiredRanges) -> usize {
        let mut inner = self.inner.lock().expect("arena lock");
        let count = retired.0.len();
        for (chunk, range) in retired.0 {
            inner.release(chunk, range);
        }
        count
    }

    /// (chunks, reserved bytes, used bytes), for the perf log.
    pub fn stats(&self) -> (usize, u64, u64) {
        let inner = self.inner.lock().expect("arena lock");
        let chunks = inner.chunks.iter().flatten();
        let (mut count, mut reserved, mut used) = (0, 0, 0);
        for chunk in chunks {
            count += 1;
            reserved += chunk.buffer.size();
            used += chunk.used;
        }
        (count, reserved, used)
    }
}

#[cfg(test)]
mod tests {
    use super::write_padded;

    #[test]
    fn deferred_ranges_match_four_frame_delay_across_wraps_and_idle_frames() {
        use super::DeferredRanges;
        let mut pending = DeferredRanges::default();
        let mut expected = std::collections::VecDeque::new();
        for frame in 0..40usize {
            let count = match frame {
                0 => 600,
                33.. => 0,
                _ => frame % 5,
            };
            for n in 0..count {
                let chunk = frame * 1000 + n;
                pending.push(chunk, 4..16);
                expected.push_back((frame + 4, (chunk, 4..16)));
            }
            let mut ready = pending.advance();
            for item in ready.drain(..) {
                assert_eq!(expected.pop_front(), Some((frame + 1, item)));
            }
            assert!(expected.front().is_none_or(|(due, _)| *due > frame + 1));
            pending.recycle(ready);
            assert!(
                pending
                    .slots
                    .iter()
                    .filter(|slot| slot.is_empty())
                    .all(|s| s.capacity() <= 256)
            );
        }
        assert!(expected.is_empty());
    }

    #[test]
    fn returned_ranges_coalesce_for_every_order_of_five_adjacent_blocks() {
        fn visit(free: Vec<std::ops::Range<u64>>, mask: u32) {
            if mask == 31 {
                assert_eq!(free, [0..20]);
                return;
            }
            for i in 0..5 {
                if mask & (1 << i) == 0 {
                    let mut next = free.clone();
                    super::return_range(&mut next, i * 4..i * 4 + 4);
                    assert!(next.windows(2).all(|w| w[0].end < w[1].start));
                    assert_eq!(
                        next.iter().map(|r| r.end - r.start).sum::<u64>(),
                        4 * u64::from(mask.count_ones() + 1),
                    );
                    visit(next, mask | (1 << i));
                }
            }
        }
        visit(Vec::new(), 0);
    }

    #[test]
    fn only_adjacent_shape_reservations_can_share_one_upload() {
        let fits = |i: std::ops::Range<u64>, same, limit| {
            super::adjacent_size(&(80..200), &i, same, limit).map(|n| n.get())
        };
        assert_eq!(fits(200..216, true, 136), Some(136));
        assert_eq!(fits(200..216, true, 135), None);
        assert_eq!(fits(200..216, false, 136), None);
        assert_eq!(fits(204..220, true, 256), None);
        assert_eq!(fits(64..80, true, 256), None);
    }

    #[test]
    fn one_geometry_write_matches_two_for_all_vertex_alignments() {
        for offset in (0usize..60).step_by(4) {
            let prefix = offset.next_multiple_of(60) - offset;
            for v_len in [12usize, 20, 60, 112, 2048] {
                let v_size = (v_len + 59).next_multiple_of(4);
                let vertices = vec![42; v_len];
                for i_len in [2usize, 6, 12, 256] {
                    let indices = vec![67; i_len];
                    let end = v_size + i_len.next_multiple_of(4);
                    let mut combined = vec![0xa5; end + 8];
                    let mut separate = combined.clone();
                    super::write_geometry(
                        wgpu::WriteOnly::from_mut(&mut combined[4..4 + end]),
                        v_size,
                        prefix,
                        &vertices,
                        &indices,
                    );
                    let (v, i) = separate[4..4 + end].split_at_mut(v_size);
                    write_padded(wgpu::WriteOnly::from_mut(v), prefix, &vertices);
                    write_padded(wgpu::WriteOnly::from_mut(i), 0, &indices);
                    assert_eq!(combined, separate);
                }
            }
        }
    }

    #[test]
    fn padded_upload_overwrites_reused_staging_bytes_without_touching_neighbors() {
        // All possible vertex prefixes at four-byte alignment, plus index
        // tails, uniform padding, and the two empty-gap cases.
        for prefix in (0..60).step_by(4) {
            for suffix in [0, 2, 4, 60, 252] {
                for len in [2, 6, 12, 20, 60, 1_023] {
                    let payload: Vec<u8> = (0..len).map(|i| (i * 17) as u8).collect();
                    let size = prefix + len + suffix;
                    let mut buffer = vec![0xa5; size + 2];
                    write_padded(
                        wgpu::WriteOnly::from_mut(&mut buffer[1..=size]),
                        prefix,
                        &payload,
                    );
                    let mut expected = vec![0; size + 2];
                    expected[0] = 0xa5;
                    expected[1 + prefix..1 + prefix + len].copy_from_slice(&payload);
                    expected[size + 1] = 0xa5;
                    assert_eq!(buffer, expected);
                }
            }
        }
    }
}
