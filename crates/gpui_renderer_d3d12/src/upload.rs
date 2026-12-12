//! Per-frame upload memory and the recording of uploads: the equivalent of DirectXTK12's
//! `GraphicsMemory` and D3DX12's `UpdateSubresources`.

use std::{
    mem::ManuallyDrop,
    sync::{Arc, Mutex},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use gpu_allocator::{
    MemoryLocation,
    d3d12::{
        Allocator, Resource, ResourceCategory, ResourceCreateDesc, ResourceStateOrBarrierLayout,
        ResourceType,
    },
};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_INDEX_BUFFER,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATES,
        D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
        ID3D12GraphicsCommandList, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};

/// The size of an upload area's first page.
const FIRST_PAGE_SIZE: u64 = 4 << 20;
/// Pages are whole multiples of this (the default placement alignment of a buffer).
const PAGE_GRANULARITY: u64 = 64 << 10;

/// The state [`record_buffer_upload`] leaves a buffer in: every read-only use a buffer
/// has in drawing.
pub(crate) const BUFFER_STATE_AFTER_UPLOAD: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
        | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
        | D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0,
);

/// One upload buffer, mapped for its whole life.
struct Page {
    buffer: Resource,
    /// The start of the buffer's persistent mapping.
    data: *mut u8,
    size: u64,
}

// SAFETY: `data` points into the page's own upload buffer, mapped while the page lives;
// nothing else holds it, so the page may move to another thread with its buffer.
unsafe impl Send for Page {}

/// The upload memory of one frame slot: CPU-written, GPU-read pages (`CpuToGpu`), filled
/// from the start each time the slot begins a frame. The first page is 4 MiB; a request
/// that doesn't fit adds a page of the larger of its size and twice the last page's. Pages
/// beyond the first are released when the slot begins a frame after one that did not
/// need them.
///
/// Only [`Frames`](crate::frames::Frames) makes and resets these, after the slot's fence,
/// which is what makes reusing the memory safe.
pub(crate) struct UploadArea {
    allocator: Arc<Mutex<Allocator>>,
    pages: Vec<Page>,
    /// The page being filled.
    current: usize,
    /// The first free byte in the page being filled.
    offset: u64,
}

impl UploadArea {
    /// Creates an area with its first page.
    pub(crate) fn new(allocator: Arc<Mutex<Allocator>>) -> Result<Self> {
        let mut area = Self {
            allocator,
            pages: Vec::new(),
            current: 0,
            offset: 0,
        };
        area.add_page(FIRST_PAGE_SIZE)?;
        Ok(area)
    }

    /// Reserves `size` bytes aligned to `align` (a power of two, at most 64 KiB) and
    /// returns the page's buffer, the offset in it and a pointer to the bytes, for the CPU
    /// to write and the GPU to read.
    ///
    /// The pointer is to write-combined memory: write it, never read it. It is valid, and
    /// the bytes are this caller's, until the slot's next
    /// [`Frames::begin`](crate::frames::Frames::begin), which reuses or releases the page.
    pub(crate) fn allocate(
        &mut self,
        size: u64,
        align: u64,
    ) -> Result<(ID3D12Resource, u64, *mut u8)> {
        ensure!(
            align.is_power_of_two() && align <= PAGE_GRANULARITY,
            "upload alignment {align} is not a power of two of at most {PAGE_GRANULARITY}"
        );
        let too_large = || anyhow!("an upload of {size} bytes is too large");
        loop {
            let page = &self.pages[self.current];
            let start = self
                .offset
                .checked_next_multiple_of(align)
                .ok_or_else(too_large)?;
            let end = start.checked_add(size).ok_or_else(too_large)?;
            if end <= page.size {
                self.offset = end;
                let start_index = usize::try_from(start).map_err(|_| too_large())?;
                // SAFETY: `start + size <= page.size`, so the pointer stays in the mapping.
                let data = unsafe { page.data.add(start_index) };
                return Ok((page.buffer.resource().clone(), start, data));
            }
            if self.current + 1 == self.pages.len() {
                let page_size = size
                    .max(2 * page.size)
                    .checked_next_multiple_of(PAGE_GRANULARITY)
                    .ok_or_else(too_large)?;
                self.add_page(page_size)
                    .with_context(|| format!("Growing the upload area for {size} bytes"))?;
            }
            self.current += 1;
            self.offset = 0;
        }
    }

    /// Makes the whole area free again, releasing the pages beyond the first if the frame
    /// that just finished did not need them. Only once the GPU has finished with it.
    pub(crate) fn reset(&mut self) {
        if self.current == 0 && self.pages.len() > 1 {
            let extra: Vec<Page> = self.pages.drain(1..).collect();
            self.free(extra);
        }
        self.current = 0;
        self.offset = 0;
    }

    fn add_page(&mut self, size: u64) -> Result<()> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let buffer = self
            .allocator
            .lock()
            .map_err(|_| anyhow!("the allocator's lock is poisoned"))?
            .create_resource(&ResourceCreateDesc {
                name: "upload area page",
                memory_location: MemoryLocation::CpuToGpu,
                resource_category: ResourceCategory::Buffer,
                resource_desc: &desc,
                castable_formats: &[],
                clear_value: None,
                initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                ),
                resource_type: &ResourceType::Placed,
            })
            .with_context(|| format!("Creating a {size}-byte upload page"))?;
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload heap buffer may stay mapped; the empty read range says the CPU
        // reads nothing.
        let mapped = unsafe {
            buffer
                .resource()
                .Map(0, Some(&D3D12_RANGE::default()), Some(&mut data))
        };
        let page = Page {
            buffer,
            data: data.cast(),
            size,
        };
        if let Err(error) = mapped {
            self.free(vec![page]);
            return Err(error).context("Mapping an upload page");
        }
        self.pages.push(page);
        Ok(())
    }

    fn free(&self, pages: Vec<Page>) {
        let mut allocator = match self.allocator.lock() {
            Ok(allocator) => allocator,
            Err(poisoned) => poisoned.into_inner(),
        };
        for page in pages {
            if !page.data.is_null() {
                // SAFETY: the page was mapped by `add_page`; nothing writes it any more.
                unsafe { page.buffer.resource().Unmap(0, None) };
            }
            if let Err(error) = allocator.free_resource(page.buffer) {
                log::warn!("Freeing an upload page: {error}");
            }
        }
    }

    /// How many pages the area holds.
    #[cfg(test)]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Bytes reserved since the last reset, alignment included, across pages.
    #[cfg(test)]
    pub(crate) fn used(&self) -> u64 {
        self.pages[..self.current]
            .iter()
            .map(|page| page.size)
            .sum::<u64>()
            + self.offset
    }
}

impl Drop for UploadArea {
    /// Frees the pages. The owner has waited for the GPU to finish with them.
    fn drop(&mut self) {
        let pages = std::mem::take(&mut self.pages);
        self.free(pages);
    }
}

/// Records an upload of `data` into the buffer `dst` at `offset`: copies `data` into the
/// upload area and records the copy, with the transitions from `state_before` to the copy
/// and from the copy to [`BUFFER_STATE_AFTER_UPLOAD`].
///
/// `state_before` is the buffer's state when the command list runs. Buffers decay to the
/// common state at the end of each `ExecuteCommandLists`, so a buffer written in an
/// earlier frame is in `D3D12_RESOURCE_STATE_COMMON`. Empty `data` records nothing.
pub(crate) fn record_buffer_upload(
    list: &ID3D12GraphicsCommandList,
    area: &mut UploadArea,
    dst: &ID3D12Resource,
    state_before: D3D12_RESOURCE_STATES,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let size = data.len() as u64;
    let (src, src_offset, mapped) = area.allocate(size, 16)?;
    // SAFETY: `allocate` reserved `data.len()` bytes at `mapped` for this upload.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, data.len()) };
    // SAFETY: valid resources; the barriers borrow `dst` (`transition`'s contract) only
    // for the calls they are passed to, and are never unwrapped.
    unsafe {
        if state_before != D3D12_RESOURCE_STATE_COPY_DEST {
            list.ResourceBarrier(&[transition(
                dst,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        list.CopyBufferRegion(dst, offset, &src, src_offset, size);
        list.ResourceBarrier(&[transition(
            dst,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            BUFFER_STATE_AFTER_UPLOAD,
        )]);
    }
    Ok(())
}

/// Records an upload of `data` into a box of one subresource of the texture `dst`: the
/// box at `offset` (x, y, z) of `extent` (width, height, depth), from rows of
/// `bytes_per_row` bytes (`data`'s row `r` of slice `z` starts at
/// `(z × rows + r) × bytes_per_row`). Copies the rows into the upload area in the GPU's
/// layout (`GetCopyableFootprints`: rows 256-byte aligned, placed 512-byte aligned) and
/// records the copy, with the transitions from `state_before` to the copy and from the copy
/// to `D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE`, for that subresource only.
///
/// Fails, recording nothing, when `bytes_per_row` is less than a row of the box or `data`
/// is shorter than `bytes_per_row` × the box's rows.
#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of D3DX12's UpdateSubresources for one box"
)]
pub(crate) fn record_texture_upload(
    list: &ID3D12GraphicsCommandList,
    area: &mut UploadArea,
    dst: &ID3D12Resource,
    state_before: D3D12_RESOURCE_STATES,
    subresource: u32,
    offset: (u32, u32, u32),
    extent: (u32, u32, u32),
    bytes_per_row: u32,
    data: &[u8],
) -> Result<()> {
    let (width, height, depth) = extent;
    ensure!(
        width > 0 && height > 0 && depth > 0,
        "an upload of an empty box {width} × {height} × {depth}"
    );
    // SAFETY: plain COM call on a valid resource.
    let mut desc = unsafe { dst.GetDesc() };
    ensure!(
        desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER,
        "record_texture_upload into a buffer"
    );
    desc.Width = width.into();
    desc.Height = height;
    desc.DepthOrArraySize = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u16::try_from(depth).context("upload depth")?
    } else {
        ensure!(
            depth == 1,
            "a depth of {depth} for a texture that is not 3D"
        );
        1
    };
    desc.MipLevels = 1;
    desc.Alignment = 0;
    let device: ID3D12Device = {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain COM call on a valid resource; `device` receives the device.
        unsafe { dst.GetDevice(&mut device) }.context("Getting the texture's device")?;
        device.context("the texture has no device")?
    };
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_size = 0u64;
    let mut total = 0u64;
    // SAFETY: `desc` describes one subresource; the outputs are sized for it.
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut layout),
            Some(&mut rows),
            Some(&mut row_size),
            Some(&mut total),
        );
    }
    if total == u64::MAX {
        bail!(
            "no copyable footprint for a {width} × {height} × {depth} box of {:?}",
            desc.Format
        );
    }
    ensure!(
        u64::from(bytes_per_row) >= row_size,
        "bytes_per_row {bytes_per_row} is less than a row of the box ({row_size} bytes)"
    );
    let all_rows = u64::from(rows) * u64::from(depth);
    let needed = u64::from(bytes_per_row) * all_rows;
    ensure!(
        data.len() as u64 >= needed,
        "{} bytes don't cover {all_rows} rows of {bytes_per_row} bytes",
        data.len()
    );
    debug_assert_eq!(
        layout.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        0
    );

    let (src, src_offset, mapped) =
        area.allocate(total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into())?;
    let pitch = layout.Footprint.RowPitch as usize;
    let (rows, row_size, bytes_per_row) =
        (rows as usize, row_size as usize, bytes_per_row as usize);
    for slice in 0..depth as usize {
        for row in 0..rows {
            let index = slice * rows + row;
            let source = &data[index * bytes_per_row..][..row_size];
            // SAFETY: `allocate` reserved `total` bytes at `mapped`, which hold `depth`
            // slices of `rows` rows of `pitch` bytes, each row at least `row_size`.
            unsafe {
                std::ptr::copy_nonoverlapping(source.as_ptr(), mapped.add(index * pitch), row_size);
            }
        }
    }
    layout.Offset = src_offset;
    // SAFETY: valid resources; the copy locations and barriers borrow them (the helpers'
    // contract) only for the calls they are passed to, and are never unwrapped.
    unsafe {
        if state_before != D3D12_RESOURCE_STATE_COPY_DEST {
            list.ResourceBarrier(&[transition(
                dst,
                subresource,
                state_before,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        list.CopyTextureRegion(
            &subresource_index(dst, subresource),
            offset.0,
            offset.1,
            offset.2,
            &placed_footprint(&src, layout),
            None,
        );
        list.ResourceBarrier(&[transition(
            dst,
            subresource,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);
    }
    Ok(())
}

/// Copies the interface pointer of `resource` into the `ManuallyDrop` field the `windows`
/// crate keeps it in, without a reference count.
///
/// # Safety
///
/// The result must not outlive `resource`, and must never be taken out of its
/// `ManuallyDrop` and dropped (that would release a reference never added).
unsafe fn borrow(resource: &ID3D12Resource) -> ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: `Option<ID3D12Resource>` has the layout of the interface pointer; the
    // caller keeps the copy in `ManuallyDrop`, never released, and within `resource`'s
    // life, so the count stays balanced.
    unsafe { std::mem::transmute_copy(resource) }
}

/// A transition barrier of `subresource` of `resource`, which it holds without a
/// reference count.
///
/// # Safety
///
/// As [`borrow`]: use the barrier only while `resource` lives (pass it straight to
/// `ResourceBarrier`), and never take `pResource` out of its `ManuallyDrop`.
pub(crate) unsafe fn transition(
    resource: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the caller's contract is `borrow`'s.
                pResource: unsafe { borrow(resource) },
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A copy location of `subresource` of the texture `resource`, which it holds without a
/// reference count.
///
/// # Safety
///
/// As [`borrow`]: use the location only while `resource` lives (pass it straight to
/// `CopyTextureRegion`), and never take `pResource` out of its `ManuallyDrop`.
pub(crate) unsafe fn subresource_index(
    resource: &ID3D12Resource,
    subresource: u32,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the caller's contract is `borrow`'s.
        pResource: unsafe { borrow(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    }
}

/// A copy location of texels laid out by `footprint` in the buffer `resource`, which it
/// holds without a reference count.
///
/// # Safety
///
/// As [`borrow`]: use the location only while `resource` lives (pass it straight to
/// `CopyTextureRegion`), and never take `pResource` out of its `ManuallyDrop`.
pub(crate) unsafe fn placed_footprint(
    resource: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the caller's contract is `borrow`'s.
        pResource: unsafe { borrow(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{devices::Devices, frames::Frames};
    use gpu_allocator::d3d12::{
        Resource, ResourceCategory, ResourceCreateDesc, ResourceStateOrBarrierLayout, ResourceType,
    };
    use windows::Win32::Graphics::{
        Direct3D12::{
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        },
        Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
    };

    /// Creates a buffer of `size` bytes in `location`, in `state`.
    pub(crate) fn buffer(
        devices: &Devices,
        size: u64,
        location: MemoryLocation,
        state: D3D12_RESOURCE_STATES,
    ) -> Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        create(devices, &desc, location, ResourceCategory::Buffer, state)
    }

    /// Creates a `width` × `height` RGBA8 texture in default memory, in the common state.
    fn texture(devices: &Devices, width: u32, height: u32) -> Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width.into(),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        create(
            devices,
            &desc,
            MemoryLocation::GpuOnly,
            ResourceCategory::OtherTexture,
            D3D12_RESOURCE_STATE_COMMON,
        )
    }

    fn create(
        devices: &Devices,
        desc: &D3D12_RESOURCE_DESC,
        location: MemoryLocation,
        category: ResourceCategory,
        state: D3D12_RESOURCE_STATES,
    ) -> Resource {
        devices
            .allocator
            .lock()
            .unwrap()
            .create_resource(&ResourceCreateDesc {
                name: "test resource",
                memory_location: location,
                resource_category: category,
                resource_desc: desc,
                castable_formats: &[],
                clear_value: None,
                initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(state),
                resource_type: &ResourceType::Placed,
            })
            .unwrap()
    }

    /// Frees resources made by [`buffer`] and [`texture`].
    pub(crate) fn free(devices: &Devices, resources: impl IntoIterator<Item = Resource>) {
        let mut allocator = devices.allocator.lock().unwrap();
        for resource in resources {
            allocator.free_resource(resource).unwrap();
        }
    }

    /// The first `size` bytes of a readback buffer.
    pub(crate) fn read(buffer: &Resource, size: usize) -> Vec<u8> {
        let mut data = std::ptr::null_mut();
        // SAFETY: a readback buffer of at least `size` bytes, mapped for the copy only.
        unsafe {
            buffer.resource().Map(0, None, Some(&mut data)).unwrap();
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            buffer.resource().Unmap(0, Some(&D3D12_RANGE::default()));
            bytes
        }
    }

    /// Records a copy of `size` bytes of `src`, in `state`, into the readback buffer
    /// `dst`, leaving `src` in `state`.
    pub(crate) fn record_buffer_readback(
        list: &ID3D12GraphicsCommandList,
        src: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        dst: &ID3D12Resource,
        size: u64,
    ) {
        // SAFETY: valid resources of at least `size` bytes; the barriers borrow `src`
        // for the calls only.
        unsafe {
            list.ResourceBarrier(&[transition(
                src,
                ALL,
                state,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(dst, 0, src, 0, size);
            list.ResourceBarrier(&[transition(
                src,
                ALL,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                state,
            )]);
        }
    }

    const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    const LEFT_IN: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
            | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
            | D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0,
    );

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|index| (index as u8).wrapping_mul(31).wrapping_add(seed) ^ (index >> 11) as u8)
            .collect()
    }

    #[test]
    fn upload_larger_than_the_area_grows_it() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let size = 9 << 20;
        let data = pattern(size, 7);
        let target = buffer(
            &devices,
            size as u64,
            MemoryLocation::GpuOnly,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let readback = buffer(
            &devices,
            size as u64,
            MemoryLocation::GpuToCpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        assert_eq!(frames.begin().unwrap().0, 0);
        let (list, area) = frames.recording();
        assert_eq!(area.page_count(), 1);
        record_buffer_upload(
            list,
            area,
            target.resource(),
            D3D12_RESOURCE_STATE_COMMON,
            0,
            &data,
        )
        .unwrap();
        assert_eq!(area.page_count(), 2);
        record_buffer_readback(
            list,
            target.resource(),
            LEFT_IN,
            readback.resource(),
            size as u64,
        );
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
        assert!(
            read(&readback, size) == data,
            "the 9 MiB upload read back differently"
        );

        // Slot 0's next frame needs only the first page, the one after releases the rest.
        for (slot, pages) in [(1, 1), (0, 2), (1, 1), (0, 1)] {
            assert_eq!(frames.begin().unwrap().0, slot);
            let (list, area) = frames.recording();
            assert_eq!(area.page_count(), pages, "slot {slot}");
            record_buffer_upload(
                list,
                area,
                target.resource(),
                D3D12_RESOURCE_STATE_COMMON,
                0,
                &data[..256],
            )
            .unwrap();
            frames.submit(&devices.queue).unwrap();
        }
        frames.wait_idle().unwrap();
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        drop(frames);
        free(&devices, [target, readback]);
    }

    #[test]
    fn texture_upload_round_trips_with_unaligned_rows() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let (width, height) = (37u32, 5u32);
        let bytes_per_row = width * 4;
        let data = pattern((bytes_per_row * height) as usize, 3);
        let target = texture(&devices, width, height);
        let readback = buffer(
            &devices,
            u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT * height),
            MemoryLocation::GpuToCpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        frames.begin().unwrap();
        let (list, area) = frames.recording();
        record_texture_upload(
            list,
            area,
            target.resource(),
            D3D12_RESOURCE_STATE_COMMON,
            0,
            (0, 0, 0),
            (width, height, 1),
            bytes_per_row,
            &data,
        )
        .unwrap();
        let list = frames.command_list();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Width: width,
                Height: height,
                Depth: 1,
                RowPitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            },
        };
        // SAFETY: valid resources; the copy locations and barriers borrow them for the
        // calls only.
        unsafe {
            list.ResourceBarrier(&[transition(
                target.resource(),
                0,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &placed_footprint(readback.resource(), footprint),
                0,
                0,
                0,
                &subresource_index(target.resource(), 0),
                None,
            );
        }
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();

        let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
        let read = read(&readback, pitch * height as usize);
        for row in 0..height as usize {
            let row_bytes = bytes_per_row as usize;
            assert_eq!(
                read[row * pitch..][..row_bytes],
                data[row * row_bytes..][..row_bytes],
                "row {row}"
            );
        }
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        drop(frames);
        free(&devices, [target, readback]);
    }

    #[test]
    fn texture_upload_refuses_data_that_does_not_cover_whole_rows() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let target = texture(&devices, 37, 5);
        let data = vec![0u8; 148 * 5];

        frames.begin().unwrap();
        let (list, area) = frames.recording();
        let upload = |area: &mut UploadArea, bytes_per_row, data: &[u8]| {
            record_texture_upload(
                list,
                area,
                target.resource(),
                D3D12_RESOURCE_STATE_COMMON,
                0,
                (0, 0, 0),
                (37, 5, 1),
                bytes_per_row,
                data,
            )
        };
        let short_rows = upload(area, 144, &data).unwrap_err();
        assert!(
            short_rows.to_string().contains("bytes_per_row"),
            "{short_rows:#}"
        );
        let short_data = upload(area, 148, &data[..148 * 5 - 1]).unwrap_err();
        assert!(short_data.to_string().contains("rows"), "{short_data:#}");
        assert_eq!(area.used(), 0, "a refused upload takes no space");
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        drop(frames);
        free(&devices, [target]);
    }

    #[test]
    fn writing_a_buffer_the_previous_frame_reads_keeps_that_frame_intact() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let size = 4096;
        let (old, new) = (pattern(size, 1), pattern(size, 2));
        let target = buffer(
            &devices,
            size as u64,
            MemoryLocation::GpuOnly,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let readbacks = [0, 1].map(|_| {
            buffer(
                &devices,
                size as u64,
                MemoryLocation::GpuToCpu,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
        });

        // Frame A, then frame B with no wait between: buffers decay to the common state
        // once a frame's command lists finish.
        for (frame, data) in [&old, &new].into_iter().enumerate() {
            assert_eq!(frames.begin().unwrap().0, frame);
            let (list, area) = frames.recording();
            record_buffer_upload(
                list,
                area,
                target.resource(),
                D3D12_RESOURCE_STATE_COMMON,
                0,
                data,
            )
            .unwrap();
            record_buffer_readback(
                list,
                target.resource(),
                LEFT_IN,
                readbacks[frame].resource(),
                size as u64,
            );
            frames.submit(&devices.queue).unwrap();
        }
        frames.wait_idle().unwrap();

        assert!(
            read(&readbacks[0], size) == old,
            "frame A saw frame B's bytes"
        );
        assert!(read(&readbacks[1], size) == new, "frame B lost its bytes");
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        drop(frames);
        let [a, b] = readbacks;
        free(&devices, [target, a, b]);
    }

    #[test]
    fn allocations_are_aligned_and_refuse_bad_alignments() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        frames.begin().unwrap();
        let (_, area) = frames.recording();
        let (_, first, _) = area.allocate(3, 1).unwrap();
        let (_, second, _) = area.allocate(16, 512).unwrap();
        assert_eq!((first, second), (0, 512));
        assert!(area.allocate(16, 3).is_err());
        assert!(area.allocate(u64::MAX, 4).is_err());
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
    }
}
