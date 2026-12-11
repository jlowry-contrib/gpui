//! The upload area of a frame slot: host-visible memory that `write_buffer` and
//! `write_image` copy their data into, and from which the slot's command buffer copies it
//! to the destination, between synchronization2 barriers.
//!
//! The area is sub-allocated linearly through a frame and reset once the slot's fence has
//! signalled. A frame that needs more than it holds moves it to a larger buffer; the old
//! one is kept until the slot's fence (`FrameSlots`).
use anyhow::{Context as _, Result, ensure};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use std::sync::{Arc, Mutex, PoisonError};

use crate::VulkanContext;
use crate::frame::Kept;

/// The size of a new upload area.
pub(crate) const INITIAL_UPLOAD_CAPACITY: vk::DeviceSize = 1 << 20;

/// The buffer offset of an image copy must be a multiple of the format's texel block size,
/// which can't be read from a `vk::Image`. An uncompressed format's texel is 1, 2, 3, 4, 6,
/// 8, 12, 16, 24 or 32 bytes; 96 is the least common multiple of them all.
const IMAGE_COPY_OFFSET_ALIGNMENT: vk::DeviceSize = 96;

/// The alignment of an image copy's staged data: a multiple both of every uncompressed
/// texel size and of the area's own `alignment` (`optimalBufferCopyOffsetAlignment`, at
/// least 4), which need not divide 96.
fn image_copy_alignment(alignment: vk::DeviceSize) -> vk::DeviceSize {
    fn gcd(a: vk::DeviceSize, b: vk::DeviceSize) -> vk::DeviceSize {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let alignment = alignment.max(1);
    alignment / gcd(alignment, IMAGE_COPY_OFFSET_ALIGNMENT) * IMAGE_COPY_OFFSET_ALIGNMENT
}

/// One frame slot's upload area. Drop it only once the GPU has finished every command
/// buffer that copied from it.
pub(crate) struct UploadArea {
    device: ash::Device,
    allocator: Arc<Mutex<Allocator>>,
    /// `optimalBufferCopyOffsetAlignment`, and at least 4.
    alignment: vk::DeviceSize,
    current: UploadBuffer,
    /// Bytes of `current` used in this frame.
    used: vk::DeviceSize,
    /// Buffers this frame grew away from, which earlier copies of the frame still read.
    retired: Vec<UploadBuffer>,
    /// Values handed in to keep until the fence of the next frame submitted from this slot.
    kept: Vec<Kept>,
}

impl UploadArea {
    pub(crate) fn new(context: &VulkanContext) -> Result<Self> {
        // SAFETY: the physical device belongs to the context's instance.
        let limits = unsafe {
            context
                .instance()
                .get_physical_device_properties(context.physical_device())
        }
        .limits;
        let device = context.device().clone();
        let allocator = context.allocator();
        let current = UploadBuffer::new(&device, &allocator, INITIAL_UPLOAD_CAPACITY)?;
        Ok(Self {
            device,
            allocator,
            alignment: limits.optimal_buffer_copy_offset_alignment.max(4),
            current,
            used: 0,
            retired: Vec::new(),
            kept: Vec::new(),
        })
    }

    /// Starts the area again from offset 0. Call it only once the slot's fence has
    /// signalled: the GPU has then finished every copy out of it. Values handed to
    /// `keep_until_fence` stay: a frame that was never submitted carries them to the next.
    pub(crate) fn reset(&mut self) {
        self.used = 0;
        self.retired.clear();
    }

    /// The size of the buffer the area copies from now, for tests.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> vk::DeviceSize {
        self.current.size
    }

    /// Bytes used in this frame, for tests.
    #[cfg(test)]
    pub(crate) fn used(&self) -> vk::DeviceSize {
        self.used
    }

    /// Takes the buffers this frame grew away from, to keep until the slot's fence.
    pub(crate) fn take_retired(&mut self) -> Vec<UploadBuffer> {
        std::mem::take(&mut self.retired)
    }

    /// Keeps `value` alive until the fence of the frame this area's slot submits next, and
    /// so (by queue order) until every frame submitted before it has finished too.
    pub(crate) fn keep_until_fence(&mut self, value: Kept) {
        self.kept.push(value);
    }

    /// Takes the values handed to `keep_until_fence`, to keep until the slot's fence.
    pub(crate) fn take_kept(&mut self) -> Vec<Kept> {
        std::mem::take(&mut self.kept)
    }

    /// Copies `data` to `offset` in `buffer`, recording the copy into `cmd`. The copy is
    /// ordered after every earlier command on the queue, and the buffer is left readable by
    /// vertex input, index input and every shader stage.
    pub(crate) fn write_buffer(
        &mut self,
        cmd: vk::CommandBuffer,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let (source, source_offset) = self.stage(data, self.alignment)?;
        let size = data.len() as vk::DeviceSize;
        let barrier = vk::BufferMemoryBarrier2::default()
            .buffer(buffer)
            .offset(offset)
            .size(size);
        let before = [barrier
            .src_stage_mask(BEFORE_STAGES)
            .src_access_mask(BEFORE_ACCESS)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let after = [barrier
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(AFTER_STAGES)
            .dst_access_mask(AFTER_ACCESS)];
        let region = vk::BufferCopy {
            src_offset: source_offset,
            dst_offset: offset,
            size,
        };
        // SAFETY: `cmd` is recording on this device, `source` stays alive until the slot's
        // fence, and the barriers order the copy against every other use of `buffer`.
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&before),
            );
            self.device.cmd_copy_buffer(cmd, source, buffer, &[region]);
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&after),
            );
        }
        Ok(())
    }

    /// Copies `data` into `extent` texels at `offset` of `image`'s `subresource`, recording
    /// the copy into `cmd`. `old_layout` is the layout the subresource is in now
    /// (`UNDEFINED` only when the whole subresource is written); it is left in
    /// `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// `data` holds the rows of every depth slice and array layer in turn, each row
    /// starting `bytes_per_row` after the last, which must be a multiple of the texel size.
    /// Uncompressed formats only.
    pub(crate) fn write_image(
        &mut self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        subresource: vk::ImageSubresourceLayers,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<()> {
        ensure!(
            extent.width > 0 && extent.height > 0 && extent.depth > 0,
            "an image write of {extent:?} texels is empty"
        );
        ensure!(
            subresource.layer_count > 0 && subresource.layer_count != vk::REMAINING_ARRAY_LAYERS,
            "an image write needs an explicit layer count"
        );
        ensure!(bytes_per_row > 0, "an image write needs bytes_per_row");
        let layers = u64::from(subresource.layer_count);
        let slices = u64::from(extent.depth);
        let rows = u64::from(extent.height);
        let length = u64::from(bytes_per_row) * rows * slices * layers;
        ensure!(
            data.len() as u64 >= length,
            "an image write of {rows} rows by {slices} slices by {layers} layers at \
             {bytes_per_row} bytes per row needs {length} bytes, and has {}",
            data.len()
        );
        let (source, source_offset) = self.stage(
            &data[..length as usize],
            image_copy_alignment(self.alignment),
        )?;

        // One region per row: a region's `bufferRowLength` counts texels, and the texel size
        // can't be read from the image.
        let mut regions = Vec::with_capacity(length as usize / bytes_per_row as usize);
        for layer in 0..subresource.layer_count {
            for z in 0..extent.depth {
                for y in 0..extent.height {
                    let row = (u64::from(layer) * slices + u64::from(z)) * rows + u64::from(y);
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(source_offset + row * u64::from(bytes_per_row))
                            .image_subresource(vk::ImageSubresourceLayers {
                                base_array_layer: subresource.base_array_layer + layer,
                                layer_count: 1,
                                ..subresource
                            })
                            .image_offset(vk::Offset3D {
                                x: offset.x,
                                y: offset.y + y as i32,
                                z: offset.z + z as i32,
                            })
                            .image_extent(vk::Extent3D {
                                width: extent.width,
                                height: 1,
                                depth: 1,
                            }),
                    );
                }
            }
        }

        let barrier = vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: subresource.aspect_mask,
                base_mip_level: subresource.mip_level,
                level_count: 1,
                base_array_layer: subresource.base_array_layer,
                layer_count: subresource.layer_count,
            });
        let before = [barrier
            .src_stage_mask(BEFORE_STAGES)
            .src_access_mask(BEFORE_ACCESS)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)];
        let after = [barrier
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(AFTER_STAGES)
            .dst_access_mask(AFTER_ACCESS)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        // SAFETY: `cmd` is recording on this device, `source` stays alive until the slot's
        // fence, the regions lie inside the staged data, and the barriers order the copy
        // against every other use of the subresource and move it through the layouts.
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&before),
            );
            self.device.cmd_copy_buffer_to_image(
                cmd,
                source,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&after),
            );
        }
        Ok(())
    }

    /// Copies `data` into the area at the next offset aligned to `alignment`, growing the
    /// area when it doesn't fit, and returns the buffer and offset it went to.
    fn stage(
        &mut self,
        data: &[u8],
        alignment: vk::DeviceSize,
    ) -> Result<(vk::Buffer, vk::DeviceSize)> {
        let size = data.len() as vk::DeviceSize;
        let start = self.used.next_multiple_of(alignment);
        let start = if start + size <= self.current.size {
            start
        } else {
            let capacity = (self.current.size * 2).max(size.next_power_of_two());
            let grown = UploadBuffer::new(&self.device, &self.allocator, capacity)?;
            self.retired
                .push(std::mem::replace(&mut self.current, grown));
            0
        };
        let mapped = self
            .current
            .allocation
            .as_mut()
            .and_then(Allocation::mapped_slice_mut)
            .context("the upload area isn't mapped")?;
        mapped[start as usize..(start + size) as usize].copy_from_slice(data);
        self.used = start + size;
        Ok((self.current.buffer, start))
    }
}

/// Before a copy: wait for every earlier command, and make its writes visible.
const BEFORE_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ALL_COMMANDS;
const BEFORE_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);
/// After a copy: its writes visible to vertex input, index input and every shader stage.
const AFTER_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | vk::PipelineStageFlags2::INDEX_INPUT.as_raw()
        | vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw(),
);
const AFTER_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::VERTEX_ATTRIBUTE_READ.as_raw()
        | vk::AccessFlags2::INDEX_READ.as_raw()
        | vk::AccessFlags2::UNIFORM_READ.as_raw()
        | vk::AccessFlags2::SHADER_READ.as_raw(),
);

/// A host-visible, coherent buffer the GPU copies from, freed on drop.
pub(crate) struct UploadBuffer {
    device: ash::Device,
    allocator: Arc<Mutex<Allocator>>,
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: vk::DeviceSize,
}

impl UploadBuffer {
    fn new(
        device: &ash::Device,
        allocator: &Arc<Mutex<Allocator>>,
        size: vk::DeviceSize,
    ) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid create info on a live device.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.context("creating an upload buffer")?;
        // From here on, `Drop` destroys the buffer and frees the allocation on any error.
        let mut upload = Self {
            device: device.clone(),
            allocator: Arc::clone(allocator),
            buffer,
            allocation: None,
            size,
        };
        // SAFETY: the buffer was just created on this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocation = allocator
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .allocate(&AllocationCreateDesc {
                name: "gpui upload area",
                requirements,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .context("allocating an upload buffer")?;
        let allocation = upload.allocation.insert(allocation);
        // SAFETY: the allocation meets the buffer's requirements, and is freed only after
        // the buffer is destroyed.
        unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset()) }
            .context("binding an upload buffer's memory")?;
        Ok(upload)
    }
}

impl Drop for UploadBuffer {
    fn drop(&mut self) {
        // SAFETY: the owner drops an upload buffer only once the GPU has finished copying
        // from it (after its slot's fence, or after the device has gone idle).
        unsafe { self.device.destroy_buffer(self.buffer, None) };
        if let Some(allocation) = self.allocation.take()
            && let Err(error) = self
                .allocator
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .free(allocation)
        {
            log::error!("freeing an upload buffer: {error}");
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::frame::FrameSlots;
    use crate::vulkan_context::assert_no_validation_errors;
    use gpu_allocator::MemoryLocation;
    use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
    use std::sync::{Arc, Mutex};

    /// A buffer or image a test allocates, freed on drop (before the context).
    pub(crate) struct TestMemory {
        device: ash::Device,
        allocator: Arc<Mutex<Allocator>>,
        buffer: vk::Buffer,
        image: vk::Image,
        allocation: Option<Allocation>,
    }

    impl TestMemory {
        pub(crate) fn buffer(
            context: &VulkanContext,
            size: vk::DeviceSize,
            usage: vk::BufferUsageFlags,
            location: MemoryLocation,
        ) -> Self {
            let device = context.device().clone();
            let info = vk::BufferCreateInfo::default().size(size).usage(usage);
            // SAFETY: a valid create info on a live device.
            let buffer = unsafe { device.create_buffer(&info, None) }.expect("test buffer");
            // SAFETY: the buffer was just created on this device.
            let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
            let mut memory = Self::allocate(context, device, requirements, true, location);
            memory.buffer = buffer;
            let allocation = memory.allocation.as_ref().expect("allocated");
            // SAFETY: the allocation meets the buffer's requirements and outlives it.
            unsafe {
                memory
                    .device
                    .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
            }
            .expect("binding test buffer memory");
            memory
        }

        /// A 2D `R8G8B8A8_UNORM` image, for copies in and out.
        pub(crate) fn image(context: &VulkanContext, width: u32, height: u32) -> Self {
            Self::image_with_format(context, vk::Format::R8G8B8A8_UNORM, width, height)
        }

        /// A 2D image of `format`, for copies in and out.
        pub(crate) fn image_with_format(
            context: &VulkanContext,
            format: vk::Format,
            width: u32,
            height: u32,
        ) -> Self {
            let device = context.device().clone();
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                )
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: a valid create info on a live device.
            let image = unsafe { device.create_image(&info, None) }.expect("test image");
            // SAFETY: the image was just created on this device.
            let requirements = unsafe { device.get_image_memory_requirements(image) };
            let mut memory = Self::allocate(
                context,
                device,
                requirements,
                false,
                MemoryLocation::GpuOnly,
            );
            memory.image = image;
            let allocation = memory.allocation.as_ref().expect("allocated");
            // SAFETY: the allocation meets the image's requirements and outlives it.
            unsafe {
                memory
                    .device
                    .bind_image_memory(image, allocation.memory(), allocation.offset())
            }
            .expect("binding test image memory");
            memory
        }

        fn allocate(
            context: &VulkanContext,
            device: ash::Device,
            requirements: vk::MemoryRequirements,
            linear: bool,
            location: MemoryLocation,
        ) -> Self {
            let allocator = context.allocator();
            let allocation = allocator
                .lock()
                .expect("allocator")
                .allocate(&AllocationCreateDesc {
                    name: "test",
                    requirements,
                    location,
                    linear,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .expect("test allocation");
            Self {
                device,
                allocator,
                buffer: vk::Buffer::null(),
                image: vk::Image::null(),
                allocation: Some(allocation),
            }
        }

        pub(crate) fn vk_buffer(&self) -> vk::Buffer {
            self.buffer
        }

        pub(crate) fn vk_image(&self) -> vk::Image {
            self.image
        }

        pub(crate) fn mapped(&self) -> &[u8] {
            self.allocation
                .as_ref()
                .and_then(Allocation::mapped_slice)
                .expect("host-visible test memory")
        }
    }

    impl Drop for TestMemory {
        fn drop(&mut self) {
            // SAFETY: the tests wait for their frames before dropping; null handles are
            // ignored.
            unsafe {
                self.device.destroy_buffer(self.buffer, None);
                self.device.destroy_image(self.image, None);
            }
            if let Some(allocation) = self.allocation.take() {
                self.allocator
                    .lock()
                    .expect("allocator")
                    .free(allocation)
                    .expect("freeing test memory");
            }
        }
    }

    /// Copies `size` bytes of `buffer` from `offset` back to the host, in a frame of its own.
    pub(crate) fn read_buffer(
        context: &VulkanContext,
        slots: &mut FrameSlots,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) -> Vec<u8> {
        let readback = TestMemory::buffer(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        );
        let device = context.device();
        let frame = slots.begin().expect("begin");
        let cmd = frame.command_buffer;
        to_copy_source(device, cmd, None);
        let region = vk::BufferCopy {
            src_offset: offset,
            dst_offset: 0,
            size,
        };
        // SAFETY: both buffers are live, sized for the region, and ordered by the barrier.
        unsafe { device.cmd_copy_buffer(cmd, buffer, readback.vk_buffer(), &[region]) };
        to_host(device, cmd);
        slots.submit(&[], &[]).expect("submit");
        slots.wait_idle().expect("wait");
        readback.mapped().to_vec()
    }

    /// Copies a whole `R8G8B8A8_UNORM` image, in `SHADER_READ_ONLY_OPTIMAL`, back to the
    /// host, tightly packed.
    pub(crate) fn read_image(
        context: &VulkanContext,
        slots: &mut FrameSlots,
        image: vk::Image,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        read_image_texels(context, slots, image, width, height, 4)
    }

    /// [`read_image`] for a format of `texel_size` bytes a texel.
    fn read_image_texels(
        context: &VulkanContext,
        slots: &mut FrameSlots,
        image: vk::Image,
        width: u32,
        height: u32,
        texel_size: u64,
    ) -> Vec<u8> {
        let size = u64::from(width) * u64::from(height) * texel_size;
        let readback = TestMemory::buffer(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        );
        let device = context.device();
        let frame = slots.begin().expect("begin");
        let cmd = frame.command_buffer;
        to_copy_source(device, cmd, Some(image));
        let region = vk::BufferImageCopy::default()
            .image_subresource(color_layer())
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        // SAFETY: the image is in TRANSFER_SRC_OPTIMAL after the barrier, and the buffer
        // holds the whole image.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.vk_buffer(),
                &[region],
            )
        };
        to_host(device, cmd);
        slots.submit(&[], &[]).expect("submit");
        slots.wait_idle().expect("wait");
        readback.mapped().to_vec()
    }

    pub(crate) fn color_layer() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        }
    }

    /// Orders a copy out after everything before; moves `image` from
    /// `SHADER_READ_ONLY_OPTIMAL` to `TRANSFER_SRC_OPTIMAL`.
    fn to_copy_source(device: &ash::Device, cmd: vk::CommandBuffer, image: Option<vk::Image>) {
        let memory = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let images: Vec<_> = image
            .into_iter()
            .map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
            })
            .collect();
        let dependency = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .image_memory_barriers(&images);
        // SAFETY: `cmd` is recording, and the image (if any) is live.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    }

    /// Makes a copy's writes visible to the host.
    fn to_host(device: &ash::Device, cmd: vk::CommandBuffer) {
        let memory = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dependency = vk::DependencyInfo::default().memory_barriers(&memory);
        // SAFETY: `cmd` is recording.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    }

    fn device_buffer(context: &VulkanContext, size: vk::DeviceSize) -> TestMemory {
        TestMemory::buffer(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::GpuOnly,
        )
    }

    #[test]
    fn a_buffer_write_is_visible_after_the_submit() -> anyhow::Result<()> {
        let context = VulkanContext::new(None, false)?;
        {
            let mut slots = FrameSlots::new(&context)?;
            let target = device_buffer(&context, 16);
            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            frame
                .uploads
                .write_buffer(cmd, target.vk_buffer(), 8, &[1, 2, 3, 4])?;
            slots.submit(&[], &[])?;
            slots.wait_idle()?;
            let bytes = read_buffer(&context, &mut slots, target.vk_buffer(), 0, 16);
            assert_eq!(bytes[8..12], [1, 2, 3, 4]);
        }
        assert_no_validation_errors(context);
        Ok(())
    }

    #[test]
    fn an_image_write_lands_in_its_region_and_leaves_the_image_readable() -> anyhow::Result<()> {
        const BACKGROUND: [u8; 4] = [10, 20, 30, 255];
        const PATCH: [u8; 4] = [200, 100, 50, 255];
        let context = VulkanContext::new(None, false)?;
        {
            let mut slots = FrameSlots::new(&context)?;
            let image = TestMemory::image(&context, 4, 4);

            // The whole image from UNDEFINED, rows padded to 20 bytes.
            let mut full = Vec::new();
            for _ in 0..4 {
                for _ in 0..4 {
                    full.extend_from_slice(&BACKGROUND);
                }
                full.extend_from_slice(&[0xEE; 4]);
            }
            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            frame.uploads.write_image(
                cmd,
                image.vk_image(),
                vk::ImageLayout::UNDEFINED,
                color_layer(),
                vk::Offset3D::default(),
                vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                20,
                &full,
            )?;
            slots.submit(&[], &[])?;

            // Then 2×2 at (1, 1), from SHADER_READ_ONLY_OPTIMAL, in the next frame.
            let patch: Vec<u8> = PATCH.repeat(4);
            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            frame.uploads.write_image(
                cmd,
                image.vk_image(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                color_layer(),
                vk::Offset3D { x: 1, y: 1, z: 0 },
                vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                },
                8,
                &patch,
            )?;
            slots.submit(&[], &[])?;

            let pixels = read_image(&context, &mut slots, image.vk_image(), 4, 4);
            for y in 0..4 {
                for x in 0..4 {
                    let at = (y * 4 + x) * 4;
                    let expected = if (1..3).contains(&x) && (1..3).contains(&y) {
                        PATCH
                    } else {
                        BACKGROUND
                    };
                    assert_eq!(pixels[at..at + 4], expected, "pixel ({x}, {y})");
                }
            }
        }
        assert_no_validation_errors(context);
        Ok(())
    }

    #[test]
    fn an_image_copy_offset_suits_every_uncompressed_texel_size() {
        for alignment in [1, 4, 16, 64, 128, 256, 384] {
            let aligned = image_copy_alignment(alignment);
            assert_eq!(aligned % alignment, 0, "a multiple of {alignment}");
            for texel_size in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32] {
                assert_eq!(
                    aligned % texel_size,
                    0,
                    "{aligned} (from {alignment}) is a multiple of {texel_size}-byte texels"
                );
            }
            assert!(aligned <= alignment.max(1) * 96, "the least such multiple");
        }
    }

    /// A 12-byte texel format, written after a 4-byte buffer write has left the area at an
    /// offset that is a multiple of 32 but not of 12. Skipped where the device can't copy
    /// to and sample the format with optimal tiling (NVIDIA can't).
    #[test]
    fn an_image_write_of_twelve_byte_texels_lands() -> anyhow::Result<()> {
        const FORMAT: vk::Format = vk::Format::R32G32B32_SFLOAT;
        let context = VulkanContext::new(None, false)?;
        // SAFETY: the physical device belongs to the context's instance.
        let features = unsafe {
            context
                .instance()
                .get_physical_device_format_properties(context.physical_device(), FORMAT)
        }
        .optimal_tiling_features;
        let needed = vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::SAMPLED_IMAGE;
        if !features.contains(needed) {
            eprintln!("skipped: the device can't copy and sample {FORMAT:?} images");
            return Ok(());
        }
        {
            let mut slots = FrameSlots::new(&context)?;
            let target = device_buffer(&context, 4);
            let image = TestMemory::image_with_format(&context, FORMAT, 2, 2);
            let texels: [f32; 12] = [
                0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75,
            ];
            let data = bytemuck::cast_slice::<f32, u8>(&texels);
            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            frame
                .uploads
                .write_buffer(cmd, target.vk_buffer(), 0, &[1, 2, 3, 4])?;
            frame.uploads.write_image(
                cmd,
                image.vk_image(),
                vk::ImageLayout::UNDEFINED,
                color_layer(),
                vk::Offset3D::default(),
                vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                },
                24,
                data,
            )?;
            slots.submit(&[], &[])?;
            let read = read_image_texels(&context, &mut slots, image.vk_image(), 2, 2, 12);
            assert!(read == data, "the 12-byte texels read back");
        }
        assert_no_validation_errors(context);
        Ok(())
    }

    #[test]
    fn an_upload_larger_than_the_area_grows_it() -> anyhow::Result<()> {
        const SIZE: usize = 3 << 20;
        let context = VulkanContext::new(None, false)?;
        {
            let mut slots = FrameSlots::new(&context)?;
            let target = device_buffer(&context, SIZE as vk::DeviceSize);
            let data: Vec<u8> = (0..SIZE).map(|index| (index % 251) as u8).collect();
            let frame = slots.begin()?;
            assert_eq!(frame.uploads.capacity(), 1 << 20);
            let cmd = frame.command_buffer;
            // Something staged first, so the grown-away buffer is in use when it is retired.
            frame
                .uploads
                .write_buffer(cmd, target.vk_buffer(), 0, &[9; 64])?;
            frame
                .uploads
                .write_buffer(cmd, target.vk_buffer(), 0, &data)?;
            assert!(frame.uploads.capacity() >= SIZE as vk::DeviceSize);
            slots.submit(&[], &[])?;
            slots.wait_idle()?;
            let bytes = read_buffer(
                &context,
                &mut slots,
                target.vk_buffer(),
                0,
                SIZE as vk::DeviceSize,
            );
            assert!(bytes == data, "the 3 MiB upload reads back");
        }
        assert_no_validation_errors(context);
        Ok(())
    }
}
