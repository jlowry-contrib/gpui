//! The frame slots: each has a command pool and command buffer, a fence, an upload area,
//! and the values kept alive until its fence (painters drawn in its frame, upload buffers
//! grown away from). A slot is reused only once its fence has signalled, so with
//! `FRAMES_IN_FLIGHT` slots the CPU records at most that many frames ahead of the GPU.
use anyhow::{Context as _, Result};
use ash::vk;
use std::any::Any;

use crate::VulkanContext;
use crate::upload::UploadArea;

/// How many frames the CPU may record before the GPU has finished the oldest.
pub(crate) const FRAMES_IN_FLIGHT: usize = 2;

/// A value kept alive until a slot's fence has signalled.
pub(crate) type Kept = Box<dyn Any + Send + Sync>;

/// The frame slots of one renderer, used in turn. Drop them before the context: dropping
/// waits for their frames, then destroys their objects and frees their memory.
pub(crate) struct FrameSlots {
    device: ash::Device,
    queue: vk::Queue,
    slots: Vec<Slot>,
    /// The slot the next `begin` uses.
    next: usize,
    /// The slot between `begin` and `submit`.
    recording: Option<usize>,
    /// How many frames reached the queue.
    submitted: u64,
}

struct Slot {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    /// Whether a submitted frame will signal `fence`; a fence nobody will signal must not be
    /// waited on.
    in_flight: bool,
    uploads: UploadArea,
    kept: Vec<Kept>,
}

/// The slot a frame records into, from `FrameSlots::begin` until `FrameSlots::submit`.
pub(crate) struct FrameSlot<'a> {
    /// Which slot: 0 up to `FRAMES_IN_FLIGHT - 1`.
    pub(crate) index: usize,
    /// The slot's command buffer, begun.
    pub(crate) command_buffer: vk::CommandBuffer,
    /// The fence the frame's submission signals.
    #[cfg_attr(not(test), expect(dead_code, reason = "read by the tests"))]
    pub(crate) fence: vk::Fence,
    /// The slot's upload area, reset.
    pub(crate) uploads: &'a mut UploadArea,
    kept: &'a mut Vec<Kept>,
}

impl FrameSlot<'_> {
    /// Keeps `value` alive until the GPU has finished this frame.
    pub(crate) fn keep_until_fence(&mut self, value: Kept) {
        self.kept.push(value);
    }
}

impl FrameSlots {
    pub(crate) fn new(context: &VulkanContext) -> Result<Self> {
        let mut frame_slots = Self {
            device: context.device().clone(),
            queue: context.queue(),
            slots: Vec::with_capacity(FRAMES_IN_FLIGHT),
            next: 0,
            recording: None,
            submitted: 0,
        };
        // On an error, dropping `frame_slots` destroys the slots made so far.
        for _ in 0..FRAMES_IN_FLIGHT {
            let slot = Slot::new(context)?;
            frame_slots.slots.push(slot);
        }
        Ok(frame_slots)
    }

    /// Waits for the last frame of the slot the next `begin` uses, and returns the slot's
    /// index. The window renderer waits before it acquires an image with the slot's
    /// semaphore, which that frame waited on.
    pub(crate) fn wait_for_next(&mut self) -> Result<usize> {
        let index = self.next;
        let slot = &mut self.slots[index];
        if slot.in_flight {
            // SAFETY: the fence belongs to this device and a submission will signal it.
            unsafe { self.device.wait_for_fences(&[slot.fence], true, u64::MAX) }
                .context("waiting for a frame slot's fence")?;
            slot.in_flight = false;
        }
        Ok(index)
    }

    /// How many frames have reached the queue: a frame whose count didn't change was never
    /// submitted, so it waited on none of its semaphores.
    pub(crate) fn submitted(&self) -> u64 {
        self.submitted
    }

    /// Starts the next slot's frame: waits for the slot's last frame to finish, drops what
    /// it kept, resets its upload area and command pool, and begins its command buffer.
    pub(crate) fn begin(&mut self) -> Result<FrameSlot<'_>> {
        let index = self.next;
        let device = &self.device;
        let slot = &mut self.slots[index];
        if slot.in_flight {
            // SAFETY: the fence belongs to this device and a submission will signal it.
            unsafe { device.wait_for_fences(&[slot.fence], true, u64::MAX) }
                .context("waiting for a frame slot's fence")?;
            slot.in_flight = false;
        }
        slot.kept.clear();
        slot.uploads.reset();
        // SAFETY: the slot's last submission has finished (or there was none), so none of
        // the pool's command buffers is pending.
        unsafe { device.reset_command_pool(slot.command_pool, vk::CommandPoolResetFlags::empty()) }
            .context("resetting a frame slot's command pool")?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is in the initial state after the pool's reset.
        unsafe { device.begin_command_buffer(slot.command_buffer, &begin_info) }
            .context("beginning a frame slot's command buffer")?;
        self.recording = Some(index);
        Ok(FrameSlot {
            index,
            command_buffer: slot.command_buffer,
            fence: slot.fence,
            uploads: &mut slot.uploads,
            kept: &mut slot.kept,
        })
    }

    /// Ends the frame `begin` started and submits it, waiting on and signalling the given
    /// semaphores, with the slot's fence. The next `begin` uses the next slot.
    pub(crate) fn submit(
        &mut self,
        wait: &[vk::SemaphoreSubmitInfo<'_>],
        signal: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<()> {
        let index = self
            .recording
            .take()
            .context("submitting a frame that was never begun")?;
        let device = &self.device;
        let slot = &mut self.slots[index];
        // Buffers the upload area grew away from are read by this frame's copies.
        slot.kept.extend(
            slot.uploads
                .take_retired()
                .into_iter()
                .map(|buffer| Box::new(buffer) as Kept),
        );
        // A fence signals only once every earlier submission on the queue has finished, so
        // what this frame keeps outlives every frame before it as well.
        slot.kept.extend(slot.uploads.take_kept());
        // SAFETY: the command buffer is recording, begun by `begin`.
        unsafe { device.end_command_buffer(slot.command_buffer) }
            .context("ending a frame slot's command buffer")?;
        // SAFETY: the fence isn't in flight: `begin` waited for it.
        unsafe { device.reset_fences(&[slot.fence]) }.context("resetting a frame slot's fence")?;
        let command_buffers =
            [vk::CommandBufferSubmitInfo::default().command_buffer(slot.command_buffer)];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(wait)
            .command_buffer_infos(&command_buffers)
            .signal_semaphore_infos(signal);
        // SAFETY: the command buffer is executable, the fence is unsignalled, and the queue
        // is used only from the thread that owns the context.
        unsafe { device.queue_submit2(self.queue, &[submit], slot.fence) }
            .context("submitting a frame")?;
        slot.in_flight = true;
        self.submitted += 1;
        self.next = (index + 1) % self.slots.len();
        Ok(())
    }

    /// The fence of the frame submitted last, for tests.
    #[cfg(test)]
    pub(crate) fn last_submitted_fence(&self) -> vk::Fence {
        let last = (self.next + self.slots.len() - 1) % self.slots.len();
        self.slots[last].fence
    }

    /// Waits for every submitted frame to finish.
    pub(crate) fn wait_idle(&mut self) -> Result<()> {
        let fences: Vec<vk::Fence> = self
            .slots
            .iter()
            .filter(|slot| slot.in_flight)
            .map(|slot| slot.fence)
            .collect();
        if fences.is_empty() {
            return Ok(());
        }
        // SAFETY: the fences belong to this device and submissions will signal them.
        unsafe { self.device.wait_for_fences(&fences, true, u64::MAX) }
            .context("waiting for the frame slots' fences")?;
        for slot in &mut self.slots {
            slot.in_flight = false;
        }
        Ok(())
    }
}

impl Drop for FrameSlots {
    fn drop(&mut self) {
        if let Err(error) = self.wait_idle() {
            log::error!("{error:#}");
        }
        for slot in self.slots.drain(..) {
            slot.destroy(&self.device);
        }
    }
}

impl Slot {
    fn new(context: &VulkanContext) -> Result<Self> {
        let device = context.device();
        let uploads = UploadArea::new(context)?;
        // SAFETY: a valid create info on a live device.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .context("creating a frame slot's fence")?;
        let pool_info =
            vk::CommandPoolCreateInfo::default().queue_family_index(context.queue_family_index());
        // SAFETY: as above.
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                // SAFETY: the fence was never used.
                unsafe { device.destroy_fence(fence, None) };
                return Err(error).context("creating a frame slot's command pool");
            }
        };
        let mut slot = Self {
            command_pool,
            command_buffer: vk::CommandBuffer::null(),
            fence,
            in_flight: false,
            uploads,
            kept: Vec::new(),
        };
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool belongs to this device.
        match unsafe { device.allocate_command_buffers(&allocate_info) } {
            Ok(buffers) => slot.command_buffer = buffers[0],
            Err(error) => {
                slot.destroy(device);
                return Err(error).context("allocating a frame slot's command buffer");
            }
        }
        Ok(slot)
    }

    /// Drops what the slot kept and destroys its objects. The GPU must have finished its
    /// frame.
    fn destroy(mut self, device: &ash::Device) {
        self.kept.clear();
        // SAFETY: the slot's frame has finished, so its command buffer isn't pending and
        // its fence isn't in use; destroying the pool frees the command buffer.
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_fence(self.fence, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upload::tests::{TestMemory, read_buffer};
    use crate::vulkan_context::assert_no_validation_errors;
    use gpu_allocator::MemoryLocation;
    use std::sync::Arc;

    #[test]
    fn a_slots_area_is_reused_only_after_its_fence() -> anyhow::Result<()> {
        let context = VulkanContext::new(None, false)?;
        {
            let mut slots = FrameSlots::new(&context)?;
            let target = TestMemory::buffer(
                &context,
                256,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::GpuOnly,
            );
            let mut first_fence = vk::Fence::null();
            for frame_number in 0..3u8 {
                let frame = slots.begin()?;
                assert_eq!(frame.index, usize::from(frame_number) % FRAMES_IN_FLIGHT);
                if frame_number == 0 {
                    first_fence = frame.fence;
                }
                if frame_number == 2 {
                    // The third frame is frame 1's slot: its fence has signalled and its
                    // area starts again at offset 0.
                    assert_eq!(frame.fence, first_fence);
                    // SAFETY: the fence belongs to this device.
                    assert!(unsafe { context.device().get_fence_status(first_fence) }?);
                    assert_eq!(frame.uploads.used(), 0);
                }
                let cmd = frame.command_buffer;
                let offset = u64::from(frame_number) * 16;
                frame.uploads.write_buffer(
                    cmd,
                    target.vk_buffer(),
                    offset,
                    &[frame_number + 1; 16],
                )?;
                assert!(frame.uploads.used() >= 16);
                slots.submit(&[], &[])?;
            }
            slots.wait_idle()?;
            let bytes = read_buffer(&context, &mut slots, target.vk_buffer(), 0, 48);
            assert_eq!(bytes[..16], [1; 16]);
            assert_eq!(bytes[16..32], [2; 16]);
            assert_eq!(bytes[32..48], [3; 16]);
        }
        assert_no_validation_errors(context);
        Ok(())
    }

    #[test]
    fn a_kept_value_is_dropped_only_after_its_slots_fence() -> anyhow::Result<()> {
        let context = VulkanContext::new(None, false)?;
        {
            let mut slots = FrameSlots::new(&context)?;
            let kept = Arc::new(());
            let mut frame = slots.begin()?;
            frame.keep_until_fence(Box::new(Arc::clone(&kept)));
            slots.submit(&[], &[])?;
            // The other slot's frame doesn't release it.
            slots.begin()?;
            slots.submit(&[], &[])?;
            assert_eq!(Arc::strong_count(&kept), 2);
            // Its own slot's next frame does, once the fence has signalled.
            slots.begin()?;
            assert_eq!(Arc::strong_count(&kept), 1);
            slots.submit(&[], &[])?;
        }
        assert_no_validation_errors(context);
        Ok(())
    }
}
