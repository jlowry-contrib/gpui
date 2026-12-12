//! Frames in flight: a command allocator, upload area and deferred releases per frame
//! slot, and one fence with a value per slot.

use anyhow::{Context as _, Result, bail};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState,
};
use windows::core::Interface as _;

use crate::{devices::Devices, upload::UploadArea};

/// How many frames the CPU may record ahead of the GPU.
pub(crate) const FRAMES_IN_FLIGHT: usize = 2;

/// Which of the [`FRAMES_IN_FLIGHT`] slots a frame is recorded in.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct FrameSlot(pub usize);

/// What one frame slot owns.
struct Slot {
    command_allocator: ID3D12CommandAllocator,
    /// The fence value signalled after the slot's last frame; 0 before its first.
    fence_value: u64,
    /// Released once the GPU has passed `fence_value`.
    releases: Vec<Box<dyn Send>>,
    upload: UploadArea,
}

/// The frames in flight on one queue. A frame is [`begin`](Self::begin), recording into
/// [`command_list`](Self::command_list), [`submit`](Self::submit); `begin` waits until the
/// GPU has finished the frame the slot held before, so everything a slot owns is reused
/// or released only after its fence.
pub(crate) struct Frames {
    fence: ID3D12Fence,
    /// The last value signalled on the fence.
    last_signalled: u64,
    slots: [Slot; FRAMES_IN_FLIGHT],
    /// The slot being recorded, or last recorded.
    current: usize,
    list: ID3D12GraphicsCommandList,
    recording: bool,
}

impl Frames {
    /// Creates the slots, their command list and fence on `devices`' device and
    /// allocator.
    pub(crate) fn new(devices: &Devices) -> Result<Self> {
        let device = &devices.device;
        let slot = || -> Result<Slot> {
            // SAFETY: plain COM call on a valid device.
            let command_allocator = unsafe {
                device.CreateCommandAllocator::<ID3D12CommandAllocator>(
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                )
            }
            .context("Creating a command allocator")?;
            Ok(Slot {
                command_allocator,
                fence_value: 0,
                releases: Vec::new(),
                upload: UploadArea::new(devices.allocator.clone())?,
            })
        };
        let slots = [slot()?, slot()?];
        // SAFETY: plain COM calls on a valid device and allocator.
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &slots[0].command_allocator,
                None::<&ID3D12PipelineState>,
            )
        }
        .context("Creating the command list")?;
        // A new list is open; `begin` expects it closed.
        // SAFETY: plain COM call on a valid, open list.
        unsafe { list.Close() }.context("Closing the new command list")?;
        // SAFETY: plain COM call on a valid device.
        let fence = unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }
            .context("Creating the frame fence")?;
        Ok(Self {
            fence,
            last_signalled: 0,
            slots,
            current: FRAMES_IN_FLIGHT - 1,
            list,
            recording: false,
        })
    }

    /// Begins a frame in the next slot: waits for the slot's fence, runs its deferred
    /// releases, resets its upload area and command allocator, and opens the command list.
    pub(crate) fn begin(&mut self) -> Result<FrameSlot> {
        if self.recording {
            bail!("begin called on a frame that was not submitted");
        }
        let index = (self.current + 1) % FRAMES_IN_FLIGHT;
        self.wait_for(self.slots[index].fence_value)?;
        let slot = &mut self.slots[index];
        slot.releases.clear();
        slot.upload.reset();
        // SAFETY: the GPU has finished the lists recorded with this allocator (its fence
        // has passed), and the list using it was closed by `submit`.
        unsafe {
            slot.command_allocator
                .Reset()
                .context("Resetting the command allocator")?;
            self.list
                .Reset(&slot.command_allocator, None::<&ID3D12PipelineState>)
                .context("Resetting the command list")?;
        }
        self.current = index;
        self.recording = true;
        Ok(FrameSlot(index))
    }

    /// Whether a frame is begun and not yet submitted.
    pub(crate) fn is_recording(&self) -> bool {
        self.recording
    }

    /// The command list of the frame being recorded (closed between frames).
    pub(crate) fn command_list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// The command list and upload area of the frame being recorded, for
    /// [`record_buffer_upload`](crate::upload::record_buffer_upload) and
    /// [`record_texture_upload`](crate::upload::record_texture_upload).
    pub(crate) fn recording(&mut self) -> (&ID3D12GraphicsCommandList, &mut UploadArea) {
        (&self.list, &mut self.slots[self.current].upload)
    }

    /// Keeps `object` until the GPU has finished the current slot's frame (the one being
    /// recorded, or between frames the last submitted): it is dropped at that slot's next
    /// [`begin`](Self::begin), or by [`wait_idle`](Self::wait_idle).
    pub(crate) fn defer_release(&mut self, object: Box<dyn Send>) {
        self.slots[self.current].releases.push(object);
    }

    /// Closes and executes the frame's command list on `queue`, then signals the fence
    /// there. Returns the frame's fence value.
    pub(crate) fn submit(&mut self, queue: &ID3D12CommandQueue) -> Result<u64> {
        if !self.recording {
            bail!("submit called with no frame begun");
        }
        self.recording = false;
        // SAFETY: plain COM call on a valid, open list.
        unsafe { self.list.Close() }.context("Closing the command list")?;
        let lists = [Some(self.list.cast::<ID3D12CommandList>()?)];
        let value = self.last_signalled + 1;
        // SAFETY: the list is closed and its resources live until the fence passes
        // `value` (deferred releases, upload areas).
        unsafe {
            queue.ExecuteCommandLists(&lists);
            queue
                .Signal(&self.fence, value)
                .context("Signalling the frame fence")?;
        }
        self.last_signalled = value;
        self.slots[self.current].fence_value = value;
        Ok(value)
    }

    /// The fence's completed value and the last value signalled on it: equal when no
    /// frame is in flight.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn fence_values(&self) -> (u64, u64) {
        // SAFETY: plain COM call on a valid fence.
        (
            unsafe { self.fence.GetCompletedValue() },
            self.last_signalled,
        )
    }

    /// The frame fence, whose value for a frame [`submit`](Self::submit) returns.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    /// How many pages `slot`'s upload area holds.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn upload_page_count(&self, slot: FrameSlot) -> usize {
        self.slots[slot.0].upload.page_count()
    }

    /// Waits for every submitted frame, then runs every deferred release. Refused while
    /// a frame is recording: that frame's deferred objects are for commands not yet
    /// submitted, so the GPU has yet to use them.
    pub(crate) fn wait_idle(&mut self) -> Result<()> {
        if self.recording {
            bail!("wait_idle called while a frame is recording; submit it first");
        }
        self.wait_for_all_and_release()
    }

    /// Waits for the last signalled value, then drops every slot's deferred objects.
    /// Only safe when no frame is recording or the recording frame will never be
    /// submitted.
    fn wait_for_all_and_release(&mut self) -> Result<()> {
        self.wait_for(self.last_signalled)?;
        for slot in &mut self.slots {
            slot.releases.clear();
        }
        Ok(())
    }

    /// Blocks until the fence reaches `value`. A removed device completes every value.
    fn wait_for(&self, value: u64) -> Result<()> {
        // SAFETY: plain COM calls on a valid fence; a null event makes
        // `SetEventOnCompletion` block until the fence reaches `value`.
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence
                    .SetEventOnCompletion(value, HANDLE::default())
                    .context("Waiting for the frame fence")?;
            }
        }
        Ok(())
    }
}

impl Drop for Frames {
    /// Waits for the GPU before the slots' command allocators, upload areas and deferred
    /// objects go. A frame still recording is never submitted, so the GPU never sees
    /// its objects and they may go with the rest.
    fn drop(&mut self) {
        if let Err(error) = self.wait_for_all_and_release() {
            log::error!("Waiting for the GPU before releasing frames: {error:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;

    /// Clears its flag when dropped.
    struct Flag(Arc<AtomicBool>);

    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }

    #[test]
    fn released_object_outlives_its_frame() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let alive = Arc::new(AtomicBool::new(true));

        assert_eq!(frames.begin().unwrap(), FrameSlot(0));
        frames.defer_release(Box::new(Flag(alive.clone())));
        let first = frames.submit(&devices.queue).unwrap();
        assert!(alive.load(Ordering::SeqCst), "released at its own submit");

        assert_eq!(frames.begin().unwrap(), FrameSlot(1));
        assert!(
            alive.load(Ordering::SeqCst),
            "released by another slot's begin"
        );
        let second = frames.submit(&devices.queue).unwrap();
        assert!(second > first);

        assert_eq!(frames.begin().unwrap(), FrameSlot(0));
        assert!(
            !alive.load(Ordering::SeqCst),
            "kept past slot 0's next begin"
        );
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn wait_idle_while_recording_is_refused_and_keeps_that_frames_objects() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let alive = Arc::new(AtomicBool::new(true));

        frames.begin().unwrap();
        frames.defer_release(Box::new(Flag(alive.clone())));
        assert!(frames.wait_idle().is_err(), "wait_idle mid-recording");
        assert!(
            alive.load(Ordering::SeqCst),
            "released before its frame ran"
        );
        frames.submit(&devices.queue).unwrap();
        assert!(alive.load(Ordering::SeqCst), "released at its own submit");
        frames.wait_idle().unwrap();
        assert!(
            !alive.load(Ordering::SeqCst),
            "kept past wait_idle after submit"
        );
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn wait_idle_runs_every_deferred_release_and_frames_pair_begin_with_submit() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        assert!(
            frames.submit(&devices.queue).is_err(),
            "submit before begin"
        );
        let flags: Vec<_> = (0..2).map(|_| Arc::new(AtomicBool::new(true))).collect();
        for flag in &flags {
            frames.begin().unwrap();
            assert!(frames.begin().is_err(), "begin twice");
            frames.defer_release(Box::new(Flag(flag.clone())));
            frames.submit(&devices.queue).unwrap();
        }
        frames.wait_idle().unwrap();
        assert!(flags.iter().all(|flag| !flag.load(Ordering::SeqCst)));
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn frames_and_upload_areas_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Frames>();
        assert_send::<UploadArea>();
        assert_eq!(FRAMES_IN_FLIGHT, 2);
    }
}
