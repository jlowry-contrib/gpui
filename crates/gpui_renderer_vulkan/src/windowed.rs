//! `VulkanRenderer`: draws a Wayland window's scenes into its swapchain, with the methods
//! and meanings of `gpui_renderer_wgpu`'s `WgpuRenderer`, which the Linux platform calls.
//!
//! A frame:
//!
//! 1. With no area (a window resized to nothing or minimised), `draw` returns `false`
//!    without a Vulkan call.
//! 2. A swapchain marked out of date (resized, transparency changed, or reported
//!    `SUBOPTIMAL_KHR` or `ERROR_OUT_OF_DATE_KHR`) is made again, once the queue is idle.
//! 3. The renderer waits for the frame slot's last frame, then acquires an image with the
//!    slot's semaphore, which that frame waited on.
//! 4. The core draws, its submission waiting on the slot's semaphore and signalling the
//!    image's; presentation waits on the image's.
//!
//! An image once acquired is presented, or, when the frame failed, left unpresented and
//! the swapchain made again (which releases it): a frame that failed before it was
//! submitted has its acquire semaphore waited on by an empty submission, so that no
//! semaphore is left signalled with nothing to wait on it. `ERROR_DEVICE_LOST` sets
//! [`VulkanRenderer::device_lost`], shared by every window on the device, and
//! [`VulkanRenderer::recover`] rebuilds.

use anyhow::{Context as _, Result, bail};
use ash::vk;
use gpui::{DevicePixels, GpuSpecs, Scene, Size};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::frame::FRAMES_IN_FLIGHT;
use crate::swapchain::{Swapchain, SwapchainConfig, is_premultiplied};
use crate::vulkan_atlas::VulkanAtlas;
use crate::vulkan_renderer::DrawCore;
use crate::{CompositorGpuHint, GpuContext, VulkanContext};

/// A window is cleared to transparent, as the wgpu renderer clears it.
const CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 0.0];

/// How long `draw` waits for an image before skipping the frame.
const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(1);

/// After this many failed frames in a row the atlas is cleared and a redraw requested, as
/// the wgpu renderer does after repeated GPU errors.
const MAX_FAILED_FRAMES: u32 = 5;

/// Whether a recovery leaves CPU devices out, as `WgpuContext::new_rejecting_software`
/// does, so a window doesn't settle on lavapipe while the real GPU comes back. Tests
/// recover on lavapipe too.
const RECOVERY_REJECTS_SOFTWARE: bool = !cfg!(test);

/// How a window's surface is made, as `gpui_renderer_wgpu::WgpuSurfaceConfig`.
#[derive(Clone, Copy, Debug)]
pub struct VulkanSurfaceConfig {
    /// The drawable size, in device pixels.
    pub size: Size<DevicePixels>,
    /// Whether the window is blended with what is under it.
    pub transparent: bool,
    /// The present mode to use when the surface offers it; otherwise, and when `None`,
    /// FIFO (vsync).
    pub preferred_present_mode: Option<vk::PresentModeKHR>,
}

/// The renderer of one Wayland window. Windows of a client share a [`GpuContext`].
pub struct VulkanRenderer {
    /// Everything on the device, dropped (by `destroy`) before the context.
    gpu: Option<Gpu>,
    gpu_context: GpuContext,
    compositor_gpu: Option<CompositorGpuHint>,
    atlas: Arc<VulkanAtlas>,
    /// The drawable size, clamped to `max_texture_size`; it may have no area.
    size: Size<DevicePixels>,
    transparent: bool,
    preferred_present_mode: Option<vk::PresentModeKHR>,
    max_texture_size: u32,
    is_bgr: bool,
    /// The device's loss flag, shared with the context and its other windows.
    device_lost: Arc<AtomicBool>,
    failed_frame_count: u32,
    needs_redraw: bool,
    /// Makes the next [`VulkanRenderer::recover`] fail where `Gpu::new` would, for tests.
    #[cfg(test)]
    fail_next_recovery: bool,
}

/// A renderer's objects on one device. The fields drop in order: the core (it waits for
/// its frames and releases the atlas's images), then the window's surface and swapchain.
struct Gpu {
    core: DrawCore,
    /// `None` while the surface is unconfigured.
    window: Option<WindowSurface>,
    handles: DeviceHandles,
    gpu_specs: GpuSpecs,
}

/// The context's handles and extension loaders a window uses. Copies: the context owns
/// what they name.
#[derive(Clone)]
struct DeviceHandles {
    device: ash::Device,
    queue: vk::Queue,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    wayland_loader: ash::khr::wayland_surface::Instance,
}

/// A window's Vulkan surface, its swapchain and the frame slots' acquire semaphores.
/// Dropping it waits for the queue, then destroys them.
struct WindowSurface {
    device: ash::Device,
    queue: vk::Queue,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain: Option<Swapchain>,
    /// Make the swapchain again before the next frame.
    out_of_date: bool,
    /// One per frame slot: an acquire signals it, the slot's frame waits on it.
    acquired: [vk::Semaphore; FRAMES_IN_FLIGHT],
}

/// What a frame came to.
enum FrameOutcome {
    Presented,
    /// Nothing was drawn: no area, no image in time, or the swapchain went out of date.
    Skipped,
}

/// The `wl_display` and `wl_surface` of a Wayland window's handles; an error for any other
/// kind.
fn wayland_handles<W: HasWindowHandle + HasDisplayHandle>(
    window: &W,
) -> Result<(NonNull<c_void>, NonNull<c_void>)> {
    let window_handle = window
        .window_handle()
        .map_err(|error| anyhow::anyhow!("getting the window handle: {error}"))?;
    let display_handle = window
        .display_handle()
        .map_err(|error| anyhow::anyhow!("getting the display handle: {error}"))?;
    match (window_handle.as_raw(), display_handle.as_raw()) {
        (RawWindowHandle::Wayland(window), RawDisplayHandle::Wayland(display)) => {
            Ok((display.display, window.surface))
        }
        (window, display) => {
            bail!("the Vulkan renderer draws only Wayland windows, not {window:?} on {display:?}")
        }
    }
}

/// Whether `error` comes from `VK_ERROR_DEVICE_LOST`.
fn is_device_lost(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST))
}

impl VulkanRenderer {
    /// A renderer for the Wayland window `window`, on `gpu_context`'s device, or on a new
    /// context put there when it holds none (the first window). Any other kind of window
    /// is refused with an error.
    ///
    /// The window's `wl_display` and `wl_surface` must outlive the renderer, or its
    /// [`VulkanRenderer::destroy`] or [`VulkanRenderer::unconfigure_surface`].
    pub fn new<W: HasWindowHandle + HasDisplayHandle>(
        gpu_context: GpuContext,
        window: &W,
        config: VulkanSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> Result<Self> {
        let (display, surface) = wayland_handles(window)?;
        let (gpu, atlas, device_lost) = {
            let mut slot = gpu_context.borrow_mut();
            let context = match &mut *slot {
                Some(context) => context,
                empty @ None => empty.insert(VulkanContext::new_for_wayland(
                    compositor_gpu.as_ref(),
                    display,
                    false,
                )?),
            };
            let atlas = Arc::new(VulkanAtlas::new(context)?);
            let gpu = Gpu::new(
                context,
                Arc::clone(&atlas),
                display,
                surface,
                config.transparent,
            )?;
            (gpu, atlas, context.device_lost_flag())
        };
        let max_texture_size = gpu.core.max_texture_size();
        let mut renderer = Self {
            gpu: Some(gpu),
            gpu_context,
            compositor_gpu,
            atlas,
            size: Size::default(),
            transparent: config.transparent,
            preferred_present_mode: config.preferred_present_mode,
            max_texture_size,
            is_bgr: false,
            device_lost,
            failed_frame_count: 0,
            needs_redraw: false,
            #[cfg(test)]
            fail_next_recovery: false,
        };
        renderer.size = renderer.clamped(config.size);
        Ok(renderer)
    }

    /// `size` within the largest image the device makes, as wgpu clamps it.
    fn clamped(&self, size: Size<DevicePixels>) -> Size<DevicePixels> {
        let max = self.max_texture_size.min(i32::MAX as u32) as i32;
        let clamped = Size {
            width: DevicePixels(size.width.0.min(max)),
            height: DevicePixels(size.height.0.min(max)),
        };
        if clamped != size {
            log::warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                size.width.0,
                size.height.0,
                max,
                clamped.width.0,
                clamped.height.0
            );
        }
        clamped
    }

    fn window_mut(&mut self) -> Option<&mut WindowSurface> {
        self.gpu.as_mut()?.window.as_mut()
    }

    /// Records the new drawable size; the swapchain is made again at the next frame. The
    /// size is kept without GPU resources too, so a recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let size = self.clamped(size);
        if size == self.size {
            return;
        }
        self.size = size;
        if let Some(window) = self.window_mut() {
            window.out_of_date = true;
        }
    }

    /// Sets whether subpixel text is laid out blue-green-red.
    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(gpu) = &mut self.gpu {
            gpu.core.set_subpixel_layout(is_bgr);
        }
    }

    /// Sets whether the window is blended with what is under it: the swapchain's
    /// composite alpha, and with it the pipelines' alpha, are chosen again at the next
    /// frame.
    pub fn update_transparency(&mut self, transparent: bool) {
        if transparent == self.transparent {
            return;
        }
        self.transparent = transparent;
        if let Some(window) = self.window_mut() {
            window.out_of_date = true;
        }
    }

    /// The drawable size, as last set.
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// The window's sprite atlas. It outlives the renderer's GPU resources, holding no
    /// image or allocator once they are released.
    pub fn sprite_atlas(&self) -> &Arc<VulkanAtlas> {
        &self.atlas
    }

    /// Whether subpixel text is drawn with dual-source blending.
    pub fn supports_dual_source_blending(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(|gpu| gpu.core.supports_dual_source_blending())
    }

    /// The device's description; `None` once the GPU resources are released by
    /// [`VulkanRenderer::destroy`] or a pending recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        Some(self.gpu.as_ref()?.gpu_specs.clone())
    }

    /// The largest image side the device makes.
    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Draws `scene` and presents it. Returns `false` when nothing was presented: no area,
    /// no surface, a swapchain out of date (made again for the next frame), no image in
    /// time, a failed frame, or a lost device ([`VulkanRenderer::device_lost`]).
    pub fn draw(&mut self, scene: &Scene) -> bool {
        if self.device_lost() {
            return false;
        }
        let size = self.size;
        let transparent = self.transparent;
        let preferred_present_mode = self.preferred_present_mode;
        let Some(gpu) = &mut self.gpu else {
            return false;
        };
        match gpu.draw(scene, size, transparent, preferred_present_mode) {
            Ok(FrameOutcome::Presented) => {
                self.failed_frame_count = 0;
                true
            }
            Ok(FrameOutcome::Skipped) => false,
            Err(error) if is_device_lost(&error) => {
                log::error!("the Vulkan device was lost: {error:#}");
                self.device_lost.store(true, Ordering::Relaxed);
                false
            }
            Err(error) => {
                self.failed_frame_count += 1;
                log::error!(
                    "GPU error during frame (failure {} of {MAX_FAILED_FRAMES}): {error:#}",
                    self.failed_frame_count
                );
                if self.failed_frame_count >= MAX_FAILED_FRAMES {
                    self.atlas.clear();
                    self.needs_redraw = true;
                    self.failed_frame_count = 0;
                }
                false
            }
        }
    }

    /// Whether a redraw is needed because GPU state was cleared. Clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Drops the surface and swapchain, keeping the device, pipelines and atlas, so
    /// [`VulkanRenderer::replace_surface`] can resume without uploading the atlas again.
    /// Nothing is drawn until then.
    pub fn unconfigure_surface(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.window = None;
        }
    }

    /// Puts the surface of `window`, a Wayland window, in place of the current one (or of
    /// none, after [`VulkanRenderer::unconfigure_surface`]), keeping the device, pipelines
    /// and atlas, so cached atlas tiles stay valid.
    pub fn replace_surface<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        config: VulkanSurfaceConfig,
    ) -> Result<()> {
        let (display, surface) = wayland_handles(window)?;
        let Some(gpu) = &mut self.gpu else {
            bail!("Cannot replace the surface: GPU resources have been released");
        };
        // The old surface goes first: a `wl_surface` takes one Vulkan surface at a time.
        gpu.window = None;
        gpu.window = Some(gpu.window_surface(display, surface)?);
        self.transparent = config.transparent;
        if config.preferred_present_mode.is_some() {
            self.preferred_present_mode = config.preferred_present_mode;
        }
        self.size = self.clamped(config.size);
        Ok(())
    }

    /// Releases every GPU resource now, so the native window can go before the renderer
    /// does. The atlas is left holding nothing of the device, so the context can be
    /// destroyed while a window still keeps it.
    pub fn destroy(&mut self) {
        self.gpu = None;
        // Dropping the core released the atlas, unless a failed recovery left it attached
        // with no core; with no core, no frame samples it.
        self.atlas.release_textures();
        // A context this one replaced may have waited for this renderer alone.
        if let Ok(mut slot) = self.gpu_context.try_borrow_mut()
            && let Some(context) = slot.as_mut()
        {
            context.release_retired();
        }
    }

    /// Whether the device was lost: [`VulkanRenderer::recover`] is needed.
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Relaxed)
    }

    /// Recovers from a lost device, as `WgpuRenderer::recover` does: the first window to
    /// call it opens a new context (a new `device_generation`) in the shared
    /// [`GpuContext`]; the others find it there and move to it. Each rebuilds its own
    /// core, atlas and swapchain. An error leaves the renderer lost, to try again at the
    /// next frame (the GPU may need time to come back).
    pub fn recover<W: HasWindowHandle + HasDisplayHandle>(&mut self, window: &W) -> Result<()> {
        let (display, surface) = wayland_handles(window)?;
        let needs_new_context = self
            .gpu_context
            .borrow()
            .as_ref()
            .is_none_or(VulkanContext::device_lost);

        // This renderer's objects first, on the old device, which stays alive in the
        // shared context or among the new one's retired contexts until they are gone.
        self.gpu = None;

        if needs_new_context {
            log::warn!("GPU device lost, recreating context...");
            // Let the driver settle before trying again, as the wgpu renderer does.
            std::thread::sleep(Duration::from_millis(350));
            // On the old context's instance when there is one (see `InstanceOwner`).
            let mut context = match self.gpu_context.borrow().as_ref() {
                Some(old) => old.reopen_for_wayland(
                    self.compositor_gpu.as_ref(),
                    display,
                    RECOVERY_REJECTS_SOFTWARE,
                ),
                None => VulkanContext::new_for_wayland(
                    self.compositor_gpu.as_ref(),
                    display,
                    RECOVERY_REJECTS_SOFTWARE,
                ),
            }?;
            // The atlas moves before the old context can go.
            self.atlas.handle_device_lost(&context);
            let mut slot = self.gpu_context.borrow_mut();
            if let Some(old) = slot.take() {
                context.retire(old);
            }
            *slot = Some(context);
        } else if let Some(context) = self.gpu_context.borrow().as_ref() {
            self.atlas.handle_device_lost(context);
        }

        let mut slot = self.gpu_context.borrow_mut();
        // From here an error leaves no core to release the atlas, which was moved to the
        // new device above: release it, or it keeps that device's allocator (and any image
        // gpui puts in it) until the next recovery.
        let Some(context) = slot.as_mut() else {
            self.atlas.release_textures();
            bail!("the shared GPU context is gone");
        };
        #[cfg(test)]
        let forced_failure = std::mem::take(&mut self.fail_next_recovery);
        #[cfg(not(test))]
        let forced_failure = false;
        let built = if forced_failure {
            Err(anyhow::anyhow!("a recovery failure the test asked for"))
        } else {
            Gpu::new(
                context,
                Arc::clone(&self.atlas),
                display,
                surface,
                self.transparent,
            )
        };
        let mut gpu = match built {
            Ok(gpu) => gpu,
            Err(error) => {
                self.atlas.release_textures();
                return Err(error);
            }
        };
        gpu.core.set_subpixel_layout(self.is_bgr);
        self.max_texture_size = gpu.core.max_texture_size();
        self.device_lost = context.device_lost_flag();
        self.gpu = Some(gpu);
        self.failed_frame_count = 0;
        context.release_retired();
        drop(slot);
        self.size = self.clamped(self.size);
        log::info!("GPU recovery complete");
        Ok(())
    }

    /// Makes the next [`VulkanRenderer::recover`] fail after moving the atlas, where
    /// making the window's GPU objects can fail, for tests.
    #[cfg(test)]
    fn fail_next_recovery(&mut self) {
        self.fail_next_recovery = true;
    }

    /// Marks the shared device lost, as `VK_ERROR_DEVICE_LOST` would, for tests.
    #[cfg(test)]
    fn simulate_device_loss(&self) {
        self.device_lost.store(true, Ordering::Relaxed);
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl Gpu {
    /// The renderer's objects on `context`'s device, with a surface for the window
    /// `display` and `surface` name.
    fn new(
        context: &VulkanContext,
        atlas: Arc<VulkanAtlas>,
        display: NonNull<c_void>,
        surface: NonNull<c_void>,
        transparent: bool,
    ) -> Result<Self> {
        if !context.supports_wayland() {
            bail!("the GPU context was opened without Wayland support");
        }
        let handles = DeviceHandles {
            device: context.device().clone(),
            queue: context.queue(),
            physical_device: context.physical_device(),
            queue_family: context.queue_family_index(),
            surface_loader: ash::khr::surface::Instance::new(context.entry(), context.instance()),
            swapchain_loader: ash::khr::swapchain::Device::new(
                context.instance(),
                context.device(),
            ),
            wayland_loader: ash::khr::wayland_surface::Instance::new(
                context.entry(),
                context.instance(),
            ),
        };
        let window = handles.window_surface(display, surface)?;
        // The pipelines are made for the surface's format and alpha now; a swapchain that
        // differs (`update_transparency`) has them made again.
        let format = SwapchainConfig::surface_format(
            &handles.surface_loader,
            handles.physical_device,
            window.surface,
        )?;
        let premultiplied = is_premultiplied(SwapchainConfig::composite_alpha(
            &handles.surface_loader,
            handles.physical_device,
            window.surface,
            transparent,
        )?);
        let core = DrawCore::new(context, atlas, format.format, premultiplied, CLEAR_COLOR)?;
        Ok(Self {
            core,
            window: Some(window),
            handles,
            gpu_specs: context.gpu_specs(),
        })
    }

    /// A surface for another window, on the same device.
    fn window_surface(
        &self,
        display: NonNull<c_void>,
        surface: NonNull<c_void>,
    ) -> Result<WindowSurface> {
        self.handles.window_surface(display, surface)
    }

    /// One frame: see the module's documentation.
    fn draw(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        transparent: bool,
        preferred_present_mode: Option<vk::PresentModeKHR>,
    ) -> Result<FrameOutcome> {
        // Review focus 1: a window with no area draws nothing and touches no GPU state.
        if size.width.0 <= 0 || size.height.0 <= 0 {
            return Ok(FrameOutcome::Skipped);
        }
        let handles = &self.handles;
        let Some(window) = &mut self.window else {
            return Ok(FrameOutcome::Skipped);
        };
        if window.out_of_date || window.swapchain.is_none() {
            let Some(config) = SwapchainConfig::choose(
                &handles.surface_loader,
                handles.physical_device,
                window.surface,
                size,
                transparent,
                preferred_present_mode,
            )?
            else {
                return Ok(FrameOutcome::Skipped);
            };
            window.recreate_swapchain(handles, config)?;
        }
        let Some(swapchain) = &window.swapchain else {
            return Ok(FrameOutcome::Skipped);
        };
        let config = swapchain.config;
        // Before an image is acquired, so nothing between the acquire and the submission
        // fails for want of pipelines.
        self.core.set_target(
            config.format.format,
            is_premultiplied(config.composite_alpha),
        )?;

        let slot = self.core.wait_for_next_slot()?;
        let acquired = window.acquired[slot];
        // SAFETY: the swapchain is live; the slot's frame, the last to wait on `acquired`,
        // has finished, so the semaphore has no pending operation.
        let acquire = unsafe {
            handles.swapchain_loader.acquire_next_image(
                swapchain.handle,
                ACQUIRE_TIMEOUT.as_nanos() as u64,
                acquired,
                vk::Fence::null(),
            )
        };
        let index = match acquire {
            Ok((index, suboptimal)) => {
                // Drawn and presented all the same; the next frame makes it again.
                window.out_of_date |= suboptimal;
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                window.out_of_date = true;
                return Ok(FrameOutcome::Skipped);
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                return Ok(FrameOutcome::Skipped);
            }
            Err(error) => return Err(error).context("acquiring a swapchain image"),
        };

        let rendered = swapchain.rendered(index);
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(acquired)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(rendered)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submitted_before = self.core.submitted_frames();
        if let Err(error) =
            self.core
                .draw_and_submit(scene, swapchain.target(index), &wait, &signal)
        {
            // The image is acquired but not in PRESENT_SRC: it is never presented, and
            // making the swapchain again releases it.
            window.out_of_date = true;
            if self.core.submitted_frames() == submitted_before {
                // Nothing waited on the acquire's signal: wait on it now.
                if let Err(consume_error) = handles.consume(acquired) {
                    return Err(consume_error.context(format!("after a failed frame: {error:#}")));
                }
            }
            return Err(error);
        }

        let wait_semaphores = [rendered];
        let swapchains = [swapchain.handle];
        let indices = [index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // SAFETY: the image was acquired and its frame, submitted, leaves it in
        // PRESENT_SRC_KHR and signals `rendered`; the queue is used only from this thread.
        match unsafe {
            handles
                .swapchain_loader
                .queue_present(handles.queue, &present_info)
        } {
            Ok(suboptimal) => window.out_of_date |= suboptimal,
            // Still queued: the image is released and the semaphore waited on.
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => window.out_of_date = true,
            Err(error) => return Err(error).context("presenting a swapchain image"),
        }
        Ok(FrameOutcome::Presented)
    }
}

impl DeviceHandles {
    /// A Vulkan surface on the `wl_surface` `surface` of the `wl_display` `display`, which
    /// the device's queue must be able to present to.
    fn window_surface(
        &self,
        display: NonNull<c_void>,
        surface: NonNull<c_void>,
    ) -> Result<WindowSurface> {
        let info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(display.as_ptr())
            .surface(surface.as_ptr());
        // SAFETY: the instance has VK_KHR_wayland_surface (the context supports Wayland),
        // and the caller's window handle names a live `wl_display` and `wl_surface`, which
        // outlive the Vulkan surface.
        let vk_surface = unsafe { self.wayland_loader.create_wayland_surface(&info, None) }
            .context("creating the Wayland surface")?;
        let mut window = WindowSurface {
            device: self.device.clone(),
            queue: self.queue,
            surface_loader: self.surface_loader.clone(),
            surface: vk_surface,
            swapchain: None,
            out_of_date: true,
            acquired: [vk::Semaphore::null(); FRAMES_IN_FLIGHT],
        };
        // On an error, dropping `window` destroys what was made so far.
        // SAFETY: the surface and physical device belong to the loader's instance, and
        // the family index is the device's queue's.
        let supported = unsafe {
            self.surface_loader.get_physical_device_surface_support(
                self.physical_device,
                self.queue_family,
                vk_surface,
            )
        }
        .context("querying the surface's presentation support")?;
        if !supported {
            bail!("the Vulkan device can't present to this Wayland surface");
        }
        for semaphore in &mut window.acquired {
            // SAFETY: a valid create info on a live device.
            *semaphore = unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .context("creating a frame slot's acquire semaphore")?;
        }
        Ok(window)
    }

    /// Waits, in a submission of its own, on `semaphore`, which an acquire signalled for a
    /// frame that was never submitted, and waits for the queue, so the semaphore can be
    /// used again.
    fn consume(&self, semaphore: vk::Semaphore) -> Result<()> {
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait);
        // SAFETY: the semaphore has a pending signal (the acquire's) and no waiter; the
        // queue is used only from this thread.
        unsafe {
            self.device
                .queue_submit2(self.queue, &[submit], vk::Fence::null())
                .context("waiting on an unused acquire semaphore")?;
            self.device
                .queue_wait_idle(self.queue)
                .context("waiting for the queue")?;
        }
        Ok(())
    }
}

impl WindowSurface {
    /// Makes the swapchain again with `config`, once the queue is idle: frames and
    /// presentations of the old one may still be running.
    fn recreate_swapchain(
        &mut self,
        handles: &DeviceHandles,
        config: SwapchainConfig,
    ) -> Result<()> {
        // SAFETY: the queue is used only from this thread.
        unsafe { self.device.queue_wait_idle(self.queue) }.context("waiting for the queue")?;
        let old = self
            .swapchain
            .as_ref()
            .map_or(vk::SwapchainKHR::null(), |swapchain| swapchain.handle);
        let made = Swapchain::new(
            &handles.swapchain_loader,
            &self.device,
            self.surface,
            config,
            old,
        );
        // The old one is retired by the new one's creation, or useless if it failed.
        self.swapchain = None;
        self.swapchain = Some(made?);
        self.out_of_date = false;
        Ok(())
    }
}

impl Drop for WindowSurface {
    fn drop(&mut self) {
        // SAFETY: the queue is used only from this thread. On a lost device the wait
        // returns an error, after which the objects may be destroyed.
        if let Err(error) = unsafe { self.device.queue_wait_idle(self.queue) } {
            log::debug!("waiting for the queue before a window's swapchain goes: {error}");
        }
        self.swapchain = None;
        // SAFETY: the queue is idle, so no frame waits on the semaphores; the swapchain,
        // the surface's last user, is gone.
        unsafe {
            for &semaphore in &self.acquired {
                if semaphore != vk::Semaphore::null() {
                    self.device.destroy_semaphore(semaphore, None);
                }
            }
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::tests::{device_size, quad, rect};
    use crate::vulkan_context::assert_no_validation_errors;
    use crate::vulkan_renderer::FailPoint;
    use raw_window_handle as rwh;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Window handles that point at nothing: the renderer must refuse them before using
    /// them.
    struct X11Stub;

    impl rwh::HasWindowHandle for X11Stub {
        fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
            let handle = rwh::XlibWindowHandle::new(0x1234);
            // SAFETY: the handle is never used: the renderer refuses it.
            Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
        }
    }

    impl rwh::HasDisplayHandle for X11Stub {
        fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
            let display = NonNull::<c_void>::dangling();
            let handle = rwh::XlibDisplayHandle::new(Some(display), 0);
            // SAFETY: as above.
            Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
        }
    }

    #[test]
    fn an_x11_window_handle_is_refused() {
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let config = VulkanSurfaceConfig {
            size: Size {
                width: DevicePixels(64),
                height: DevicePixels(64),
            },
            transparent: false,
            preferred_present_mode: Some(vk::PresentModeKHR::MAILBOX),
        };
        let error = VulkanRenderer::new(Rc::clone(&gpu_context), &X11Stub, config, None)
            .err()
            .expect("an X11 window must be refused");
        assert!(
            format!("{error:#}").contains("Wayland"),
            "the error should say only Wayland is supported: {error:#}"
        );
        assert!(
            gpu_context.borrow().is_none(),
            "no context is opened for a refused window"
        );
    }

    /// A real Wayland toplevel, for the renderer to draw into: an `xdg_toplevel`
    /// configured by the compositor (a surface without a role is never shown, so FIFO
    /// presentation could wait on it for ever).
    mod wayland_window {
        use std::ffi::c_void;
        use std::ptr::NonNull;
        use wayland_client::protocol::{wl_compositor, wl_registry, wl_surface};
        use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
        use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

        #[derive(Default)]
        pub(super) struct State {
            compositor: Option<wl_compositor::WlCompositor>,
            wm_base: Option<xdg_wm_base::XdgWmBase>,
            configured: bool,
        }

        impl Dispatch<wl_registry::WlRegistry, ()> for State {
            fn event(
                state: &mut Self,
                registry: &wl_registry::WlRegistry,
                event: wl_registry::Event,
                _: &(),
                _: &Connection,
                qh: &QueueHandle<Self>,
            ) {
                if let wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } = event
                {
                    match interface.as_str() {
                        "wl_compositor" => {
                            state.compositor = Some(registry.bind(name, version.min(4), qh, ()))
                        }
                        "xdg_wm_base" => state.wm_base = Some(registry.bind(name, 1, qh, ())),
                        _ => {}
                    }
                }
            }
        }

        impl Dispatch<wl_compositor::WlCompositor, ()> for State {
            fn event(
                _: &mut Self,
                _: &wl_compositor::WlCompositor,
                _: wl_compositor::Event,
                _: &(),
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
            }
        }

        impl Dispatch<wl_surface::WlSurface, ()> for State {
            fn event(
                _: &mut Self,
                _: &wl_surface::WlSurface,
                _: wl_surface::Event,
                _: &(),
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
            }
        }

        impl Dispatch<xdg_wm_base::XdgWmBase, ()> for State {
            fn event(
                _: &mut Self,
                wm_base: &xdg_wm_base::XdgWmBase,
                event: xdg_wm_base::Event,
                _: &(),
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
                if let xdg_wm_base::Event::Ping { serial } = event {
                    wm_base.pong(serial);
                }
            }
        }

        impl Dispatch<xdg_surface::XdgSurface, ()> for State {
            fn event(
                state: &mut Self,
                xdg_surface: &xdg_surface::XdgSurface,
                event: xdg_surface::Event,
                _: &(),
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
                if let xdg_surface::Event::Configure { serial } = event {
                    xdg_surface.ack_configure(serial);
                    state.configured = true;
                }
            }
        }

        impl Dispatch<xdg_toplevel::XdgToplevel, ()> for State {
            fn event(
                _: &mut Self,
                _: &xdg_toplevel::XdgToplevel,
                _: xdg_toplevel::Event,
                _: &(),
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
            }
        }

        /// A configured toplevel on its own connection.
        pub(in super::super) struct TestWindow {
            connection: Connection,
            queue: EventQueue<State>,
            state: State,
            surface: wl_surface::WlSurface,
            xdg_surface: xdg_surface::XdgSurface,
            toplevel: xdg_toplevel::XdgToplevel,
        }

        /// Held by each test with a window, so they run one at a time: NVIDIA's driver
        /// (580.196.07) crashes in a swapchain call once another instance that made a
        /// Wayland surface, even on another `wl_display`, is destroyed, as each test's
        /// context is at its end. One process keeps one instance in use (a recovery reuses
        /// it), so the app doesn't meet this.
        static ONE_WINDOW_TEST_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

        impl TestWindow {
            /// A toplevel titled `title`, with the guard that keeps other window tests
            /// waiting, or `None` with a note when there is no Wayland session.
            pub(in super::super) fn open(
                title: &str,
            ) -> anyhow::Result<Option<(std::sync::MutexGuard<'static, ()>, Self)>> {
                if std::env::var_os("WAYLAND_DISPLAY").is_none() {
                    eprintln!("skipped: no Wayland session (WAYLAND_DISPLAY is not set)");
                    return Ok(None);
                }
                let guard = ONE_WINDOW_TEST_AT_A_TIME
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok(Self::open_window(title)?.map(|window| (guard, window)))
            }

            /// Another toplevel, for a test that already holds the guard.
            pub(in super::super) fn open_window(title: &str) -> anyhow::Result<Option<Self>> {
                let connection = Connection::connect_to_env()?;
                let mut queue = connection.new_event_queue();
                let qh = queue.handle();
                connection.display().get_registry(&qh, ());
                let mut state = State::default();
                queue.roundtrip(&mut state)?;
                let compositor = state
                    .compositor
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("no wl_compositor"))?;
                let wm_base = state
                    .wm_base
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("no xdg_wm_base"))?;
                let surface = compositor.create_surface(&qh, ());
                let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
                let toplevel = xdg_surface.get_toplevel(&qh, ());
                toplevel.set_title(title.to_string());
                surface.commit();
                while !state.configured {
                    queue.blocking_dispatch(&mut state)?;
                }
                Ok(Some(Self {
                    connection,
                    queue,
                    state,
                    surface,
                    xdg_surface,
                    toplevel,
                }))
            }

            /// Answers the compositor (pings, configures) between frames.
            pub(in super::super) fn dispatch(&mut self) -> anyhow::Result<()> {
                self.queue.roundtrip(&mut self.state)?;
                Ok(())
            }

            /// The window's handles, as the platform hands them to the renderer.
            pub(in super::super) fn handles(&self) -> RawWindow {
                RawWindow {
                    display: NonNull::new(self.connection.backend().display_ptr().cast())
                        .expect("the connection's wl_display"),
                    surface: NonNull::new(self.surface.id().as_ptr().cast())
                        .expect("the window's wl_surface"),
                }
            }
        }

        impl Drop for TestWindow {
            fn drop(&mut self) {
                self.toplevel.destroy();
                self.xdg_surface.destroy();
                self.surface.destroy();
                let _ = self.connection.flush();
            }
        }

        /// Raw handles, as `gpui_platform_linux`'s `RawWindow`.
        #[derive(Clone, Copy)]
        pub(in super::super) struct RawWindow {
            display: NonNull<c_void>,
            surface: NonNull<c_void>,
        }

        impl raw_window_handle::HasWindowHandle for RawWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                let handle = raw_window_handle::WaylandWindowHandle::new(self.surface);
                // SAFETY: the surface lives as long as its `TestWindow`, which every test
                // keeps past the renderer's resources.
                Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(handle.into()) })
            }
        }

        impl raw_window_handle::HasDisplayHandle for RawWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                let handle = raw_window_handle::WaylandDisplayHandle::new(self.display);
                // SAFETY: as above, for the connection's display.
                Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(handle.into()) })
            }
        }
    }

    use wayland_window::TestWindow;

    fn config(width: i32, height: i32) -> VulkanSurfaceConfig {
        VulkanSurfaceConfig {
            size: device_size(width, height),
            transparent: false,
            // As the platform asks.
            preferred_present_mode: Some(vk::PresentModeKHR::MAILBOX),
        }
    }

    fn scene(color: gpui::Hsla) -> Scene {
        let mut scene = Scene::default();
        let bounds = rect(8.0, 8.0, 32.0, 32.0);
        scene.insert_primitive(quad(bounds, bounds, color));
        scene.finish();
        scene
    }

    fn submitted_frames(renderer: &VulkanRenderer) -> u64 {
        renderer
            .gpu
            .as_ref()
            .expect("the renderer's GPU resources")
            .core
            .submitted_frames()
    }

    fn swapchain_extent_of(renderer: &VulkanRenderer) -> Option<vk::Extent2D> {
        let window = renderer.gpu.as_ref()?.window.as_ref()?;
        Some(window.swapchain.as_ref()?.config.extent)
    }

    /// Takes the context out of `gpu_context` and checks it: no validation error over its
    /// life, and nothing holding its allocator.
    fn finish(gpu_context: &GpuContext) {
        let context = gpu_context.borrow_mut().take().expect("the shared context");
        assert_eq!(
            context.retired_count(),
            0,
            "a replaced context is still kept"
        );
        assert_no_validation_errors(context);
    }

    #[test]
    fn a_wayland_window_draws_resizes_and_skips_zero_sizes() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut window)) = TestWindow::open("gpui_renderer_vulkan: draws")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut renderer = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &window.handles(),
            config(64, 48),
            None,
        )?;
        let red = scene(gpui::red());
        let blue = scene(gpui::blue());

        for _ in 0..3 {
            assert!(renderer.draw(&red), "a frame is presented");
            window.dispatch()?;
        }
        assert_eq!(
            swapchain_extent_of(&renderer),
            Some(vk::Extent2D {
                width: 64,
                height: 48
            })
        );

        renderer.update_drawable_size(device_size(100, 80));
        assert_eq!(renderer.viewport_size(), device_size(100, 80));
        for _ in 0..3 {
            assert!(renderer.draw(&blue), "a frame is presented after a resize");
            window.dispatch()?;
        }
        assert_eq!(
            swapchain_extent_of(&renderer),
            Some(vk::Extent2D {
                width: 100,
                height: 80
            })
        );

        // Review focus 1: no area, nothing drawn, and nothing submitted.
        for size in [device_size(0, 0), device_size(0, 80), device_size(100, 0)] {
            renderer.update_drawable_size(size);
            let before = submitted_frames(&renderer);
            assert!(!renderer.draw(&blue), "nothing is presented at {size:?}");
            assert_eq!(submitted_frames(&renderer), before, "no frame at {size:?}");
        }

        renderer.update_drawable_size(device_size(64, 48));
        assert!(
            renderer.draw(&red),
            "the window draws again once it has an area"
        );
        window.dispatch()?;
        assert!(!renderer.device_lost());

        drop(renderer);
        finish(&gpu_context);
        Ok(())
    }

    /// A frame that fails, before the pass or before it was even submitted, presents
    /// nothing, leaves no semaphore waiting, and the next frame is presented.
    #[test]
    fn a_failed_frame_is_not_presented_and_the_next_one_is() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut window)) =
            TestWindow::open("gpui_renderer_vulkan: failed frames")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut renderer = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &window.handles(),
            config(64, 48),
            None,
        )?;
        let red = scene(gpui::red());
        assert!(renderer.draw(&red));
        window.dispatch()?;

        for point in [
            FailPoint::BeforePass,
            FailPoint::BeforeBegin,
            FailPoint::BeforePass,
        ] {
            let core = &mut renderer.gpu.as_mut().expect("GPU resources").core;
            core.fail_next_frame(point);
            assert!(
                !renderer.draw(&red),
                "a frame failing at {point:?} is not presented"
            );
            assert!(!renderer.device_lost());
            for _ in 0..3 {
                assert!(
                    renderer.draw(&red),
                    "the frames after one failing at {point:?}"
                );
                window.dispatch()?;
            }
        }

        drop(renderer);
        finish(&gpu_context);
        Ok(())
    }

    /// The preferred outcome for the atlas a window keeps: once the renderer is destroyed,
    /// the atlas holds no image and no allocator, so the context is destroyed properly.
    #[test]
    fn after_destroy_the_atlas_holds_nothing_of_the_device() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut window)) = TestWindow::open("gpui_renderer_vulkan: destroy")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut renderer = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &window.handles(),
            config(32, 32),
            None,
        )?;
        let atlas: Arc<dyn gpui::PlatformAtlas> = renderer.sprite_atlas().clone();
        atlas
            .get_or_insert_with(crate::vulkan_atlas::tests::image_key(1), &mut || {
                Ok(Some((
                    device_size(4, 4),
                    std::borrow::Cow::Owned(vec![255u8; 4 * 4 * 4]),
                )))
            })?
            .expect("the tile is allocated");
        assert!(renderer.draw(&scene(gpui::red())));
        window.dispatch()?;

        renderer.destroy();
        assert!(!renderer.sprite_atlas().is_attached());
        assert!(renderer.gpu_specs().is_none());
        assert!(!renderer.draw(&scene(gpui::red())));
        // The context goes while the window still holds the atlas.
        finish(&gpu_context);
        assert!(
            atlas
                .get_or_insert_with(crate::vulkan_atlas::tests::image_key(2), &mut || {
                    Ok(Some((
                        device_size(4, 4),
                        std::borrow::Cow::Owned(vec![0u8; 4 * 4 * 4]),
                    )))
                })
                .is_err(),
            "a released atlas makes no textures"
        );
        drop(renderer);
        drop(atlas);
        Ok(())
    }

    /// An unconfigured surface draws nothing; a replaced one draws again, on the same
    /// device and atlas.
    #[test]
    fn a_replaced_surface_draws_again() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut window)) = TestWindow::open("gpui_renderer_vulkan: replace")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut renderer = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &window.handles(),
            config(48, 48),
            None,
        )?;
        let red = scene(gpui::red());
        assert!(renderer.draw(&red));
        window.dispatch()?;

        renderer.unconfigure_surface();
        assert!(!renderer.draw(&red), "nothing is drawn without a surface");
        renderer.replace_surface(&window.handles(), config(40, 40))?;
        for _ in 0..3 {
            assert!(renderer.draw(&red), "the replaced surface draws");
            window.dispatch()?;
        }
        assert_eq!(
            swapchain_extent_of(&renderer),
            Some(vk::Extent2D {
                width: 40,
                height: 40
            })
        );

        drop(renderer);
        finish(&gpu_context);
        Ok(())
    }

    /// Two windows share a context when its device is lost: the first to recover opens a
    /// new context, the second moves to it, and the old context is destroyed (not leaked)
    /// once neither uses it.
    #[test]
    fn two_windows_recover_from_one_device_loss() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut first_window)) =
            TestWindow::open("gpui_renderer_vulkan: recover 1")?
        else {
            return Ok(());
        };
        let Some(mut second_window) = TestWindow::open_window("gpui_renderer_vulkan: recover 2")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut first = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &first_window.handles(),
            config(48, 32),
            None,
        )?;
        let mut second = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &second_window.handles(),
            config(32, 48),
            None,
        )?;
        first.set_subpixel_layout(true);
        let red = scene(gpui::red());
        assert!(first.draw(&red));
        assert!(second.draw(&red));
        first_window.dispatch()?;
        second_window.dispatch()?;

        let (old_generation, old_errors) = {
            let context = gpu_context.borrow();
            let context = context.as_ref().expect("the context");
            (context.device_generation(), context.validation_errors())
        };
        first.simulate_device_loss();
        assert!(
            first.device_lost() && second.device_lost(),
            "both windows see the loss"
        );
        assert!(!first.draw(&red), "a lost device draws nothing");

        first.recover(&first_window.handles())?;
        let new_generation = gpu_context
            .borrow()
            .as_ref()
            .expect("the new context")
            .device_generation();
        assert_ne!(new_generation, old_generation);
        assert!(!first.device_lost());
        assert!(
            second.device_lost(),
            "the second window is still on the lost device"
        );
        assert_eq!(
            gpu_context
                .borrow()
                .as_ref()
                .map(VulkanContext::retired_count),
            Some(1),
            "the old context is kept while the second window uses it"
        );
        assert!(first.draw(&red));
        first_window.dispatch()?;

        second.recover(&second_window.handles())?;
        assert_eq!(
            gpu_context
                .borrow()
                .as_ref()
                .expect("the context")
                .device_generation(),
            new_generation,
            "the second window adopts the first one's context"
        );
        assert_eq!(
            gpu_context
                .borrow()
                .as_ref()
                .map(VulkanContext::retired_count),
            Some(0),
            "the old context is destroyed once neither window uses it"
        );
        assert_eq!(
            old_errors.load(Ordering::Relaxed),
            0,
            "the old context's validation"
        );
        for _ in 0..3 {
            assert!(first.draw(&red));
            assert!(second.draw(&red));
            first_window.dispatch()?;
            second_window.dispatch()?;
        }
        assert!(first.is_bgr, "the subpixel layout survives the recovery");

        drop(first);
        drop(second);
        finish(&gpu_context);
        Ok(())
    }

    /// A recovery that fails after moving the atlas to the new device releases the atlas
    /// again, rather than leaving it holding that device's allocator with no core to
    /// release it; the next recovery attaches it and draws.
    #[test]
    fn a_failed_recovery_leaves_the_atlas_released() -> anyhow::Result<()> {
        let Some((_one_at_a_time, mut window)) =
            TestWindow::open("gpui_renderer_vulkan: failed recovery")?
        else {
            return Ok(());
        };
        let gpu_context: GpuContext = Rc::new(RefCell::new(None));
        let mut renderer = VulkanRenderer::new(
            Rc::clone(&gpu_context),
            &window.handles(),
            config(48, 48),
            None,
        )?;
        let red = scene(gpui::red());
        assert!(renderer.draw(&red));
        window.dispatch()?;

        renderer.simulate_device_loss();
        renderer.fail_next_recovery();
        assert!(
            renderer.recover(&window.handles()).is_err(),
            "the recovery fails as asked"
        );
        assert!(renderer.device_lost(), "a failed recovery leaves it lost");
        assert!(
            !renderer.atlas.is_attached(),
            "the atlas holds no allocator after a failed recovery"
        );

        renderer.recover(&window.handles())?;
        assert!(renderer.atlas.is_attached());
        for _ in 0..3 {
            assert!(renderer.draw(&red), "the recovered window draws");
            window.dispatch()?;
        }

        renderer.destroy();
        assert!(
            !renderer.atlas.is_attached(),
            "destroy leaves the atlas holding nothing of the device"
        );
        drop(renderer);
        finish(&gpu_context);
        Ok(())
    }
}
