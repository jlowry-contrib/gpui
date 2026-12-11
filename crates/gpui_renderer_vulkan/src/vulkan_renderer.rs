//! The drawing core shared by the headless and the windowed renderers: the pipelines, the
//! depth image, the per-slot uniform and instance buffers and descriptor pools, and one
//! frame's recording, ported from `gpui_renderer_wgpu::wgpu_renderer`'s `render_frame` and
//! `record_frame`.
//!
//! A frame, in its slot's one command buffer:
//!
//! 1. `FrameSlots::begin`, which waits for the slot's last frame; the slot's descriptor
//!    pools are then reset.
//! 2. `VulkanAtlas::before_frame`: the atlas's clears and uploads.
//! 3. Every upload of the renderer's own: the instance arrays and the globals, through
//!    `write_buffer`.
//! 4. Every custom painter's `prepare`, once per painter however often it was painted;
//!    the painters are kept until the slot's fence.
//! 5. The descriptor sets, from the slot's pools, the atlas textures' among them.
//! 6. One dynamic-rendering pass, clearing colour and depth (`0.0`), drawing the opaque
//!    quads first, then the batches in the scene's order, each at its depth.
//! 7. `FrameSlots::submit`. A frame once begun is always submitted, even when a step
//!    before the pass fails.
use anyhow::{Context as _, Result, ensure};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpui::{
    AtlasTextureId, Bounds, DevicePixels, MonochromeSprite, PaintedPath, PathCurve, PathPaint,
    PathTile, PolychromeSprite, PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, Size,
    SubpixelSprite, Underline, get_gamma_correction_ratios, quad_depth, quad_depth_scale,
};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use crate::VulkanContext;
use crate::custom_paint::{
    VulkanCustomPaint, VulkanCustomPaintInfo, VulkanCustomPrepare, VulkanCustomTargets,
};
use crate::frame::{FRAMES_IN_FLIGHT, FrameSlot, FrameSlots};
use crate::layout::{GammaParams, GlobalParams};
use crate::pipelines::{DEPTH_COMPARE, DEPTH_FORMAT, PipelineLayouts, Pipelines};
use crate::vulkan_atlas::VulkanAtlas;

// From gpui_renderer_wgpu::wgpu_renderer::MAX_INSTANCE_BUFFER_SIZE
const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

/// The instance buffer's first size, as the wgpu renderer's.
const INITIAL_INSTANCE_CAPACITY: u64 = 2 * 1024 * 1024;

/// What one draw renders into: a colour image, in any layout (its contents are cleared),
/// left in `layout_after` once the frame has run.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderTarget {
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent2D,
    pub(crate) layout_after: vk::ImageLayout,
}

/// The drawing core of a renderer. Drop it before the context: dropping waits for its
/// frames, empties the atlas (destroying its images), then destroys everything else.
pub(crate) struct DrawCore {
    state: FrameState,
    frame_slots: FrameSlots,
}

/// Everything of the core but the frame slots, so a frame can borrow both.
struct FrameState {
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue_family: u32,
    allocator: Arc<Mutex<Allocator>>,
    /// The context's generation, handed to custom painters.
    device_generation: u64,
    atlas: Arc<VulkanAtlas>,
    // The pipelines go before the layouts they were made with.
    pipelines: Pipelines,
    layouts: PipelineLayouts,
    slots: Vec<SlotResources>,
    depth: Option<GpuImage>,
    limits: vk::PhysicalDeviceLimits,
    /// Where `GammaParams` starts in a slot's globals buffer.
    gamma_offset: u64,
    max_instance_data_size: u64,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    clear_color: [f32; 4],
    /// A simulated failure for the next frame, for tests.
    #[cfg(test)]
    fail_next: Option<FailPoint>,
}

/// Where a test makes a frame fail.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FailPoint {
    /// Before the frame slot is begun: nothing is submitted.
    BeforeBegin,
    /// Before the pass: the frame is submitted without it.
    BeforePass,
}

/// What a frame slot owns of the core: reset or reused only once the slot's fence has
/// signalled.
struct SlotResources {
    pools: DescriptorPools,
    /// `GlobalParams` at 0 and `GammaParams` at `gamma_offset`.
    globals: GpuBuffer,
    /// The frame's instance arrays, one after another.
    instances: GpuBuffer,
}

/// The descriptor sets of one frame.
struct FrameBindings {
    globals: vk::DescriptorSet,
    instances: InstanceBindings,
    /// A set per atlas texture the frame's sprites sample, from the slot's pools.
    textures: Vec<(AtlasTextureId, vk::DescriptorSet)>,
    depth_scale: f32,
}

// From gpui_renderer_wgpu::wgpu_renderer::InstanceBindings, as descriptor sets.
struct InstanceBindings {
    quads: vk::DescriptorSet,
    shadows: vk::DescriptorSet,
    path_tiles: vk::DescriptorSet,
    underlines: vk::DescriptorSet,
    monochrome_sprites: vk::DescriptorSet,
    subpixel_sprites: vk::DescriptorSet,
    polychrome_sprites: vk::DescriptorSet,
}

// From gpui_renderer_wgpu::wgpu_renderer::InstanceAllocation, on the storage-buffer
// transport (where the first instance is always 0), with the buffer it went to.
struct InstanceAllocation {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
}

/// Where each of a frame's instance arrays went, in the order the wgpu renderer's
/// `write_instances` writes them.
struct InstanceAllocations {
    quads: InstanceAllocation,
    shadows: InstanceAllocation,
    path_tiles: PathTileAllocations,
    underlines: InstanceAllocation,
    monochrome_sprites: InstanceAllocation,
    subpixel_sprites: InstanceAllocation,
    polychrome_sprites: InstanceAllocation,
}

// From gpui_renderer_wgpu::wgpu_renderer::PathTileBinding, before its binding: the three
// arrays the path tiles read. On the storage-buffer transport each is bound at its own
// offset, so its first instance, which wgpu passes as `paint_base` and `curve_base`, is 0.
struct PathTileAllocations {
    tiles: InstanceAllocation,
    curves: InstanceAllocation,
    paints: InstanceAllocation,
}

/// The scene's instance records, which the shaders read as they lie in memory.
///
/// # Safety
///
/// Implemented only for gpui's `#[repr(C)]` instance records, laid out as the WGSL declares
/// them (`layout.rs` checks each against naga's layout). Every field is a 4-byte scalar
/// (`f32`, `u32`, `i32`, a `#[repr(C)]` fieldless enum) or a `#[repr(C)]` record of them,
/// so `#[repr(C)]` puts no padding between them and every byte of a value is initialised.
unsafe trait InstanceRecord: Copy + 'static {}

// SAFETY: for each, as `InstanceRecord` requires; `layout.rs`'s test checks the layouts.
unsafe impl InstanceRecord for Quad {}
// SAFETY: as above.
unsafe impl InstanceRecord for Shadow {}
// SAFETY: as above.
unsafe impl InstanceRecord for Underline {}
// SAFETY: as above.
unsafe impl InstanceRecord for PathTile {}
// SAFETY: as above.
unsafe impl InstanceRecord for PathCurve {}
// SAFETY: as above.
unsafe impl InstanceRecord for PathPaint {}
// SAFETY: as above.
unsafe impl InstanceRecord for MonochromeSprite {}
// SAFETY: as above.
unsafe impl InstanceRecord for SubpixelSprite {}
// SAFETY: as above.
unsafe impl InstanceRecord for PolychromeSprite {}

// From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::instance_bytes, made safe by
// the `InstanceRecord` bound.
fn instance_bytes<T: InstanceRecord>(instances: &[T]) -> &[u8] {
    // SAFETY: `InstanceRecord` guarantees every byte of a `T` is initialised; the slice
    // covers exactly `instances`, which it borrows, and `u8` has no alignment.
    unsafe { std::slice::from_raw_parts(instances.as_ptr().cast::<u8>(), size_of_val(instances)) }
}

impl DrawCore {
    /// A core drawing onto targets of `color_format`, cleared to `clear_color`, blending
    /// with premultiplied or straight alpha.
    pub(crate) fn new(
        context: &VulkanContext,
        atlas: Arc<VulkanAtlas>,
        color_format: vk::Format,
        premultiplied_alpha: bool,
        clear_color: [f32; 4],
    ) -> Result<Self> {
        let device = context.device().clone();
        let allocator = context.allocator();
        // SAFETY: the physical device belongs to the context's instance.
        let limits = unsafe {
            context
                .instance()
                .get_physical_device_properties(context.physical_device())
        }
        .limits;
        let dual_source_blending = context.supports_dual_source_blending();
        let layouts = PipelineLayouts::new(&device)?;
        let pipelines = Pipelines::new(
            &device,
            &layouts,
            color_format,
            premultiplied_alpha,
            dual_source_blending,
        )?;
        let gamma_offset = (size_of::<GlobalParams>() as u64)
            .next_multiple_of(limits.min_uniform_buffer_offset_alignment.max(1));
        let globals_size = gamma_offset + size_of::<GammaParams>() as u64;
        let max_instance_data_size =
            u64::from(limits.max_storage_buffer_range).min(MAX_INSTANCE_BUFFER_SIZE);
        let mut slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            slots.push(SlotResources {
                pools: DescriptorPools::new(&device),
                globals: GpuBuffer::new(
                    &device,
                    &allocator,
                    globals_size,
                    vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    "gpui globals",
                )?,
                instances: GpuBuffer::new(
                    &device,
                    &allocator,
                    INITIAL_INSTANCE_CAPACITY.min(max_instance_data_size),
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    "gpui instances",
                )?,
            });
        }
        let frame_slots = FrameSlots::new(context)?;
        Ok(Self {
            state: FrameState {
                instance: context.instance().clone(),
                physical_device: context.physical_device(),
                device,
                queue_family: context.queue_family_index(),
                allocator,
                device_generation: context.device_generation(),
                atlas,
                pipelines,
                layouts,
                slots,
                depth: None,
                limits,
                gamma_offset,
                max_instance_data_size,
                rendering_params: RenderingParameters::new(),
                is_bgr: false,
                dual_source_blending,
                clear_color,
                #[cfg(test)]
                fail_next: None,
            },
            frame_slots,
        })
    }

    /// The device the core draws with.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn device(&self) -> &ash::Device {
        &self.state.device
    }

    /// The allocator the core allocates from.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn allocator(&self) -> &Arc<Mutex<Allocator>> {
        &self.state.allocator
    }

    /// The core's sprite atlas.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn atlas(&self) -> &Arc<VulkanAtlas> {
        &self.state.atlas
    }

    /// The colour format the pipelines draw onto now.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn color_format(&self) -> vk::Format {
        self.state.pipelines.color_format
    }

    /// The largest target side the device allows.
    pub(crate) fn max_texture_size(&self) -> u32 {
        self.state.limits.max_image_dimension2_d
    }

    /// Whether subpixel sprites are drawn with dual-source blending, rather than as
    /// monochrome ones.
    pub(crate) fn supports_dual_source_blending(&self) -> bool {
        self.state.pipelines.subpixel_sprites.is_some()
    }

    /// Sets whether subpixel text is laid out blue-green-red.
    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.state.is_bgr = is_bgr;
    }

    /// The fence of the frame submitted last, for tests.
    #[cfg(test)]
    pub(crate) fn last_submitted_fence(&self) -> vk::Fence {
        self.frame_slots.last_submitted_fence()
    }

    /// Makes the pipelines draw onto `color_format` with premultiplied or straight alpha,
    /// rebuilding them (after waiting for the frames, which may still bind the old ones)
    /// when either changed. A window calls it before acquiring an image, so a frame can't
    /// fail here with an image acquired.
    pub(crate) fn set_target(
        &mut self,
        color_format: vk::Format,
        premultiplied_alpha: bool,
    ) -> Result<()> {
        let pipelines = &self.state.pipelines;
        if pipelines.color_format == color_format
            && pipelines.premultiplied_alpha == premultiplied_alpha
        {
            return Ok(());
        }
        self.frame_slots.wait_idle()?;
        self.state.pipelines = Pipelines::new(
            &self.state.device,
            &self.state.layouts,
            color_format,
            premultiplied_alpha,
            self.state.dual_source_blending,
        )?;
        Ok(())
    }

    /// Waits for the last frame of the slot the next frame uses, and returns its index.
    pub(crate) fn wait_for_next_slot(&mut self) -> Result<usize> {
        self.frame_slots.wait_for_next()
    }

    /// How many frames have reached the queue.
    pub(crate) fn submitted_frames(&self) -> u64 {
        self.frame_slots.submitted()
    }

    /// Makes the next frame fail at `point`, for tests.
    #[cfg(test)]
    pub(crate) fn fail_next_frame(&mut self, point: FailPoint) {
        self.state.fail_next = Some(point);
    }

    /// Draws `scene` into `target` in one frame, and submits it without waiting for it.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn draw(&mut self, scene: &Scene, target: RenderTarget) -> Result<()> {
        self.draw_and_submit(scene, target, &[], &[])
    }

    /// As [`DrawCore::draw`], with the submission waiting on and signalling the given
    /// semaphores (a swapchain image's).
    pub(crate) fn draw_and_submit(
        &mut self,
        scene: &Scene,
        target: RenderTarget,
        wait: &[vk::SemaphoreSubmitInfo<'_>],
        signal: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<()> {
        self.draw_then(scene, target, wait, signal, |_, _| {})
    }

    /// As [`DrawCore::draw_and_submit`], recording `after` into the frame once the target
    /// is in `layout_after` (the headless renderer's copy out). `after` isn't called when a
    /// step before the pass fails.
    pub(crate) fn draw_then(
        &mut self,
        scene: &Scene,
        target: RenderTarget,
        wait: &[vk::SemaphoreSubmitInfo<'_>],
        signal: &[vk::SemaphoreSubmitInfo<'_>],
        after: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let max = self.max_texture_size();
        ensure!(
            target.extent.width > 0 && target.extent.height > 0,
            "invalid render target size: {:?}",
            target.extent
        );
        ensure!(
            target.extent.width <= max && target.extent.height <= max,
            "render target size {:?} exceeds maximum texture dimension {max}",
            target.extent
        );
        let premultiplied_alpha = self.state.pipelines.premultiplied_alpha;
        self.set_target(target.format, premultiplied_alpha)?;
        #[cfg(test)]
        if self.state.fail_next == Some(FailPoint::BeforeBegin) {
            self.state.fail_next = None;
            anyhow::bail!("a simulated failure before the frame began");
        }

        let mut frame = self.frame_slots.begin()?;
        let cmd = frame.command_buffer;
        let prepared = self.state.prepare(&mut frame, scene, target.extent);
        let result = prepared.map(|bindings| {
            self.state.record_pass(cmd, scene, &target, &bindings);
            after(&self.state.device, cmd);
        });
        // Submitted whatever happened: the slot's command buffer was begun.
        self.frame_slots.submit(wait, signal)?;
        result
    }

    /// Records commands into a frame of their own, submits it, and waits for every frame
    /// to finish. For the headless renderer's readback, in tests.
    #[cfg(test)]
    pub(crate) fn submit_and_wait(
        &mut self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let frame = self.frame_slots.begin()?;
        let cmd = frame.command_buffer;
        let index = frame.index;
        self.state.slots[index].pools.reset();
        record(&self.state.device, cmd);
        self.frame_slots.submit(&[], &[])?;
        self.frame_slots.wait_idle()
    }

    /// Waits for every submitted frame to finish.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn wait_idle(&mut self) -> Result<()> {
        self.frame_slots.wait_idle()
    }
}

impl Drop for DrawCore {
    fn drop(&mut self) {
        if let Err(error) = self.frame_slots.wait_idle() {
            log::error!("{error:#}");
        }
        // The atlas can outlive the core (a window keeps clones of it), but its images must
        // not outlive the device; no frame samples them any more.
        self.state.atlas.release_textures();
        // The fields drop next: the buffers, images, pools and pipelines, then the frame
        // slots with what they kept, the custom painters among it.
    }
}

impl FrameState {
    /// Steps 1 to 5 of a frame: everything recorded before the pass. Returns the frame's
    /// descriptor sets.
    fn prepare(
        &mut self,
        frame: &mut FrameSlot<'_>,
        scene: &Scene,
        extent: vk::Extent2D,
    ) -> Result<FrameBindings> {
        let cmd = frame.command_buffer;
        let slot = frame.index;
        self.slots[slot].pools.reset();
        self.atlas.before_frame(cmd, frame.uploads);
        #[cfg(test)]
        if self.fail_next == Some(FailPoint::BeforePass) {
            self.fail_next = None;
            anyhow::bail!("a simulated failure before the pass");
        }
        self.ensure_depth_image(frame, extent)?;

        // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::render_frame and
        // record_frame: the gamma, the instances, then the globals.
        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        let globals_buffer = self.slots[slot].globals.buffer;
        frame.uploads.write_buffer(
            cmd,
            globals_buffer,
            self.gamma_offset,
            bytemuck::bytes_of(&gamma_params),
        )?;

        let allocations = self.write_instances(frame, scene).with_context(|| {
            format!(
                "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} \
                 monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.subpixel_sprites.len(),
                scene.polychrome_sprites.len(),
            )
        })?;

        let depth_scale = quad_depth_scale(scene.quads.len());
        let globals = GlobalParams {
            viewport_size: [extent.width as f32, extent.height as f32],
            // The path arrays' first instances: on the storage-buffer transport each array
            // is bound at its own offset, so both are 0.
            path_paint_base: 0,
            path_curve_base: 0,
            depth_scale,
            quad_count: scene.quads.len() as u32,
            premultiplied_alpha: self.pipelines.premultiplied_alpha as u32,
            pad: 0,
        };
        frame
            .uploads
            .write_buffer(cmd, globals_buffer, 0, bytemuck::bytes_of(&globals))?;

        self.prepare_custom_painters(frame, scene, extent);

        let instances = self.write_instance_sets(slot, globals_buffer, &allocations)?;
        let textures = self.write_texture_sets(slot, scene)?;
        Ok(FrameBindings {
            globals: instances.0,
            instances: instances.1,
            textures,
            depth_scale,
        })
    }

    /// Step 4: each custom painter in the scene prepares once, however often it was
    /// painted, and is kept until the slot's fence.
    // From the custom-painter loop of gpui_renderer_wgpu::wgpu_renderer::
    // WgpuRendererCore::record_frame.
    fn prepare_custom_painters(
        &self,
        frame: &mut FrameSlot<'_>,
        scene: &Scene,
        extent: vk::Extent2D,
    ) {
        let mut prepared: Vec<*const ()> = Vec::new();
        for custom in &scene.customs {
            let Some(paint) = custom.painter.downcast_ref::<VulkanCustomPaint>() else {
                continue;
            };
            let key = Arc::as_ptr(&paint.0).cast::<()>();
            if prepared.contains(&key) {
                continue;
            }
            prepared.push(key);
            let mut context = VulkanCustomPrepare::new(
                &self.instance,
                self.physical_device,
                &self.device,
                self.queue_family,
                frame.command_buffer,
                self.custom_targets(),
                device_size(extent),
                Arc::clone(&self.allocator),
                frame.index,
                FRAMES_IN_FLIGHT,
                self.device_generation,
                frame.uploads,
            );
            paint.0.prepare(&mut context);
            // The painter's objects may be in use until the frame's fence.
            frame.keep_until_fence(Box::new(Arc::clone(&paint.0)));
        }
    }

    fn custom_targets(&self) -> VulkanCustomTargets {
        VulkanCustomTargets {
            color_format: self.pipelines.color_format,
            depth_format: DEPTH_FORMAT,
            depth_compare: DEPTH_COMPARE,
            sample_count: vk::SampleCountFlags::TYPE_1,
        }
    }

    /// The globals set and one set per instance array, written.
    fn write_instance_sets(
        &mut self,
        slot: usize,
        globals_buffer: vk::Buffer,
        allocations: &InstanceAllocations,
    ) -> Result<(vk::DescriptorSet, InstanceBindings)> {
        let instances = self.layouts.instances;
        let sets = self.slots[slot].pools.allocate(&[
            self.layouts.globals,
            instances,
            instances,
            self.layouts.path_tiles,
            instances,
            instances,
            instances,
            instances,
        ])?;
        let globals_info = [vk::DescriptorBufferInfo {
            buffer: globals_buffer,
            offset: 0,
            range: size_of::<GlobalParams>() as u64,
        }];
        let gamma_info = [vk::DescriptorBufferInfo {
            buffer: globals_buffer,
            offset: self.gamma_offset,
            range: size_of::<GammaParams>() as u64,
        }];
        let info = |allocation: &InstanceAllocation| {
            [vk::DescriptorBufferInfo {
                buffer: allocation.buffer,
                offset: allocation.offset,
                range: allocation.size,
            }]
        };
        let infos = [
            info(&allocations.quads),
            info(&allocations.shadows),
            info(&allocations.path_tiles.tiles),
            info(&allocations.path_tiles.curves),
            info(&allocations.path_tiles.paints),
            info(&allocations.underlines),
            info(&allocations.monochrome_sprites),
            info(&allocations.subpixel_sprites),
            info(&allocations.polychrome_sprites),
        ];
        let uniform = |set: vk::DescriptorSet, binding: u32, info| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(info)
        };
        let storage = |set: vk::DescriptorSet, binding: u32, info| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        };
        let writes = [
            uniform(sets[0], 0, &globals_info),
            uniform(sets[0], 1, &gamma_info),
            storage(sets[1], 0, &infos[0]),
            storage(sets[2], 0, &infos[1]),
            storage(sets[3], 0, &infos[2]),
            storage(sets[3], 1, &infos[3]),
            storage(sets[3], 2, &infos[4]),
            storage(sets[4], 0, &infos[5]),
            storage(sets[5], 0, &infos[6]),
            storage(sets[6], 0, &infos[7]),
            storage(sets[7], 0, &infos[8]),
        ];
        // SAFETY: the sets were just allocated from the slot's pool and no command buffer
        // uses them yet; the buffers are live and the ranges lie inside them.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok((
            sets[0],
            InstanceBindings {
                quads: sets[1],
                shadows: sets[2],
                path_tiles: sets[3],
                underlines: sets[4],
                monochrome_sprites: sets[5],
                subpixel_sprites: sets[6],
                polychrome_sprites: sets[7],
            },
        ))
    }

    /// A texture set for each atlas texture the scene's sprites sample, from the slot's
    /// pools. A texture the atlas has dropped gets none; its sprites are skipped.
    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::prepare_texture_bind_groups,
    // without the cache: sets come from the slot's pools, which are reset every frame.
    fn write_texture_sets(
        &mut self,
        slot: usize,
        scene: &Scene,
    ) -> Result<Vec<(AtlasTextureId, vk::DescriptorSet)>> {
        let mut texture_ids: Vec<AtlasTextureId> = Vec::new();
        for batch in scene.batches() {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }
        // Looked up after `before_frame`, which has cleared every new texture.
        let views: Vec<(AtlasTextureId, vk::ImageView)> = texture_ids
            .into_iter()
            .filter_map(|id| Some((id, self.atlas.texture_view(id)?)))
            .collect();
        if views.is_empty() {
            return Ok(Vec::new());
        }
        let layouts = vec![self.layouts.texture; views.len()];
        let sets = self.slots[slot].pools.allocate(&layouts)?;
        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = views
            .iter()
            .map(|&(_, view)| {
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }]
            })
            .collect();
        let sampler_info = [vk::DescriptorImageInfo {
            sampler: self.layouts.atlas_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let mut writes = Vec::with_capacity(views.len() * 2);
        for (set, image_info) in sets.iter().zip(&image_infos) {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(image_info),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&sampler_info),
            );
        }
        // SAFETY: the sets were just allocated from the slot's pool and no command buffer
        // uses them yet; the views and the sampler are live, and every atlas image is in
        // SHADER_READ_ONLY_OPTIMAL once `before_frame` has run.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(views
            .iter()
            .zip(sets)
            .map(|(&(id, _), set)| (id, set))
            .collect())
    }

    /// Makes the depth image the target's size, keeping a replaced one until the frame's
    /// fence (frames before it may still use it).
    fn ensure_depth_image(
        &mut self,
        frame: &mut FrameSlot<'_>,
        extent: vk::Extent2D,
    ) -> Result<()> {
        if self
            .depth
            .as_ref()
            .is_some_and(|depth| depth.extent == extent)
        {
            return Ok(());
        }
        let depth = GpuImage::new(
            &self.device,
            &self.allocator,
            DEPTH_FORMAT,
            extent,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            "gpui depth",
        )?;
        if let Some(old) = self.depth.replace(depth) {
            frame.keep_until_fence(Box::new(old));
        }
        Ok(())
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::write_instances.
    fn write_instances(
        &mut self,
        frame: &mut FrameSlot<'_>,
        scene: &Scene,
    ) -> Result<InstanceAllocations> {
        let mut offset = 0;
        Ok(InstanceAllocations {
            quads: self.write_instance_data(frame, &mut offset, &scene.quads)?,
            shadows: self.write_instance_data(frame, &mut offset, &scene.shadows)?,
            path_tiles: self.write_path_tiles(frame, &mut offset, scene)?,
            underlines: self.write_instance_data(frame, &mut offset, &scene.underlines)?,
            monochrome_sprites: self.write_instance_data(
                frame,
                &mut offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_data(
                frame,
                &mut offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_data(
                frame,
                &mut offset,
                &scene.polychrome_sprites,
            )?,
        })
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::write_path_tiles, on the
    // storage-buffer transport: the paths' paints, curves and tiles, as `PaintedPath`
    // tiles them, each array bound at its own offset.
    fn write_path_tiles(
        &mut self,
        frame: &mut FrameSlot<'_>,
        instance_offset: &mut u64,
        scene: &Scene,
    ) -> Result<PathTileAllocations> {
        let mut paint_data = Vec::with_capacity(scene.paths.len());
        let mut curve_data = Vec::new();
        let mut tile_data = Vec::new();
        for path in &scene.paths {
            path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
        }

        // All three arrays are bound together, so (as wgpu does) they go in one buffer:
        // a grow partway through would split them.
        let reserved = self.instance_allocation_bound(&paint_data)
            + self.instance_allocation_bound(&curve_data)
            + self.instance_allocation_bound(&tile_data);
        self.reserve_instance_data(frame, instance_offset, reserved)?;

        let paints = self.write_instance_data(frame, instance_offset, &paint_data)?;
        let curves = self.write_instance_data(frame, instance_offset, &curve_data)?;
        let tiles = self.write_instance_data(frame, instance_offset, &tile_data)?;
        Ok(PathTileAllocations {
            tiles,
            curves,
            paints,
        })
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::write_instance_data, on the
    // storage-buffer transport, through the slot's upload area.
    fn write_instance_data<T: InstanceRecord>(
        &mut self,
        frame: &mut FrameSlot<'_>,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = instance_bytes(instances);
        let (alignment, allocation_size) = self.instance_allocation_layout(data.len() as u64);
        let slot = frame.index;
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.slots[slot].instances.size {
            self.grow_instance_data(frame, allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;
        let buffer = self.slots[slot].instances.buffer;
        frame
            .uploads
            .write_buffer(frame.command_buffer, buffer, offset, data)?;
        Ok(InstanceAllocation {
            buffer,
            offset,
            size: allocation_size,
        })
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::instance_allocation_layout,
    // the storage-buffer branch.
    /// The alignment of an allocation of `byte_len` bytes, and the bytes it takes up from
    /// that aligned offset.
    fn instance_allocation_layout(&self, byte_len: u64) -> (u64, u64) {
        // A descriptor's range can't be 0, so empty primitive arrays still reserve the
        // 16-byte minimum.
        let size = byte_len.max(16);
        (self.limits.min_storage_buffer_offset_alignment.max(1), size)
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::instance_allocation_bound
    /// The most space `instances` can take up, including alignment padding.
    fn instance_allocation_bound<T>(&self, instances: &[T]) -> u64 {
        let (alignment, allocation_size) =
            self.instance_allocation_layout(size_of_val(instances) as u64);
        alignment + allocation_size
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::reserve_instance_data
    /// Grows the instance data up front if `size` more bytes won't fit, so the
    /// allocations that follow land in the same buffer.
    fn reserve_instance_data(
        &mut self,
        frame: &mut FrameSlot<'_>,
        instance_offset: &mut u64,
        size: u64,
    ) -> Result<()> {
        if *instance_offset + size > self.slots[frame.index].instances.size {
            self.grow_instance_data(frame, size)?;
            *instance_offset = 0;
        }
        Ok(())
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::grow_instance_data, for the
    // current slot's buffer.
    fn grow_instance_data(&mut self, frame: &mut FrameSlot<'_>, required: u64) -> Result<()> {
        let current = self.slots[frame.index].instances.size;
        let capacity = (current * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        ensure!(
            capacity > current,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!("instance data grown from {current} to {capacity}");
        let grown = GpuBuffer::new(
            &self.device,
            &self.allocator,
            capacity,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            "gpui instances",
        )?;
        // Descriptor sets written earlier in the frame point at the old buffer, which the
        // frame reads: it is kept until the frame's fence.
        let old = std::mem::replace(&mut self.slots[frame.index].instances, grown);
        frame.keep_until_fence(Box::new(old));
        Ok(())
    }

    /// Step 6: the pass, between the target's and the depth image's layout changes.
    fn record_pass(
        &self,
        cmd: vk::CommandBuffer,
        scene: &Scene,
        target: &RenderTarget,
        bindings: &FrameBindings,
    ) {
        let Some(depth) = &self.depth else {
            // `prepare` made it.
            return;
        };
        let extent = target.extent;
        self.begin_pass(cmd, target, depth);
        let viewport = |min_depth: f32, max_depth: f32| vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth,
            max_depth,
        };
        self.bind_frame_state(cmd, extent, viewport(0.0, 1.0), bindings);

        // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::record_frame.
        let pipelines = &self.pipelines;
        let layouts = &self.layouts;
        let instances = &bindings.instances;
        self.draw_instances(
            cmd,
            layouts.instances_pipeline_layout,
            instances.quads,
            pipelines.opaque_quads,
            0..scene.quads.len(),
        );
        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth. In every other batch type, the
            // depth is fixed to the position of the quad cursor.
            let (minimum_depth, maximum_depth) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, bindings.depth_scale);
                (depth, depth)
            };
            let batch_viewport = viewport(minimum_depth, maximum_depth);
            // SAFETY: `cmd` is recording inside the pass; the depths lie in [0, 1].
            unsafe { self.device.cmd_set_viewport(cmd, 0, &[batch_viewport]) };

            match batch {
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_instances(
                        cmd,
                        layouts.instances_pipeline_layout,
                        instances.quads,
                        pipelines.quads,
                        range,
                    );
                }
                PrimitiveBatch::Shadows(range) => self.draw_instances(
                    cmd,
                    layouts.instances_pipeline_layout,
                    instances.shadows,
                    pipelines.shadows,
                    range,
                ),
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_instances(
                        cmd,
                        layouts.path_tiles_pipeline_layout,
                        instances.path_tiles,
                        pipelines.path_tiles,
                        tiles_start..path_tile_cursor,
                    );
                }
                PrimitiveBatch::Underlines(range) => self.draw_instances(
                    cmd,
                    layouts.instances_pipeline_layout,
                    instances.underlines,
                    pipelines.underlines,
                    range,
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self.draw_sprites(
                    cmd,
                    bindings,
                    instances.monochrome_sprites,
                    texture_id,
                    pipelines.mono_sprites,
                    range,
                ),
                PrimitiveBatch::SubpixelSprites { texture_id, range } => self.draw_sprites(
                    cmd,
                    bindings,
                    instances.subpixel_sprites,
                    texture_id,
                    // Without dual-source blending, as monochrome sprites, as wgpu does.
                    pipelines.subpixel_sprites.unwrap_or(pipelines.mono_sprites),
                    range,
                ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self.draw_sprites(
                    cmd,
                    bindings,
                    instances.polychrome_sprites,
                    texture_id,
                    pipelines.poly_sprites,
                    range,
                ),
                PrimitiveBatch::Customs(range) => {
                    self.paint_customs(cmd, scene, range, extent, batch_viewport);
                    // Put back what the painters may have changed: the viewport, the
                    // scissor and set 0. Every draw binds its own pipeline and sets 1 and 2.
                    self.bind_frame_state(cmd, extent, batch_viewport, bindings);
                }
                // Surfaces are macOS-only for video playback, and native views are only
                // composited by the Metal renderer.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
        }
        self.end_pass(cmd, target);
    }

    /// Sets the viewport, a scissor over the whole target, and binds the globals at set 0.
    fn bind_frame_state(
        &self,
        cmd: vk::CommandBuffer,
        extent: vk::Extent2D,
        viewport: vk::Viewport,
        bindings: &FrameBindings,
    ) {
        let scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        };
        // SAFETY: `cmd` is recording inside the pass; the globals set was written by
        // `prepare` for a layout every pipeline layout shares at set 0.
        unsafe {
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layouts.instances_pipeline_layout,
                0,
                &[bindings.globals],
                &[],
            );
        }
    }

    /// The custom painters of a `Customs` batch, each scissored to its visible part.
    // From the `PrimitiveBatch::Customs` arm of gpui_renderer_wgpu::wgpu_renderer::
    // WgpuRendererCore::record_frame.
    fn paint_customs(
        &self,
        cmd: vk::CommandBuffer,
        scene: &Scene,
        range: Range<usize>,
        extent: vk::Extent2D,
        viewport: vk::Viewport,
    ) {
        let targets = self.custom_targets();
        let viewport_size = device_size(extent);
        for custom in &scene.customs[range] {
            let Some(paint) = custom.painter.downcast_ref::<VulkanCustomPaint>() else {
                continue;
            };
            let visible = custom
                .bounds
                .intersect(&custom.content_mask.bounds)
                .intersect(&target_bounds(extent));
            let Some(scissor) = scissor_for(visible, extent) else {
                continue;
            };
            // SAFETY: `cmd` is recording inside the pass; the scissor lies inside the
            // target, with a non-negative offset, and the viewport's depths in [0, 1].
            unsafe {
                self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                self.device.cmd_set_scissor(cmd, 0, &[scissor]);
            }
            paint.0.paint(
                cmd,
                &VulkanCustomPaintInfo {
                    bounds: custom.bounds,
                    visible_bounds: visible,
                    viewport_size,
                    targets,
                },
            );
        }
    }

    /// Moves the target and the depth image to attachment layouts (their contents are
    /// cleared) and begins rendering.
    fn begin_pass(&self, cmd: vk::CommandBuffer, target: &RenderTarget, depth: &GpuImage) {
        let image_barriers = [
            // Whatever used the target before (a copy out, a presentation, an earlier
            // frame) finishes first.
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(target.image)
                .subresource_range(subresource_range(vk::ImageAspectFlags::COLOR)),
            // The depth image is shared by the frames in flight: an earlier frame's depth
            // tests finish first. DEPTH_STENCIL_ATTACHMENT_OPTIMAL, as the depth-only
            // layouts need `separateDepthStencilLayouts`, which isn't enabled.
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(DEPTH_STAGES)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(DEPTH_STAGES)
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(depth.image)
                .subresource_range(subresource_range(vk::ImageAspectFlags::DEPTH)),
        ];
        let [r, g, b, a] = self.clear_color;
        let color_attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [r, g, b, a],
                },
            })];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: target.extent,
            })
            .layer_count(1)
            .color_attachments(&color_attachments)
            .depth_attachment(&depth_attachment);
        // SAFETY: `cmd` is recording outside a pass; the target and depth image are live,
        // of the target's extent, and the barrier moves them to the layouts named.
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&image_barriers),
            );
            self.device.cmd_begin_rendering(cmd, &rendering);
        }
    }

    /// Ends rendering and moves the target to `layout_after`.
    fn end_pass(&self, cmd: vk::CommandBuffer, target: &RenderTarget) {
        let (dst_stage, dst_access) = if target.layout_after == vk::ImageLayout::PRESENT_SRC_KHR {
            // Presentation waits on the submission's semaphore.
            (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
        } else {
            (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            )
        };
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(target.layout_after)
            .image(target.image)
            .subresource_range(subresource_range(vk::ImageAspectFlags::COLOR))];
        // SAFETY: `cmd` is recording inside the pass `begin_pass` began.
        unsafe {
            self.device.cmd_end_rendering(cmd);
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            );
        }
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::draw_instances.
    fn draw_instances(
        &self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        instances: vk::DescriptorSet,
        pipeline: vk::Pipeline,
        range: Range<usize>,
    ) {
        if range.is_empty() {
            return;
        }
        // SAFETY: `cmd` is recording inside the pass; `layout` is the pipeline's, it shares
        // set 0 with the layout the globals were bound with, and `instances` (set 1) holds
        // the range's records.
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                1,
                &[instances],
                &[],
            );
            self.device
                .cmd_draw(cmd, 4, range.len() as u32, 0, range.start as u32);
        }
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::draw_sprites.
    fn draw_sprites(
        &self,
        cmd: vk::CommandBuffer,
        bindings: &FrameBindings,
        sprites: vk::DescriptorSet,
        texture_id: AtlasTextureId,
        pipeline: vk::Pipeline,
        range: Range<usize>,
    ) {
        if range.is_empty() {
            return;
        }
        // The atlas has released this texture; the batch belongs to a stale paint that
        // will be replaced once its view re-renders.
        let Some(&(_, texture)) = bindings.textures.iter().find(|(id, _)| *id == texture_id) else {
            return;
        };
        // SAFETY: `cmd` is recording inside the pass; the sprites layout shares set 0 with
        // the layout the globals were bound with, `sprites` (set 1) holds the range's
        // records and `texture` (set 2) the atlas texture they sample.
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layouts.sprites_pipeline_layout,
                1,
                &[sprites, texture],
                &[],
            );
            self.device
                .cmd_draw(cmd, 4, range.len() as u32, 0, range.start as u32);
        }
    }
}

fn device_size(extent: vk::Extent2D) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(extent.width as i32),
        height: DevicePixels(extent.height as i32),
    }
}

/// The whole target, in scaled pixels.
fn target_bounds(extent: vk::Extent2D) -> Bounds<ScaledPixels> {
    Bounds {
        origin: Default::default(),
        size: Size {
            width: ScaledPixels(extent.width as f32),
            height: ScaledPixels(extent.height as f32),
        },
    }
}

/// The scissor of a custom paint's visible part, rounded out to whole pixels and clamped to
/// the target (Vulkan rejects a negative offset), or `None` when nothing is visible.
// From the scissor of the `PrimitiveBatch::Customs` arm of gpui_renderer_wgpu::
// wgpu_renderer::WgpuRendererCore::record_frame.
fn scissor_for(visible: Bounds<ScaledPixels>, extent: vk::Extent2D) -> Option<vk::Rect2D> {
    let (width, height) = (extent.width as f32, extent.height as f32);
    let x = visible.origin.x.0.floor().clamp(0.0, width);
    let y = visible.origin.y.0.floor().clamp(0.0, height);
    let right = (visible.origin.x.0 + visible.size.width.0)
        .ceil()
        .clamp(0.0, width);
    let bottom = (visible.origin.y.0 + visible.size.height.0)
        .ceil()
        .clamp(0.0, height);
    // NaN bounds fail these too.
    if !(right > x && bottom > y) {
        return None;
    }
    Some(vk::Rect2D {
        offset: vk::Offset2D {
            x: x as i32,
            y: y as i32,
        },
        extent: vk::Extent2D {
            width: (right - x) as u32,
            height: (bottom - y) as u32,
        },
    })
}

const DEPTH_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
);

fn subresource_range(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// The descriptor pools of one frame slot: a set is taken from the last pool, and a new
/// pool is added when it runs out. All are reset when the slot begins.
struct DescriptorPools {
    device: ash::Device,
    pools: Vec<vk::DescriptorPool>,
    /// The pool sets come from now.
    current: usize,
}

impl DescriptorPools {
    const MAX_SETS: u32 = 256;

    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            pools: Vec::new(),
            current: 0,
        }
    }

    /// Resets every pool. The slot's last frame must have finished.
    fn reset(&mut self) {
        for &pool in &self.pools {
            // SAFETY: no command buffer still pending uses a set from the pool.
            if let Err(error) = unsafe {
                self.device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            } {
                log::error!("resetting a descriptor pool: {error}");
            }
        }
        self.current = 0;
    }

    /// One set of each layout in `layouts`, in order.
    fn allocate(&mut self, layouts: &[vk::DescriptorSetLayout]) -> Result<Vec<vk::DescriptorSet>> {
        loop {
            let fresh = self.current == self.pools.len();
            if fresh {
                self.pools.push(self.create_pool()?);
            }
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pools[self.current])
                .set_layouts(layouts);
            // SAFETY: the pool and layouts belong to this device.
            match unsafe { self.device.allocate_descriptor_sets(&info) } {
                Ok(sets) => return Ok(sets),
                // A full pool: on to the next. A new pool that can't hold the sets fails.
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL)
                    if !fresh =>
                {
                    self.current += 1;
                }
                Err(error) => return Err(error).context("allocating descriptor sets"),
            }
        }
    }

    /// A pool with room for each descriptor type the set layouts use (`PipelineLayouts`):
    /// uniform and storage buffers, and the atlas textures' separate sampled images and
    /// samplers. A frame takes 2 uniform and 9 storage descriptors over 8 sets, and one
    /// sampled image and sampler per atlas texture.
    fn create_pool(&self) -> Result<vk::DescriptorPool> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 2 * Self::MAX_SETS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3 * Self::MAX_SETS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: Self::MAX_SETS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: Self::MAX_SETS,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(Self::MAX_SETS)
            .pool_sizes(&sizes);
        // SAFETY: a valid create info on a live device.
        unsafe { self.device.create_descriptor_pool(&info, None) }
            .context("creating a descriptor pool")
    }
}

impl Drop for DescriptorPools {
    fn drop(&mut self) {
        for &pool in &self.pools {
            // SAFETY: the owner drops the pools once no frame using their sets is in
            // flight; destroying a pool frees its sets.
            unsafe { self.device.destroy_descriptor_pool(pool, None) };
        }
    }
}

/// A device-local buffer, destroyed and freed on drop.
pub(crate) struct GpuBuffer {
    device: ash::Device,
    allocator: Arc<Mutex<Allocator>>,
    pub(crate) buffer: vk::Buffer,
    allocation: Option<Allocation>,
    pub(crate) size: vk::DeviceSize,
}

impl GpuBuffer {
    pub(crate) fn new(
        device: &ash::Device,
        allocator: &Arc<Mutex<Allocator>>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        name: &str,
    ) -> Result<Self> {
        Self::with_location(
            device,
            allocator,
            size,
            usage,
            MemoryLocation::GpuOnly,
            name,
        )
    }

    /// A buffer in `location`; `GpuToCpu` and `CpuToGpu` buffers are mapped.
    pub(crate) fn with_location(
        device: &ash::Device,
        allocator: &Arc<Mutex<Allocator>>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
        name: &str,
    ) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid create info on a live device.
        let buffer = unsafe { device.create_buffer(&info, None) }
            .with_context(|| format!("creating a {name} buffer"))?;
        // From here on, `Drop` destroys the buffer and frees the allocation on any error.
        let mut gpu_buffer = Self {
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
                name,
                requirements,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .with_context(|| format!("allocating a {name} buffer"))?;
        let allocation = gpu_buffer.allocation.insert(allocation);
        // SAFETY: the allocation meets the buffer's requirements, and is freed only after
        // the buffer is destroyed.
        unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset()) }
            .with_context(|| format!("binding a {name} buffer's memory"))?;
        Ok(gpu_buffer)
    }

    /// The buffer's memory, when it is mapped.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn mapped(&self) -> Option<&[u8]> {
        self.allocation.as_ref().and_then(Allocation::mapped_slice)
    }

    /// The buffer's memory, writable, when it is mapped, for tests.
    #[cfg(test)]
    pub(crate) fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation
            .as_mut()
            .and_then(Allocation::mapped_slice_mut)
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        // SAFETY: the owner drops a buffer only once no frame in flight uses it.
        unsafe { self.device.destroy_buffer(self.buffer, None) };
        if let Some(allocation) = self.allocation.take()
            && let Err(error) = self
                .allocator
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .free(allocation)
        {
            log::error!("freeing a buffer: {error}");
        }
    }
}

/// A 2D device-local image and a view of it, destroyed and freed on drop.
pub(crate) struct GpuImage {
    device: ash::Device,
    allocator: Arc<Mutex<Allocator>>,
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    allocation: Option<Allocation>,
    #[cfg_attr(
        not(any(test, feature = "test-support", feature = "bench-support")),
        expect(dead_code, reason = "read by the headless renderer")
    )]
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent2D,
}

impl GpuImage {
    pub(crate) fn new(
        device: &ash::Device,
        allocator: &Arc<Mutex<Allocator>>,
        format: vk::Format,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        name: &str,
    ) -> Result<Self> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: a valid create info on a live device; callers keep the extent within
        // `maxImageDimension2D`.
        let image = unsafe { device.create_image(&info, None) }
            .with_context(|| format!("creating a {name} image"))?;
        // From here on, `Drop` destroys what was made and frees the memory on any error.
        let mut gpu_image = Self {
            device: device.clone(),
            allocator: Arc::clone(allocator),
            image,
            view: vk::ImageView::null(),
            allocation: None,
            format,
            extent,
        };
        // SAFETY: the image was just created on this device.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let allocation = allocator
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .with_context(|| format!("allocating a {name} image"))?;
        let allocation = gpu_image.allocation.insert(allocation);
        // SAFETY: the allocation meets the image's requirements, and is freed only after
        // the image is destroyed.
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
            .with_context(|| format!("binding a {name} image's memory"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(subresource_range(aspect));
        // SAFETY: the image is live, bound to memory, and of the view's format.
        gpu_image.view = unsafe { device.create_image_view(&view_info, None) }
            .with_context(|| format!("creating a {name} image view"))?;
        Ok(gpu_image)
    }
}

impl Drop for GpuImage {
    fn drop(&mut self) {
        // SAFETY: the owner drops an image only once no frame in flight uses it; null
        // handles are ignored.
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take()
            && let Err(error) = self
                .allocator
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .free(allocation)
        {
            log::error!("freeing an image: {error}");
        }
    }
}

// From gpui_renderer_wgpu::wgpu_renderer::RenderingParameters
struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

// From gpui_renderer_wgpu::wgpu_renderer::RenderingParameters (impl)
impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("GPUI_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}
