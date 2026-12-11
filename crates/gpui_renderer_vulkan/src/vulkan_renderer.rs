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
//! 3. Every upload: the instance arrays and the globals, through `write_buffer`. (Custom
//!    painters' `prepare` goes here too, before the pass.)
//! 4. The descriptor sets, from the slot's pools.
//! 5. One dynamic-rendering pass, clearing colour and depth (`0.0`), drawing the opaque
//!    quads first, then the batches in the scene's order, each at its depth.
//! 6. `FrameSlots::submit`. A frame once begun is always submitted, even when a step
//!    before the pass fails.
//!
//! Paths, sprites and custom paint slot in as quads do: their instance data in
//! `FrameState::write_instances`, their descriptor sets in `FrameState::prepare`, their
//! pipelines in `Pipelines`, and their draws in `record_pass`'s batch loop.
#![allow(
    dead_code,
    reason = "outside tests only the windowed renderer, not written yet, draws through the core"
)]

use anyhow::{Context as _, Result, ensure};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpui::{PrimitiveBatch, Scene, get_gamma_correction_ratios, quad_depth, quad_depth_scale};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use crate::VulkanContext;
use crate::frame::{FRAMES_IN_FLIGHT, FrameSlot, FrameSlots};
use crate::layout::{GammaParams, GlobalParams};
use crate::pipelines::{DEPTH_FORMAT, PipelineLayouts, Pipelines};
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
    device: ash::Device,
    allocator: Arc<Mutex<Allocator>>,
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
    clear_color: [f32; 4],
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
    depth_scale: f32,
}

// From gpui_renderer_wgpu::wgpu_renderer::InstanceBindings, as descriptor sets; the path
// tile and sprite sets come with their pipelines.
struct InstanceBindings {
    quads: vk::DescriptorSet,
    shadows: vk::DescriptorSet,
    underlines: vk::DescriptorSet,
}

// From gpui_renderer_wgpu::wgpu_renderer::InstanceAllocation, on the storage-buffer
// transport (where the first instance is always 0), with the buffer it went to.
struct InstanceAllocation {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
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
        let layouts = PipelineLayouts::new(&device)?;
        let pipelines = Pipelines::new(&device, &layouts, color_format, premultiplied_alpha)?;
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
                device,
                allocator,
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
                clear_color,
            },
            frame_slots,
        })
    }

    /// The device the core draws with.
    pub(crate) fn device(&self) -> &ash::Device {
        &self.state.device
    }

    /// The allocator the core allocates from.
    pub(crate) fn allocator(&self) -> &Arc<Mutex<Allocator>> {
        &self.state.allocator
    }

    /// The core's sprite atlas.
    pub(crate) fn atlas(&self) -> &Arc<VulkanAtlas> {
        &self.state.atlas
    }

    /// The colour format the pipelines draw onto now.
    pub(crate) fn color_format(&self) -> vk::Format {
        self.state.pipelines.color_format
    }

    /// The largest target side the device allows.
    pub(crate) fn max_texture_size(&self) -> u32 {
        self.state.limits.max_image_dimension2_d
    }

    /// Sets whether subpixel text is laid out blue-green-red.
    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.state.is_bgr = is_bgr;
    }

    /// Draws `scene` into `target` in one frame, and submits it without waiting for it.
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
        if self.state.pipelines.color_format != target.format {
            // A new target format; frames in flight may still bind the old pipelines.
            self.frame_slots.wait_idle()?;
            let premultiplied_alpha = self.state.pipelines.premultiplied_alpha;
            self.state.pipelines = Pipelines::new(
                &self.state.device,
                &self.state.layouts,
                target.format,
                premultiplied_alpha,
            )?;
        }

        let mut frame = self.frame_slots.begin()?;
        let cmd = frame.command_buffer;
        let prepared = self.state.prepare(&mut frame, scene, target.extent);
        let result = prepared.map(|bindings| {
            self.state.record_pass(cmd, scene, &target, &bindings);
        });
        // Submitted whatever happened: the slot's command buffer was begun.
        self.frame_slots.submit(wait, signal)?;
        result
    }

    /// Records commands into a frame of their own, submits it, and waits for every frame
    /// to finish. For the headless renderer's readback.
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
        // slots with what they kept.
    }
}

impl FrameState {
    /// Steps 1 to 4 of a frame: everything recorded before the pass. Returns the frame's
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

        let (quads, shadows, underlines) =
            self.write_instances(frame, scene).with_context(|| {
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
            // On the storage-buffer transport each path array is bound at its own offset,
            // so the bases are 0.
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

        let pools = &mut self.slots[slot].pools;
        let sets = pools.allocate(&[
            self.layouts.globals,
            self.layouts.instances,
            self.layouts.instances,
            self.layouts.instances,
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
        let instance_info = |allocation: &InstanceAllocation| {
            [vk::DescriptorBufferInfo {
                buffer: allocation.buffer,
                offset: allocation.offset,
                range: allocation.size,
            }]
        };
        let quads_info = instance_info(&quads);
        let shadows_info = instance_info(&shadows);
        let underlines_info = instance_info(&underlines);
        let uniform = |set: vk::DescriptorSet, binding: u32, info| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(info)
        };
        let storage = |set: vk::DescriptorSet, info| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        };
        let writes = [
            uniform(sets[0], 0, &globals_info),
            uniform(sets[0], 1, &gamma_info),
            storage(sets[1], &quads_info),
            storage(sets[2], &shadows_info),
            storage(sets[3], &underlines_info),
        ];
        // SAFETY: the sets were just allocated from the slot's pool and no command buffer
        // uses them yet; the buffers are live and the ranges lie inside them.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        Ok(FrameBindings {
            globals: sets[0],
            instances: InstanceBindings {
                quads: sets[1],
                shadows: sets[2],
                underlines: sets[3],
            },
            depth_scale,
        })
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

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::write_instances, without
    // the path tiles and sprites (not drawn yet).
    fn write_instances(
        &mut self,
        frame: &mut FrameSlot<'_>,
        scene: &Scene,
    ) -> Result<(InstanceAllocation, InstanceAllocation, InstanceAllocation)> {
        let mut instance_offset = 0;
        Ok((
            self.write_instance_data(frame, &mut instance_offset, &scene.quads)?,
            self.write_instance_data(frame, &mut instance_offset, &scene.shadows)?,
            self.write_instance_data(frame, &mut instance_offset, &scene.underlines)?,
        ))
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::write_instance_data, on the
    // storage-buffer transport, through the slot's upload area.
    fn write_instance_data<T>(
        &mut self,
        frame: &mut FrameSlot<'_>,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        // SAFETY: as the wgpu renderer's `instance_bytes`: the scene's instance types are
        // `#[repr(C)]` records laid out as the shaders read them (`layout.rs` checks them
        // against the WGSL), and the slice covers exactly `instances`.
        let data = unsafe {
            std::slice::from_raw_parts(instances.as_ptr().cast::<u8>(), size_of_val(instances))
        };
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

    /// Step 5: the pass, between the target's and the depth image's layout changes.
    fn record_pass(
        &self,
        cmd: vk::CommandBuffer,
        scene: &Scene,
        target: &RenderTarget,
        bindings: &FrameBindings,
    ) {
        let device = &self.device;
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
        let scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        };
        let layout = self.layouts.instances_pipeline_layout;
        // SAFETY: `cmd` is recording inside the pass, and the sets were written by
        // `prepare` for this layout.
        unsafe {
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_set_viewport(cmd, 0, &[viewport(0.0, 1.0)]);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[bindings.globals],
                &[],
            );
        }

        // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::record_frame.
        let pipelines = &self.pipelines;
        let instances = &bindings.instances;
        self.draw_instances(
            cmd,
            instances.quads,
            pipelines.opaque_quads,
            0..scene.quads.len(),
        );
        let mut quad_cursor: u32 = 0;
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth. In every other batch type, the
            // depth is fixed to the position of the quad cursor.
            let (minimum_depth, maximum_depth) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, bindings.depth_scale);
                (depth, depth)
            };
            // SAFETY: `cmd` is recording inside the pass; the depths lie in [0, 1].
            unsafe { device.cmd_set_viewport(cmd, 0, &[viewport(minimum_depth, maximum_depth)]) };

            match batch {
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_instances(cmd, instances.quads, pipelines.quads, range);
                }
                PrimitiveBatch::Shadows(range) => {
                    self.draw_instances(cmd, instances.shadows, pipelines.shadows, range);
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_instances(cmd, instances.underlines, pipelines.underlines, range);
                }
                // Not drawn yet: their pipelines aren't ported.
                PrimitiveBatch::Paths(_)
                | PrimitiveBatch::MonochromeSprites { .. }
                | PrimitiveBatch::SubpixelSprites { .. }
                | PrimitiveBatch::PolychromeSprites { .. }
                | PrimitiveBatch::Customs(_) => {}
                // Surfaces are macOS-only for video playback, and native views are only
                // composited by the Metal renderer.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
        }
        self.end_pass(cmd, target);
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
            // tests finish first.
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(DEPTH_STAGES)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(DEPTH_STAGES)
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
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
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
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
        instances: vk::DescriptorSet,
        pipeline: vk::Pipeline,
        range: Range<usize>,
    ) {
        if range.is_empty() {
            return;
        }
        // SAFETY: `cmd` is recording inside the pass; the pipeline's layout is the one set
        // 0 was bound with, and `instances` holds the range's records.
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layouts.instances_pipeline_layout,
                1,
                &[instances],
                &[],
            );
            self.device
                .cmd_draw(cmd, 4, range.len() as u32, 0, range.start as u32);
        }
    }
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
    pub(crate) fn mapped(&self) -> Option<&[u8]> {
        self.allocation.as_ref().and_then(Allocation::mapped_slice)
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
