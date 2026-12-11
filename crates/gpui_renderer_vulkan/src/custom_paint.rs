//! Application-drawn primitives: GPUI's `Window::paint_custom`, for the Vulkan renderer.
//!
//! GPUI's scene is a closed set of primitives (quads, sprites, paths, …). A custom
//! primitive is a rectangle whose contents the application draws itself, with its own
//! Vulkan pipelines, inside the renderer's main pass and at the primitive's place in the
//! drawing order. Primitives painted after it, such as a popover over a map, cover it as
//! they would any other primitive.
//!
//! Wrap the painter in [`VulkanCustomPaint`] and pass it to `Window::paint_custom`.
//!
//! Vulkan leaves to the application what wgpu hides, so the renderer promises four things,
//! the same as the Direct3D 12 renderer's `D3D12CustomPaint`:
//!
//! - **Frames in flight.** The renderer records up to
//!   [`VulkanCustomPrepare::frames_in_flight`] frames ahead of the GPU, each in a frame
//!   slot. While [`VulkanCustomPainter::prepare`] runs for a slot
//!   ([`VulkanCustomPrepare::frame_slot`]), the GPU has finished the last frame that used
//!   that slot, so a painter that keeps one copy of its per-frame data (uniforms, its own
//!   upload buffers) per slot can write the current one without racing the GPU.
//! - **Lifetime.** The renderer holds a clone of every painter it draws in a frame until
//!   that frame's fence has signalled, so a painter's `Drop` runs only once the GPU no
//!   longer uses its objects. A painter destroys its own objects in `Drop`.
//! - **Memory.** A painter allocates its memory only from
//!   [`VulkanCustomPrepare::allocator`], the device's one `gpu_allocator` allocator, never
//!   with `vkAllocateMemory`; it keeps that handle to free its allocations in `Drop`. The
//!   instance and physical device are there for limits and formats.
//! - **Device loss.** [`VulkanCustomPrepare::device_generation`] changes whenever the
//!   renderer recovers from a lost device. A painter whose objects belong to an older
//!   generation drops them without destroying or freeing them (that device and its
//!   allocator are gone), then rebuilds them from the new device and allocator. The
//!   renderer never hands a painter an old device.

use anyhow::Result;
use ash::vk;
use gpu_allocator::vulkan::Allocator;
use gpui::{Bounds, DevicePixels, ScaledPixels, Size};
use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::upload::UploadArea;

/// What a pipeline drawn inside GPUI's main pass has to agree with.
///
/// The pass renders, with dynamic rendering, to one colour attachment of
/// [`Self::color_format`], which is *not* an sRGB format: GPUI's own colours are already
/// gamma-encoded, so a painter that wants to match them writes encoded values too. The
/// pass also has a [`Self::depth_format`] depth attachment that GPUI uses to let opaque
/// quads painted later hide what is under them. A painter's pipeline must be made for these
/// formats ([`Self::rendering_info`]), test depth with [`Self::depth_compare`] and depth
/// writes disabled ([`Self::depth_stencil_state`]), and use viewport and scissor as dynamic
/// state, leaving the viewport alone: the renderer sets the viewport's depth range to this
/// primitive's place in the drawing order before calling the painter.
#[derive(Clone, Copy, Debug)]
pub struct VulkanCustomTargets {
    /// The format of the pass's colour attachment.
    pub color_format: vk::Format,
    /// The format of the pass's depth attachment.
    pub depth_format: vk::Format,
    /// The depth comparison GPUI's own pipelines use.
    pub depth_compare: vk::CompareOp,
    /// The pass's sample count.
    pub sample_count: vk::SampleCountFlags,
}

impl VulkanCustomTargets {
    /// The attachment formats a painter's pipeline is made for, to chain into its
    /// `vk::GraphicsPipelineCreateInfo` through
    /// [`VulkanCustomRenderingInfo::create_info`].
    pub fn rendering_info(&self) -> VulkanCustomRenderingInfo {
        VulkanCustomRenderingInfo {
            color_formats: [self.color_format],
            depth_format: self.depth_format,
        }
    }

    /// The depth state a painter's pipeline should declare: the test on, with
    /// [`Self::depth_compare`], and writes off.
    pub fn depth_stencil_state(&self) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
        vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(false)
            .depth_compare_op(self.depth_compare)
    }
}

/// The attachment formats of GPUI's main pass, owned so that the
/// `vk::PipelineRenderingCreateInfo` borrowing them can point at them.
#[derive(Clone, Copy, Debug)]
pub struct VulkanCustomRenderingInfo {
    color_formats: [vk::Format; 1],
    depth_format: vk::Format,
}

impl VulkanCustomRenderingInfo {
    /// The structure to chain (`push_next`) into a painter's
    /// `vk::GraphicsPipelineCreateInfo`.
    pub fn create_info(&self) -> vk::PipelineRenderingCreateInfo<'_> {
        vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&self.color_formats)
            .depth_attachment_format(self.depth_format)
    }
}

/// Passed to [`VulkanCustomPainter::prepare`], once per frame and painter, before the main
/// pass begins.
pub struct VulkanCustomPrepare<'a> {
    /// The renderer's instance, for the physical device's limits and formats.
    pub instance: &'a ash::Instance,
    /// The renderer's physical device.
    pub physical_device: vk::PhysicalDevice,
    /// The renderer's device.
    pub device: &'a ash::Device,
    /// The family of the one queue the renderer submits to.
    pub queue_family: u32,
    /// The frame's command buffer, recording, outside any pass. Commands recorded here,
    /// such as copies and layout changes, run before the main pass. Valid only during
    /// this `prepare` call: it is reset once the frame's slot comes round again.
    ///
    /// Changing this field changes nothing: [`Self::write_buffer`] and
    /// [`Self::write_image`] record into the frame's command buffer, kept privately.
    pub command_buffer: vk::CommandBuffer,
    /// What the painter's pipelines must agree with.
    pub targets: VulkanCustomTargets,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// The device's one memory allocator, from which a painter allocates all its memory.
    pub allocator: Arc<Mutex<Allocator>>,
    /// The frame slot this frame records into: 0 up to `frames_in_flight - 1`. The GPU
    /// has finished the last frame that used it.
    pub frame_slot: usize,
    /// How many frame slots the renderer uses in turn.
    pub frames_in_flight: usize,
    /// Changes whenever the renderer recovers from a lost device: objects made under
    /// another generation are dropped without being destroyed or freed.
    pub device_generation: u64,
    /// The frame's command buffer, which the uploads record into whatever a painter does
    /// to the public field.
    recording: vk::CommandBuffer,
    uploads: &'a mut UploadArea,
}

impl<'a> VulkanCustomPrepare<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per public field, plus the private upload area"
    )]
    pub(crate) fn new(
        instance: &'a ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &'a ash::Device,
        queue_family: u32,
        command_buffer: vk::CommandBuffer,
        targets: VulkanCustomTargets,
        viewport_size: Size<DevicePixels>,
        allocator: Arc<Mutex<Allocator>>,
        frame_slot: usize,
        frames_in_flight: usize,
        device_generation: u64,
        uploads: &'a mut UploadArea,
    ) -> Self {
        Self {
            instance,
            physical_device,
            device,
            queue_family,
            command_buffer,
            targets,
            viewport_size,
            allocator,
            frame_slot,
            frames_in_flight,
            device_generation,
            recording: command_buffer,
            uploads,
        }
    }

    /// Copies `data` to `offset` in `buffer`, through the frame slot's upload area, and
    /// records the copy between barriers into the frame's command buffer (see
    /// [`Self::command_buffer`]).
    ///
    /// The copy is ordered after every earlier command on the queue, so a buffer a frame
    /// still in flight reads may be written: that frame sees the old data, this one the
    /// new. Afterwards the buffer is readable by vertex input, index input and every shader
    /// stage.
    ///
    /// # Safety
    ///
    /// The renderer records a copy with these values and can't check them. The caller
    /// guarantees that:
    ///
    /// - `buffer` is a live buffer of [`Self::device`], made from [`Self::allocator`]'s
    ///   memory or otherwise valid, and not destroyed before the GPU has finished this
    ///   frame (the frame slot's promise: until this slot's next `prepare`);
    /// - `buffer` has `TRANSFER_DST` usage;
    /// - `offset..offset + data.len()` lies inside `buffer`.
    ///
    /// The call can only be made during [`VulkanCustomPainter::prepare`], which lends
    /// `self`.
    pub unsafe fn write_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        data: &[u8],
    ) -> Result<()> {
        self.uploads
            .write_buffer(self.recording, buffer, offset, data)
    }

    /// Copies `data` into `extent` texels at `offset` of `image`'s `subresource`, through
    /// the frame slot's upload area, and records the copy between barriers into the
    /// frame's command buffer (see [`Self::command_buffer`]), ordered as
    /// [`Self::write_buffer`]'s.
    ///
    /// `old_layout` is the layout the subresource is in now (`UNDEFINED` only when all of
    /// it is written); it is left in `SHADER_READ_ONLY_OPTIMAL`. `data` holds the rows of
    /// every depth slice and array layer in turn, each row starting `bytes_per_row` after
    /// the last.
    ///
    /// # Safety
    ///
    /// The renderer records a copy with these values and can't check them. The caller
    /// guarantees that:
    ///
    /// - `image` is a live image of [`Self::device`], made from [`Self::allocator`]'s
    ///   memory or otherwise valid, and not destroyed before the GPU has finished this
    ///   frame (the frame slot's promise: until this slot's next `prepare`);
    /// - `image` has `TRANSFER_DST` usage and an uncompressed format;
    /// - the region (`subresource`, `offset`, `extent`) lies inside `image`;
    /// - `old_layout` is the layout the subresource is really in, or `UNDEFINED` when the
    ///   region is all of it;
    /// - `bytes_per_row` is a whole number of texels covering at least `extent.width`
    ///   texels, so every row is whole.
    ///
    /// The call can only be made during [`VulkanCustomPainter::prepare`], which lends
    /// `self`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the signature shared with the Direct3D 12 renderer"
    )]
    pub unsafe fn write_image(
        &mut self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        subresource: vk::ImageSubresourceLayers,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<()> {
        self.uploads.write_image(
            self.recording,
            image,
            old_layout,
            subresource,
            offset,
            extent,
            bytes_per_row,
            data,
        )
    }

    /// The size of the upload area's buffer now, for tests.
    #[cfg(test)]
    pub(crate) fn upload_capacity(&self) -> vk::DeviceSize {
        self.uploads.capacity()
    }
}

/// Passed to [`VulkanCustomPainter::paint`], inside the main pass.
#[derive(Clone, Copy, Debug)]
pub struct VulkanCustomPaintInfo {
    /// Where the primitive was painted, in device pixels, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The part of the target the painter may draw to: `bounds`, clipped to the content
    /// mask and the target. The scissor rectangle is already set to it, rounded out to
    /// whole pixels.
    pub visible_bounds: Bounds<ScaledPixels>,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// What the painter's pipelines must agree with.
    pub targets: VulkanCustomTargets,
}

/// Draws a custom primitive with Vulkan.
pub trait VulkanCustomPainter: Send + Sync + 'static {
    /// Creates or updates GPU resources before the main pass: pipelines, uploads
    /// ([`VulkanCustomPrepare::write_buffer`] and [`VulkanCustomPrepare::write_image`]),
    /// commands outside a pass. Called once per frame for each painter in the scene,
    /// however many times it was painted.
    fn prepare(&self, context: &mut VulkanCustomPrepare<'_>);

    /// Records draws into GPUI's main pass, in `command_buffer`. The pipeline and any
    /// descriptor sets may be replaced freely, and the scissor too: the renderer restores
    /// its own pipeline, descriptor sets, viewport and scissor afterwards. The viewport
    /// must not be changed.
    fn paint(&self, command_buffer: vk::CommandBuffer, info: &VulkanCustomPaintInfo);
}

/// The value to pass to `Window::paint_custom` for the Vulkan renderer.
pub struct VulkanCustomPaint(pub Arc<dyn VulkanCustomPainter>);

impl VulkanCustomPaint {
    /// Wraps a painter for `Window::paint_custom`.
    pub fn new(painter: Arc<dyn VulkanCustomPainter>) -> Arc<dyn Any + Send + Sync> {
        Arc::new(Self(painter))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanHeadlessRenderer;
    use crate::headless::tests::{BLUE, RED, device_size, finish, quad, rect};
    use crate::vulkan_renderer::{GpuBuffer, GpuImage};
    use gpu_allocator::MemoryLocation;
    use gpui::{ContentMask, Hsla, PaintCustom, PlatformHeadlessRenderer, Quad, Scene};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const GREEN_F: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    const RED_F: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

    /// The fill painter's shaders: a quad over the whole target (the scissor keeps it in
    /// its bounds), coloured left of `split` from the uniform buffer and right of it from
    /// the 1×1 image.
    const FILL_WGSL: &str = "
        struct FillParams { color: vec4<f32>, split: f32 }
        @group(0) @binding(0) var<uniform> params: FillParams;
        @group(0) @binding(1) var image: texture_2d<f32>;
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            return vec4<f32>(f32(i & 1u) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0, 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
            if (position.x < params.split) {
                return params.color;
            }
            return textureLoad(image, vec2<i32>(0, 0), 0);
        }
    ";

    /// The SPIR-V of one entry point of `source`, as `build.rs` writes the renderer's.
    fn spirv(source: &str, stage: naga::ShaderStage, entry_point: &str) -> Vec<u32> {
        let module = naga::front::wgsl::parse_str(source).expect("the test shader parses");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("the test shader validates");
        let options = naga::back::spv::Options {
            lang_version: (1, 4),
            flags: naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..Default::default()
        };
        let pipeline = naga::back::spv::PipelineOptions {
            shader_stage: stage,
            entry_point: entry_point.into(),
        };
        naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
            .expect("the test shader translates")
    }

    /// Records whether a frame's fence had signalled when the painter was dropped.
    struct DropHook {
        device: ash::Device,
        fence: vk::Fence,
        fence_signalled: Arc<Mutex<Option<bool>>>,
    }

    /// Fills whatever it is given with one opaque colour, which goes through a uniform
    /// buffer (and a 1×1 image) the painter allocates from the renderer's allocator.
    struct Fill {
        /// The colour of each `prepare` in turn; the last one repeats.
        colors: Vec<[f32; 4]>,
        /// Left of this x the colour comes from the uniform buffer, right of it from the
        /// image.
        split: f32,
        /// Whether the colour goes, mapped, into a uniform buffer per frame slot, rather
        /// than through `write_buffer` into one.
        per_slot: bool,
        resources: Mutex<Option<FillResources>>,
        prepares: AtomicUsize,
        /// The frame slot of each `prepare`.
        slots: Mutex<Vec<usize>>,
        /// The device generation of each build.
        generations: Mutex<Vec<u64>>,
        drop_hook: Mutex<Option<DropHook>>,
    }

    struct FillResources {
        device: ash::Device,
        generation: u64,
        set_layout: vk::DescriptorSetLayout,
        pipeline_layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        pool: vk::DescriptorPool,
        /// One per frame slot.
        sets: Vec<vk::DescriptorSet>,
        /// One, or one per frame slot.
        uniforms: Vec<GpuBuffer>,
        image: GpuImage,
        image_written: bool,
        /// The slot `prepare` wrote last, which `paint` draws from.
        current_slot: usize,
    }

    impl Fill {
        fn new(color: [f32; 4]) -> Arc<Self> {
            Self::with(vec![color], f32::INFINITY, false)
        }

        fn with(colors: Vec<[f32; 4]>, split: f32, per_slot: bool) -> Arc<Self> {
            Arc::new(Self {
                colors,
                split,
                per_slot,
                resources: Mutex::new(None),
                prepares: AtomicUsize::new(0),
                slots: Mutex::new(Vec::new()),
                generations: Mutex::new(Vec::new()),
                drop_hook: Mutex::new(None),
            })
        }

        fn prepares(&self) -> usize {
            self.prepares.load(Ordering::SeqCst)
        }

        fn slots(&self) -> Vec<usize> {
            self.slots.lock().unwrap().clone()
        }

        fn generations(&self) -> Vec<u64> {
            self.generations.lock().unwrap().clone()
        }
    }

    impl FillResources {
        fn new(cx: &VulkanCustomPrepare<'_>, per_slot: bool) -> Self {
            let device = cx.device.clone();
            let slots = cx.frames_in_flight;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            // SAFETY: valid create infos on the renderer's live device; every handle made
            // here is destroyed by `Drop`, once the renderer has finished the frames that
            // use it (it keeps the painter until their fences).
            let (set_layout, pipeline_layout, pool) = unsafe {
                let set_layout = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .unwrap();
                let set_layouts = [set_layout];
                let pipeline_layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                        None,
                    )
                    .unwrap();
                let sizes = [
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::UNIFORM_BUFFER,
                        descriptor_count: slots as u32,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLED_IMAGE,
                        descriptor_count: slots as u32,
                    },
                ];
                let pool = device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(slots as u32)
                            .pool_sizes(&sizes),
                        None,
                    )
                    .unwrap();
                (set_layout, pipeline_layout, pool)
            };
            let layouts = vec![set_layout; slots];
            // SAFETY: the pool and layout belong to this device, and the pool holds a set
            // per slot.
            let sets = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
            }
            .unwrap();
            let uniforms = (0..if per_slot { slots } else { 1 })
                .map(|_| {
                    let (usage, location) = if per_slot {
                        (
                            vk::BufferUsageFlags::UNIFORM_BUFFER,
                            MemoryLocation::CpuToGpu,
                        )
                    } else {
                        (
                            vk::BufferUsageFlags::UNIFORM_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_DST,
                            MemoryLocation::GpuOnly,
                        )
                    };
                    GpuBuffer::with_location(&device, &cx.allocator, 32, usage, location, "fill")
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let image = GpuImage::new(
                &device,
                &cx.allocator,
                vk::Format::R8G8B8A8_UNORM,
                vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
                "fill",
            )
            .unwrap();
            for (slot, &set) in sets.iter().enumerate() {
                let buffer_info = [vk::DescriptorBufferInfo {
                    buffer: uniforms[slot.min(uniforms.len() - 1)].buffer,
                    offset: 0,
                    range: 32,
                }];
                let image_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: image.view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&buffer_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info),
                ];
                // SAFETY: the set is new and unused; the buffer and view are live.
                unsafe { device.update_descriptor_sets(&writes, &[]) };
            }
            let pipeline = create_fill_pipeline(&device, pipeline_layout, &cx.targets);
            Self {
                device,
                generation: cx.device_generation,
                set_layout,
                pipeline_layout,
                pipeline,
                pool,
                sets,
                uniforms,
                image,
                image_written: false,
                current_slot: 0,
            }
        }
    }

    fn create_fill_pipeline(
        device: &ash::Device,
        layout: vk::PipelineLayout,
        targets: &VulkanCustomTargets,
    ) -> vk::Pipeline {
        let vertex = spirv(FILL_WGSL, naga::ShaderStage::Vertex, "vs");
        let fragment = spirv(FILL_WGSL, naga::ShaderStage::Fragment, "fs");
        // SAFETY: whole SPIR-V modules, on a live device.
        let (vertex, fragment) = unsafe {
            (
                device
                    .create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&vertex),
                        None,
                    )
                    .unwrap(),
                device
                    .create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&fragment),
                        None,
                    )
                    .unwrap(),
            )
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex)
                .name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment)
                .name(c"fs"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(targets.sample_count);
        let depth_stencil = targets.depth_stencil_state();
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let rendering_info = targets.rendering_info();
        let mut rendering = rendering_info.create_info();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        // SAFETY: every pointer in `info` points into locals that outlive the call; the
        // modules may go once the pipeline exists.
        unsafe {
            let pipelines = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, error)| error)
                .unwrap();
            device.destroy_shader_module(vertex, None);
            device.destroy_shader_module(fragment, None);
            pipelines[0]
        }
    }

    impl Drop for FillResources {
        fn drop(&mut self) {
            // SAFETY: the renderer keeps the painter until the fences of the frames that
            // drew it, so no frame in flight uses these; destroying the pool frees its sets.
            unsafe {
                self.device.destroy_pipeline(self.pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
                self.device.destroy_descriptor_pool(self.pool, None);
                self.device
                    .destroy_descriptor_set_layout(self.set_layout, None);
            }
            // The buffers and the image destroy and free themselves.
        }
    }

    impl VulkanCustomPainter for Fill {
        fn prepare(&self, cx: &mut VulkanCustomPrepare<'_>) {
            let prepare = self.prepares.fetch_add(1, Ordering::SeqCst);
            self.slots.lock().unwrap().push(cx.frame_slot);
            let mut resources = self.resources.lock().unwrap();
            if resources
                .as_ref()
                .is_some_and(|resources| resources.generation != cx.device_generation)
            {
                // The device is gone: drop the old objects without destroying or freeing
                // them.
                std::mem::forget(resources.take());
            }
            let resources = resources.get_or_insert_with(|| {
                self.generations.lock().unwrap().push(cx.device_generation);
                FillResources::new(cx, self.per_slot)
            });

            let [r, g, b, a] = self.colors[prepare.min(self.colors.len() - 1)];
            let params: [f32; 8] = [r, g, b, a, self.split, 0.0, 0.0, 0.0];
            let params = bytemuck::bytes_of(&params);
            if self.per_slot {
                // The GPU has finished this slot's last frame, so its buffer is free.
                resources.uniforms[cx.frame_slot]
                    .mapped_mut()
                    .expect("a mapped uniform buffer")[..params.len()]
                    .copy_from_slice(params);
            } else {
                // SAFETY: the uniform buffer is this generation's, made from the
                // allocator with `TRANSFER_DST`, 32 bytes long, kept until the painter's
                // `Drop` (after the frame's fence); `params` is 32 bytes at offset 0.
                unsafe { cx.write_buffer(resources.uniforms[0].buffer, 0, params) }.unwrap();
            }
            let texel = [r, g, b, a].map(|channel| (channel * 255.0).round() as u8);
            let old_layout = if resources.image_written {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            // SAFETY: the image is this generation's 1 × 1 `R8G8B8A8_UNORM` image, made from
            // the allocator with `TRANSFER_DST` and kept until the painter's `Drop`; the
            // region is all of it, so `UNDEFINED` is allowed the first time, and every
            // later upload left it in `SHADER_READ_ONLY_OPTIMAL`; one row of 4 bytes is one
            // whole texel.
            unsafe {
                cx.write_image(
                    resources.image.image,
                    old_layout,
                    vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    vk::Offset3D::default(),
                    vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    4,
                    &texel,
                )
            }
            .unwrap();
            resources.image_written = true;
            resources.current_slot = cx.frame_slot;
        }

        fn paint(&self, command_buffer: vk::CommandBuffer, _info: &VulkanCustomPaintInfo) {
            let resources = self.resources.lock().unwrap();
            let resources = resources.as_ref().unwrap();
            // SAFETY: `command_buffer` is recording inside the renderer's pass, whose
            // formats the pipeline was made for; the set was written in `prepare`.
            unsafe {
                resources.device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    resources.pipeline,
                );
                resources.device.cmd_bind_descriptor_sets(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    resources.pipeline_layout,
                    0,
                    &[resources.sets[resources.current_slot]],
                    &[],
                );
                resources.device.cmd_draw(command_buffer, 4, 1, 0, 0);
            }
        }
    }

    impl Drop for Fill {
        fn drop(&mut self) {
            if let Some(hook) = self
                .drop_hook
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                // SAFETY: the fence belongs to the hook's device, which is live.
                let signalled = unsafe { hook.device.get_fence_status(hook.fence) }.unwrap();
                *hook.fence_signalled.lock().unwrap() = Some(signalled);
            }
        }
    }

    /// Uploads `data` through `write_buffer` into a buffer of its own; draws nothing.
    struct BigUpload {
        data: Vec<u8>,
        buffer: Mutex<Option<GpuBuffer>>,
        /// The upload area's capacity before and after the upload.
        capacities: Mutex<Option<(u64, u64)>>,
    }

    impl VulkanCustomPainter for BigUpload {
        fn prepare(&self, cx: &mut VulkanCustomPrepare<'_>) {
            let buffer = GpuBuffer::new(
                cx.device,
                &cx.allocator,
                self.data.len() as u64,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                "big upload",
            )
            .unwrap();
            let before = cx.upload_capacity();
            // SAFETY: the buffer was just made from the allocator with `TRANSFER_DST` and
            // `self.data.len()` bytes, and is kept in `self.buffer` until the painter's
            // `Drop`, after the frame's fence.
            unsafe { cx.write_buffer(buffer.buffer, 0, &self.data) }.unwrap();
            let after = cx.upload_capacity();
            *self.capacities.lock().unwrap() = Some((before, after));
            *self.buffer.lock().unwrap() = Some(buffer);
        }

        fn paint(&self, _command_buffer: vk::CommandBuffer, _info: &VulkanCustomPaintInfo) {}
    }

    fn custom(
        bounds: gpui::Bounds<gpui::ScaledPixels>,
        mask: gpui::Bounds<gpui::ScaledPixels>,
        painter: Arc<dyn VulkanCustomPainter>,
    ) -> PaintCustom {
        PaintCustom {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds: mask },
            painter: VulkanCustomPaint::new(painter),
        }
    }

    fn solid(bounds: gpui::Bounds<gpui::ScaledPixels>, color: Hsla) -> Quad {
        quad(bounds, bounds, color)
    }

    fn pixel(image: &image::RgbaImage, x: u32, y: u32) -> [u8; 4] {
        image.get_pixel(x, y).0
    }

    /// One frame of `scene`, at 64×32.
    fn single_fill_scene(fill: &Arc<Fill>) -> Scene {
        let bounds = rect(0.0, 0.0, 64.0, 32.0);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(bounds, bounds, fill.clone()));
        scene.finish();
        scene
    }

    #[test]
    fn custom_paint_draws_inside_its_bounds_only() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        let bounds = rect(16.0, 8.0, 32.0, 16.0);
        scene.insert_primitive(custom(bounds, bounds, fill.clone()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 20, 12), GREEN);
        assert_eq!(pixel(&image, 47, 23), GREEN);
        assert_ne!(pixel(&image, 8, 12), GREEN);
        assert_ne!(pixel(&image, 52, 12), GREEN);
        assert_ne!(pixel(&image, 20, 28), GREEN);
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn custom_paint_is_clipped_to_its_content_mask() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(
            rect(0.0, 0.0, 64.0, 32.0),
            rect(0.0, 0.0, 32.0, 32.0),
            fill.clone(),
        ));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 16, 16), GREEN);
        assert_ne!(pixel(&image, 48, 16), GREEN);
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn custom_paint_keeps_its_place_in_the_drawing_order() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        // Under the map, then the map, then over it: red is hidden where they overlap,
        // blue shows.
        scene.insert_primitive(solid(rect(0.0, 0.0, 24.0, 32.0), gpui::red()));
        scene.insert_primitive(custom(
            rect(8.0, 0.0, 48.0, 32.0),
            rect(8.0, 0.0, 48.0, 32.0),
            fill.clone(),
        ));
        scene.insert_primitive(solid(rect(40.0, 0.0, 24.0, 32.0), gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 4, 16), RED);
        assert_eq!(pixel(&image, 16, 16), GREEN);
        assert_eq!(pixel(&image, 32, 16), GREEN);
        assert_eq!(pixel(&image, 48, 16), BLUE);
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn gpui_draws_normally_after_a_custom_paint() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(
            rect(0.0, 0.0, 32.0, 32.0),
            rect(0.0, 0.0, 32.0, 32.0),
            fill.clone(),
        ));
        // Overlaps the custom primitive, so it is drawn in a later batch, after the
        // painter has replaced the pipeline, descriptor set 0 and the scissor.
        scene.insert_primitive(solid(rect(16.0, 0.0, 48.0, 32.0), gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 8, 16), GREEN);
        assert_eq!(pixel(&image, 24, 16), BLUE);
        assert_eq!(pixel(&image, 56, 16), BLUE);
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn each_painter_prepares_once_per_frame() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let other = Fill::new(RED_F);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(
            rect(0.0, 0.0, 16.0, 16.0),
            rect(0.0, 0.0, 16.0, 16.0),
            fill.clone(),
        ));
        scene.insert_primitive(custom(
            rect(32.0, 0.0, 16.0, 16.0),
            rect(32.0, 0.0, 16.0, 16.0),
            fill.clone(),
        ));
        scene.insert_primitive(custom(
            rect(0.0, 16.0, 16.0, 16.0),
            rect(0.0, 16.0, 16.0, 16.0),
            other.clone(),
        ));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(fill.prepares(), 1);
        assert_eq!(other.prepares(), 1);
        assert_eq!(pixel(&image, 40, 8), GREEN);
        assert_eq!(pixel(&image, 8, 24), RED);
        drop((scene, fill, other));
        finish(renderer);
        Ok(())
    }

    /// Rule 1: when `prepare` runs for a slot, the GPU has finished that slot's last frame,
    /// so a painter keeps one copy of its per-frame data per slot. Two frames are
    /// submitted back to back, each with its own readback, before either is waited for.
    #[test]
    fn per_slot_data_is_not_overwritten_while_in_use() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::with(vec![GREEN_F, RED_F], f32::INFINITY, true);
        let scene = single_fill_scene(&fill);

        let images = renderer.render_frames_to_images(&[&scene, &scene], device_size(64, 32))?;
        assert_eq!(fill.slots(), [0, 1]);
        assert_eq!(pixel(&images[0], 32, 16), GREEN, "frame N, slot 0");
        assert_eq!(pixel(&images[1], 32, 16), RED, "frame N + 1, slot 1");
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    /// Rule 2: the renderer holds a painter until the fence of the last frame that drew
    /// it.
    #[test]
    fn a_painter_dropped_mid_frame_is_destroyed_only_after_the_fence() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let scene = single_fill_scene(&fill);
        renderer.render_scene(&scene, device_size(64, 32))?;
        let fence_signalled = Arc::new(Mutex::new(None));
        *fill.drop_hook.lock().unwrap() = Some(DropHook {
            device: renderer.core().device().clone(),
            fence: renderer.core().last_submitted_fence(),
            fence_signalled: Arc::clone(&fence_signalled),
        });

        // The frame may still be running: the application lets go of the painter.
        drop((scene, fill));
        assert_eq!(*fence_signalled.lock().unwrap(), None, "held by the frame");
        // The next frame uses the other slot.
        renderer.render_scene(&Scene::default(), device_size(64, 32))?;
        assert_eq!(
            *fence_signalled.lock().unwrap(),
            None,
            "held until its slot's fence"
        );
        // The one after reuses the painter's slot, once its fence has signalled.
        renderer.render_scene(&Scene::default(), device_size(64, 32))?;
        assert_eq!(*fence_signalled.lock().unwrap(), Some(true));
        finish(renderer);
        Ok(())
    }

    /// Rule 4: after a device loss, `device_generation` changes and the painter rebuilds
    /// on the new device.
    #[test]
    fn a_painter_rebuilds_after_a_simulated_device_loss() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let old_errors = renderer.validation_errors();
        let fill = Fill::new(GREEN_F);
        let scene = single_fill_scene(&fill);
        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 32, 16), GREEN);

        renderer.simulate_device_loss()?;
        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        let generations = fill.generations();
        assert_eq!(generations.len(), 2, "rebuilt once");
        assert_ne!(generations[0], generations[1]);
        assert_eq!(pixel(&image, 32, 16), GREEN, "drawn on the new device");

        drop((scene, fill));
        finish(renderer);
        assert_eq!(
            old_errors.load(Ordering::Relaxed),
            0,
            "validation errors on the lost device"
        );
        Ok(())
    }

    /// The uploads: a `write_buffer` (left half) and a `write_image` (right half) to
    /// resources the previous frame still reads show the new data in the next frame and
    /// the old in the previous one.
    #[test]
    fn a_write_to_a_resource_the_previous_frame_reads_shows_in_the_next_frame_only()
    -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::with(vec![GREEN_F, RED_F], 32.0, false);
        let scene = single_fill_scene(&fill);

        let images = renderer.render_frames_to_images(&[&scene, &scene], device_size(64, 32))?;
        assert_eq!(pixel(&images[0], 16, 16), GREEN, "frame N's buffer");
        assert_eq!(pixel(&images[0], 48, 16), GREEN, "frame N's image");
        assert_eq!(pixel(&images[1], 16, 16), RED, "frame N + 1's buffer");
        assert_eq!(pixel(&images[1], 48, 16), RED, "frame N + 1's image");
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn an_upload_larger_than_the_area_grows_it() -> anyhow::Result<()> {
        const SIZE: usize = 3 << 20;
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let upload = Arc::new(BigUpload {
            data: (0..SIZE).map(|index| (index % 251) as u8).collect(),
            buffer: Mutex::new(None),
            capacities: Mutex::new(None),
        });
        let bounds = rect(0.0, 0.0, 8.0, 8.0);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(bounds, bounds, upload.clone()));
        scene.finish();

        renderer.render_scene(&scene, device_size(8, 8))?;
        let (before, after) = upload.capacities.lock().unwrap().expect("prepared");
        assert!(before < SIZE as u64, "the area starts smaller: {before}");
        assert!(after >= SIZE as u64, "the area grew to {after}");
        let buffer = upload
            .buffer
            .lock()
            .unwrap()
            .as_ref()
            .expect("prepared")
            .buffer;
        let bytes = renderer.read_buffer(buffer, SIZE as u64)?;
        assert!(bytes == upload.data, "the 3 MiB upload reads back");
        drop((scene, upload));
        finish(renderer);
        Ok(())
    }

    /// Review focus 2: a scrolled map's custom paint starts left of and above the target.
    /// Vulkan rejects negative scissor offsets, so the scissor is clamped to the target.
    #[test]
    fn custom_paint_partly_off_the_target_draws_its_visible_part() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let fill = Fill::new(GREEN_F);
        let bounds = rect(-16.0, -8.0, 48.0, 32.0);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(bounds, bounds, fill.clone()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(pixel(&image, 8, 8), GREEN);
        assert_ne!(pixel(&image, 40, 8), GREEN);
        assert_ne!(pixel(&image, 8, 28), GREEN);
        drop((scene, fill));
        finish(renderer);
        Ok(())
    }
}
