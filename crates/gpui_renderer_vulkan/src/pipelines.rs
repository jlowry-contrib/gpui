//! The descriptor set layouts, the pipeline layout and the graphics pipelines, ported from
//! `gpui_renderer_wgpu::wgpu_renderer`'s `create_bind_group_layouts` and `create_pipelines`.
//! Every pipeline draws a four-vertex triangle strip per instance, tests depth with
//! `GREATER` against a `D32_SFLOAT` attachment, and is made for dynamic rendering
//! (`VkPipelineRenderingCreateInfo`) onto one colour format.

use anyhow::{Context as _, Result};
use ash::vk;
use std::ffi::CStr;

use crate::shaders::{STORAGE, SUBPIXEL};

/// The depth attachment's format.
pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// The depth test every pipeline makes: greater values are closer.
pub(crate) const DEPTH_COMPARE: vk::CompareOp = vk::CompareOp::GREATER;

/// The descriptor set layouts, the pipeline layouts and the atlas sampler the primitives
/// share. They don't depend on the target, so they live as long as the renderer.
pub(crate) struct PipelineLayouts {
    device: ash::Device,
    /// Set 0: `GlobalParams` (binding 0) and `GammaParams` (binding 1), both uniform.
    pub(crate) globals: vk::DescriptorSetLayout,
    /// Set 1 of quads, shadows, underlines and sprites: one read-only storage buffer of
    /// instances.
    pub(crate) instances: vk::DescriptorSetLayout,
    /// Set 1 of path tiles: the tiles (binding 0), curves (1) and paints (2), each a
    /// read-only storage buffer.
    pub(crate) path_tiles: vk::DescriptorSetLayout,
    /// Set 2 of sprites: the atlas texture (binding 0, a sampled image) and its sampler
    /// (binding 1), separate as the WGSL declares them.
    pub(crate) texture: vk::DescriptorSetLayout,
    /// Sets 0 and 1: globals, then instances.
    pub(crate) instances_pipeline_layout: vk::PipelineLayout,
    /// Sets 0 and 1: globals, then path tiles.
    pub(crate) path_tiles_pipeline_layout: vk::PipelineLayout,
    /// Sets 0 to 2: globals, instances, then the texture.
    pub(crate) sprites_pipeline_layout: vk::PipelineLayout,
    /// The atlas sampler: linear, clamped to the edge, as wgpu's default
    /// `SamplerDescriptor` with linear filters.
    pub(crate) atlas_sampler: vk::Sampler,
}

impl PipelineLayouts {
    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::create_bind_group_layouts,
    // the storage-buffer transport, and the atlas sampler of WgpuRendererCore::new. The
    // surfaces layout is left out: surfaces are macOS-only.
    pub(crate) fn new(device: &ash::Device) -> Result<Self> {
        let mut layouts = Self {
            device: device.clone(),
            globals: vk::DescriptorSetLayout::null(),
            instances: vk::DescriptorSetLayout::null(),
            path_tiles: vk::DescriptorSetLayout::null(),
            texture: vk::DescriptorSetLayout::null(),
            instances_pipeline_layout: vk::PipelineLayout::null(),
            path_tiles_pipeline_layout: vk::PipelineLayout::null(),
            sprites_pipeline_layout: vk::PipelineLayout::null(),
            atlas_sampler: vk::Sampler::null(),
        };
        // On an error, dropping `layouts` destroys what was made so far.
        let vertex_fragment = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let globals = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vertex_fragment),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        layouts.globals = create_set_layout(device, &globals)?;
        let storage = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vertex_fragment)
        };
        layouts.instances = create_set_layout(device, &[storage(0)])?;
        // Path tiles read their curves and paints too.
        layouts.path_tiles = create_set_layout(device, &[storage(0), storage(1), storage(2)])?;
        let texture = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vertex_fragment),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vertex_fragment),
        ];
        layouts.texture = create_set_layout(device, &texture)?;
        layouts.instances_pipeline_layout =
            create_pipeline_layout(device, &[layouts.globals, layouts.instances])?;
        layouts.path_tiles_pipeline_layout =
            create_pipeline_layout(device, &[layouts.globals, layouts.path_tiles])?;
        layouts.sprites_pipeline_layout = create_pipeline_layout(
            device,
            &[layouts.globals, layouts.instances, layouts.texture],
        )?;
        let sampler = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: a valid create info on a live device.
        layouts.atlas_sampler = unsafe { device.create_sampler(&sampler, None) }
            .context("creating the atlas sampler")?;
        Ok(layouts)
    }
}

impl Drop for PipelineLayouts {
    fn drop(&mut self) {
        // SAFETY: the owner drops the layouts after every pipeline made with them and once
        // no frame using them or the sampler is in flight; null handles are ignored.
        unsafe {
            self.device.destroy_sampler(self.atlas_sampler, None);
            for layout in [
                self.instances_pipeline_layout,
                self.path_tiles_pipeline_layout,
                self.sprites_pipeline_layout,
            ] {
                self.device.destroy_pipeline_layout(layout, None);
            }
            for layout in [self.texture, self.path_tiles, self.instances, self.globals] {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    // SAFETY: a valid create info, pointing at `bindings`, on a live device.
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .context("creating a descriptor set layout")
}

fn create_pipeline_layout(
    device: &ash::Device,
    set_layouts: &[vk::DescriptorSetLayout],
) -> Result<vk::PipelineLayout> {
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(set_layouts);
    // SAFETY: the set layouts are live and belong to this device.
    unsafe { device.create_pipeline_layout(&info, None) }.context("creating a pipeline layout")
}

/// How a pipeline blends its colour into the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blend {
    /// No blending: the colour replaces the target's.
    Opaque,
    /// wgpu's `BlendState::ALPHA_BLENDING`.
    Alpha,
    /// wgpu's `BlendState::PREMULTIPLIED_ALPHA_BLENDING`.
    PremultipliedAlpha,
    /// Subpixel text: the colour blends by the second fragment output's per-channel
    /// coverage (dual-source blending), and alpha isn't written.
    Subpixel,
}

impl Blend {
    fn attachment(self) -> vk::PipelineColorBlendAttachmentState {
        let state = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        // From wgpu's `BlendState` constants: the alpha component is `BlendComponent::OVER`
        // in both.
        let over = |state: vk::PipelineColorBlendAttachmentState, src_color: vk::BlendFactor| {
            state
                .blend_enable(true)
                .src_color_blend_factor(src_color)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
        };
        match self {
            Blend::Opaque => state,
            Blend::Alpha => over(state, vk::BlendFactor::SRC_ALPHA),
            Blend::PremultipliedAlpha => over(state, vk::BlendFactor::ONE),
            // From the `subpixel_blend` of WgpuRendererCore::create_pipelines, written with
            // `ColorWrites::COLOR`.
            Blend::Subpixel => over(state, vk::BlendFactor::SRC1_COLOR)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC1_COLOR)
                .color_write_mask(
                    vk::ColorComponentFlags::R
                        | vk::ColorComponentFlags::G
                        | vk::ColorComponentFlags::B,
                ),
        }
    }
}

/// One pipeline's description.
struct PipelineDesc<'a> {
    name: &'a str,
    layout: vk::PipelineLayout,
    vertex: (&'a [u32], &'a CStr),
    fragment: (&'a [u32], &'a CStr),
    blend: Blend,
    depth_write: bool,
}

/// The pipelines for one colour format and alpha mode. Rebuilt when either changes.
pub(crate) struct Pipelines {
    device: ash::Device,
    pub(crate) color_format: vk::Format,
    pub(crate) premultiplied_alpha: bool,
    pub(crate) quads: vk::Pipeline,
    pub(crate) opaque_quads: vk::Pipeline,
    pub(crate) shadows: vk::Pipeline,
    pub(crate) path_tiles: vk::Pipeline,
    pub(crate) underlines: vk::Pipeline,
    pub(crate) mono_sprites: vk::Pipeline,
    /// Present only when the device has dual-source blending.
    pub(crate) subpixel_sprites: Option<vk::Pipeline>,
    pub(crate) poly_sprites: vk::Pipeline,
}

impl Pipelines {
    // From gpui_renderer_wgpu::wgpu_renderer::WgpuRendererCore::create_pipelines: the same
    // entry points, blend states, topology and depth writes. The subpixel pipeline is made
    // only with dual-source blending; the surfaces pipeline is left out (macOS-only).
    pub(crate) fn new(
        device: &ash::Device,
        layouts: &PipelineLayouts,
        color_format: vk::Format,
        premultiplied_alpha: bool,
        dual_source_blending: bool,
    ) -> Result<Self> {
        let mut pipelines = Self {
            device: device.clone(),
            color_format,
            premultiplied_alpha,
            quads: vk::Pipeline::null(),
            opaque_quads: vk::Pipeline::null(),
            shadows: vk::Pipeline::null(),
            path_tiles: vk::Pipeline::null(),
            underlines: vk::Pipeline::null(),
            mono_sprites: vk::Pipeline::null(),
            subpixel_sprites: None,
            poly_sprites: vk::Pipeline::null(),
        };
        // On an error, dropping `pipelines` destroys what was made so far.
        let blend = if premultiplied_alpha {
            Blend::PremultipliedAlpha
        } else {
            Blend::Alpha
        };
        let layout = layouts.instances_pipeline_layout;
        let create = |desc: PipelineDesc<'_>| create_pipeline(device, color_format, &desc);
        pipelines.quads = create(PipelineDesc {
            name: "quads",
            layout,
            vertex: (STORAGE::VS_QUAD, c"vs_quad"),
            fragment: (STORAGE::FS_QUAD, c"fs_quad"),
            blend,
            depth_write: false,
        })?;
        pipelines.opaque_quads = create(PipelineDesc {
            name: "opaque_quads",
            layout,
            vertex: (STORAGE::VS_OPAQUE_QUAD, c"vs_opaque_quad"),
            fragment: (STORAGE::FS_OPAQUE_QUAD, c"fs_opaque_quad"),
            blend: Blend::Opaque,
            depth_write: true,
        })?;
        pipelines.shadows = create(PipelineDesc {
            name: "shadows",
            layout,
            vertex: (STORAGE::VS_SHADOW, c"vs_shadow"),
            fragment: (STORAGE::FS_SHADOW, c"fs_shadow"),
            blend,
            depth_write: false,
        })?;
        pipelines.path_tiles = create(PipelineDesc {
            name: "path_tiles",
            layout: layouts.path_tiles_pipeline_layout,
            vertex: (STORAGE::VS_PATH_TILE, c"vs_path_tile"),
            fragment: (STORAGE::FS_PATH_TILE, c"fs_path_tile"),
            blend,
            depth_write: false,
        })?;
        pipelines.underlines = create(PipelineDesc {
            name: "underlines",
            layout,
            vertex: (STORAGE::VS_UNDERLINE, c"vs_underline"),
            fragment: (STORAGE::FS_UNDERLINE, c"fs_underline"),
            blend,
            depth_write: false,
        })?;
        let sprites = layouts.sprites_pipeline_layout;
        pipelines.mono_sprites = create(PipelineDesc {
            name: "mono_sprites",
            layout: sprites,
            vertex: (STORAGE::VS_MONO_SPRITE, c"vs_mono_sprite"),
            fragment: (STORAGE::FS_MONO_SPRITE, c"fs_mono_sprite"),
            blend,
            depth_write: false,
        })?;
        if dual_source_blending {
            // Both stages from the subpixel set, as wgpu takes both from its module.
            pipelines.subpixel_sprites = Some(create(PipelineDesc {
                name: "subpixel_sprites",
                layout: sprites,
                vertex: (SUBPIXEL::VS_MONO_SPRITE, c"vs_mono_sprite"),
                fragment: (SUBPIXEL::FS_SUBPIXEL_SPRITE, c"fs_subpixel_sprite"),
                blend: Blend::Subpixel,
                depth_write: false,
            })?);
        }
        pipelines.poly_sprites = create(PipelineDesc {
            name: "poly_sprites",
            layout: sprites,
            vertex: (STORAGE::VS_POLY_SPRITE, c"vs_poly_sprite"),
            fragment: (STORAGE::FS_POLY_SPRITE, c"fs_poly_sprite"),
            blend,
            depth_write: false,
        })?;
        Ok(pipelines)
    }
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        // SAFETY: the owner drops the pipelines once no frame that binds them is in flight
        // (after its fence, or after waiting for every frame); null handles are ignored.
        unsafe {
            for pipeline in [
                self.quads,
                self.opaque_quads,
                self.shadows,
                self.path_tiles,
                self.underlines,
                self.mono_sprites,
                self.subpixel_sprites.unwrap_or_default(),
                self.poly_sprites,
            ] {
                self.device.destroy_pipeline(pipeline, None);
            }
        }
    }
}

/// Makes one graphics pipeline from two single-entry-point SPIR-V modules.
fn create_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    desc: &PipelineDesc<'_>,
) -> Result<vk::Pipeline> {
    let vertex = create_shader_module(device, desc.vertex.0)
        .with_context(|| format!("the {} vertex shader", desc.name))?;
    let fragment = match create_shader_module(device, desc.fragment.0) {
        Ok(module) => module,
        Err(error) => {
            // SAFETY: the module was just created and no pipeline uses it.
            unsafe { device.destroy_shader_module(vertex, None) };
            return Err(error).with_context(|| format!("the {} fragment shader", desc.name));
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex)
            .name(desc.vertex.1),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment)
            .name(desc.fragment.1),
    ];
    // No vertex buffers: the shaders read their instances from storage buffers.
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    // The viewport (its depth range places each batch in the drawing order) and the
    // scissor are set while drawing.
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    // wgpu's `PrimitiveState`: counter-clockwise front faces, no culling, filled.
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(desc.depth_write)
        .depth_compare_op(DEPTH_COMPARE);
    let attachments = [desc.blend.attachment()];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let color_formats = [color_format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);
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
        .layout(desc.layout)
        .push_next(&mut rendering);
    // SAFETY: every pointer in `info` points into locals that outlive the call, the
    // modules and layout are live, and the device has dynamic rendering (Vulkan 1.3).
    let result =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    // SAFETY: a pipeline keeps what it needs of its modules; they may go once it exists.
    unsafe {
        device.destroy_shader_module(vertex, None);
        device.destroy_shader_module(fragment, None);
    }
    let pipelines = result
        .map_err(|(_, error)| error)
        .with_context(|| format!("creating the {} pipeline", desc.name))?;
    Ok(pipelines[0])
}

fn create_shader_module(device: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is a whole SPIR-V module that outlives the call.
    unsafe { device.create_shader_module(&info, None) }.context("creating a shader module")
}
