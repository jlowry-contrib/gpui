//! The root signature and one pipeline state per primitive kind, with the blend, depth and
//! rasterizer states of `gpui_renderer_d3d11`'s.
//!
//! The root signature fits resource binding tier 1:
//!
//! | Index | Parameter | Register | What |
//! |---|---|---|---|
//! | 0 | 12 root constants | `b0` | [`GlobalParams`], once a frame |
//! | 1 | 4 root constants | `b1` | the batch's first instance, once a draw |
//! | 2 | root SRV | `t1` | the kind's instance data |
//! | 3 | root SRV | `t2` | the paths' curves |
//! | 4 | root SRV | `t3` | the paths' paints |
//! | 5 | table of 1 SRV | `t0` | the sprites' atlas texture |
//!
//! and a static linear, clamping sampler at `s0`. Every parameter is visible to both
//! stages, as Direct3D 11 binds the constant buffers and views to both.

use std::mem::ManuallyDrop;

use anyhow::{Context as _, Result, anyhow, ensure};
use windows::Win32::Graphics::{
    Direct3D::ID3DBlob,
    Direct3D12::{
        D3D_ROOT_SIGNATURE_VERSION_1, D3D12_BLEND, D3D12_BLEND_DESC, D3D12_BLEND_INV_SRC_ALPHA,
        D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_SRC_ALPHA,
        D3D12_BLEND_SRC1_COLOR, D3D12_BLEND_ZERO, D3D12_COLOR_WRITE_ENABLE_ALL,
        D3D12_COLOR_WRITE_ENABLE_ALPHA, D3D12_COMPARISON_FUNC_ALWAYS,
        D3D12_COMPARISON_FUNC_GREATER, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        D3D12_CULL_MODE_NONE, D3D12_DEFAULT_STENCIL_READ_MASK, D3D12_DEFAULT_STENCIL_WRITE_MASK,
        D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCILOP_DESC, D3D12_DEPTH_WRITE_MASK,
        D3D12_DEPTH_WRITE_MASK_ALL, D3D12_DEPTH_WRITE_MASK_ZERO, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        D3D12_FILL_MODE_SOLID, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_FLOAT32_MAX,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_LOGIC_OP_NOOP,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC,
        D3D12_RENDER_TARGET_BLEND_DESC, D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR,
        D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE,
        D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK, D3D12_STATIC_SAMPLER_DESC,
        D3D12_STENCIL_OP_KEEP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12SerializeRootSignature,
        ID3D12Device, ID3D12PipelineState, ID3D12RootSignature,
    },
    Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC,
    },
};

use crate::shaders::{ShaderModule, ShaderStage, shader_bytes};

/// The format of the targets the pipelines draw into.
pub(crate) const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
/// The depth buffer's format.
pub(crate) const DEPTH_FORMAT: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT;

/// Root parameter 0: [`GlobalParams`] as root constants (`b0`).
pub(crate) const ROOT_GLOBAL_PARAMS: u32 = 0;
/// Root parameter 1: [`BatchParams`] as root constants (`b1`).
pub(crate) const ROOT_BATCH_PARAMS: u32 = 1;
/// Root parameter 2: the instance data, a root SRV (`t1`).
pub(crate) const ROOT_INSTANCES: u32 = 2;
/// Root parameter 3: the paths' curves, a root SRV (`t2`).
pub(crate) const ROOT_PATH_CURVES: u32 = 3;
/// Root parameter 4: the paths' paints, a root SRV (`t3`).
pub(crate) const ROOT_PATH_PAINTS: u32 = 4;
/// Root parameter 5: a descriptor table of the atlas texture's SRV (`t0`).
pub(crate) const ROOT_SPRITE_TEXTURE: u32 = 5;

/// The shaders' `GlobalParams` constant buffer, set once a frame.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct GlobalParams {
    pub gamma_ratios: [f32; 4],
    pub viewport_size: [f32; 2],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
    pub is_bgr: u32,
    pub depth_scale: f32,
    pub _pad: [u32; 2],
}

/// The shaders' `BatchParams` constant buffer: the first instance of a draw.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct BatchParams {
    pub start_index: u32,
    pub _pad: [u32; 3],
}

/// How many 32-bit values a constant buffer of `T` takes.
const fn values_of<T>() -> u32 {
    assert!(
        size_of::<T>().is_multiple_of(16),
        "a constant buffer is whole float4s"
    );
    (size_of::<T>() / 4) as u32
}

/// The 32-bit values of [`GlobalParams`].
pub(crate) const GLOBAL_PARAMS_VALUES: u32 = values_of::<GlobalParams>();
/// The 32-bit values of [`BatchParams`].
pub(crate) const BATCH_PARAMS_VALUES: u32 = values_of::<BatchParams>();

/// How a pipeline blends into the target, as `gpui_renderer_d3d11`'s blend states.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Blend {
    /// Straight alpha over the target, alpha accumulated.
    Alpha,
    /// No blending: the opaque quads drawn ahead of everything else.
    Opaque,
    /// Dual-source per-channel coverage for subpixel text; alpha is left as it is.
    Subpixel,
}

/// The root signature and the pipelines of every primitive kind.
pub(crate) struct Pipelines {
    pub root_signature: ID3D12RootSignature,
    pub quad: ID3D12PipelineState,
    pub opaque_quad: ID3D12PipelineState,
    pub shadow: ID3D12PipelineState,
    pub path_tile: ID3D12PipelineState,
    pub underline: ID3D12PipelineState,
    pub monochrome_sprite: ID3D12PipelineState,
    pub subpixel_sprite: ID3D12PipelineState,
    pub polychrome_sprite: ID3D12PipelineState,
}

impl Pipelines {
    /// Creates the root signature and every pipeline on `device`. Fails on a build
    /// without compiled shaders (see `build.rs`).
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let root_signature = create_root_signature(device)?;
        let pipeline = |module, blend, depth_write| {
            create_pipeline(device, &root_signature, module, blend, depth_write)
                .with_context(|| format!("Creating the {module:?} pipeline"))
        };
        let zero = D3D12_DEPTH_WRITE_MASK_ZERO;
        Ok(Self {
            quad: pipeline(ShaderModule::Quad, Blend::Alpha, zero)?,
            opaque_quad: pipeline(
                ShaderModule::OpaqueQuad,
                Blend::Opaque,
                D3D12_DEPTH_WRITE_MASK_ALL,
            )?,
            shadow: pipeline(ShaderModule::Shadow, Blend::Alpha, zero)?,
            path_tile: pipeline(ShaderModule::PathTile, Blend::Alpha, zero)?,
            underline: pipeline(ShaderModule::Underline, Blend::Alpha, zero)?,
            monochrome_sprite: pipeline(ShaderModule::MonochromeSprite, Blend::Alpha, zero)?,
            subpixel_sprite: pipeline(ShaderModule::SubpixelSprite, Blend::Subpixel, zero)?,
            polychrome_sprite: pipeline(ShaderModule::PolychromeSprite, Blend::Alpha, zero)?,
            root_signature,
        })
    }
}

fn create_root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let constants = |register, values| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: register,
                RegisterSpace: 0,
                Num32BitValues: values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let view = |register| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let sprite_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let parameters = [
        constants(0, GLOBAL_PARAMS_VALUES),
        constants(1, BATCH_PARAMS_VALUES),
        view(1),
        view(2),
        view(3),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &sprite_range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    debug_assert_eq!(parameters.len() as u32, ROOT_SPRITE_TEXTURE + 1);
    // Direct3D 11's sampler state.
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
        MinLOD: 0.0,
        MaxLOD: D3D12_FLOAT32_MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: `desc` and everything it points to (`parameters`, `sprite_range`, `sampler`)
    // live across the call; the blobs receive the results.
    let serialized = unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut error),
        )
    };
    if let Err(serialize_error) = serialized {
        let message = error.as_ref().map(blob_text).unwrap_or_default();
        return Err(serialize_error).context(format!("Serializing the root signature: {message}"));
    }
    let blob = blob.ok_or_else(|| anyhow!("the root signature serialized to nothing"))?;
    // SAFETY: plain COM call; the blob's bytes are the serialized root signature.
    unsafe { device.CreateRootSignature(0, blob_bytes(&blob)) }
        .context("Creating the root signature")
}

/// The bytes of `blob`, valid while it lives.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: a blob's pointer and size describe its own buffer, which lives as long as
    // the blob.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// An error blob's text.
fn blob_text(blob: &ID3DBlob) -> String {
    String::from_utf8_lossy(blob_bytes(blob))
        .trim_end_matches('\0')
        .trim()
        .to_owned()
}

fn bytecode(module: ShaderModule, stage: ShaderStage) -> Result<D3D12_SHADER_BYTECODE> {
    let bytes = shader_bytes(module, stage);
    // The build script writes empty placeholders when it cannot run fxc.exe.
    ensure!(
        !bytes.is_empty(),
        "gpui_renderer_d3d12 was built without compiled shaders; see build.rs"
    );
    Ok(D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    })
}

fn blend_desc(blend: Blend) -> D3D12_BLEND_DESC {
    let target = |src: D3D12_BLEND, dest: D3D12_BLEND, src_alpha, dest_alpha, mask: i32| {
        D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: (blend != Blend::Opaque).into(),
            LogicOpEnable: false.into(),
            SrcBlend: src,
            DestBlend: dest,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: src_alpha,
            DestBlendAlpha: dest_alpha,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: mask as u8,
        }
    };
    let all = D3D12_COLOR_WRITE_ENABLE_ALL.0;
    let render_target = match blend {
        Blend::Alpha => target(
            D3D12_BLEND_SRC_ALPHA,
            D3D12_BLEND_INV_SRC_ALPHA,
            D3D12_BLEND_ONE,
            D3D12_BLEND_INV_SRC_ALPHA,
            all,
        ),
        Blend::Opaque => target(
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            all,
        ),
        // Transparent subpixel text can't be meaningfully blended onto anything else, so
        // alpha is not written.
        Blend::Subpixel => target(
            D3D12_BLEND_SRC1_COLOR,
            D3D12_BLEND_INV_SRC1_COLOR,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            all & !D3D12_COLOR_WRITE_ENABLE_ALPHA.0,
        ),
    };
    let mut desc = D3D12_BLEND_DESC::default();
    desc.RenderTarget[0] = render_target;
    desc
}

fn depth_stencil_desc(write: D3D12_DEPTH_WRITE_MASK) -> D3D12_DEPTH_STENCIL_DESC {
    let stencil_op = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_KEEP,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: write,
        DepthFunc: D3D12_COMPARISON_FUNC_GREATER,
        StencilEnable: false.into(),
        StencilReadMask: D3D12_DEFAULT_STENCIL_READ_MASK as u8,
        StencilWriteMask: D3D12_DEFAULT_STENCIL_WRITE_MASK as u8,
        FrontFace: stencil_op,
        BackFace: stencil_op,
    }
}

fn create_pipeline(
    device: &ID3D12Device,
    root_signature: &ID3D12RootSignature,
    module: ShaderModule,
    blend: Blend,
    depth_write: D3D12_DEPTH_WRITE_MASK,
) -> Result<ID3D12PipelineState> {
    let mut rtv_formats = [Default::default(); 8];
    rtv_formats[0] = RENDER_TARGET_FORMAT;
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // Taken back out below, so the reference added by `clone` is released.
        pRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
        VS: bytecode(module, ShaderStage::Vertex)?,
        PS: bytecode(module, ShaderStage::Pixel)?,
        BlendState: blend_desc(blend),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: false.into(),
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: true.into(),
            MultisampleEnable: true.into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 0,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        },
        DepthStencilState: depth_stencil_desc(depth_write),
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rtv_formats,
        DSVFormat: DEPTH_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: `desc` is a complete pipeline description; its bytecode is `'static` and
    // the root signature lives across the call.
    let pipeline = unsafe { device.CreateGraphicsPipelineState(&desc) };
    // SAFETY: taken out once, balancing the `clone` above.
    drop(unsafe { ManuallyDrop::take(&mut desc.pRootSignature) });
    pipeline.context("CreateGraphicsPipelineState")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::Devices;

    #[test]
    fn constant_buffers_match_the_shaders() {
        // cbuffer GlobalParams: float4, float2, float, float, uint, float, uint2.
        assert_eq!(GLOBAL_PARAMS_VALUES, 12);
        // cbuffer BatchParams: uint, uint3.
        assert_eq!(BATCH_PARAMS_VALUES, 4);
    }

    #[test]
    fn every_pipeline_is_created_on_warp() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        Pipelines::new(&devices.device).unwrap();
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }
}
