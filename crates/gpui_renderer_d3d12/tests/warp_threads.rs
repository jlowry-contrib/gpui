//! Several threads drawing with Direct3D 12 at once, using none of this crate's code:
//! only `windows`, the device's own objects and committed resources.
//!
//! The comparison tests crashed WARP (an access violation inside `d3d10warp.dll`, on
//! WARP's worker threads) when several of this crate's renderers were created, drew and
//! were dropped on several threads at once. This test does the same with raw Direct3D 12,
//! to tell WARP's fault from ours. It is ignored by default; run it with
//!
//! ```text
//! cargo test -p gpui_renderer_d3d12 --test warp_threads -- --ignored --nocapture
//! ```
//!
//! On a machine with a hardware Direct3D 12 adapter, set `WARP_THREADS_HARDWARE=1` to
//! run it on the default adapter instead of WARP.
//!
//! In the Windows 11 VM (WARP only), 2026-12-11, three runs each unless noted:
//!
//! | Test | Crashed |
//! |---|---|
//! | `four_threads_create_draw_and_drop`, `eight_threads_create_draw_and_drop` | 0 of 7 |
//! | `short_rounds` | 0 |
//! | `short_rounds_with_depth` | 0 |
//! | `short_rounds_with_eight_pipelines` (one shader) | 0 |
//! | `short_rounds_with_depth_and_eight_pipelines` (one shader) | 0 |
//! | `short_rounds_with_eight_different_shaders` | 3, then 2 of 2 more |
//! | `short_rounds_with_depth_and_eight_different_shaders` | 2 |
//!
//! Every crash is an access violation in `d3d10warp.dll` (reading address 0x24), the
//! same module and stack as the renderer's: WARP fails when threads use pipeline states
//! with different shaders while others create and release theirs.

#![cfg(target_os = "windows")]

use std::mem::ManuallyDrop;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::core::{Interface, PCSTR, s};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;

/// What each thread does.
#[derive(Clone, Copy)]
struct Config {
    threads: usize,
    /// Each thread creates everything, draws `frames` frames, and drops everything again,
    /// this many times.
    rounds: usize,
    frames: usize,
    /// Quads drawn per frame, each from one instance's data in an upload buffer.
    instances: u32,
    /// A D32 depth buffer, cleared to 0, tested GREATER and written, as the renderer's.
    depth: bool,
    /// Pipeline states created each round (one is drawn with), as the renderer's eight.
    pipelines: usize,
    /// Whether those pipeline states have different pixel shaders, the thread drawing with
    /// the one its number picks, as renderers drawing different scenes do.
    distinct: bool,
}

/// Long frames, few creations.
const LONG: Config = Config {
    threads: 8,
    rounds: 6,
    frames: 10,
    instances: 2000,
    depth: false,
    pipelines: 1,
    distinct: false,
};

/// The comparison tests' pattern: a renderer created, one small frame, dropped.
const SHORT: Config = Config {
    threads: 9,
    rounds: 6,
    frames: 1,
    instances: 10,
    depth: false,
    pipelines: 1,
    distinct: false,
};

const SHADER: &str = r#"
struct Instance { float4 bounds; float4 color; };
StructuredBuffer<Instance> instances : register(t0);
struct VsOut { float4 position : SV_Position; float4 color : COLOR; };
VsOut vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID) {
    Instance i = instances[instance];
    float2 corner = float2(vertex & 1, vertex >> 1);
    float2 pixel = i.bounds.xy + corner * i.bounds.zw;
    VsOut o;
    o.position = float4(pixel / float2(256, 192) * float2(2, -2) + float2(-1, 1), 0.5, 1);
    o.color = i.color;
    return o;
}
float4 ps(VsOut input) : SV_Target { return input.color; }
"#;

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn four_threads_create_draw_and_drop() {
    run_threads(Config { threads: 4, ..LONG });
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn eight_threads_create_draw_and_drop() {
    run_threads(LONG);
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds() {
    run_threads(SHORT);
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds_with_depth() {
    run_threads(Config {
        depth: true,
        ..SHORT
    });
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds_with_eight_pipelines() {
    run_threads(Config {
        pipelines: 8,
        ..SHORT
    });
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds_with_depth_and_eight_pipelines() {
    run_threads(Config {
        depth: true,
        pipelines: 8,
        ..SHORT
    });
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds_with_eight_different_shaders() {
    run_threads(Config {
        pipelines: 8,
        distinct: true,
        ..SHORT
    });
}

#[test]
#[ignore = "a diagnostic for WARP; run by hand"]
fn short_rounds_with_depth_and_eight_different_shaders() {
    run_threads(Config {
        depth: true,
        pipelines: 8,
        distinct: true,
        ..SHORT
    });
}

/// Prints which module an access violation happens in, before the process dies.
unsafe extern "system" fn report_access_violation(
    info: *mut windows::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    // SAFETY: the system passes a valid record; the module lookups only read it.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        if record.ExceptionCode.0 as u32 == 0xC000_0005 {
            let mut module = Default::default();
            let mut name = [0u16; 260];
            let _ = GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                windows::core::PCWSTR(record.ExceptionAddress.cast()),
                &mut module,
            );
            let length = GetModuleFileNameW(Some(module), &mut name) as usize;
            eprintln!(
                "access violation at {:?} in {} ({} {:#x})",
                record.ExceptionAddress,
                String::from_utf16_lossy(&name[..length]),
                if record.ExceptionInformation[0] == 0 {
                    "reading"
                } else {
                    "writing"
                },
                record.ExceptionInformation[1],
            );
        }
    }
    // EXCEPTION_CONTINUE_SEARCH: the process still dies as it would have.
    0
}

fn run_threads(config: Config) {
    // SAFETY: the handler only reads the exception record and prints.
    unsafe {
        windows::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
            1,
            Some(report_access_violation),
        );
    }
    let vs = compile(SHADER, "vs", s!("vs_5_0"));
    // Pixel shaders that differ in a constant, so their bytecode differs.
    let ps: Vec<Vec<u8>> = (0..config.pipelines)
        .map(|index| {
            let scale = if config.distinct {
                1.0 - index as f32 / 16.0
            } else {
                1.0
            };
            let source = SHADER.replace(
                "return input.color;",
                &format!("return input.color * {scale:.4};"),
            );
            compile(&source, "ps", s!("ps_5_0"))
        })
        .collect();
    let handles: Vec<_> = (0..config.threads)
        .map(|thread| {
            let (vs, ps) = (vs.clone(), ps.clone());
            std::thread::spawn(move || {
                for round in 0..config.rounds {
                    let pixel = draw_round(&config, &vs, &ps, thread);
                    assert_ne!(
                        pixel, [0; 4],
                        "thread {thread}, round {round}: nothing drawn"
                    );
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("a drawing thread");
    }
}

fn compile(source: &str, entry: &str, target: PCSTR) -> Vec<u8> {
    let entry = std::ffi::CString::new(entry).unwrap();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live across the call; the blobs receive the results.
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("warp_threads"),
            None,
            None,
            PCSTR(entry.as_ptr().cast()),
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(error) = result {
        panic!(
            "compiling {entry:?}: {error}: {:?}",
            errors.map(|blob| blob_bytes(&blob))
        );
    }
    blob_bytes(&code.unwrap())
}

fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
    // SAFETY: the blob owns `GetBufferSize` bytes at `GetBufferPointer`.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

fn adapter() -> IDXGIAdapter {
    // SAFETY: plain DXGI calls.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        if std::env::var_os("WARP_THREADS_HARDWARE").is_some() {
            factory.EnumAdapters(0).unwrap()
        } else {
            factory.EnumWarpAdapter().unwrap()
        }
    }
}

/// Creates a device's worth of objects, draws `config.frames` frames, reads back, and drops
/// everything. Returns the pixel at the centre of the last frame.
fn draw_round(config: &Config, vs: &[u8], ps: &[Vec<u8>], thread: usize) -> [u8; 4] {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain Direct3D 12 calls on objects created here and kept alive until the GPU
    // has finished with them (each frame is waited for before the next is recorded, and
    // the last before anything is dropped).
    unsafe {
        D3D12CreateDevice(&adapter(), D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        list.Close().unwrap();

        let root_signature = root_signature(&device);
        let pipelines: Vec<ID3D12PipelineState> = ps
            .iter()
            .map(|ps| pipeline(&device, &root_signature, vs, ps, config.depth))
            .collect();
        let pipeline = &pipelines[thread % pipelines.len()];
        let depth = config.depth.then(|| {
            let depth = committed(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: WIDTH as u64,
                    Height: HEIGHT,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_D32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                        | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            );
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let dsv = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateDepthStencilView(&depth, None, dsv);
            (depth, heap, dsv)
        });

        let target = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: WIDTH as u64,
                Height: HEIGHT,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let rtv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);

        // Instance data: bounds then colour, eight floats an instance.
        let instance_bytes = config.instances as u64 * 32;
        let instances = committed(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(instance_bytes),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut mapped = std::ptr::null_mut();
        instances.Map(0, None, Some(&mut mapped)).unwrap();
        let floats =
            std::slice::from_raw_parts_mut(mapped.cast::<f32>(), config.instances as usize * 8);
        for (index, instance) in floats.chunks_exact_mut(8).enumerate() {
            let x = (index * 7 % 240) as f32;
            let y = (index * 13 % 176) as f32;
            let shade = (index + thread) as f32 / config.instances as f32;
            instance.copy_from_slice(&[x, y, 16.0, 16.0, shade, 1.0 - shade, 0.5, 1.0]);
        }

        let row_pitch = WIDTH * 4;
        let readback = committed(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc((row_pitch * HEIGHT) as u64),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        for frame in 0..config.frames {
            allocator.Reset().unwrap();
            list.Reset(&allocator, pipeline).unwrap();
            list.SetGraphicsRootSignature(&root_signature);
            list.SetGraphicsRootShaderResourceView(0, instances.GetGPUVirtualAddress());
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: WIDTH as f32,
                Height: HEIGHT as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: WIDTH as i32,
                bottom: HEIGHT as i32,
            }]);
            let dsv = depth.as_ref().map(|(_, _, dsv)| *dsv);
            list.OMSetRenderTargets(
                1,
                Some(&rtv),
                false,
                dsv.as_ref().map(|dsv| dsv as *const _),
            );
            list.ClearRenderTargetView(rtv, &[0.1, 0.1, 0.1, 1.0], None);
            if let Some(dsv) = dsv {
                list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None);
            }
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            list.DrawInstanced(4, config.instances, 0, 0);
            if frame + 1 == config.frames {
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let destination = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(readback.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                Width: WIDTH,
                                Height: HEIGHT,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(target.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
                drop(ManuallyDrop::into_inner(destination.pResource));
                drop(ManuallyDrop::into_inner(source.pResource));
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let value = frame as u64 + 1;
            queue.Signal(&fence, value).unwrap();
            // A null event: blocks until the fence reaches `value`.
            fence
                .SetEventOnCompletion(value, HANDLE::default())
                .unwrap();
        }

        let mut mapped = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut mapped)).unwrap();
        let centre = ((HEIGHT / 2) * row_pitch + (WIDTH / 2) * 4) as usize;
        let pixel = std::slice::from_raw_parts(mapped.cast::<u8>().add(centre), 4);
        let pixel = [pixel[0], pixel[1], pixel[2], pixel[3]];
        readback.Unmap(0, None);
        instances.Unmap(0, None);
        pixel
    }
}

fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn committed(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: the descriptions live across the call.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut resource,
            )
            .unwrap();
    }
    resource.unwrap()
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            // A borrowed pointer: `ResourceBarrier` doesn't keep it, and the
            // `ManuallyDrop` never releases it.
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: copies the interface pointer without adding a reference; the
                // `ManuallyDrop` makes sure it is never released.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn root_signature(device: &ID3D12Device) -> ID3D12RootSignature {
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &parameter,
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `desc` and `parameter` live across the calls; the blob holds the result.
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        device
            .CreateRootSignature(0, &blob_bytes(&blob.unwrap()))
            .unwrap()
    }
}

fn pipeline(
    device: &ID3D12Device,
    root_signature: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    depth: bool,
) -> ID3D12PipelineState {
    let mut rtv_formats = [Default::default(); 8];
    rtv_formats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D12_BLEND_SRC_ALPHA,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: depth.into(),
            DepthWriteMask: if depth {
                D3D12_DEPTH_WRITE_MASK_ALL
            } else {
                D3D12_DEPTH_WRITE_MASK_ZERO
            },
            DepthFunc: D3D12_COMPARISON_FUNC_GREATER,
            ..Default::default()
        },
        DSVFormat: if depth {
            DXGI_FORMAT_D32_FLOAT
        } else {
            Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rtv_formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: `desc` and the bytecode live across the call.
    let pipeline = unsafe { device.CreateGraphicsPipelineState(&desc) }.unwrap();
    // SAFETY: taken out once, balancing the `clone` above.
    drop(unsafe { ManuallyDrop::take(&mut desc.pRootSignature) });
    pipeline
}
