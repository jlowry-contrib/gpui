//! Device choice: the adapter, the Direct3D 12 device, its direct queue and its allocator.

use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context as _, Result, anyhow};
use gpu_allocator::{
    AllocationSizes,
    d3d12::{Allocator, AllocatorCreateDesc, ID3D12DeviceVersion},
};
use windows::Win32::Graphics::{
    Direct3D::D3D_FEATURE_LEVEL_11_0,
    Direct3D12::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FEATURE_ARCHITECTURE,
        D3D12_FEATURE_DATA_ARCHITECTURE, D3D12CreateDevice, ID3D12CommandQueue, ID3D12Device,
    },
    Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_DEBUG,
        DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory6,
    },
};

/// The vendor ID of Microsoft's software adapters.
const MICROSOFT_VENDOR_ID: u32 = 0x1414;
/// The device ID of the Microsoft Basic Render Driver (WARP).
const BASIC_RENDER_DEVICE_ID: u32 = 0x008C;

/// What kind of adapter a device runs on.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum AdapterKind {
    /// A GPU with its own memory.
    Discrete,
    /// A GPU sharing the CPU's memory.
    Integrated,
    /// A software rasterizer, such as WARP.
    Software,
}

impl AdapterKind {
    /// The rank of the kind in the order adapters are tried in, after the system's choice.
    fn rank(self) -> u8 {
        match self {
            Self::Discrete => 0,
            Self::Integrated => 1,
            Self::Software => 2,
        }
    }
}

/// An adapter's description.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct AdapterInfo {
    /// The adapter's name, as DXGI gives it.
    pub name: String,
    /// The PCI vendor ID.
    pub vendor_id: u32,
    /// The PCI device ID.
    pub device_id: u32,
    /// Discrete, integrated or software.
    pub kind: AdapterKind,
    /// Video memory not shared with the CPU, in bytes.
    pub dedicated_video_memory: u64,
}

/// The order to try adapters in, as indices into `preferred`, which is in DXGI's
/// high-performance order: the system's choice first, then discrete adapters before
/// integrated ones, software last (even if it is the system's choice). Stable within a
/// kind.
pub(crate) fn adapter_order(preferred: &[AdapterInfo]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..preferred.len()).collect();
    order.sort_by_key(|&index| {
        let kind = preferred[index].kind;
        let systems_choice = index == 0 && kind != AdapterKind::Software;
        (!systems_choice, kind.rank())
    });
    order
}

/// An adapter's kind from its DXGI flags and IDs and whether its memory is the CPU's
/// (`D3D12_FEATURE_DATA_ARCHITECTURE::UMA`).
fn adapter_kind(flags: u32, vendor_id: u32, device_id: u32, uma: bool) -> AdapterKind {
    let software_flag = flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
    let basic_render = vendor_id == MICROSOFT_VENDOR_ID && device_id == BASIC_RENDER_DEVICE_ID;
    if software_flag || basic_render {
        AdapterKind::Software
    } else if uma {
        AdapterKind::Integrated
    } else {
        AdapterKind::Discrete
    }
}

/// The device a renderer draws with.
pub(crate) struct Devices {
    /// The adapter the device runs on.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "GPU specs come with the window renderer")
    )]
    pub adapter: IDXGIAdapter1,
    /// The Direct3D 12 device, at feature level 11_0 or above.
    pub device: ID3D12Device,
    /// The device's one direct queue.
    pub queue: ID3D12CommandQueue,
    /// The adapter's description.
    #[cfg_attr(
        not(any(test, feature = "test-support")),
        expect(dead_code, reason = "GPU specs come with the window renderer")
    )]
    pub info: AdapterInfo,
    /// The allocator for the device's resources.
    pub allocator: Arc<Mutex<Allocator>>,
    /// Which device this is: a new one after device loss has a higher generation.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "device generations come with recovery and custom paint"
        )
    )]
    pub generation: u64,
}

impl Devices {
    /// Chooses an adapter (see [`adapter_order`]), falling back on WARP, and creates the
    /// device, queue and allocator on it.
    pub(crate) fn new(generation: u64) -> Result<Self> {
        let debug_layer = enable_debug_layer();
        let factory = dxgi_factory(debug_layer)?;
        let mut candidates = Vec::new();
        for index in 0.. {
            // SAFETY: plain COM call on a valid factory.
            let adapter = match unsafe {
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            } {
                Ok(adapter) => adapter,
                Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(error) => return Err(error).context("Enumerating adapters"),
            };
            match create_device(&adapter) {
                Ok(device) => match adapter_info(&adapter, &device) {
                    Ok(info) => candidates.push((adapter, device, info)),
                    Err(error) => log::warn!("Describing adapter {index}: {error:#}"),
                },
                Err(error) => log::info!("Adapter {index} has no Direct3D 12 device: {error:#}"),
            }
        }
        let infos: Vec<AdapterInfo> = candidates.iter().map(|(.., info)| info.clone()).collect();
        let chosen = adapter_order(&infos).first().copied();
        let (adapter, device, info) = match chosen {
            Some(index) => candidates.swap_remove(index),
            None => {
                log::warn!("No hardware Direct3D 12 adapter; falling back on WARP");
                warp(&factory)?
            }
        };
        Self::finish(adapter, device, info, generation)
    }

    /// Creates the device, queue and allocator on WARP.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only tests ask for WARP explicitly so far")
    )]
    pub(crate) fn new_warp(generation: u64) -> Result<Self> {
        let debug_layer = enable_debug_layer();
        let factory = dxgi_factory(debug_layer)?;
        let (adapter, device, info) = warp(&factory)?;
        Self::finish(adapter, device, info, generation)
    }

    fn finish(
        adapter: IDXGIAdapter1,
        device: ID3D12Device,
        info: AdapterInfo,
        generation: u64,
    ) -> Result<Self> {
        log::info!(
            "Direct3D 12 on {} ({:04x}:{:04x}, {:?}{})",
            info.name,
            info.vendor_id,
            info.device_id,
            info.kind,
            if info.kind == AdapterKind::Software {
                ", software"
            } else {
                ""
            }
        );
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: `desc` is a valid queue description for the call's duration.
        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&desc) }.context("Creating the direct queue")?;
        let allocator = Allocator::new(&AllocatorCreateDesc {
            device: ID3D12DeviceVersion::Device(device.clone()),
            debug_settings: Default::default(),
            allocation_sizes: allocation_sizes(),
        })
        .context("Creating the allocator")?;
        Ok(Self {
            adapter,
            device,
            queue,
            info,
            allocator: Arc::new(Mutex::new(allocator)),
            generation,
        })
    }

    /// The errors (and corruptions) the debug layer has recorded on the device. Empty
    /// when the debug layer is absent (Graphics Tools not installed).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn debug_layer_errors(&self) -> Vec<String> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_MESSAGE, D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR,
            ID3D12InfoQueue,
        };
        use windows::core::Interface as _;

        let Ok(queue) = self.device.cast::<ID3D12InfoQueue>() else {
            log::warn!("Direct3D 12 debug layer absent: validation is off");
            return Vec::new();
        };
        let mut errors = Vec::new();
        // SAFETY: plain COM calls on a valid info queue; the message buffer is allocated
        // with the length the first call returns and aligned for `D3D12_MESSAGE`.
        unsafe {
            for index in 0..queue.GetNumStoredMessages() {
                let mut length: usize = 0;
                if queue.GetMessage(index, None, &mut length).is_err() {
                    continue;
                }
                let words = length.div_ceil(size_of::<u64>());
                let mut buffer = vec![0u64; words];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(index, Some(message), &mut length).is_err() {
                    continue;
                }
                let message = &*message;
                if message.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                    || message.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                {
                    errors.push(
                        std::ffi::CStr::from_ptr(message.pDescription.cast())
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
        }
        errors
    }
}

/// The allocator's memory block sizes: 16 MiB to start, doubling as blocks are added, up to
/// 256 MiB for device memory and 64 MiB for host memory.
///
/// gpu-allocator's defaults start at 256 MiB of device memory and 64 MiB of host memory
/// for each kind of heap; a renderer then holds over half a gigabyte for a few megabytes
/// of resources. On WARP that is system memory committed at once: eight headless
/// renderers in one test process ran the Fusion VM (8 GB) out of memory.
fn allocation_sizes() -> AllocationSizes {
    const MIB: u64 = 1024 * 1024;
    AllocationSizes::new(16 * MIB, 16 * MIB)
        .with_max_device_memblock_size(256 * MIB)
        .with_max_host_memblock_size(64 * MIB)
}

/// Runs `f` until it succeeds, at most five times, with a short pause between tries:
/// a device lost may take a moment to come back.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "device-loss recovery comes with the window renderer"
    )
)]
pub(crate) fn try_to_recover_from_device_lost<T>(mut f: impl FnMut() -> Result<T>) -> Result<T> {
    let mut attempt = 0;
    loop {
        match f() {
            Ok(value) => return Ok(value),
            Err(error) if attempt == 4 => {
                return Err(error)
                    .context("Failed to recover from lost DirectX device after multiple attempts");
            }
            Err(_) => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(100 + attempt * 10));
            }
        }
    }
}

/// Enables the Direct3D 12 debug layer, once per process, in debug builds where it is
/// installed (Graphics Tools). Must run before the process's first device. Returns whether
/// it is on.
fn enable_debug_layer() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        #[cfg(debug_assertions)]
        {
            use windows::Win32::Graphics::Direct3D12::{D3D12GetDebugInterface, ID3D12Debug};

            let mut debug: Option<ID3D12Debug> = None;
            // SAFETY: `debug` receives the interface.
            match unsafe { D3D12GetDebugInterface(&mut debug) } {
                Ok(()) => {
                    if let Some(debug) = debug {
                        // SAFETY: plain COM call on a valid interface.
                        unsafe { debug.EnableDebugLayer() };
                        log::info!("Direct3D 12 debug layer on");
                        return true;
                    }
                }
                Err(error) => {
                    log::warn!("Direct3D 12 debug layer absent, validation is off: {error}");
                }
            }
            false
        }
        #[cfg(not(debug_assertions))]
        {
            false
        }
    })
}

fn dxgi_factory(debug_layer: bool) -> Result<IDXGIFactory6> {
    if debug_layer {
        // SAFETY: plain DXGI call.
        match unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_DEBUG) } {
            Ok(factory) => return Ok(factory),
            Err(error) => log::warn!("No DXGI debug factory: {error}"),
        }
    }
    // SAFETY: plain DXGI call.
    unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS::default()) }
        .context("Creating the DXGI factory")
}

fn create_device(adapter: &IDXGIAdapter1) -> Result<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: `adapter` is a valid adapter and `device` receives the device.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }
        .context("Creating a Direct3D 12 device at feature level 11_0")?;
    device.ok_or_else(|| anyhow!("D3D12CreateDevice returned no device"))
}

fn adapter_info(adapter: &IDXGIAdapter1, device: &ID3D12Device) -> Result<AdapterInfo> {
    // SAFETY: plain COM call on a valid adapter.
    let desc = unsafe { adapter.GetDesc1() }.context("Describing the adapter")?;
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: `architecture` is the structure `D3D12_FEATURE_ARCHITECTURE` asks for, with
    // its size; node 0 always exists.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&raw mut architecture).cast(),
            size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
        )
    }
    .context("Checking the device's architecture")?;
    let name = String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    Ok(AdapterInfo {
        name,
        vendor_id: desc.VendorId,
        device_id: desc.DeviceId,
        kind: adapter_kind(
            desc.Flags,
            desc.VendorId,
            desc.DeviceId,
            architecture.UMA.as_bool(),
        ),
        dedicated_video_memory: desc.DedicatedVideoMemory as u64,
    })
}

fn warp(factory: &IDXGIFactory6) -> Result<(IDXGIAdapter1, ID3D12Device, AdapterInfo)> {
    // SAFETY: plain COM call on a valid factory.
    let adapter: IDXGIAdapter1 =
        unsafe { factory.EnumWarpAdapter() }.context("Getting the WARP adapter")?;
    let device = create_device(&adapter).context("WARP")?;
    let info = adapter_info(&adapter, &device)?;
    Ok((adapter, device, info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::{
        Direct3D::{
            D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_12_1,
        },
        Direct3D12::{D3D12_FEATURE_DATA_FEATURE_LEVELS, D3D12_FEATURE_FEATURE_LEVELS},
        Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE,
    };

    fn info(kind: AdapterKind) -> AdapterInfo {
        AdapterInfo {
            name: format!("{kind:?}"),
            vendor_id: 0,
            device_id: 0,
            kind,
            dedicated_video_memory: 0,
        }
    }

    #[test]
    fn adapter_order_keeps_the_systems_preference_then_discrete_before_integrated_then_software() {
        use AdapterKind::*;
        let adapters = [info(Integrated), info(Software), info(Discrete)];
        assert_eq!(adapter_order(&adapters), [0, 2, 1]);
        let adapters = [
            info(Discrete),
            info(Integrated),
            info(Software),
            info(Discrete),
        ];
        assert_eq!(adapter_order(&adapters), [0, 3, 1, 2]);
        assert_eq!(adapter_order(&[]), Vec::<usize>::new());
    }

    #[test]
    fn software_adapter_is_detected_by_flags_and_basic_render_ids() {
        // Microsoft Basic Render Driver (WARP), with or without the flag.
        assert_eq!(adapter_kind(0, 0x1414, 0x008C, true), AdapterKind::Software);
        assert_eq!(
            adapter_kind(DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0x1414, 0x008C, true),
            AdapterKind::Software
        );
        // Any adapter flagged software.
        assert_eq!(
            adapter_kind(DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0x10DE, 0x1234, false),
            AdapterKind::Software
        );
        // Hardware: memory shared with the CPU is integrated, else discrete.
        assert_eq!(
            adapter_kind(0, 0x8086, 0x9A49, true),
            AdapterKind::Integrated
        );
        assert_eq!(
            adapter_kind(0, 0x10DE, 0x2484, false),
            AdapterKind::Discrete
        );
    }

    #[test]
    fn warp_device_is_software_at_feature_level_11_0() {
        let devices = Devices::new_warp(7).unwrap();
        assert_eq!(devices.info.kind, AdapterKind::Software);
        assert_eq!(devices.generation, 7);

        let requested: [D3D_FEATURE_LEVEL; 4] = [
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_12_0,
            D3D_FEATURE_LEVEL_12_1,
        ];
        let mut levels = D3D12_FEATURE_DATA_FEATURE_LEVELS {
            NumFeatureLevels: requested.len() as u32,
            pFeatureLevelsRequested: requested.as_ptr(),
            MaxSupportedFeatureLevel: D3D_FEATURE_LEVEL::default(),
        };
        // SAFETY: `levels` is the structure `D3D12_FEATURE_FEATURE_LEVELS` asks for, with
        // its size, and `requested` outlives the call.
        unsafe {
            devices.device.CheckFeatureSupport(
                D3D12_FEATURE_FEATURE_LEVELS,
                (&raw mut levels).cast(),
                size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() as u32,
            )
        }
        .unwrap();
        assert!(
            levels.MaxSupportedFeatureLevel.0 >= D3D_FEATURE_LEVEL_11_0.0,
            "max feature level {:#x}",
            levels.MaxSupportedFeatureLevel.0
        );
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn recovery_retries_until_success_and_gives_up_after_five_tries() {
        let mut calls = 0;
        let value = try_to_recover_from_device_lost(|| {
            calls += 1;
            if calls < 3 {
                Err(anyhow!("lost"))
            } else {
                Ok(calls)
            }
        })
        .unwrap();
        assert_eq!((value, calls), (3, 3));

        let mut calls = 0;
        let result: Result<()> = try_to_recover_from_device_lost(|| {
            calls += 1;
            Err(anyhow!("lost"))
        });
        assert!(result.is_err());
        assert_eq!(calls, 5);
    }

    #[test]
    fn new_chooses_a_device_with_an_allocator() {
        let devices = Devices::new(1).unwrap();
        assert!(!devices.info.name.is_empty());
        assert_eq!(devices.generation, 1);
        eprintln!(
            "chose {:?}; debug layer {}",
            devices.info,
            if enable_debug_layer() { "on" } else { "absent" }
        );
        // SAFETY: plain COM calls on valid interfaces.
        let (adapter, queue) = unsafe { (devices.adapter.GetDesc1(), devices.queue.GetDesc()) };
        assert_eq!(adapter.unwrap().DeviceId, devices.info.device_id);
        assert_eq!(queue.Type, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let allocator = devices.allocator.lock().unwrap();
        drop(allocator);
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }
}
