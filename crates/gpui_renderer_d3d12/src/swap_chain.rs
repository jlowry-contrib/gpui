//! A window's flip-model swap chain, on the window itself or, for DirectComposition,
//! on a composition visual, and the render target views of its buffers.

use anyhow::{Context as _, Result, ensure};
use windows::Win32::{
    Foundation::HWND,
    Graphics::{
        Direct3D12::{
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, ID3D12DescriptorHeap,
            ID3D12Device, ID3D12Resource,
        },
        DirectComposition::{
            DCompositionCreateDevice2, IDCompositionDesktopDevice, IDCompositionTarget,
            IDCompositionVisual2,
        },
        Dxgi::{
            Common::{DXGI_ALPHA_MODE_IGNORE, DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_SAMPLE_DESC},
            DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SCALING_NONE, DXGI_SCALING_STRETCH,
            DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_DISCARD,
            DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIFactory2, IDXGISwapChain1, IDXGISwapChain3,
        },
    },
};
use windows::core::{IUnknown, Interface as _};

use crate::{devices::Devices, pipelines::RENDER_TARGET_FORMAT, renderer::descriptor_heap};

/// The swap chain's buffers: one on screen, one drawn into.
pub(crate) const BUFFER_COUNT: u32 = 2;

/// A window handle that may move between threads with its renderer.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct WindowHandle(pub HWND);

// SAFETY: not a COM object: a window handle is a plain identifier that Win32 accepts from
// any thread for the calls the renderer makes with it (`CreateSwapChainForHwnd`,
// `MakeWindowAssociation`, `CreateTargetForHwnd`); it is never dereferenced.
unsafe impl Send for WindowHandle {}

/// A window's swap chain. Between frames every buffer is in `PRESENT` (`COMMON`).
pub(crate) struct SwapChain {
    // The composition target and visual hold the swap chain; they go first.
    _composition: Option<DirectComposition>,
    swap_chain: IDXGISwapChain3,
    buffers: Vec<ID3D12Resource>,
    _rtv_heap: ID3D12DescriptorHeap,
    rtv_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    rtv_increment: u32,
}

/// The DirectComposition objects showing a composition swap chain in its window.
struct DirectComposition {
    _target: IDCompositionTarget,
    _visual: IDCompositionVisual2,
    _device: IDCompositionDesktopDevice,
}

// SAFETY: not claimed free-threaded; they are only ever used from one thread at a time.
// The objects are called only in `DirectComposition::new`, on the thread creating the
// renderer; afterwards nothing calls them: they are only held, to keep the swap chain on
// screen, and released once, with the `SwapChain` that owns them exclusively (no clone,
// and the renderer holding it is not `Sync`). They are not apartment-bound COM objects
// (made by `DCompositionCreateDevice2`, not `CoCreateInstance` in an STA), so that one
// release may run on whichever thread the renderer has moved to.
unsafe impl Send for DirectComposition {}

impl SwapChain {
    /// Creates a `width` × `height` swap chain on `devices`' queue for `window`: for
    /// DirectComposition when `composition` (premultiplied alpha, so transparent windows
    /// show through), else on the window itself (alpha ignored), as
    /// `gpui_renderer_d3d11` does. The window must have no swap chain yet.
    pub(crate) fn new(
        devices: &Devices,
        window: WindowHandle,
        width: u32,
        height: u32,
        composition: bool,
    ) -> Result<Self> {
        // SAFETY: plain COM call on a valid adapter.
        let factory: IDXGIFactory2 =
            unsafe { devices.adapter.GetParent() }.context("Getting the DXGI factory")?;
        let mut desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: RENDER_TARGET_FORMAT,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFER_COUNT,
            Scaling: DXGI_SCALING_NONE,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: 0,
        };
        let (swap_chain, composition) = if composition {
            // Composition swap chains only support stretch scaling.
            desc.Scaling = DXGI_SCALING_STRETCH;
            desc.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED;
            // SAFETY: `desc` is valid for the call; the queue is the device's.
            let swap_chain: IDXGISwapChain1 =
                unsafe { factory.CreateSwapChainForComposition(&devices.queue, &desc, None) }
                    .context("Creating a swap chain for composition")?;
            let composition = DirectComposition::new(window.0, &swap_chain)
                .context("Showing the swap chain with DirectComposition")?;
            (swap_chain, Some(composition))
        } else {
            // SAFETY: `desc` is valid for the call; the queue is the device's; the window
            // is the caller's.
            let swap_chain = unsafe {
                factory.CreateSwapChainForHwnd(&devices.queue, window.0, &desc, None, None)
            }
            .context("Creating a swap chain for the window")?;
            // SAFETY: plain DXGI call for the caller's window.
            unsafe { factory.MakeWindowAssociation(window.0, DXGI_MWA_NO_ALT_ENTER) }
                .context("Turning off Alt+Enter")?;
            (swap_chain, None)
        };
        let swap_chain: IDXGISwapChain3 = swap_chain
            .cast()
            .context("The swap chain lacks IDXGISwapChain3")?;
        let device = &devices.device;
        let rtv_heap =
            descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, BUFFER_COUNT, false)?;
        // SAFETY: plain COM calls on a valid device and heap.
        let (rtv_start, rtv_increment) = unsafe {
            (
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            )
        };
        let mut this = Self {
            _composition: composition,
            swap_chain,
            buffers: Vec::new(),
            _rtv_heap: rtv_heap,
            rtv_start,
            rtv_increment,
        };
        this.take_buffers(device)?;
        Ok(this)
    }

    /// Gets the buffers and writes their render target views.
    fn take_buffers(&mut self, device: &ID3D12Device) -> Result<()> {
        let mut buffers = Vec::with_capacity(BUFFER_COUNT as usize);
        for index in 0..BUFFER_COUNT {
            // SAFETY: plain COM call; `index` is below the buffer count.
            let buffer: ID3D12Resource = unsafe { self.swap_chain.GetBuffer(index) }
                .with_context(|| format!("Getting swap chain buffer {index}"))?;
            // SAFETY: the view goes to descriptor `index` of the heap, below its size.
            unsafe { device.CreateRenderTargetView(&buffer, None, self.rtv(index)) };
            buffers.push(buffer);
        }
        self.buffers = buffers;
        Ok(())
    }

    fn rtv(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.rtv_start.ptr + (index * self.rtv_increment) as usize,
        }
    }

    /// The buffer to draw the next frame into, and its render target view.
    pub(crate) fn current(&self) -> Result<(&ID3D12Resource, D3D12_CPU_DESCRIPTOR_HANDLE)> {
        // SAFETY: plain COM call on a valid swap chain.
        let index = unsafe { self.swap_chain.GetCurrentBackBufferIndex() };
        let buffer = self
            .buffers
            .get(index as usize)
            .with_context(|| format!("no swap chain buffer {index}"))?;
        Ok((buffer, self.rtv(index)))
    }

    /// Resizes the buffers to `width` × `height`.
    ///
    /// The GPU must have finished every frame that drew into the old buffers: Direct3D 12
    /// doesn't track them, and `ResizeBuffers` releases them.
    pub(crate) fn resize(&mut self, device: &ID3D12Device, width: u32, height: u32) -> Result<()> {
        ensure!(width > 0 && height > 0, "a {width} × {height} swap chain");
        self.buffers.clear();
        // Resizing calls the adapter, which can report the device removed (a window moved
        // to a monitor on another GPU); the caller treats an error as device loss.
        // SAFETY: no references to the old buffers remain and the GPU is done with them
        // (the caller's contract).
        unsafe {
            self.swap_chain.ResizeBuffers(
                BUFFER_COUNT,
                width,
                height,
                RENDER_TARGET_FORMAT,
                DXGI_SWAP_CHAIN_FLAG(0),
            )
        }
        .context("Resizing the swap chain")?;
        self.take_buffers(device)
    }

    /// Presents the current buffer, without waiting for vertical blank, as
    /// `gpui_renderer_d3d11` does (GPUI's frames are paced by its vsync thread).
    pub(crate) fn present(&self) -> Result<()> {
        // SAFETY: plain COM call on a valid swap chain.
        unsafe { self.swap_chain.Present(0, DXGI_PRESENT(0)) }
            .ok()
            .context("Presenting the swap chain")
    }

    /// The buffers' size, as DXGI reports it.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn size(&self) -> (u32, u32) {
        // SAFETY: plain COM call on a valid swap chain.
        let desc = unsafe { self.swap_chain.GetDesc1() }.unwrap_or_default();
        (desc.Width, desc.Height)
    }

    /// Whether DirectComposition shows the swap chain.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn uses_composition(&self) -> bool {
        self._composition.is_some()
    }

    /// How many times the swap chain has presented.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn present_count(&self) -> Result<u32> {
        // SAFETY: plain COM call on a valid swap chain.
        Ok(unsafe { self.swap_chain.GetLastPresentCount() }?)
    }
}

impl DirectComposition {
    /// Shows `swap_chain` in `hwnd` through a new composition device, target and visual.
    /// The window must have no composition target yet.
    fn new(hwnd: HWND, swap_chain: &IDXGISwapChain1) -> Result<Self> {
        // SAFETY: plain DirectComposition calls; the device needs no rendering device
        // (the swap chain is the only content), and the window is the caller's.
        unsafe {
            let device: IDCompositionDesktopDevice = DCompositionCreateDevice2(None::<&IUnknown>)
                .context("Creating the composition device")?;
            let target = device
                .CreateTargetForHwnd(hwnd, false)
                .context("Creating the composition target")?;
            let visual = device
                .CreateVisual()
                .context("Creating the composition visual")?;
            visual.SetContent(swap_chain)?;
            target.SetRoot(&visual)?;
            device.Commit()?;
            Ok(Self {
                _target: target,
                _visual: visual,
                _device: device,
            })
        }
    }
}
