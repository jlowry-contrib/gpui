//! A Direct3D 12 renderer for GPUI, ported from `gpui_renderer_d3d11`, with the same public
//! surface: a [`D3D12Session`] shares one device among its windows' [`D3D12Renderer`]s,
//! watches for device loss and rebuilds them.
//!
//! The crate is empty on targets other than Windows.
#![cfg(target_os = "windows")]

mod atlas;
mod custom_paint;
mod devices;
mod frames;
mod pipelines;
mod renderer;
mod resource;
mod shaders;
mod swap_chain;
mod upload;
#[cfg(all(test, feature = "test-support"))]
mod window_tests;

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use parking_lot::Mutex;
use windows::Win32::{Foundation::HWND, Graphics::Direct3D12::ID3D12Device};

pub use custom_paint::{
    D3D12CustomPaint, D3D12CustomPaintInfo, D3D12CustomPainter, D3D12CustomPrepare,
    D3D12CustomTargets,
};
use devices::Devices;
pub use renderer::D3D12Renderer;
use renderer::Output;
use swap_chain::WindowHandle;

// Every renderer object may move to another thread, and a session is shared between them.
const _: () = {
    const fn send<T: Send>() {}
    const fn send_sync<T: Send + Sync>() {}
    send::<D3D12Renderer>();
    send_sync::<D3D12Session>();
    send_sync::<D3D12CustomPaint>();
};

/// Text rendering preferences used by the glyph shaders, as `gpui_renderer_d3d11`'s.
#[derive(Clone, Copy, Debug)]
pub struct FontRenderingParams {
    /// The gamma correction ratios for the alpha of glyph coverage
    /// (`gpui::get_gamma_correction_ratios`).
    pub gamma_ratios: [f32; 4],
    /// The contrast added to grayscale-antialiased text.
    pub grayscale_enhanced_contrast: f32,
    /// The contrast added to subpixel-antialiased text.
    pub subpixel_enhanced_contrast: f32,
    /// Whether the display's subpixels are in BGR order rather than RGB.
    pub is_bgr: bool,
}

/// Shared Direct3D 12 devices for windows in one graphics session, as
/// `gpui_renderer_d3d11`'s `D3D11Session`.
///
/// Device loss works differently from Direct3D 11's: Direct3D 12 devices are singletons
/// per adapter, and a removed one can't be replaced while anything holds it, its child
/// objects included. So the [`device_monitor`](Self::device_monitor) only lets go of the
/// session's devices and reports the loss; [`recover_renderer`](Self::recover_renderer)
/// makes each renderer let go of everything it made on them; and the next generation's
/// devices are made at the first [`create_renderer`](Self::create_renderer),
/// [`D3D12Renderer::mark_drawable`] or [`D3D12Renderer::draw`] after that, retried at every
/// call while something still holds the old device.
#[derive(Clone)]
pub struct D3D12Session {
    shared: Arc<Shared>,
    disable_direct_composition: bool,
}

impl D3D12Session {
    /// Creates the device set shared by the windows of a platform instance.
    pub fn new(disable_direct_composition: bool) -> Result<Self> {
        Ok(Self {
            shared: Shared::new(Devices::new).context("Creating Direct3D 12 devices")?,
            disable_direct_composition,
        })
    }

    /// A session on WARP, after device loss too.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn new_warp(disable_direct_composition: bool) -> Result<Self> {
        Ok(Self {
            shared: Shared::new(Devices::new_warp)?,
            disable_direct_composition,
        })
    }

    /// Whether windows need a DirectComposition presentation target.
    pub fn uses_direct_composition(&self) -> bool {
        !self.disable_direct_composition
    }

    /// Creates the renderer for a window with the platform's font preferences. It draws
    /// nothing until the first [`resize`](D3D12Renderer::resize).
    pub fn create_renderer(
        &self,
        hwnd: HWND,
        font_params: FontRenderingParams,
    ) -> Result<D3D12Renderer> {
        if self.disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }
        let output = Output::Window {
            window: WindowHandle(hwnd),
            composition: !self.disable_direct_composition,
        };
        // A 1 × 1 swap chain until the window's first size, as Direct3D 11's.
        let size = gpui::Size {
            width: gpui::DevicePixels(1),
            height: gpui::DevicePixels(1),
        };
        D3D12Renderer::new(self.shared.clone(), output, size, font_params)
            .context("Creating the Direct3D 12 renderer")
    }

    /// Recovers one window's renderer after a device loss: it lets go of everything it made
    /// on the lost device, and makes it again on the session's next devices at its next
    /// [`mark_drawable`](D3D12Renderer::mark_drawable).
    ///
    /// A renderer already drawing on the session's current devices is left as it is: the
    /// monitor signals recovery again while any renderer stays paused.
    pub fn recover_renderer(&self, renderer: &mut D3D12Renderer) -> Result<()> {
        renderer.recover();
        Ok(())
    }

    /// True for snapshots of the same session, including after device replacement.
    pub fn same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// Returns a check for the frame thread. On device loss (the device removed, or a
    /// renderer's failed resize) the session lets go of its devices and the callback
    /// receives the session snapshot to recover every renderer with
    /// ([`recover_renderer`](Self::recover_renderer)); the next generation's devices are
    /// made once nothing holds the old one.
    ///
    /// The platform calls `mark_drawable` once a signal, so while the devices aren't
    /// replaced yet, or any renderer stays paused (the first rebuild failed: a driver still
    /// resetting, or something releasing the lost device late), the check signals again,
    /// about once a second, until every renderer draws.
    pub fn device_monitor(
        &self,
        on_recovered: impl Fn(&D3D12Session) + Send + 'static,
    ) -> impl FnMut() -> Result<()> + Send + 'static {
        let graphics = self.clone();
        let mut last_signal: Option<Instant> = None;
        move || {
            let mut signal_again = || {
                let now = Instant::now();
                if last_signal.is_none_or(|last| now.duration_since(last) >= RESIGNAL_INTERVAL) {
                    last_signal = Some(now);
                    log::info!(
                        "Direct3D 12 renderers still paused after a device loss; signalling recovery again."
                    );
                    on_recovered(&graphics);
                }
            };
            let Some(device) = graphics.shared.current_device() else {
                // Lost and not yet replaced: the renderers make the new devices. A failed
                // resize meanwhile is mended by that.
                graphics
                    .shared
                    .invalidate_devices
                    .store(false, Ordering::Release);
                signal_again();
                return Ok(());
            };
            // SAFETY: plain COM call on a valid device.
            let device_lost = unsafe { device.GetDeviceRemovedReason() };
            drop(device);
            if let Err(error) = device_lost {
                log::error!("Direct3D 12 device lost detected: {error:?}");
            } else if !graphics
                .shared
                .invalidate_devices
                .swap(false, Ordering::Acquire)
            {
                if graphics.shared.paused_renderers.load(Ordering::Acquire) > 0 {
                    signal_again();
                }
                return Ok(());
            }

            // Recreating the device too soon after loss can leave windows blank.
            std::thread::sleep(Duration::from_millis(350));
            graphics.shared.release();
            log::info!("Direct3D 12 devices released; renderers rebuild on new ones.");
            last_signal = Some(Instant::now());
            on_recovered(&graphics);
            Ok(())
        }
    }
}

/// What every snapshot of a session shares: its current devices, and how to make the
/// next ones.
pub(crate) struct Shared {
    /// Set when a renderer's resize fails, for the device monitor to replace the devices.
    invalidate_devices: AtomicBool,
    /// How many renderers are paused after a device loss, waiting for a forced render.
    paused_renderers: AtomicUsize,
    slot: Mutex<DeviceSlot>,
    /// Makes the devices of the given generation: the first, and each after device loss.
    create_devices: fn(u64) -> Result<Devices>,
}

struct DeviceSlot {
    /// `None` from a device loss until a renderer or `create_renderer` makes new ones.
    current: Option<Devices>,
    /// The generation the next devices get.
    next_generation: u64,
    /// When a failure to make the next devices was last logged as a warning.
    last_warning: Option<Instant>,
}

/// How often a failure to replace a lost device is logged as a warning; in between it is
/// logged at debug level.
const DEVICE_WARNING_INTERVAL: Duration = Duration::from_secs(5);

/// How often the device monitor signals recovery again while renderers stay paused after
/// a device loss.
const RESIGNAL_INTERVAL: Duration = Duration::from_secs(1);

impl Shared {
    /// Makes the first devices (generation 0) with `create_devices`.
    pub(crate) fn new(create_devices: fn(u64) -> Result<Devices>) -> Result<Arc<Self>> {
        let devices = create_devices(0)?;
        Ok(Arc::new(Self {
            invalidate_devices: AtomicBool::new(false),
            paused_renderers: AtomicUsize::new(0),
            slot: Mutex::new(DeviceSlot {
                current: Some(devices),
                next_generation: 1,
                last_warning: None,
            }),
            create_devices,
        }))
    }

    /// The current devices, making the next generation's after a device loss. Fails while
    /// anything still holds the lost device (`DXGI_ERROR_DEVICE_REMOVED`, as
    /// `D3D12CreateDevice` returns the removed singleton), to be retried at the next call.
    pub(crate) fn devices(&self) -> Result<Devices> {
        let mut slot = self.slot.lock();
        if let Some(devices) = &slot.current {
            return Ok(devices.clone());
        }
        let generation = slot.next_generation;
        match (self.create_devices)(generation) {
            Ok(devices) => {
                log::info!("Direct3D 12 devices of generation {generation} created");
                slot.current = Some(devices.clone());
                slot.next_generation += 1;
                slot.last_warning = None;
                Ok(devices)
            }
            Err(error) => {
                let error = error.context(format!(
                    "Creating Direct3D 12 devices of generation {generation}: something may \
                     still hold the lost device"
                ));
                let now = Instant::now();
                if slot
                    .last_warning
                    .is_none_or(|last| now.duration_since(last) >= DEVICE_WARNING_INTERVAL)
                {
                    log::warn!("{error:#}");
                    slot.last_warning = Some(now);
                } else {
                    log::debug!("{error:#}");
                }
                Err(error)
            }
        }
    }

    /// The current device, if not lost.
    fn current_device(&self) -> Option<ID3D12Device> {
        Some(self.slot.lock().current.as_ref()?.device.clone())
    }

    /// Lets go of the current devices after a loss.
    fn release(&self) {
        self.slot.lock().current = None;
    }

    /// Whether `generation` is that of the current devices (`false` while they are lost).
    pub(crate) fn is_current(&self, generation: u64) -> bool {
        self.slot
            .lock()
            .current
            .as_ref()
            .is_some_and(|devices| devices.generation == generation)
    }

    /// Counts a renderer pausing (`true`) or resuming (`false`) after a device loss.
    pub(crate) fn count_paused(&self, paused: bool) {
        if paused {
            self.paused_renderers.fetch_add(1, Ordering::AcqRel);
        } else {
            self.paused_renderers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Asks the device monitor to replace the devices.
    pub(crate) fn invalidate(&self) {
        self.invalidate_devices.store(true, Ordering::Release);
    }
}

/// Keeps the tests that use a Direct3D 12 device to one at a time, from the device's
/// creation to its drop. Taken by every test that makes devices, for two reasons:
///
/// - a device is a per-adapter singleton, so a test that removes its device
///   (`RemoveDevice`) removes every other test's too;
/// - WARP crashes when threads draw with different shaders at once (see
///   [`D3D12Renderer`] and `tests/warp_threads.rs`).
#[cfg(test)]
pub(crate) fn one_device_test_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
