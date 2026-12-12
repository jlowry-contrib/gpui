//! Renderers on windows: sessions, swap chains, resizing, transparency and device loss, on
//! hidden test windows and WARP.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use gpui::{
    Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point, Quad, ScaledPixels, Scene,
    Size, WindowBackgroundAppearance,
};
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Device5, ID3D12Fence};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
};
use windows::core::{Interface as _, w};

use crate::{D3D12Session, FontRenderingParams, one_device_test_at_a_time};

/// A hidden top-level window, destroyed on drop. Declare it before its renderer, so the
/// renderer goes first.
struct TestWindow(HWND);

impl TestWindow {
    fn new() -> Self {
        // SAFETY: a plain window of the system's STATIC class, never shown, destroyed by
        // `Drop` on this thread.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("gpui_renderer_d3d12 window test"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                320,
                240,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap();
        Self(hwnd)
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        // SAFETY: the window was created on this thread by `new`.
        unsafe { DestroyWindow(self.0) }.ok();
    }
}

fn font_params() -> FontRenderingParams {
    FontRenderingParams {
        gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
        grayscale_enhanced_contrast: 1.0,
        subpixel_enhanced_contrast: 0.5,
        is_bgr: false,
    }
}

fn size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: Point {
            x: x.into(),
            y: y.into(),
        },
        size: Size {
            width: width.into(),
            height: height.into(),
        },
    }
}

/// An opaque red square at (8, 8), 16 pixels wide.
fn red_square() -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(Quad {
        order: 0,
        border_style: Default::default(),
        bounds: rect(8.0, 8.0, 16.0, 16.0),
        content_mask: ContentMask {
            bounds: rect(0.0, 0.0, 4096.0, 4096.0),
        },
        background: Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        }
        .into(),
        border_color: Default::default(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    });
    scene.finish();
    scene
}

/// Asserts `image` is `width` × `height`, the red square at (8, 8) and `background`
/// everywhere well outside it.
fn assert_red_square(image: &image::RgbaImage, width: u32, height: u32, background: [u8; 4]) {
    assert_eq!(image.dimensions(), (width, height));
    assert_eq!(
        image.get_pixel(16, 16).0,
        [255, 0, 0, 255],
        "inside the square"
    );
    for (x, y) in [(2, 2), (40, 4), (4, 40), (width - 1, height - 1)] {
        assert_eq!(image.get_pixel(x, y).0, background, "at ({x}, {y})");
    }
}

/// A fence the test signals from the CPU, and a wait for it put on the session's queue:
/// every frame submitted after it stays in flight until [`release`](Self::release).
struct QueueGate {
    fence: ID3D12Fence,
}

impl QueueGate {
    fn close(session: &D3D12Session) -> Self {
        let devices = session.shared.devices().unwrap();
        // SAFETY: plain COM calls on the session's valid device and queue.
        let fence = unsafe {
            let fence: ID3D12Fence = devices
                .device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .unwrap();
            devices.queue.Wait(&fence, 1).unwrap();
            fence
        };
        Self { fence }
    }

    /// Opens the gate from another thread after `delay`, setting `opened` just before.
    fn release_after(
        &self,
        delay: Duration,
        opened: Arc<AtomicBool>,
    ) -> std::thread::JoinHandle<()> {
        let fence = self.fence.clone();
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            opened.store(true, Ordering::SeqCst);
            // SAFETY: plain COM call on a valid fence.
            unsafe { fence.Signal(1) }.unwrap();
        })
    }
}

#[test]
fn resize_to_zero_then_back_draws() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let window = TestWindow::new();
    let mut renderer = session.create_renderer(window.0, font_params()).unwrap();
    renderer.resize(size(64, 48));
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    let presents = renderer.present_count().unwrap();

    renderer.resize(size(0, 0));
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_eq!(
        renderer.present_count().unwrap(),
        presents,
        "a 0 × 0 window presented"
    );

    renderer.resize(size(300, 200));
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_eq!(renderer.present_count().unwrap(), presents + 1);
    assert_eq!(renderer.swap_chain_size(), Some((300, 200)));
    let image = renderer
        .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_red_square(&image, 300, 200, [255; 4]);
    assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
}

#[test]
fn resize_while_frames_in_flight_keeps_old_buffers_until_their_fence() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let window = TestWindow::new();
    let mut renderer = session.create_renderer(window.0, font_params()).unwrap();
    renderer.resize(size(64, 48));

    let gate = QueueGate::close(&session);
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    let (completed, signalled) = renderer.fence_values();
    assert!(completed < signalled, "the frame is not in flight");

    let opened = Arc::new(AtomicBool::new(false));
    let opener = gate.release_after(Duration::from_millis(500), opened.clone());
    renderer.resize(size(200, 100));
    assert!(
        opened.load(Ordering::SeqCst),
        "resize released the buffers before the frame using them finished"
    );
    let (completed, signalled) = renderer.fence_values();
    assert!(completed >= signalled);
    opener.join().unwrap();

    assert_eq!(renderer.swap_chain_size(), Some((200, 100)));
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    let image = renderer
        .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_red_square(&image, 200, 100, [255; 4]);
    assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
}

#[test]
fn transparent_window_clears_to_transparent() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(false).unwrap();
    assert!(session.uses_direct_composition());
    let window = TestWindow::new();
    let mut renderer = session.create_renderer(window.0, font_params()).unwrap();
    assert_eq!(renderer.uses_composition(), Some(true));
    renderer.resize(size(64, 48));
    renderer
        .draw(&red_square(), WindowBackgroundAppearance::Transparent)
        .unwrap();
    let image = renderer
        .render_to_image(&red_square(), WindowBackgroundAppearance::Transparent)
        .unwrap();
    assert_red_square(&image, 64, 48, [0; 4]);
    assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());

    // Without composition the window's swap chain is opaque.
    let opaque_session = D3D12Session::new_warp(true).unwrap();
    assert!(!opaque_session.uses_direct_composition());
    let other = TestWindow::new();
    let renderer = opaque_session
        .create_renderer(other.0, font_params())
        .unwrap();
    assert_eq!(renderer.uses_composition(), Some(false));
}

/// Two renderers of one session, as two windows. The platform recovers every window's
/// renderer in one message, then draws each with `mark_drawable` first.
#[test]
fn device_removed_recovers_with_a_new_generation() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let first_window = TestWindow::new();
    let second_window = TestWindow::new();
    let mut first = session
        .create_renderer(first_window.0, font_params())
        .unwrap();
    let mut second = session
        .create_renderer(second_window.0, font_params())
        .unwrap();
    first.resize(size(64, 48));
    second.resize(size(96, 72));
    for renderer in [&mut first, &mut second] {
        renderer
            .draw(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
    }
    let generation = first.device_generation().unwrap();
    assert_eq!(second.device_generation(), Some(generation));

    let recovered: Arc<Mutex<Option<D3D12Session>>> = Arc::default();
    let mut monitor = session.device_monitor({
        let recovered = recovered.clone();
        move |session| *recovered.lock().unwrap() = Some(session.clone())
    });
    monitor().unwrap();
    assert!(
        recovered.lock().unwrap().is_none(),
        "reported a live device"
    );

    {
        let device: ID3D12Device5 = first.device().unwrap().cast().unwrap();
        // SAFETY: plain COM call; removing the device is what the test is for.
        unsafe { device.RemoveDevice() };
    }
    monitor().unwrap();
    let snapshot = recovered
        .lock()
        .unwrap()
        .take()
        .expect("the monitor reported the device loss");
    assert!(snapshot.same_session(&session));

    snapshot.recover_renderer(&mut first).unwrap();
    assert_eq!(first.device_generation(), None, "kept the lost device");
    // The second renderer still holds the lost device, so no new one can be made yet:
    // drawing stays paused and each call tries again.
    first.mark_drawable();
    assert_eq!(
        first.device_generation(),
        None,
        "rebuilt while the lost device was held"
    );
    first
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert!(
        first
            .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
            .is_err()
    );

    snapshot.recover_renderer(&mut second).unwrap();
    // Nothing holds the lost device now: the first call makes the new one.
    first.mark_drawable();
    second.mark_drawable();
    assert_eq!(first.device_generation(), Some(generation + 1));
    assert_eq!(second.device_generation(), Some(generation + 1));
    assert_eq!(
        first.device().unwrap().as_raw(),
        second.device().unwrap().as_raw()
    );
    // SAFETY: plain COM call on a valid device.
    unsafe { first.device().unwrap().GetDeviceRemovedReason() }.unwrap();

    for (renderer, width, height) in [(&mut first, 64, 48), (&mut second, 96, 72)] {
        renderer
            .draw(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        let image = renderer
            .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        assert_red_square(&image, width, height, [255; 4]);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    // The monitor watches the new device, which is fine.
    monitor().unwrap();
    assert!(recovered.lock().unwrap().is_none());
}

/// What the platform does when the monitor signals recovery: recover every window's
/// renderer, then draw each with `mark_drawable` first (one forced render a signal).
fn platform_recovers(snapshot: &D3D12Session, renderers: &mut [&mut crate::D3D12Renderer]) {
    for renderer in renderers.iter_mut() {
        snapshot.recover_renderer(renderer).unwrap();
    }
    for renderer in renderers.iter_mut() {
        renderer.mark_drawable();
    }
}

/// Something (here a fence) holds the lost device through the first rebuild, so the one
/// forced render after the loss can't resume drawing. Once it lets go, an ordinary draw
/// rebuilds the device objects but stays paused; the monitor's next signal and the forced
/// render it brings resume every window, with no second device loss.
#[test]
fn a_late_release_of_the_lost_device_still_resumes_drawing() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let first_window = TestWindow::new();
    let second_window = TestWindow::new();
    let mut first = session
        .create_renderer(first_window.0, font_params())
        .unwrap();
    let mut second = session
        .create_renderer(second_window.0, font_params())
        .unwrap();
    first.resize(size(64, 48));
    second.resize(size(96, 72));
    for renderer in [&mut first, &mut second] {
        renderer
            .draw(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
    }
    let generation = first.device_generation().unwrap();

    let signals: Arc<Mutex<Vec<D3D12Session>>> = Arc::default();
    let mut monitor = session.device_monitor({
        let signals = signals.clone();
        move |session| signals.lock().unwrap().push(session.clone())
    });
    let take_signals = || std::mem::take(&mut *signals.lock().unwrap());

    // SAFETY: plain COM calls on the renderer's valid device.
    let late_holder: ID3D12Fence = unsafe {
        let device = first.device().unwrap();
        let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // SAFETY: removing the device is what the test is for.
        device.cast::<ID3D12Device5>().unwrap().RemoveDevice();
        fence
    };
    monitor().unwrap();
    let signalled = take_signals();
    assert_eq!(signalled.len(), 1, "the loss was not signalled once");
    platform_recovers(&signalled[0], &mut [&mut first, &mut second]);
    assert_eq!(
        first.device_generation(),
        None,
        "rebuilt while the fence held"
    );
    assert_eq!(
        second.device_generation(),
        None,
        "rebuilt while the fence held"
    );
    first
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_eq!(first.device_generation(), None);
    monitor().unwrap();
    assert!(take_signals().is_empty(), "signalled again within a second");

    drop(late_holder);
    // An ordinary (view-cached) draw may rebuild the device objects, but must not resume
    // drawing: its scene may name tiles of the emptied atlas.
    first
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_eq!(first.device_generation(), Some(generation + 1));
    assert_eq!(
        first.present_count().unwrap(),
        0,
        "an ordinary draw resumed a paused renderer"
    );
    assert!(
        first
            .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
            .is_err(),
        "an ordinary draw resumed a paused renderer"
    );

    // The monitor signals again, and the platform's forced render (`mark_drawable`)
    // resumes both. The first renderer, already on the new device, is kept.
    std::thread::sleep(Duration::from_millis(1100));
    monitor().unwrap();
    let signalled = take_signals();
    assert_eq!(
        signalled.len(),
        1,
        "no second signal for the paused windows"
    );
    assert!(signalled[0].same_session(&session));
    let first_device = first.device().unwrap().as_raw();
    platform_recovers(&signalled[0], &mut [&mut first, &mut second]);
    assert_eq!(
        first.device().unwrap().as_raw(),
        first_device,
        "the first renderer was rebuilt again"
    );
    assert_eq!(
        first.present_count().unwrap(),
        0,
        "the first renderer's swap chain was recreated"
    );
    assert_eq!(second.device_generation(), Some(generation + 1));

    for (renderer, width, height) in [(&mut first, 64, 48), (&mut second, 96, 72)] {
        renderer
            .draw(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        let image = renderer
            .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        assert_red_square(&image, width, height, [255; 4]);
    }

    // Every renderer draws: the monitor is quiet.
    std::thread::sleep(Duration::from_millis(1100));
    monitor().unwrap();
    assert!(take_signals().is_empty(), "signalled with nothing paused");
}

#[test]
fn gpu_specs_reports_warp_as_software() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let window = TestWindow::new();
    let renderer = session.create_renderer(window.0, font_params()).unwrap();
    let specs = renderer.gpu_specs().unwrap();
    eprintln!(
        "{} / {} / {}",
        specs.device_name, specs.driver_name, specs.driver_info
    );
    assert!(specs.is_software_emulated);
    assert!(
        specs.device_name.contains("Basic Render"),
        "{}",
        specs.device_name
    );
    assert!(!specs.driver_info.is_empty());
}

#[test]
fn two_renderers_share_a_session_and_one_can_be_dropped() {
    let _one = one_device_test_at_a_time();
    let session = D3D12Session::new_warp(true).unwrap();
    let first_window = TestWindow::new();
    let second_window = TestWindow::new();
    let mut first = session
        .create_renderer(first_window.0, font_params())
        .unwrap();
    let mut second = session
        .create_renderer(second_window.0, font_params())
        .unwrap();
    assert_eq!(
        first.device().unwrap().as_raw(),
        second.device().unwrap().as_raw(),
        "the renderers have their own devices"
    );
    first.resize(size(64, 48));
    second.resize(size(96, 72));

    // Both frames stay in flight until the gate opens; the first renderer is dropped
    // meanwhile, so its drop waits for its frame.
    let gate = QueueGate::close(&session);
    first
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    second
        .draw(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert!(first.fence_values().0 < first.fence_values().1);
    let opened = Arc::new(AtomicBool::new(false));
    let opener = gate.release_after(Duration::from_millis(300), opened.clone());
    drop(first);
    assert!(
        opened.load(Ordering::SeqCst),
        "the first renderer was dropped before its frame finished"
    );
    opener.join().unwrap();
    drop(first_window);

    for _ in 0..4 {
        second
            .draw(&red_square(), WindowBackgroundAppearance::Opaque)
            .unwrap();
    }
    let image = second
        .render_to_image(&red_square(), WindowBackgroundAppearance::Opaque)
        .unwrap();
    assert_red_square(&image, 96, 72, [255; 4]);
    assert_eq!(second.debug_layer_errors(), Vec::<String>::new());
}
