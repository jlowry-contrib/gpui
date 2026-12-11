//! The Direct3D 12 renderer draws what the Direct3D 11 renderer draws: every scene below is
//! rendered by both, at 256 × 192, and compared channel by channel. Direct3D 11 renders
//! each scene up to three times, each in a child process running that scene's test alone,
//! and Direct3D 12 must agree with one of those images: on the VM's SVGA adapter
//! Direct3D 11 draws one of two images, chosen once per process.
//!
//! A pixel agrees when no channel differs by more than 2/255. At least 99.9 % of the pixels
//! must agree and none may differ by more than 8/255, which leaves room for two devices
//! rounding differently (in the VM, Direct3D 11 runs on the virtual GPU and Direct3D 12 on
//! WARP), never for a missing primitive, a wrong blend or a shifted edge. On a failure the
//! scene's two images and their difference are written to `target/compare/<scene>/`.
//!
//! The sprites' atlas tiles are put into each renderer's own atlas by the test, rather than
//! rasterised from a font, so the scenes depend on no installed font.
//!
//! The Direct3D 11 renderer draws into a hidden window's swap chain, as it has no headless
//! target; it reads its back buffer without presenting.
#![cfg(all(target_os = "windows", feature = "test-support"))]

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::Context as _;
use gpui::{
    AtlasKey, AtlasTile, Background, BorderStyle, Bounds, ColorSpace, ContentMask, Corners,
    DevicePixels, Edges, FontId, GlyphId, Hsla, ImageId, MonochromeSprite, PaintedPath,
    PathBuilder, PlatformAtlas, Point, PolychromeSprite, Quad, RenderGlyphParams,
    RenderImageParams, RenderSvgParams, ScaledPixels, Scene, Shadow, Size, SpriteAnimationId,
    SubpixelSprite, TransformationMatrix, Underline, WindowBackgroundAppearance,
};
use gpui_renderer_d3d11::{D3D11Renderer, D3D11Session};
use gpui_renderer_d3d12::D3D12Renderer;
use image::RgbaImage;
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
};
use windows::core::w;

const WIDTH: i32 = 256;
const HEIGHT: i32 = 192;
/// The largest per-channel difference that counts as the same.
const CHANNEL_TOLERANCE: u8 = 2;
/// The share of pixels that must be within [`CHANNEL_TOLERANCE`].
const AGREEING_SHARE: f64 = 0.999;
/// The largest per-channel difference allowed anywhere.
const MAX_DIFFERENCE: u8 = 8;

/// Keeps the tests' Direct3D 12 renderers to one at a time: from creation to drop.
///
/// WARP (the Fusion VM's only Direct3D 12 device) crashes, with an access violation inside
/// `d3d10warp.dll`, when several threads create devices' objects, draw with different
/// shaders and drop them at once; `tests/warp_threads.rs` shows it with raw Direct3D 12
/// (`short_rounds_with_eight_different_shaders`). One at a time they never crashed.
static ONE_D3D12_RENDERER: Mutex<()> = Mutex::new(());

fn one_d3d12_renderer() -> MutexGuard<'static, ()> {
    ONE_D3D12_RENDERER
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn size() -> Size<DevicePixels> {
    device_size(WIDTH, HEIGHT)
}

fn d3d11_font_params() -> gpui_renderer_d3d11::FontRenderingParams {
    gpui_renderer_d3d11::FontRenderingParams {
        gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
        grayscale_enhanced_contrast: 1.0,
        subpixel_enhanced_contrast: 0.5,
        is_bgr: false,
    }
}

fn d3d12_font_params() -> gpui_renderer_d3d12::FontRenderingParams {
    let gpui_renderer_d3d11::FontRenderingParams {
        gamma_ratios,
        grayscale_enhanced_contrast,
        subpixel_enhanced_contrast,
        is_bgr,
    } = d3d11_font_params();
    gpui_renderer_d3d12::FontRenderingParams {
        gamma_ratios,
        grayscale_enhanced_contrast,
        subpixel_enhanced_contrast,
        is_bgr,
    }
}

/// A Direct3D 11 renderer on a hidden window, which it outlives by nothing: the renderer
/// goes first, then the window.
struct D3D11Target {
    renderer: Option<D3D11Renderer>,
    hwnd: HWND,
}

impl D3D11Target {
    fn new() -> anyhow::Result<Self> {
        // SAFETY: a plain window of the system's STATIC class, never shown, destroyed by
        // `Drop` on this thread.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("compare_d3d11"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                WIDTH,
                HEIGHT,
                None,
                None,
                None,
                None,
            )
        }
        .context("Creating the hidden window")?;
        let mut target = Self {
            renderer: None,
            hwnd,
        };
        let session = {
            let _capture = D3D11Log::capture();
            D3D11Session::new(true)?
        };
        let mut renderer = session.create_renderer(hwnd, d3d11_font_params())?;
        renderer.resize(size());
        target.renderer = Some(renderer);
        Ok(target)
    }

    fn renderer(&mut self) -> &mut D3D11Renderer {
        match self.renderer.as_mut() {
            Some(renderer) => renderer,
            None => unreachable!("set by new"),
        }
    }
}

impl Drop for D3D11Target {
    fn drop(&mut self) {
        self.renderer.take();
        // SAFETY: the window was created on this thread by `new`.
        unsafe { DestroyWindow(self.hwnd) }.ok();
    }
}

/// Captures `gpui_renderer_d3d11`'s log on this thread while alive: it logs
/// `Using GPU: <name>` for each adapter it tries, the last one being its choice.
struct D3D11Log;

thread_local! {
    static D3D11_LOG: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

struct ThreadLogger;

impl log::Log for ThreadLogger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        D3D11_LOG.with(|lines| {
            if let Some(lines) = lines.borrow_mut().as_mut() {
                lines.push(format!("{} {}", record.level(), record.args()));
            }
        });
    }

    fn flush(&self) {}
}

impl D3D11Log {
    fn capture() -> Self {
        static LOGGER: ThreadLogger = ThreadLogger;
        // Another test may have installed it already.
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Info);
        D3D11_LOG.with(|lines| *lines.borrow_mut() = Some(Vec::new()));
        Self
    }

    /// The adapter names the last capture on this thread logged.
    fn adapters() -> Vec<String> {
        D3D11_LOG.with(|lines| {
            lines
                .borrow()
                .iter()
                .flatten()
                .filter(|line| line.contains("Using GPU") || line.starts_with("ERROR"))
                .cloned()
                .collect()
        })
    }
}

impl Drop for D3D11Log {
    fn drop(&mut self) {
        D3D11_LOG.with(|lines| {
            if let Some(lines) = lines.borrow_mut().as_mut() {
                lines.push("(capture ended)".into());
            }
        });
    }
}

/// A hash of an image's pixels, to tell runs apart.
fn image_hash(image: &RgbaImage) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    image.as_raw().hash(&mut hasher);
    hasher.finish()
}

/// How many Direct3D 11 references are rendered, each in its own process, before the
/// scene counts as disagreeing.
///
/// In the Windows 11 VM, Direct3D 11 on VMware's SVGA adapter draws one of two images of
/// some scenes, the same one for every renderer of a process (the first test process
/// after the VM boots draws the other one), while Direct3D 12 on WARP draws the same image
/// every time; Direct3D 12 must match one of the references.
const D3D11_REFERENCES: usize = 3;

/// Set in a child process to the PNG file the child writes its Direct3D 11 reference to,
/// and nothing else: the reference-only run of one scene's test.
const REFERENCE_ENV: &str = "GPUI_D3D12_COMPARE_D3D11_REFERENCE";

/// A Direct3D 11 rendering of a scene, from a child process, with that child's log and
/// how Direct3D 12's image differs from it.
struct Reference {
    image: RgbaImage,
    log: Vec<String>,
    comparison: Comparison,
}

/// Renders the scene `build` makes through Direct3D 12 and asserts that it agrees with
/// one of up to [`D3D11_REFERENCES`] Direct3D 11 renderings of it, each made by a child
/// process running only this scene's test, `<name>_match`.
///
/// In such a child ([`REFERENCE_ENV`] set) it renders only the Direct3D 11 reference and
/// writes it to the file the variable names.
fn assert_agree(name: &str, build: fn(&Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene>) {
    if let Some(path) = std::env::var_os(REFERENCE_ENV) {
        let mut d3d11 = D3D11Target::new().expect("a Direct3D 11 renderer");
        let scene = build(&d3d11.renderer().sprite_atlas()).expect("the Direct3D 11 scene");
        let image = d3d11
            .renderer()
            .render_to_image(&scene, WindowBackgroundAppearance::Opaque)
            .expect("Direct3D 11 renders");
        eprintln!("Direct3D 11 log {:?}", D3D11Log::adapters());
        image
            .save(&path)
            .expect("the Direct3D 11 reference is written");
        return;
    }

    let (d3d12_image, debug_layer_errors, d3d12_adapter) = {
        let _one = one_d3d12_renderer();
        let mut d3d12 = D3D12Renderer::new_headless(size(), d3d12_font_params())
            .expect("a headless Direct3D 12 renderer");
        let d3d12_scene = build(&d3d12.sprite_atlas()).expect("the Direct3D 12 scene");
        let image = d3d12
            .render_to_image(&d3d12_scene, WindowBackgroundAppearance::Opaque)
            .expect("Direct3D 12 renders");
        (image, d3d12.debug_layer_errors(), d3d12.adapter_name())
    };
    eprintln!(
        "{name:<28} Direct3D 12 on {d3d12_adapter:?}, image {:016x}",
        image_hash(&d3d12_image)
    );

    let mut references: Vec<Reference> = Vec::new();
    for attempt in 1..=D3D11_REFERENCES {
        let reference = d3d11_reference(name, attempt, &d3d12_image);
        eprintln!(
            "{name:<28} Direct3D 11 reference {attempt} (own process), image {:016x}: {}",
            image_hash(&reference.image),
            reference.comparison
        );
        if attempt == 1 {
            // Two blank images would agree too.
            let colours: std::collections::HashSet<[u8; 4]> =
                reference.image.pixels().map(|pixel| pixel.0).collect();
            assert!(
                colours.len() >= 8,
                "scene {name} drew almost nothing: {} colours",
                colours.len()
            );
        }
        let agrees = reference.comparison.agrees();
        references.push(reference);
        if agrees {
            eprintln!("{name:<28} matched Direct3D 11 reference {attempt} of {D3D11_REFERENCES}");
            break;
        }
    }

    let matched = references
        .last()
        .is_some_and(|reference| reference.comparison.agrees());
    if !matched {
        let closest = references
            .iter()
            .min_by_key(|reference| (reference.comparison.outliers, reference.comparison.max))
            .expect("at least one reference");
        let directory = write_failure(name, &d3d12_image, &closest.image)
            .expect("the failure images are written");
        let tried = references
            .iter()
            .enumerate()
            .map(|(index, reference)| {
                format!(
                    "  reference {}: image {:016x}, {}; {:?}",
                    index + 1,
                    image_hash(&reference.image),
                    reference.comparison,
                    reference.log
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "scene {name}: Direct3D 12 (on {d3d12_adapter:?}, image {:016x}) agrees with none \
             of {} Direct3D 11 references; images of the closest in {}\n{tried}\n{}",
            image_hash(&d3d12_image),
            references.len(),
            directory.display(),
            worst_pixels(&d3d12_image, &closest.image)
        );
    }
    assert_eq!(
        debug_layer_errors,
        Vec::<String>::new(),
        "scene {name}: Direct3D 12 debug layer errors"
    );
}

/// Runs this test binary again for the test `<name>_match` alone, as a reference-only
/// child ([`REFERENCE_ENV`]), and reads the Direct3D 11 image it writes.
#[expect(
    clippy::disallowed_methods,
    reason = "the test waits for its own child process; blocking the test thread is the point"
)]
fn d3d11_reference(name: &str, attempt: usize, d3d12_image: &RgbaImage) -> Reference {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("compare-references");
    std::fs::create_dir_all(&directory).expect("the references' directory");
    let path = directory.join(format!("{name}-{}-{attempt}.png", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .args([
            format!("{name}_match").as_str(),
            "--exact",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(REFERENCE_ENV, &path)
        .output()
        .expect("the reference process runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "the Direct3D 11 reference process for {name} failed ({}):\n{}\n{stderr}",
        output.status,
        String::from_utf8_lossy(&output.stdout)
    );
    let image = image::open(&path)
        .unwrap_or_else(|error| panic!("reading the Direct3D 11 reference {path:?}: {error}"))
        .to_rgba8();
    let _ = std::fs::remove_file(&path);
    let log = stderr
        .lines()
        .filter(|line| line.contains("Direct3D 11 log"))
        .map(str::to_owned)
        .collect();
    Reference {
        comparison: compare(d3d12_image, &image),
        image,
        log,
    }
}

/// How far apart two images are.
struct Comparison {
    /// The largest difference of any channel of any pixel.
    max: u8,
    /// The 99.9th percentile of each pixel's largest channel difference.
    p999: u8,
    /// The pixels with a channel more than [`CHANNEL_TOLERANCE`] apart.
    outliers: usize,
    pixels: usize,
}

impl Comparison {
    fn allowed_outliers(&self) -> usize {
        (self.pixels as f64 * (1.0 - AGREEING_SHARE)).floor() as usize
    }

    fn agrees(&self) -> bool {
        self.outliers <= self.allowed_outliers() && self.max <= MAX_DIFFERENCE
    }
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max {} (at most {MAX_DIFFERENCE}), 99.9th percentile {}, {} of {} pixels over \
             {CHANNEL_TOLERANCE} (at most {} allowed)",
            self.max,
            self.p999,
            self.outliers,
            self.pixels,
            self.allowed_outliers()
        )
    }
}

fn pixel_difference(a: &image::Rgba<u8>, b: &image::Rgba<u8>) -> u8 {
    a.0.iter()
        .zip(b.0)
        .map(|(a, b)| a.abs_diff(b))
        .max()
        .unwrap_or(0)
}

fn compare(a: &RgbaImage, b: &RgbaImage) -> Comparison {
    assert_eq!(a.dimensions(), b.dimensions(), "the images' sizes differ");
    let mut differences: Vec<u8> = a
        .pixels()
        .zip(b.pixels())
        .map(|(a, b)| pixel_difference(a, b))
        .collect();
    differences.sort_unstable();
    let pixels = differences.len();
    Comparison {
        max: differences.last().copied().unwrap_or(0),
        p999: differences[((pixels as f64 * AGREEING_SHARE) as usize).min(pixels - 1)],
        outliers: differences
            .iter()
            .filter(|&&difference| difference > CHANNEL_TOLERANCE)
            .count(),
        pixels,
    }
}

/// The eight pixels that differ most, with both renderers' values, to name in a failure.
fn worst_pixels(d3d12: &RgbaImage, d3d11: &RgbaImage) -> String {
    let mut pixels: Vec<(u8, u32, u32)> = d3d12
        .enumerate_pixels()
        .map(|(x, y, pixel)| (pixel_difference(pixel, d3d11.get_pixel(x, y)), x, y))
        .collect();
    pixels.sort_unstable_by(|a, b| b.cmp(a));
    pixels
        .iter()
        .take(8)
        .map(|&(difference, x, y)| {
            format!(
                "  ({x}, {y}): Direct3D 12 {:?}, Direct3D 11 {:?}, {difference} apart",
                d3d12.get_pixel(x, y).0,
                d3d11.get_pixel(x, y).0
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Writes the two images and their difference, amplified, to `target/compare/<scene>/`.
fn write_failure(name: &str, d3d12: &RgbaImage, d3d11: &RgbaImage) -> anyhow::Result<PathBuf> {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .parent()
        .context("the target directory")?
        .join("compare")
        .join(name);
    std::fs::create_dir_all(&directory)?;
    d3d12.save(directory.join("d3d12.png"))?;
    d3d11.save(directory.join("d3d11.png"))?;
    let diff = RgbaImage::from_fn(d3d12.width(), d3d12.height(), |x, y| {
        let (a, b) = (d3d12.get_pixel(x, y), d3d11.get_pixel(x, y));
        let channel = |i: usize| (a.0[i].abs_diff(b.0[i]) as u32 * 16).min(255) as u8;
        image::Rgba([channel(0), channel(1), channel(2), 255])
    });
    diff.save(directory.join("diff.png"))?;
    Ok(directory)
}

#[test]
fn quads_match() {
    assert_agree("quads", quads);
}

#[test]
fn shadows_match() {
    assert_agree("shadows", shadows);
}

#[test]
fn paths_match() {
    assert_agree("paths", paths);
}

#[test]
fn underlines_match() {
    assert_agree("underlines", underlines);
}

#[test]
fn monochrome_sprites_match() {
    assert_agree("monochrome_sprites", monochrome_sprites);
}

#[test]
fn subpixel_sprites_match() {
    assert_agree("subpixel_sprites", subpixel_sprites);
}

#[test]
fn polychrome_sprites_match() {
    assert_agree("polychrome_sprites", polychrome_sprites);
}

#[test]
fn overlap_and_clipping_match() {
    assert_agree("overlap_and_clipping", overlap_and_clipping);
}

#[test]
fn many_glyphs_match() {
    assert_agree("many_glyphs", many_glyphs);
}

#[test]
fn renderer_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<D3D12Renderer>();
}

#[test]
fn renders_from_a_spawned_thread() {
    let _one = one_d3d12_renderer();
    let mut renderer = D3D12Renderer::new_headless(size(), d3d12_font_params())
        .expect("a headless Direct3D 12 renderer");
    let scene = overlap_and_clipping(&renderer.sprite_atlas()).expect("the scene");
    let on_test_thread = renderer
        .render_to_image(&scene, WindowBackgroundAppearance::Opaque)
        .expect("renders on the test thread");

    // A scene holds `Rc`s, so each thread builds its own; the renderer moves.
    let (renderer, images) = std::thread::spawn(move || {
        let scene = overlap_and_clipping(&renderer.sprite_atlas()).expect("the scene");
        let images: Vec<RgbaImage> = (0..10)
            .map(|frame| {
                renderer
                    .render_to_image(&scene, WindowBackgroundAppearance::Opaque)
                    .unwrap_or_else(|error| panic!("frame {frame} on the thread: {error:#}"))
            })
            .collect();
        (renderer, images)
    })
    .join()
    .expect("the render thread");
    for (frame, image) in images.iter().enumerate() {
        assert!(
            *image == on_test_thread,
            "frame {frame} on the spawned thread differs from the test thread's"
        );
    }
    assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
}

// Scene helpers.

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

fn whole() -> ContentMask<ScaledPixels> {
    ContentMask {
        bounds: rect(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
    }
}

fn mask(x: f32, y: f32, width: f32, height: f32) -> ContentMask<ScaledPixels> {
    ContentMask {
        bounds: rect(x, y, width, height),
    }
}

fn pixels_mask(x: f32, y: f32, width: f32, height: f32) -> ContentMask<gpui::Pixels> {
    ContentMask {
        bounds: Bounds {
            origin: gpui::point(gpui::px(x), gpui::px(y)),
            size: gpui::size(gpui::px(width), gpui::px(height)),
        },
    }
}

fn rgba(r: f32, g: f32, b: f32, a: f32) -> Hsla {
    gpui::Rgba { r, g, b, a }.into()
}

fn quad(bounds: Bounds<ScaledPixels>, background: impl Into<Background>) -> Quad {
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: whole(),
        background: background.into(),
        border_color: gpui::transparent_black(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    }
}

fn radii(radius: f32) -> Corners<ScaledPixels> {
    Corners::all(ScaledPixels(radius))
}

fn widths(width: f32) -> Edges<ScaledPixels> {
    Edges::all(ScaledPixels(width))
}

fn finished(mut scene: Scene) -> anyhow::Result<Scene> {
    scene.finish();
    Ok(scene)
}

fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

/// Inserts a `width` × `height` tile made of `bytes` into `atlas`.
fn tile(
    atlas: &Arc<dyn PlatformAtlas>,
    key: AtlasKey,
    width: i32,
    height: i32,
    bytes: Vec<u8>,
) -> anyhow::Result<AtlasTile> {
    atlas
        .get_or_insert_with(key, &mut || {
            Ok(Some((
                device_size(width, height),
                Cow::Owned(bytes.clone()),
            )))
        })?
        .context("the tile should be allocated")
}

fn glyph_key(glyph: u32, subpixel_rendering: bool, is_emoji: bool) -> AtlasKey {
    AtlasKey::Glyph(RenderGlyphParams {
        font_id: FontId(0),
        glyph_id: GlyphId(glyph),
        font_size: gpui::px(16.0),
        subpixel_variant: Point::default(),
        scale_factor: 1.0,
        is_emoji,
        subpixel_rendering,
        dilation: 0,
    })
}

/// A disc of coverage with a soft edge: one byte a pixel.
fn disc_coverage(size: u32) -> Vec<u8> {
    let centre = size as f32 / 2.0;
    (0..size * size)
        .map(|i| {
            let (x, y) = ((i % size) as f32 + 0.5, (i / size) as f32 + 0.5);
            let distance = ((x - centre).powi(2) + (y - centre).powi(2)).sqrt();
            ((centre - distance).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect()
}

/// A glyph-like coverage: diagonal strokes of varying coverage, one byte a pixel.
fn stroke_coverage(width: u32, height: u32, phase: u32) -> Vec<u8> {
    (0..width * height)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            match (x + y + phase) % 6 {
                0 | 1 => 255,
                2 => 128,
                3 => 32,
                _ => 0,
            }
        })
        .collect()
}

/// BGRA subpixel coverage: each channel its own ramp, as a glyph's coloured fringes.
fn subpixel_coverage(size: u32) -> Vec<u8> {
    (0..size * size)
        .flat_map(|i| {
            let (x, y) = (i % size, i / size);
            let blue = (x * 255 / (size - 1)) as u8;
            let green = (y * 255 / (size - 1)) as u8;
            let red = if (x / 3 + y / 3) % 2 == 0 { 255 } else { 64 };
            let alpha = blue.max(green).max(red);
            [blue, green, red, alpha]
        })
        .collect()
}

/// A BGRA image with straight alpha: a hue sweep across, alpha falling down it.
fn polychrome_image(size: u32) -> Vec<u8> {
    (0..size * size)
        .flat_map(|i| {
            let (x, y) = (i % size, i / size);
            let red = (x * 255 / (size - 1)) as u8;
            let green = 255 - red;
            let blue = ((x + y) * 255 / (2 * (size - 1))) as u8;
            let alpha = 255 - (y * 191 / (size - 1)) as u8;
            [blue, green, red, alpha]
        })
        .collect()
}

fn svg_disc(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<AtlasTile> {
    tile(
        atlas,
        AtlasKey::Svg(RenderSvgParams {
            path: "disc.svg".into(),
            size: device_size(32, 32),
        }),
        32,
        32,
        disc_coverage(32),
    )
}

fn image_tile(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<AtlasTile> {
    tile(
        atlas,
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        }),
        32,
        32,
        polychrome_image(32),
    )
}

fn mono(tile: &AtlasTile, bounds: Bounds<ScaledPixels>, color: Hsla) -> MonochromeSprite {
    MonochromeSprite {
        order: 0,
        animation: SpriteAnimationId::NONE,
        tile: *tile,
        bounds,
        content_mask: whole(),
        color,
        transformation: TransformationMatrix::unit(),
    }
}

fn poly(tile: &AtlasTile, bounds: Bounds<ScaledPixels>) -> PolychromeSprite {
    PolychromeSprite {
        order: 0,
        pad: 0,
        tile: *tile,
        grayscale: false.into(),
        opacity: 1.0,
        bounds,
        content_mask: whole(),
        corner_radii: Corners::default(),
    }
}

// The scenes.

/// Quads: opaque and translucent, rounded, bordered (solid and dashed, even and uneven
/// widths), gradients in both colour spaces, the slash pattern and the checkerboard, on and
/// off the pixel grid.
fn quads(_atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(rect(4.0, 4.0, 36.0, 28.0), gpui::red()));
    scene.insert_primitive(quad(rect(44.5, 4.25, 36.5, 28.5), rgba(0.2, 0.7, 0.4, 1.0)));
    scene.insert_primitive(Quad {
        corner_radii: radii(8.0),
        ..quad(rect(86.0, 4.0, 40.0, 28.0), rgba(0.9, 0.6, 0.1, 1.0))
    });
    scene.insert_primitive(Quad {
        border_color: gpui::white(),
        border_widths: widths(3.0),
        ..quad(rect(132.0, 4.0, 40.0, 28.0), gpui::blue())
    });
    scene.insert_primitive(Quad {
        border_color: rgba(1.0, 1.0, 0.0, 1.0),
        border_widths: Edges {
            top: ScaledPixels(1.0),
            right: ScaledPixels(4.0),
            bottom: ScaledPixels(6.0),
            left: ScaledPixels(2.0),
        },
        corner_radii: Corners {
            top_left: ScaledPixels(2.0),
            top_right: ScaledPixels(12.0),
            bottom_right: ScaledPixels(6.0),
            bottom_left: ScaledPixels(0.0),
        },
        ..quad(rect(178.0, 4.0, 72.0, 28.0), rgba(0.3, 0.1, 0.5, 1.0))
    });
    scene.insert_primitive(Quad {
        border_style: BorderStyle::Dashed,
        border_color: gpui::black(),
        border_widths: widths(2.0),
        ..quad(rect(4.0, 38.0, 60.0, 36.0), gpui::transparent_black())
    });
    scene.insert_primitive(Quad {
        border_style: BorderStyle::Dashed,
        border_color: rgba(0.0, 1.0, 1.0, 1.0),
        border_widths: widths(3.0),
        corner_radii: radii(10.0),
        ..quad(rect(70.0, 38.0, 60.0, 36.0), rgba(0.1, 0.1, 0.3, 1.0))
    });
    scene.insert_primitive(quad(
        rect(136.0, 38.0, 56.0, 36.0),
        gpui::linear_gradient(
            90.0,
            gpui::linear_color_stop(gpui::red(), 0.0),
            gpui::linear_color_stop(gpui::blue(), 1.0),
        ),
    ));
    scene.insert_primitive(Quad {
        corner_radii: radii(12.0),
        ..quad(
            rect(196.0, 38.0, 56.0, 36.0),
            gpui::linear_gradient(
                135.0,
                gpui::linear_color_stop(gpui::red(), 0.2),
                gpui::linear_color_stop(rgba(0.0, 1.0, 0.0, 1.0), 0.8),
            )
            .color_space(ColorSpace::Oklab),
        )
    });
    scene.insert_primitive(quad(
        rect(4.0, 80.0, 60.0, 44.0),
        gpui::linear_gradient(
            0.0,
            gpui::linear_color_stop(gpui::white(), 0.0),
            gpui::linear_color_stop(gpui::black(), 1.0),
        ),
    ));
    scene.insert_primitive(quad(
        rect(70.0, 80.0, 60.0, 44.0),
        gpui::pattern_slash(rgba(0.8, 0.2, 0.2, 1.0), 2.0, 4.0),
    ));
    scene.insert_primitive(quad(
        rect(136.0, 80.0, 56.0, 44.0),
        gpui::checkerboard(rgba(0.6, 0.6, 0.6, 1.0), 8.0),
    ));
    scene.insert_primitive(Quad {
        border_color: gpui::black(),
        border_widths: widths(1.5),
        corner_radii: radii(22.0),
        ..quad(rect(198.3, 80.6, 44.0, 44.0), rgba(0.9, 0.2, 0.5, 1.0))
    });
    // Translucent quads over each other and over opaque ones.
    scene.insert_primitive(quad(
        rect(4.0, 130.0, 120.0, 56.0),
        rgba(0.1, 0.2, 0.6, 1.0),
    ));
    scene.insert_primitive(quad(
        rect(20.0, 140.0, 140.0, 40.0),
        rgba(1.0, 0.0, 0.0, 0.5),
    ));
    scene.insert_primitive(Quad {
        corner_radii: radii(16.0),
        border_color: rgba(0.0, 0.0, 0.0, 0.6),
        border_widths: widths(2.0),
        ..quad(rect(100.0, 134.0, 140.0, 50.0), rgba(0.0, 0.8, 0.3, 0.35))
    });
    finished(scene)
}

/// Drop shadows, sharp and rounded, small and large blurs, and an inset shadow.
fn shadows(_atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
        rgba(0.9, 0.9, 0.85, 1.0),
    ));
    let drop_shadow = |shape: Bounds<ScaledPixels>, radius: f32, blur: f32, color: Hsla| {
        let blur_radius = ScaledPixels(blur);
        Shadow {
            order: 0,
            blur_radius,
            bounds: shape.dilate(blur_radius * 3.0),
            corner_radii: radii(radius),
            content_mask: whole(),
            color,
            shape_bounds: shape,
            shape_corner_radii: radii(radius),
            inset: false.into(),
            pad: 0,
        }
    };
    scene.insert_primitive(drop_shadow(
        rect(16.0, 16.0, 40.0, 40.0),
        0.0,
        2.0,
        rgba(0.0, 0.0, 0.0, 0.6),
    ));
    scene.insert_primitive(drop_shadow(
        rect(80.0, 16.0, 40.0, 40.0),
        10.0,
        6.0,
        rgba(0.0, 0.0, 0.4, 0.8),
    ));
    scene.insert_primitive(drop_shadow(
        rect(150.5, 20.5, 60.0, 30.0),
        4.0,
        12.0,
        rgba(0.8, 0.0, 0.0, 0.7),
    ));
    let element = rect(40.0, 100.0, 176.0, 60.0);
    scene.insert_primitive(quad(element, rgba(0.95, 0.95, 1.0, 1.0)));
    let hole = rect(46.0, 106.0, 164.0, 48.0);
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(5.0),
        bounds: element,
        corner_radii: radii(8.0),
        content_mask: whole(),
        color: rgba(0.0, 0.3, 0.0, 0.9),
        shape_bounds: hole,
        shape_corner_radii: radii(4.0),
        inset: true.into(),
        pad: 0,
    });
    finished(scene)
}

/// Filled paths, straight and curved, a stroke, and a path filled with a gradient.
fn paths(_atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let px = gpui::px;
    let point = |x: f32, y: f32| gpui::point(px(x), px(y));
    let path_mask = pixels_mask(0.0, 0.0, WIDTH as f32, HEIGHT as f32);
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
        rgba(0.15, 0.15, 0.2, 1.0),
    ));

    let mut triangle = PathBuilder::fill();
    triangle.move_to(point(10.0, 170.0));
    triangle.line_to(point(50.0, 10.0));
    triangle.line_to(point(90.0, 170.0));
    triangle.close();
    scene.insert_primitive(PaintedPath::new(
        triangle.build()?,
        1.0,
        path_mask,
        rgba(0.9, 0.3, 0.1, 1.0).into(),
    ));

    let mut star = PathBuilder::fill();
    let (cx, cy) = (140.0_f32, 80.0_f32);
    for i in 0..10 {
        let angle = std::f32::consts::PI * i as f32 / 5.0 - std::f32::consts::FRAC_PI_2;
        let radius = if i % 2 == 0 { 60.0 } else { 24.0 };
        let p = point(cx + radius * angle.cos(), cy + radius * angle.sin());
        if i == 0 {
            star.move_to(p);
        } else {
            star.line_to(p);
        }
    }
    star.close();
    scene.insert_primitive(PaintedPath::new(
        star.build()?,
        1.0,
        path_mask,
        rgba(0.2, 0.4, 1.0, 0.75).into(),
    ));

    let mut curve = PathBuilder::fill();
    curve.move_to(point(196.0, 170.0));
    curve.curve_to(point(250.0, 170.0), point(223.0, -20.0));
    curve.close();
    scene.insert_primitive(PaintedPath::new(
        curve.build()?,
        1.0,
        path_mask,
        gpui::linear_gradient(
            180.0,
            gpui::linear_color_stop(rgba(1.0, 1.0, 0.0, 1.0), 0.0),
            gpui::linear_color_stop(rgba(0.0, 0.8, 0.4, 1.0), 1.0),
        ),
    ));

    let mut stroke = PathBuilder::stroke(px(3.0));
    stroke.move_to(point(4.0, 96.0));
    stroke.curve_to(point(252.0, 96.0), point(128.0, 200.0));
    scene.insert_primitive(PaintedPath::new(
        stroke.build()?,
        1.0,
        path_mask,
        rgba(1.0, 1.0, 1.0, 0.9).into(),
    ));
    finished(scene)
}

/// Straight and wavy underlines, thin and thick, opaque and translucent, on and off the
/// pixel grid.
fn underlines(_atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
        rgba(0.1, 0.1, 0.15, 1.0),
    ));
    let underline =
        |bounds: Bounds<ScaledPixels>, thickness: f32, wavy: bool, color: Hsla| Underline {
            order: 0,
            pad: 0,
            bounds,
            content_mask: whole(),
            color,
            thickness: ScaledPixels(thickness),
            wavy: wavy.into(),
        };
    scene.insert_primitive(underline(
        rect(8.0, 10.0, 240.0, 1.0),
        1.0,
        false,
        gpui::white(),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 24.5, 240.0, 3.0),
        3.0,
        false,
        rgba(1.0, 0.5, 0.0, 1.0),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 44.0, 240.0, 6.0),
        1.0,
        true,
        gpui::red(),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 70.0, 240.0, 10.0),
        2.0,
        true,
        rgba(0.3, 0.8, 1.0, 1.0),
    ));
    scene.insert_primitive(underline(
        rect(8.3, 100.7, 240.0, 14.0),
        3.0,
        true,
        rgba(0.4, 1.0, 0.4, 0.7),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 140.0, 240.0, 2.0),
        2.0,
        false,
        rgba(1.0, 1.0, 1.0, 0.5),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 160.0, 240.0, 20.0),
        4.0,
        true,
        rgba(1.0, 0.2, 0.8, 0.9),
    ));
    finished(scene)
}

/// Monochrome sprites: an SVG at its own size and magnified, glyph-like tiles over a light
/// and a dark backdrop, translucent, and rotated.
fn monochrome_sprites(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let svg = svg_disc(atlas)?;
    let glyph = tile(
        atlas,
        glyph_key(1, false, false),
        24,
        24,
        stroke_coverage(24, 24, 0),
    )?;
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(128.0, 0.0, 128.0, HEIGHT as f32),
        rgba(0.2, 0.2, 0.25, 1.0),
    ));
    scene.insert_primitive(mono(&svg, rect(4.0, 4.0, 32.0, 32.0), gpui::red()));
    scene.insert_primitive(mono(
        &svg,
        rect(40.0, 4.0, 56.0, 56.0),
        rgba(0.2, 0.6, 0.4, 0.8),
    ));
    scene.insert_primitive(mono(&glyph, rect(4.0, 70.0, 24.0, 24.0), gpui::black()));
    scene.insert_primitive(mono(&glyph, rect(32.0, 70.0, 48.0, 48.0), gpui::blue()));
    scene.insert_primitive(mono(&glyph, rect(140.0, 4.0, 24.0, 24.0), gpui::white()));
    scene.insert_primitive(mono(
        &svg,
        rect(170.0, 40.0, 64.0, 64.0),
        rgba(1.0, 0.8, 0.0, 0.6),
    ));
    scene.insert_primitive(MonochromeSprite {
        transformation: TransformationMatrix::unit()
            .translate(Point {
                x: ScaledPixels(200.0),
                y: ScaledPixels(150.0),
            })
            .rotate(gpui::radians(0.5))
            .translate(Point {
                x: ScaledPixels(-200.0),
                y: ScaledPixels(-150.0),
            }),
        ..mono(
            &glyph,
            rect(188.0, 138.0, 24.0, 24.0),
            rgba(0.4, 1.0, 0.8, 1.0),
        )
    });
    finished(scene)
}

/// Subpixel sprites (dual-source blending): white, coloured, black and translucent, over a
/// light and a dark backdrop, at their own size and magnified.
fn subpixel_sprites(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let subpixel = tile(
        atlas,
        glyph_key(2, true, false),
        24,
        24,
        subpixel_coverage(24),
    )?;
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(0.0, 0.0, 128.0, HEIGHT as f32),
        rgba(0.1, 0.1, 0.15, 1.0),
    ));
    scene.insert_primitive(quad(
        rect(128.0, 0.0, 128.0, HEIGHT as f32),
        rgba(0.85, 0.85, 0.8, 1.0),
    ));
    let sprite = |bounds: Bounds<ScaledPixels>, color: Hsla| SubpixelSprite {
        order: 0,
        pad: 0,
        tile: subpixel,
        bounds,
        content_mask: whole(),
        color,
        transformation: TransformationMatrix::unit(),
    };
    scene.insert_primitive(sprite(rect(4.0, 8.0, 24.0, 24.0), gpui::white()));
    scene.insert_primitive(sprite(
        rect(32.0, 8.0, 24.0, 24.0),
        rgba(1.0, 0.9, 0.3, 1.0),
    ));
    scene.insert_primitive(sprite(
        rect(60.0, 8.0, 48.0, 48.0),
        rgba(0.3, 0.8, 1.0, 1.0),
    ));
    scene.insert_primitive(sprite(rect(140.0, 8.0, 24.0, 24.0), gpui::black()));
    scene.insert_primitive(sprite(
        rect(170.0, 8.0, 24.0, 24.0),
        rgba(0.0, 0.0, 0.6, 0.7),
    ));
    scene.insert_primitive(sprite(
        rect(200.0, 8.0, 48.0, 48.0),
        rgba(0.7, 0.1, 0.1, 1.0),
    ));
    scene.insert_primitive(sprite(
        rect(100.5, 100.5, 56.0, 56.0),
        rgba(0.2, 0.9, 0.3, 1.0),
    ));
    finished(scene)
}

/// Polychrome sprites: an image and an emoji at their own size and magnified, with corner
/// radii, opacity and grayscale.
fn polychrome_sprites(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let image = image_tile(atlas)?;
    let emoji = tile(
        atlas,
        glyph_key(3, false, true),
        24,
        24,
        polychrome_image(24),
    )?;
    let mut scene = Scene::default();
    scene.insert_primitive(quad(
        rect(128.0, 0.0, 128.0, HEIGHT as f32),
        rgba(0.5, 0.5, 0.55, 1.0),
    ));
    scene.insert_primitive(poly(&image, rect(4.0, 4.0, 32.0, 32.0)));
    scene.insert_primitive(poly(&image, rect(40.0, 4.0, 80.0, 80.0)));
    scene.insert_primitive(PolychromeSprite {
        corner_radii: radii(10.0),
        ..poly(&image, rect(136.0, 40.0, 48.0, 48.0))
    });
    scene.insert_primitive(PolychromeSprite {
        grayscale: true.into(),
        opacity: 0.6,
        ..poly(&image, rect(190.0, 40.0, 32.0, 32.0))
    });
    scene.insert_primitive(poly(&emoji, rect(10.0, 120.0, 24.0, 24.0)));
    scene.insert_primitive(PolychromeSprite {
        opacity: 0.5,
        ..poly(&emoji, rect(190.5, 120.5, 36.0, 36.0))
    });
    scene.insert_primitive(PolychromeSprite {
        corner_radii: radii(18.0),
        ..poly(&emoji, rect(60.0, 110.0, 72.0, 72.0))
    });
    finished(scene)
}

/// Overlapping primitives of every kind, each clipped to a content mask that cuts through
/// it, so the batches interleave and the depth and masks change between them.
fn overlap_and_clipping(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    let svg = svg_disc(atlas)?;
    let image = image_tile(atlas)?;
    let subpixel = tile(
        atlas,
        glyph_key(2, true, false),
        24,
        24,
        subpixel_coverage(24),
    )?;

    let mut scene = Scene::default();
    scene.insert_primitive(Quad {
        content_mask: mask(20.0, 10.0, 100.0, 140.0),
        corner_radii: radii(16.0),
        ..quad(rect(0.0, 0.0, 140.0, 120.0), rgba(0.8, 0.1, 0.1, 1.0))
    });
    scene.insert_primitive(Quad {
        content_mask: mask(60.5, 20.5, 120.0, 130.0),
        border_color: gpui::black(),
        border_widths: widths(4.0),
        ..quad(rect(40.0, 30.0, 140.0, 130.0), rgba(0.1, 0.3, 0.9, 0.6))
    });
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(6.0),
        bounds: rect(130.0, 10.0, 100.0, 80.0),
        corner_radii: radii(6.0),
        content_mask: mask(150.0, 0.0, 106.0, 70.0),
        color: rgba(0.0, 0.0, 0.0, 0.8),
        shape_bounds: rect(148.0, 28.0, 64.0, 44.0),
        shape_corner_radii: radii(6.0),
        inset: false.into(),
        pad: 0,
    });
    let mut triangle = PathBuilder::fill();
    let point = |x: f32, y: f32| gpui::point(gpui::px(x), gpui::px(y));
    triangle.move_to(point(90.0, 180.0));
    triangle.line_to(point(170.0, 0.0));
    triangle.line_to(point(250.0, 180.0));
    triangle.close();
    scene.insert_primitive(PaintedPath::new(
        triangle.build()?,
        1.0,
        pixels_mask(100.0, 40.0, 130.0, 100.0),
        rgba(0.2, 0.9, 0.3, 0.7).into(),
    ));
    scene.insert_primitive(MonochromeSprite {
        content_mask: mask(80.0, 50.0, 40.0, 100.0),
        ..mono(&svg, rect(70.0, 40.0, 64.0, 64.0), rgba(1.0, 1.0, 0.0, 0.9))
    });
    scene.insert_primitive(PolychromeSprite {
        content_mask: mask(190.0, 50.0, 60.0, 60.0),
        corner_radii: radii(8.0),
        ..poly(&image, rect(180.0, 60.0, 64.0, 64.0))
    });
    scene.insert_primitive(SubpixelSprite {
        order: 0,
        pad: 0,
        tile: subpixel,
        bounds: rect(30.0, 90.0, 48.0, 48.0),
        content_mask: mask(40.0, 80.0, 60.0, 40.0),
        color: gpui::white(),
        transformation: TransformationMatrix::unit(),
    });
    scene.insert_primitive(Underline {
        order: 0,
        pad: 0,
        bounds: rect(0.0, 150.0, 256.0, 8.0),
        content_mask: mask(30.0, 0.0, 180.0, 192.0),
        color: gpui::black(),
        thickness: ScaledPixels(2.0),
        wavy: true.into(),
    });
    // Drawn last but under nothing: an opaque quad over the earlier ones, then a sprite
    // over it.
    scene.insert_primitive(quad(
        rect(10.0, 160.0, 80.0, 28.0),
        rgba(0.0, 0.5, 0.5, 1.0),
    ));
    scene.insert_primitive(mono(&svg, rect(30.0, 158.0, 32.0, 32.0), gpui::white()));
    finished(scene)
}

/// Twenty thousand glyph-like monochrome sprites in 100 layers over a grid of 200 cells,
/// each layer's sprites over a one-pixel opaque quad of the layer before, so the scene
/// has 100 sprite batches (more than the descriptor heap starts with) and more instance
/// data than the upload area starts with.
fn many_glyphs(atlas: &Arc<dyn PlatformAtlas>) -> anyhow::Result<Scene> {
    const LAYERS: u32 = 100;
    const COLUMNS: u32 = 20;
    const ROWS: u32 = 10;
    let glyphs = (0..4)
        .map(|phase| {
            tile(
                atlas,
                glyph_key(10 + phase, false, false),
                8,
                12,
                stroke_coverage(8, 12, phase),
            )
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let cell = |row: u32, column: u32| (8.0 + column as f32 * 12.0, 8.0 + row as f32 * 17.0);
    let mut scene = Scene::default();
    for layer in 0..LAYERS {
        let hue = layer as f32 / LAYERS as f32;
        let color = Hsla {
            h: hue,
            s: 0.8,
            l: 0.45,
            a: 1.0,
        };
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let (x, y) = cell(row, column);
                scene.insert_primitive(mono(
                    &glyphs[(layer + column) as usize % glyphs.len()],
                    rect(x, y, 8.0, 12.0),
                    color,
                ));
            }
        }
        // Inside the cell, so over this layer's sprite and under the next layer's.
        let (dx, dy) = ((layer % 8) as f32, (layer / 8 % 12) as f32);
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let (x, y) = cell(row, column);
                scene.insert_primitive(quad(
                    rect(x + dx, y + dy, 1.0, 1.0),
                    Hsla {
                        h: 1.0 - hue,
                        ..color
                    },
                ));
            }
        }
    }
    anyhow::ensure!(scene.monochrome_sprites.len() == 20_000);
    finished(scene)
}
