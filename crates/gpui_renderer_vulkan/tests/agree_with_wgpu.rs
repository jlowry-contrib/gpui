//! The Vulkan renderer draws what the wgpu renderer draws: every scene below is rendered
//! headless by both, at 256×128, and compared channel by channel.
//!
//! Up to 2/255 of difference is allowed on all but 0.5% of the pixels, which leaves room for
//! drivers rounding differently, never for a missing primitive, a wrong blend or a shifted
//! edge. On a failure the scene's two images and their difference are written to
//! `target/agree/`.
//!
//! The sprites' atlas tiles are put into each renderer's own atlas by the test, rather than
//! rasterised from a font, so the scenes depend on no installed font.
#![cfg(any(target_os = "linux", target_os = "freebsd"))]

use std::any::Any;
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::Context as _;
use ash::vk;
use gpui::{
    AtlasKey, AtlasTile, Background, BorderStyle, Bounds, ColorSpace, ContentMask, Corners,
    DevicePixels, Edges, FontId, GlyphId, Hsla, ImageId, MonochromeSprite, PaintCustom,
    PaintedPath, PathBuilder, PlatformAtlas, PlatformHeadlessRenderer, Point, PolychromeSprite,
    Quad, RenderGlyphParams, RenderImageParams, RenderSvgParams, ScaledPixels, Scene, Shadow, Size,
    SpriteAnimationId, SubpixelSprite, TransformationMatrix, Underline,
};
use gpui_renderer_vulkan::{
    VulkanCustomPaint, VulkanCustomPaintInfo, VulkanCustomPainter, VulkanCustomPrepare,
    VulkanCustomTargets, VulkanHeadlessRenderer,
};
use gpui_renderer_wgpu::{
    WgpuCustomPaint, WgpuCustomPaintInfo, WgpuCustomPainter, WgpuCustomPrepare,
    WgpuHeadlessRenderer, wgpu,
};
use image::RgbaImage;

const WIDTH: i32 = 256;
const HEIGHT: i32 = 128;
/// The largest per-channel difference that counts as the same.
const CHANNEL_TOLERANCE: u8 = 2;
/// The share of pixels allowed to differ by more than [`CHANNEL_TOLERANCE`].
const OUTLIER_SHARE: f64 = 0.005;

/// What a scene is built from: the renderer's own atlas and its custom painters.
struct Kit {
    atlas: Arc<dyn PlatformAtlas>,
    /// The painter value for `PaintCustom`, filling with [`FILL_COLOR`].
    fill: Arc<dyn Any + Send + Sync>,
}

struct SceneCase {
    name: &'static str,
    /// Whether the renderers blend with premultiplied alpha, as for a transparent window.
    premultiplied_alpha: bool,
    build: fn(&Kit) -> anyhow::Result<Scene>,
}

const SCENES: &[SceneCase] = &[
    SceneCase {
        name: "quads",
        premultiplied_alpha: false,
        build: quads,
    },
    SceneCase {
        name: "shadows",
        premultiplied_alpha: false,
        build: shadows,
    },
    SceneCase {
        name: "paths",
        premultiplied_alpha: false,
        build: paths,
    },
    SceneCase {
        name: "underlines",
        premultiplied_alpha: false,
        build: underlines,
    },
    SceneCase {
        name: "sprites",
        premultiplied_alpha: false,
        build: sprites,
    },
    SceneCase {
        name: "masked_overlaps",
        premultiplied_alpha: false,
        build: masked_overlaps,
    },
    SceneCase {
        name: "transparency_straight",
        premultiplied_alpha: false,
        build: transparency,
    },
    SceneCase {
        name: "transparency_premultiplied",
        premultiplied_alpha: true,
        build: transparency,
    },
    SceneCase {
        name: "custom_paint",
        premultiplied_alpha: false,
        build: custom_paint,
    },
];

#[test]
fn vulkan_and_wgpu_draw_the_same_scenes() -> anyhow::Result<()> {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .try_init();

    let mut vulkan = VulkanHeadlessRenderer::new()?;
    let mut vulkan_premultiplied = VulkanHeadlessRenderer::new_premultiplied_alpha()?;
    let mut wgpu = WgpuHeadlessRenderer::new()?;
    let mut wgpu_premultiplied = WgpuHeadlessRenderer::new_premultiplied_alpha()?;
    let validation_errors = [
        vulkan.validation_errors(),
        vulkan_premultiplied.validation_errors(),
    ];
    let vulkan_fill = VulkanFill::new(FILL_COLOR);
    let wgpu_fill = WgpuFill::new(FILL_COLOR);

    let size = Size {
        width: DevicePixels(WIDTH),
        height: DevicePixels(HEIGHT),
    };
    let mut failures = Vec::new();
    for case in SCENES {
        let (vulkan, wgpu): (
            &mut dyn PlatformHeadlessRenderer,
            &mut dyn PlatformHeadlessRenderer,
        ) = if case.premultiplied_alpha {
            (&mut vulkan_premultiplied, &mut wgpu_premultiplied)
        } else {
            (&mut vulkan, &mut wgpu)
        };
        let vulkan_kit = Kit {
            atlas: vulkan.sprite_atlas(),
            fill: VulkanCustomPaint::new(vulkan_fill.clone()),
        };
        let wgpu_kit = Kit {
            atlas: wgpu.sprite_atlas(),
            fill: WgpuCustomPaint::new(wgpu_fill.clone()),
        };
        let vulkan_scene = (case.build)(&vulkan_kit)?;
        let wgpu_scene = (case.build)(&wgpu_kit)?;
        let vulkan_image = vulkan
            .render_scene_to_image(&vulkan_scene, size)
            .with_context(|| format!("Vulkan, scene {}", case.name))?;
        let wgpu_image = wgpu
            .render_scene_to_image(&wgpu_scene, size)
            .with_context(|| format!("wgpu, scene {}", case.name))?;

        let comparison = compare(&vulkan_image, &wgpu_image);
        eprintln!("{:<28} {comparison}", case.name);
        // Two blank images would agree too.
        let colours: std::collections::HashSet<[u8; 4]> =
            wgpu_image.pixels().map(|pixel| pixel.0).collect();
        assert!(
            colours.len() >= 8,
            "scene {} drew almost nothing: {} colours",
            case.name,
            colours.len()
        );
        if !comparison.agrees() {
            let directory = write_failure(case.name, &vulkan_image, &wgpu_image)?;
            failures.push(format!(
                "{}: {comparison}; images in {}",
                case.name,
                directory.display()
            ));
        }
    }

    // The fill's pipeline goes while its device lives (every frame has finished), then the
    // renderers and their contexts, whose destruction validation checks too.
    vulkan_fill
        .pipeline
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    drop(vulkan);
    drop(vulkan_premultiplied);
    let errors: u64 = validation_errors
        .iter()
        .map(|errors| errors.load(Ordering::Relaxed))
        .sum();
    assert!(
        failures.is_empty(),
        "the renderers disagree:\n{}",
        failures.join("\n")
    );
    assert_eq!(errors, 0, "Vulkan validation errors");
    Ok(())
}

/// How far apart two images are.
struct Comparison {
    /// The largest difference of any channel of any pixel.
    max: u8,
    /// The 99.5th percentile of each pixel's largest channel difference.
    p995: u8,
    /// The pixels with a channel more than [`CHANNEL_TOLERANCE`] apart.
    outliers: usize,
    pixels: usize,
}

impl Comparison {
    fn allowed_outliers(&self) -> usize {
        (self.pixels as f64 * OUTLIER_SHARE).floor() as usize
    }

    fn agrees(&self) -> bool {
        self.outliers <= self.allowed_outliers()
    }
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max {}, 99.5th percentile {}, {} of {} pixels over {} (at most {} allowed)",
            self.max,
            self.p995,
            self.outliers,
            self.pixels,
            CHANNEL_TOLERANCE,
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
        p995: differences[((pixels as f64 * 0.995) as usize).min(pixels - 1)],
        outliers: differences
            .iter()
            .filter(|&&difference| difference > CHANNEL_TOLERANCE)
            .count(),
        pixels,
    }
}

/// Writes the two images and their difference, amplified, to `target/agree/<scene>/`.
fn write_failure(name: &str, vulkan: &RgbaImage, wgpu: &RgbaImage) -> anyhow::Result<PathBuf> {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .parent()
        .context("the target directory")?
        .join("agree")
        .join(name);
    std::fs::create_dir_all(&directory)?;
    vulkan.save(directory.join("vulkan.png"))?;
    wgpu.save(directory.join("wgpu.png"))?;
    let diff = RgbaImage::from_fn(vulkan.width(), vulkan.height(), |x, y| {
        let (a, b) = (vulkan.get_pixel(x, y), wgpu.get_pixel(x, y));
        let channel = |i: usize| (a.0[i].abs_diff(b.0[i]) as u32 * 16).min(255) as u8;
        image::Rgba([channel(0), channel(1), channel(2), 255])
    });
    diff.save(directory.join("diff.png"))?;
    Ok(directory)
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

// The scenes.

/// Every quad style: solid, bordered (solid and dashed, even and uneven widths), rounded,
/// gradients in both colour spaces, the slash pattern and the checkerboard, on and off the
/// pixel grid.
fn quads(_kit: &Kit) -> anyhow::Result<Scene> {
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
        border_color: gpui::white(),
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
        gpui::pattern_slash(rgba(0.8, 0.8, 0.2, 1.0), 2.0, 4.0),
    ));
    scene.insert_primitive(quad(
        rect(136.0, 80.0, 56.0, 44.0),
        gpui::checkerboard(rgba(0.6, 0.6, 0.6, 1.0), 8.0),
    ));
    scene.insert_primitive(Quad {
        border_color: gpui::white(),
        border_widths: widths(1.5),
        corner_radii: radii(22.0),
        ..quad(rect(198.3, 80.6, 44.0, 44.0), rgba(0.9, 0.2, 0.5, 1.0))
    });
    finished(scene)
}

/// Drop shadows, sharp and rounded, small and large blurs, and an inset shadow.
fn shadows(_kit: &Kit) -> anyhow::Result<Scene> {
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
    let element = rect(40.0, 72.0, 176.0, 44.0);
    scene.insert_primitive(quad(element, rgba(0.95, 0.95, 1.0, 1.0)));
    let hole = rect(46.0, 78.0, 164.0, 32.0);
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
fn paths(_kit: &Kit) -> anyhow::Result<Scene> {
    let px = gpui::px;
    let point = |x: f32, y: f32| gpui::point(px(x), px(y));
    let mask = pixels_mask(0.0, 0.0, WIDTH as f32, HEIGHT as f32);
    let mut scene = Scene::default();

    let mut triangle = PathBuilder::fill();
    triangle.move_to(point(10.0, 110.0));
    triangle.line_to(point(50.0, 10.0));
    triangle.line_to(point(90.0, 110.0));
    triangle.close();
    scene.insert_primitive(PaintedPath::new(
        triangle.build()?,
        1.0,
        mask,
        rgba(0.9, 0.3, 0.1, 1.0).into(),
    ));

    let mut star = PathBuilder::fill();
    let (cx, cy) = (140.0_f32, 60.0_f32);
    for i in 0..10 {
        let angle = std::f32::consts::PI * i as f32 / 5.0 - std::f32::consts::FRAC_PI_2;
        let radius = if i % 2 == 0 { 50.0 } else { 20.0 };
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
        mask,
        rgba(0.2, 0.4, 1.0, 0.75).into(),
    ));

    let mut curve = PathBuilder::fill();
    curve.move_to(point(196.0, 110.0));
    curve.curve_to(point(250.0, 110.0), point(223.0, -20.0));
    curve.close();
    scene.insert_primitive(PaintedPath::new(
        curve.build()?,
        1.0,
        mask,
        gpui::linear_gradient(
            180.0,
            gpui::linear_color_stop(rgba(1.0, 1.0, 0.0, 1.0), 0.0),
            gpui::linear_color_stop(rgba(0.0, 0.8, 0.4, 1.0), 1.0),
        ),
    ));

    let mut stroke = PathBuilder::stroke(px(3.0));
    stroke.move_to(point(4.0, 64.0));
    stroke.curve_to(point(252.0, 64.0), point(128.0, 140.0));
    scene.insert_primitive(PaintedPath::new(
        stroke.build()?,
        1.0,
        mask,
        rgba(1.0, 1.0, 1.0, 0.9).into(),
    ));
    finished(scene)
}

/// Straight and wavy underlines, thin and thick, on and off the pixel grid.
fn underlines(_kit: &Kit) -> anyhow::Result<Scene> {
    let mut scene = Scene::default();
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
        rect(8.0, 20.5, 240.0, 3.0),
        3.0,
        false,
        rgba(1.0, 0.5, 0.0, 1.0),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 36.0, 240.0, 6.0),
        1.0,
        true,
        gpui::red(),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 56.0, 240.0, 10.0),
        2.0,
        true,
        rgba(0.3, 0.8, 1.0, 1.0),
    ));
    scene.insert_primitive(underline(
        rect(8.3, 80.7, 240.0, 14.0),
        3.0,
        true,
        rgba(0.4, 1.0, 0.4, 0.7),
    ));
    scene.insert_primitive(underline(
        rect(8.0, 110.0, 240.0, 2.0),
        2.0,
        false,
        rgba(1.0, 1.0, 1.0, 0.5),
    ));
    finished(scene)
}

fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

/// Inserts a `width`×`height` tile made by `bytes` into `atlas`.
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
fn stroke_coverage(size: u32) -> Vec<u8> {
    (0..size * size)
        .map(|i| {
            let (x, y) = (i % size, i / size);
            match (x + y) % 6 {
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

/// Monochrome, polychrome (images and an emoji) and subpixel sprites, at their own size and
/// magnified, with corner radii, opacity, grayscale and a rotation.
fn sprites(kit: &Kit) -> anyhow::Result<Scene> {
    let svg = tile(
        &kit.atlas,
        AtlasKey::Svg(RenderSvgParams {
            path: "disc.svg".into(),
            size: device_size(32, 32),
        }),
        32,
        32,
        disc_coverage(32),
    )?;
    let glyph = tile(
        &kit.atlas,
        glyph_key(1, false, false),
        24,
        24,
        stroke_coverage(24),
    )?;
    let subpixel = tile(
        &kit.atlas,
        glyph_key(2, true, false),
        24,
        24,
        subpixel_coverage(24),
    )?;
    let emoji = tile(
        &kit.atlas,
        glyph_key(3, false, true),
        24,
        24,
        polychrome_image(24),
    )?;
    let image = tile(
        &kit.atlas,
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        }),
        32,
        32,
        polychrome_image(32),
    )?;

    let mut scene = Scene::default();
    // A grey backdrop under the right half, so blending shows over a colour too.
    scene.insert_primitive(quad(
        rect(128.0, 0.0, 128.0, HEIGHT as f32),
        rgba(0.5, 0.5, 0.55, 1.0),
    ));
    let mono = |tile: &AtlasTile, bounds: Bounds<ScaledPixels>, color: Hsla| MonochromeSprite {
        order: 0,
        animation: SpriteAnimationId::NONE,
        tile: *tile,
        bounds,
        content_mask: whole(),
        color,
        transformation: TransformationMatrix::unit(),
    };
    scene.insert_primitive(mono(&svg, rect(4.0, 4.0, 32.0, 32.0), gpui::red()));
    scene.insert_primitive(mono(
        &svg,
        rect(40.0, 4.0, 56.0, 56.0),
        rgba(0.2, 1.0, 0.4, 0.8),
    ));
    scene.insert_primitive(mono(&glyph, rect(4.0, 40.0, 24.0, 24.0), gpui::white()));
    scene.insert_primitive(mono(
        &glyph,
        rect(140.0, 4.0, 24.0, 24.0),
        rgba(0.1, 0.1, 0.1, 1.0),
    ));
    scene.insert_primitive(MonochromeSprite {
        transformation: TransformationMatrix::unit()
            .translate(Point {
                x: ScaledPixels(116.0),
                y: ScaledPixels(16.0),
            })
            .rotate(gpui::radians(0.5))
            .translate(Point {
                x: ScaledPixels(-116.0),
                y: ScaledPixels(-16.0),
            }),
        ..mono(
            &glyph,
            rect(104.0, 4.0, 24.0, 24.0),
            rgba(1.0, 0.8, 0.0, 1.0),
        )
    });

    let subpixel_sprite = |bounds: Bounds<ScaledPixels>, color: Hsla| SubpixelSprite {
        order: 0,
        pad: 0,
        tile: subpixel,
        bounds,
        content_mask: whole(),
        color,
        transformation: TransformationMatrix::unit(),
    };
    scene.insert_primitive(subpixel_sprite(rect(4.0, 68.0, 24.0, 24.0), gpui::white()));
    scene.insert_primitive(subpixel_sprite(
        rect(32.0, 68.0, 24.0, 24.0),
        rgba(1.0, 0.9, 0.3, 1.0),
    ));
    scene.insert_primitive(subpixel_sprite(rect(170.0, 4.0, 24.0, 24.0), gpui::black()));
    scene.insert_primitive(subpixel_sprite(
        rect(200.0, 4.0, 24.0, 24.0),
        rgba(0.0, 0.0, 0.6, 0.7),
    ));

    let poly = |tile: &AtlasTile, bounds: Bounds<ScaledPixels>| PolychromeSprite {
        order: 0,
        pad: 0,
        tile: *tile,
        grayscale: false.into(),
        opacity: 1.0,
        bounds,
        content_mask: whole(),
        corner_radii: Corners::default(),
    };
    scene.insert_primitive(poly(&image, rect(64.0, 68.0, 32.0, 32.0)));
    scene.insert_primitive(PolychromeSprite {
        corner_radii: radii(10.0),
        ..poly(&image, rect(136.0, 40.0, 48.0, 48.0))
    });
    scene.insert_primitive(PolychromeSprite {
        grayscale: true.into(),
        opacity: 0.6,
        ..poly(&image, rect(190.0, 40.0, 32.0, 32.0))
    });
    scene.insert_primitive(poly(&emoji, rect(100.0, 96.0, 24.0, 24.0)));
    scene.insert_primitive(PolychromeSprite {
        opacity: 0.5,
        ..poly(&emoji, rect(190.5, 90.5, 36.0, 36.0))
    });
    finished(scene)
}

/// Overlapping primitives of every kind, each clipped to a content mask that cuts through
/// it, so the batches interleave and the scissors and masks change between them.
fn masked_overlaps(kit: &Kit) -> anyhow::Result<Scene> {
    let svg = tile(
        &kit.atlas,
        AtlasKey::Svg(RenderSvgParams {
            path: "disc.svg".into(),
            size: device_size(32, 32),
        }),
        32,
        32,
        disc_coverage(32),
    )?;
    let image = tile(
        &kit.atlas,
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        }),
        32,
        32,
        polychrome_image(32),
    )?;
    let mask = |x: f32, y: f32, width: f32, height: f32| ContentMask {
        bounds: rect(x, y, width, height),
    };

    let mut scene = Scene::default();
    scene.insert_primitive(Quad {
        content_mask: mask(20.0, 10.0, 100.0, 100.0),
        corner_radii: radii(16.0),
        ..quad(rect(0.0, 0.0, 140.0, 80.0), rgba(0.8, 0.1, 0.1, 1.0))
    });
    scene.insert_primitive(Quad {
        content_mask: mask(60.5, 20.5, 120.0, 90.0),
        border_color: gpui::white(),
        border_widths: widths(4.0),
        ..quad(rect(40.0, 30.0, 140.0, 90.0), rgba(0.1, 0.3, 0.9, 0.6))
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
    triangle.move_to(point(90.0, 120.0));
    triangle.line_to(point(170.0, 0.0));
    triangle.line_to(point(250.0, 120.0));
    triangle.close();
    scene.insert_primitive(PaintedPath::new(
        triangle.build()?,
        1.0,
        pixels_mask(100.0, 40.0, 130.0, 60.0),
        rgba(0.2, 0.9, 0.3, 0.7).into(),
    ));
    scene.insert_primitive(MonochromeSprite {
        order: 0,
        animation: SpriteAnimationId::NONE,
        tile: svg,
        bounds: rect(70.0, 40.0, 64.0, 64.0),
        content_mask: mask(80.0, 50.0, 40.0, 70.0),
        color: rgba(1.0, 1.0, 0.0, 0.9),
        transformation: TransformationMatrix::unit(),
    });
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        tile: image,
        grayscale: false.into(),
        opacity: 1.0,
        bounds: rect(180.0, 60.0, 64.0, 64.0),
        content_mask: mask(190.0, 50.0, 60.0, 40.0),
        corner_radii: radii(8.0),
    });
    scene.insert_primitive(Underline {
        order: 0,
        pad: 0,
        bounds: rect(0.0, 100.0, 256.0, 8.0),
        content_mask: mask(30.0, 0.0, 180.0, 128.0),
        color: gpui::white(),
        thickness: ScaledPixels(2.0),
        wavy: true.into(),
    });
    finished(scene)
}

/// Translucent primitives over each other and over the clear colour: rendered with straight
/// alpha and again with premultiplied alpha, as a transparent window's.
fn transparency(kit: &Kit) -> anyhow::Result<Scene> {
    let image = tile(
        &kit.atlas,
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        }),
        32,
        32,
        polychrome_image(32),
    )?;
    let mut scene = Scene::default();
    scene.insert_primitive(quad(rect(0.0, 0.0, 128.0, 128.0), rgba(0.9, 0.9, 0.9, 1.0)));
    scene.insert_primitive(quad(
        rect(16.0, 16.0, 100.0, 60.0),
        rgba(1.0, 0.0, 0.0, 0.5),
    ));
    scene.insert_primitive(Quad {
        corner_radii: radii(20.0),
        ..quad(rect(60.0, 40.0, 140.0, 70.0), rgba(0.0, 0.3, 1.0, 0.35))
    });
    scene.insert_primitive(quad(
        rect(150.0, 8.0, 100.0, 40.0),
        gpui::linear_gradient(
            90.0,
            gpui::linear_color_stop(rgba(0.0, 1.0, 0.0, 1.0), 0.0),
            gpui::linear_color_stop(rgba(0.0, 1.0, 0.0, 0.0), 1.0),
        ),
    ));
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(4.0),
        bounds: rect(140.0, 54.0, 76.0, 60.0),
        corner_radii: radii(4.0),
        content_mask: whole(),
        color: rgba(0.5, 0.0, 0.5, 0.5),
        shape_bounds: rect(152.0, 66.0, 52.0, 36.0),
        shape_corner_radii: radii(4.0),
        inset: false.into(),
        pad: 0,
    });
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        tile: image,
        grayscale: false.into(),
        opacity: 0.7,
        bounds: rect(210.0, 70.0, 40.0, 40.0),
        content_mask: whole(),
        corner_radii: Corners::default(),
    });
    let mut path = PathBuilder::fill();
    let point = |x: f32, y: f32| gpui::point(gpui::px(x), gpui::px(y));
    path.move_to(point(10.0, 120.0));
    path.line_to(point(90.0, 80.0));
    path.line_to(point(170.0, 120.0));
    path.close();
    scene.insert_primitive(PaintedPath::new(
        path.build()?,
        1.0,
        pixels_mask(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
        rgba(1.0, 1.0, 0.0, 0.4).into(),
    ));
    finished(scene)
}

/// A custom paint between two quads: under the second, over the first, clipped by its
/// content mask, and placed off the pixel grid.
fn custom_paint(kit: &Kit) -> anyhow::Result<Scene> {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(rect(0.0, 0.0, 96.0, 128.0), gpui::red()));
    scene.insert_primitive(PaintCustom {
        order: 0,
        bounds: rect(32.0, 16.0, 160.0, 96.0),
        content_mask: ContentMask {
            bounds: rect(40.0, 0.0, 200.0, 104.0),
        },
        painter: kit.fill.clone(),
    });
    scene.insert_primitive(PaintCustom {
        order: 0,
        bounds: rect(200.4, 10.6, 40.3, 30.2),
        content_mask: whole(),
        painter: kit.fill.clone(),
    });
    scene.insert_primitive(Quad {
        corner_radii: radii(8.0),
        ..quad(rect(150.0, 40.0, 96.0, 80.0), rgba(0.0, 0.0, 1.0, 0.8))
    });
    finished(scene)
}

// The `Fill` painters: one opaque colour over the whole target, which the scissor keeps to
// the primitive's visible bounds.

const FILL_COLOR: [f32; 4] = [0.2, 0.75, 0.3, 1.0];

fn fill_wgsl(color: [f32; 4]) -> String {
    let [r, g, b, a] = color;
    format!(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
            return vec4<f32>(f32(i & 1u) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0, 0.0, 1.0);
        }}
        @fragment fn fs() -> @location(0) vec4<f32> {{
            return vec4<f32>({r:?}, {g:?}, {b:?}, {a:?});
        }}"
    )
}

/// As the wgpu crate's own custom-paint tests' `Fill`.
struct WgpuFill {
    color: [f32; 4],
    pipeline: Mutex<Option<wgpu::RenderPipeline>>,
}

impl WgpuFill {
    fn new(color: [f32; 4]) -> Arc<Self> {
        Arc::new(Self {
            color,
            pipeline: Mutex::new(None),
        })
    }
}

impl WgpuCustomPainter for WgpuFill {
    fn prepare(&self, cx: &mut WgpuCustomPrepare<'_>) {
        let mut pipeline = self.pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        if pipeline.is_some() {
            return;
        }
        let module = cx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("fill"),
                source: wgpu::ShaderSource::Wgsl(fill_wgsl(self.color).into()),
            });
        *pipeline = Some(
            cx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("fill"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(cx.targets.color_format.into())],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: Some(cx.targets.depth_stencil_state()),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                }),
        );
    }

    fn paint(&self, pass: &mut wgpu::RenderPass<'_>, _info: &WgpuCustomPaintInfo) {
        let pipeline = self.pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = pipeline.as_ref() {
            pass.set_pipeline(pipeline);
            pass.draw(0..4, 0..1);
        }
    }
}

/// The same painter in Vulkan: the same WGSL, translated to SPIR-V by naga as the
/// renderer's own shaders are.
struct VulkanFill {
    color: [f32; 4],
    pipeline: Mutex<Option<VulkanFillPipeline>>,
}

struct VulkanFillPipeline {
    device: ash::Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Drop for VulkanFillPipeline {
    fn drop(&mut self) {
        // SAFETY: the renderer keeps the painter until the frames that drew it are done, so
        // no frame in flight uses the pipeline.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

impl VulkanFill {
    fn new(color: [f32; 4]) -> Arc<Self> {
        Arc::new(Self {
            color,
            pipeline: Mutex::new(None),
        })
    }
}

fn spirv(source: &str, stage: naga::ShaderStage, entry_point: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source).expect("the fill shader parses");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("the fill shader validates");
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
        .expect("the fill shader translates")
}

fn create_fill_pipeline(
    device: &ash::Device,
    targets: &VulkanCustomTargets,
    color: [f32; 4],
) -> VulkanFillPipeline {
    let source = fill_wgsl(color);
    let vertex = spirv(&source, naga::ShaderStage::Vertex, "vs");
    let fragment = spirv(&source, naga::ShaderStage::Fragment, "fs");
    // SAFETY: valid create infos on the renderer's live device; the modules go once the
    // pipeline exists, the layout and pipeline with `VulkanFillPipeline`.
    unsafe {
        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .expect("a pipeline layout");
        let vertex = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vertex), None)
            .expect("the vertex module");
        let fragment = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fragment), None)
            .expect("the fragment module");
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
        let pipelines = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, error)| error)
            .expect("the fill pipeline");
        device.destroy_shader_module(vertex, None);
        device.destroy_shader_module(fragment, None);
        VulkanFillPipeline {
            device: device.clone(),
            layout,
            pipeline: pipelines[0],
        }
    }
}

impl VulkanCustomPainter for VulkanFill {
    fn prepare(&self, cx: &mut VulkanCustomPrepare<'_>) {
        let mut pipeline = self.pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        // One renderer draws it, so the pipeline is made once, on its device.
        if pipeline.is_some() {
            return;
        }
        *pipeline = Some(create_fill_pipeline(cx.device, &cx.targets, self.color));
    }

    fn paint(&self, command_buffer: vk::CommandBuffer, _info: &VulkanCustomPaintInfo) {
        let pipeline = self.pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = pipeline.as_ref() {
            // SAFETY: `command_buffer` is recording inside the renderer's pass, whose formats
            // the pipeline was made for.
            unsafe {
                pipeline.device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline.pipeline,
                );
                pipeline.device.cmd_draw(command_buffer, 4, 1, 0, 0);
            }
        }
    }
}
