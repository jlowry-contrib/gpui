//! `VulkanHeadlessRenderer`: renders a `Scene` into an offscreen image and reads it back,
//! for tests and benchmarks, as `gpui_renderer_wgpu`'s `WgpuHeadlessRenderer` does.

use anyhow::{Context as _, Result, ensure};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpui::{DevicePixels, Scene, Size};
use std::rc::Rc;
use std::sync::Arc;

use crate::vulkan_atlas::VulkanAtlas;
use crate::vulkan_renderer::{DrawCore, GpuBuffer, GpuImage, RenderTarget};
use crate::{GpuContext, VulkanContext};

/// The headless target is cleared to opaque black, as the wgpu renderer's.
const CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Renders scenes into an image of its own, which `render_scene_to_image` reads back.
pub struct VulkanHeadlessRenderer {
    // Dropped in this order, after `Drop::drop` has waited for the frames: the target, the
    // core, then the context the others were made on.
    render_target: Option<HeadlessRenderTarget>,
    core: DrawCore,
    #[cfg_attr(
        not(any(test, feature = "test-support")),
        expect(
            dead_code,
            reason = "held, not read: it keeps the shared context alive until the core is gone"
        )
    )]
    gpu_context: GpuContext,
}

// From gpui_renderer_wgpu::wgpu_renderer::HeadlessRenderTarget
struct HeadlessRenderTarget {
    image: GpuImage,
}

impl HeadlessRenderTarget {
    #[cfg(test)]
    fn image(&self) -> vk::Image {
        self.image.image
    }

    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.image.extent.width as i32),
            height: DevicePixels(self.image.extent.height as i32),
        }
    }
}

impl VulkanHeadlessRenderer {
    /// A renderer on a context of its own, on the best device (`VulkanContext::new`).
    pub fn new() -> Result<Self> {
        Self::with_context(Rc::new(std::cell::RefCell::new(None)))
    }

    /// A renderer on a context of its own that blends with premultiplied alpha, as a
    /// transparent window's does where the compositor takes premultiplied alpha.
    pub fn new_premultiplied_alpha() -> Result<Self> {
        Self::with_alpha(Rc::new(std::cell::RefCell::new(None)), true)
    }

    /// A renderer sharing `gpu_context`'s device, as a client's windows do; when it holds
    /// no context yet, one is opened and put in it.
    pub fn with_context(gpu_context: GpuContext) -> Result<Self> {
        Self::with_alpha(gpu_context, false)
    }

    fn with_alpha(gpu_context: GpuContext, premultiplied_alpha: bool) -> Result<Self> {
        let core = {
            let mut slot = gpu_context.borrow_mut();
            let context = match &mut *slot {
                Some(context) => context,
                empty @ None => empty.insert(VulkanContext::new(None, false)?),
            };
            let format = headless_target_format(context)?;
            let atlas = Arc::new(VulkanAtlas::new(context)?);
            DrawCore::new(context, atlas, format, premultiplied_alpha, CLEAR_COLOR)?
        };
        Ok(Self {
            render_target: None,
            core,
            gpu_context,
        })
    }

    // From gpui_renderer_wgpu::wgpu_renderer::WgpuHeadlessRenderer::ensure_render_target
    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> Result<()> {
        ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        let max = self.core.max_texture_size();
        ensure!(
            size.width.0 as u32 <= max && size.height.0 as u32 <= max,
            "headless render target size {size:?} exceeds maximum texture dimension {max}"
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }
        let image = GpuImage::new(
            self.core.device(),
            self.core.allocator(),
            self.core_format(),
            vk::Extent2D {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
            },
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
            "gpui headless target",
        )?;
        // The old target may be in a frame still in flight.
        self.core.wait_idle()?;
        self.render_target = Some(HeadlessRenderTarget { image });
        Ok(())
    }

    fn core_format(&self) -> vk::Format {
        self.core.color_format()
    }

    /// The render target, as the core draws into it, left ready for a copy out.
    fn target(&self) -> Result<RenderTarget> {
        let target = self
            .render_target
            .as_ref()
            .context("the headless render target was not created")?;
        Ok(RenderTarget {
            image: target.image.image,
            view: target.image.view,
            format: target.image.format,
            extent: target.image.extent,
            layout_after: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        })
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        self.ensure_render_target(size)?;
        let target = self.target()?;
        self.core.draw(scene, target)
    }

    /// Renders each scene in a frame of its own, which also copies the target into a
    /// readback buffer of its own, and waits only once every frame is submitted. Each
    /// image's dimensions come from the target itself, so the copy can never disagree
    /// with what was rendered.
    pub(crate) fn render_frames_to_images(
        &mut self,
        scenes: &[&Scene],
        size: Size<DevicePixels>,
    ) -> Result<Vec<image::RgbaImage>> {
        self.ensure_render_target(size)?;
        let target = self.target()?;
        let byte_size = u64::from(target.extent.width) * u64::from(target.extent.height) * 4;
        let mut readbacks = Vec::with_capacity(scenes.len());
        let rendered = (|| {
            for scene in scenes {
                let readback = GpuBuffer::with_location(
                    self.core.device(),
                    self.core.allocator(),
                    byte_size,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    MemoryLocation::GpuToCpu,
                    "gpui headless readback",
                )?;
                let buffer = readback.buffer;
                readbacks.push(readback);
                self.core
                    .draw_then(scene, target, &[], &[], |device, cmd| {
                        record_copy_out(device, cmd, &target, buffer);
                    })?;
            }
            anyhow::Ok(())
        })();
        // The readback buffers may go only once the frames that copy into them are done.
        let waited = self.core.wait_idle();
        rendered?;
        waited?;
        readbacks
            .iter()
            .map(|readback| {
                let mut pixels = readback
                    .mapped()
                    .context("the readback buffer isn't mapped")?
                    .to_vec();
                if target.format == vk::Format::B8G8R8A8_UNORM {
                    for pixel in pixels.chunks_exact_mut(4) {
                        pixel.swap(0, 2);
                    }
                }
                image::RgbaImage::from_raw(target.extent.width, target.extent.height, pixels)
                    .context("Failed to create image from headless pixel data")
            })
            .collect()
    }

    /// The drawing core, for tests.
    #[cfg(test)]
    pub(crate) fn core(&self) -> &DrawCore {
        &self.core
    }

    /// Whether subpixel sprites are drawn with dual-source blending, for tests.
    #[cfg(test)]
    pub(crate) fn supports_dual_source_blending(&self) -> bool {
        self.core.supports_dual_source_blending()
    }

    /// The count of validation errors its context reports, for tests: errors met while the
    /// context is destroyed are counted too, so it can be read after the renderer is gone.
    /// Validation is on only with `GPUI_VULKAN_VALIDATION=1` in debug builds.
    #[cfg(any(test, feature = "test-support"))]
    pub fn validation_errors(&self) -> Arc<std::sync::atomic::AtomicU64> {
        self.gpu_context
            .borrow()
            .as_ref()
            .expect("the renderer's context")
            .validation_errors()
    }

    /// Copies `size` bytes of `buffer` back to the host, once every frame has run.
    #[cfg(test)]
    pub(crate) fn read_buffer(&mut self, buffer: vk::Buffer, size: u64) -> Result<Vec<u8>> {
        let readback = GpuBuffer::with_location(
            self.core.device(),
            self.core.allocator(),
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
            "gpui headless readback",
        )?;
        let readback_buffer = readback.buffer;
        self.core.submit_and_wait(|device, cmd| {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            };
            // SAFETY: both buffers are live and hold `size` bytes; the barriers order the
            // copy after every earlier write and make it visible to the host.
            unsafe {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
                device.cmd_copy_buffer(cmd, buffer, readback_buffer, &[region]);
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&to_host()),
                );
            }
        })?;
        Ok(readback
            .mapped()
            .context("the readback buffer isn't mapped")?
            .to_vec())
    }

    /// Recovers as from a lost device, for tests: a new context (with a new
    /// `device_generation`), the atlas moved to it, and a new core. Everything made on the
    /// old device goes before the old context.
    #[cfg(test)]
    pub(crate) fn simulate_device_loss(&mut self) -> Result<()> {
        self.core.wait_idle()?;
        self.render_target = None;
        let context = VulkanContext::new(None, false)?;
        let format = headless_target_format(&context)?;
        let atlas = Arc::clone(self.core.atlas());
        let core = DrawCore::new(&context, Arc::clone(&atlas), format, false, CLEAR_COLOR)?;
        // The old core first, on the old device: it waits for its frames, destroys its
        // objects and the atlas's images, and lets go of the painters it kept.
        drop(std::mem::replace(&mut self.core, core));
        atlas.handle_device_lost(&context);
        // Then the old context. A painter still holding the old allocator, until it sees
        // the new generation, makes the context leak its device, which is sound.
        let old = self.gpu_context.borrow_mut().replace(context);
        drop(old);
        Ok(())
    }
}

/// Makes a copy's writes visible to the host.
fn to_host() -> [vk::MemoryBarrier2<'static>; 1] {
    [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)]
}

/// Records a copy of the whole target, in `TRANSFER_SRC_OPTIMAL` after the pass, into
/// `buffer`, tightly packed, and makes it visible to the host.
fn record_copy_out(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    target: &RenderTarget,
    buffer: vk::Buffer,
) {
    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: target.extent.width,
            height: target.extent.height,
            depth: 1,
        });
    // SAFETY: the pass left the target in TRANSFER_SRC_OPTIMAL, with its writes visible to
    // later commands; the buffer holds the whole image, tightly packed.
    unsafe {
        device.cmd_copy_image_to_buffer(
            cmd,
            target.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buffer,
            &[region],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&to_host()),
        );
    }
}

impl Drop for VulkanHeadlessRenderer {
    fn drop(&mut self) {
        // The target must outlive the frames that draw into it.
        if let Err(error) = self.core.wait_idle() {
            log::error!("{error:#}");
        }
    }
}

impl gpui::PlatformHeadlessRenderer for VulkanHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<image::RgbaImage> {
        let mut images = self.render_frames_to_images(&[scene], size)?;
        images.pop().context("one frame was rendered")
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        self.render(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.core.atlas().clone()
    }
}

// From gpui_renderer_wgpu::wgpu_context::WgpuContext::headless_target_format
/// `R8G8B8A8_UNORM`, else `B8G8R8A8_UNORM`: the first the device renders to, blends into
/// and copies from.
fn headless_target_format(context: &VulkanContext) -> Result<vk::Format> {
    let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
        | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
        | vk::FormatFeatureFlags::TRANSFER_SRC;
    [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM]
        .into_iter()
        .find(|&format| {
            // SAFETY: the physical device belongs to the context's instance.
            let properties = unsafe {
                context
                    .instance()
                    .get_physical_device_format_properties(context.physical_device(), format)
            };
            properties.optimal_tiling_features.contains(required)
        })
        .context("the device has no headless render target format")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::VulkanContext;
    use crate::vulkan_atlas::tests::{atlas_allocations, image_key};
    use crate::vulkan_context::assert_no_validation_errors;
    use gpui::{
        AtlasKey, AtlasTile, BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges,
        FontId, GlyphId, Hsla, MonochromeSprite, PaintedPath, PathBuilder,
        PlatformHeadlessRenderer, Point, PolychromeSprite, Quad, RenderGlyphParams,
        RenderSvgParams, ScaledPixels, Scene, Shadow, Size, SpriteAnimationId, SubpixelSprite,
        TransformationMatrix, Underline,
    };
    use std::borrow::Cow;
    use std::cell::RefCell;
    use std::rc::Rc;

    pub(crate) fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    pub(crate) fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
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

    pub(crate) fn quad(
        bounds: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        color: Hsla,
    ) -> Quad {
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds: mask },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = rect(x, y, width, height);
        quad(bounds, bounds, color)
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    pub(crate) fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    pub(crate) const RED: [u8; 4] = [255, 0, 0, 255];
    pub(crate) const BLUE: [u8; 4] = [0, 0, 255, 255];
    pub(crate) const BLACK: [u8; 4] = [0, 0, 0, 255];

    /// Drops `renderer`, then its context, and asserts that validation reported no error
    /// and that nothing still holds the context's allocator.
    pub(crate) fn finish(renderer: VulkanHeadlessRenderer) {
        let gpu_context = Rc::clone(&renderer.gpu_context);
        drop(renderer);
        let context = gpu_context
            .borrow_mut()
            .take()
            .expect("the renderer's context");
        assert_no_validation_errors(context);
    }

    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn headless_renderer_captures_each_requested_size() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, which no row alignment pads to.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let target_image = |renderer: &VulkanHeadlessRenderer| {
            renderer.render_target.as_ref().map(|target| target.image())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_image(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_image(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_image(&renderer), first);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let too_large = renderer.core.max_texture_size() as i32 + 1;

        for size in [
            device_size(0, 0),
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        finish(renderer);
        Ok(())
    }

    #[test]
    fn a_shadow_is_drawn_blurred_outside_its_quad() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let shape = rect(24.0, 24.0, 16.0, 16.0);
        let blur_radius = ScaledPixels(4.0);
        let mut scene = Scene::default();
        // As `Window::paint_drop_shadows` builds one.
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius,
            bounds: shape.dilate(blur_radius * 3.0),
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 64.0, 64.0),
            },
            color: gpui::red(),
            shape_bounds: shape,
            shape_corner_radii: Corners::default(),
            inset: false.into(),
            pad: 0,
        });
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        // Deep inside the shape: all but solid.
        let [red, green, blue, _] = image.get_pixel(32, 32).0;
        assert!(
            red > 200 && green == 0 && blue == 0,
            "centre {red} {green} {blue}"
        );
        // Just outside the shape's right edge (x = 40): the blur's tail, partly red.
        let [red, green, blue, _] = image.get_pixel(42, 32).0;
        assert!(
            (20..200).contains(&red) && green == 0 && blue == 0,
            "tail {red} {green} {blue}"
        );
        // Outside the shadow's bounds: nothing.
        assert_pixel(&image, 4, 4, BLACK);
        assert_pixel(&image, 32, 60, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn an_underline_is_drawn_under_its_bounds() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let bounds = rect(8.0, 20.0, 48.0, 2.0);
        let mut scene = Scene::default();
        scene.insert_primitive(Underline {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::blue(),
            thickness: ScaledPixels(2.0),
            wavy: false.into(),
        });
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_pixel(&image, 16, 20, BLUE);
        assert_pixel(&image, 50, 21, BLUE);
        assert_pixel(&image, 16, 17, BLACK);
        assert_pixel(&image, 16, 24, BLACK);
        assert_pixel(&image, 4, 20, BLACK);
        assert_pixel(&image, 60, 20, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn opaque_quads_hide_what_is_under_them() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        // A translucent green quad (its colour is (0, 128, 0), so half of it over black is
        // about 64), then an opaque red one over half of it, then an opaque
        // blue one over half of that. The opaque quads are drawn first, writing depth; the
        // translucent one, drawn later, must stay hidden under them.
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::green().opacity(0.5)));
        scene.insert_primitive(solid_quad(16.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        let [red, green, blue, _] = image.get_pixel(8, 16).0;
        assert!(
            red == 0 && (40..90).contains(&green) && blue == 0,
            "the translucent quad alone: {red} {green} {blue}"
        );
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn a_quad_is_clipped_to_its_content_mask() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(
            rect(0.0, 0.0, 64.0, 32.0),
            rect(16.0, 8.0, 32.0, 16.0),
            gpui::red(),
        ));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_pixel(&image, 20, 12, RED);
        assert_pixel(&image, 47, 23, RED);
        assert_pixel(&image, 8, 12, BLACK);
        assert_pixel(&image, 52, 12, BLACK);
        assert_pixel(&image, 20, 4, BLACK);
        assert_pixel(&image, 20, 28, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn transparent_quads_blend_over_what_is_under_them() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 48.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(16.0, 0.0, 48.0, 32.0, gpui::blue().opacity(0.5)));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_pixel(&image, 8, 16, RED);
        // Straight alpha over opaque red: half of each.
        assert_pixel(&image, 32, 16, [128, 0, 128, 255]);
        // Over the black clear colour: half blue.
        assert_pixel(&image, 56, 16, [0, 0, 128, 255]);
        finish(renderer);
        Ok(())
    }

    /// A window keeps clones of its renderer's atlas, so the atlas can outlive the
    /// renderer; its images must go with the renderer, before the device.
    #[test]
    fn an_atlas_kept_after_its_renderer_holds_no_images() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let atlas = renderer.sprite_atlas();
        let size = device_size(8, 8);
        atlas
            .get_or_insert_with(image_key(1), &mut || {
                Ok(Some((size, Cow::Owned(vec![255u8; 8 * 8 * 4]))))
            })?
            .expect("the tile should be allocated");
        // The frame uploads the tile.
        renderer.render_scene_to_image(&Scene::default(), device_size(8, 8))?;
        let gpu_context = Rc::clone(&renderer.gpu_context);
        assert_eq!(
            atlas_allocations(gpu_context.borrow().as_ref().expect("context")),
            1
        );

        drop(renderer);
        assert_eq!(
            atlas_allocations(gpu_context.borrow().as_ref().expect("context")),
            0,
            "the atlas's images outlive the renderer"
        );
        // The window's atlas outlives the context too: it holds nothing of the device.
        let context = gpu_context.borrow_mut().take().expect("the context");
        assert_no_validation_errors(context);
        drop(atlas);
        Ok(())
    }

    /// Two windows of one client share a context; closing one leaves the other drawing,
    /// and the device and allocator outlive the closed one's resources.
    #[test]
    fn two_renderers_share_a_context_and_one_can_be_dropped() -> anyhow::Result<()> {
        let gpu_context = Rc::new(RefCell::new(Some(VulkanContext::new(None, false)?)));
        let mut first = VulkanHeadlessRenderer::with_context(Rc::clone(&gpu_context))?;
        let mut second = VulkanHeadlessRenderer::with_context(Rc::clone(&gpu_context))?;

        let mut red_scene = Scene::default();
        red_scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::red()));
        red_scene.finish();
        let mut blue_scene = Scene::default();
        blue_scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        blue_scene.finish();

        // Frames in flight on both when the first goes.
        first.render_scene(&red_scene, device_size(16, 16))?;
        second.render_scene(&blue_scene, device_size(16, 16))?;
        first.render_scene(&red_scene, device_size(16, 16))?;
        drop(first);

        for _ in 0..3 {
            let image = second.render_scene_to_image(&blue_scene, device_size(16, 16))?;
            assert_pixel(&image, 8, 8, BLUE);
        }
        drop(second);
        assert_eq!(Rc::strong_count(&gpu_context), 1);
        let context = gpu_context.borrow_mut().take().expect("the shared context");
        assert_no_validation_errors(context);
        Ok(())
    }

    fn content_mask(x: f32, y: f32, width: f32, height: f32) -> ContentMask<gpui::Pixels> {
        ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::px(x), gpui::px(y)),
                size: gpui::size(gpui::px(width), gpui::px(height)),
            },
        }
    }

    /// A 16×16 tile of `kind`, from `bytes`, in the renderer's atlas.
    fn insert_tile(
        renderer: &VulkanHeadlessRenderer,
        key: AtlasKey,
        bytes: Vec<u8>,
    ) -> anyhow::Result<AtlasTile> {
        renderer
            .sprite_atlas()
            .get_or_insert_with(key, &mut || {
                Ok(Some((device_size(16, 16), Cow::Owned(bytes.clone()))))
            })?
            .context("the tile should be allocated")
    }

    fn glyph_key(subpixel_rendering: bool) -> AtlasKey {
        AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: gpui::px(16.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering,
            dilation: 0,
        })
    }

    /// A white subpixel glyph whose coverage is full in the red channel and none in the
    /// others, at (8, 8), drawn over black.
    fn red_coverage_subpixel_scene(renderer: &VulkanHeadlessRenderer) -> anyhow::Result<Scene> {
        // The atlas takes BGRA bytes: red coverage is the third byte.
        let tile = insert_tile(renderer, glyph_key(true), [0, 0, 255, 255].repeat(16 * 16))?;
        let bounds = rect(8.0, 8.0, 16.0, 16.0);
        let mut scene = Scene::default();
        scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            tile,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::white(),
            transformation: TransformationMatrix::unit(),
        });
        scene.finish();
        Ok(scene)
    }

    #[test]
    fn a_path_is_filled_with_its_paint() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        let mut builder = PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(8.), gpui::px(8.)));
        builder.line_to(gpui::point(gpui::px(40.), gpui::px(8.)));
        builder.line_to(gpui::point(gpui::px(40.), gpui::px(24.)));
        builder.line_to(gpui::point(gpui::px(8.), gpui::px(24.)));
        builder.close();
        let path = builder.build()?;
        let mut scene = Scene::default();
        scene.insert_primitive(PaintedPath::new(
            path,
            1.0,
            content_mask(0.0, 0.0, 64.0, 32.0),
            gpui::blue().into(),
        ));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_pixel(&image, 12, 12, BLUE);
        assert_pixel(&image, 36, 20, BLUE);
        assert_pixel(&image, 4, 4, BLACK);
        assert_pixel(&image, 52, 16, BLACK);
        assert_pixel(&image, 24, 28, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn a_monochrome_sprite_takes_its_colour() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        // Full coverage in the top half, none in the bottom half.
        let mut coverage = vec![255u8; 16 * 8];
        coverage.extend(vec![0u8; 16 * 8]);
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "square.svg".into(),
            size: device_size(16, 16),
        });
        let tile = insert_tile(&renderer, key, coverage)?;
        let bounds = rect(8.0, 8.0, 16.0, 16.0);
        let mut scene = Scene::default();
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::red(),
            transformation: TransformationMatrix::unit(),
        });
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(32, 32))?;
        assert_pixel(&image, 16, 10, RED);
        assert_pixel(&image, 16, 21, BLACK);
        assert_pixel(&image, 4, 4, BLACK);
        assert_pixel(&image, 28, 10, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn a_polychrome_sprite_draws_its_image() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        // BGRA: blue in the top half, green in the bottom half.
        let mut pixels = [255u8, 0, 0, 255].repeat(16 * 8);
        pixels.extend([0u8, 255, 0, 255].repeat(16 * 8));
        let tile = insert_tile(&renderer, image_key(7), pixels)?;
        let bounds = rect(8.0, 8.0, 16.0, 16.0);
        let mut scene = Scene::default();
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            tile,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
        });
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(32, 32))?;
        assert_pixel(&image, 16, 10, BLUE);
        assert_pixel(&image, 16, 21, [0, 255, 0, 255]);
        assert_pixel(&image, 4, 4, BLACK);
        assert_pixel(&image, 28, 16, BLACK);
        finish(renderer);
        Ok(())
    }

    #[test]
    fn a_subpixel_sprite_uses_dual_source_blending_when_supported() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        if !renderer.supports_dual_source_blending() {
            eprintln!("skipped: the device has no dual-source blending");
            finish(renderer);
            return Ok(());
        }
        let scene = red_coverage_subpixel_scene(&renderer)?;
        let image = renderer.render_scene_to_image(&scene, device_size(32, 32))?;
        // Each channel blends by its own coverage: red only. A monochrome fallback would
        // give grey or nothing, never red alone.
        let [red, green, blue, _] = image.get_pixel(16, 16).0;
        assert!(
            red > 200 && green < 20 && blue < 20,
            "subpixel {red} {green} {blue}"
        );
        assert_pixel(&image, 4, 4, BLACK);
        drop(scene);
        finish(renderer);
        Ok(())
    }

    /// Blue-green-red panels: the same coverage lands in the blue channel.
    #[test]
    fn bgr_subpixel_layout_swaps_channels() -> anyhow::Result<()> {
        let mut renderer = VulkanHeadlessRenderer::new()?;
        if !renderer.supports_dual_source_blending() {
            eprintln!("skipped: the device has no dual-source blending");
            finish(renderer);
            return Ok(());
        }
        renderer.core.set_subpixel_layout(true);
        let scene = red_coverage_subpixel_scene(&renderer)?;
        let image = renderer.render_scene_to_image(&scene, device_size(32, 32))?;
        let [red, green, blue, _] = image.get_pixel(16, 16).0;
        assert!(
            blue > 200 && green < 20 && red < 20,
            "BGR subpixel {red} {green} {blue}"
        );
        drop(scene);
        finish(renderer);
        Ok(())
    }
}
