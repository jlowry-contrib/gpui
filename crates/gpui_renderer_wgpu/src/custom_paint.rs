//! Application-drawn primitives: GPUI's `Window::paint_custom`, for the wgpu renderer.
//!
//! GPUI's scene is a closed set of primitives (quads, sprites, paths, …). A
//! custom primitive is a rectangle whose contents the application draws itself,
//! with its own wgpu pipelines, inside the renderer's main render pass and at
//! the primitive's place in the drawing order. Primitives painted after it, such
//! as a popover over a map, cover it as they would any other primitive.
//!
//! Wrap the painter in [`WgpuCustomPaint`] and pass it to `Window::paint_custom`.

use gpui::{Bounds, DevicePixels, ScaledPixels, Size};
use std::sync::Arc;

/// What a pipeline drawn inside GPUI's main pass has to agree with.
///
/// The pass has one color attachment of [`Self::color_format`], which is *not*
/// an sRGB format: GPUI's own colors are already gamma-encoded, so a painter
/// that wants to match them writes encoded values too. The pass also has a
/// [`Self::depth_format`] depth attachment that GPUI uses to let opaque quads
/// painted later hide what is under them. A painter's pipeline must declare that
/// depth format, with [`Self::depth_compare`] and depth writes disabled, and it
/// must leave the viewport alone: the renderer sets the viewport's depth range
/// to this primitive's place in the drawing order before calling the painter.
#[derive(Clone, Copy, Debug)]
pub struct WgpuCustomTargets {
    /// The format of the pass's color attachment.
    pub color_format: wgpu::TextureFormat,
    /// The format of the pass's depth attachment.
    pub depth_format: wgpu::TextureFormat,
    /// The depth comparison GPUI's own pipelines use.
    pub depth_compare: wgpu::CompareFunction,
    /// The pass's sample count.
    pub sample_count: u32,
}

impl WgpuCustomTargets {
    /// The depth state a painter's pipeline should declare.
    pub fn depth_stencil_state(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: self.depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(self.depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }
    }
}

/// Passed to [`WgpuCustomPainter::prepare`], once per frame and painter, before
/// the main render pass begins.
pub struct WgpuCustomPrepare<'a> {
    /// The renderer's device.
    pub device: &'a wgpu::Device,
    /// The renderer's queue.
    pub queue: &'a wgpu::Queue,
    /// The frame's command encoder. Commands encoded here, such as buffer
    /// copies, run before the main pass.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// What the painter's pipelines must agree with.
    pub targets: WgpuCustomTargets,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
}

/// Passed to [`WgpuCustomPainter::paint`], inside the main render pass.
#[derive(Clone, Copy, Debug)]
pub struct WgpuCustomPaintInfo {
    /// Where the primitive was painted, in device pixels, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The part of the target the painter may draw to: `bounds`, clipped to the
    /// content mask and the target. The scissor rectangle is already set to it.
    pub visible_bounds: Bounds<ScaledPixels>,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// What the painter's pipelines must agree with.
    pub targets: WgpuCustomTargets,
}

/// Draws a custom primitive with wgpu.
pub trait WgpuCustomPainter: Send + Sync + 'static {
    /// Create or update GPU resources before the main pass: pipelines, buffer
    /// writes, copies. Called once per frame for each painter in the scene,
    /// however many times it was painted.
    fn prepare(&self, context: &mut WgpuCustomPrepare<'_>);

    /// Record draws into GPUI's main pass. Bind groups 0 and up may be replaced
    /// freely: the renderer restores its own afterwards. The viewport must not
    /// be changed.
    fn paint(&self, pass: &mut wgpu::RenderPass<'_>, info: &WgpuCustomPaintInfo);
}

/// The value to pass to `Window::paint_custom` for the wgpu renderer.
pub struct WgpuCustomPaint(pub Arc<dyn WgpuCustomPainter>);

impl WgpuCustomPaint {
    /// Wrap a painter for `Window::paint_custom`.
    pub fn new(painter: Arc<dyn WgpuCustomPainter>) -> Arc<dyn std::any::Any + Send + Sync> {
        Arc::new(Self(painter))
    }
}
