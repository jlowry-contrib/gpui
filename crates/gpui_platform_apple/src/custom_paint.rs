//! Application-drawn primitives: GPUI's `Window::paint_custom`, for the Metal renderer.
//!
//! A custom primitive is a rectangle whose contents the application draws with
//! its own Metal pipelines, inside the renderer's render pass and at the
//! primitive's place in the drawing order. Primitives painted after it cover it
//! as they would any other primitive.
//!
//! Wrap the painter in [`MetalCustomPaint`] and pass it to `Window::paint_custom`.
//! It is the Metal counterpart of `gpui_wgpu::WgpuCustomPaint` and
//! `gpui_d3d11::D3D11CustomPaint`; the renderer ignores painters made for
//! another renderer.

use std::{fmt, sync::Arc};

use gpui::{Bounds, DevicePixels, ScaledPixels, Size};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCompareFunction, MTLDepthStencilState, MTLDevice, MTLPixelFormat,
    MTLRenderCommandEncoder, MTLRenderPipelineDescriptor,
};

/// What a pipeline drawn inside GPUI's render pass has to agree with.
///
/// The pass has one color attachment of [`Self::color_format`], which is *not*
/// an sRGB format: GPUI's own colors are already gamma-encoded, so a painter
/// that wants to match them writes encoded values too. The pass also has a
/// [`Self::depth_format`] depth attachment that GPUI uses to let opaque quads
/// painted later hide what is under them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalCustomTargets {
    /// The format of the pass's color attachment.
    pub color_format: MTLPixelFormat,
    /// The format of the pass's depth attachment.
    pub depth_format: MTLPixelFormat,
    /// The depth comparison GPUI's own pipelines use. Depth writes are off.
    pub depth_compare: MTLCompareFunction,
    /// The pass's sample count.
    pub sample_count: usize,
}

impl MetalCustomTargets {
    /// Sets a pipeline descriptor's attachment formats and sample count to
    /// match the pass: color attachment 0, the depth attachment, and the
    /// rasterization sample count.
    pub fn configure(&self, descriptor: &MTLRenderPipelineDescriptor) {
        // SAFETY: index zero is within the descriptor's color attachment array.
        let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        color.setPixelFormat(self.color_format);
        descriptor.setDepthAttachmentPixelFormat(self.depth_format);
        descriptor.setRasterSampleCount(self.sample_count);
    }
}

/// Passed to [`MetalCustomPainter::prepare`], once per frame and painter, before
/// the render pass begins.
#[derive(Debug)]
pub struct MetalCustomPrepare<'a> {
    /// The renderer's device.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// The frame's command buffer, before its render pass is encoded. Commands
    /// encoded here, such as blits, run before GPUI draws anything.
    pub command_buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    /// What the painter's pipelines must agree with.
    pub targets: MetalCustomTargets,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
}

/// Passed to [`MetalCustomPainter::paint`], inside GPUI's render pass.
///
/// When `paint` is called, the viewport's depth range is pinned to this
/// primitive's place in the drawing order, the scissor rectangle is set to
/// [`Self::visible_bounds`], and [`Self::depth_stencil_state`] is bound.
#[derive(Debug)]
pub struct MetalCustomPaintContext<'a> {
    /// The renderer's device.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// GPUI's render command encoder, to draw with.
    pub encoder: &'a ProtocolObject<dyn MTLRenderCommandEncoder>,
    /// Where the primitive was painted, in device pixels, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The part of the target the painter may draw to: `bounds`, clipped to the
    /// content mask and the target. The scissor rectangle is already set to it.
    pub visible_bounds: Bounds<ScaledPixels>,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// What the painter's pipelines must agree with.
    pub targets: MetalCustomTargets,
    /// Depth testing against GPUI's opaque quads, without depth writes, so that
    /// opaque primitives painted later hide what is under them. Already bound;
    /// a painter that binds its own must keep it equivalent.
    pub depth_stencil_state: &'a ProtocolObject<dyn MTLDepthStencilState>,
}

/// Draws a custom primitive with Metal.
///
/// The renderer calls the painter on the thread that draws the window.
pub trait MetalCustomPainter: Send + Sync + 'static {
    /// Create or update GPU resources before the frame is drawn. Called once
    /// per frame for each painter in the scene, however many times it was
    /// painted.
    ///
    /// The GPU may still be reading resources from earlier frames (up to three
    /// are in flight), so overwriting a buffer that a queued frame uses changes
    /// what that frame draws. Small per-frame values are simplest passed with
    /// `setVertexBytes`/`setFragmentBytes` in [`Self::paint`].
    fn prepare(&self, context: &MetalCustomPrepare<'_>);

    /// Encode draws into GPUI's render pass. Pipeline state, buffers, bytes,
    /// textures and samplers at any index, cull mode, winding, fill mode, depth
    /// bias and depth clip mode may be changed freely: the renderer restores
    /// what it needs afterwards. The viewport must not be changed, and the
    /// scissor rectangle may only be narrowed.
    fn paint(&self, context: &MetalCustomPaintContext<'_>);
}

/// The value to pass to `Window::paint_custom` for the Metal renderer.
pub struct MetalCustomPaint(pub Arc<dyn MetalCustomPainter>);

impl MetalCustomPaint {
    /// Wrap a painter for `Window::paint_custom`.
    pub fn new(painter: Arc<dyn MetalCustomPainter>) -> Arc<dyn std::any::Any + Send + Sync> {
        Arc::new(Self(painter))
    }
}

impl fmt::Debug for MetalCustomPaint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalCustomPaint").finish_non_exhaustive()
    }
}
