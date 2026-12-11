//! Application-drawn primitives: GPUI's `Window::paint_custom`, for the D3D11 renderer.
//!
//! A custom primitive is a rectangle whose contents the application draws with
//! its own Direct3D 11 shaders, into GPUI's render target and at the primitive's
//! place in the drawing order. Primitives painted after it cover it as they would
//! any other primitive.
//!
//! Wrap the painter in [`D3D11CustomPaint`] and pass it to `Window::paint_custom`.
//! It is the D3D11 counterpart of `gpui_wgpu::WgpuCustomPaint`; the renderer
//! ignores painters made for another renderer.

use std::sync::Arc;

use gpui::{Bounds, DevicePixels, ScaledPixels, Size};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11DepthStencilState, ID3D11Device, ID3D11DeviceContext,
};

/// Passed to [`D3D11CustomPainter::prepare`], once per frame and painter, before
/// the renderer draws anything.
pub struct D3D11CustomPrepare<'a> {
    /// The renderer's device. It changes when the renderer recovers from a lost
    /// device: resources made with an earlier device must then be recreated.
    pub device: &'a ID3D11Device,
    /// The renderer's immediate context, for buffer and texture updates.
    pub context: &'a ID3D11DeviceContext,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
}

/// Passed to [`D3D11CustomPainter::paint`], between GPUI's own draws.
///
/// When `paint` is called, GPUI's render target and depth buffer are bound, the
/// viewport's depth range is pinned to this primitive's place in the drawing
/// order, a rasterizer state with scissoring is bound and the scissor rectangle
/// is set to [`Self::visible_bounds`], and [`Self::depth_stencil_state`] is
/// bound. The render target is `DXGI_FORMAT_B8G8R8A8_UNORM`, not sRGB: GPUI's own
/// colors are gamma-encoded, so a painter that wants to match them writes encoded
/// values too.
pub struct D3D11CustomPaintContext<'a> {
    /// The renderer's device.
    pub device: &'a ID3D11Device,
    /// The renderer's immediate context, to draw with.
    pub context: &'a ID3D11DeviceContext,
    /// Where the primitive was painted, in device pixels, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The part of the target the painter may draw to: `bounds`, clipped to the
    /// content mask and the target. The scissor rectangle is already set to it.
    pub visible_bounds: Bounds<ScaledPixels>,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// Depth testing against GPUI's opaque quads, without depth writes, so that
    /// opaque primitives painted later hide what is under them. Already bound;
    /// a painter that binds its own must keep it equivalent.
    pub depth_stencil_state: &'a ID3D11DepthStencilState,
}

/// Draws a custom primitive with Direct3D 11.
///
/// The renderer calls the painter on the thread that draws the window.
pub trait D3D11CustomPainter: Send + Sync + 'static {
    /// Create or update GPU resources before the frame is drawn. Called once
    /// per frame for each painter in the scene, however many times it was
    /// painted.
    fn prepare(&self, context: &D3D11CustomPrepare<'_>);

    /// Draw. Shaders, input layout, buffers, shader resources, samplers and
    /// blend state may be changed freely: the renderer restores what it needs
    /// afterwards. The viewport, render targets and rasterizer state must not
    /// be changed.
    fn paint(&self, context: &D3D11CustomPaintContext<'_>);
}

/// The value to pass to `Window::paint_custom` for the D3D11 renderer.
pub struct D3D11CustomPaint(pub Arc<dyn D3D11CustomPainter>);

impl D3D11CustomPaint {
    /// Wrap a painter for `Window::paint_custom`.
    pub fn new(painter: Arc<dyn D3D11CustomPainter>) -> Arc<dyn std::any::Any + Send + Sync> {
        Arc::new(Self(painter))
    }
}
