//! A Direct3D 12 renderer for GPUI, ported from `gpui_renderer_d3d11`.
//!
//! The crate is empty on targets other than Windows.
#![cfg(target_os = "windows")]
// Until the window renderer comes, only the headless one (`test-support`) creates a
// renderer, so without that feature the drawing code is unused.
#![cfg_attr(
    not(feature = "test-support"),
    allow(
        dead_code,
        reason = "only the headless renderer constructs a renderer before the window renderer"
    )
)]

mod atlas;
mod devices;
mod frames;
mod pipelines;
mod renderer;
mod resource;
mod shaders;
mod upload;

pub use renderer::D3D12Renderer;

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
