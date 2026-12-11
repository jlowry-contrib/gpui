//! The renderer the windows draw with, chosen by the `wgpu` or `vulkan` feature (exactly one;
//! `gpui_platform_linux.rs` refuses anything else). The Wayland and X11 windows name only what
//! this module exports, so they don't change with the choice.

#[cfg(any(test, feature = "wayland"))]
use gpui::{DevicePixels, Size};

#[cfg(feature = "vulkan")]
pub(crate) use gpui_renderer_vulkan::{
    CompositorGpuHint, GpuContext, VulkanRenderer as Renderer, VulkanSurfaceConfig as SurfaceConfig,
};

#[cfg(all(feature = "wgpu", not(feature = "vulkan")))]
pub(crate) use gpui_renderer_wgpu::{
    CompositorGpuHint, GpuContext, WgpuRenderer as Renderer, WgpuSurfaceConfig as SurfaceConfig,
};

/// Mailbox, to avoid blocking; each renderer falls back to FIFO where the surface lacks it.
#[cfg(all(feature = "wayland", feature = "vulkan"))]
pub(crate) const PREFERRED_PRESENT_MODE: gpui_renderer_vulkan::ash::vk::PresentModeKHR =
    gpui_renderer_vulkan::ash::vk::PresentModeKHR::MAILBOX;

/// Mailbox, to avoid blocking; each renderer falls back to FIFO where the surface lacks it.
#[cfg(all(feature = "wayland", feature = "wgpu", not(feature = "vulkan")))]
pub(crate) const PREFERRED_PRESENT_MODE: gpui_renderer_wgpu::wgpu::PresentMode =
    gpui_renderer_wgpu::wgpu::PresentMode::Mailbox;

/// The surface of a window of `size`, preferring [`PREFERRED_PRESENT_MODE`].
#[cfg(feature = "wayland")]
pub(crate) fn surface_config(size: Size<DevicePixels>, transparent: bool) -> SurfaceConfig {
    SurfaceConfig {
        size,
        transparent,
        preferred_present_mode: Some(PREFERRED_PRESENT_MODE),
    }
}

/// True when the window has no pixels to present (zero width or height, as when a
/// compositor shrinks it away), so it should wait for its next resize rather than retry.
///
/// The Vulkan renderer keeps such a size and skips the frame without presenting
/// (`VulkanRenderer::draw` returns `false`). wgpu clamps every size to at least 1×1 and
/// presents, so with wgpu this is always false and the window behaves as before.
#[cfg(feature = "wayland")]
pub(crate) fn has_nothing_to_present(renderer: &Renderer) -> bool {
    cfg_select! {
        feature = "vulkan" => is_zero_area(renderer.viewport_size()),
        _ => {
            let _ = renderer;
            false
        }
    }
}

#[cfg(any(test, all(feature = "wayland", feature = "vulkan")))]
fn is_zero_area(size: Size<DevicePixels>) -> bool {
    size.width.0 <= 0 || size.height.0 <= 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[test]
    fn a_size_with_no_width_or_height_has_zero_area() {
        assert!(is_zero_area(size(0, 0)));
        assert!(is_zero_area(size(0, 80)));
        assert!(is_zero_area(size(100, 0)));
        assert!(!is_zero_area(size(1, 1)));
        assert!(!is_zero_area(size(100, 80)));
    }

    #[cfg(feature = "wayland")]
    #[test]
    fn the_surface_config_prefers_mailbox() {
        let config = surface_config(size(64, 48), true);
        assert_eq!(config.size, size(64, 48));
        assert!(config.transparent);
        assert_eq!(config.preferred_present_mode, Some(PREFERRED_PRESENT_MODE));
    }
}
