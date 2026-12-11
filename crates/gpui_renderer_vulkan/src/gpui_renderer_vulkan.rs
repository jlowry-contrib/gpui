//! A Vulkan 1.3 renderer for GPUI on Linux and FreeBSD, for Wayland windows.
#![cfg(any(target_os = "linux", target_os = "freebsd"))]

mod custom_paint;
mod frame;
#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
mod headless;
mod layout;
mod pipelines;
pub mod shaders;
mod swapchain;
mod upload;
mod vulkan_atlas;
mod vulkan_context;
mod vulkan_renderer;
mod windowed;

/// The Vulkan bindings the public API is written in (`vk::Buffer`, `vk::PresentModeKHR`, ...),
/// as the wgpu renderer re-exports `wgpu`.
pub use ash;
pub use custom_paint::{
    VulkanCustomPaint, VulkanCustomPaintInfo, VulkanCustomPainter, VulkanCustomPrepare,
    VulkanCustomRenderingInfo, VulkanCustomTargets,
};
#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
pub use headless::VulkanHeadlessRenderer;
pub use vulkan_context::{CompositorGpuHint, GpuContext, VulkanContext};
pub use windowed::{VulkanRenderer, VulkanSurfaceConfig};
