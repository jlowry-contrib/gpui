//! A Vulkan 1.3 renderer for GPUI on Linux and FreeBSD, for Wayland windows.
#![cfg(any(target_os = "linux", target_os = "freebsd"))]

mod frame;
mod layout;
pub mod shaders;
mod upload;
mod vulkan_atlas;
mod vulkan_context;

pub use vulkan_context::{CompositorGpuHint, GpuContext, VulkanContext};
