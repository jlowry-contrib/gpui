#![cfg(any(target_os = "linux", target_os = "freebsd"))]

#[cfg(all(
    any(feature = "wayland", feature = "x11"),
    not(any(feature = "wgpu", feature = "vulkan"))
))]
compile_error!("gpui_platform_linux: enable exactly one renderer feature, `wgpu` or `vulkan`");

#[cfg(all(
    any(feature = "wayland", feature = "x11"),
    feature = "wgpu",
    feature = "vulkan"
))]
compile_error!("gpui_platform_linux: enable exactly one renderer feature, `wgpu` or `vulkan`");

#[cfg(all(feature = "x11", feature = "vulkan"))]
compile_error!(
    "gpui_platform_linux: the Vulkan renderer supports Wayland only; use `wgpu` with `x11`"
);

mod linux;

pub use linux::{current_platform, linux_platform};
