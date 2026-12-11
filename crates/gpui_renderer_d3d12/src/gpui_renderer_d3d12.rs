//! A Direct3D 12 renderer for GPUI, ported from `gpui_renderer_d3d11`.
//!
//! The crate is empty on targets other than Windows.
#![cfg(target_os = "windows")]

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the renderer that draws with the shaders comes later"
    )
)]
mod shaders;

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the renderer that uses the device comes later")
)]
mod devices;

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the renderer that draws frames comes later")
)]
mod frames;

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the renderer that uploads comes later")
)]
mod upload;

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the renderer that draws from the atlas comes later"
    )
)]
mod atlas;

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the renderer that allocates resources comes later"
    )
)]
mod resource;
