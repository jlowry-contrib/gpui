# GPUI with custom paint

This branch is [zed-industries/gpui](https://github.com/zed-industries/gpui) at
`v0.3.0`, the release on crates.io, with one change: `Window::paint_custom`,
which lets an application draw a rectangle with the renderer's own graphics
API at its place in GPUI's drawing order.

| Crate | Change |
|---|---|
| `gpui` | `Window::paint_custom`, the `PaintCustom` primitive and `PrimitiveBatch::Customs` |
| `gpui_renderer_wgpu` | `WgpuCustomPaint` and its tests |
| `gpui_renderer_d3d11` | `D3D11CustomPaint` |
| `gpui_platform_apple` | `MetalCustomPaint` and its test |

It was ported from the `custom-paint` branch of jlowry-contrib/zed (Zed at
`344bcda`), the same change that branch's `gpui-pre-0.3.16` applied to the
gpui-pre crates. gpui 0.3.0 is already on wgpu 31.0.1, so the wgpu 30 to 31
adjustments that branch carried are not needed here.

## Using it

`[patch]` only applies in the root workspace, so an application adds this to
its own `Cargo.toml`:

```toml
[patch.crates-io]
gpui = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "custom-paint" }
gpui_platform_apple = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "custom-paint" }
gpui_renderer_d3d11 = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "custom-paint" }
gpui_renderer_wgpu = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "custom-paint" }
```

The other gpui crates then come from the same checkout as needed, since they
depend on these by path in this workspace; patch those too if Cargo reports
two copies of a crate.

## Checking it

```sh
cargo test -p gpui_renderer_wgpu custom_paint          # Linux, headless
cargo check -p gpui_renderer_d3d11 --target x86_64-pc-windows-msvc
cargo test -p gpui_platform_apple custom_painters      # macOS
```

## Moving to a new gpui release

Rebase this branch onto the new release tag. Conflicts land in `scene.rs`,
`window.rs` and the three renderers' main render pass.

## On Vulkan

The `vulkan` branch, on this one, adds a Vulkan renderer for Linux on Wayland
and its custom paint, `VulkanCustomPaint`, with the rules a painter follows
for frames in flight, lifetime, memory and device loss. See
[VULKAN.md](VULKAN.md). Applications take both from the integration branch
`renderers`.
