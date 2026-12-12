# Release Notes

This file records changes that affect applications using GPUI's published
crates. Each release's notes are copied from here into the
[GitHub release](https://github.com/zed-industries/gpui/releases).

## Adding an entry

Add an entry under **Unreleased** in the same pull request as any change that
an application using GPUI could notice:

- Public API additions, removals, and signature changes.
- Behavior changes, including on a single platform or display backend.
- Bug fixes that applications could observe.
- New platform support, or changes to system requirements or dependencies.

Changes to CI, tests, examples, internal refactoring, and documentation don't
need an entry.

Write one line per change, prefixed with the main crate, in the section that
fits:

- **Breaking changes**: anything that can stop existing code from compiling or
  change its behavior. Say how to migrate.
- **Added**: new APIs and features.
- **Changed**: other changes to existing behavior.
- **Fixed**: bug fixes.

```markdown
- gpui_platform_windows: Apply mouse wheel setting changes without restarting the app. ([#123](https://github.com/zed-industries/gpui/pull/123))
```

Link the pull request once it's open. When a release is cut, the maintainer
renames **Unreleased** to the version and date, and starts a new empty
**Unreleased** section above it.

## Unreleased

### Breaking changes

- gpui_platform: Rename the platform backend and renderer crates: `gpui_macos`, `gpui_windows`, `gpui_linux`, `gpui_ios`, `gpui_web` and `gpui_apple` are now `gpui_platform_macos`, `gpui_platform_windows`, `gpui_platform_linux`, `gpui_platform_ios`, `gpui_platform_web` and `gpui_platform_apple`; `gpui_wgpu` and `gpui_d3d11` are now `gpui_renderer_wgpu` and `gpui_renderer_d3d11`; and `scheduler` is now `gpui_scheduler`. Update dependencies and `use` paths that name these crates directly. ([#284](https://github.com/zed-industries/gpui/pull/284))
- gpui_platform: On Linux the `wayland` and `x11` features no longer bring a renderer. Exactly one of the new `wgpu` and `vulkan` features must be on with them, or `gpui_platform_linux` fails to compile saying so. `wgpu` is in both crates' default features; a dependency with `default-features = false` that enables `wayland` or `x11` should add `wgpu` to keep its behavior.
- gpui_platform: On Windows the renderer is a feature: `d3d11` (in the default features, as before) or the new `d3d12`; both on is a compile error. The workspace takes `gpui_platform_windows` without its default features so that `d3d11` can leave the build. A dependency on `gpui_platform` with `default-features = false` now has no Windows renderer, so its windows fail to open; add `d3d11` to keep its behavior.

### Added

- gpui_renderer_wgpu: `WgpuHeadlessRenderer::new_premultiplied_alpha`, behind `test-support`, renders headless with premultiplied alpha, as a transparent window does.
- gpui_renderer_vulkan: A new crate, a Vulkan 1.3 renderer for Linux and FreeBSD on Wayland (`VulkanRenderer`, `GpuContext`, and `VulkanHeadlessRenderer` behind `test-support`), with its shaders translated from the wgpu renderer's WGSL at build time. `VulkanCustomPaint` draws `Window::paint_custom` primitives with the application's own Vulkan pipelines, uploading through `VulkanCustomPrepare`'s `unsafe` `write_buffer` and `write_image` (their `# Safety` sections hold the caller's contract), and the crate re-exports `ash` for the `vk` types in its API. Debug builds turn on the validation layer with `GPUI_VULKAN_VALIDATION=1`.
- gpui_cosmic_text: A new crate holding `CosmicTextSystem`, the Linux and web text system, moved out of `gpui_renderer_wgpu`, which still re-exports it under its old path.
- gpui_platform: A `vulkan` feature draws Linux windows with `gpui_renderer_vulkan` instead of wgpu, with no wgpu crate in the build. It supports Wayland only (`vulkan` with `x11` is a compile error), and `current_headless_renderer` returns the Vulkan headless renderer when it is on.
- gpui_renderer_d3d12: A new crate, a Direct3D 12 renderer for Windows at feature level 11_0 (`D3D12Session`, `D3D12Renderer`, mirroring `gpui_renderer_d3d11`), drawing with `gpui_renderer_d3d11`'s shaders compiled for shader model 5.1. `D3D12CustomPaint` draws `Window::paint_custom` primitives with the application's own Direct3D 12 pipelines, uploading through `D3D12CustomPrepare`'s checked `write_buffer` and `write_image`; painters release their device objects in `D3D12CustomPainter::device_lost`, since Direct3D 12 makes no new device while the lost one is held. Debug builds turn on the Direct3D 12 debug layer when it is installed.
- gpui_platform: A `d3d12` feature draws Windows windows with `gpui_renderer_d3d12` instead of Direct3D 11, with no `gpui_renderer_d3d11` in the build.

### Changed

### Fixed

- gpui: `#[gpui::bench]`, `bench_group!`, and `bench_main!` reach Criterion through gpui, so a benchmark crate no longer needs its own `criterion` dependency to use them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui: `actions!` and the code generated by gpui's derive and attribute macros name gpui by absolute path, so a local item called `gpui` no longer breaks them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui_util: `debug_panic!` no longer requires the calling crate to depend on `log`. ([#286](https://github.com/zed-industries/gpui/pull/286))
