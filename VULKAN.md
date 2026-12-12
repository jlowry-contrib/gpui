# GPUI on Vulkan

The `vulkan` branch is the [`custom-paint`](CUSTOM_PAINT.md) branch (gpui
`v0.3.0` plus `Window::paint_custom`) with one more change: a Vulkan 1.3
renderer for Linux on Wayland, chosen by a feature, with no wgpu or naga crate
in the application's build.

| Crate | Change |
|---|---|
| `gpui_cosmic_text` | New: `CosmicTextSystem`, the Linux and web text system, moved out of `gpui_renderer_wgpu` unchanged. `gpui_renderer_wgpu` re-exports it under its old path |
| `gpui_renderer_vulkan` | New: the renderer (`VulkanRenderer`, `GpuContext`, `VulkanHeadlessRenderer`), `VulkanCustomPaint`, and `pub use ash` |
| `gpui_platform_linux` | `wgpu` and `vulkan` features; the windows name the chosen renderer through one private module, `src/linux/renderer.rs` |
| `gpui_platform` | Forwards `wgpu` and `vulkan`; `current_headless_renderer` returns the Vulkan headless renderer when `vulkan` is on |
| `gpui_renderer_wgpu` | `WgpuHeadlessRenderer::new_premultiplied_alpha` (`test-support`), for the test that compares the two renderers |
| `gpui` | The dev-dependency on `gpui_platform` names `wgpu` |

The renderer draws with upstream's own shaders: `build.rs` reads
`gpui_renderer_wgpu/src/shaders*.wgsl`, joins them as the wgpu renderer does,
and translates them to SPIR-V with naga at build time. naga is a build
dependency only, so it is not linked into the application. There is no second
copy of a shader. The CPU-side code that has no wgpu types in it (batching,
path tiles, `GlobalParams`, atlas packing) is copied, each item marked
`// From gpui_renderer_wgpu::<file>::<item>`.

A Direct3D 12 renderer is developed the same way on a branch `d3d12`, also on
`custom-paint`. The integration branch `renderers` merges both; applications
use `renderers`. `d3d12` is merged into `renderers` by its own work, which adds
`patches/d3d12.patch` and `D3D12.md`.

## Using it

`[patch]` only applies in the root workspace, so an application adds this to
its own `Cargo.toml`, with the other gpui crates it uses, as in
[CUSTOM_PAINT.md](CUSTOM_PAINT.md):

```toml
[patch.crates-io]
gpui = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "renderers" }
gpui_platform = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "renderers" }
gpui_platform_linux = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "renderers" }
gpui_renderer_wgpu = { git = "ssh://git@github.com/jlowry-contrib/gpui.git", branch = "renderers" }
```

`gpui_renderer_vulkan` and `gpui_cosmic_text` are not on crates.io, so there is
nothing to patch: the patched platform crates take them by path from the same
checkout. An application that names `gpui_renderer_vulkan` itself, for custom
paint, takes it as a git dependency on the same branch.

## Choosing a renderer

`gpui_platform_linux` and `gpui_platform` have two renderer features, `wgpu`
and `vulkan`. `wayland` and `x11` bring only the windowing code. Wherever
`wayland` or `x11` is on, exactly one renderer must be on:

| Features | Result |
|---|---|
| `wayland` and/or `x11`, `wgpu` | wgpu, as before (the default) |
| `wayland`, `vulkan` | Vulkan; no `wgpu*`, `naga`, `glow` or `khronos-egl` crate in the build |
| `wayland` or `x11`, no renderer | `compile_error!`: enable exactly one renderer feature, `wgpu` or `vulkan` |
| `wgpu` and `vulkan` | the same `compile_error!` |
| `x11` and `vulkan` | `compile_error!`: the Vulkan renderer supports Wayland only; use `wgpu` with `x11` |
| no windowing | no renderer needed |

Cargo unifies features, so if any crate in the graph turns `wgpu` on beside
`vulkan`, the build fails rather than shipping both renderers.

`--all-features` turns on both `wgpu` and `vulkan` (and `vulkan` with `x11`),
which `compile_error!` rejects; CI's `native.yml` (:95, :131) must list the
features per renderer instead.

`wgpu` is in both crates' `default` features, so a plain dependency is
unchanged. **Migration:** a dependency with `default-features = false` that
enables `wayland` or `x11` now has no renderer and fails to compile. Add `wgpu`
to keep wgpu:

```toml
gpui_platform = { version = "0.3", default-features = false, features = ["font-kit", "wayland", "x11", "wgpu"] }
```

or choose Vulkan, on Wayland only:

```toml
gpui_platform = { version = "0.3", default-features = false, features = ["font-kit", "wayland", "vulkan"] }
```

`script/check-renderer-features` checks each row of the table, and that the
Vulkan build's tree has no wgpu crate.

The renderer needs Vulkan 1.3 (dynamic rendering, synchronization2). There is
no GL fallback. Mesa's radv, anv and nvk, NVIDIA's driver and lavapipe all
work. Devices are chosen as the wgpu renderer chooses adapters: the
compositor's GPU when it names one, then discrete, integrated, and a CPU
device such as lavapipe only when nothing else exists, reported through
`GpuSpecs::is_software_emulated`.

## Validation

In debug builds, `GPUI_VULKAN_VALIDATION=1` turns on the Khronos validation
layer (`VK_LAYER_KHRONOS_validation`), with synchronization validation, and
logs its messages at `warn`. If the layer isn't installed, a warning says so
and the renderer runs without it. Release builds never load it, whatever the
variable says.

In the crate's own tests, the debug messenger counts errors and each test fails
if the count isn't 0, so run them with validation on:

```sh
GPUI_VULKAN_VALIDATION=1 cargo test -p gpui_renderer_vulkan
# again on lavapipe
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json GPUI_VULKAN_VALIDATION=1 cargo test -p gpui_renderer_vulkan
# the platform with Vulkan, and the feature table
GPUI_VULKAN_VALIDATION=1 cargo test -p gpui_platform_linux --no-default-features --features wayland,vulkan
script/check-renderer-features
```

The window tests open a real Wayland window and print `skipped: no Wayland
session` without one. `tests/agree_with_wgpu.rs` draws each scene with both
renderers and requires the same pixels.

## Custom paint

`VulkanCustomPaint` is the Vulkan form of `WgpuCustomPaint`: wrap a
`VulkanCustomPainter` with `VulkanCustomPaint::new` and pass it to
`Window::paint_custom`. The names are shared with the Direct3D 12 renderer's
`D3D12CustomPaint`, and so are the rules below.

- `prepare(&self, &mut VulkanCustomPrepare)` runs once per frame for each
  painter in the scene, before the main pass, with the instance, physical
  device, device, queue family, a command buffer recording outside any pass,
  the targets, the viewport size, the allocator, and the frame slot and device
  generation.
- `paint(&self, vk::CommandBuffer, &VulkanCustomPaintInfo)` records draws into
  GPUI's main pass, at the primitive's place in the drawing order, with the
  scissor set to the visible bounds (clipped to the target, so never negative).
  The painter may replace the pipeline, descriptor sets and scissor; the
  renderer restores its own afterwards. It must not change the viewport, whose
  depth range places the primitive.
- A painter's pipeline is made for `VulkanCustomTargets`: chain
  `targets.rendering_info().create_info()` into its
  `vk::GraphicsPipelineCreateInfo`, use `targets.depth_stencil_state()`, and
  make viewport and scissor dynamic. The colour target is not sRGB.

Vulkan leaves to the application what wgpu hides, so the renderer promises
four things:

- **Frames in flight: 2.** While `prepare` runs for `frame_slot` (0 up to
  `frames_in_flight - 1`), the GPU has finished the last frame that used that
  slot. A painter that keeps one copy of its per-frame data per slot can write
  the current one without racing the GPU.
- **Lifetime.** The renderer holds a clone of every painter `Arc` it drew in a
  frame until that frame's fence has signalled, so a painter's `Drop` runs only
  once the GPU no longer uses its objects. A painter destroys its own objects
  in `Drop`.
- **Memory.** A painter allocates only from `VulkanCustomPrepare::allocator`,
  the device's one `gpu_allocator::vulkan::Allocator`, an
  `Arc<std::sync::Mutex<Allocator>>`, never with `vkAllocateMemory`. It keeps
  the handle to free its allocations in `Drop`.
- **Device loss.** `device_generation` changes whenever the renderer recovers
  from a lost device. A painter whose objects belong to an older generation
  drops them without destroying or freeing them, then rebuilds from the new
  device and allocator. The renderer never hands a painter an old device.

### Uploads

`VulkanCustomPrepare` has two upload calls, in DirectXTK12's `GraphicsMemory`
model:

```rust
unsafe fn write_buffer(&mut self, buffer: vk::Buffer, offset: vk::DeviceSize, data: &[u8]) -> anyhow::Result<()>;
unsafe fn write_image(&mut self, image: vk::Image, old_layout: vk::ImageLayout,
    subresource: vk::ImageSubresourceLayers, offset: vk::Offset3D, extent: vk::Extent3D,
    bytes_per_row: u32, data: &[u8]) -> anyhow::Result<()>;
```

Each copies `data` into the frame slot's upload area, grown when a frame needs
more, and records the copy between barriers into the frame's command buffer,
before the main pass. The barriers order the copy after every earlier
submission, so a painter may write a resource a frame still in flight reads:
that frame sees the old data, the next the new.

- `write_buffer` leaves the buffer readable by vertex input, index input and
  every shader stage. Buffers have no layout, so it takes no before-state.
- `write_image` leaves the subresource in `SHADER_READ_ONLY_OPTIMAL`.
  `old_layout` is the layout it is in now (`UNDEFINED` only when all of it is
  written). `data` holds whole rows, each `bytes_per_row` after the last, for
  every depth slice and array layer in turn.
- Both are `unsafe fn`: they record a copy with raw handles, offsets and a
  layout that the renderer can't check, so misuse is undefined behaviour. Their
  `# Safety` sections hold the caller's contract: the handle is a live object
  of `VulkanCustomPrepare::device`, made from its allocator or otherwise
  valid, kept until the GPU has finished the frame; it has `TRANSFER_DST`
  usage (and, for an image, an uncompressed format); the range or region lies
  inside it; `old_layout` is the layout the subresource is really in; and
  `bytes_per_row` holds whole texels covering the row. They can only be called
  during `prepare`, which lends the `VulkanCustomPrepare`. This is the one
  deliberate signature difference from the Direct3D 12 renderer, whose
  `write_buffer` and `write_image` stay safe: a COM resource reference is live
  by its type, the calls check the device, the range, whole rows and the
  format, and a wrong `state_before` is a GPU-side error, not undefined
  behaviour in Rust. A raw `vk::Buffer` or `vk::Image` carries none of that.
- They return `anyhow::Result<()>`: an upload can fail, for example when
  growing the area runs out of memory. The Direct3D 12 renderer's calls are
  to return the same.
- The public `command_buffer` field is valid only during `prepare`. The upload
  calls record into the frame's command buffer, kept privately, whatever a
  painter does to the field.

## Known limitations

- **SPIR-V 1.4, not Vulkan 1.3's 1.6.** naga 31 gives a function variable of
  struct type its struct's `Offset` decorations, which SPIR-V 1.5 and later
  forbid (VUID-StandaloneSpirv-None-10684); the validation layer rejects every
  module at 1.5 and 1.6. 1.4 is valid under Vulkan 1.3, and
  `the_device_accepts_every_shader_module` guards it. Move up when naga is
  fixed.
- **`write_image` records one copy region per row**, because the shared
  signature carries no format and so no texel size. It takes uncompressed
  formats only. One `vkCmdCopyBufferToImage` with a region per row is cheap; a
  format parameter could be added later, in both renderers.
- **NVIDIA 580.196.07 and Wayland instances.** Destroying a `VkInstance` that
  ever made a Wayland surface crashes the next `vkAcquireNextImageKHR`,
  `vkQueuePresentKHR` or `vkGetPhysicalDeviceSurfaceSupportKHR` of any other
  instance in the process (lavapipe is fine). The workaround: recovery from a
  lost device opens the new device on the same instance (`InstanceOwner` in
  `vulkan_context.rs`), so an application never destroys an instance while its
  windows live, and the crate's window tests run one at a time. A second
  Wayland `GpuContext` opened and dropped in one process would still crash
  there. The driver bug is still to be reported to NVIDIA; link the report
  beside the workaround once it is filed.
- **Recovery skips CPU devices** outside tests, as wgpu's recovery rejects CPU
  adapters. On a machine with only lavapipe, a real recovery fails until a
  hardware device appears.
- **A window resized to 0×0 kills the app with either renderer**, before any
  drawing: `set_size_and_scale` calls `wp_viewport.set_destination(0, 0)`,
  which the viewporter protocol rejects (`Protocol error 0 on object
  wp_viewport`). This is upstream's, not the patch's. The Vulkan path treats a
  zero-area window as nothing to present (`FrameLoop::NothingToPresent`), but
  that can't be reached through `resize` until the viewport call is fixed.
- Linux on Wayland only, by design: no X11 surface, and `gpui_renderer_vulkan`
  is built only for Linux and FreeBSD.
- GPU frame timing queries (`bench-support`) are not implemented.

## Moving to a new gpui release

`vulkan` sits on `custom-paint`, so it moves after it (CUSTOM_PAINT.md,
"Moving to a new gpui release"):

```sh
git rebase --onto custom-paint <old custom-paint> vulkan
```

Conflicts land in:

- `gpui_renderer_wgpu`'s `Cargo.toml` and crate root, and `cosmic_text_system.rs`
  (moved to `gpui_cosmic_text`): carry upstream's changes to the text system
  into the new crate;
- `gpui_platform_linux`'s windows and clients, which name `renderer::*`
  instead of wgpu's types;
- the features in `gpui_platform_linux`'s and `gpui_platform`'s `Cargo.toml`,
  and `Cargo.lock`.

Then:

1. Compare upstream's changes in `gpui_renderer_wgpu` with the copies marked
   `// From gpui_renderer_wgpu::` in `gpui_renderer_vulkan` and carry them
   over. The shaders need nothing: they are read from upstream's files.
2. Run the crate's tests with validation on, on a GPU and on lavapipe. The
   layout test checks the instance structs against naga's layout of the new
   WGSL, and `agree_with_wgpu` that both renderers still draw the same pixels.
3. Run `script/check-renderer-features`.
4. Merge the new `vulkan` into `renderers` (or rebuild `renderers` from the new
   `vulkan` and `d3d12`), resolving the manifest lines both touch once, there.
5. Regenerate the patch, below.

## The patch

`patches/vulkan.patch`, on `renderers`, is the whole of this branch's change
against `custom-paint`. Regenerate it on `renderers` after every change to
`vulkan`, and commit it:

```sh
git switch renderers
git merge vulkan
git diff custom-paint...vulkan > patches/vulkan.patch
```

It applies to a clean `custom-paint` with `git apply`.
