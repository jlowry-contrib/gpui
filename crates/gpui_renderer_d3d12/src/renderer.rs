//! The renderer: draws a GPUI [`Scene`] as `gpui_renderer_d3d11`'s `draw` does, the same
//! batches in the same order with the same depth use, recorded into a Direct3D 12 command
//! list.
//!
//! A frame flushes the atlas's pending uploads first, then writes every primitive kind's
//! instance data into the frame slot's upload area, where the shaders read it through root
//! SRVs. Each sprite batch writes its atlas texture's SRV into the slot's shader-visible
//! descriptor heap, sized before the frame for the scene's sprite batches.

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use gpu_allocator::{
    MemoryLocation,
    d3d12::{ResourceCategory, ResourceCreateDesc, ResourceStateOrBarrierLayout, ResourceType},
};
use gpui::{
    AtlasTextureId, DevicePixels, PaintedPath, PlatformAtlas, PrimitiveBatch, Scene, Size,
    WindowBackgroundAppearance, quad_depth, quad_depth_scale,
};
use windows::Win32::{
    Foundation::RECT,
    Graphics::{
        Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        Direct3D12::{
            D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0,
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VALUE, D3D12_DESCRIPTOR_HEAP_DESC,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12_VIEWPORT, ID3D12DescriptorHeap, ID3D12Device, ID3D12GraphicsCommandList,
            ID3D12PipelineState, ID3D12Resource,
        },
        Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
    },
};

use crate::{
    FontRenderingParams,
    atlas::{AtlasGpuTexture, D3D12Atlas},
    devices::Devices,
    frames::{FRAMES_IN_FLIGHT, FrameSlot, Frames},
    pipelines::{
        BATCH_PARAMS_VALUES, BatchParams, DEPTH_FORMAT, GLOBAL_PARAMS_VALUES, GlobalParams,
        Pipelines, RENDER_TARGET_FORMAT, ROOT_BATCH_PARAMS, ROOT_GLOBAL_PARAMS, ROOT_INSTANCES,
        ROOT_PATH_CURVES, ROOT_PATH_PAINTS, ROOT_SPRITE_TEXTURE,
    },
    resource::GpuResource,
    upload::{UploadArea, placed_footprint, subresource_index, transition},
};

/// The most instance data of one primitive kind a frame may hold, as Direct3D 11's
/// largest instance buffer.
const MAX_INSTANCE_BYTES: usize = 256 * 1024 * 1024;
/// Where instance data starts in the upload area.
const INSTANCE_ALIGNMENT: u64 = 256;
/// The sprite descriptors a frame slot's heap starts with, and returns to after a frame
/// that needed no more.
pub(crate) const INITIAL_SPRITE_DESCRIPTORS: u32 = 64;

/// Renders GPUI scenes with Direct3D 12.
///
/// It keeps two frames in flight and owns the only atlas that flushes into them (an
/// atlas records its uploads into one sequence of frames, so one atlas per sequence). A
/// failure to close, execute or signal a frame's command list is device loss: the atlas
/// has already marked that frame's tiles uploaded, so the device's resources, the
/// atlas's included, must be rebuilt before drawing again.
///
/// `Send`: it may be moved to, and draw from, another thread.
///
/// WARP has a bug here, not this crate: several threads each creating a device's objects,
/// drawing with pipeline states whose shaders differ, and dropping them, crash WARP with
/// an access violation inside `d3d10warp.dll`. Raw Direct3D 12 with none of this crate's
/// code does it (`tests/warp_threads.rs`, `short_rounds_with_eight_different_shaders`,
/// 5 crashes in 6 runs in the Windows 11 VM); with one shader for every thread it never
/// did. So renderers drawing different scenes on several threads at once may crash on
/// WARP; one at a time, or on one thread, they don't.
pub struct D3D12Renderer {
    // Dropped first: `Frames`' `Drop` waits for the GPU, so everything below, which a
    // frame may still use, outlives the frames that use it.
    frames: Frames,
    atlas: Arc<D3D12Atlas>,
    pipelines: Pipelines,
    /// Each slot's shader-visible heap of sprite texture SRVs.
    sprite_heaps: [Option<SpriteHeap>; FRAMES_IN_FLIGHT],
    /// The atlas textures the frame being recorded draws from, kept to its fence.
    frame_textures: Vec<Arc<AtlasGpuTexture>>,
    target: Target,
    /// The copy of the target `render_to_image` reads, made at its first call.
    readback: Option<Readback>,
    font_rendering_params: FontRenderingParams,
    width: u32,
    height: u32,
    devices: Devices,
}

impl D3D12Renderer {
    /// Creates a renderer drawing into its own `size` target, on the hardware
    /// Direct3D 12 adapter DXGI prefers for high performance, or on WARP when there is none.
    #[cfg(feature = "test-support")]
    pub fn new_headless(
        size: Size<DevicePixels>,
        font_params: FontRenderingParams,
    ) -> Result<Self> {
        let devices = Devices::new(0).context("Creating the Direct3D 12 device")?;
        Self::new(devices, size, font_params)
    }

    fn new(
        devices: Devices,
        size: Size<DevicePixels>,
        font_rendering_params: FontRenderingParams,
    ) -> Result<Self> {
        let dimension = |value: i32| u32::try_from(value).ok().filter(|&value| value > 0);
        let (width, height) = dimension(size.width.0)
            .zip(dimension(size.height.0))
            .with_context(|| format!("a target of {} × {} pixels", size.width.0, size.height.0))?;
        let frames = Frames::new(&devices).context("Creating the frames")?;
        let atlas = Arc::new(D3D12Atlas::new(&devices));
        let pipelines = Pipelines::new(&devices.device).context("Creating the pipelines")?;
        let target = Target::new(&devices, width, height).context("Creating the target")?;
        Ok(Self {
            frames,
            atlas,
            pipelines,
            sprite_heaps: Default::default(),
            frame_textures: Vec::new(),
            target,
            readback: None,
            font_rendering_params,
            width,
            height,
            devices,
        })
    }

    /// Returns the atlas used to store sprites for this renderer.
    pub fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    /// Renders `scene` into the target and reads it back, without presenting: the
    /// target's pixels as RGBA, as `gpui_renderer_d3d11`'s `render_to_image`.
    #[cfg(feature = "test-support")]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        if self.readback.is_none() {
            self.readback = Some(Readback::new(&self.devices, self.target.color.resource())?);
        }
        self.render(scene, background_appearance, true)?;
        self.frames.wait_idle()?;
        // A removed device completes every fence without running the frame, which would
        // leave the readback buffer as it was.
        // SAFETY: plain COM call on a valid device.
        unsafe { self.devices.device.GetDeviceRemovedReason() }
            .context("The Direct3D 12 device was removed")?;
        let readback = self.readback.as_ref().context("the readback buffer")?;
        let mut pixels = readback.read(self.width, self.height)?;
        // The target is BGRA; `RgbaImage` is RGBA.
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        image::RgbaImage::from_raw(self.width, self.height, pixels)
            .context("Building an image of the target")
    }

    /// The name of the adapter the renderer draws on, as DXGI gives it.
    #[cfg(feature = "test-support")]
    pub fn adapter_name(&self) -> String {
        self.devices.info.name.clone()
    }

    /// The errors the Direct3D 12 debug layer has recorded on the device. Empty when the
    /// debug layer is absent (Graphics Tools not installed) or in release builds.
    #[cfg(feature = "test-support")]
    pub fn debug_layer_errors(&self) -> Vec<String> {
        self.devices.debug_layer_errors()
    }

    /// Records and submits one frame drawing `scene`, followed, when `read_back` and a
    /// readback buffer exists, by a copy of the target into it.
    ///
    /// The frame is submitted even when recording fails part way, so the atlas uploads
    /// it recorded run; the recording error is returned first.
    fn render(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
        read_back: bool,
    ) -> Result<()> {
        let slot = self.frames.begin()?;
        let recorded = self.record(slot, scene, background_appearance, read_back);
        let textures = std::mem::take(&mut self.frame_textures);
        if !textures.is_empty() {
            self.frames.defer_release(Box::new(textures));
        }
        let submitted = self.frames.submit(&self.devices.queue);
        recorded?;
        submitted.context("Submitting the frame")?;
        Ok(())
    }

    fn record(
        &mut self,
        slot: FrameSlot,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
        read_back: bool,
    ) -> Result<()> {
        self.atlas
            .flush(&mut self.frames)
            .context("Uploading atlas tiles")?;
        self.prepare_sprite_heap(slot, sprite_batch_count(scene))?;
        let instances = {
            let (_, area) = self.frames.recording();
            Instances::upload(area, scene)?
        };
        let list = self.frames.command_list().clone();
        let heap = self.sprite_heaps[slot.0]
            .as_mut()
            .context("the frame's sprite heap")?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = self.font_rendering_params;
        let globals = GlobalParams {
            gamma_ratios,
            viewport_size: [self.width as f32, self.height as f32],
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr: is_bgr.into(),
            depth_scale,
            _pad: [0; 2],
        };
        let clear_color = match background_appearance {
            WindowBackgroundAppearance::Opaque => [1.0f32; 4],
            _ => [0.0f32; 4],
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: i32::try_from(self.width)?,
            bottom: i32::try_from(self.height)?,
        };
        // SAFETY: the list is recording; the root signature, heap, globals and target
        // descriptors are valid for the calls, and the heap is kept by its slot until the
        // frame's fence.
        unsafe {
            list.SetGraphicsRootSignature(&self.pipelines.root_signature);
            list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.SetGraphicsRoot32BitConstants(
                ROOT_GLOBAL_PARAMS,
                GLOBAL_PARAMS_VALUES,
                (&raw const globals).cast(),
                0,
            );
            list.RSSetScissorRects(&[scissor]);
            list.OMSetRenderTargets(1, Some(&self.target.rtv), false, Some(&self.target.dsv));
            list.ClearRenderTargetView(self.target.rtv, &clear_color, None);
            list.ClearDepthStencilView(self.target.dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            if instances.path_tiles != 0 {
                list.SetGraphicsRootShaderResourceView(ROOT_PATH_CURVES, instances.path_curves);
                list.SetGraphicsRootShaderResourceView(ROOT_PATH_PAINTS, instances.path_paints);
            }
        }
        let mut recorder = Recorder {
            list: &list,
            device: &self.devices.device,
            pipelines: &self.pipelines,
            atlas: &self.atlas,
            heap,
            textures: &mut self.frame_textures,
            width: self.width as f32,
            height: self.height as f32,
        };
        recorder.draw_scene(scene, &instances, depth_scale)?;

        if read_back && let Some(readback) = &self.readback {
            readback.record_copy(&list, self.target.color.resource());
        }
        Ok(())
    }

    /// Gives `slot` a sprite heap of [`sprite_heap_capacity`] descriptors for `needed`
    /// sprite batches, and empties it.
    fn prepare_sprite_heap(&mut self, slot: FrameSlot, needed: u32) -> Result<()> {
        let current = self.sprite_heaps[slot.0].as_ref().map(|heap| heap.capacity);
        let capacity = sprite_heap_capacity(current, needed);
        if current != Some(capacity) {
            let heap = SpriteHeap::new(&self.devices.device, capacity)?;
            // The slot's last frame has finished (`Frames::begin` waited for it); kept to
            // this frame's fence all the same.
            if let Some(old) = self.sprite_heaps[slot.0].replace(heap) {
                self.frames.defer_release(Box::new(old.heap));
            }
        }
        if let Some(heap) = self.sprite_heaps[slot.0].as_mut() {
            heap.used = 0;
        }
        Ok(())
    }

    /// The capacity of `slot`'s sprite heap, 0 before its first frame.
    #[cfg(test)]
    pub(crate) fn sprite_heap_capacity(&self, slot: FrameSlot) -> u32 {
        self.sprite_heaps[slot.0]
            .as_ref()
            .map_or(0, |heap| heap.capacity)
    }
}

/// The descriptors a slot's sprite heap holds for a frame of `needed` sprite batches,
/// given its `current` capacity: [`INITIAL_SPRITE_DESCRIPTORS`] when that is enough,
/// otherwise the current capacity if it is enough, otherwise the larger of `needed` and
/// twice the current capacity. So it grows as the upload area does and returns to its
/// first size after a frame that did not need more.
pub(crate) fn sprite_heap_capacity(current: Option<u32>, needed: u32) -> u32 {
    if needed <= INITIAL_SPRITE_DESCRIPTORS {
        return INITIAL_SPRITE_DESCRIPTORS;
    }
    match current {
        Some(current) if current >= needed => current,
        current => needed.max(current.unwrap_or(0).saturating_mul(2)),
    }
}

/// How many sprite batches `scene` draws: one SRV each.
fn sprite_batch_count(scene: &Scene) -> u32 {
    let count = scene
        .batches()
        .filter(|batch| match batch {
            PrimitiveBatch::MonochromeSprites { range, .. }
            | PrimitiveBatch::SubpixelSprites { range, .. }
            | PrimitiveBatch::PolychromeSprites { range, .. } => !range.is_empty(),
            _ => false,
        })
        .count();
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The GPU addresses of a frame's instance data in its upload area, 0 for a kind the
/// scene lacks.
struct Instances {
    shadows: u64,
    quads: u64,
    path_tiles: u64,
    path_curves: u64,
    path_paints: u64,
    underlines: u64,
    monochrome_sprites: u64,
    subpixel_sprites: u64,
    polychrome_sprites: u64,
}

impl Instances {
    /// Writes every kind's instances of `scene` into `area`.
    fn upload(area: &mut UploadArea, scene: &Scene) -> Result<Self> {
        let (mut path_tiles, mut path_curves, mut path_paints) = (0, 0, 0);
        if !scene.paths.is_empty() {
            let mut paints = Vec::with_capacity(scene.paths.len());
            let mut curves = Vec::new();
            let mut tiles = Vec::new();
            for path in &scene.paths {
                path.append_to(&mut paints, &mut curves, &mut tiles);
            }
            path_tiles = write_instances(area, "path tile", &tiles)?;
            path_curves = write_instances(area, "path curve", &curves)?;
            path_paints = write_instances(area, "path paint", &paints)?;
        }
        Ok(Self {
            shadows: write_instances(area, "shadow", &scene.shadows)?,
            quads: write_instances(area, "quad", &scene.quads)?,
            path_tiles,
            path_curves,
            path_paints,
            underlines: write_instances(area, "underline", &scene.underlines)?,
            monochrome_sprites: write_instances(
                area,
                "monochrome sprite",
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: write_instances(area, "subpixel sprite", &scene.subpixel_sprites)?,
            polychrome_sprites: write_instances(
                area,
                "polychrome sprite",
                &scene.polychrome_sprites,
            )?,
        })
    }
}

/// Copies `data` into the upload area and returns its GPU address, or 0 for no data.
fn write_instances<T: Copy>(area: &mut UploadArea, label: &str, data: &[T]) -> Result<u64> {
    if data.is_empty() {
        return Ok(0);
    }
    let size = size_of_val(data);
    ensure!(
        size <= MAX_INSTANCE_BYTES,
        "scene too large: {} {label} instances take {size} bytes, above the maximum of \
         {MAX_INSTANCE_BYTES}",
        data.len()
    );
    let (buffer, offset, mapped) = area
        .allocate(size as u64, INSTANCE_ALIGNMENT)
        .with_context(|| format!("Uploading {} {label} instances", data.len()))?;
    // SAFETY: `allocate` reserved `size` bytes at `mapped` for this caller; `data` is
    // plain `repr(C)` scene data, copied as bytes.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), mapped, size) };
    // SAFETY: plain COM call on a valid buffer.
    Ok(unsafe { buffer.GetGPUVirtualAddress() } + offset)
}

/// What recording a frame's batches borrows.
struct Recorder<'a> {
    list: &'a ID3D12GraphicsCommandList,
    device: &'a ID3D12Device,
    pipelines: &'a Pipelines,
    atlas: &'a D3D12Atlas,
    heap: &'a mut SpriteHeap,
    textures: &'a mut Vec<Arc<AtlasGpuTexture>>,
    width: f32,
    height: f32,
}

impl Recorder<'_> {
    /// Records `scene`'s batches as `gpui_renderer_d3d11`'s `render`: the opaque quads
    /// front to back first, writing depth, then every batch in order, quads at their own
    /// depth and every other batch at the depth of the quads drawn before it.
    fn draw_scene(&mut self, scene: &Scene, instances: &Instances, depth_scale: f32) -> Result<()> {
        let pipelines = self.pipelines;
        if !scene.quads.is_empty() {
            self.set_depth_range(0.0, 1.0);
            // The vertex shader counts down from the last quad and drops all but opaque
            // rectangles.
            let count = scene.quads.len();
            self.draw(&pipelines.opaque_quad, instances.quads, count - 1, count)?;
        }

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            if matches!(&batch, PrimitiveBatch::Quads(_)) {
                self.set_depth_range(0.0, 1.0);
            } else {
                let depth = quad_depth(quad_cursor, depth_scale);
                self.set_depth_range(depth, depth);
            }
            match batch {
                PrimitiveBatch::Shadows(range) => self.draw(
                    &pipelines.shadow,
                    instances.shadows,
                    range.start,
                    range.len(),
                ),
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += u32::try_from(range.len())?;
                    self.draw(&pipelines.quad, instances.quads, range.start, range.len())
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw(
                        &pipelines.path_tile,
                        instances.path_tiles,
                        tiles_start,
                        path_tile_cursor - tiles_start,
                    )
                }
                PrimitiveBatch::Underlines(range) => self.draw(
                    &pipelines.underline,
                    instances.underlines,
                    range.start,
                    range.len(),
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self.draw_sprites(
                    &pipelines.monochrome_sprite,
                    instances.monochrome_sprites,
                    texture_id,
                    range.start,
                    range.len(),
                ),
                PrimitiveBatch::SubpixelSprites { texture_id, range } => self.draw_sprites(
                    &pipelines.subpixel_sprite,
                    instances.subpixel_sprites,
                    texture_id,
                    range.start,
                    range.len(),
                ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self.draw_sprites(
                    &pipelines.polychrome_sprite,
                    instances.polychrome_sprites,
                    texture_id,
                    range.start,
                    range.len(),
                ),
                // Surfaces are macOS's; custom paint comes with the custom paint API;
                // native views are only composited on macOS.
                PrimitiveBatch::Surfaces(_)
                | PrimitiveBatch::Customs(_)
                | PrimitiveBatch::NativeViews(_) => Ok(()),
            }
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} mono, \
                     {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }
        Ok(())
    }

    /// Sets the viewport over the whole target with depths `minimum` to `maximum`; equal
    /// ends collapse every shader depth to that value.
    fn set_depth_range(&self, minimum: f32, maximum: f32) {
        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: self.width,
            Height: self.height,
            MinDepth: minimum,
            MaxDepth: maximum,
        };
        // SAFETY: plain call on a recording list.
        unsafe { self.list.RSSetViewports(&[viewport]) };
    }

    /// Draws instances `start..start + count` of the instance data at `instances`, a quad
    /// (four strip vertices) each.
    fn draw(
        &self,
        pipeline: &ID3D12PipelineState,
        instances: u64,
        start: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(
            instances != 0,
            "a batch of instances that were not uploaded"
        );
        let batch = BatchParams {
            start_index: u32::try_from(start).context("the first instance")?,
            _pad: [0; 3],
        };
        let count = u32::try_from(count).context("the instance count")?;
        // SAFETY: the list is recording with the root signature `pipeline` was made for;
        // `instances` is in the frame's upload area, which lives to the frame's fence.
        unsafe {
            self.list.SetPipelineState(pipeline);
            self.list
                .SetGraphicsRootShaderResourceView(ROOT_INSTANCES, instances);
            self.list.SetGraphicsRoot32BitConstants(
                ROOT_BATCH_PARAMS,
                BATCH_PARAMS_VALUES,
                (&raw const batch).cast(),
                0,
            );
            self.list.DrawInstanced(4, count, 0, 0);
        }
        Ok(())
    }

    /// Draws a sprite batch from the atlas texture `texture_id`, skipped when that texture
    /// has left the atlas (a replayed paint from before its image was dropped).
    fn draw_sprites(
        &mut self,
        pipeline: &ID3D12PipelineState,
        instances: u64,
        texture_id: AtlasTextureId,
        start: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let Some(texture) = self.atlas.texture(texture_id) else {
            return Ok(());
        };
        let table = self.heap.push(self.device, texture.resource())?;
        // SAFETY: `table` is in the heap set on this list.
        unsafe {
            self.list
                .SetGraphicsRootDescriptorTable(ROOT_SPRITE_TEXTURE, table)
        };
        self.textures.push(texture);
        self.draw(pipeline, instances, start, count)
    }
}

/// A frame slot's shader-visible heap of sprite texture SRVs, filled from the start each
/// frame.
struct SpriteHeap {
    heap: ID3D12DescriptorHeap,
    capacity: u32,
    used: u32,
    cpu_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    gpu_start: D3D12_GPU_DESCRIPTOR_HANDLE,
    increment: u32,
}

impl SpriteHeap {
    fn new(device: &ID3D12Device, capacity: u32) -> Result<Self> {
        let heap = descriptor_heap(
            device,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            capacity,
            true,
        )
        .with_context(|| format!("Creating a heap of {capacity} sprite descriptors"))?;
        // SAFETY: plain COM calls on a valid device and shader-visible heap.
        let (cpu_start, gpu_start, increment) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart(),
                heap.GetGPUDescriptorHandleForHeapStart(),
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            )
        };
        Ok(Self {
            heap,
            capacity,
            used: 0,
            cpu_start,
            gpu_start,
            increment,
        })
    }

    /// Writes a full-resource SRV of `texture` into the next free descriptor and returns
    /// its GPU handle. Fails, writing nothing, when the heap is full.
    fn push(
        &mut self,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
    ) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE> {
        ensure!(
            self.used < self.capacity,
            "the sprite heap's {} descriptors are all used",
            self.capacity
        );
        let offset = self.used * self.increment;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_start.ptr + offset as usize,
        };
        // SAFETY: `cpu` is descriptor `used` of this heap, below its capacity; no frame
        // the GPU still runs reads it (the slot's last frame has finished).
        unsafe { device.CreateShaderResourceView(texture, None, cpu) };
        self.used += 1;
        Ok(D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_start.ptr + u64::from(offset),
        })
    }
}

fn descriptor_heap(
    device: &ID3D12Device,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    count: u32,
    shader_visible: bool,
) -> Result<ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: kind,
        NumDescriptors: count,
        Flags: if shader_visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        },
        NodeMask: 0,
    };
    // SAFETY: `desc` is a valid heap description for the call's duration.
    unsafe { device.CreateDescriptorHeap(&desc) }.context("Creating a descriptor heap")
}

fn texture_desc(
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: width.into(),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    }
}

fn create_resource(
    devices: &Devices,
    name: &str,
    location: MemoryLocation,
    category: ResourceCategory,
    desc: &D3D12_RESOURCE_DESC,
    clear_value: Option<&D3D12_CLEAR_VALUE>,
    state: D3D12_RESOURCE_STATES,
) -> Result<GpuResource> {
    GpuResource::new(
        &devices.allocator,
        &ResourceCreateDesc {
            name,
            memory_location: location,
            resource_category: category,
            resource_desc: desc,
            castable_formats: &[],
            clear_value,
            initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(state),
            resource_type: &ResourceType::Placed,
        },
    )
}

/// The color target and depth buffer a frame draws into. Between frames the color target
/// is in `RENDER_TARGET` and the depth buffer in `DEPTH_WRITE`.
struct Target {
    color: GpuResource,
    _depth: GpuResource,
    _rtv_heap: ID3D12DescriptorHeap,
    _dsv_heap: ID3D12DescriptorHeap,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl Target {
    fn new(devices: &Devices, width: u32, height: u32) -> Result<Self> {
        let device = &devices.device;
        let color = create_resource(
            devices,
            "render target",
            MemoryLocation::GpuOnly,
            ResourceCategory::RtvDsvTexture,
            &texture_desc(
                width,
                height,
                RENDER_TARGET_FORMAT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            None,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )?;
        let depth_clear = D3D12_CLEAR_VALUE {
            Format: DEPTH_FORMAT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                    Depth: 0.0,
                    Stencil: 0,
                },
            },
        };
        let depth = create_resource(
            devices,
            "depth buffer",
            MemoryLocation::GpuOnly,
            ResourceCategory::RtvDsvTexture,
            &texture_desc(
                width,
                height,
                DEPTH_FORMAT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            ),
            Some(&depth_clear),
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        )?;
        let rtv_heap = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false)?;
        let dsv_heap = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false)?;
        // SAFETY: plain COM calls; each view is written to its own one-descriptor heap.
        let (rtv, dsv) = unsafe {
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(color.resource(), None, rtv);
            device.CreateDepthStencilView(depth.resource(), None, dsv);
            (rtv, dsv)
        };
        Ok(Self {
            color,
            _depth: depth,
            _rtv_heap: rtv_heap,
            _dsv_heap: dsv_heap,
            rtv,
            dsv,
        })
    }
}

/// A CPU-readable buffer for a copy of the color target, in the GPU's row layout.
struct Readback {
    buffer: GpuResource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    size: u64,
}

impl Readback {
    fn new(devices: &Devices, color: &ID3D12Resource) -> Result<Self> {
        // SAFETY: plain COM call on a valid resource.
        let desc = unsafe { color.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut size = 0u64;
        // SAFETY: `desc` describes one subresource; the outputs are sized for it.
        unsafe {
            devices.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut size),
            );
        }
        let buffer_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let buffer = create_resource(
            devices,
            "readback buffer",
            MemoryLocation::GpuToCpu,
            ResourceCategory::Buffer,
            &buffer_desc,
            None,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        Ok(Self {
            buffer,
            footprint,
            size,
        })
    }

    /// Records a copy of `color`, in `RENDER_TARGET`, into the buffer, leaving it in
    /// `RENDER_TARGET`.
    fn record_copy(&self, list: &ID3D12GraphicsCommandList, color: &ID3D12Resource) {
        // SAFETY: the list is recording; the barriers and copy locations borrow `color`
        // and the buffer only for these calls (the helpers' contract).
        unsafe {
            list.ResourceBarrier(&[transition(
                color,
                0,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &placed_footprint(self.buffer.resource(), self.footprint),
                0,
                0,
                0,
                &subresource_index(color, 0),
                None,
            );
            list.ResourceBarrier(&[transition(
                color,
                0,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
        }
    }

    /// The copied pixels, `width` × `height` of 4 bytes, rows tightly packed. Only once
    /// the frame that copied has finished.
    fn read(&self, width: u32, height: u32) -> Result<Vec<u8>> {
        let row_bytes = width as usize * 4;
        let pitch = self.footprint.Footprint.RowPitch as usize;
        ensure!(
            pitch >= row_bytes
                && (pitch * (height as usize).saturating_sub(1) + row_bytes) as u64 <= self.size,
            "the readback buffer does not hold {width} × {height} pixels"
        );
        let resource = self.buffer.resource();
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: self.size as usize,
        };
        // SAFETY: a readback buffer may be mapped; the range is the whole buffer.
        unsafe { resource.Map(0, Some(&range), Some(&mut data)) }
            .context("Mapping the readback buffer")?;
        let mut pixels = vec![0u8; row_bytes * height as usize];
        let source = data.cast::<u8>().cast_const();
        for row in 0..height as usize {
            // SAFETY: the mapping holds `size` bytes, which covers every row at `pitch`
            // (checked above); `pixels` holds `height` rows of `row_bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.add(row * pitch),
                    pixels.as_mut_ptr().add(row * row_bytes),
                    row_bytes,
                );
            }
        }
        // SAFETY: mapped above; the empty range says the CPU wrote nothing.
        unsafe { resource.Unmap(0, Some(&D3D12_RANGE::default())) };
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each instance buffer's element in the shaders, as reflection gives it, is the size
    /// of the Rust type uploaded into it. Root SRVs aren't bounds-checked: a larger HLSL
    /// element would read past the end of the uploaded data.
    #[test]
    fn instance_strides_match_the_shaders() {
        use crate::shaders::{ShaderModule, ShaderStage, shader_bytes};
        use windows::Win32::Graphics::Direct3D::Fxc::D3DReflect;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_SHADER_BUFFER_DESC, ID3D12ShaderReflection,
        };
        use windows::core::Interface as _;

        fn element_size(module: ShaderModule, buffer: &str) -> Option<u32> {
            let name = std::ffi::CString::new(buffer).unwrap();
            [ShaderStage::Vertex, ShaderStage::Pixel]
                .into_iter()
                .find_map(|stage| {
                    let bytes = shader_bytes(module, stage);
                    let mut reflection: Option<ID3D12ShaderReflection> = None;
                    let mut desc = D3D12_SHADER_BUFFER_DESC::default();
                    // SAFETY: `bytes` is compiled shader code; the reflection object
                    // receives the result and lives across the calls on it.
                    unsafe {
                        D3DReflect(
                            bytes.as_ptr().cast(),
                            bytes.len(),
                            &ID3D12ShaderReflection::IID,
                            (&raw mut reflection).cast(),
                        )
                        .unwrap();
                        let buffer = reflection
                            .unwrap()
                            .GetConstantBufferByName(windows::core::PCSTR(name.as_ptr().cast()))?;
                        buffer.GetDesc(&mut desc).ok()?;
                    }
                    Some(desc.Size)
                })
        }

        let size = |bytes: usize| Some(u32::try_from(bytes).unwrap());
        let cases = [
            (ShaderModule::Quad, "quads", size(size_of::<gpui::Quad>())),
            (
                ShaderModule::OpaqueQuad,
                "quads",
                size(size_of::<gpui::Quad>()),
            ),
            (
                ShaderModule::Shadow,
                "shadows",
                size(size_of::<gpui::Shadow>()),
            ),
            (
                ShaderModule::PathTile,
                "path_tiles",
                size(size_of::<gpui::PathTile>()),
            ),
            (
                ShaderModule::PathTile,
                "path_curves",
                size(size_of::<gpui::PathCurve>()),
            ),
            (
                ShaderModule::PathTile,
                "path_paints",
                size(size_of::<gpui::PathPaint>()),
            ),
            (
                ShaderModule::Underline,
                "underlines",
                size(size_of::<gpui::Underline>()),
            ),
            (
                ShaderModule::MonochromeSprite,
                "mono_sprites",
                size(size_of::<gpui::MonochromeSprite>()),
            ),
            (
                ShaderModule::SubpixelSprite,
                "mono_sprites",
                size(size_of::<gpui::SubpixelSprite>()),
            ),
            (
                ShaderModule::PolychromeSprite,
                "poly_sprites",
                size(size_of::<gpui::PolychromeSprite>()),
            ),
        ];
        let mismatches: Vec<String> = cases
            .iter()
            .filter_map(|&(module, buffer, rust)| {
                let hlsl = element_size(module, buffer);
                (hlsl != rust).then(|| {
                    format!("{module:?} {buffer}: HLSL {hlsl:?} bytes, Rust {rust:?} bytes")
                })
            })
            .collect();
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[test]
    fn sprite_heap_grows_to_fit_and_returns_to_its_first_size() {
        let initial = INITIAL_SPRITE_DESCRIPTORS;
        assert_eq!(sprite_heap_capacity(None, 0), initial);
        assert_eq!(sprite_heap_capacity(None, initial), initial);
        assert_eq!(
            sprite_heap_capacity(Some(initial), initial + 1),
            2 * initial
        );
        assert_eq!(
            sprite_heap_capacity(Some(initial), 5 * initial),
            5 * initial
        );
        assert_eq!(
            sprite_heap_capacity(Some(4 * initial), 3 * initial),
            4 * initial
        );
        assert_eq!(sprite_heap_capacity(Some(4 * initial), 2), initial);
        assert_eq!(sprite_heap_capacity(None, initial + 1), initial + 1);
    }

    #[cfg(feature = "test-support")]
    mod headless {
        use std::borrow::Cow;

        use gpui::{
            AtlasKey, Bounds, ContentMask, Corners, Edges, FontId, GlyphId, Hsla, MonochromeSprite,
            Point, Quad, RenderGlyphParams, ScaledPixels, SpriteAnimationId, TransformationMatrix,
        };

        use super::*;

        fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
            Bounds {
                origin: Point {
                    x: x.into(),
                    y: y.into(),
                },
                size: Size {
                    width: width.into(),
                    height: height.into(),
                },
            }
        }

        /// Keeps these tests' renderers to one at a time, from creation to drop: WARP
        /// crashes when threads draw with different shaders at once (see
        /// `D3D12Renderer` and `tests/warp_threads.rs`).
        static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

        fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
            ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        fn renderer() -> D3D12Renderer {
            let devices = Devices::new_warp(0).unwrap();
            let params = FontRenderingParams {
                gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
                grayscale_enhanced_contrast: 1.0,
                subpixel_enhanced_contrast: 0.5,
                is_bgr: false,
            };
            let size = Size {
                width: DevicePixels(256),
                height: DevicePixels(192),
            };
            D3D12Renderer::new(devices, size, params).unwrap()
        }

        /// `layers` layers of monochrome sprites over 200 cells, each over a one-pixel
        /// opaque quad of the layer before: `layers` sprite batches.
        fn layered_glyphs(atlas: &Arc<dyn PlatformAtlas>, layers: u32) -> Scene {
            let tile = atlas
                .get_or_insert_with(
                    AtlasKey::Glyph(RenderGlyphParams {
                        font_id: FontId(0),
                        glyph_id: GlyphId(1),
                        font_size: gpui::px(16.0),
                        subpixel_variant: Point::default(),
                        scale_factor: 1.0,
                        is_emoji: false,
                        subpixel_rendering: false,
                        dilation: 0,
                    }),
                    &mut || {
                        Ok(Some((
                            Size {
                                width: DevicePixels(8),
                                height: DevicePixels(12),
                            },
                            Cow::Owned(vec![255; 96]),
                        )))
                    },
                )
                .unwrap()
                .unwrap();
            let whole = ContentMask {
                bounds: rect(0.0, 0.0, 256.0, 192.0),
            };
            let cells = (0..10).flat_map(|row| {
                (0..20).map(move |column| (8.0 + column as f32 * 12.0, 8.0 + row as f32 * 17.0))
            });
            let mut scene = Scene::default();
            for layer in 0..layers {
                let color = Hsla {
                    h: layer as f32 / layers as f32,
                    s: 0.8,
                    l: 0.45,
                    a: 1.0,
                };
                for (x, y) in cells.clone() {
                    scene.insert_primitive(MonochromeSprite {
                        order: 0,
                        animation: SpriteAnimationId::NONE,
                        tile,
                        bounds: rect(x, y, 8.0, 12.0),
                        content_mask: whole,
                        color,
                        transformation: TransformationMatrix::unit(),
                    });
                }
                let (dx, dy) = ((layer % 8) as f32, (layer / 8 % 12) as f32);
                for (x, y) in cells.clone() {
                    scene.insert_primitive(Quad {
                        order: 0,
                        border_style: Default::default(),
                        bounds: rect(x + dx, y + dy, 1.0, 1.0),
                        content_mask: whole,
                        background: gpui::black().into(),
                        border_color: Default::default(),
                        corner_radii: Corners::default(),
                        border_widths: Edges::default(),
                    });
                }
            }
            scene.finish();
            scene
        }

        #[test]
        fn a_frame_larger_than_the_heap_and_upload_area_grows_both_then_they_shrink() {
            let _one = one_at_a_time();
            let mut renderer = renderer();
            let atlas = renderer.sprite_atlas();
            let big = layered_glyphs(&atlas, 100);
            assert_eq!(big.monochrome_sprites.len(), 20_000);
            assert_eq!(sprite_batch_count(&big), 100);
            renderer
                .render_to_image(&big, WindowBackgroundAppearance::Opaque)
                .unwrap();
            // Slot 0's first heap, made for this frame: exactly its 100 batches.
            assert_eq!(renderer.sprite_heap_capacity(FrameSlot(0)), 100);
            assert!(
                renderer.frames.upload_page_count(FrameSlot(0)) > 1,
                "the upload area did not grow"
            );

            // Slot 0's upload area lets its extra pages go at the begin after a frame that
            // did not need them: slot 0 runs the big scene, then the small one twice.
            let small = layered_glyphs(&atlas, 2);
            for _ in 0..4 {
                renderer
                    .render_to_image(&small, WindowBackgroundAppearance::Opaque)
                    .unwrap();
            }
            // Slot 0 ran the small scene last.
            assert_eq!(
                renderer.sprite_heap_capacity(FrameSlot(0)),
                INITIAL_SPRITE_DESCRIPTORS
            );
            assert_eq!(renderer.frames.upload_page_count(FrameSlot(0)), 1);
            assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
        }

        /// gpu-allocator's default blocks (256 MiB of device memory a heap kind) ran the
        /// VM out of memory with eight renderers on WARP; sixteen now fit.
        #[test]
        fn sixteen_renderers_fit_in_memory_at_once() {
            let _one = one_at_a_time();
            let mut renderers: Vec<D3D12Renderer> = (0..16).map(|_| renderer()).collect();
            for renderer in &mut renderers {
                let image = renderer
                    .render_to_image(&Scene::default(), WindowBackgroundAppearance::Opaque)
                    .unwrap();
                assert!(image.pixels().all(|pixel| pixel.0 == [255; 4]));
            }
        }

        #[test]
        fn an_empty_scene_clears_to_the_background() {
            let _one = one_at_a_time();
            let mut renderer = renderer();
            let opaque = renderer
                .render_to_image(&Scene::default(), WindowBackgroundAppearance::Opaque)
                .unwrap();
            assert!(opaque.pixels().all(|pixel| pixel.0 == [255; 4]));
            let transparent = renderer
                .render_to_image(&Scene::default(), WindowBackgroundAppearance::Transparent)
                .unwrap();
            assert!(transparent.pixels().all(|pixel| pixel.0 == [0; 4]));
            assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
        }
    }
}
