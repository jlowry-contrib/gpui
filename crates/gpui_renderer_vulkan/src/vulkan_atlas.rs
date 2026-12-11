//! The sprite atlas: glyphs, SVGs and images packed into Vulkan images, ported from
//! `gpui_renderer_wgpu::wgpu_atlas`. The same texture kinds, packing (`etagere`), eviction,
//! generations and BGRA swizzle; every upload goes through the frame slot's
//! `UploadArea::write_image`, recorded by `before_frame`.
//!
//! An image that is removed or cleared away may still be sampled by a frame in flight.
//! It is destroyed only after the fence of the next frame `before_frame` records, which
//! (by queue order) comes after every frame that could sample it.
use anyhow::{Context as _, Result, bail};
use ash::vk;
use etagere::{AtlasAllocator, size2};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureList, AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size, TileId,
};
use gpui_util::collections::FxHashMap;
use parking_lot::Mutex;
use std::{borrow::Cow, ops, sync::Arc, sync::PoisonError};

use crate::VulkanContext;
use crate::upload::UploadArea;

// From gpui_renderer_wgpu::wgpu_atlas::DEFAULT_ATLAS_SIZE
const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

// From gpui_renderer_wgpu::wgpu_atlas::DEDICATED_TEXTURE_THRESHOLD
const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
// From gpui_renderer_wgpu::wgpu_atlas::MAX_PACKED_TILES_PER_TEXTURE
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

/// The name of every allocation the atlas makes, as the allocator's reports show it.
const ATLAS_ALLOCATION_NAME: &str = "gpui atlas";

/// What an atlas image's format must support with optimal tiling: sampling, uploads, the
/// clear of a new image, and copies out (tests read pages back).
const ATLAS_FORMAT_FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
    vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_DST.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_SRC.as_raw(),
);

// From gpui_renderer_wgpu::wgpu_atlas::is_dedicated_size
fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

// From gpui_renderer_wgpu::wgpu_atlas::device_size_to_etagere
fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    size2(size.width.0, size.height.0)
}

// From gpui_renderer_wgpu::wgpu_atlas::etagere_point_to_device
fn etagere_point_to_device(point: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels(point.x),
        y: DevicePixels(point.y),
    }
}

/// The sprite atlas of a renderer: `PlatformAtlas` over Vulkan images.
pub struct VulkanAtlas {
    state: Mutex<AtlasState<VulkanAtlasTextures>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

// From gpui_renderer_wgpu::wgpu_atlas::PendingUpload
struct PendingUpload {
    bounds: Bounds<DevicePixels>,
    data: Vec<u8>,
}

struct VulkanAtlasTextures {
    device: ash::Device,
    /// `None` once the renderer has released the atlas (`release_textures`): the atlas then
    /// holds nothing of the device, so the context can be destroyed while a window still
    /// keeps the atlas. `handle_device_lost` attaches it to a device again.
    allocator: Option<Arc<std::sync::Mutex<Allocator>>>,
    max_texture_size: u32,
    color_texture_format: vk::Format,
    storage: VulkanAtlasStorage,
    pending_uploads: FxHashMap<(AtlasTextureId, u32), PendingUpload>,
    next_texture_generation: u64,
    dropped_textures: bool,
    /// Images of removed textures, which a frame in flight may still sample, until
    /// `before_frame` hands them to its frame slot.
    retired: Vec<AtlasImage>,
}

/// The view of an atlas texture, and its generation.
pub(crate) struct VulkanTextureInfo {
    pub(crate) view: vk::ImageView,
    /// Distinguishes new textures that reuse an [`AtlasTextureId`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "wgpu caches texture bind groups by generation; this renderer writes its \
                  texture sets afresh each frame"
        )
    )]
    pub(crate) generation: u64,
}

impl VulkanAtlas {
    /// An empty atlas on the context's device. Drop it before the context, once the frames
    /// that sample it have finished.
    pub(crate) fn new(context: &VulkanContext) -> Result<Self> {
        let state = AtlasState::new(VulkanAtlasTextures {
            device: context.device().clone(),
            allocator: Some(context.allocator()),
            max_texture_size: max_texture_size(context),
            color_texture_format: select_color_texture_format(context)?,
            storage: VulkanAtlasStorage::default(),
            pending_uploads: FxHashMap::default(),
            next_texture_generation: 0,
            dropped_textures: false,
            retired: Vec::new(),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        Ok(VulkanAtlas {
            state: Mutex::new(state),
            glyphs_invalidated,
        })
    }

    /// Records the pending uploads into `cmd`, through the frame slot's upload area, and
    /// hands the images of removed textures to the slot, to destroy after its fence. Call
    /// it once per frame, after the slot's `begin` and before rendering begins.
    pub(crate) fn before_frame(&self, cmd: vk::CommandBuffer, uploads: &mut UploadArea) {
        let mut lock = self.state.lock();
        let textures = &mut lock.backend;
        textures.clear_new_textures(cmd);
        textures.flush_uploads(cmd, uploads);
        for image in textures.retired.drain(..) {
            uploads.keep_until_fence(Box::new(image));
        }
    }

    /// Whether a texture was dropped since the last call, so views of it cached by the
    /// renderer must go.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "wgpu polls to reclaim dropped textures; this atlas hands them to a frame's \
                      fence instead"
        )
    )]
    pub(crate) fn take_dropped_textures(&self) -> bool {
        std::mem::take(&mut self.state.lock().backend.dropped_textures)
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub(crate) fn texture_view(&self, id: AtlasTextureId) -> Option<vk::ImageView> {
        self.get_texture_info(id).map(|info| info.view)
    }

    /// The view and generation of `id`, or `None` as for [`VulkanAtlas::texture_view`].
    pub(crate) fn get_texture_info(&self, id: AtlasTextureId) -> Option<VulkanTextureInfo> {
        let lock = self.state.lock();
        let texture = lock.backend.storage.get(id)?;
        Some(VulkanTextureInfo {
            view: texture.image.view,
            generation: texture.generation,
        })
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub(crate) fn clear(&self) {
        self.state.lock().clear(|textures| {
            textures.dropped_textures |= textures.storage.has_live_textures();
            let storage = std::mem::take(&mut textures.storage);
            textures.retired.extend(storage.into_images());
            textures.pending_uploads.clear();
        });
    }

    /// Clears the atlas, as [`VulkanAtlas::clear`] does, destroys its images at once
    /// rather than after a later frame's fence, and lets go of the device's allocator.
    /// Call it only once no frame that may sample them is still running: a renderer calls
    /// it after waiting for its frames, before it goes, as windows can keep the atlas
    /// longer than the device. Until [`VulkanAtlas::handle_device_lost`] attaches it to a
    /// device again, the atlas makes no textures: an insert fails.
    pub(crate) fn release_textures(&self) {
        self.clear();
        let mut lock = self.state.lock();
        lock.backend.retired.clear();
        lock.backend.allocator = None;
    }

    /// Whether the atlas holds an allocator handle, for tests.
    #[cfg(test)]
    pub(crate) fn is_attached(&self) -> bool {
        self.state.lock().backend.allocator.is_some()
    }

    /// Handles device loss: waits for the old device, destroys every texture on it, and
    /// moves the atlas to `context`'s device, where textures are made again as needed.
    /// Call it from the thread that submits to the old device's queue, before the old
    /// context is dropped (else that context leaks its device, which stays sound).
    pub(crate) fn handle_device_lost(&self, context: &VulkanContext) {
        let color_texture_format = select_color_texture_format(context).unwrap_or_else(|error| {
            log::error!("{error:#}");
            vk::Format::B8G8R8A8_UNORM
        });
        self.state.lock().clear(|textures| {
            // A released atlas has no images, and its device may be gone: nothing to wait
            // for.
            if textures.allocator.is_some() {
                // SAFETY: the device is live (the atlas's allocator handle keeps it so),
                // and its queue is used only from this thread. A lost device returns an
                // error, after which its objects may be destroyed.
                if let Err(error) = unsafe { textures.device.device_wait_idle() } {
                    log::debug!(
                        "waiting for the lost device's work before the atlas goes: {error}"
                    );
                }
            }
            textures.storage = VulkanAtlasStorage::default();
            textures.retired.clear();
            textures.pending_uploads.clear();
            textures.dropped_textures = false;
            textures.device = context.device().clone();
            textures.allocator = Some(context.allocator());
            textures.max_texture_size = max_texture_size(context);
            textures.color_texture_format = color_texture_format;
        });
    }
}

impl PlatformAtlas for VulkanAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.state.lock().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.state.lock().remove(key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        self.state.lock().remove_where(predicate);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.lock().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTextures (impl AtlasBackend)
impl AtlasBackend for VulkanAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let tile = self
            .allocate(size, kind, is_image)?
            .context("failed to allocate")?;
        self.upload_texture(tile.texture_id, tile.tile_id, tile.bounds, bytes);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let Some(texture_slot) = self.storage[id.kind].textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            self.pending_uploads.remove(&(id, tile.tile_id.0));
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                self.dropped_textures = true;
                self.storage[id.kind]
                    .free_list
                    .push(texture.id.index as usize);
                self.retired.push(texture.image);
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.storage
            .get(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl VulkanAtlasTextures {
    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTextures::allocate
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Result<Option<AtlasTile>> {
        let max_texture_size = self.max_texture_size as i32;
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width.0 > max_texture_size
            || size.height.0 > max_texture_size
        {
            return Ok(None);
        }
        let dedicated = is_dedicated_size(size);
        if !dedicated {
            let textures = &mut self.storage[texture_kind];

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Ok(Some(tile));
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image)?;
        Ok(texture.allocate(size))
    }

    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTextures::push_texture
    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> Result<&mut VulkanAtlasTexture> {
        let max_texture_size = self.max_texture_size as i32;
        let max_atlas_size = Size {
            width: DevicePixels(max_texture_size),
            height: DevicePixels(max_texture_size),
        };

        let size = if dedicated {
            min_size.min(&max_atlas_size)
        } else {
            DEFAULT_ATLAS_SIZE.min(&max_atlas_size)
        };
        let format = match kind {
            AtlasTextureKind::Monochrome => vk::Format::R8_UNORM,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel(format) as usize);

        let allocator = self
            .allocator
            .as_ref()
            .context("the atlas was released with its renderer")?;
        let image = AtlasImage::new(&self.device, allocator, format, size)?;

        let texture_list = &mut self.storage[kind];
        let index = texture_list.free_list.pop();
        let generation = self.next_texture_generation;
        self.next_texture_generation = self.next_texture_generation.wrapping_add(1);

        let atlas_texture = VulkanAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            generation,
            dedicated,
            is_image,
            byte_size,
            allocator: AtlasAllocator::new(device_size_to_etagere(size)),
            image,
            format,
            size,
            cleared: false,
            live_atlas_keys: 0,
        };

        let slot = if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list.textures.get_mut(ix)
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list.textures.last_mut()
        };
        Ok(slot.and_then(|t| t.as_mut()).expect("texture must exist"))
    }

    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTextures::upload_texture
    fn upload_texture(
        &mut self,
        id: AtlasTextureId,
        tile_id: TileId,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) {
        let data = self
            .storage
            .get(id)
            .map(|texture| swizzle_upload_data(bytes, texture.format).into_owned())
            .unwrap_or_else(|| bytes.to_vec());

        self.pending_uploads
            .insert((id, tile_id.0), PendingUpload { bounds, data });
    }

    /// Clears each texture made since the last frame to zero, as wgpu does, and leaves it
    /// in `SHADER_READ_ONLY_OPTIMAL`, the layout every texture is in from then on.
    fn clear_new_textures(&mut self, cmd: vk::CommandBuffer) {
        let device = &self.device;
        for kind in [
            AtlasTextureKind::Monochrome,
            AtlasTextureKind::Subpixel,
            AtlasTextureKind::Polychrome,
        ] {
            for texture in self.storage[kind].iter_mut() {
                if !texture.cleared {
                    record_clear(device, cmd, texture.image.image);
                    texture.cleared = true;
                }
            }
        }
    }

    /// Records the pending uploads into `cmd`. An upload whose texture is gone is skipped.
    fn flush_uploads(&mut self, cmd: vk::CommandBuffer, uploads: &mut UploadArea) {
        for ((id, _), upload) in self.pending_uploads.drain() {
            let Some(texture) = self.storage.get(id) else {
                continue;
            };
            let width = upload.bounds.size.width.0 as u32;
            let height = upload.bounds.size.height.0 as u32;
            if let Err(error) = uploads.write_image(
                cmd,
                texture.image.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                COLOR_LAYER,
                vk::Offset3D {
                    x: upload.bounds.origin.x.0,
                    y: upload.bounds.origin.y.0,
                    z: 0,
                },
                vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                width * bytes_per_pixel(texture.format),
                &upload.data,
            ) {
                log::error!("uploading an atlas tile: {error:#}");
            }
        }
    }
}

const COLOR_LAYER: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// Records a clear of a new image to zero, from `UNDEFINED` to `SHADER_READ_ONLY_OPTIMAL`.
fn record_clear(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(COLOR_RANGE);
    let before = [barrier
        .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)];
    let after = [barrier
        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    // SAFETY: `cmd` is recording on this device, the image is live and was never used, and
    // the barriers move it through the layouts around the clear.
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&before),
        );
        device.cmd_clear_color_image(
            cmd,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &vk::ClearColorValue::default(),
            &[COLOR_RANGE],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&after),
        );
    }
}

/// The device's largest 2D image side.
fn max_texture_size(context: &VulkanContext) -> u32 {
    // SAFETY: the physical device belongs to the context's instance.
    unsafe {
        context
            .instance()
            .get_physical_device_properties(context.physical_device())
    }
    .limits
    .max_image_dimension2_d
}

/// The format of polychrome and subpixel textures: `B8G8R8A8_UNORM`, else
/// `R8G8B8A8_UNORM`, as `gpui_renderer_wgpu::wgpu_context::WgpuContext::
/// select_color_texture_format` chooses.
fn select_color_texture_format(context: &VulkanContext) -> Result<vk::Format> {
    let supports = |format| {
        // SAFETY: the physical device belongs to the context's instance.
        let properties = unsafe {
            context
                .instance()
                .get_physical_device_format_properties(context.physical_device(), format)
        };
        properties
            .optimal_tiling_features
            .contains(ATLAS_FORMAT_FEATURES)
    };
    if supports(vk::Format::B8G8R8A8_UNORM) {
        return Ok(vk::Format::B8G8R8A8_UNORM);
    }
    if supports(vk::Format::R8G8B8A8_UNORM) {
        log::warn!(
            "{} does not support B8G8R8A8_UNORM atlas textures with {ATLAS_FORMAT_FEATURES:?}; \
             falling back to R8G8B8A8_UNORM atlas textures.",
            context.gpu_specs().device_name
        );
        return Ok(vk::Format::R8G8B8A8_UNORM);
    }
    bail!(
        "{} supports neither B8G8R8A8_UNORM nor R8G8B8A8_UNORM atlas textures with {:?}",
        context.gpu_specs().device_name,
        ATLAS_FORMAT_FEATURES
    )
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasStorage
#[derive(Default)]
struct VulkanAtlasStorage {
    monochrome_textures: AtlasTextureList<VulkanAtlasTexture>,
    subpixel_textures: AtlasTextureList<VulkanAtlasTexture>,
    polychrome_textures: AtlasTextureList<VulkanAtlasTexture>,
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasStorage (impl Index)
impl ops::Index<AtlasTextureKind> for VulkanAtlasStorage {
    type Output = AtlasTextureList<VulkanAtlasTexture>;
    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
        }
    }
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasStorage (impl IndexMut)
impl ops::IndexMut<AtlasTextureKind> for VulkanAtlasStorage {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
        }
    }
}

impl VulkanAtlasStorage {
    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasStorage::get
    fn get(&self, id: AtlasTextureId) -> Option<&VulkanAtlasTexture> {
        self[id.kind]
            .textures
            .get(id.index as usize)
            .and_then(|t| t.as_ref())
    }

    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasStorage::has_live_textures
    fn has_live_textures(&self) -> bool {
        self.monochrome_textures
            .textures
            .iter()
            .any(Option::is_some)
            || self.subpixel_textures.textures.iter().any(Option::is_some)
            || self
                .polychrome_textures
                .textures
                .iter()
                .any(Option::is_some)
    }

    /// The images of every live texture.
    fn into_images(self) -> impl Iterator<Item = AtlasImage> {
        [
            self.monochrome_textures,
            self.subpixel_textures,
            self.polychrome_textures,
        ]
        .into_iter()
        .flat_map(|list| list.textures.into_iter().flatten())
        .map(|texture| texture.image)
    }
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTexture
struct VulkanAtlasTexture {
    id: AtlasTextureId,
    generation: u64,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    allocator: AtlasAllocator,
    image: AtlasImage,
    format: vk::Format,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "kept as wgpu's texture keeps it; only tests read it"
        )
    )]
    size: Size<DevicePixels>,
    /// Whether `before_frame` has cleared the new image yet.
    cleared: bool,
    live_atlas_keys: u32,
}

impl VulkanAtlasTexture {
    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTexture::allocate
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            padding: 0,
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }

    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTexture::decrement_ref_count
    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    // From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTexture::is_unreferenced
    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

// From gpui_renderer_wgpu::wgpu_atlas::WgpuAtlasTexture::bytes_per_pixel
fn bytes_per_pixel(format: vk::Format) -> u32 {
    match format {
        vk::Format::R8_UNORM => 1,
        _ => 4,
    }
}

/// An atlas texture's image, its view and its memory, destroyed and freed on drop.
struct AtlasImage {
    device: ash::Device,
    allocator: Arc<std::sync::Mutex<Allocator>>,
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

impl AtlasImage {
    /// A 2D image of `size`, sampled and copied to and from, in device memory, in
    /// `UNDEFINED` layout.
    fn new(
        device: &ash::Device,
        allocator: &Arc<std::sync::Mutex<Allocator>>,
        format: vk::Format,
        size: Size<DevicePixels>,
    ) -> Result<Self> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: a valid create info on a live device; the size is within the device's
        // `maxImageDimension2D` (`allocate` checks it).
        let image =
            unsafe { device.create_image(&info, None) }.context("creating an atlas image")?;
        // From here on, `Drop` destroys what was made and frees the memory on any error.
        let mut atlas_image = Self {
            device: device.clone(),
            allocator: Arc::clone(allocator),
            image,
            view: vk::ImageView::null(),
            allocation: None,
        };
        // SAFETY: the image was just created on this device.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let allocation = allocator
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .allocate(&AllocationCreateDesc {
                name: ATLAS_ALLOCATION_NAME,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .context("allocating an atlas image")?;
        let allocation = atlas_image.allocation.insert(allocation);
        // SAFETY: the allocation meets the image's requirements, and is freed only after
        // the image is destroyed.
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
            .context("binding an atlas image's memory")?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(COLOR_RANGE);
        // SAFETY: the image is live, bound to memory, and of the view's format.
        atlas_image.view = unsafe { device.create_image_view(&view_info, None) }
            .context("creating an atlas image view")?;
        Ok(atlas_image)
    }
}

impl Drop for AtlasImage {
    fn drop(&mut self) {
        // SAFETY: an atlas image is dropped only once no frame can sample it: after the
        // fence of the frame slot it was handed to, after the device has gone idle, or with
        // the atlas, which is dropped after the renderer's frames. Null handles are ignored.
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take()
            && let Err(error) = self
                .allocator
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .free(allocation)
        {
            log::error!("freeing an atlas image: {error}");
        }
    }
}

// From gpui_renderer_wgpu::wgpu_atlas::swizzle_upload_data
fn swizzle_upload_data<'a>(bytes: &'a [u8], format: vk::Format) -> Cow<'a, [u8]> {
    match format {
        vk::Format::R8G8B8A8_UNORM => {
            let mut data = bytes.to_vec();
            for pixel in data.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            Cow::Owned(data)
        }
        _ => Cow::Borrowed(bytes),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::frame::FrameSlots;
    use crate::upload::tests::read_image;
    use crate::vulkan_context::assert_no_validation_errors;
    use gpui::{ImageId, RenderImageParams};

    /// Runs `test` on an atlas of a new context, then drops the atlas and checks that
    /// validation reported nothing and that every atlas allocation was freed.
    fn with_atlas(test: impl FnOnce(&VulkanContext, &VulkanAtlas) -> Result<()>) -> Result<()> {
        let context = VulkanContext::new(None, false)?;
        {
            let atlas = VulkanAtlas::new(&context)?;
            test(&context, &atlas)?;
        }
        assert_eq!(
            atlas_allocations(&context),
            0,
            "atlas memory outlives the atlas"
        );
        assert_no_validation_errors(context);
        Ok(())
    }

    /// The number of live allocations the atlas made.
    pub(crate) fn atlas_allocations(context: &VulkanContext) -> usize {
        context
            .allocator()
            .lock()
            .expect("allocator")
            .generate_report()
            .allocations
            .iter()
            .filter(|allocation| allocation.name == ATLAS_ALLOCATION_NAME)
            .count()
    }

    pub(crate) fn image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
        })
    }

    #[test]
    fn before_frame_skips_uploads_for_removed_texture() -> Result<()> {
        with_atlas(|context, atlas| {
            let mut slots = FrameSlots::new(context)?;
            let key = image_key(1);
            let size = Size {
                width: DevicePixels(1),
                height: DevicePixels(1),
            };
            let mut build = || Ok(Some((size, Cow::Owned(vec![0, 0, 0, 255]))));

            atlas
                .get_or_insert_with(key.clone(), &mut build)?
                .expect("tile should be created");
            atlas.remove(&key);
            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            atlas.before_frame(cmd, frame.uploads);
            assert_eq!(frame.uploads.used(), 0, "nothing was uploaded");
            slots.submit(&[], &[])?;
            slots.wait_idle()?;
            Ok(())
        })
    }

    #[test]
    fn remove_deallocates_tile_space_for_reuse() -> Result<()> {
        with_atlas(|_, atlas| {
            let small = Size {
                width: DevicePixels(64),
                height: DevicePixels(64),
            };
            let medium = Size {
                width: DevicePixels(500),
                height: DevicePixels(500),
            };
            let insert = |key: AtlasKey, size: Size<DevicePixels>| {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                atlas
                    .get_or_insert_with(key, &mut || {
                        Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                    })
                    .expect("allocation should succeed")
                    .expect("callback returns Some")
            };

            let keeper_key = image_key(1);
            let medium_key_a = image_key(2);
            let medium_key_b = image_key(3);
            let medium_key_c = image_key(4);

            let keeper_tile = insert(keeper_key, small);
            let tile_a = insert(medium_key_a.clone(), medium);
            let tile_b = insert(medium_key_b, medium);
            assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
            assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

            atlas.remove(&medium_key_a);
            let tile_c = insert(medium_key_c, medium);
            assert_eq!(tile_c.texture_id, keeper_tile.texture_id);
            Ok(())
        })
    }

    #[test]
    fn reused_texture_id_has_new_generation() -> Result<()> {
        with_atlas(|_, atlas| {
            let size = Size {
                width: DevicePixels(700),
                height: DevicePixels(700),
            };
            let insert = |key: AtlasKey| {
                atlas
                    .get_or_insert_with(key, &mut || {
                        Ok(Some((
                            size,
                            Cow::Owned(vec![0; size.width.0 as usize * size.height.0 as usize * 4]),
                        )))
                    })
                    .expect("allocation should succeed")
                    .expect("callback returns Some")
            };

            let first_key = image_key(1);
            let first_tile = insert(first_key.clone());
            let first_generation = atlas
                .get_texture_info(first_tile.texture_id)
                .context("first texture should exist")?
                .generation;
            atlas.remove(&first_key);
            assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

            let second_tile = insert(image_key(2));
            let second_generation = atlas
                .get_texture_info(second_tile.texture_id)
                .context("second texture should exist")?
                .generation;

            assert_eq!(second_tile.texture_id, first_tile.texture_id);
            assert_ne!(second_generation, first_generation);
            Ok(())
        })
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        assert_eq!(
            swizzle_upload_data(&input, vk::Format::B8G8R8A8_UNORM).as_ref(),
            input.as_slice()
        );
    }

    #[test]
    fn swizzle_upload_data_converts_bgra_to_rgba() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            swizzle_upload_data(&input, vk::Format::R8G8B8A8_UNORM).as_ref(),
            &[0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]
        );
    }

    #[test]
    fn oversized_tiles_use_dedicated_exact_size_textures() -> Result<()> {
        with_atlas(|_, atlas| {
            let wide = Size {
                width: DevicePixels(1400),
                height: DevicePixels(300),
            };
            let small = Size {
                width: DevicePixels(32),
                height: DevicePixels(32),
            };
            let wide_key = image_key(1);
            let small_key = image_key(2);

            let wide_tile = atlas
                .get_or_insert_with(wide_key.clone(), &mut || {
                    Ok(Some((wide, Cow::Owned(vec![0u8; 1400 * 300 * 4]))))
                })?
                .context("wide tile should be allocated")?;
            let small_tile = atlas
                .get_or_insert_with(small_key, &mut || {
                    Ok(Some((small, Cow::Owned(vec![0u8; 32 * 32 * 4]))))
                })?
                .context("small tile should be allocated")?;

            assert_ne!(wide_tile.texture_id, small_tile.texture_id);
            {
                let lock = atlas.state.lock();
                let wide_texture = lock
                    .backend
                    .storage
                    .get(wide_tile.texture_id)
                    .context("wide texture should exist")?;
                assert_eq!(wide_texture.size, wide);
            }

            assert!(!atlas.take_dropped_textures());
            atlas.remove(&wide_key);
            assert!(atlas.get_texture_info(wide_tile.texture_id).is_none());
            assert!(atlas.get_texture_info(small_tile.texture_id).is_some());
            assert!(atlas.take_dropped_textures());
            assert!(!atlas.take_dropped_textures());
            Ok(())
        })
    }

    #[test]
    fn transient_and_small_keeper_cycles_do_not_fragment_pages() -> Result<()> {
        with_atlas(|_, atlas| {
            let insert = |key: AtlasKey, size: Size<DevicePixels>| {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                atlas
                    .get_or_insert_with(key, &mut || {
                        Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                    })
                    .expect("allocation should succeed")
                    .expect("callback returns Some")
            };

            for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
                let transient_size = Size {
                    width: DevicePixels(transient_side),
                    height: DevicePixels(transient_side),
                };
                let keeper_size = Size {
                    width: DevicePixels(8),
                    height: DevicePixels(8),
                };
                for step in 0..17 {
                    let transient_key = image_key(base_id + step * 2);
                    let keeper_key = image_key(base_id + step * 2 + 1);
                    insert(transient_key.clone(), transient_size);
                    insert(keeper_key, keeper_size);
                    atlas.remove(&transient_key);
                }
            }

            let live_polychrome_textures = atlas
                .state
                .lock()
                .backend
                .storage
                .polychrome_textures
                .textures
                .iter()
                .filter(|slot| slot.is_some())
                .count();
            assert_eq!(live_polychrome_textures, 1);
            Ok(())
        })
    }

    #[test]
    fn remove_cancels_pending_upload_on_shared_packed_texture() -> Result<()> {
        with_atlas(|_, atlas| {
            let keeper_key = image_key(1);
            let transient_key = image_key(2);
            let small = Size {
                width: DevicePixels(32),
                height: DevicePixels(32),
            };

            let keeper_tile = atlas
                .get_or_insert_with(keeper_key, &mut || {
                    Ok(Some((small, Cow::Owned(vec![0u8; 32 * 32 * 4]))))
                })?
                .context("keeper tile should be allocated")?;
            let transient_tile = atlas
                .get_or_insert_with(transient_key.clone(), &mut || {
                    Ok(Some((small, Cow::Owned(vec![1u8; 32 * 32 * 4]))))
                })?
                .context("transient tile should be allocated")?;
            assert_eq!(keeper_tile.texture_id, transient_tile.texture_id);

            atlas.remove(&transient_key);
            let lock = atlas.state.lock();
            let pending_uploads = &lock.backend.pending_uploads;
            assert_eq!(pending_uploads.len(), 1);
            assert!(pending_uploads.contains_key(&(keeper_tile.texture_id, keeper_tile.tile_id.0)));
            Ok(())
        })
    }

    #[test]
    fn tiny_tile_churn_does_not_overlap_live_tile() -> Result<()> {
        with_atlas(|_, atlas| {
            let total = 65_535usize;
            let tiny = Size {
                width: DevicePixels(1),
                height: DevicePixels(1),
            };
            let mut tiles = Vec::with_capacity(total);
            for index in 0..total {
                let tile = atlas
                    .get_or_insert_with(image_key(index + 1), &mut || {
                        Ok(Some((tiny, Cow::Borrowed(&[0u8, 0, 0, 255]))))
                    })?
                    .context("tiny tile should be allocated")?;
                tiles.push(tile);
            }

            let keeper_tile = *tiles.last().context("keeper tile should exist")?;
            for index in 0..(total - 1) {
                atlas.remove(&image_key(index + 1));
            }

            let replacement = atlas
                .get_or_insert_with(image_key(total + 1), &mut || {
                    Ok(Some((tiny, Cow::Borrowed(&[255u8, 0, 0, 255]))))
                })?
                .context("replacement tile should be allocated")?;

            if replacement.texture_id == keeper_tile.texture_id {
                assert_ne!(replacement.bounds.origin, keeper_tile.bounds.origin);
            }

            let mono_size = Size {
                width: DevicePixels(1),
                height: DevicePixels(8),
            };
            let mono_bytes = [255u8; 8];
            let svg_key = |path: String| {
                AtlasKey::Svg(gpui::RenderSvgParams {
                    path: gpui::SharedString::from(path),
                    size: mono_size,
                })
            };
            let mut mono_tiles = Vec::with_capacity(total);
            for index in 0..total {
                let tile = atlas
                    .get_or_insert_with(svg_key(format!("g{index}")), &mut || {
                        Ok(Some((mono_size, Cow::Borrowed(&mono_bytes))))
                    })?
                    .context("monochrome tile should be allocated")?;
                mono_tiles.push(tile);
            }

            let mono_keeper = *mono_tiles.last().context("mono keeper should exist")?;
            for index in 0..(total - 1) {
                atlas.remove(&svg_key(format!("g{index}")));
            }

            let mono_replacement = atlas
                .get_or_insert_with(svg_key("g_replacement".to_owned()), &mut || {
                    Ok(Some((mono_size, Cow::Borrowed(&mono_bytes))))
                })?
                .context("monochrome replacement should be allocated")?;

            if mono_replacement.texture_id == mono_keeper.texture_id {
                assert_ne!(mono_replacement.bounds.origin, mono_keeper.bounds.origin);
            }
            Ok(())
        })
    }

    #[test]
    fn clear_reports_glyphs_invalidated_once() -> Result<()> {
        with_atlas(|_, atlas| {
            assert!(!atlas.take_glyphs_invalidated());
            atlas.clear();
            assert!(atlas.take_glyphs_invalidated());
            assert!(!atlas.take_glyphs_invalidated());
            Ok(())
        })
    }

    /// Review Focus 3: more tiles than one page holds go to a second page, and nothing on
    /// either is corrupted.
    #[test]
    fn an_atlas_grows_a_second_page_when_the_first_is_full() -> Result<()> {
        with_atlas(|context, atlas| {
            let mut slots = FrameSlots::new(context)?;
            // The largest tile that is still packed rather than given its own texture.
            let side = DEDICATED_TEXTURE_THRESHOLD;
            let size = Size {
                width: DevicePixels(side),
                height: DevicePixels(side),
            };
            // Each tile is one BGRA colour; tile `n` is [n, 2n, 3n, 255].
            let pixels = |n: usize| -> Vec<u8> {
                let n = n as u8;
                [n, n.wrapping_mul(2), n.wrapping_mul(3), 255].repeat((side * side) as usize)
            };
            let insert = |n: usize| -> Result<AtlasTile> {
                atlas
                    .get_or_insert_with(image_key(n), &mut || {
                        Ok(Some((size, Cow::Owned(pixels(n)))))
                    })?
                    .context("the tile should be allocated")
            };

            let first = insert(1)?;
            let mut tiles = vec![(1, first)];
            // Fill the first page until its allocator refuses a tile.
            let mut n = 2;
            let second_page_tile = loop {
                let tile = insert(n)?;
                if tile.texture_id != first.texture_id {
                    break tile;
                }
                tiles.push((n, tile));
                n += 1;
                assert!(n < 64, "the first page never filled");
            };
            assert!(tiles.len() > 1, "the first page held more than one tile");
            {
                let lock = atlas.state.lock();
                let page = lock
                    .backend
                    .storage
                    .get(first.texture_id)
                    .context("the first page")?;
                assert!(
                    page.allocator
                        .clone()
                        .allocate(device_size_to_etagere(size))
                        .is_none(),
                    "the first page is full"
                );
            }
            assert_eq!(second_page_tile.texture_id.kind, first.texture_id.kind);
            assert_ne!(second_page_tile.texture_id.index, first.texture_id.index);
            tiles.push((n, second_page_tile));

            let frame = slots.begin()?;
            let cmd = frame.command_buffer;
            atlas.before_frame(cmd, frame.uploads);
            slots.submit(&[], &[])?;
            slots.wait_idle()?;

            let format = atlas.state.lock().backend.color_texture_format;
            for texture_id in [first.texture_id, second_page_tile.texture_id] {
                let (image, page_size) = {
                    let lock = atlas.state.lock();
                    let texture = lock.backend.storage.get(texture_id).context("a page")?;
                    (texture.image.image, texture.size)
                };
                let page_width = page_size.width.0 as usize;
                let read = read_image(
                    context,
                    &mut slots,
                    image,
                    page_size.width.0 as u32,
                    page_size.height.0 as u32,
                );
                for &(n, tile) in tiles
                    .iter()
                    .filter(|(_, tile)| tile.texture_id == texture_id)
                {
                    let expected = swizzle_upload_data(&pixels(n)[..4], format).into_owned();
                    let origin = tile.bounds.origin;
                    let side = side as usize;
                    for (x, y) in [(0, 0), (side - 1, 0), (0, side - 1), (side - 1, side - 1)] {
                        let at =
                            ((origin.y.0 as usize + y) * page_width + origin.x.0 as usize + x) * 4;
                        assert_eq!(read[at..at + 4], expected[..], "tile {n} at ({x}, {y})");
                    }
                }
            }
            Ok(())
        })
    }

    /// A removed texture may still be sampled by a frame in flight: its image is destroyed
    /// only once the frame that released it has finished.
    #[test]
    fn a_removed_texture_is_destroyed_only_after_its_frames_fence() -> Result<()> {
        with_atlas(|context, atlas| {
            let mut slots = FrameSlots::new(context)?;
            let key = image_key(1);
            let size = Size {
                width: DevicePixels(600),
                height: DevicePixels(600),
            };
            atlas
                .get_or_insert_with(key.clone(), &mut || {
                    Ok(Some((size, Cow::Owned(vec![7u8; 600 * 600 * 4]))))
                })?
                .context("the tile should be allocated")?;
            let draw_frame = |slots: &mut FrameSlots| -> Result<()> {
                let frame = slots.begin()?;
                let cmd = frame.command_buffer;
                atlas.before_frame(cmd, frame.uploads);
                slots.submit(&[], &[])
            };

            // Frame 1 (slot 0) uploads and, in a renderer, samples the texture.
            draw_frame(&mut slots)?;
            atlas.remove(&key);
            assert_eq!(atlas_allocations(context), 1, "kept after the remove");
            // Frame 2 (slot 1) hands it to its slot.
            draw_frame(&mut slots)?;
            assert_eq!(
                atlas_allocations(context),
                1,
                "kept while frame 2 is in flight"
            );
            // Frame 3 reuses slot 0 only.
            draw_frame(&mut slots)?;
            assert_eq!(atlas_allocations(context), 1, "kept until slot 1's fence");
            // Frame 4 reuses slot 1, once frame 2 has finished.
            draw_frame(&mut slots)?;
            assert_eq!(atlas_allocations(context), 0, "destroyed after frame 2");
            slots.wait_idle()?;
            Ok(())
        })
    }

    #[test]
    fn handle_device_lost_drops_every_texture() -> Result<()> {
        with_atlas(|context, atlas| {
            let size = Size {
                width: DevicePixels(16),
                height: DevicePixels(16),
            };
            let tile = atlas
                .get_or_insert_with(image_key(1), &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; 16 * 16 * 4]))))
                })?
                .context("the tile should be allocated")?;
            atlas.handle_device_lost(context);
            assert!(atlas.get_texture_info(tile.texture_id).is_none());
            assert!(atlas.texture_view(tile.texture_id).is_none());
            assert_eq!(atlas_allocations(context), 0);
            assert!(atlas.take_glyphs_invalidated());
            // The atlas works again afterwards.
            let tile = atlas
                .get_or_insert_with(image_key(1), &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; 16 * 16 * 4]))))
                })?
                .context("the tile should be allocated again")?;
            assert!(atlas.texture_view(tile.texture_id).is_some());
            Ok(())
        })
    }
}
