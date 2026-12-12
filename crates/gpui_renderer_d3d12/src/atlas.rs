//! The sprite atlas: glyphs, SVGs and images packed into textures, ported from
//! `gpui_renderer_d3d11`'s `DirectXAtlas`.
//!
//! An insert, from any thread, packs the tile and copies its pixels into a pending list;
//! [`D3D12Atlas::flush`] records the pending uploads into the frame being recorded. A
//! texture whose last tile is removed leaves the atlas at once and is released after the
//! fence of the frame that next flushes, so no frame that may sample it is still on the
//! GPU. A removed tile's space in a texture that stays is reused at once: the upload into
//! it runs on the queue after every frame recorded before it.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context as _, Result, anyhow, ensure};
use etagere::AtlasAllocator;
use gpu_allocator::{
    MemoryLocation,
    d3d12::{
        Allocator, ResourceCategory, ResourceCreateDesc, ResourceStateOrBarrierLayout, ResourceType,
    },
};
use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureList, AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size,
};
use parking_lot::Mutex;
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ID3D12GraphicsCommandList, ID3D12Resource,
    },
    Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_SAMPLE_DESC,
    },
};

use crate::{
    devices::Devices,
    frames::Frames,
    resource::GpuResource,
    upload::{UploadArea, record_texture_upload},
};

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

const MAX_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(16384),
    height: DevicePixels(16384),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

/// The atlas of one device. `Send` and `Sync`: inserts and removals may come from any
/// thread while another records a frame and [`flush`](Self::flush)es.
///
/// Drop it only once the GPU has finished every frame that used it (after
/// [`Frames::wait_idle`]): textures still pending release go at once.
pub(crate) struct D3D12Atlas {
    state: Mutex<AtlasState<AtlasTextures>>,
    /// Shared with the backend in `state`. Locked after `state` when both are.
    pending: Arc<Mutex<Pending>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

/// What the next [`D3D12Atlas::flush`] takes into its frame.
#[derive(Default)]
struct Pending {
    uploads: Vec<PendingUpload>,
    /// Textures that have left the atlas, to release after the next flushed frame.
    retired: Vec<Arc<AtlasGpuTexture>>,
}

/// A tile's pixels, waiting to be recorded into a frame.
struct PendingUpload {
    texture: Arc<AtlasGpuTexture>,
    bounds: Bounds<DevicePixels>,
    /// The tile's rows, tightly packed.
    bytes: Vec<u8>,
}

impl PendingUpload {
    fn record(&self, list: &ID3D12GraphicsCommandList, area: &mut UploadArea) -> Result<()> {
        let texture = &self.texture;
        let state_before = if texture.uploaded.load(Ordering::Acquire) {
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        // Bounds are inside the texture, so non-negative and at most 16384.
        let (x, y) = (self.bounds.origin.x.0 as u32, self.bounds.origin.y.0 as u32);
        let (width, height) = (
            self.bounds.size.width.0 as u32,
            self.bounds.size.height.0 as u32,
        );
        record_texture_upload(
            list,
            area,
            texture.resource(),
            state_before,
            0,
            (x, y, 0),
            (width, height, 1),
            width * texture.bytes_per_pixel,
            &self.bytes,
        )?;
        texture.uploaded.store(true, Ordering::Release);
        Ok(())
    }
}

/// The GPU side of an atlas texture: what drawing needs to sample it.
pub(crate) struct AtlasGpuTexture {
    resource: GpuResource,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "custom paint and diagnostics read it later")
    )]
    format: DXGI_FORMAT,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "custom paint and diagnostics read it later")
    )]
    size: Size<DevicePixels>,
    bytes_per_pixel: u32,
    /// Whether an upload into it has been recorded, which leaves it in
    /// `PIXEL_SHADER_RESOURCE`; before, it is in `COMMON`, where it was created.
    uploaded: AtomicBool,
}

impl AtlasGpuTexture {
    /// The texture: one 2D subresource (no mips, no array), in
    /// `D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE` once the frame that flushed its first
    /// upload has recorded it. A full-resource SRV (`CreateShaderResourceView` with no
    /// description) views it as [`format`](Self::format).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        self.resource.resource()
    }

    /// The texture's format: `R8_UNORM` (monochrome), `B8G8R8A8_UNORM` (polychrome) or
    /// `R8G8B8A8_UNORM` (subpixel).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for custom paint and diagnostics, later")
    )]
    pub(crate) fn format(&self) -> DXGI_FORMAT {
        self.format
    }

    /// The texture's size in pixels.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for custom paint and diagnostics, later")
    )]
    pub(crate) fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// Bytes per pixel of [`format`](Self::format).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for custom paint and diagnostics, later")
    )]
    pub(crate) fn bytes_per_pixel(&self) -> u32 {
        self.bytes_per_pixel
    }
}

struct AtlasTextures {
    /// The device's allocator; `None` from a device loss until the new device comes.
    allocator: Option<Arc<std::sync::Mutex<Allocator>>>,
    pending: Arc<Mutex<Pending>>,
    monochrome_textures: AtlasTextureList<AtlasTexture>,
    polychrome_textures: AtlasTextureList<AtlasTexture>,
    subpixel_textures: AtlasTextureList<AtlasTexture>,
}

struct AtlasTexture {
    id: AtlasTextureId,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    packer: AtlasAllocator,
    gpu: Arc<AtlasGpuTexture>,
    live_atlas_keys: u32,
}

impl D3D12Atlas {
    /// Creates an empty atlas whose textures come from `devices`' allocator.
    pub(crate) fn new(devices: &Devices) -> Self {
        let pending = Arc::new(Mutex::new(Pending::default()));
        let state = AtlasState::new(AtlasTextures {
            allocator: Some(devices.allocator.clone()),
            pending: pending.clone(),
            monochrome_textures: Default::default(),
            polychrome_textures: Default::default(),
            subpixel_textures: Default::default(),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        Self {
            state: Mutex::new(state),
            pending,
            glyphs_invalidated,
        }
    }

    /// Returns the texture backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view replays a
    /// paint from before the image was dropped, so callers must skip those sprites
    /// rather than assume the texture exists.
    ///
    /// Sample it only in a frame that has called [`flush`](Self::flush) after the tiles
    /// it draws were inserted.
    pub(crate) fn texture(&self, id: AtlasTextureId) -> Option<Arc<AtlasGpuTexture>> {
        let state = self.state.lock();
        Some(state.backend.texture(id)?.gpu.clone())
    }

    /// Records the uploads inserted since the last flush into the frame `frames` is
    /// recording, and hands the textures removed since then, and those the uploads
    /// write, to the frame's deferred releases.
    ///
    /// Fails, taking nothing, when no frame is recording. An upload that fails is
    /// skipped (its tile keeps whatever its texture held), the others are recorded, and
    /// the first error is returned.
    pub(crate) fn flush(&self, frames: &mut Frames) -> Result<()> {
        ensure!(frames.is_recording(), "atlas flush with no frame recording");
        let Pending { uploads, retired } = std::mem::take(&mut *self.pending.lock());
        let mut used = retired;
        let mut result = Ok(());
        {
            let (list, area) = frames.recording();
            for upload in uploads {
                if let Err(error) = upload.record(list, area) {
                    log::error!("Uploading an atlas tile: {error:#}");
                    if result.is_ok() {
                        result = Err(error);
                    }
                }
                used.push(upload.texture);
            }
        }
        if !used.is_empty() {
            frames.defer_release(Box::new(used));
        }
        result
    }

    /// Empties the atlas after a device loss and lets go of the device's allocator: the
    /// old textures and pending uploads are dropped at once (the lost device runs
    /// nothing), so the atlas holds nothing of the old device. Inserts fail until
    /// [`attach`](Self::attach) gives it the new device.
    ///
    /// Call it only once the GPU has finished every frame that used the atlas.
    pub(crate) fn release(&self) {
        let mut state = self.state.lock();
        *self.pending.lock() = Pending::default();
        state.clear(|textures| {
            textures.allocator = None;
            textures.monochrome_textures = AtlasTextureList::default();
            textures.polychrome_textures = AtlasTextureList::default();
            textures.subpixel_textures = AtlasTextureList::default();
        });
    }

    /// Makes new textures from `devices`' allocator, the device that replaced a lost one.
    pub(crate) fn attach(&self, devices: &Devices) {
        self.state.lock().backend.allocator = Some(devices.allocator.clone());
    }
}

impl PlatformAtlas for D3D12Atlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, std::borrow::Cow<'a, [u8]>)>>,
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

impl AtlasBackend for AtlasTextures {
    /// Packs the tile and queues its pixels for the next flush. Refuses `bytes` shorter
    /// than the tile before taking any space.
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let (_, bytes_per_pixel) = kind_format(kind);
        let expected = (size.width.0.max(0) as usize)
            .saturating_mul(size.height.0.max(0) as usize)
            .saturating_mul(bytes_per_pixel as usize);
        ensure!(
            bytes.len() >= expected,
            "a {} × {} tile of {expected} bytes given {} bytes",
            size.width.0,
            size.height.0,
            bytes.len()
        );
        let tile = self.allocate(size, kind, is_image)?;
        let texture = self
            .texture(tile.texture_id)
            .ok_or_else(|| anyhow!("allocated tile refers to a missing texture"))?;
        let upload = PendingUpload {
            texture: texture.gpu.clone(),
            bounds: tile.bounds,
            bytes: bytes[..expected].to_vec(),
        };
        self.pending.lock().uploads.push(upload);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };
        let Some(texture_slot) = textures.textures.get_mut(id.index as usize) else {
            return;
        };
        if let Some(mut texture) = texture_slot.take() {
            texture.packer.deallocate(tile.tile_id.into());
            texture.live_atlas_keys -= 1;
            if texture.live_atlas_keys == 0 {
                textures.free_list.push(texture.id.index as usize);
                let mut pending = self.pending.lock();
                pending
                    .uploads
                    .retain(|upload| !Arc::ptr_eq(&upload.texture, &texture.gpu));
                pending.retired.push(texture.gpu);
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

/// The format of a kind of texture, and its bytes per pixel.
fn kind_format(kind: AtlasTextureKind) -> (DXGI_FORMAT, u32) {
    match kind {
        AtlasTextureKind::Monochrome => (DXGI_FORMAT_R8_UNORM, 1),
        AtlasTextureKind::Polychrome => (DXGI_FORMAT_B8G8R8A8_UNORM, 4),
        AtlasTextureKind::Subpixel => (DXGI_FORMAT_R8G8B8A8_UNORM, 4),
    }
}

impl AtlasTextures {
    fn textures_mut(&mut self, kind: AtlasTextureKind) -> &mut AtlasTextureList<AtlasTexture> {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        }
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Result<AtlasTile> {
        ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width <= MAX_ATLAS_SIZE.width
                && size.height <= MAX_ATLAS_SIZE.height,
            "no atlas texture holds a {} × {} tile",
            size.width.0,
            size.height.0
        );
        let dedicated = is_dedicated_size(size);
        if !dedicated
            && let Some(tile) = self
                .textures_mut(texture_kind)
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
        {
            return Ok(tile);
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image)?;
        texture
            .allocate(size)
            .ok_or_else(|| anyhow!("a new atlas texture has no room for its first tile"))
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> Result<&mut AtlasTexture> {
        let size = if dedicated {
            min_size.min(&MAX_ATLAS_SIZE)
        } else {
            DEFAULT_ATLAS_SIZE
        };
        let (format, bytes_per_pixel) = kind_format(kind);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            // Positive and at most 16384 (`allocate`).
            Width: size.width.0 as u64,
            Height: size.height.0 as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        // Fails when the device is lost; the renderer recovers, emptying the atlas.
        let allocator = self
            .allocator
            .as_ref()
            .context("The atlas has no device: it was lost and is not yet replaced")?;
        let resource = GpuResource::new(
            allocator,
            &ResourceCreateDesc {
                name: "atlas texture",
                memory_location: MemoryLocation::GpuOnly,
                resource_category: ResourceCategory::OtherTexture,
                resource_desc: &desc,
                castable_formats: &[],
                clear_value: None,
                initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                resource_type: &ResourceType::Placed,
            },
        )
        .context("Creating an atlas texture")?;
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel as usize);

        let texture_list = self.textures_mut(kind);
        let index = texture_list.free_list.pop();
        let texture = AtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            dedicated,
            is_image,
            byte_size,
            packer: AtlasAllocator::new(device_size_to_etagere(size)),
            gpu: Arc::new(AtlasGpuTexture {
                resource,
                format,
                size,
                bytes_per_pixel,
                uploaded: AtomicBool::new(false),
            }),
            live_atlas_keys: 0,
        };
        let slot = match index {
            Some(index) => &mut texture_list.textures[index],
            None => {
                texture_list.textures.push(None);
                texture_list
                    .textures
                    .last_mut()
                    .context("the slot just pushed")?
            }
        };
        Ok(slot.insert(texture))
    }

    fn texture(&self, id: AtlasTextureId) -> Option<&AtlasTexture> {
        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
        };
        textures.textures.get(id.index as usize)?.as_ref()
    }
}

impl AtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.packer.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
            padding: 0,
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    etagere::Size::new(size.width.into(), size.height.into())
}

fn etagere_point_to_device(value: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels::from(value.x),
        y: DevicePixels::from(value.y),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        borrow::Cow,
        sync::{Arc, Barrier},
        time::Duration,
    };

    use gpu_allocator::MemoryLocation;
    use gpui::{
        AtlasKey, AtlasTextureId, AtlasTile, DevicePixels, ImageId, PlatformAtlas,
        RenderImageParams, Size,
    };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    };

    use super::*;
    use crate::{
        devices::Devices,
        frames::Frames,
        upload::{
            placed_footprint, subresource_index,
            tests::{buffer, free, read},
            transition,
        },
    };

    fn make_image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
        })
    }

    fn size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    /// The BGRA pixels of tile `seed`: every byte depends on the seed and its position.
    fn pixels(size: Size<DevicePixels>, seed: usize) -> Vec<u8> {
        let len = size.width.0 as usize * size.height.0 as usize * 4;
        (0..len)
            .map(|index| (index.wrapping_mul(7) ^ seed.wrapping_mul(131)) as u8)
            .collect()
    }

    fn insert_with(
        atlas: &D3D12Atlas,
        key: AtlasKey,
        bytes: Vec<u8>,
        size: Size<DevicePixels>,
    ) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Owned(bytes.clone())))))
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    fn insert_tile(atlas: &D3D12Atlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
        insert_with(atlas, key, vec![0u8; byte_count], size)
    }

    fn allocation_count(devices: &Devices) -> usize {
        devices
            .allocator
            .lock()
            .unwrap()
            .generate_report()
            .allocations
            .len()
    }

    /// Records a copy of the whole atlas texture `id` into a new readback buffer,
    /// returning the buffer and its row pitch. The texture is in
    /// `PIXEL_SHADER_RESOURCE` and left there.
    fn record_texture_readback(
        devices: &Devices,
        frames: &Frames,
        atlas: &D3D12Atlas,
        id: AtlasTextureId,
    ) -> (gpu_allocator::d3d12::Resource, usize, Size<DevicePixels>) {
        let texture = atlas.texture(id).expect("a live texture");
        let size = texture.size();
        let pitch = (size.width.0 as u32 * texture.bytes_per_pixel())
            .next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let readback = buffer(
            devices,
            u64::from(pitch) * size.height.0 as u64,
            MemoryLocation::GpuToCpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: texture.format(),
                Width: size.width.0 as u32,
                Height: size.height.0 as u32,
                Depth: 1,
                RowPitch: pitch,
            },
        };
        let list = frames.command_list();
        // SAFETY: valid resources; the copy locations and barriers borrow them for the
        // calls only.
        unsafe {
            list.ResourceBarrier(&[transition(
                texture.resource(),
                0,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &placed_footprint(readback.resource(), footprint),
                0,
                0,
                0,
                &subresource_index(texture.resource(), 0),
                None,
            );
            list.ResourceBarrier(&[transition(
                texture.resource(),
                0,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }
        (readback, pitch as usize, size)
    }

    #[test]
    fn test_remove_deallocates_tile_space_for_reuse() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let atlas = D3D12Atlas::new(&devices);

        let small = size(64, 64);
        let medium = size(500, 500);

        let keeper_key = make_image_key(1);
        let medium_key_a = make_image_key(2);
        let medium_key_b = make_image_key(3);
        let medium_key_c = make_image_key(4);

        let keeper_tile = insert_tile(&atlas, keeper_key, small);
        let tile_a = insert_tile(&atlas, medium_key_a.clone(), medium);
        let tile_b = insert_tile(&atlas, medium_key_b, medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        atlas.remove(&medium_key_a);

        let tile_c = insert_tile(&atlas, medium_key_c, medium);
        assert_eq!(tile_c.texture_id, keeper_tile.texture_id);
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let atlas = D3D12Atlas::new(&devices);

        let wide = size(1400, 300);
        let small = size(32, 32);

        let wide_key = make_image_key(1);
        let small_key = make_image_key(2);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        assert_eq!(atlas.texture(wide_tile.texture_id).unwrap().size(), wide);
        atlas.remove(&wide_key);
        assert!(atlas.texture(wide_tile.texture_id).is_none());
        assert!(atlas.texture(small_tile.texture_id).is_some());
    }

    #[test]
    fn test_tiny_tile_churn_does_not_overlap_live_tile() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let atlas = D3D12Atlas::new(&devices);

        let total = 65_535usize;
        let tiny = size(1, 1);
        let mut tiles = Vec::with_capacity(total);
        for index in 0..total {
            tiles.push(insert_tile(&atlas, make_image_key(index + 1), tiny));
        }

        let keeper_tile = *tiles.last().expect("keeper tile should exist");
        for index in 0..(total - 1) {
            atlas.remove(&make_image_key(index + 1));
        }

        let replacement = insert_tile(&atlas, make_image_key(total + 1), tiny);
        if replacement.texture_id == keeper_tile.texture_id {
            assert_ne!(replacement.bounds.origin, keeper_tile.bounds.origin);
        }
    }

    #[test]
    fn removed_tile_texture_waits_for_the_frame_that_used_it() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let atlas = D3D12Atlas::new(&devices);
        let before = allocation_count(&devices);

        let wide_key = make_image_key(1);
        let wide = insert_tile(&atlas, wide_key.clone(), size(1400, 300));
        assert_eq!(
            allocation_count(&devices),
            before + 1,
            "the texture's allocation"
        );

        // Frame 1 (slot 0) uploads the tile, so the GPU uses the texture.
        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        frames.submit(&devices.queue).unwrap();

        atlas.remove(&wide_key);
        assert!(
            atlas.texture(wide.texture_id).is_none(),
            "gone from the atlas"
        );
        assert_eq!(
            allocation_count(&devices),
            before + 1,
            "freed while frame 1 may still use it"
        );

        // Frame 2 (slot 1) takes the removed texture into its deferred releases.
        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        frames.submit(&devices.queue).unwrap();
        assert_eq!(
            allocation_count(&devices),
            before + 1,
            "freed at frame 2's submit"
        );

        // Frame 3 (slot 0) waits for frame 1, not frame 2.
        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        assert_eq!(
            allocation_count(&devices),
            before + 1,
            "freed before frame 2's fence"
        );
        frames.submit(&devices.queue).unwrap();

        // Frame 4 (slot 1) waits for frame 2, then releases the texture.
        frames.begin().unwrap();
        assert_eq!(
            allocation_count(&devices),
            before,
            "not freed after frame 2's fence"
        );
        atlas.flush(&mut frames).unwrap();
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn flush_outside_a_frame_is_refused_and_keeps_the_uploads() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let atlas = D3D12Atlas::new(&devices);
        let tile_size = size(16, 16);
        let tile = insert_with(&atlas, make_image_key(1), pixels(tile_size, 1), tile_size);

        assert!(
            atlas.flush(&mut frames).is_err(),
            "flush with no frame begun"
        );

        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        let (readback, pitch, _) =
            record_texture_readback(&devices, &frames, &atlas, tile.texture_id);
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();
        let read = read(&readback, pitch * DEFAULT_ATLAS_SIZE.height.0 as usize);
        check_tile(&read, pitch, &tile, &pixels(tile_size, 1));
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        free(&devices, [readback]);
    }

    #[test]
    fn insert_refuses_too_few_bytes() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let atlas = D3D12Atlas::new(&devices);
        let tile_size = size(8, 8);
        let result = atlas.get_or_insert_with(make_image_key(1), &mut || {
            Ok(Some((tile_size, Cow::Owned(vec![0u8; 8 * 8 * 4 - 1]))))
        });
        assert!(result.is_err(), "a short tile was inserted");
        let whole = insert_tile(&atlas, make_image_key(2), tile_size);
        assert_eq!(
            whole.bounds.origin,
            gpui::Point::default(),
            "the short tile took space"
        );
    }

    /// Asserts that `tile`'s rows in a readback of its texture (rows `pitch` apart) are
    /// `expected`.
    fn check_tile(read: &[u8], pitch: usize, tile: &AtlasTile, expected: &[u8]) {
        let row_bytes = tile.bounds.size.width.0 as usize * 4;
        let (x, y) = (
            tile.bounds.origin.x.0 as usize,
            tile.bounds.origin.y.0 as usize,
        );
        for row in 0..tile.bounds.size.height.0 as usize {
            assert_eq!(
                read[(y + row) * pitch + x * 4..][..row_bytes],
                expected[row * row_bytes..][..row_bytes],
                "tile {:?}, row {row}",
                tile.tile_id
            );
        }
    }

    #[test]
    fn insert_from_another_thread_while_a_frame_records() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let mut frames = Frames::new(&devices).unwrap();
        let atlas = Arc::new(D3D12Atlas::new(&devices));
        let start = Arc::new(Barrier::new(2));

        let tile_size = |index: usize| {
            if index % 50 == 49 {
                size(600, 20)
            } else {
                size(8 + (index % 13) as i32, 8 + (index % 7) as i32)
            }
        };
        let inserter = std::thread::spawn({
            let atlas = atlas.clone();
            let start = start.clone();
            move || {
                start.wait();
                (0..200)
                    .map(|index| {
                        let tile_size = tile_size(index);
                        let tile = insert_with(
                            &atlas,
                            make_image_key(index + 1),
                            pixels(tile_size, index),
                            tile_size,
                        );
                        std::thread::sleep(Duration::from_micros(500));
                        tile
                    })
                    .collect::<Vec<_>>()
            }
        });

        start.wait();
        for _ in 0..20 {
            frames.begin().unwrap();
            atlas.flush(&mut frames).unwrap();
            std::thread::sleep(Duration::from_millis(5));
            frames.submit(&devices.queue).unwrap();
        }
        let tiles = inserter.join().unwrap();

        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        let mut texture_ids: Vec<AtlasTextureId> =
            tiles.iter().map(|tile| tile.texture_id).collect();
        texture_ids.sort_by_key(|id| id.index);
        texture_ids.dedup();
        let readbacks: Vec<_> = texture_ids
            .iter()
            .map(|&id| (id, record_texture_readback(&devices, &frames, &atlas, id)))
            .collect();
        frames.submit(&devices.queue).unwrap();
        frames.wait_idle().unwrap();

        for (id, (readback, pitch, texture_size)) in &readbacks {
            let read = read(readback, pitch * texture_size.height.0 as usize);
            for (index, tile) in tiles.iter().enumerate() {
                if tile.texture_id == *id {
                    check_tile(&read, *pitch, tile, &pixels(tile_size(index), index));
                }
            }
        }
        assert_eq!(devices.debug_layer_errors(), Vec::<String>::new());
        free(
            &devices,
            readbacks.into_iter().map(|(_, (readback, ..))| readback),
        );

        drop(frames);
        drop(atlas);
        assert_eq!(allocation_count(&devices), 0, "the atlas or frames leaked");
    }

    #[test]
    fn device_lost_empties_the_atlas_and_frees_the_old_textures() {
        let _one = crate::one_device_test_at_a_time();
        let old = Devices::new_warp(0).unwrap();
        let atlas = D3D12Atlas::new(&old);
        let tile = insert_tile(&atlas, make_image_key(1), size(16, 16));
        assert_eq!(allocation_count(&old), 1);
        assert!(!atlas.take_glyphs_invalidated());

        atlas.release();
        assert!(atlas.texture(tile.texture_id).is_none());
        assert_eq!(
            allocation_count(&old),
            0,
            "an old texture or upload outlived the loss"
        );
        assert!(atlas.take_glyphs_invalidated(), "glyphs not invalidated");
        assert!(
            atlas
                .get_or_insert_with(make_image_key(2), &mut || Ok(Some((
                    size(16, 16),
                    std::borrow::Cow::Owned(pixels(size(16, 16), 3))
                ))))
                .is_err(),
            "inserted with no device"
        );

        let new = Devices::new_warp(1).unwrap();
        atlas.attach(&new);

        let mut frames = Frames::new(&new).unwrap();
        let tile_size = size(16, 16);
        let tile = insert_with(&atlas, make_image_key(1), pixels(tile_size, 2), tile_size);
        assert_eq!(
            allocation_count(&new),
            2 + 1,
            "two upload pages and the texture"
        );
        frames.begin().unwrap();
        atlas.flush(&mut frames).unwrap();
        let (readback, pitch, _) = record_texture_readback(&new, &frames, &atlas, tile.texture_id);
        frames.submit(&new.queue).unwrap();
        frames.wait_idle().unwrap();
        let read = read(&readback, pitch * DEFAULT_ATLAS_SIZE.height.0 as usize);
        check_tile(&read, pitch, &tile, &pixels(tile_size, 2));
        assert_eq!(new.debug_layer_errors(), Vec::<String>::new());
        free(&new, [readback]);
    }

    #[test]
    fn atlas_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<D3D12Atlas>();
    }
}
