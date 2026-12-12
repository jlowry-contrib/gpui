//! Application-drawn primitives: GPUI's `Window::paint_custom`, for the Direct3D 12
//! renderer.
//!
//! GPUI's scene is a closed set of primitives (quads, sprites, paths, …). A custom
//! primitive is a rectangle whose contents the application draws itself, with its own
//! root signature and pipeline states, into GPUI's render target and at the primitive's
//! place in the drawing order. Primitives painted after it, such as a popover over a map,
//! cover it as they would any other primitive.
//!
//! Wrap the painter in [`D3D12CustomPaint`] and pass it to `Window::paint_custom`. The
//! renderer ignores painters made for another renderer.
//!
//! Direct3D 12 leaves to the application what Direct3D 11 hides, so the renderer promises
//! four things, the same as the Vulkan renderer's `VulkanCustomPaint`:
//!
//! - **Frames in flight.** The renderer records up to
//!   [`D3D12CustomPrepare::frames_in_flight`] frames ahead of the GPU, each in a frame
//!   slot. While [`D3D12CustomPainter::prepare`] runs for a slot
//!   ([`D3D12CustomPrepare::frame_slot`]), the GPU has finished the last frame that used
//!   that slot, so a painter that keeps one copy of its per-frame data (constants, its own
//!   upload buffers) per slot can write the current one without racing the GPU.
//! - **Lifetime.** The renderer holds a clone of every painter it draws in a frame until
//!   that frame's fence has signalled, so a painter's `Drop` runs only once the GPU no
//!   longer uses its objects. A painter releases its own objects in `Drop`. A resource
//!   a frame writes or reads must outlive that frame's fence: a command list holds no
//!   reference to what it names. The renderer keeps a reference to every resource
//!   [`D3D12CustomPrepare::write_buffer`] and [`D3D12CustomPrepare::write_image`] write
//!   until the frame's fence, but that keeps only the COM object: a placed resource's
//!   memory belongs to the allocator, and freeing its allocation early lets
//!   `gpu_allocator` hand the range to another allocation while the GPU still uses it.
//!   So a painter replacing a resource mid-flight (a buffer that grows, say) frees the
//!   old one only after the fences of the frames that used it, for instance by keeping it
//!   per frame slot until that slot's next `prepare`, or until the painter's `Drop`.
//! - **Memory.** A painter allocates its memory from [`D3D12CustomPrepare::allocator`],
//!   the device's one `gpu_allocator` allocator, and frees it there.
//! - **Device loss.** When the renderer loses its device it calls
//!   [`D3D12CustomPainter::device_lost`] on every painter it has drawn that is still alive,
//!   and the painter drops there every object it made on that device, the allocator
//!   handle included (freeing its allocations into that allocator first). Unlike Vulkan,
//!   Direct3D 12 can't make a new device on the adapter while anything still holds the
//!   lost one, so this is what lets the renderer recover. Afterwards
//!   [`D3D12CustomPrepare::device_generation`] has changed, and the painter rebuilds from
//!   the new device and allocator at its next `prepare`. The renderer never hands a
//!   painter an old device.
//!
//!   The renderer can reach only the painter objects it has drawn, and only while
//!   something keeps them alive. So every object made from `prepare`'s device or
//!   allocator must be owned by, or released through, the painter object passed to
//!   [`D3D12CustomPaint::new`] and kept from frame to frame. Device objects kept elsewhere
//!   (state shared by painters wrapped afresh each frame, objects handed to other code)
//!   are the application's to release on a device loss. Until everything holding the lost
//!   device lets go, recovery waits: each attempt to make the next device fails, and the
//!   failure is logged as a warning every 5 seconds.

use std::any::Any;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, ensure};
use gpu_allocator::d3d12::Allocator;
use gpui::{Bounds, DevicePixels, ScaledPixels, Size};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_COMPARISON_FUNC, D3D12_COMPARISON_FUNC_GREATER, D3D12_FEATURE_DATA_FORMAT_INFO,
        D3D12_FEATURE_FORMAT_INFO, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList,
        ID3D12Resource,
    },
    Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_BC1_TYPELESS, DXGI_FORMAT_BC5_SNORM, DXGI_FORMAT_BC6H_TYPELESS,
        DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_G8R8_G8B8_UNORM, DXGI_FORMAT_R8G8_B8G8_UNORM,
        DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_Y210, DXGI_FORMAT_Y216, DXGI_FORMAT_YUY2,
    },
};
use windows::core::{IUnknown, Interface as _};

use crate::{
    frames::FRAMES_IN_FLIGHT,
    pipelines::{DEPTH_FORMAT, RENDER_TARGET_FORMAT},
    upload::{BUFFER_STATE_AFTER_UPLOAD, UploadArea, record_buffer_upload, record_texture_upload},
};

/// What a pipeline state drawn inside GPUI's frame has to agree with.
///
/// GPUI renders to one render target of [`Self::color_format`], which is *not* an sRGB
/// format: GPUI's own colours are already gamma-encoded, so a painter that wants to match
/// them writes encoded values too. A [`Self::depth_format`] depth buffer is bound with it,
/// which GPUI uses to let opaque quads painted later hide what is under them. A painter's
/// pipeline state is made with these formats (`RTVFormats[0]`, `DSVFormat`) and
/// [`Self::sample_count`], tests depth with [`Self::depth_compare`] and depth writes off
/// (`D3D12_DEPTH_WRITE_MASK_ZERO`), and leaves the viewport alone: the renderer sets the
/// viewport's depth range to this primitive's place in the drawing order before calling
/// the painter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct D3D12CustomTargets {
    /// The format of the render target.
    pub color_format: DXGI_FORMAT,
    /// The format of the depth buffer.
    pub depth_format: DXGI_FORMAT,
    /// The depth comparison GPUI's own pipelines use.
    pub depth_compare: D3D12_COMPARISON_FUNC,
    /// The targets' sample count.
    pub sample_count: u32,
}

impl D3D12CustomTargets {
    /// The renderer's targets.
    pub(crate) const RENDERER: Self = Self {
        color_format: RENDER_TARGET_FORMAT,
        depth_format: DEPTH_FORMAT,
        depth_compare: D3D12_COMPARISON_FUNC_GREATER,
        sample_count: 1,
    };
}

/// Passed to [`D3D12CustomPainter::prepare`], once per frame and painter, before GPUI draws
/// anything of the frame.
pub struct D3D12CustomPrepare<'a> {
    /// The renderer's device.
    ///
    /// For information: [`Self::write_buffer`] and [`Self::write_image`] check resources
    /// against the renderer's device, kept privately, whatever a painter does to this
    /// field.
    pub device: &'a ID3D12Device,
    /// The one direct queue the renderer submits to.
    pub queue: &'a ID3D12CommandQueue,
    /// The device's one memory allocator, from which a painter allocates its memory. A
    /// painter keeps a clone to free its allocations, and lets go of it in
    /// [`D3D12CustomPainter::device_lost`].
    pub allocator: &'a Arc<Mutex<Allocator>>,
    /// The frame's command list, recording, before any of GPUI's draws. Commands recorded
    /// here, such as copies and transitions, run before the frame's drawing. Valid only
    /// during this `prepare` call: it is reset once the frame's slot comes round again.
    ///
    /// For information: [`Self::write_buffer`] and [`Self::write_image`] record into the
    /// frame's command list, kept privately, whatever a painter does to this field.
    pub command_list: &'a ID3D12GraphicsCommandList,
    /// What the painter's pipeline states must agree with.
    pub targets: D3D12CustomTargets,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// The frame slot this frame records into: 0 up to `frames_in_flight - 1`. The GPU
    /// has finished the last frame that used it.
    pub frame_slot: usize,
    /// How many frame slots the renderer uses in turn.
    pub frames_in_flight: usize,
    /// Changes whenever the renderer recovers from a lost device: objects made under
    /// another generation are dropped (see [`D3D12CustomPainter::device_lost`]).
    pub device_generation: u64,
    /// The renderer's device, which the uploads check resources against.
    owner: &'a ID3D12Device,
    /// The frame's command list, which the uploads record into.
    recording: &'a ID3D12GraphicsCommandList,
    /// The resources the uploads wrote, kept by the renderer until the frame's fence.
    written: &'a mut Vec<ID3D12Resource>,
    /// The frame slot's upload area.
    uploads: &'a mut UploadArea,
}

impl<'a> D3D12CustomPrepare<'a> {
    /// The state [`Self::write_buffer`] leaves a buffer in: every read-only use a buffer
    /// has in drawing (`VERTEX_AND_CONSTANT_BUFFER | INDEX_BUFFER | ALL_SHADER_RESOURCE`).
    pub const BUFFER_STATE_AFTER_WRITE: D3D12_RESOURCE_STATES = BUFFER_STATE_AFTER_UPLOAD;

    /// The state [`Self::write_image`] leaves a subresource in.
    pub const IMAGE_STATE_AFTER_WRITE: D3D12_RESOURCE_STATES =
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

    /// Makes the context for one painter's `prepare` in the slot `frame_slot`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per public field, plus the private recording state"
    )]
    pub(crate) fn new(
        device: &'a ID3D12Device,
        queue: &'a ID3D12CommandQueue,
        allocator: &'a Arc<Mutex<Allocator>>,
        command_list: &'a ID3D12GraphicsCommandList,
        viewport_size: Size<DevicePixels>,
        frame_slot: usize,
        device_generation: u64,
        uploads: &'a mut UploadArea,
        written: &'a mut Vec<ID3D12Resource>,
    ) -> Self {
        Self {
            device,
            queue,
            allocator,
            command_list,
            targets: D3D12CustomTargets::RENDERER,
            viewport_size,
            frame_slot,
            frames_in_flight: FRAMES_IN_FLIGHT,
            device_generation,
            owner: device,
            recording: command_list,
            written,
            uploads,
        }
    }

    /// Copies `data` to `offset` in `buffer`, through the frame slot's upload area, and
    /// records the copy into the frame's command list between transitions: from
    /// `state_before` to `COPY_DEST`, and from there to
    /// [`Self::BUFFER_STATE_AFTER_WRITE`].
    ///
    /// The copy is ordered after every earlier command on the queue, so a buffer a frame
    /// still in flight reads may be written: that frame sees the old data, this one the
    /// new.
    ///
    /// `state_before` is the state the buffer is in when the copy runs. Direct3D 12 does
    /// not track it for the application, and buffers decay to `D3D12_RESOURCE_STATE_COMMON`
    /// at the end of every `ExecuteCommandLists`: so across frames it is `COMMON`, and
    /// only a buffer already written or transitioned earlier in this frame's list is in
    /// another state ([`Self::BUFFER_STATE_AFTER_WRITE`] after a `write_buffer`).
    ///
    /// Fails, recording nothing, when `buffer` belongs to another device, is not a buffer,
    /// lives in a `D3D12_HEAP_TYPE_UPLOAD` or `READBACK` heap (write those through their
    /// mapping; the allocator's CPU-visible memory is in custom heaps, which may be
    /// written here), when
    /// `offset..offset + data.len()` is not inside it, or when the upload area can't grow
    /// to hold `data`. Empty `data` records nothing.
    ///
    /// `buffer` must outlive the fence of this frame and of every frame that reads it (see
    /// the module's "Lifetime"). The renderer keeps a reference to it until this frame's
    /// fence; with a placed resource, its allocation must also stay unfreed that long, or
    /// `gpu_allocator` may reuse the range while the GPU still writes it, whatever the
    /// reference count.
    ///
    /// What this can't check is `state_before`. A wrong one is a GPU-side error (the debug
    /// layer reports it; without it the copy or later reads may give wrong results, or the
    /// device may be removed), not a CPU-side write out of bounds.
    pub fn write_buffer(
        &mut self,
        buffer: &ID3D12Resource,
        state_before: D3D12_RESOURCE_STATES,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        check_buffer_write(self.owner, buffer, offset, data.len())?;
        record_buffer_upload(
            self.recording,
            self.uploads,
            buffer,
            state_before,
            offset,
            data,
        )?;
        self.written.push(buffer.clone());
        Ok(())
    }

    /// Copies `data` into the box of `extent` (width, height, depth) texels at `offset`
    /// (x, y, z) of `image`'s `subresource`, through the frame slot's upload area, and
    /// records the copy into the frame's command list between transitions of that
    /// subresource: from `state_before` to `COPY_DEST`, and from there to
    /// [`Self::IMAGE_STATE_AFTER_WRITE`]. Ordered as [`Self::write_buffer`]'s.
    ///
    /// `data` holds the box's rows, depth slice after depth slice, each row starting
    /// `bytes_per_row` after the last; `bytes_per_row` is at least a row of the box.
    ///
    /// `state_before` is the state the subresource is in when the copy runs: a new
    /// texture's initial state, then [`Self::IMAGE_STATE_AFTER_WRITE`] after a write.
    /// Textures, unlike buffers, keep their state across frames (unless made with
    /// `D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS`, which decay to `COMMON` as buffers
    /// do).
    ///
    /// Fails, recording nothing, when `image` belongs to another device, is a buffer, is
    /// multisampled, lives in a `D3D12_HEAP_TYPE_UPLOAD` or `READBACK` heap, has a
    /// block-compressed, packed
    /// or planar format (only formats of one plane and one texel a block are written),
    /// when `subresource` doesn't exist or the box isn't inside it, when `bytes_per_row`
    /// is less than a row of the box or `data` doesn't hold every row, or when the upload
    /// area can't grow to hold it.
    ///
    /// As for [`Self::write_buffer`], `image` (and its allocation) must outlive the fences
    /// of the frames that write or read it, and a wrong `state_before` is a GPU-side error.
    #[expect(
        clippy::too_many_arguments,
        reason = "the signature shared with the Vulkan renderer"
    )]
    pub fn write_image(
        &mut self,
        image: &ID3D12Resource,
        state_before: D3D12_RESOURCE_STATES,
        subresource: u32,
        offset: (u32, u32, u32),
        extent: (u32, u32, u32),
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<()> {
        check_image_write(self.owner, image, subresource, offset, extent)?;
        record_texture_upload(
            self.recording,
            self.uploads,
            image,
            state_before,
            subresource,
            offset,
            extent,
            bytes_per_row,
            data,
        )?;
        self.written.push(image.clone());
        Ok(())
    }

    /// How many pages the upload area holds now, for tests.
    #[cfg(all(test, feature = "test-support"))]
    pub(crate) fn upload_page_count(&self) -> usize {
        self.uploads.page_count()
    }
}

/// Passed to [`D3D12CustomPainter::paint`], between GPUI's own draws.
#[derive(Clone, Copy, Debug)]
pub struct D3D12CustomPaintInfo {
    /// Where the primitive was painted, in device pixels, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The part of the target the painter may draw to: `bounds`, clipped to the content
    /// mask and the target. The scissor rectangle is already set to it, rounded out to
    /// whole pixels.
    pub visible_bounds: Bounds<ScaledPixels>,
    /// The size of the render target.
    pub viewport_size: Size<DevicePixels>,
    /// What the painter's pipeline states must agree with.
    pub targets: D3D12CustomTargets,
}

/// Draws a custom primitive with Direct3D 12.
///
/// The renderer calls the painter on the thread that draws the window.
///
/// Every object a painter makes from [`D3D12CustomPrepare`]'s device or allocator must be
/// owned by, or released through, this painter object, kept alive from frame to frame:
/// on a device loss the renderer can only ask the painters it has drawn to let go
/// ([`device_lost`](Self::device_lost)), and Direct3D 12 makes no new device while
/// anything holds the lost one (see the module's "Device loss").
pub trait D3D12CustomPainter: Send + Sync + 'static {
    /// Creates or updates GPU resources before GPUI draws the frame: pipeline states,
    /// uploads ([`D3D12CustomPrepare::write_buffer`] and
    /// [`D3D12CustomPrepare::write_image`]), copies and transitions. Called once per frame
    /// for each painter in the scene, however many times it was painted.
    fn prepare(&self, context: &mut D3D12CustomPrepare<'_>);

    /// Records draws into `command_list`, with GPUI's render target and depth buffer
    /// bound, the viewport's depth range pinned to this primitive's place in the drawing
    /// order, and the scissor rectangle set to [`D3D12CustomPaintInfo::visible_bounds`].
    ///
    /// The root signature, pipeline state, descriptor heaps, root arguments, primitive
    /// topology and scissor may be replaced freely: the renderer restores its own
    /// afterwards. The viewport and render targets must not be changed. Resources a draw
    /// reads must already be in a state for it (see [`D3D12CustomPainter::prepare`]).
    fn paint(&self, command_list: &ID3D12GraphicsCommandList, info: &D3D12CustomPaintInfo);

    /// The renderer's device is lost: drop every object made on it, the allocator handle
    /// included, freeing allocations into that allocator first. Direct3D 12 can't make a
    /// new device while anything still holds the lost one, so recovery waits on this.
    ///
    /// Called by every renderer that has drawn the painter, once for each loss (or when
    /// such a renderer is dropped during a loss), after the GPU has finished every frame of
    /// the lost device. Only objects this painter object owns or can release are let go:
    /// device objects kept elsewhere, such as state shared by painters wrapped afresh each
    /// frame or objects handed to other code, must be released by the application, and
    /// recovery waits until they are, logging a warning every 5 seconds. The next
    /// [`prepare`](Self::prepare) has a new
    /// [`device_generation`](D3D12CustomPrepare::device_generation), from which the
    /// painter rebuilds.
    fn device_lost(&self);
}

/// The value to pass to `Window::paint_custom` for the Direct3D 12 renderer.
pub struct D3D12CustomPaint(pub Arc<dyn D3D12CustomPainter>);

impl D3D12CustomPaint {
    /// Wraps a painter for `Window::paint_custom`.
    pub fn new(painter: Arc<dyn D3D12CustomPainter>) -> Arc<dyn Any + Send + Sync> {
        Arc::new(Self(painter))
    }
}

/// A painter's identity: its data pointer, without the vtable (which may differ between
/// codegen units for one type).
pub(crate) fn painter_key(painter: &Arc<dyn D3D12CustomPainter>) -> *const () {
    Arc::as_ptr(painter).cast()
}

/// Checks what [`D3D12CustomPrepare::write_buffer`] can about a write of `len` bytes at
/// `offset` into `buffer`.
fn check_buffer_write(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    offset: u64,
    len: usize,
) -> Result<()> {
    check_owner_and_heap(device, buffer)?;
    // SAFETY: plain COM call on a valid resource.
    let desc = unsafe { buffer.GetDesc() };
    ensure!(
        desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER,
        "write_buffer into a texture: use write_image"
    );
    let end = u64::try_from(len)
        .ok()
        .and_then(|len| offset.checked_add(len))
        .with_context(|| format!("a write of {len} bytes at {offset} overflows"))?;
    ensure!(
        end <= desc.Width,
        "a write of bytes {offset}..{end} into a buffer of {} bytes",
        desc.Width
    );
    Ok(())
}

/// Checks what [`D3D12CustomPrepare::write_image`] can about a write of the box at
/// `offset` of `extent` into `image`'s `subresource`. The row layout of the data is
/// checked when it is recorded.
fn check_image_write(
    device: &ID3D12Device,
    image: &ID3D12Resource,
    subresource: u32,
    offset: (u32, u32, u32),
    extent: (u32, u32, u32),
) -> Result<()> {
    check_owner_and_heap(device, image)?;
    // SAFETY: plain COM call on a valid resource.
    let desc = unsafe { image.GetDesc() };
    let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    ensure!(
        is_3d
            || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        "write_image into a buffer: use write_buffer"
    );
    ensure!(
        desc.SampleDesc.Count == 1,
        "write_image into a multisampled texture"
    );
    ensure!(
        !is_compressed_or_packed(desc.Format),
        "write_image into a texture of {:?}: only uncompressed formats of one texel a block",
        desc.Format
    );
    let mut format_info = D3D12_FEATURE_DATA_FORMAT_INFO {
        Format: desc.Format,
        PlaneCount: 0,
    };
    // SAFETY: `format_info` is the structure `D3D12_FEATURE_FORMAT_INFO` asks for, with
    // its size.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            (&raw mut format_info).cast(),
            size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32,
        )
    }
    .with_context(|| format!("Describing the format {:?}", desc.Format))?;
    ensure!(
        format_info.PlaneCount == 1,
        "write_image into a texture of {:?}, of {} planes: only formats of one plane",
        desc.Format,
        format_info.PlaneCount
    );

    let largest = desc.Width.max(u64::from(desc.Height)).max(if is_3d {
        desc.DepthOrArraySize.into()
    } else {
        1
    });
    // 0 at creation means the full chain; the description keeps what was asked for.
    let mips = match u32::from(desc.MipLevels) {
        0 => u64::BITS - largest.leading_zeros(),
        mips => mips,
    };
    let layers = if is_3d {
        1
    } else {
        u32::from(desc.DepthOrArraySize)
    };
    ensure!(
        u64::from(subresource) < u64::from(mips) * u64::from(layers),
        "subresource {subresource} of a texture of {mips} mips and {layers} layers"
    );
    let mip = subresource % mips;
    let size = |full: u64| (full >> mip).max(1);
    let depth = if is_3d {
        size(desc.DepthOrArraySize.into())
    } else {
        1
    };
    let dimensions = (size(desc.Width), size(desc.Height.into()), depth);
    for (axis, start, length, limit) in [
        ("x", offset.0, extent.0, dimensions.0),
        ("y", offset.1, extent.1, dimensions.1),
        ("z", offset.2, extent.2, dimensions.2),
    ] {
        let end = u64::from(start) + u64::from(length);
        ensure!(
            end <= limit,
            "a write of {axis} {start}..{end} into subresource {subresource}, {limit} texels \
             along {axis}"
        );
    }
    Ok(())
}

/// Checks that `resource` was made on `device` and can be a copy's destination (not in an
/// upload or readback heap).
fn check_owner_and_heap(device: &ID3D12Device, resource: &ID3D12Resource) -> Result<()> {
    let mut owner: Option<ID3D12Device> = None;
    // SAFETY: plain COM call on a valid resource; `owner` receives the device.
    unsafe { resource.GetDevice(&mut owner) }.context("Getting the resource's device")?;
    let owner = owner.context("the resource has no device")?;
    // COM identity is the `IUnknown` pointer.
    let identity =
        |device: &ID3D12Device| device.cast::<IUnknown>().map(|unknown| unknown.as_raw());
    ensure!(
        identity(&owner)? == identity(device)?,
        "the resource belongs to another Direct3D 12 device"
    );
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: plain COM call on a valid resource. It fails for reserved resources, which
    // have no heap of their own; any of their tiles may be a copy's destination.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_ok() {
        ensure!(
            heap.Type != D3D12_HEAP_TYPE_UPLOAD && heap.Type != D3D12_HEAP_TYPE_READBACK,
            "the resource is in an upload or readback heap, which can't be a copy's \
             destination"
        );
    }
    Ok(())
}

/// Whether `format` is unknown, block-compressed, or packs two texels a block (the
/// formats `write_image` refuses besides planar ones).
fn is_compressed_or_packed(format: DXGI_FORMAT) -> bool {
    let within = |first: DXGI_FORMAT, last: DXGI_FORMAT| (first.0..=last.0).contains(&format.0);
    format == DXGI_FORMAT_UNKNOWN
        || within(DXGI_FORMAT_BC1_TYPELESS, DXGI_FORMAT_BC5_SNORM)
        || within(DXGI_FORMAT_BC6H_TYPELESS, DXGI_FORMAT_BC7_UNORM_SRGB)
        || [
            DXGI_FORMAT_R8G8_B8G8_UNORM,
            DXGI_FORMAT_G8R8_G8B8_UNORM,
            DXGI_FORMAT_YUY2,
            DXGI_FORMAT_Y210,
            DXGI_FORMAT_Y216,
        ]
        .contains(&format)
}

#[cfg(all(test, feature = "test-support"))]
mod tests {
    use std::mem::ManuallyDrop;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};
    use std::time::Duration;

    use gpu_allocator::{
        MemoryLocation,
        d3d12::{ResourceCategory, ResourceCreateDesc, ResourceStateOrBarrierLayout, ResourceType},
    };
    use gpui::{
        AtlasKey, ContentMask, Corners, Edges, FontId, GlyphId, Hsla, MonochromeSprite,
        PaintCustom, Point, Quad, RenderGlyphParams, Scene, SpriteAnimationId,
        TransformationMatrix, WindowBackgroundAppearance,
    };
    use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE_DEFAULT;
    use windows::Win32::Graphics::{
        Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::D3DCompile, ID3DBlob},
        Direct3D12::{
            D3D_ROOT_SIGNATURE_VERSION_1, D3D12_BLEND_DESC, D3D12_COLOR_WRITE_ENABLE_ALL,
            D3D12_CULL_MODE_NONE, D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_WRITE_MASK_ZERO,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
            D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            D3D12_FENCE_FLAG_NONE, D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
            D3D12_HEAP_FLAG_NONE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC,
            D3D12_RENDER_TARGET_BLEND_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE,
            D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE_CBV,
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
            D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12SerializeRootSignature, ID3D12DescriptorHeap,
            ID3D12Device5, ID3D12Fence, ID3D12PipelineState, ID3D12RootSignature,
        },
        Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC},
    };
    use windows::core::{PCSTR, s};

    use super::*;
    use crate::{
        D3D12Renderer, D3D12Session, FontRenderingParams, Shared, devices::Devices,
        one_device_test_at_a_time, renderer::Output, renderer::descriptor_heap,
        resource::GpuResource,
    };

    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const GREEN_F: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    const RED_F: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

    /// The fill painter's shaders: two triangles of a list over the whole target (the
    /// scissor keeps them in their bounds; a list, so a renderer that kept the painter's
    /// topology would draw half its quads), coloured left of `split` from the constant
    /// buffer and right of it from the 1×1 texture.
    const FILL_HLSL: &str = "
        cbuffer FillParams : register(b0) { float4 color; float split; float3 pad; };
        Texture2D<float4> image : register(t0);
        float4 vs(uint id : SV_VertexID) : SV_Position {
            static const uint corners[6] = { 0, 1, 2, 2, 1, 3 };
            uint corner = corners[id];
            return float4(float(corner & 1) * 2.0 - 1.0, float(corner >> 1) * 2.0 - 1.0, 0.0, 1.0);
        }
        float4 ps(float4 position : SV_Position) : SV_Target {
            if (position.x < split) {
                return color;
            }
            return image.Load(int3(0, 0, 0));
        }
    ";

    fn compile(entry: &str, target: PCSTR) -> Vec<u8> {
        let entry = std::ffi::CString::new(entry).unwrap();
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and names live across the call; the blobs receive the results.
        let result = unsafe {
            D3DCompile(
                FILL_HLSL.as_ptr().cast(),
                FILL_HLSL.len(),
                s!("fill"),
                None,
                None,
                PCSTR(entry.as_ptr().cast()),
                target,
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(error) = result {
            panic!(
                "compiling {entry:?}: {error}: {}",
                errors.map_or_else(String::new, |blob| String::from_utf8_lossy(&blob_bytes(
                    &blob
                ))
                .into_owned())
            );
        }
        blob_bytes(&code.unwrap())
    }

    fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
        // SAFETY: the blob owns `GetBufferSize` bytes at `GetBufferPointer`.
        unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec()
        }
    }

    fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn texture_desc(size: u32, mips: u16, format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: size.into(),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        }
    }

    /// A resource from `allocator`, freed into it when dropped.
    fn create(
        allocator: &Arc<Mutex<Allocator>>,
        desc: &D3D12_RESOURCE_DESC,
        location: MemoryLocation,
        state: D3D12_RESOURCE_STATES,
    ) -> GpuResource {
        let category = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            ResourceCategory::Buffer
        } else {
            ResourceCategory::OtherTexture
        };
        GpuResource::new(
            allocator,
            &ResourceCreateDesc {
                name: "custom paint test resource",
                memory_location: location,
                resource_category: category,
                resource_desc: desc,
                castable_formats: &[],
                clear_value: None,
                initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(state),
                resource_type: &ResourceType::Placed,
            },
        )
        .unwrap()
    }

    /// Records whether a frame's fence had passed when the painter was dropped.
    struct DropHook {
        fence: ID3D12Fence,
        completed_at_drop: Arc<Mutex<Option<u64>>>,
    }

    /// Fills whatever it is given with one opaque colour, which goes through a constant
    /// buffer (`write_buffer`) and a 1×1 texture (`write_image`) the painter allocates
    /// from the renderer's allocator.
    struct Fill {
        /// The colour of each `prepare` in turn; the last one repeats.
        colors: Vec<[f32; 4]>,
        /// Left of this x the colour comes from the constant buffer, right of it from the
        /// texture.
        split: f32,
        resources: Mutex<Option<FillResources>>,
        prepares: AtomicUsize,
        device_losses: AtomicUsize,
        /// The device generation of each build.
        generations: Mutex<Vec<u64>>,
        /// The renderer's frame fence, whose completed value each `prepare` records with
        /// its frame slot.
        frame_fence: Mutex<Option<ID3D12Fence>>,
        prepared_slots: Mutex<Vec<(usize, u64)>>,
        drop_hook: Mutex<Option<DropHook>>,
    }

    struct FillResources {
        generation: u64,
        root_signature: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
        heap: ID3D12DescriptorHeap,
        constants: GpuResource,
        image: GpuResource,
        image_written: bool,
    }

    impl Fill {
        fn new(color: [f32; 4]) -> Arc<Self> {
            Self::with(vec![color], f32::INFINITY)
        }

        fn with(colors: Vec<[f32; 4]>, split: f32) -> Arc<Self> {
            Arc::new(Self {
                colors,
                split,
                resources: Mutex::new(None),
                prepares: AtomicUsize::new(0),
                device_losses: AtomicUsize::new(0),
                generations: Mutex::new(Vec::new()),
                frame_fence: Mutex::new(None),
                prepared_slots: Mutex::new(Vec::new()),
                drop_hook: Mutex::new(None),
            })
        }

        fn prepares(&self) -> usize {
            self.prepares.load(Ordering::SeqCst)
        }

        fn generations(&self) -> Vec<u64> {
            self.generations.lock().unwrap().clone()
        }
    }

    impl FillResources {
        fn new(cx: &D3D12CustomPrepare<'_>) -> Self {
            let device = cx.device;
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let parameters = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: &range,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: parameters.len() as u32,
                pParameters: parameters.as_ptr(),
                ..Default::default()
            };
            let mut blob: Option<ID3DBlob> = None;
            // SAFETY: `desc` and what it points to live across the calls; the blob holds
            // the result.
            let root_signature: ID3D12RootSignature = unsafe {
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                    .unwrap();
                device
                    .CreateRootSignature(0, &blob_bytes(&blob.unwrap()))
                    .unwrap()
            };

            let (vs, ps) = (compile("vs", s!("vs_5_1")), compile("ps", s!("ps_5_1")));
            let mut rtv_formats = [Default::default(); 8];
            rtv_formats[0] = cx.targets.color_format;
            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
                VS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs.as_ptr().cast(),
                    BytecodeLength: vs.len(),
                },
                PS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ps.as_ptr().cast(),
                    BytecodeLength: ps.len(),
                },
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: cx.targets.depth_compare,
                    ..Default::default()
                },
                DSVFormat: cx.targets.depth_format,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: rtv_formats,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: cx.targets.sample_count,
                    Quality: 0,
                },
                ..Default::default()
            };
            // SAFETY: `desc` and the bytecode live across the call.
            let pipeline = unsafe { device.CreateGraphicsPipelineState(&desc) }.unwrap();
            // SAFETY: taken out once, balancing the `clone` above.
            drop(unsafe { ManuallyDrop::take(&mut desc.pRootSignature) });

            let constants = create(
                cx.allocator,
                &buffer_desc(256),
                MemoryLocation::GpuOnly,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let image = create(
                cx.allocator,
                &texture_desc(1, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
                MemoryLocation::GpuOnly,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let heap =
                descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true).unwrap();
            // SAFETY: the view goes into the heap's one descriptor; the texture is live.
            unsafe {
                device.CreateShaderResourceView(
                    image.resource(),
                    None,
                    heap.GetCPUDescriptorHandleForHeapStart(),
                );
            }
            Self {
                generation: cx.device_generation,
                root_signature,
                pipeline,
                heap,
                constants,
                image,
                image_written: false,
            }
        }
    }

    impl D3D12CustomPainter for Fill {
        fn prepare(&self, cx: &mut D3D12CustomPrepare<'_>) {
            let prepare = self.prepares.fetch_add(1, Ordering::SeqCst);
            if let Some(fence) = &*self.frame_fence.lock().unwrap() {
                // SAFETY: plain COM call on a valid fence.
                let completed = unsafe { fence.GetCompletedValue() };
                self.prepared_slots
                    .lock()
                    .unwrap()
                    .push((cx.frame_slot, completed));
            }
            let mut resources = self.resources.lock().unwrap();
            if resources
                .as_ref()
                .is_some_and(|resources| resources.generation != cx.device_generation)
            {
                *resources = None;
            }
            let resources = resources.get_or_insert_with(|| {
                self.generations.lock().unwrap().push(cx.device_generation);
                FillResources::new(cx)
            });

            let [r, g, b, a] = self.colors[prepare.min(self.colors.len() - 1)];
            let params: Vec<u8> = [r, g, b, a, self.split, 0.0, 0.0, 0.0]
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect();
            cx.write_buffer(
                resources.constants.resource(),
                D3D12_RESOURCE_STATE_COMMON,
                0,
                &params,
            )
            .unwrap();
            let texel = [r, g, b, a].map(|channel| (channel * 255.0).round() as u8);
            let state_before = if resources.image_written {
                D3D12CustomPrepare::IMAGE_STATE_AFTER_WRITE
            } else {
                D3D12_RESOURCE_STATE_COMMON
            };
            cx.write_image(
                resources.image.resource(),
                state_before,
                0,
                (0, 0, 0),
                (1, 1, 1),
                4,
                &texel,
            )
            .unwrap();
            resources.image_written = true;
        }

        fn paint(&self, list: &ID3D12GraphicsCommandList, _info: &D3D12CustomPaintInfo) {
            let resources = self.resources.lock().unwrap();
            let resources = resources.as_ref().unwrap();
            // SAFETY: the list is recording GPUI's frame, whose formats the pipeline was
            // made for; the constant buffer and the texture were written in `prepare` and
            // are in states for reading.
            unsafe {
                list.SetGraphicsRootSignature(&resources.root_signature);
                list.SetDescriptorHeaps(&[Some(resources.heap.clone())]);
                list.SetPipelineState(&resources.pipeline);
                list.SetGraphicsRootConstantBufferView(
                    0,
                    resources.constants.resource().GetGPUVirtualAddress(),
                );
                list.SetGraphicsRootDescriptorTable(
                    1,
                    resources.heap.GetGPUDescriptorHandleForHeapStart(),
                );
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(6, 1, 0, 0);
            }
        }

        fn device_lost(&self) {
            self.device_losses.fetch_add(1, Ordering::SeqCst);
            // Frees the buffers into the lost device's allocator, then lets go of it, the
            // pipeline and the heap.
            *self.resources.lock().unwrap() = None;
        }
    }

    impl Drop for Fill {
        fn drop(&mut self) {
            if let Some(hook) = self
                .drop_hook
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                // SAFETY: plain COM call on a valid fence.
                let completed = unsafe { hook.fence.GetCompletedValue() };
                *hook.completed_at_drop.lock().unwrap() = Some(completed);
            }
        }
    }

    /// Runs a closure in `prepare`; draws nothing.
    struct Probe(Box<dyn Fn(&mut D3D12CustomPrepare<'_>) + Send + Sync>);

    impl D3D12CustomPainter for Probe {
        fn prepare(&self, cx: &mut D3D12CustomPrepare<'_>) {
            (self.0)(cx);
        }

        fn paint(&self, _list: &ID3D12GraphicsCommandList, _info: &D3D12CustomPaintInfo) {}

        fn device_lost(&self) {}
    }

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

    fn size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn font_params() -> FontRenderingParams {
        FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
            grayscale_enhanced_contrast: 1.0,
            subpixel_enhanced_contrast: 0.5,
            is_bgr: false,
        }
    }

    /// A headless renderer of `width` × `height` on WARP, and its session's shared devices.
    fn renderer(width: i32, height: i32) -> (Arc<Shared>, D3D12Renderer) {
        let shared = Shared::new(Devices::new_warp).unwrap();
        let renderer = D3D12Renderer::new(
            shared.clone(),
            Output::Texture,
            size(width, height),
            font_params(),
        )
        .unwrap();
        (shared, renderer)
    }

    fn custom(
        bounds: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        painter: Arc<dyn D3D12CustomPainter>,
    ) -> PaintCustom {
        PaintCustom {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds: mask },
            painter: D3D12CustomPaint::new(painter),
        }
    }

    fn solid(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
        Quad {
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: Default::default(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn pixel(image: &image::RgbaImage, x: u32, y: u32) -> [u8; 4] {
        image.get_pixel(x, y).0
    }

    fn render(renderer: &mut D3D12Renderer, scene: &Scene) -> image::RgbaImage {
        renderer
            .render_to_image(scene, WindowBackgroundAppearance::Opaque)
            .unwrap()
    }

    /// One custom primitive of `painter` over the whole 64 × 32 target.
    fn single_scene(painter: Arc<dyn D3D12CustomPainter>) -> Scene {
        let bounds = rect(0.0, 0.0, 64.0, 32.0);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(bounds, bounds, painter));
        scene.finish();
        scene
    }

    /// Puts a wait for a fence the test signals on the session's queue: every frame
    /// submitted after it stays in flight until [`open_after`] signals it.
    fn close_queue(shared: &Shared) -> ID3D12Fence {
        let devices = shared.devices().unwrap();
        // SAFETY: plain COM calls on the session's valid device and queue.
        unsafe {
            let fence: ID3D12Fence = devices
                .device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .unwrap();
            devices.queue.Wait(&fence, 1).unwrap();
            fence
        }
    }

    /// Opens the queue closed by [`close_queue`] from another thread after `delay`.
    fn open_after(gate: &ID3D12Fence, delay: Duration) -> std::thread::JoinHandle<()> {
        let gate = gate.clone();
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            // SAFETY: plain COM call on a valid fence.
            unsafe { gate.Signal(1) }.unwrap();
        })
    }

    #[test]
    fn custom_paint_draws_inside_its_bounds_only() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        let bounds = rect(16.0, 8.0, 32.0, 16.0);
        scene.insert_primitive(custom(bounds, bounds, fill));
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(pixel(&image, 20, 12), GREEN);
        assert_eq!(pixel(&image, 47, 23), GREEN);
        assert_ne!(pixel(&image, 8, 12), GREEN);
        assert_ne!(pixel(&image, 52, 12), GREEN);
        assert_ne!(pixel(&image, 20, 28), GREEN);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn custom_paint_is_clipped_to_its_content_mask() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(
            rect(0.0, 0.0, 64.0, 32.0),
            rect(0.0, 0.0, 32.0, 32.0),
            fill,
        ));
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(pixel(&image, 16, 16), GREEN);
        assert_ne!(pixel(&image, 48, 16), GREEN);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// A scrolled map's custom paint starts left of and above the target: the scissor is
    /// clamped to the target, and a primitive wholly outside it is never painted.
    #[test]
    fn custom_paint_partly_off_the_target_draws_its_visible_part() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let outside = Fill::new(RED_F);
        let mut scene = Scene::default();
        let bounds = rect(-16.0, -8.0, 48.0, 32.0);
        scene.insert_primitive(custom(bounds, bounds, fill));
        let beyond = rect(80.0, 0.0, 16.0, 16.0);
        scene.insert_primitive(custom(beyond, beyond, outside.clone()));
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(pixel(&image, 8, 8), GREEN);
        assert_ne!(pixel(&image, 40, 8), GREEN);
        assert_ne!(pixel(&image, 8, 28), GREEN);
        assert_eq!(outside.prepares(), 1, "prepared as part of the scene");
        assert!(
            image.pixels().all(|pixel| pixel.0 != RED),
            "painted outside the target"
        );
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn custom_paint_keeps_its_place_in_the_drawing_order() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        // Under the map, then the map, then over it: red is hidden where they overlap,
        // blue shows.
        scene.insert_primitive(solid(rect(0.0, 0.0, 24.0, 32.0), gpui::red()));
        scene.insert_primitive(custom(
            rect(8.0, 0.0, 48.0, 32.0),
            rect(8.0, 0.0, 48.0, 32.0),
            fill,
        ));
        scene.insert_primitive(solid(rect(40.0, 0.0, 24.0, 32.0), gpui::blue()));
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(pixel(&image, 4, 16), RED);
        assert_eq!(pixel(&image, 16, 16), GREEN);
        assert_eq!(pixel(&image, 32, 16), GREEN);
        assert_eq!(pixel(&image, 48, 16), BLUE);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// After the painter has replaced the root signature, pipeline state, descriptor
    /// heap, topology and scissor, GPUI's quads and sprites draw as before.
    #[test]
    fn gpui_draws_normally_after_a_custom_paint() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let atlas = renderer.sprite_atlas();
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
                &mut || Ok(Some((size(8, 12), std::borrow::Cow::Owned(vec![255; 96])))),
            )
            .unwrap()
            .unwrap();
        let fill = Fill::new(GREEN_F);
        let mut scene = Scene::default();
        scene.insert_primitive(custom(
            rect(0.0, 0.0, 32.0, 32.0),
            rect(0.0, 0.0, 32.0, 32.0),
            fill,
        ));
        // Both overlap the custom primitive, so they are drawn in later batches.
        scene.insert_primitive(solid(rect(16.0, 0.0, 48.0, 32.0), gpui::blue()));
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile,
            bounds: rect(4.0, 8.0, 8.0, 12.0),
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 64.0, 32.0),
            },
            color: gpui::blue(),
            transformation: TransformationMatrix::unit(),
        });
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(pixel(&image, 2, 2), GREEN);
        assert_eq!(pixel(&image, 24, 16), BLUE);
        // The quad's far corner: only the first of its two strip triangles would cover it
        // under the painter's triangle-list topology.
        assert_eq!(pixel(&image, 62, 30), BLUE);
        let [red, green, blue, alpha] = pixel(&image, 8, 14);
        assert!(
            red < 32 && green < 32 && blue > 223 && alpha == 255,
            "the sprite over the custom paint: {:?}",
            [red, green, blue, alpha]
        );
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    #[test]
    fn each_painter_prepares_once_per_frame() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let other = Fill::new(RED_F);
        let mut scene = Scene::default();
        for (x, y, painter) in [(0.0, 0.0, &fill), (32.0, 0.0, &fill), (0.0, 16.0, &other)] {
            let bounds = rect(x, y, 16.0, 16.0);
            scene.insert_primitive(custom(bounds, bounds, painter.clone()));
        }
        scene.finish();

        let image = render(&mut renderer, &scene);
        assert_eq!(fill.prepares(), 1);
        assert_eq!(other.prepares(), 1);
        assert_eq!(pixel(&image, 8, 8), GREEN);
        assert_eq!(pixel(&image, 40, 8), GREEN);
        assert_eq!(pixel(&image, 8, 24), RED);
        render(&mut renderer, &scene);
        assert_eq!((fill.prepares(), other.prepares()), (2, 2));
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// Rule 1: when `prepare` runs for a slot, the GPU has finished that slot's last frame.
    /// The queue is held, so frames 1 and 2 stay in flight; frame 3, in frame 1's slot,
    /// prepares only once frame 1 has finished.
    #[test]
    fn prepare_runs_after_the_slots_last_frame_finished() {
        let _one = one_device_test_at_a_time();
        let (shared, mut renderer) = renderer(64, 32);
        renderer
            .draw(&Scene::default(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        let fill = Fill::new(GREEN_F);
        *fill.frame_fence.lock().unwrap() = renderer.frame_fence();
        let scene = single_scene(fill.clone());
        let gate = close_queue(&shared);

        let mut values = Vec::new();
        for frame in 0..3 {
            let opener = (frame == 2).then(|| open_after(&gate, Duration::from_millis(300)));
            renderer
                .draw(&scene, WindowBackgroundAppearance::Opaque)
                .unwrap();
            values.push(renderer.fence_values().1);
            if let Some(opener) = opener {
                opener.join().unwrap();
            }
        }
        let prepared = fill.prepared_slots.lock().unwrap().clone();
        assert_eq!(
            prepared.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            [1, 0, 1],
            "the frames' slots (the empty first frame took slot 0)"
        );
        assert!(
            prepared[0].1 < values[0] && prepared[1].1 < values[0],
            "the queue was not held: {prepared:?}, frame values {values:?}"
        );
        assert!(
            prepared[2].1 >= values[0],
            "frame 3 prepared before frame 1, in its slot, finished: {prepared:?}, frame \
             values {values:?}"
        );
        drop((scene, fill));
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// Rule 2: the renderer holds a painter until the fence of the last frame that drew
    /// it. The queue is held, so the frame is still in flight when the application lets
    /// go of the painter.
    #[test]
    fn painter_is_kept_until_its_frames_fence() {
        let _one = one_device_test_at_a_time();
        let (shared, mut renderer) = renderer(64, 32);
        let fill = Fill::new(GREEN_F);
        let scene = single_scene(fill.clone());
        let gate = close_queue(&shared);
        renderer
            .draw(&scene, WindowBackgroundAppearance::Opaque)
            .unwrap();
        let painted = renderer.fence_values().1;
        let completed_at_drop = Arc::new(Mutex::new(None));
        *fill.drop_hook.lock().unwrap() = Some(DropHook {
            fence: renderer.frame_fence().unwrap(),
            completed_at_drop: completed_at_drop.clone(),
        });

        drop((scene, fill));
        assert_eq!(
            *completed_at_drop.lock().unwrap(),
            None,
            "held by the frame"
        );
        // The next frame uses the other slot.
        renderer
            .draw(&Scene::default(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        assert_eq!(
            *completed_at_drop.lock().unwrap(),
            None,
            "dropped by another slot's frame"
        );
        // The one after reuses the painter's slot, once its fence has signalled.
        let opener = open_after(&gate, Duration::from_millis(300));
        renderer
            .draw(&Scene::default(), WindowBackgroundAppearance::Opaque)
            .unwrap();
        opener.join().unwrap();
        let completed = completed_at_drop.lock().unwrap().expect("dropped by now");
        assert!(
            completed >= painted,
            "dropped at fence value {completed}, before its frame's {painted}"
        );
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// A `write_buffer` (left half) and a `write_image` (right half) to resources the
    /// previous frame still reads show the new data in the next frame and the old in the
    /// previous one. The queue is held until both frames are recorded.
    #[test]
    fn write_buffer_in_prepare_changes_only_the_next_frame() {
        let _one = one_device_test_at_a_time();
        let (shared, mut renderer) = renderer(64, 32);
        let fill = Fill::with(vec![GREEN_F, RED_F], 32.0);
        let scene = single_scene(fill);
        let gate = close_queue(&shared);
        let opener = open_after(&gate, Duration::from_millis(300));
        let images = renderer.render_frames_to_images(&[&scene, &scene]).unwrap();
        opener.join().unwrap();
        assert_eq!(pixel(&images[0], 16, 16), GREEN, "frame N's buffer");
        assert_eq!(pixel(&images[0], 48, 16), GREEN, "frame N's image");
        assert_eq!(pixel(&images[1], 16, 16), RED, "frame N + 1's buffer");
        assert_eq!(pixel(&images[1], 48, 16), RED, "frame N + 1's image");
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// Rule 4: the painter lets go of its buffer, texture and allocator in `device_lost`,
    /// so the session can make the next device; it rebuilds at its next `prepare`, which
    /// carries the new generation.
    #[test]
    fn painter_sees_new_device_generation_after_recovery() {
        let _one = one_device_test_at_a_time();
        let session = D3D12Session::new_warp(true).unwrap();
        let mut renderer = D3D12Renderer::new(
            session.shared.clone(),
            Output::Texture,
            size(64, 32),
            font_params(),
        )
        .unwrap();
        let fill = Fill::new(GREEN_F);
        let scene = single_scene(fill.clone());
        assert_eq!(pixel(&render(&mut renderer, &scene), 32, 16), GREEN);
        let generation = renderer.device_generation().unwrap();
        assert_eq!(fill.generations(), [generation]);

        let recovered: Arc<Mutex<Option<D3D12Session>>> = Arc::default();
        let mut monitor = session.device_monitor({
            let recovered = recovered.clone();
            move |session| *recovered.lock().unwrap() = Some(session.clone())
        });
        {
            let device: ID3D12Device5 = renderer.device().unwrap().cast().unwrap();
            // SAFETY: plain COM call; removing the device is what the test is for.
            unsafe { device.RemoveDevice() };
        }
        monitor().unwrap();
        let snapshot = recovered
            .lock()
            .unwrap()
            .take()
            .expect("the monitor reported the device loss");
        snapshot.recover_renderer(&mut renderer).unwrap();
        assert_eq!(fill.device_losses.load(Ordering::SeqCst), 1);
        assert!(fill.resources.lock().unwrap().is_none(), "kept its objects");

        // The painter, still alive in the scene, no longer holds the lost device.
        renderer.mark_drawable();
        assert_eq!(renderer.device_generation(), Some(generation + 1));
        assert_eq!(pixel(&render(&mut renderer, &scene), 32, 16), GREEN);
        assert_eq!(fill.generations(), [generation, generation + 1]);
        assert_eq!(fill.device_losses.load(Ordering::SeqCst), 1);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// The uploads refuse, recording nothing, what they can check is wrong.
    #[test]
    fn writes_refuse_what_they_can_check() {
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(64, 32);
        let errors: Arc<Mutex<Vec<String>>> = Arc::default();
        let kept: Arc<Mutex<Vec<GpuResource>>> = Arc::default();
        let probe = Arc::new(Probe(Box::new({
            let (errors, kept) = (errors.clone(), kept.clone());
            move |cx: &mut D3D12CustomPrepare<'_>| {
                let common = D3D12_RESOURCE_STATE_COMMON;
                let default = |desc: &D3D12_RESOURCE_DESC| {
                    create(cx.allocator, desc, MemoryLocation::GpuOnly, common)
                };
                let buffer = default(&buffer_desc(256));
                let texture = default(&texture_desc(8, 2, DXGI_FORMAT_R8G8B8A8_UNORM));
                let compressed = default(&texture_desc(4, 1, DXGI_FORMAT_BC1_UNORM));
                // An upload heap proper: gpu-allocator's CPU-visible memory is in custom
                // heaps, which may be copied into.
                let mut upload: Option<ID3D12Resource> = None;
                // SAFETY: the descriptions live across the call; `upload` receives the
                // buffer.
                unsafe {
                    cx.device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_UPLOAD,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &buffer_desc(256),
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut upload,
                    )
                }
                .unwrap();
                let upload = upload.unwrap();
                let bytes = [0u8; 256];
                let image = |cx: &mut D3D12CustomPrepare<'_>,
                             resource: &GpuResource,
                             subresource,
                             offset,
                             extent| {
                    cx.write_image(
                        resource.resource(),
                        common,
                        subresource,
                        offset,
                        extent,
                        32,
                        &bytes,
                    )
                };
                let results = [
                    cx.write_buffer(buffer.resource(), common, 200, &bytes[..100]),
                    cx.write_buffer(buffer.resource(), common, u64::MAX, &bytes[..1]),
                    cx.write_buffer(texture.resource(), common, 0, &bytes[..4]),
                    cx.write_buffer(&upload, common, 0, &bytes[..4]),
                    image(cx, &buffer, 0, (0, 0, 0), (1, 1, 1)),
                    image(cx, &compressed, 0, (0, 0, 0), (4, 4, 1)),
                    image(cx, &texture, 2, (0, 0, 0), (1, 1, 1)),
                    image(cx, &texture, 1, (2, 0, 0), (4, 1, 1)),
                    image(cx, &texture, 0, (0, 0, 0), (8, 1, 2)),
                    // A row of 8 texels is 32 bytes; 31 is short.
                    cx.write_image(
                        texture.resource(),
                        common,
                        0,
                        (0, 0, 0),
                        (8, 1, 1),
                        31,
                        &bytes,
                    ),
                ];
                let mut errors = errors.lock().unwrap();
                for result in results {
                    errors.push(match result {
                        Ok(()) => "accepted".to_owned(),
                        Err(error) => format!("{error:#}"),
                    });
                }
                // What is right is accepted, in the same frame.
                cx.write_buffer(buffer.resource(), common, 0, &bytes)
                    .unwrap();
                image(cx, &texture, 1, (0, 0, 0), (4, 4, 1)).unwrap();
                kept.lock().unwrap().extend([buffer, texture, compressed]);
            }
        })));
        render(&mut renderer, &single_scene(probe));
        let errors = errors.lock().unwrap().clone();
        let expected = [
            "into a buffer of 256 bytes",
            "overflows",
            "write_buffer into a texture",
            "upload or readback heap",
            "write_image into a buffer",
            "only uncompressed formats",
            "subresource 2 of a texture of 2 mips",
            "a write of x 2..6 into subresource 1",
            "a write of z 0..2",
            "bytes_per_row 31",
        ];
        assert_eq!(errors.len(), expected.len(), "{errors:#?}");
        for (error, expected) in errors.iter().zip(expected) {
            assert!(error.contains(expected), "{error:?} lacks {expected:?}");
        }
        drop(kept);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// A write larger than the slot's upload area grows it.
    #[test]
    fn a_write_larger_than_the_upload_area_grows_it() {
        const SIZE: usize = 5 << 20;
        let _one = one_device_test_at_a_time();
        let (_, mut renderer) = renderer(16, 16);
        let pages: Arc<Mutex<Option<(usize, usize)>>> = Arc::default();
        let kept: Arc<Mutex<Vec<GpuResource>>> = Arc::default();
        let probe = Arc::new(Probe(Box::new({
            let (pages, kept) = (pages.clone(), kept.clone());
            move |cx: &mut D3D12CustomPrepare<'_>| {
                let buffer = create(
                    cx.allocator,
                    &buffer_desc(SIZE as u64),
                    MemoryLocation::GpuOnly,
                    D3D12_RESOURCE_STATE_COMMON,
                );
                let before = cx.upload_page_count();
                cx.write_buffer(
                    buffer.resource(),
                    D3D12_RESOURCE_STATE_COMMON,
                    0,
                    &vec![7; SIZE],
                )
                .unwrap();
                *pages.lock().unwrap() = Some((before, cx.upload_page_count()));
                kept.lock().unwrap().push(buffer);
            }
        })));
        render(&mut renderer, &single_scene(probe));
        assert_eq!(*pages.lock().unwrap(), Some((1, 2)));
        drop(kept);
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// The public count of COM references to `resource`.
    fn ref_count(resource: &ID3D12Resource) -> u32 {
        let raw = resource.as_raw();
        // SAFETY: `resource` keeps the object alive; AddRef then Release leaves its count
        // as it was, and Release returns it.
        unsafe {
            let vtable = &**raw.cast::<*const windows::core::IUnknown_Vtbl>();
            (vtable.AddRef)(raw);
            (vtable.Release)(raw)
        }
    }

    /// A buffer the painter writes, then drops in the same `prepare`, is kept by the
    /// renderer until the frame's fence. The queue is held, so the frame is in flight.
    #[test]
    fn a_written_resource_dropped_in_prepare_lives_until_the_fence() {
        let _one = one_device_test_at_a_time();
        let (shared, mut renderer) = renderer(64, 32);
        let observer: Arc<Mutex<Option<ID3D12Resource>>> = Arc::default();
        let probe = Arc::new(Probe(Box::new({
            let observer = observer.clone();
            move |cx: &mut D3D12CustomPrepare<'_>| {
                let mut buffer: Option<ID3D12Resource> = None;
                // SAFETY: the descriptions live across the call; `buffer` receives it.
                unsafe {
                    cx.device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &buffer_desc(256),
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                }
                .unwrap();
                let buffer = buffer.unwrap();
                cx.write_buffer(&buffer, D3D12_RESOURCE_STATE_COMMON, 0, &[1; 256])
                    .unwrap();
                *observer.lock().unwrap() = Some(buffer.clone());
                // The painter lets go of its own reference.
                drop(buffer);
            }
        })));
        let scene = single_scene(probe);
        let gate = close_queue(&shared);
        renderer
            .draw(&scene, WindowBackgroundAppearance::Opaque)
            .unwrap();
        let buffer = observer.lock().unwrap().take().expect("prepared");
        assert_eq!(ref_count(&buffer), 2, "not held for the frame in flight");

        let opener = open_after(&gate, Duration::from_millis(300));
        render(&mut renderer, &Scene::default());
        opener.join().unwrap();
        assert_eq!(ref_count(&buffer), 1, "held past the frame's fence");
        assert_eq!(renderer.debug_layer_errors(), Vec::<String>::new());
    }

    /// A renderer dropped during a device loss, never recovered, still tells the painters
    /// only it drew to let go of the lost device, so the session's other renderer recovers.
    #[test]
    fn a_renderer_dropped_during_a_loss_tells_its_painters() {
        let _one = one_device_test_at_a_time();
        let session = D3D12Session::new_warp(true).unwrap();
        let new_renderer = || {
            D3D12Renderer::new(
                session.shared.clone(),
                Output::Texture,
                size(64, 32),
                font_params(),
            )
            .unwrap()
        };
        let mut first = new_renderer();
        let mut second = new_renderer();
        let fill = Fill::new(GREEN_F);
        let scene = single_scene(fill.clone());
        render(&mut first, &scene);
        render(&mut second, &Scene::default());
        let generation = second.device_generation().unwrap();

        let recovered: Arc<Mutex<Option<D3D12Session>>> = Arc::default();
        let mut monitor = session.device_monitor({
            let recovered = recovered.clone();
            move |session| *recovered.lock().unwrap() = Some(session.clone())
        });
        {
            let device: ID3D12Device5 = first.device().unwrap().cast().unwrap();
            // SAFETY: plain COM call; removing the device is what the test is for.
            unsafe { device.RemoveDevice() };
        }
        monitor().unwrap();
        let snapshot = recovered
            .lock()
            .unwrap()
            .take()
            .expect("the monitor reported the device loss");
        drop(first);
        assert_eq!(fill.device_losses.load(Ordering::SeqCst), 1);
        assert!(fill.resources.lock().unwrap().is_none(), "kept its objects");

        snapshot.recover_renderer(&mut second).unwrap();
        second.mark_drawable();
        assert_eq!(second.device_generation(), Some(generation + 1));
        assert_eq!(pixel(&render(&mut second, &scene), 32, 16), GREEN);
        assert_eq!(fill.generations(), [generation, generation + 1]);
        assert_eq!(second.debug_layer_errors(), Vec::<String>::new());
    }
}
