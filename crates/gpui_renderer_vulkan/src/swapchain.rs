//! A window's swapchain, and the choices it is made from: its extent, present mode,
//! composite alpha and format, as `gpui_renderer_wgpu`'s `surface_configuration` makes
//! them for a wgpu surface.

use anyhow::{Context as _, Result, bail};
use ash::vk;
use gpui::{DevicePixels, Size};

use crate::vulkan_renderer::RenderTarget;

/// The extent of a swapchain for a window of `requested` size: the surface's own extent
/// when it fixes one, else `requested` clamped to the surface's limits. `None` when either
/// has no area (a window resized to nothing, or minimised): nothing can be drawn.
pub(crate) fn swapchain_extent(
    capabilities: &vk::SurfaceCapabilitiesKHR,
    requested: Size<DevicePixels>,
) -> Option<vk::Extent2D> {
    if requested.width.0 <= 0 || requested.height.0 <= 0 {
        return None;
    }
    // 0xFFFFFFFF: the surface takes the swapchain's size, as Wayland's do.
    let extent = if capabilities.current_extent.width == u32::MAX {
        let clamp = |requested: i32, min: u32, max: u32| (requested as u32).max(min).min(max);
        vk::Extent2D {
            width: clamp(
                requested.width.0,
                capabilities.min_image_extent.width,
                capabilities.max_image_extent.width,
            ),
            height: clamp(
                requested.height.0,
                capabilities.min_image_extent.height,
                capabilities.max_image_extent.height,
            ),
        }
    } else {
        capabilities.current_extent
    };
    (extent.width > 0 && extent.height > 0).then_some(extent)
}

/// `preferred` when the surface offers it, else FIFO, which every surface has. As
/// `WgpuSurfaceConfig::preferred_present_mode` falls back.
pub(crate) fn choose_present_mode(
    available: &[vk::PresentModeKHR],
    preferred: Option<vk::PresentModeKHR>,
) -> vk::PresentModeKHR {
    preferred
        .filter(|mode| available.contains(mode))
        .unwrap_or(vk::PresentModeKHR::FIFO)
}

/// How the compositor blends the window. A transparent window prefers premultiplied
/// alpha, then post-multiplied, then whatever the compositor's own setting is (`INHERIT`),
/// then opaque; an opaque window prefers opaque, then `INHERIT`. With none of those, the
/// first mode the surface offers. Whether the pipelines blend premultiplied follows from
/// the result ([`is_premultiplied`]), as wgpu's does from its alpha mode.
pub(crate) fn choose_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
    transparent: bool,
) -> vk::CompositeAlphaFlagsKHR {
    use vk::CompositeAlphaFlagsKHR as Alpha;
    let preferences: &[Alpha] = if transparent {
        &[
            Alpha::PRE_MULTIPLIED,
            Alpha::POST_MULTIPLIED,
            Alpha::INHERIT,
            Alpha::OPAQUE,
        ]
    } else {
        &[Alpha::OPAQUE, Alpha::INHERIT]
    };
    preferences
        .iter()
        .copied()
        .find(|&mode| supported.contains(mode))
        .unwrap_or_else(|| {
            // The lowest bit set: the first mode the surface offers. Every surface offers
            // one; OPAQUE stands in should one report none.
            let bits = supported.as_raw();
            if bits == 0 {
                Alpha::OPAQUE
            } else {
                Alpha::from_raw(bits.isolate_lowest_one())
            }
        })
}

/// Whether the pipelines blend with premultiplied alpha under `composite_alpha`: only
/// for `PRE_MULTIPLIED`, as wgpu's renderer for `CompositeAlphaMode::PreMultiplied`.
pub(crate) fn is_premultiplied(composite_alpha: vk::CompositeAlphaFlagsKHR) -> bool {
    composite_alpha == vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
}

/// `B8G8R8A8_UNORM`, else `R8G8B8A8_UNORM`, as the wgpu renderer prefers them. Never an
/// sRGB format: the shaders write gamma-encoded colours, as they do on wgpu.
pub(crate) fn choose_surface_format(
    formats: &[vk::SurfaceFormatKHR],
) -> Option<vk::SurfaceFormatKHR> {
    // A lone UNDEFINED: the surface takes any format.
    if let [only] = formats
        && only.format == vk::Format::UNDEFINED
    {
        return Some(vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        });
    }
    [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
        .iter()
        .find_map(|&wanted| {
            formats
                .iter()
                .find(|format| {
                    format.format == wanted
                        && format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .copied()
        })
}

/// What a swapchain is made with, chosen from the surface's capabilities.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwapchainConfig {
    pub(crate) format: vk::SurfaceFormatKHR,
    pub(crate) extent: vk::Extent2D,
    pub(crate) present_mode: vk::PresentModeKHR,
    pub(crate) composite_alpha: vk::CompositeAlphaFlagsKHR,
    min_image_count: u32,
    pre_transform: vk::SurfaceTransformFlagsKHR,
}

impl SwapchainConfig {
    /// The configuration for a window of `size` on `surface`; `None` when it has no area.
    pub(crate) fn choose(
        surface_loader: &ash::khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        size: Size<DevicePixels>,
        transparent: bool,
        preferred_present_mode: Option<vk::PresentModeKHR>,
    ) -> Result<Option<Self>> {
        // SAFETY: the surface and physical device belong to the loader's instance.
        let capabilities = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
        }
        .context("querying the surface's capabilities")?;
        let Some(extent) = swapchain_extent(&capabilities, size) else {
            return Ok(None);
        };
        // SAFETY: as above.
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
                .context("querying the surface's formats")?;
        let Some(format) = choose_surface_format(&formats) else {
            bail!("the surface offers neither B8G8R8A8_UNORM nor R8G8B8A8_UNORM: {formats:?}");
        };
        // SAFETY: as above.
        let present_modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
        }
        .context("querying the surface's present modes")?;
        // As wgpu's `desired_maximum_frame_latency: 2`: an image more than the frames in
        // flight, within the surface's limits (a maximum of 0 is none).
        let mut min_image_count = capabilities.min_image_count.max(3);
        if capabilities.max_image_count > 0 {
            min_image_count = min_image_count.min(capabilities.max_image_count);
        }
        let pre_transform = if capabilities
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            capabilities.current_transform
        };
        Ok(Some(Self {
            format,
            extent,
            present_mode: choose_present_mode(&present_modes, preferred_present_mode),
            composite_alpha: choose_composite_alpha(
                capabilities.supported_composite_alpha,
                transparent,
            ),
            min_image_count,
            pre_transform,
        }))
    }

    /// The composite alpha a window that is `transparent` gets on `surface`.
    pub(crate) fn composite_alpha(
        surface_loader: &ash::khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        transparent: bool,
    ) -> Result<vk::CompositeAlphaFlagsKHR> {
        // SAFETY: the surface and physical device belong to the loader's instance.
        let capabilities = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
        }
        .context("querying the surface's capabilities")?;
        Ok(choose_composite_alpha(
            capabilities.supported_composite_alpha,
            transparent,
        ))
    }

    /// The format the surface offers, without a size: what a window's pipelines are made
    /// for before its first swapchain.
    pub(crate) fn surface_format(
        surface_loader: &ash::khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Result<vk::SurfaceFormatKHR> {
        // SAFETY: the surface and physical device belong to the loader's instance.
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
                .context("querying the surface's formats")?;
        choose_surface_format(&formats).with_context(|| {
            format!("the surface offers neither B8G8R8A8_UNORM nor R8G8B8A8_UNORM: {formats:?}")
        })
    }
}

/// A swapchain, its images' views, and one semaphore per image, which the frame drawing
/// into the image signals and its presentation waits on. Drop it only once the queue is
/// idle: presentations wait on those semaphores.
pub(crate) struct Swapchain {
    loader: ash::khr::swapchain::Device,
    device: ash::Device,
    pub(crate) handle: vk::SwapchainKHR,
    pub(crate) config: SwapchainConfig,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    rendered: Vec<vk::Semaphore>,
}

impl Swapchain {
    /// A swapchain on `surface` made with `config`, replacing `old` (or null). The caller
    /// destroys `old` afterwards.
    pub(crate) fn new(
        loader: &ash::khr::swapchain::Device,
        device: &ash::Device,
        surface: vk::SurfaceKHR,
        config: SwapchainConfig,
        old: vk::SwapchainKHR,
    ) -> Result<Self> {
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(config.min_image_count)
            .image_format(config.format.format)
            .image_color_space(config.format.color_space)
            .image_extent(config.extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(config.pre_transform)
            .composite_alpha(config.composite_alpha)
            .present_mode(config.present_mode)
            .clipped(true)
            .old_swapchain(old);
        // SAFETY: the surface is live and supports the queue family, and every value in
        // `config` came from its capabilities.
        let handle =
            unsafe { loader.create_swapchain(&info, None) }.context("creating the swapchain")?;
        let mut swapchain = Self {
            loader: loader.clone(),
            device: device.clone(),
            handle,
            config,
            images: Vec::new(),
            views: Vec::new(),
            rendered: Vec::new(),
        };
        // On an error, dropping `swapchain` destroys what was made so far.
        // SAFETY: the swapchain was just created by this loader.
        swapchain.images = unsafe { loader.get_swapchain_images(handle) }
            .context("listing the swapchain's images")?;
        for &image in &swapchain.images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(config.format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: the image belongs to the swapchain, on this device, in this format.
            let view = unsafe { device.create_image_view(&view_info, None) }
                .context("creating a swapchain image's view")?;
            swapchain.views.push(view);
            // SAFETY: a valid create info on a live device.
            let semaphore =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .context("creating a swapchain image's semaphore")?;
            swapchain.rendered.push(semaphore);
        }
        Ok(swapchain)
    }

    /// Image `index` as the core draws into it, left ready to present.
    pub(crate) fn target(&self, index: u32) -> RenderTarget {
        let index = index as usize;
        RenderTarget {
            image: self.images[index],
            view: self.views[index],
            format: self.config.format.format,
            extent: self.config.extent,
            layout_after: vk::ImageLayout::PRESENT_SRC_KHR,
        }
    }

    /// The semaphore image `index`'s frame signals and its presentation waits on.
    pub(crate) fn rendered(&self, index: u32) -> vk::Semaphore {
        self.rendered[index as usize]
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // SAFETY: the queue is idle (the owner waited), so no frame or presentation uses
        // the semaphores, views or images; each was made here and is destroyed once.
        unsafe {
            for &semaphore in &self.rendered {
                self.device.destroy_semaphore(semaphore, None);
            }
            for &view in &self.views {
                self.device.destroy_image_view(view, None);
            }
            self.loader.destroy_swapchain(self.handle, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capabilities(
        current: vk::Extent2D,
        min: vk::Extent2D,
        max: vk::Extent2D,
    ) -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR {
            current_extent: current,
            min_image_extent: min,
            max_image_extent: max,
            ..Default::default()
        }
    }

    fn extent(width: u32, height: u32) -> vk::Extent2D {
        vk::Extent2D { width, height }
    }

    fn size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    /// The surface takes the swapchain's size, as Wayland's do.
    const UNFIXED: vk::Extent2D = vk::Extent2D {
        width: u32::MAX,
        height: u32::MAX,
    };

    #[test]
    fn a_zero_sized_window_has_no_swapchain_extent() {
        let caps = capabilities(UNFIXED, extent(1, 1), extent(16384, 16384));
        assert_eq!(swapchain_extent(&caps, size(0, 0)), None);
        assert_eq!(swapchain_extent(&caps, size(0, 600)), None);
        assert_eq!(swapchain_extent(&caps, size(800, 0)), None);
        assert_eq!(swapchain_extent(&caps, size(-4, 600)), None);
        // A surface that fixes its extent at zero (a minimised window elsewhere).
        let minimised = capabilities(extent(0, 0), extent(0, 0), extent(0, 0));
        assert_eq!(swapchain_extent(&minimised, size(800, 600)), None);
    }

    #[test]
    fn the_extent_is_clamped_to_the_surfaces_limits() {
        let caps = capabilities(UNFIXED, extent(64, 32), extent(4096, 2048));
        assert_eq!(
            swapchain_extent(&caps, size(800, 600)),
            Some(extent(800, 600))
        );
        assert_eq!(
            swapchain_extent(&caps, size(8000, 6000)),
            Some(extent(4096, 2048))
        );
        assert_eq!(swapchain_extent(&caps, size(8, 4)), Some(extent(64, 32)));
    }

    #[test]
    fn the_current_extent_wins_when_the_surface_fixes_it() {
        let caps = capabilities(extent(1024, 768), extent(1, 1), extent(4096, 4096));
        assert_eq!(
            swapchain_extent(&caps, size(800, 600)),
            Some(extent(1024, 768))
        );
    }

    #[test]
    fn mailbox_is_used_when_available_and_fifo_otherwise() {
        use vk::PresentModeKHR as Mode;
        let preferred = Some(Mode::MAILBOX);
        assert_eq!(
            choose_present_mode(&[Mode::FIFO, Mode::MAILBOX, Mode::IMMEDIATE], preferred),
            Mode::MAILBOX
        );
        assert_eq!(
            choose_present_mode(&[Mode::IMMEDIATE, Mode::FIFO], preferred),
            Mode::FIFO
        );
        assert_eq!(
            choose_present_mode(&[Mode::FIFO, Mode::MAILBOX], None),
            Mode::FIFO
        );
    }

    #[test]
    fn a_transparent_window_prefers_premultiplied_alpha() {
        use vk::CompositeAlphaFlagsKHR as Alpha;
        let all = Alpha::OPAQUE | Alpha::PRE_MULTIPLIED | Alpha::POST_MULTIPLIED | Alpha::INHERIT;
        assert_eq!(choose_composite_alpha(all, true), Alpha::PRE_MULTIPLIED);
        assert_eq!(
            choose_composite_alpha(
                Alpha::OPAQUE | Alpha::POST_MULTIPLIED | Alpha::INHERIT,
                true
            ),
            Alpha::POST_MULTIPLIED
        );
        assert_eq!(
            choose_composite_alpha(Alpha::OPAQUE | Alpha::INHERIT, true),
            Alpha::INHERIT
        );
        assert_eq!(choose_composite_alpha(Alpha::OPAQUE, true), Alpha::OPAQUE);
        // An opaque window takes OPAQUE, then INHERIT.
        assert_eq!(choose_composite_alpha(all, false), Alpha::OPAQUE);
        assert_eq!(
            choose_composite_alpha(Alpha::PRE_MULTIPLIED | Alpha::INHERIT, false),
            Alpha::INHERIT
        );
        // Only the premultiplied mode blends with premultiplied alpha, as wgpu's
        // `PreMultiplied` alone does.
        assert!(is_premultiplied(Alpha::PRE_MULTIPLIED));
        assert!(!is_premultiplied(Alpha::POST_MULTIPLIED));
        assert!(!is_premultiplied(Alpha::OPAQUE));
    }

    #[test]
    fn the_surface_format_is_unorm_bgra_then_rgba_never_srgb() {
        let pair = |format| vk::SurfaceFormatKHR {
            format,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let chosen = |formats: &[vk::Format]| {
            let formats: Vec<_> = formats.iter().copied().map(pair).collect();
            choose_surface_format(&formats).map(|format| format.format)
        };
        assert_eq!(
            chosen(&[
                vk::Format::B8G8R8A8_SRGB,
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_UNORM
            ]),
            Some(vk::Format::B8G8R8A8_UNORM)
        );
        assert_eq!(
            chosen(&[vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_UNORM]),
            Some(vk::Format::R8G8B8A8_UNORM)
        );
        assert_eq!(chosen(&[vk::Format::B8G8R8A8_SRGB]), None);
    }
}
