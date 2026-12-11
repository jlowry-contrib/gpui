//! The Vulkan instance, the chosen device, its queue and its memory allocator, shared by
//! every window of a client (`GpuContext`).

use anyhow::{Context as _, Result, bail};
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_void};
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The device the compositor draws on, as the platform reads it from the display server.
/// That device is preferred, so windows don't need copying between GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositorGpuHint {
    /// The PCI vendor ID.
    pub vendor_id: u32,
    /// The PCI device ID.
    pub device_id: u32,
}

/// The context shared by a client's windows. `None` until the first window creates it, and
/// again after the device is lost, until a renderer recovers.
pub type GpuContext = Rc<RefCell<Option<VulkanContext>>>;

/// What `rank_devices` needs to know about a physical device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceSummary {
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) device_type: vk::PhysicalDeviceType,
    pub(crate) api_version: u32,
    pub(crate) has_graphics_queue: bool,
    /// True when Wayland presentation isn't needed.
    pub(crate) can_present_wayland: bool,
}

/// The indices of the devices the renderer can use, best first: the compositor's device,
/// then discrete before integrated before other before virtual before CPU (lavapipe), then
/// the order the driver listed them in. Devices below Vulkan 1.3, without a graphics queue,
/// or unable to present to Wayland when that's needed are left out, and CPU devices too
/// when `reject_software` is set (a recovery, as `WgpuContext::new_rejecting_software`).
pub(crate) fn rank_devices(
    devices: &[DeviceSummary],
    hint: Option<&CompositorGpuHint>,
    reject_software: bool,
) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..devices.len())
        .filter(|&index| {
            let device = &devices[index];
            is_vulkan_1_3(device.api_version)
                && device.has_graphics_queue
                && device.can_present_wayland
                && !(reject_software && device.device_type == vk::PhysicalDeviceType::CPU)
        })
        .collect();
    // From gpui_renderer_wgpu::wgpu_context::WgpuContext::sort_adapters, without the
    // backend tier. A stable sort keeps the driver's order among equals.
    ranked.sort_by_key(|&index| {
        let device = &devices[index];
        let compositor_match = hint.is_some_and(|hint| {
            device.vendor_id == hint.vendor_id && device.device_id == hint.device_id
        });
        let type_priority: u8 = match device.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::OTHER => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 3,
            _ => 4,
        };
        (!compositor_match, type_priority)
    });
    ranked
}

fn is_vulkan_1_3(api_version: u32) -> bool {
    (
        vk::api_version_major(api_version),
        vk::api_version_minor(api_version),
    ) >= (1, 3)
}

/// The instance, the chosen physical device, the device with its one graphics queue, and
/// the device's memory allocator.
///
/// Dropping it waits for the device to go idle and destroys everything, unless an
/// allocator handle from [`VulkanContext::allocator`] is still held: then the device and
/// instance are left alive (and leaked), so that handle's frees stay valid. A context that
/// replaced another after a device loss shares its instance, which goes with the last of
/// them.
pub struct VulkanContext {
    instance: Arc<InstanceOwner>,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue_family_index: u32,
    queue: vk::Queue,
    allocator: ManuallyDrop<Arc<Mutex<Allocator>>>,
    dual_source_blending: bool,
    gpu_specs: gpui::GpuSpecs,
    device_generation: u64,
    /// Set once a renderer meets `VK_ERROR_DEVICE_LOST`; shared with every renderer on the
    /// device, so each sees the loss and recovers.
    device_lost: Arc<AtomicBool>,
    /// Contexts this one replaced after a device loss, kept until no renderer holds their
    /// allocator any more, so their devices are destroyed rather than leaked.
    retired: Vec<VulkanContext>,
}

/// The loader, the instance and its debug messenger, destroyed when the last context on
/// them goes.
///
/// Contexts share it across a device loss rather than each opening an instance: with
/// NVIDIA's driver (580.196.07, here), destroying an instance that ever made a Wayland
/// surface crashes the next `vkAcquireNextImageKHR`, `vkQueuePresentKHR` or
/// `vkGetPhysicalDeviceSurfaceSupportKHR` of any other instance in the process (VULKAN.md,
/// "Known limitations").
struct InstanceOwner {
    entry: ash::Entry,
    instance: ash::Instance,
    debug_messenger: Option<DebugMessenger>,
    /// The messenger's user data, kept alive with it; tests read it.
    #[cfg_attr(
        not(any(test, feature = "test-support")),
        expect(
            dead_code,
            reason = "kept alive for the messenger, which counts into it"
        )
    )]
    validation_errors: Arc<AtomicU64>,
    /// Whether the instance has the Wayland surface extensions, and its devices the
    /// swapchain extension.
    supports_wayland: bool,
}

struct DebugMessenger {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

impl Drop for InstanceOwner {
    fn drop(&mut self) {
        if let Some(debug) = self.debug_messenger.take() {
            // SAFETY: the messenger belongs to this instance and is destroyed once.
            unsafe {
                debug
                    .loader
                    .destroy_debug_utils_messenger(debug.messenger, None)
            };
        }
        // SAFETY: every context on the instance, and so every child of it, is gone.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Each context gets the next generation, so a resource made on an older device can tell.
static NEXT_DEVICE_GENERATION: AtomicU64 = AtomicU64::new(1);

impl VulkanContext {
    /// Opens Vulkan 1.3 and the best device for it (see `rank_devices`). `needs_wayland`
    /// adds the Wayland surface and swapchain extensions; headless rendering leaves it off.
    ///
    /// In debug builds, `GPUI_VULKAN_VALIDATION=1` turns on the Khronos validation layer,
    /// with synchronization validation, and logs its messages at `warn`.
    pub fn new(compositor_gpu: Option<&CompositorGpuHint>, needs_wayland: bool) -> Result<Self> {
        // Without the display, every device is taken as able to present; a window renderer
        // checks its surface's support before using the context.
        Self::open(compositor_gpu, needs_wayland, None, false)
    }

    /// Opens a context for Wayland windows on `display`, a live `wl_display`: only a device
    /// whose queue can present to it is chosen. `reject_software` leaves CPU devices out,
    /// as a recovery does.
    pub(crate) fn new_for_wayland(
        compositor_gpu: Option<&CompositorGpuHint>,
        display: NonNull<c_void>,
        reject_software: bool,
    ) -> Result<Self> {
        Self::open(compositor_gpu, true, Some(display), reject_software)
    }

    /// As [`VulkanContext::new_for_wayland`], on `self`'s instance: the device chosen and
    /// opened again, after `self`'s was lost.
    pub(crate) fn reopen_for_wayland(
        &self,
        compositor_gpu: Option<&CompositorGpuHint>,
        display: NonNull<c_void>,
        reject_software: bool,
    ) -> Result<Self> {
        if !self.instance.supports_wayland {
            bail!("the GPU context was opened without Wayland support");
        }
        Self::open_on(
            Arc::clone(&self.instance),
            compositor_gpu,
            Some(display),
            reject_software,
        )
    }

    fn open(
        compositor_gpu: Option<&CompositorGpuHint>,
        needs_wayland: bool,
        wayland_display: Option<NonNull<c_void>>,
        reject_software: bool,
    ) -> Result<Self> {
        let instance = InstanceOwner::new(needs_wayland)?;
        Self::open_on(
            Arc::new(instance),
            compositor_gpu,
            wayland_display,
            reject_software,
        )
    }

    fn open_on(
        owner: Arc<InstanceOwner>,
        compositor_gpu: Option<&CompositorGpuHint>,
        wayland_display: Option<NonNull<c_void>>,
        reject_software: bool,
    ) -> Result<Self> {
        let wayland_loader = wayland_display.map(|display| {
            (
                ash::khr::wayland_surface::Instance::new(&owner.entry, &owner.instance),
                display,
            )
        });
        let opened = Self::open_device(
            &owner.instance,
            compositor_gpu,
            owner.supports_wayland,
            wayland_loader.as_ref(),
            reject_software,
        )?;
        Ok(Self {
            instance: owner,
            physical_device: opened.physical_device,
            device: opened.device,
            queue_family_index: opened.queue_family_index,
            queue: opened.queue,
            allocator: ManuallyDrop::new(Arc::new(Mutex::new(opened.allocator))),
            dual_source_blending: opened.dual_source_blending,
            gpu_specs: opened.gpu_specs,
            device_generation: NEXT_DEVICE_GENERATION.fetch_add(1, Ordering::Relaxed),
            device_lost: Arc::new(AtomicBool::new(false)),
            retired: Vec::new(),
        })
    }
}

impl InstanceOwner {
    /// Loads Vulkan and creates a 1.3 instance, with the Wayland surface extensions when
    /// `needs_wayland`, and the validation layer when asked for.
    fn new(needs_wayland: bool) -> Result<Self> {
        // SAFETY: loading the system's Vulkan loader runs its initialisation code, which is
        // trusted as any system library is.
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan loader")?;
        // SAFETY: `entry` is a loaded Vulkan entry point.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .context("querying the Vulkan loader's version")?
            .unwrap_or(vk::API_VERSION_1_0);
        if !is_vulkan_1_3(loader_version) {
            bail!(
                "the Vulkan loader supports {}.{}, and GPUI needs Vulkan 1.3",
                vk::api_version_major(loader_version),
                vk::api_version_minor(loader_version)
            );
        }

        let validation = validation_requested() && validation_layer_present(&entry);
        let validation_errors = Arc::new(AtomicU64::new(0));
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(on_debug_message))
            .user_data(Arc::as_ptr(&validation_errors).cast_mut().cast());

        let application_info = vk::ApplicationInfo::default()
            .application_name(c"GPUI")
            .engine_name(c"GPUI")
            .api_version(vk::API_VERSION_1_3);
        let mut extensions: Vec<*const c_char> = Vec::new();
        if needs_wayland {
            extensions.push(ash::khr::surface::NAME.as_ptr());
            extensions.push(ash::khr::wayland_surface::NAME.as_ptr());
        }
        let mut layers: Vec<*const c_char> = Vec::new();
        let enabled_validation_features =
            [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features = vk::ValidationFeaturesEXT::default()
            .enabled_validation_features(&enabled_validation_features);
        if validation {
            layers.push(VALIDATION_LAYER.as_ptr());
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&application_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if validation {
            // The messenger in the chain also reports on instance creation and destruction.
            instance_info = instance_info
                .push_next(&mut validation_features)
                .push_next(&mut messenger_info);
        }
        // SAFETY: every pointer in `instance_info` points into locals that outlive the call,
        // and the messenger's user data is `validation_errors`, which the context keeps.
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .context("creating the Vulkan instance")?;

        let debug_messenger = if validation {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: the instance was created with VK_EXT_debug_utils, and the user data
            // outlives the messenger, which `Drop` destroys first.
            // Chaining it into `instance_info` pointed its `pNext` at the validation
            // features; here it must be null (VUID-VkDebugUtilsMessengerCreateInfoEXT-pNext-pNext).
            messenger_info.p_next = std::ptr::null();
            match unsafe { loader.create_debug_utils_messenger(&messenger_info, None) } {
                Ok(messenger) => Some(DebugMessenger { loader, messenger }),
                Err(error) => {
                    // SAFETY: nothing has been created from the instance yet.
                    unsafe { instance.destroy_instance(None) };
                    return Err(error).context("creating the Vulkan debug messenger");
                }
            }
        } else {
            None
        };

        Ok(Self {
            entry,
            instance,
            debug_messenger,
            validation_errors,
            supports_wayland: needs_wayland,
        })
    }
}

impl VulkanContext {
    /// Ranks the physical devices and opens the first that works.
    fn open_device(
        instance: &ash::Instance,
        compositor_gpu: Option<&CompositorGpuHint>,
        needs_wayland: bool,
        wayland: Option<&(ash::khr::wayland_surface::Instance, NonNull<c_void>)>,
        reject_software: bool,
    ) -> Result<OpenedDevice> {
        // SAFETY: `instance` is a live instance.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .context("listing the Vulkan devices")?;
        if physical_devices.is_empty() {
            bail!("no Vulkan devices found");
        }
        let mut summaries = Vec::with_capacity(physical_devices.len());
        let mut graphics_families = Vec::with_capacity(physical_devices.len());
        log::info!("Found {} Vulkan device(s):", physical_devices.len());
        for &physical_device in &physical_devices {
            // SAFETY: `physical_device` was just listed by `instance`.
            let properties = unsafe { instance.get_physical_device_properties(physical_device) };
            // SAFETY: as above.
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
            let is_graphics = |index: usize| {
                families[index]
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS)
            };
            let graphics_family = (0..families.len())
                .find(|&index| is_graphics(index))
                .map(|index| index as u32);
            // With the display known, the one queue must draw and present: the first
            // graphics family that can present to it.
            let presenting_family = match wayland {
                None => graphics_family,
                Some((loader, display)) => (0..families.len())
                    .filter(|&index| is_graphics(index))
                    .find(|&index| {
                        // SAFETY: `physical_device` was just listed by `instance`, the
                        // family index is in range, and `display` is the live
                        // `wl_display` the window's handle gave.
                        unsafe {
                            loader.get_physical_device_wayland_presentation_support(
                                physical_device,
                                index as u32,
                                &mut *display.as_ptr().cast(),
                            )
                        }
                    })
                    .map(|index| index as u32),
            };
            log::info!(
                "  - {} (vendor={:#06x}, device={:#06x}, type={:?}, api={}.{})",
                device_name(&properties),
                properties.vendor_id,
                properties.device_id,
                properties.device_type,
                vk::api_version_major(properties.api_version),
                vk::api_version_minor(properties.api_version),
            );
            summaries.push(DeviceSummary {
                vendor_id: properties.vendor_id,
                device_id: properties.device_id,
                device_type: properties.device_type,
                api_version: properties.api_version,
                has_graphics_queue: graphics_family.is_some(),
                // Without the display (`VulkanContext::new`), presentation is taken as
                // possible, and the window renderer checks its surface's support.
                can_present_wayland: presenting_family.is_some(),
            });
            graphics_families.push(presenting_family);
        }

        let ranked = rank_devices(&summaries, compositor_gpu, reject_software);
        for index in ranked {
            let physical_device = physical_devices[index];
            let Some(queue_family_index) = graphics_families[index] else {
                continue;
            };
            match Self::try_device(instance, physical_device, queue_family_index, needs_wayland) {
                Ok(opened) => {
                    log::info!(
                        "Selected Vulkan device: {} ({})",
                        opened.gpu_specs.device_name,
                        opened.gpu_specs.driver_name
                    );
                    return Ok(opened);
                }
                Err(error) => log::info!("  Vulkan device {index} can't be used: {error:#}"),
            }
        }
        bail!("no Vulkan 1.3 device with a graphics queue, dynamic rendering and synchronization2")
    }

    /// Creates the device, its queue and its allocator on `physical_device`, if it has
    /// what the renderer needs.
    fn try_device(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        needs_wayland: bool,
    ) -> Result<OpenedDevice> {
        let mut supported_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_13);
        // SAFETY: `physical_device` belongs to `instance`, a Vulkan 1.3 instance, and the
        // chain holds only core 1.3 structures.
        unsafe { instance.get_physical_device_features2(physical_device, &mut supported) };
        let dual_source_blending = supported.features.dual_src_blend == vk::TRUE;
        if supported_13.dynamic_rendering != vk::TRUE {
            bail!("no dynamicRendering");
        }
        if supported_13.synchronization2 != vk::TRUE {
            bail!("no synchronization2");
        }

        let mut device_extensions: Vec<*const c_char> = Vec::new();
        if needs_wayland {
            // SAFETY: `physical_device` belongs to `instance`.
            let available =
                unsafe { instance.enumerate_device_extension_properties(physical_device) }
                    .context("listing the device's extensions")?;
            let has_swapchain = available.iter().any(|extension| {
                extension.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME)
            });
            if !has_swapchain {
                bail!("no VK_KHR_swapchain");
            }
            device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }

        let features = vk::PhysicalDeviceFeatures::default().dual_src_blend(dual_source_blending);
        let mut features_13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let priorities = [1.0];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features)
            .push_next(&mut features_13);
        // SAFETY: the features and extensions asked for were checked above, and every
        // pointer in `device_info` points into locals that outlive the call.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .context("creating the device")?;
        // SAFETY: the device was created with one queue in `queue_family_index`.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let allocator = match Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        }) {
            Ok(allocator) => allocator,
            Err(error) => {
                // SAFETY: nothing has been created from the device.
                unsafe { device.destroy_device(None) };
                return Err(error).context("creating the memory allocator");
            }
        };

        Ok(OpenedDevice {
            physical_device,
            device,
            queue_family_index,
            queue,
            allocator,
            dual_source_blending,
            gpu_specs: gpu_specs(instance, physical_device),
        })
    }

    /// Whether the device blends with two fragment outputs, which subpixel text needs.
    pub fn supports_dual_source_blending(&self) -> bool {
        self.dual_source_blending
    }

    /// The device's name and driver; `is_software_emulated` is set for CPU devices
    /// (lavapipe).
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        self.gpu_specs.clone()
    }

    /// Distinct for every context the process opens: resources from a context with another
    /// generation belong to a device that is gone.
    pub fn device_generation(&self) -> u64 {
        self.device_generation
    }

    /// The device's one memory allocator, shared by the renderer, the atlas and custom
    /// painters.
    pub fn allocator(&self) -> Arc<Mutex<Allocator>> {
        Arc::clone(&self.allocator)
    }

    /// The Vulkan loader's entry points.
    pub fn entry(&self) -> &ash::Entry {
        &self.instance.entry
    }

    /// The Vulkan 1.3 instance.
    pub fn instance(&self) -> &ash::Instance {
        &self.instance.instance
    }

    /// The chosen physical device.
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// The device.
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// The device's one queue, which draws, copies and presents.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The family of [`VulkanContext::queue`].
    pub fn queue_family_index(&self) -> u32 {
        self.queue_family_index
    }

    /// Whether the context was opened for Wayland windows, with the surface and swapchain
    /// extensions.
    pub(crate) fn supports_wayland(&self) -> bool {
        self.instance.supports_wayland
    }

    /// Whether a renderer met `VK_ERROR_DEVICE_LOST` on this context's device.
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Relaxed)
    }

    /// The flag [`VulkanContext::device_lost`] reads, which renderers set and keep.
    pub(crate) fn device_lost_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.device_lost)
    }

    /// Keeps `old`, the context this one replaced after a device loss, until no renderer
    /// holds its allocator ([`VulkanContext::release_retired`]); then it is destroyed
    /// properly, rather than leaking its device.
    pub(crate) fn retire(&mut self, mut old: VulkanContext) {
        self.retired.append(&mut old.retired);
        self.retired.push(old);
    }

    /// Destroys the retired contexts no renderer uses any more.
    pub(crate) fn release_retired(&mut self) {
        self.retired
            .retain(|context| Arc::strong_count(&context.allocator) > 1);
    }

    /// How many replaced contexts are still kept, for tests.
    #[cfg(test)]
    pub(crate) fn retired_count(&self) -> usize {
        self.retired.len()
    }

    /// The count of validation errors reported so far on the context's instance, for
    /// tests.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn validation_errors(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.instance.validation_errors)
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // The replaced contexts first: each is destroyed, or leaks its device when a
        // resource on it is still alive.
        self.retired.clear();
        // SAFETY: the device is live; waiting lets every submitted command finish before
        // anything is destroyed.
        if let Err(error) = unsafe { self.device.device_wait_idle() } {
            log::error!("waiting for the Vulkan device to go idle: {error}");
        }
        // SAFETY: `allocator` is taken once, here, and never used again.
        let allocator = unsafe { ManuallyDrop::take(&mut self.allocator) };
        if let Err(shared) = Arc::try_unwrap(allocator) {
            log::error!(
                "a Vulkan allocator handle outlives its context; leaking the device so its \
                 frees stay valid"
            );
            std::mem::forget(shared);
            // The instance, its messenger (and the messenger's user data) and the loader
            // stay too: the last `Entry` clone unloads libvulkan when dropped, and the leaked
            // objects, the outstanding allocator's frees and the messenger's callbacks all
            // call into it.
            std::mem::forget(Arc::clone(&self.instance));
            return;
        }
        // SAFETY: the device is idle, the allocator (the last user of its memory) has been
        // dropped, and the renderer's own objects are destroyed before the context. The
        // instance goes with its last context, when the `Arc` drops.
        unsafe { self.device.destroy_device(None) };
    }
}

struct OpenedDevice {
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue_family_index: u32,
    queue: vk::Queue,
    allocator: Allocator,
    dual_source_blending: bool,
    gpu_specs: gpui::GpuSpecs,
}

/// Fills `GpuSpecs` as `WgpuRenderer::gpu_specs` does from wgpu's adapter info.
fn gpu_specs(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> gpui::GpuSpecs {
    let mut properties_12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut properties_12);
    // SAFETY: `physical_device` belongs to `instance`, a Vulkan 1.3 instance, and the chain
    // holds only core 1.2 structures.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
    let properties = properties.properties;
    gpui::GpuSpecs {
        is_software_emulated: properties.device_type == vk::PhysicalDeviceType::CPU,
        device_name: device_name(&properties),
        driver_name: c_str_lossy(properties_12.driver_name_as_c_str()),
        driver_info: c_str_lossy(properties_12.driver_info_as_c_str()),
    }
}

fn device_name(properties: &vk::PhysicalDeviceProperties) -> String {
    c_str_lossy(properties.device_name_as_c_str())
}

fn c_str_lossy(c_str: Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    c_str
        .map(|c_str| c_str.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Whether this is a debug build run with `GPUI_VULKAN_VALIDATION=1`.
fn validation_requested() -> bool {
    cfg!(debug_assertions)
        && std::env::var("GPUI_VULKAN_VALIDATION").is_ok_and(|value| value == "1")
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Whether the validation layer is installed; logs once when it isn't.
fn validation_layer_present(entry: &ash::Entry) -> bool {
    static REPORTED_MISSING: AtomicBool = AtomicBool::new(false);
    // SAFETY: `entry` is a loaded Vulkan entry point.
    let present = unsafe { entry.enumerate_instance_layer_properties() }
        .unwrap_or_default()
        .iter()
        .any(|layer| layer.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
    if !present && !REPORTED_MISSING.swap(true, Ordering::Relaxed) {
        log::warn!(
            "GPUI_VULKAN_VALIDATION=1, but {} isn't installed; running without it",
            VALIDATION_LAYER.to_string_lossy()
        );
    }
    present
}

/// Logs a validation message at `warn`, and counts errors in the context's counter.
unsafe extern "system" fn on_debug_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes valid callback data, or null, for the duration of the call.
    let message = unsafe { data.as_ref() }
        // SAFETY: the layer's message is null or a NUL-terminated string.
        .and_then(|data| unsafe { data.message_as_c_str() })
        .map(CStr::to_string_lossy)
        .unwrap_or_default();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        // SAFETY: the user data is the context's `validation_errors`, which outlives the
        // messenger.
        if let Some(errors) = unsafe { user_data.cast::<AtomicU64>().as_ref() } {
            errors.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(test)]
        eprintln!("Vulkan validation error ({types:?}): {message}");
    }
    log::warn!("Vulkan {severity:?} ({types:?}): {message}");
    vk::FALSE
}

/// Drops `context` and asserts that validation reported no error over its whole life,
/// its destruction included, and that nothing still holds its allocator (which would leak
/// the device).
#[cfg(test)]
pub(crate) fn assert_no_validation_errors(context: VulkanContext) {
    assert_eq!(
        Arc::strong_count(&context.allocator),
        1,
        "an allocator handle outlives the test's resources"
    );
    let errors = context.validation_errors();
    drop(context);
    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "Vulkan validation errors"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::PhysicalDeviceType;

    const DISCRETE_GPU: PhysicalDeviceType = PhysicalDeviceType::DISCRETE_GPU;
    const INTEGRATED_GPU: PhysicalDeviceType = PhysicalDeviceType::INTEGRATED_GPU;
    const CPU: PhysicalDeviceType = PhysicalDeviceType::CPU;

    fn summary(vendor_id: u32, device_id: u32, device_type: PhysicalDeviceType) -> DeviceSummary {
        DeviceSummary {
            vendor_id,
            device_id,
            device_type,
            api_version: ash::vk::API_VERSION_1_3,
            has_graphics_queue: true,
            can_present_wayland: true,
        }
    }

    #[test]
    fn the_compositors_gpu_is_chosen_first() {
        let devices = [
            summary(0x10de, 0x1b80, DISCRETE_GPU),
            summary(0x8086, 0x3e92, INTEGRATED_GPU),
        ];
        let hint = CompositorGpuHint {
            vendor_id: 0x8086,
            device_id: 0x3e92,
        };
        assert_eq!(rank_devices(&devices, Some(&hint), false)[0], 1);
    }

    #[test]
    fn a_discrete_gpu_comes_before_lavapipe() {
        let devices = [
            summary(0x10005, 0, CPU),
            summary(0x10de, 0x1b80, DISCRETE_GPU),
        ];
        assert_eq!(rank_devices(&devices, None, false), vec![1, 0]);
        assert_eq!(rank_devices(&devices, None, true), vec![1]);
    }

    #[test]
    fn devices_below_vulkan_1_3_or_without_a_graphics_queue_are_not_ranked() {
        let devices = [
            DeviceSummary {
                api_version: ash::vk::API_VERSION_1_2,
                ..summary(0x10de, 0x1b80, DISCRETE_GPU)
            },
            DeviceSummary {
                has_graphics_queue: false,
                ..summary(0x8086, 0x3e92, INTEGRATED_GPU)
            },
            summary(0x10005, 0, CPU),
        ];
        assert_eq!(rank_devices(&devices, None, false), vec![2]);
    }

    #[test]
    fn lavapipe_alone_is_chosen_and_reported_as_emulated() -> anyhow::Result<()> {
        let only_lavapipe = std::env::var("VK_DRIVER_FILES")
            .is_ok_and(|files| files.ends_with("lvp_icd.json") && !files.contains(':'));
        if !only_lavapipe {
            return Ok(());
        }
        let context = VulkanContext::new(None, false)?;
        assert!(context.gpu_specs().is_software_emulated);
        assert_no_validation_errors(context);
        Ok(())
    }

    #[test]
    fn a_context_opens_on_this_machine() -> anyhow::Result<()> {
        let context = VulkanContext::new(None, false)?;
        assert_no_validation_errors(context);
        Ok(())
    }

    /// Checks the check: a deliberate validation error is counted. Runs only with
    /// `GPUI_VULKAN_VALIDATION=1`.
    #[test]
    fn a_validation_error_is_counted() -> anyhow::Result<()> {
        if !validation_requested() {
            return Ok(());
        }
        let context = VulkanContext::new(None, false)?;
        // A buffer's size must not be 0 (VUID-VkBufferCreateInfo-size-00912).
        let info = ash::vk::BufferCreateInfo::default()
            .size(0)
            .usage(ash::vk::BufferUsageFlags::STORAGE_BUFFER);
        // SAFETY: deliberately invalid, for the validation layer to report; a buffer the
        // driver creates anyway is destroyed at once.
        if let Ok(buffer) = unsafe { context.device().create_buffer(&info, None) } {
            // SAFETY: the buffer was just created on this device and is not in use.
            unsafe { context.device().destroy_buffer(buffer, None) };
        }
        let errors = context.validation_errors();
        drop(context);
        assert!(errors.load(Ordering::Relaxed) > 0);
        Ok(())
    }
}
