//! Resources from the device's allocator that free their memory when dropped.

use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result};
use gpu_allocator::d3d12::{Allocator, Resource, ResourceCreateDesc};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// A buffer or texture placed in memory from an [`Allocator`], freed back to it on
/// `Drop`.
///
/// A resource a frame may still use must outlive that frame: hand it (or an `Arc` of it)
/// to [`Frames::defer_release`](crate::frames::Frames::defer_release) rather than drop it.
pub(crate) struct GpuResource {
    /// `Some` until `Drop` frees it.
    resource: Option<Resource>,
    allocator: Arc<Mutex<Allocator>>,
}

impl GpuResource {
    /// Creates a resource as `desc` says, from `allocator`.
    pub(crate) fn new(
        allocator: &Arc<Mutex<Allocator>>,
        desc: &ResourceCreateDesc,
    ) -> Result<Self> {
        let resource = lock(allocator)
            .create_resource(desc)
            .with_context(|| format!("Creating {}", desc.name))?;
        Ok(Self {
            resource: Some(resource),
            allocator: allocator.clone(),
        })
    }

    /// The Direct3D resource.
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        match &self.resource {
            Some(resource) => resource.resource(),
            None => unreachable!("a GpuResource is freed only by Drop"),
        }
    }
}

impl Drop for GpuResource {
    fn drop(&mut self) {
        if let Some(resource) = self.resource.take()
            && let Err(error) = lock(&self.allocator).free_resource(resource)
        {
            log::warn!("Freeing a resource: {error}");
        }
    }
}

/// Locks `allocator`, taking it even if another thread panicked holding it, as
/// [`UploadArea`](crate::upload::UploadArea) does: a panic elsewhere must not leak the
/// GPU's memory.
fn lock(allocator: &Mutex<Allocator>) -> std::sync::MutexGuard<'_, Allocator> {
    match allocator.lock() {
        Ok(allocator) => allocator,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
mod tests {
    use gpu_allocator::{
        MemoryLocation,
        d3d12::{ResourceCategory, ResourceStateOrBarrierLayout, ResourceType},
    };
    use windows::Win32::Graphics::{
        Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON,
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        },
        Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
    };

    use super::*;
    use crate::devices::Devices;

    #[test]
    fn dropping_a_resource_frees_its_allocation() {
        let _one = crate::one_device_test_at_a_time();
        let devices = Devices::new_warp(0).unwrap();
        let count = || {
            devices
                .allocator
                .lock()
                .unwrap()
                .generate_report()
                .allocations
                .len()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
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
        let resource = GpuResource::new(
            &devices.allocator,
            &ResourceCreateDesc {
                name: "a test buffer",
                memory_location: MemoryLocation::GpuOnly,
                resource_category: ResourceCategory::Buffer,
                resource_desc: &desc,
                castable_formats: &[],
                clear_value: None,
                initial_state_or_layout: ResourceStateOrBarrierLayout::ResourceState(
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                resource_type: &ResourceType::Placed,
            },
        )
        .unwrap();
        assert_eq!(count(), 1);
        // SAFETY: plain COM call on a valid resource.
        assert_eq!(unsafe { resource.resource().GetDesc() }.Width, 4096);
        drop(resource);
        assert_eq!(count(), 0, "the allocation outlived its resource");
    }
}
