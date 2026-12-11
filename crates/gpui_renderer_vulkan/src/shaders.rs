//! The renderer's shaders as SPIR-V, translated at build time (`build.rs`) from upstream's
//! WGSL in `gpui_renderer_wgpu`.
//!
//! There are two sets, as in the wgpu renderer: [`STORAGE`] (`shaders.wgsl` and
//! `shaders_storage.wgsl`) and [`SUBPIXEL`] (the same plus `shaders_subpixel.wgsl`, which
//! needs dual-source blending). Each set is a module with one constant per vertex or
//! fragment entry point, named after it in capitals: `STORAGE::VS_QUAD` is `vs_quad`. Each
//! constant is a whole SPIR-V module holding that one entry point, under its WGSL name, and
//! the globals it reaches, so no module declares two variables at one binding (the storage
//! shaders put every instance buffer at `@group(1) @binding(0)`). WGSL groups and bindings
//! become descriptor sets and bindings unchanged, and the coordinate space is Vulkan's
//! (naga flips Y). The modules are SPIR-V 1.4; `build.rs` says why not 1.6.

/// Embeds a SPIR-V file as `&'static [u32]`, aligned to four bytes.
macro_rules! include_spirv {
    ($path:expr) => {{
        #[repr(C)]
        struct AlignedAs<Align, Bytes: ?Sized> {
            _align: [Align; 0],
            bytes: Bytes,
        }
        const ALIGNED: &AlignedAs<u32, [u8]> = &AlignedAs {
            _align: [],
            bytes: *include_bytes!($path),
        };
        const _: () = assert!(ALIGNED.bytes.len() % 4 == 0);
        // SAFETY: `ALIGNED.bytes` starts at offset 0 of a struct aligned for `u32`, its
        // length is a multiple of four, every bit pattern is a valid `u32`, and it lives
        // for 'static.
        unsafe {
            core::slice::from_raw_parts(
                ALIGNED.bytes.as_ptr().cast::<u32>(),
                ALIGNED.bytes.len() / 4,
            )
        }
    }};
}

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_context::{VulkanContext, assert_no_validation_errors};
    use anyhow::Context as _;
    use ash::vk;

    #[test]
    fn every_entry_point_has_spirv() {
        for (set, source, entry_points) in [
            ("STORAGE", STORAGE_WGSL, STORAGE::ENTRY_POINTS),
            ("SUBPIXEL", SUBPIXEL_WGSL, SUBPIXEL::ENTRY_POINTS),
        ] {
            let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
            let mut expected: Vec<String> = module
                .entry_points
                .iter()
                .filter(|entry| {
                    matches!(
                        entry.stage,
                        naga::ShaderStage::Vertex | naga::ShaderStage::Fragment
                    )
                })
                .map(|entry| entry.name.to_uppercase())
                .collect();
            expected.sort();
            let mut actual: Vec<String> = entry_points
                .iter()
                .map(|(name, _)| (*name).to_owned())
                .collect();
            actual.sort();
            assert_eq!(actual, expected, "{set}'s entry points");
            for (name, words) in entry_points {
                assert!(!words.is_empty(), "{set}::{name} is empty");
                assert_eq!(words[0], 0x0723_0203, "{set}::{name} is not SPIR-V");
            }
        }
        assert_eq!(STORAGE::VS_QUAD[0], 0x0723_0203);
        assert_eq!(SUBPIXEL::FS_SUBPIXEL_SPRITE[0], 0x0723_0203);
    }

    /// With `GPUI_VULKAN_VALIDATION=1`, the validation layer runs `spirv-val` on each module.
    #[test]
    fn the_device_accepts_every_shader_module() -> anyhow::Result<()> {
        let context = VulkanContext::new(None, false)?;
        for (name, words) in STORAGE::ENTRY_POINTS.iter().chain(SUBPIXEL::ENTRY_POINTS) {
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            // SAFETY: `info` points at a whole SPIR-V module that outlives the call.
            let module = unsafe { context.device().create_shader_module(&info, None) }
                .with_context(|| format!("creating {name}"))?;
            // SAFETY: the module was just created on this device and is not in use.
            unsafe { context.device().destroy_shader_module(module, None) };
        }
        assert_no_validation_errors(context);
        Ok(())
    }
}
