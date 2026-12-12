//! The renderer's shaders, compiled from `shaders.hlsl` by `build.rs` and embedded.

/// A shader module: one primitive kind, with a vertex and a pixel entry point each.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum ShaderModule {
    Quad,
    OpaqueQuad,
    Shadow,
    PathTile,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
}

impl ShaderModule {
    /// Every module, in `build.rs`'s order.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the tests list every module")
    )]
    pub(crate) const ALL: [Self; 8] = [
        Self::Quad,
        Self::OpaqueQuad,
        Self::Shadow,
        Self::PathTile,
        Self::Underline,
        Self::MonochromeSprite,
        Self::SubpixelSprite,
        Self::PolychromeSprite,
    ];
}

/// A pipeline stage of a [`ShaderModule`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum ShaderStage {
    Vertex,
    Pixel,
}

impl ShaderStage {
    /// Both stages.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the tests list every stage")
    )]
    pub(crate) const ALL: [Self; 2] = [Self::Vertex, Self::Pixel];
}

macro_rules! compiled_shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso"))
    };
}

/// The compiled bytecode (a DXBC container, shader model 5.1) of `module`'s `stage`.
///
/// Empty when `build.rs` wrote placeholders: a debug build for Windows on a host
/// without `fxc.exe`. Such a build cannot create pipelines.
pub(crate) fn shader_bytes(module: ShaderModule, stage: ShaderStage) -> &'static [u8] {
    use ShaderModule as M;
    use ShaderStage::{Pixel, Vertex};
    match (module, stage) {
        (M::Quad, Vertex) => compiled_shader!("quad_vs"),
        (M::Quad, Pixel) => compiled_shader!("quad_ps"),
        (M::OpaqueQuad, Vertex) => compiled_shader!("opaque_quad_vs"),
        (M::OpaqueQuad, Pixel) => compiled_shader!("opaque_quad_ps"),
        (M::Shadow, Vertex) => compiled_shader!("shadow_vs"),
        (M::Shadow, Pixel) => compiled_shader!("shadow_ps"),
        (M::PathTile, Vertex) => compiled_shader!("path_tile_vs"),
        (M::PathTile, Pixel) => compiled_shader!("path_tile_ps"),
        (M::Underline, Vertex) => compiled_shader!("underline_vs"),
        (M::Underline, Pixel) => compiled_shader!("underline_ps"),
        (M::MonochromeSprite, Vertex) => compiled_shader!("monochrome_sprite_vs"),
        (M::MonochromeSprite, Pixel) => compiled_shader!("monochrome_sprite_ps"),
        (M::SubpixelSprite, Vertex) => compiled_shader!("subpixel_sprite_vs"),
        (M::SubpixelSprite, Pixel) => compiled_shader!("subpixel_sprite_ps"),
        (M::PolychromeSprite, Vertex) => compiled_shader!("polychrome_sprite_vs"),
        (M::PolychromeSprite, Pixel) => compiled_shader!("polychrome_sprite_ps"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    /// The version token of a DXBC container's shader chunk (`SHEX`, or `SHDR` before
    /// shader model 5): the program type in bits 16..32, the major and minor model in
    /// bits 4..8 and 0..4.
    fn version_token(bytes: &[u8]) -> u32 {
        let chunk_count = read_u32(bytes, 28) as usize;
        (0..chunk_count)
            .map(|index| read_u32(bytes, 32 + 4 * index) as usize)
            .find(|&chunk| matches!(&bytes[chunk..chunk + 4], b"SHEX" | b"SHDR"))
            .map(|chunk| read_u32(bytes, chunk + 8))
            .expect("no shader chunk")
    }

    #[test]
    fn every_entry_point_is_compiled() {
        for module in ShaderModule::ALL {
            for stage in ShaderStage::ALL {
                let bytes = shader_bytes(module, stage);
                assert!(
                    bytes.starts_with(b"DXBC"),
                    "{module:?} {stage:?}: {} bytes, not a DXBC container",
                    bytes.len()
                );
                let token = version_token(bytes);
                let program_type = match stage {
                    ShaderStage::Pixel => 0,
                    ShaderStage::Vertex => 1,
                };
                assert_eq!(
                    (token >> 16, (token >> 4) & 0xf, token & 0xf),
                    (program_type, 5, 1),
                    "{module:?} {stage:?}: (program type, major, minor)"
                );
            }
        }
    }
}
