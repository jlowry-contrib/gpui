//! Translates upstream's WGSL shaders (in `gpui_renderer_wgpu`) into SPIR-V, one module per
//! entry point, and writes `OUT_DIR/shaders.rs`, which `src/shaders.rs` includes.
//!
//! The shaders are concatenated exactly as `gpui_renderer_wgpu`'s `STORAGE_BUFFER_SHADERS`
//! and `SUBPIXEL_STORAGE_BUFFER_SHADERS` are, so there is one copy of each shader.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const WGPU_SHADERS: &str = "../gpui_renderer_wgpu/src";

/// A shader set: its name in `shaders.rs`, its prefix, its files, and what it needs.
struct ShaderSet {
    module: &'static str,
    prefix: &'static str,
    files: &'static [&'static str],
    capabilities: naga::valid::Capabilities,
}

const SETS: &[ShaderSet] = &[
    // As `STORAGE_BUFFER_SHADERS`.
    ShaderSet {
        module: "STORAGE",
        prefix: "",
        files: &["shaders.wgsl", "shaders_storage.wgsl"],
        capabilities: naga::valid::Capabilities::empty(),
    },
    // As `SUBPIXEL_STORAGE_BUFFER_SHADERS`.
    ShaderSet {
        module: "SUBPIXEL",
        prefix: "enable dual_source_blending;\n",
        files: &[
            "shaders.wgsl",
            "shaders_storage.wgsl",
            "shaders_subpixel.wgsl",
        ],
        capabilities: naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
    },
];

fn main() {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let release = std::env::var("PROFILE").is_ok_and(|profile| profile == "release");
    let big_endian = std::env::var("CARGO_CFG_TARGET_ENDIAN").is_ok_and(|endian| endian == "big");

    let mut flags = naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE
        | naga::back::spv::WriterFlags::LABEL_VARYINGS
        | naga::back::spv::WriterFlags::CLAMP_FRAG_DEPTH;
    if !release {
        flags |= naga::back::spv::WriterFlags::DEBUG;
    }
    let options = naga::back::spv::Options {
        // SPIR-V 1.4, not Vulkan 1.3's 1.6: from 1.5 on, Vulkan forbids explicit layout
        // decorations on function variables (VUID-StandaloneSpirv-None-10684), and naga 31
        // gives a function variable of a struct type (`ClippedVertex`, say) the struct's
        // `Offset` decorations. The validation layer rejects every module at 1.5 and 1.6;
        // at 1.4 it accepts them all (`the_device_accepts_every_shader_module`).
        lang_version: (1, 4),
        flags,
        ..Default::default()
    };

    let mut generated = String::new();
    for set in SETS {
        let mut source = String::from(set.prefix);
        for file in set.files {
            let path = Path::new(WGPU_SHADERS).join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            source.push_str(
                &std::fs::read_to_string(&path)
                    .unwrap_or_else(|error| panic!("reading {}: {error}", path.display())),
            );
        }
        let wgsl_name = format!("{}.wgsl", set.module.to_lowercase());
        write(&out_dir.join(&wgsl_name), source.as_bytes());

        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}: {}", set.module, error.emit_to_string(&source)));
        let info =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), set.capabilities)
                .validate(&module)
                .unwrap_or_else(|error| {
                    panic!("{}: {}", set.module, error.emit_to_string(&source))
                });

        writeln!(
            generated,
            "/// The SPIR-V of every vertex and fragment entry point in the `{}` shader set.\n\
             #[allow(non_snake_case)]\n\
             pub mod {} {{",
            set.module, set.module
        )
        .unwrap();
        let mut names = Vec::new();
        for entry_point in &module.entry_points {
            let stage = match entry_point.stage {
                naga::ShaderStage::Vertex => "vertex",
                naga::ShaderStage::Fragment => "fragment",
                _ => continue,
            };
            let pipeline_options = naga::back::spv::PipelineOptions {
                shader_stage: entry_point.stage,
                entry_point: entry_point.name.clone(),
            };
            let words =
                naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options))
                    .unwrap_or_else(|error| {
                        panic!("{}::{}: {error}", set.module, entry_point.name)
                    });
            let bytes: Vec<u8> = words
                .iter()
                .flat_map(|word| {
                    if big_endian {
                        word.to_be_bytes()
                    } else {
                        word.to_le_bytes()
                    }
                })
                .collect();
            let spv_path = out_dir.join(format!(
                "{}_{}.spv",
                set.module.to_lowercase(),
                entry_point.name
            ));
            write(&spv_path, &bytes);

            let constant = entry_point.name.to_uppercase();
            writeln!(
                generated,
                "    /// `{name}`, a {stage} shader; its module's one entry point keeps that name.\n    \
                 pub const {constant}: &[u32] = include_spirv!({path:?});",
                name = entry_point.name,
                path = spv_path.display().to_string(),
            )
            .unwrap();
            names.push(constant);
        }
        writeln!(
            generated,
            "    #[cfg(test)]\n    \
             pub(crate) const ENTRY_POINTS: &[(&str, &[u32])] = &[{}];",
            names
                .iter()
                .map(|name| format!("({name:?}, {name})"))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
        writeln!(generated, "}}\n").unwrap();
        writeln!(
            generated,
            "/// The WGSL the `{module}` set was translated from, for the layout tests.\n\
             #[cfg(test)]\n\
             pub(crate) const {module}_WGSL: &str = include_str!({path:?});\n",
            module = set.module,
            path = out_dir.join(&wgsl_name).display().to_string(),
        )
        .unwrap();
    }
    write(&out_dir.join("shaders.rs"), generated.as_bytes());
}

/// Writes `contents` to `path` unless it already holds them, so unchanged outputs keep
/// their timestamps.
fn write(path: &Path, contents: &[u8]) {
    if std::fs::read(path).is_ok_and(|existing| existing == contents) {
        return;
    }
    std::fs::write(path, contents)
        .unwrap_or_else(|error| panic!("writing {}: {error}", path.display()));
}
