//! The `#[repr(C)]` uniform records the shaders read, laid out as `shaders.wgsl` declares
//! them. The instance records are gpui's own scene types (`gpui::Quad` and the rest); the
//! test below checks both against naga's layout of the same WGSL.

use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use gpui::{Bounds, ScaledPixels};

// From gpui_renderer_wgpu::wgpu_renderer::GlobalParams
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GlobalParams {
    pub(crate) viewport_size: [f32; 2],
    pub(crate) path_paint_base: u32,
    pub(crate) path_curve_base: u32,
    pub(crate) depth_scale: f32,
    pub(crate) quad_count: u32,
    pub(crate) premultiplied_alpha: u32,
    pub(crate) pad: u32,
}

// The surfaces path (`PaintSurface`, macOS video frames) isn't ported, so its records
// exist only for the layout test, which keeps them matching the WGSL for when it is.

// From gpui_renderer_wgpu::wgpu_renderer::PodBounds
#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PodBounds {
    pub(crate) origin: [f32; 2],
    pub(crate) size: [f32; 2],
}

#[cfg(test)]
impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

// From gpui_renderer_wgpu::wgpu_renderer::SurfaceParams
#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SurfaceParams {
    pub(crate) bounds: PodBounds,
    pub(crate) content_mask: PodBounds,
}

// From gpui_renderer_wgpu::wgpu_renderer::GammaParams
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GammaParams {
    pub(crate) gamma_ratios: [f32; 4],
    pub(crate) grayscale_enhanced_contrast: f32,
    pub(crate) subpixel_enhanced_contrast: f32,
    pub(crate) is_bgr: u32,
    pub(crate) _pad: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::STORAGE_WGSL;
    use std::mem::{offset_of, size_of};

    struct Layouts {
        module: naga::Module,
        layouter: naga::proc::Layouter,
    }

    impl Layouts {
        fn of(source: &str) -> Self {
            let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
            let mut layouter = naga::proc::Layouter::default();
            layouter
                .update(module.to_ctx())
                .expect("shader types should lay out");
            Self { module, layouter }
        }

        /// Asserts that the WGSL struct `name` has exactly the members `members`, in order,
        /// at the given Rust offsets, and the given Rust size.
        fn assert_struct(&self, name: &str, size: usize, members: &[(&str, usize)]) {
            let (handle, ty) = self
                .module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("no WGSL struct {name}"));
            let naga::TypeInner::Struct {
                members: wgsl_members,
                ..
            } = &ty.inner
            else {
                panic!("{name} is not a struct");
            };
            assert_eq!(
                self.layouter[handle].size as usize, size,
                "{name}: WGSL size vs Rust size"
            );
            let wgsl: Vec<(&str, usize)> = wgsl_members
                .iter()
                .map(|member| {
                    (
                        member.name.as_deref().unwrap_or_default(),
                        member.offset as usize,
                    )
                })
                .collect();
            assert_eq!(wgsl, members, "{name}: WGSL members vs Rust offsets");
        }
    }

    /// `assert_layout!(layouts, "WgslName", RustType { wgsl_member: rust_field, ... })`.
    macro_rules! assert_layout {
        ($layouts:expr, $wgsl:literal, $rust:ty { $($member:ident : $field:ident),* $(,)? }) => {
            $layouts.assert_struct(
                $wgsl,
                size_of::<$rust>(),
                &[$((stringify!($member), offset_of!($rust, $field))),*],
            )
        };
    }

    #[test]
    fn uniform_and_instance_records_match_the_wgsl_layouts() {
        let layouts = Layouts::of(STORAGE_WGSL);
        assert_layout!(
            layouts,
            "GlobalParams",
            GlobalParams {
                viewport_size: viewport_size,
                path_paint_base: path_paint_base,
                path_curve_base: path_curve_base,
                depth_scale: depth_scale,
                quad_count: quad_count,
                premultiplied_alpha: premultiplied_alpha,
                pad: pad,
            }
        );
        assert_layout!(
            layouts,
            "GammaParams",
            GammaParams {
                gamma_ratios: gamma_ratios,
                grayscale_enhanced_contrast: grayscale_enhanced_contrast,
                subpixel_enhanced_contrast: subpixel_enhanced_contrast,
                is_bgr: is_bgr,
                pad: _pad,
            }
        );
        assert_layout!(
            layouts,
            "SurfaceParams",
            SurfaceParams {
                bounds: bounds,
                content_mask: content_mask,
            }
        );
        assert_layout!(
            layouts,
            "Quad",
            gpui::Quad {
                order: order,
                border_style: border_style,
                bounds: bounds,
                content_mask: content_mask,
                background: background,
                border_color: border_color,
                corner_radii: corner_radii,
                border_widths: border_widths,
            }
        );
        assert_layout!(
            layouts,
            "Shadow",
            gpui::Shadow {
                order: order,
                blur_radius: blur_radius,
                bounds: bounds,
                corner_radii: corner_radii,
                content_mask: content_mask,
                color: color,
                shape_bounds: shape_bounds,
                shape_corner_radii: shape_corner_radii,
                inset: inset,
                pad: pad,
            }
        );
        assert_layout!(
            layouts,
            "Underline",
            gpui::Underline {
                order: order,
                pad: pad,
                bounds: bounds,
                content_mask: content_mask,
                color: color,
                thickness: thickness,
                wavy: wavy,
            }
        );
        assert_layout!(
            layouts,
            "MonochromeSprite",
            gpui::MonochromeSprite {
                order: order,
                pad: animation,
                tile: tile,
                bounds: bounds,
                content_mask: content_mask,
                color: color,
                transformation: transformation,
            }
        );
        assert_layout!(
            layouts,
            "PolychromeSprite",
            gpui::PolychromeSprite {
                order: order,
                pad: pad,
                tile: tile,
                grayscale: grayscale,
                opacity: opacity,
                bounds: bounds,
                content_mask: content_mask,
                corner_radii: corner_radii,
            }
        );
        assert_layout!(
            layouts,
            "PathTile",
            gpui::PathTile {
                paint: paint,
                curve_start: curve_start,
                curve_count: curve_count,
                backdrop: backdrop,
                top_left: top_left,
                bottom_right: bottom_right,
                reference: reference,
                curves_top_left: curves_top_left,
                curves_bottom_right: curves_bottom_right,
            }
        );
        assert_layout!(
            layouts,
            "PathCurve",
            gpui::PathCurve {
                p0: p0,
                p1: p1,
                a: a,
                b: b,
                sign: sign,
                pad: pad,
            }
        );
        assert_layout!(
            layouts,
            "PathPaint",
            gpui::PathPaint {
                bounds: bounds,
                content_mask: content_mask,
                color: color,
                even_odd: even_odd,
                pad: pad,
            }
        );
    }
}
