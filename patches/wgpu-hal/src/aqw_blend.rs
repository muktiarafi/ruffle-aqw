//! AQW build (Turu): the blends the GPU can do by itself with `GL_KHR_blend_equation_advanced`.
//!
//! wgpu has no name for them, so the renderer asks for one with a [`wgt::BlendState`] that
//! nothing else uses ([`AdvancedBlend::state`]), and the OpenGL backend turns that state into the
//! extension's blend equation. A fragment shader drawn with one has to say so
//! ([`declare_support`]).
//!
//! Outside `gles`, which isn't built on Apple's systems, so that its tests run everywhere.

use alloc::string::String;

/// A blend of `GL_KHR_blend_equation_advanced`, for colors premultiplied by their alpha.
///
/// Only for a device whose `gles::Device::aqw_advanced_blends` is true, and for pipelines with one
/// color target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvancedBlend {
    /// Multiplies where the backdrop is dark, screens where it is light.
    Overlay,
    /// Multiplies where the source is dark, screens where it is light.
    HardLight,
}

impl AdvancedBlend {
    pub const ALL: [Self; 2] = [Self::Overlay, Self::HardLight];

    /// The state that stands for this blend. A valid one of its own (twice the product of both
    /// colors), so that wgpu takes it. The two differ only in how they write the same alpha,
    /// `src + dst - src * dst`.
    pub const fn state(self) -> wgt::BlendState {
        wgt::BlendState {
            color: wgt::BlendComponent {
                src_factor: wgt::BlendFactor::Dst,
                dst_factor: wgt::BlendFactor::Src,
                operation: wgt::BlendOperation::Add,
            },
            alpha: match self {
                Self::Overlay => wgt::BlendComponent::OVER,
                Self::HardLight => wgt::BlendComponent {
                    src_factor: wgt::BlendFactor::OneMinusDstAlpha,
                    dst_factor: wgt::BlendFactor::One,
                    operation: wgt::BlendOperation::Add,
                },
            },
        }
    }

    /// The blend `state` stands for, if it is one of [`Self::state`].
    pub fn from_state(state: &wgt::BlendState) -> Option<Self> {
        Self::ALL.into_iter().find(|blend| blend.state() == *state)
    }

    /// `GL_OVERLAY_KHR` and `GL_HARDLIGHT_KHR`: for `glBlendEquation` only, not for
    /// `glBlendEquationSeparate`.
    pub const fn gl_equation(self) -> u32 {
        match self {
            Self::Overlay => 0x9296,
            Self::HardLight => 0x929B,
        }
    }

    /// Whether `equation` is one of [`Self::gl_equation`].
    pub fn is_gl_equation(equation: u32) -> bool {
        Self::ALL
            .into_iter()
            .any(|blend| blend.gl_equation() == equation)
    }
}

/// Whether the blends are asked for (`RUFFLE_NATIVE_BLENDS=1`). Without it the OpenGL backend takes
/// every blend state for what it says, as wgpu's own does.
#[cfg(any(dx12, gles_with_std, metal, vulkan))]
pub fn asked() -> bool {
    std::env::var("RUFFLE_NATIVE_BLENDS").is_ok_and(|value| !value.is_empty() && value != "0")
}

#[cfg(not(any(dx12, gles_with_std, metal, vulkan)))]
pub fn asked() -> bool {
    false
}

/// The fragment shader `glsl` (naga's) with the declaration that it may be drawn with every
/// [`AdvancedBlend`]: without it OpenGL refuses the draw (`GL_INVALID_OPERATION`).
pub fn declare_support(glsl: &str) -> String {
    const EXTENSION: &str = "#extension GL_KHR_blend_equation_advanced : require\n";
    const LAYOUT: &str = "layout(blend_support_overlay, blend_support_hardlight) out;\n";
    // `#extension` lines come before anything that isn't one (and after `#version`).
    let header: usize = glsl
        .split_inclusive('\n')
        .take_while(|line| line.starts_with('#') || line.trim().is_empty())
        .map(str::len)
        .sum();
    let (header, body) = glsl.split_at(header);
    let mut out = String::with_capacity(glsl.len() + EXTENSION.len() + LAYOUT.len());
    out.push_str(header);
    out.push_str(EXTENSION);
    out.push_str(LAYOUT);
    out.push_str(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_stands_for_one_blend() {
        for blend in AdvancedBlend::ALL {
            assert_eq!(AdvancedBlend::from_state(&blend.state()), Some(blend));
            assert!(AdvancedBlend::is_gl_equation(blend.gl_equation()));
        }
        for plain in [
            wgt::BlendState::REPLACE,
            wgt::BlendState::ALPHA_BLENDING,
            wgt::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        ] {
            assert_eq!(AdvancedBlend::from_state(&plain), None);
        }
        // `GL_FUNC_ADD`, `GL_FUNC_REVERSE_SUBTRACT`.
        assert!(!AdvancedBlend::is_gl_equation(0x8006));
        assert!(!AdvancedBlend::is_gl_equation(0x800B));
    }

    #[test]
    fn support_is_declared_after_the_other_extensions() {
        let glsl = "#version 320 es\n#extension GL_EXT_texture_shadow_lod : require\n\n\
                    precision highp float;\nlayout(location = 0) out vec4 color;\nvoid main() {}\n";
        assert_eq!(
            declare_support(glsl),
            "#version 320 es\n#extension GL_EXT_texture_shadow_lod : require\n\n\
             #extension GL_KHR_blend_equation_advanced : require\n\
             layout(blend_support_overlay, blend_support_hardlight) out;\n\
             precision highp float;\nlayout(location = 0) out vec4 color;\nvoid main() {}\n"
        );
    }
}
