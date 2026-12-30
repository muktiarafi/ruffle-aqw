use enum_map::Enum;

use ruffle_render::{commands::RenderBlendMode, pixel_bender::PixelBenderShaderHandle};
use swf::BlendMode;

#[derive(Enum, Debug, Copy, Clone)]
pub enum ComplexBlend {
    Multiply,   // Can't be trivial, 0 alpha is special case
    Lighten,    // Might be trivial but I can't reproduce the right colors
    Darken,     // Might be trivial but I can't reproduce the right colors
    Difference, // Can't be trivial, relies on abs operation
    Invert,     // May be trivial using a constant? Hard because it's without premultiplied alpha
    Alpha,      // Can't be trivial, requires layer tracking
    Erase,      // Can't be trivial, requires layer tracking
    Overlay,    // Can't be trivial, big math expression
    HardLight,  // Can't be trivial, big math expression
}

#[derive(Debug, Clone)]
pub enum BlendType {
    /// Trivial blends can be expressed with just a "draw bitmap" with blend states
    Trivial(TrivialBlend),

    /// Complex blends require a shader to express, so they are separated out into their own render
    Complex(ComplexBlend),

    /// Invoke a custom `PixelBender` shader.
    Shader(PixelBenderShaderHandle),
}

impl BlendType {
    pub fn from(mode: RenderBlendMode) -> BlendType {
        match mode {
            RenderBlendMode::Builtin(BlendMode::Normal) => BlendType::Trivial(TrivialBlend::Normal),
            RenderBlendMode::Builtin(BlendMode::Layer) => BlendType::Trivial(TrivialBlend::Normal),
            RenderBlendMode::Builtin(BlendMode::Multiply) => {
                BlendType::Complex(ComplexBlend::Multiply)
            }
            RenderBlendMode::Builtin(BlendMode::Screen) => BlendType::Trivial(TrivialBlend::Screen),
            RenderBlendMode::Builtin(BlendMode::Lighten) => {
                BlendType::Complex(ComplexBlend::Lighten)
            }
            RenderBlendMode::Builtin(BlendMode::Darken) => BlendType::Complex(ComplexBlend::Darken),
            RenderBlendMode::Builtin(BlendMode::Difference) => {
                BlendType::Complex(ComplexBlend::Difference)
            }
            RenderBlendMode::Builtin(BlendMode::Add) => BlendType::Trivial(TrivialBlend::Add),
            RenderBlendMode::Builtin(BlendMode::Subtract) => {
                BlendType::Trivial(TrivialBlend::Subtract)
            }
            RenderBlendMode::Builtin(BlendMode::Invert) => BlendType::Complex(ComplexBlend::Invert),
            RenderBlendMode::Builtin(BlendMode::Alpha) => BlendType::Complex(ComplexBlend::Alpha),
            RenderBlendMode::Builtin(BlendMode::Erase) => BlendType::Complex(ComplexBlend::Erase),
            RenderBlendMode::Builtin(BlendMode::Overlay) => {
                BlendType::Complex(ComplexBlend::Overlay)
            }
            RenderBlendMode::Builtin(BlendMode::HardLight) => {
                BlendType::Complex(ComplexBlend::HardLight)
            }
            RenderBlendMode::Shader(shader) => BlendType::Shader(shader),
        }
    }

    /// AQW build (Turu): this blend, done by the GPU itself where it can
    /// (`Descriptors::native_blends`): a draw like the others then, that needs neither a copy of
    /// what is under it nor a pass of its own.
    pub fn native(self, native: bool) -> BlendType {
        match self {
            BlendType::Complex(ComplexBlend::Overlay) if native => {
                BlendType::Trivial(TrivialBlend::NativeOverlay)
            }
            BlendType::Complex(ComplexBlend::HardLight) if native => {
                BlendType::Trivial(TrivialBlend::NativeHardLight)
            }
            blend => blend,
        }
    }

    pub fn default_color(&self) -> wgpu::Color {
        wgpu::Color::TRANSPARENT
    }
}

#[derive(Enum, Debug, Copy, Clone, PartialEq, Eq)]
pub enum TrivialBlend {
    Normal,
    Add,
    Subtract,
    Screen,
    /// Only valid onto a fully opaque target (see `ComplexBlend::Multiply`): with dst alpha
    /// 1 the multiply shader reduces to `src * dst + dst * (1 - src_alpha)`.
    MultiplyOntoOpaque,
    /// AQW build (Turu): `ComplexBlend::Overlay` and `HardLight` as blend equations of the GPU's
    /// own (see `BlendType::native`), onto any target. They have pipelines only where
    /// `Descriptors::native_blends` is true.
    NativeOverlay,
    NativeHardLight,
}

impl TrivialBlend {
    /// AQW build (Turu): whether only `Descriptors::native_blends` has it.
    pub fn is_native(self) -> bool {
        matches!(self, Self::NativeOverlay | Self::NativeHardLight)
    }

    pub fn blend_state(self) -> wgpu::BlendState {
        // out = <src_factor> * src <operation> <dst_factor> * dst
        match self {
            TrivialBlend::Normal => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            TrivialBlend::Add => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            TrivialBlend::Screen => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            TrivialBlend::Subtract => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::ReverseSubtract,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            TrivialBlend::MultiplyOntoOpaque => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            // (States that stand for the equations: wgpu has no name for those.)
            #[cfg(not(target_family = "wasm"))]
            TrivialBlend::NativeOverlay => wgpu::hal::aqw_blend::AdvancedBlend::Overlay.state(),
            #[cfg(not(target_family = "wasm"))]
            TrivialBlend::NativeHardLight => wgpu::hal::aqw_blend::AdvancedBlend::HardLight.state(),
            #[cfg(target_family = "wasm")]
            TrivialBlend::NativeOverlay | TrivialBlend::NativeHardLight => {
                unreachable!("no native blends on the web")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(mode: BlendMode, native: bool) -> BlendType {
        BlendType::from(RenderBlendMode::Builtin(mode)).native(native)
    }

    #[test]
    fn only_overlay_and_hard_light_are_native_and_only_when_asked() {
        assert!(matches!(
            of(BlendMode::Overlay, true),
            BlendType::Trivial(TrivialBlend::NativeOverlay)
        ));
        assert!(matches!(
            of(BlendMode::HardLight, true),
            BlendType::Trivial(TrivialBlend::NativeHardLight)
        ));
        assert!(matches!(
            of(BlendMode::Overlay, false),
            BlendType::Complex(ComplexBlend::Overlay)
        ));
        assert!(matches!(
            of(BlendMode::HardLight, false),
            BlendType::Complex(ComplexBlend::HardLight)
        ));
        for mode in [BlendMode::Multiply, BlendMode::Lighten, BlendMode::Invert] {
            assert!(matches!(of(mode, true), BlendType::Complex(_)));
        }
    }

    /// The backend tells the native blends by their states: no other blend may have one.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn native_states_are_their_own() {
        use enum_map::Enum;
        let all = || (0..TrivialBlend::LENGTH).map(TrivialBlend::from_usize);
        for native in all().filter(|blend| blend.is_native()) {
            assert!(
                all()
                    .filter(|&blend| blend != native)
                    .all(|blend| blend.blend_state() != native.blend_state()),
                "{native:?} shares its state"
            );
        }
    }

    /// wgpu knows nothing of what the native blends' states stand for: it has to take them as
    /// states like any other. (On a device without the blends they'd draw wrong, but nothing is
    /// drawn here.)
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_takes_the_native_states() {
        let Some((_guard, descriptors)) = crate::shape_uploads::tests::descriptors() else {
            return;
        };
        let scope = descriptors
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let pipelines = crate::Pipelines::new(
            &descriptors.device,
            &descriptors.shaders,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            &descriptors.bind_layouts,
            true,
        );
        for blend in [TrivialBlend::NativeOverlay, TrivialBlend::NativeHardLight] {
            pipelines.bitmap(blend).stencilless_pipeline();
        }
        let error = futures::executor::block_on(scope.pop());
        assert!(error.is_none(), "{error:?}");
    }
}
