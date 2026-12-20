/// AQW build: the color matrix step for many cacheAsBitmap objects at once, each in its own slot of
/// an atlas page (see `filters::batch`). Per slot, the same math as `color_matrix.wgsl` with that
/// object's matrix.

struct VertexInput {
    /// The corner of the quad (0,0 to 1,1).
    @location(0) position: vec2<f32>,
    @location(1) unused_uv: vec2<f32>,
};

struct Instance {
    /// The slot: x, y, width, height in texels.
    @location(2) rect: vec4<f32>,
    /// Page width and height in texels.
    @location(3) page: vec4<f32>,
    /// What each channel is made of: red, green, blue, alpha.
    @location(4) to_r: vec4<f32>,
    @location(5) to_g: vec4<f32>,
    @location(6) to_b: vec4<f32>,
    @location(7) to_a: vec4<f32>,
    /// And what is added to it (0 to 255).
    @location(8) extra: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) to_r: vec4<f32>,
    @location(2) @interpolate(flat) to_g: vec4<f32>,
    @location(3) @interpolate(flat) to_b: vec4<f32>,
    @location(4) @interpolate(flat) to_a: vec4<f32>,
    @location(5) @interpolate(flat) extra: vec4<f32>,
};

@group(0) @binding(0) var texture: texture_2d<f32>;
@group(0) @binding(1) var texture_sampler: sampler;

@vertex
fn main_vertex(in: VertexInput, instance: Instance) -> VertexOutput {
    let texel = instance.rect.xy + in.position * instance.rect.zw;
    let p = texel / instance.page.xy;
    let pos = vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    return VertexOutput(pos, p, instance.to_r, instance.to_g, instance.to_b, instance.to_a, instance.extra);
}

// `src`: its color not multiplied by its alpha.
fn channel(src: vec4<f32>, to: vec4<f32>, extra: f32) -> f32 {
    return clamp((to.x * src.r) + (to.y * src.g) + (to.z * src.b) + (to.w * src.a) + (extra / 255.0), 0.0, 1.0);
}

@fragment
fn main_fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // (Nearest, at a texel's center: never a texel of the next slot.)
    var src = textureSampleLevel(texture, texture_sampler, in.uv, 0.0);
    // Turu: guard `src.a > 0.0` as `color_matrix.wgsl` does; `0.0 / 0.0` is NaN, which `clamp`
    // may keep (white on Mali Vulkan).
    if (src.a > 0.0) {
        src = vec4<f32>(src.rgb / src.a, src.a);
    } else {
        src = vec4<f32>(0.0);
    }
    let color = vec4<f32>(
        channel(src, in.to_r, in.extra.x),
        channel(src, in.to_g, in.extra.y),
        channel(src, in.to_b, in.extra.z),
        channel(src, in.to_a, in.extra.w),
    );
    return vec4<f32>(color.rgb * color.a, color.a);
}
