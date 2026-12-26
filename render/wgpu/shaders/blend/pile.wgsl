// NOTE: The `common.wgsl` source is prepended to this before compilation.
// AQW build: applies all the layers over a tile to the backdrop, one after the other (see
// `surface/piles.rs`, which fills in the pages). The target is opaque: alpha is 1 all along.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // The first of the tile's links.
    @location(0) @interpolate(flat) link: u32,
};

@group(2) @binding(0) var backdrop: texture_2d<f32>;
// Four layers of a tile's list (x, y: their numbers, 16 bits each; 0 is none), and what comes
// after them (z; 0 is nothing).
@group(2) @binding(1) var<storage, read> links: array<vec4<u32>>;
// A layer. x, y: its first corner and its last, 16 bits a coordinate; z: where the first is in
// its page, 12 bits a coordinate, and the page; w: its blend.
@group(2) @binding(2) var<storage, read> layers: array<vec4<u32>>;
// PAGES

// `tile`: its corner in pixels, 16 bits a coordinate, and the first of its links.
@vertex
fn main_vertex(@builtin(vertex_index) index: u32, @location(0) tile: vec2<u32>) -> VertexOutput {
    // Two triangles: 0 1 2, 2 1 3.
    let corner = (0x312210u >> (index * 4u)) & 3u;
    let first = vec2<u32>(tile.x & 0xffffu, tile.x >> 16u);
    let at = vec2<f32>(first + vec2<u32>(corner & 1u, corner >> 1u) * 16u);
    let position = common__globals.global_matrix * vec4<f32>(at, 0.0, 1.0);
    return VertexOutput(position, tile.y);
}

fn load(page: u32, at: vec2<i32>) -> vec4<f32> {
    switch page {
// CASES
        default: { return vec4<f32>(0.0); }
    }
}

// `s` as if it lay over nothing, onto the opaque `d`.
fn hard_light(s: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return select(1.0 - 2.0 * (1.0 - d) * (1.0 - s), 2.0 * s * d, s <= vec3<f32>(0.5));
}

fn blend(mode: u32, src: vec4<f32>, d: vec3<f32>) -> vec3<f32> {
    let s = src.rgb;
    let rest = 1.0 - src.a;
    switch mode {
        case 0u: { return s + d * rest; }
        case 1u: { return s + d; }
        case 2u: { return d - s; }
        case 3u: { return s + d * (1.0 - s); }
        case 4u: { return s * d + d * rest; }
        default: {}
    }
    // (These need the layer's own color.)
    if (src.a <= 0.0) {
        return d;
    }
    let own = s / src.a;
    var both: vec3<f32>;
    switch mode {
        case 5u: { both = max(own, d); }
        case 6u: { both = min(own, d); }
        case 7u: { both = abs(d - own); }
        case 8u: { both = 1.0 - d; }
        case 9u: { both = hard_light(d, own); }
        default: { both = hard_light(own, d); }
    }
    return d * rest + src.a * both;
}

// The layer's color at a pixel: nothing outside of it, which changes nothing in any blend.
fn sample(layer: vec4<u32>, at: vec2<u32>) -> vec4<f32> {
    let first = vec2<u32>(layer.x & 0xffffu, layer.x >> 16u);
    let end = vec2<u32>(layer.y & 0xffffu, layer.y >> 16u);
    let in_page = vec2<u32>(layer.z & 4095u, (layer.z >> 12u) & 4095u);
    let color = load(layer.z >> 24u, vec2<i32>(in_page + at - first));
    return select(vec4<f32>(0.0), color, all(at >= first) && all(at < end));
}

fn apply(layer: vec4<u32>, src: vec4<f32>, color: vec3<f32>) -> vec3<f32> {
    // (To 8 bits, as it would be in the target.)
    return floor(saturate(blend(layer.w, src, color)) * 255.0 + 0.5) / 255.0;
}

@fragment
fn main_fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = vec2<u32>(in.position.xy);
    var color = textureLoad(backdrop, at, 0).rgb;
    // Four at a time: their colors are on the way together, instead of one after the other.
    for (var next = in.link; next != 0u;) {
        let link = links[next];
        next = link.z;
        let a = layers[link.x & 0xffffu];
        let b = layers[link.x >> 16u];
        let c = layers[link.y & 0xffffu];
        let d = layers[link.y >> 16u];
        let color_a = sample(a, at);
        let color_b = sample(b, at);
        let color_c = sample(c, at);
        let color_d = sample(d, at);
        color = apply(a, color_a, color);
        color = apply(b, color_b, color);
        color = apply(c, color_c, color);
        color = apply(d, color_d, color);
    }
    return vec4<f32>(color, 1.0);
}
