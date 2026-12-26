/// AQW build: one direction of one round of a blur, with running sums (see `filters::blur_sums`):
/// each invocation walks along a stretch of a line, adding the texel that comes into reach and
/// taking off the one that leaves it.
/// (`FORMAT`, `Texel`, `pick` and `stored` come from `blur_sums.rs`: all channels, or alpha.)

struct Job {
    /// The slot: x, y, width, height in texels.
    rect: vec4<u32>,
    /// full_size, m, first_weight (see `blur.rs`), and 1.0 for a vertical blur (else 0.0).
    params: vec4<f32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<FORMAT, write>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;
/// What each workgroup does: its job (12 bits), which `SPAN` texels along the blur and which
/// `SPAN` lines across it (10 bits each).
@group(0) @binding(3) var<storage, read> tiles: array<u32>;

const SPAN = 64u;

/// A texel's channels as whole numbers (0 to 255), so that the sums are exact.
fn texel(at: vec2<i32>) -> Texel {
    return round(pick(textureLoad(source, at, 0)) * 255.0);
}

@compute @workgroup_size(SPAN)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let tile = tiles[group.x];
    let job = jobs[tile & 0xfffu];
    let vertical = job.params.w > 0.5;
    // Along the blur, and across it.
    let size = select(job.rect.zw, job.rect.wz, vertical);
    let line = (tile >> 22u) * SPAN + index;
    if (line >= size.y) {
        return;
    }
    let along = select(vec2<i32>(1, 0), vec2<i32>(0, 1), vertical);
    let origin = vec2<i32>(job.rect.xy) + along.yx * i32(line);
    let last = i32(size.x) - 1;
    let start = i32(((tile >> 12u) & 0x3ffu) * SPAN);
    let end = min(start + i32(SPAN), i32(size.x));
    let full_size = job.params.x;
    let m = i32(job.params.y);
    let weight = job.params.z;

    // The texels that count whole (`m` to either side), and the one before them, which counts
    // `weight`, like the one after them. Beyond the slot's edge, its last texel again.
    var sum = Texel();
    for (var i = start - m; i <= start + m; i++) {
        sum += texel(origin + along * clamp(i, 0, last));
    }
    var before = texel(origin + along * clamp(start - m - 1, 0, last));
    for (var i = start; i < end; i++) {
        let after = texel(origin + along * clamp(i + m + 1, 0, last));
        let total = sum + (before + after) * weight;
        // Rounded down, as in `blur.wgsl`. (The bit added: a whole number may come out of the
        // division a hair below itself.)
        textureStore(destination, origin + along * i, stored(floor(total / full_size + 0.001) / 255.0));
        before = texel(origin + along * clamp(i - m, 0, last));
        sum += after - before;
    }
}
