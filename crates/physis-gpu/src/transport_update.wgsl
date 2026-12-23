// Masked flux-form update: `phi - dt * div(F) / capacity`.
//
// The `flag` in `dims.w` selects which cells are written with the new value
// (1 = fine bucket, 0 = coarse bucket); every other cell receives the base
// state unchanged, exactly like the CPU reference's `update_masked`.

struct TransportParams {
    // (nx, ny, stride, flag)
    dims: vec4<u32>,
    // (dx, dy, dt, one)
    geom: vec4<f32>,
    // (1/dx, 1/dy, 0, 0)
    speed: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: TransportParams;

@group(0) @binding(1)
var<storage, read> state: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> flux_x: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> flux_y: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> inv_capacity: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> mask: array<f32>;

@group(0) @binding(6)
var<storage, read_write> out: array<vec2<f32>>;

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

@compute @workgroup_size(8, 8)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let one = params.geom.w;
    let index = slot(x, y);

    let flux_east = to_ds(flux_x[slot(x + 1, y)]);
    let flux_west = to_ds(flux_x[index]);
    let flux_north = to_ds(flux_y[slot(x, y + 1)]);
    let flux_south = to_ds(flux_y[index]);
    let divergence = ds_add(
        ds_mul_f32(ds_sub(flux_east, flux_west, one), params.speed.z),
        ds_mul_f32(ds_sub(flux_north, flux_south, one), params.speed.w),
        one,
    );
    let base = to_ds(state[index]);
    let delta = ds_mul_f32(
        ds_mul(divergence, to_ds(inv_capacity[index])),
        -params.geom.z,
    );
    let updated = ds_add(base, delta, one);

    // The kernel applies to the bucket named by `flag` (1 = fine, 0 = coarse).
    let in_bucket = select(mask[index] < 0.5, mask[index] > 0.5, params.dims.w == 1u);
    var result = base;
    if (in_bucket) {
        result = updated;
    }
    out[index] = vec2<f32>(result.hi, result.lo);
}
