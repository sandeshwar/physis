// Fused coarse-bucket update and combine.
//
// Coarse cells advance from the time-averaged flux of the two fine stages,
// `phi - dt * div(0.5 * (F_1 + F_2)) / capacity`; fine cells take the second
// fine stage's result directly. Fusing the old `average_update` and `combine`
// kernels removes one dispatch and the coarse scratch plane.

struct TransportParams {
    // (nx, ny, stride, unused)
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
var<storage, read> first_x: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> first_y: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> second_x: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> second_y: array<vec2<f32>>;

@group(0) @binding(6)
var<storage, read> inv_capacity: array<vec2<f32>>;

@group(0) @binding(7)
var<storage, read> mask: array<f32>;

@group(0) @binding(8)
var<storage, read> fine: array<vec2<f32>>;

@group(0) @binding(9)
var<storage, read_write> out: array<vec2<f32>>;

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn average(first: vec2<f32>, second: vec2<f32>, one: f32) -> Ds {
    return ds_mul_f32(ds_add(to_ds(first), to_ds(second), one), 0.5);
}

@compute @workgroup_size(8, 8)
fn coarse_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let one = params.geom.w;
    let index = slot(x, y);

    if (mask[index] > 0.5) {
        out[index] = fine[index];
        return;
    }

    let flux_east = average(first_x[slot(x + 1, y)], second_x[slot(x + 1, y)], one);
    let flux_west = average(first_x[index], second_x[index], one);
    let flux_north = average(first_y[slot(x, y + 1)], second_y[slot(x, y + 1)], one);
    let flux_south = average(first_y[index], second_y[index], one);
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
    out[index] = vec2<f32>(updated.hi, updated.lo);
}
