// Face fluxes of the flux-form thermal step, in double-single.
//
// A face flux is `capacity * u * phi - k * dphi/dn` with
// `k = capacity * diffusivity` (conductivity). It is the same number the CPU
// reference computes in `physis-discir`'s `face_fluxes`, including:
//
//   * second-order upwind reconstruction of the advected value,
//   * capacity taken from the upwind cell,
//   * conductivity harmonically averaged across the face,
//   * Neumann walls, realised by clamping every cell read to the interior
//     (the ghost cell mirrors its neighbour, so the normal gradient vanishes).
//
// Values are `vec2<f32>` double-single pairs; `x = hi`, `y = lo`.

struct TransportParams {
    // (nx, ny, stride, flag)
    dims: vec4<u32>,
    // (dx, dy, dt, one); `one` is exactly 1.0 at runtime.
    geom: vec4<f32>,
    // (u_x, u_y, 1/dx, 1/dy)
    speed: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: TransportParams;

@group(0) @binding(1)
var<storage, read> state: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> conductivity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read_write> flux_out: array<vec2<f32>>;

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(params.dims.x) - 1);
}

fn clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(params.dims.y) - 1);
}

fn state_at(x: i32, y: i32) -> Ds {
    let value = state[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn capacity_at(x: i32, y: i32) -> Ds {
    let value = capacity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn conductivity_at(x: i32, y: i32) -> Ds {
    let value = conductivity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

// Division to double-single accuracy: one Newton correction on the high parts.
fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = residual.hi / b.hi;
    let pair = ds_quick_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

// Harmonic mean of two conductivities; zero when both are zero.
fn harmonic(a: Ds, b: Ds, one: f32) -> Ds {
    let sum = ds_add(a, b, one);
    if (sum.hi <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let numerator = ds_mul_f32(ds_mul(a, b), 2.0);
    return ds_div(numerator, sum, one);
}

@compute @workgroup_size(8, 8)
fn flux_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > params.dims.x || gid.y >= params.dims.y) {
        return;
    }
    let i = i32(gid.x);
    let j = i32(gid.y);
    let one = params.geom.w;
    let speed = params.speed.x;

    let direction = select(1, -1, speed >= 0.0);
    let near = state_at(i + direction, j);
    let far = state_at(i + 2 * direction, j);
    let phi = ds_sub(ds_mul_f32(near, 1.5), ds_mul_f32(far, 0.5), one);

    let upstream = select(i, i - 1, speed >= 0.0);
    let advective = ds_mul(ds_mul_f32(phi, speed), capacity_at(upstream, j));

    let gradient = ds_mul_f32(
        ds_sub(state_at(i, j), state_at(i - 1, j), one),
        params.speed.z,
    );
    let face_k = harmonic(conductivity_at(i - 1, j), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));

    let total = ds_add(advective, diffusive, one);
    flux_out[slot(i, j)] = vec2<f32>(total.hi, total.lo);
}

@compute @workgroup_size(8, 8)
fn flux_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y > params.dims.y) {
        return;
    }
    let i = i32(gid.x);
    let j = i32(gid.y);
    let one = params.geom.w;
    let speed = params.speed.y;

    let direction = select(1, -1, speed >= 0.0);
    let near = state_at(i, j + direction);
    let far = state_at(i, j + 2 * direction);
    let phi = ds_sub(ds_mul_f32(near, 1.5), ds_mul_f32(far, 0.5), one);

    let upstream = select(j, j - 1, speed >= 0.0);
    let advective = ds_mul(ds_mul_f32(phi, speed), capacity_at(i, upstream));

    let gradient = ds_mul_f32(
        ds_sub(state_at(i, j), state_at(i, j - 1), one),
        params.speed.w,
    );
    let face_k = harmonic(conductivity_at(i, j - 1), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));

    let total = ds_add(advective, diffusive, one);
    flux_out[slot(i, j)] = vec2<f32>(total.hi, total.lo);
}
