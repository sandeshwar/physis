// 3D double-single flux-form advection–diffusion stage.
//
// This is the GPU counterpart of `physis-discir`'s `face_fluxes3d` +
// `Scalar3D::advance`: the conservative face flux
// `capacity * u * phi - k * dphi/dn`, with second-order (or first-order) upwind
// advection, capacity from the upwind cell and harmonically averaged
// conductivity `k = capacity * diffusivity`, assembled and applied from the
// 7-point stencil in double-single.
//
// Every read clamps into the interior: that is the mirror ghost a Neumann wall
// fills on the CPU side, so the diffusive wall flux vanishes identically and an
// advective wall flux is handled by the balance pass.
//
// `stage1` computes the fluxes of `state` and writes `out = state - dt * div F`
// (Euler) or the Heun predictor `out` and the half-update `half` (Heun).
// `stage2` recomputes the fluxes of `state` (the Heun predictor) and writes
// `half - 0.5 * dt * div F`. The two stage kernels share one bind layout: for
// stage 1 binding 1 is the base state and binding 6 the predictor; for stage 2
// binding 1 is the predictor and binding 6 the final state.

struct StageParams3D {
    // (nx, ny, nz, scheme: 0 = upwind, 1 = second-order upwind)
    dims: vec4<u32>,
    // (stride_x, stride_y, time: 0 = Euler, 1 = Heun, unused)
    shape: vec4<u32>,
    // Double-single (hi, lo) inverse spacings and velocity, then the step.
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    pad0: vec2<f32>,
    u_x: vec2<f32>,
    u_y: vec2<f32>,
    u_z: vec2<f32>,
    dt: vec2<f32>,
    // `one` is exactly 1.0 at runtime; lights up `ds_opaque_sub`.
    control: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: StageParams3D;

@group(0) @binding(1)
var<storage, read> state: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read_write> half: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> conductivity: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> inv_capacity: array<vec2<f32>>;

@group(0) @binding(6)
var<storage, read_write> out: array<vec2<f32>>;

fn slot(x: i32, y: i32, z: i32) -> u32 {
    return ((u32(z) + 1u) * params.shape.y + (u32(y) + 1u)) * params.shape.x + (u32(x) + 1u);
}

fn clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(params.dims.x) - 1);
}

fn clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(params.dims.y) - 1);
}

fn clamp_z(z: i32) -> i32 {
    return clamp(z, 0, i32(params.dims.z) - 1);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn state_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(state[slot(clamp_x(x), clamp_y(y), clamp_z(z))]);
}

fn capacity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(capacity[slot(clamp_x(x), clamp_y(y), clamp_z(z))]);
}

fn conductivity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(conductivity[slot(clamp_x(x), clamp_y(y), clamp_z(z))]);
}

fn speed_x() -> Ds {
    return Ds(params.u_x.x, params.u_x.y);
}

fn speed_y() -> Ds {
    return Ds(params.u_y.x, params.u_y.y);
}

fn speed_z() -> Ds {
    return Ds(params.u_z.x, params.u_z.y);
}

fn step_dt() -> Ds {
    return Ds(params.dt.x, params.dt.y);
}

fn inv_dx() -> Ds {
    return Ds(params.inv_dx.x, params.inv_dx.y);
}

fn inv_dy() -> Ds {
    return Ds(params.inv_dy.x, params.inv_dy.y);
}

fn inv_dz() -> Ds {
    return Ds(params.inv_dz.x, params.inv_dz.y);
}

fn non_negative(speed: Ds) -> bool {
    return speed.hi + speed.lo >= 0.0;
}

// Division to double-single accuracy: one Newton correction on the high parts.
// The residual's high parts can cancel exactly (large, nearly equal operands),
// so add the pair's parts before dividing.
fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = (residual.hi + residual.lo) / b.hi;
    let pair = ds_quick_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

// Harmonic mean of two conductivities; zero when both are zero.
fn harmonic(a: Ds, b: Ds, one: f32) -> Ds {
    let sum = ds_add(a, b, one);
    if (sum.hi + sum.lo <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let numerator = ds_mul_f32(ds_mul(a, b), 2.0);
    return ds_div(numerator, sum, one);
}

// Face `(i, j, k)` sits on the low side of cell `(i, j, k)`, matching
// `divergence_of` in `physis-discir`'s 3D flux. For positive speed the
// upstream cell is `(i - 1, j, k)`; for negative speed it is `(i, j, k)`, and
// the far cell of the second-order stencil is two cells upstream — the same
// direction-consistent convention as commit 1618310.
fn face_x(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_x();
    let upstream = non_negative(speed);
    let near_i = select(i, i - 1, upstream);
    var phi = state_at(near_i, j, k);
    if (params.dims.w == 1u) {
        let far_i = select(i + 1, i - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(far_i, j, k), 0.5), one);
    }
    let upstream_i = select(i, i - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(upstream_i, j, k));
    let gradient = ds_sub(state_at(i, j, k), state_at(i - 1, j, k), one);
    let face_k = harmonic(conductivity_at(i - 1, j, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dx())));
    return ds_add(advective, diffusive, one);
}

fn face_y(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_y();
    let upstream = non_negative(speed);
    let near_j = select(j, j - 1, upstream);
    var phi = state_at(i, near_j, k);
    if (params.dims.w == 1u) {
        let far_j = select(j + 1, j - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(i, far_j, k), 0.5), one);
    }
    let upstream_j = select(j, j - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, upstream_j, k));
    let gradient = ds_sub(state_at(i, j, k), state_at(i, j - 1, k), one);
    let face_k = harmonic(conductivity_at(i, j - 1, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dy())));
    return ds_add(advective, diffusive, one);
}

fn face_z(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_z();
    let upstream = non_negative(speed);
    let near_k = select(k, k - 1, upstream);
    var phi = state_at(i, j, near_k);
    if (params.dims.w == 1u) {
        let far_k = select(k + 1, k - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(i, j, far_k), 0.5), one);
    }
    let upstream_k = select(k, k - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, j, upstream_k));
    let gradient = ds_sub(state_at(i, j, k), state_at(i, j, k - 1), one);
    let face_k = harmonic(conductivity_at(i, j, k - 1), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dz())));
    return ds_add(advective, diffusive, one);
}

fn divergence(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let dx_term = ds_mul(
        ds_sub(face_x(i + 1, j, k, one), face_x(i, j, k, one), one),
        inv_dx(),
    );
    let dy_term = ds_mul(
        ds_sub(face_y(i, j + 1, k, one), face_y(i, j, k, one), one),
        inv_dy(),
    );
    let dz_term = ds_mul(
        ds_sub(face_z(i, j, k + 1, one), face_z(i, j, k, one), one),
        inv_dz(),
    );
    return ds_add(ds_add(dx_term, dy_term, one), dz_term, one);
}

@compute @workgroup_size(8, 8, 4)
fn stage1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z) {
        return;
    }
    let one = params.control.x;
    let x = i32(gid.x);
    let y = i32(gid.y);
    let z = i32(gid.z);
    let index = slot(x, y, z);
    let base = to_ds(state[index]);
    let inv_cap = to_ds(inv_capacity[index]);
    let rate = ds_mul(ds_mul(divergence(x, y, z, one), inv_cap), step_dt());
    let predicted = ds_sub(base, rate, one);
    out[index] = vec2<f32>(predicted.hi, predicted.lo);
    if (params.shape.z == 1u) {
        let half_value = ds_sub(base, ds_mul_f32(rate, 0.5), one);
        half[index] = vec2<f32>(half_value.hi, half_value.lo);
    }
}

@compute @workgroup_size(8, 8, 4)
fn stage2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z) {
        return;
    }
    let one = params.control.x;
    let x = i32(gid.x);
    let y = i32(gid.y);
    let z = i32(gid.z);
    let index = slot(x, y, z);
    let inv_cap = to_ds(inv_capacity[index]);
    let half_value = to_ds(half[index]);
    let rate = ds_mul_f32(
        ds_mul(ds_mul(divergence(x, y, z, one), inv_cap), step_dt()),
        0.5,
    );
    let next = ds_sub(half_value, rate, one);
    out[index] = vec2<f32>(next.hi, next.lo);
}
