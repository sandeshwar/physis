// 3D double-single coupled stage: second-order (limited or unlimited) or
// first-order upwind advection from a staggered (x-face, y-face, z-face)
// velocity field, capacity from the upwind cell, harmonically averaged
// conductivity `k = capacity * diffusivity`, and Heun (two-stage) time
// integration.
//
// This is the GPU counterpart of `physis-discir`'s `face_fluxes3d` +
// `Scalar3D::advance` with a staggered `FaceVector3D`, including commit
// 1618310's direction-consistent upwind faces: for a positive face speed the
// upstream cell is `(i - 1, j, k)` and the far cell `(i - 2, j, k)`; for a
// negative face speed they are `(i, j, k)` and `(i + 1, j, k)`. State reads
// resolve the configured boundary condition: Neumann mirrors the adjacent
// interior cell, Dirichlet puts the wall on the boundary face (cell ghost
// `2w - interior`), and periodic wraps to the opposite side. Capacity and
// conductivity still clamp into the interior, and the full wall flux is
// summed by the companion balance pass.
//
// The face velocities are flat and halo-free, matching `PressureProjection3D`:
//   x: `i + (nx + 1) * (j + ny * k)`     for `i in 0..=nx`
//   y: `i + nx * (j + (ny + 1) * k)`     for `j in 0..=ny`
//   z: `i + nx * (j + ny * k)`           for `k in 0..=nz`
//
// `stage1` writes the predictor and, for Heun, the half update; `stage2`
// recomputes the fluxes at the predictor and writes the final state.

struct CoupledStageParams3D {
    // (nx, ny, nz, scheme: 0 = upwind, 1 = second-order upwind, 2 = limited second-order upwind)
    dims: vec4<u32>,
    // (stride_x, stride_y, time: 0 = Euler, 1 = Heun, unused)
    shape: vec4<u32>,
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    pad0: vec2<f32>,
    pad1: vec2<f32>,
    pad2: vec2<f32>,
    pad3: vec2<f32>,
    dt: vec2<f32>,
    // Boundary codes: 0 = Neumann, 1 = Dirichlet, 2 = periodic.
    // `bc_xy` holds (left, right, bottom, top); `bc_z` holds (back, front).
    bc_xy: vec4<u32>,
    bc_z: vec4<u32>,
    // Double-single wall values for (left, right), (bottom, top), (back, front).
    wall_x: vec4<f32>,
    wall_y: vec4<f32>,
    wall_z: vec4<f32>,
    // `one` is exactly 1.0 at runtime; lights up `ds_opaque_sub`.
    control: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: CoupledStageParams3D;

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

@group(0) @binding(7)
var<storage, read> velocity_x: array<vec2<f32>>;

@group(0) @binding(8)
var<storage, read> velocity_y: array<vec2<f32>>;

@group(0) @binding(9)
var<storage, read> velocity_z: array<vec2<f32>>;

fn slot(x: i32, y: i32, z: i32) -> u32 {
    return ((u32(z) + 1u) * params.shape.y + (u32(y) + 1u)) * params.shape.x + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

const BC_NEUMANN: u32 = 0u;
const BC_DIRICHLET: u32 = 1u;
const BC_PERIODIC: u32 = 2u;

fn wrap(index: i32, count: i32) -> i32 {
    let m = index % count;
    if (m < 0) {
        return m + count;
    }
    return m;
}

fn resolve_axis(index: i32, count: i32, low: u32, high: u32) -> i32 {
    if (index == -1 && low == BC_PERIODIC) {
        return count - 1;
    }
    if (index == count && high == BC_PERIODIC) {
        return 0;
    }
    if (index >= -1 && index <= count) {
        return index;
    }
    if (index < 0) {
        if (low == BC_PERIODIC) {
            return wrap(index, count);
        }
        return -1;
    }
    if (high == BC_PERIODIC) {
        return wrap(index, count);
    }
    return count;
}

fn wall_left() -> Ds {
    return Ds(params.wall_x.x, params.wall_x.y);
}

fn wall_right() -> Ds {
    return Ds(params.wall_x.z, params.wall_x.w);
}

fn wall_bottom() -> Ds {
    return Ds(params.wall_y.x, params.wall_y.y);
}

fn wall_top() -> Ds {
    return Ds(params.wall_y.z, params.wall_y.w);
}

fn wall_back() -> Ds {
    return Ds(params.wall_z.x, params.wall_z.y);
}

fn wall_front() -> Ds {
    return Ds(params.wall_z.z, params.wall_z.w);
}

fn state_at(x: i32, y: i32, z: i32, one: f32) -> Ds {
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let nz = i32(params.dims.z);
    let rx = resolve_axis(x, nx, params.bc_xy.x, params.bc_xy.y);
    let ry = resolve_axis(y, ny, params.bc_xy.z, params.bc_xy.w);
    let rz = resolve_axis(z, nz, params.bc_z.x, params.bc_z.y);
    let ix = clamp(rx, 0, nx - 1);
    let iy = clamp(ry, 0, ny - 1);
    let iz = clamp(rz, 0, nz - 1);
    var value = to_ds(state[slot(ix, iy, iz)]);
    if (rx == -1) {
        if (params.bc_xy.x == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_left(), 2.0), value, one);
        }
    } else if (rx == nx) {
        if (params.bc_xy.y == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_right(), 2.0), value, one);
        }
    }
    if (ry == -1) {
        if (params.bc_xy.z == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_bottom(), 2.0), value, one);
        }
    } else if (ry == ny) {
        if (params.bc_xy.w == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_top(), 2.0), value, one);
        }
    }
    if (rz == -1) {
        if (params.bc_z.x == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_back(), 2.0), value, one);
        }
    } else if (rz == nz) {
        if (params.bc_z.y == BC_DIRICHLET) {
            value = ds_sub(ds_mul_f32(wall_front(), 2.0), value, one);
        }
    }
    return value;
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

fn capacity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(capacity[slot(clamp_x(x), clamp_y(y), clamp_z(z))]);
}

fn conductivity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(conductivity[slot(clamp_x(x), clamp_y(y), clamp_z(z))]);
}

fn speed_x_at(i: i32, j: i32, k: i32) -> Ds {
    let index = u32(i) + (params.dims.x + 1u) * (u32(j) + params.dims.y * u32(k));
    return to_ds(velocity_x[index]);
}

fn speed_y_at(i: i32, j: i32, k: i32) -> Ds {
    let index = u32(i) + params.dims.x * (u32(j) + (params.dims.y + 1u) * u32(k));
    return to_ds(velocity_y[index]);
}

fn speed_z_at(i: i32, j: i32, k: i32) -> Ds {
    let index = u32(i) + params.dims.x * (u32(j) + params.dims.y * u32(k));
    return to_ds(velocity_z[index]);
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

fn step_dt() -> Ds {
    return Ds(params.dt.x, params.dt.y);
}

fn non_negative(speed: Ds) -> bool {
    return speed.hi + speed.lo >= 0.0;
}

fn ds_abs(a: Ds) -> Ds {
    if (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) {
        return ds_neg(a);
    }
    return a;
}

// `a < b` for non-negative operands, comparing the high parts first.
fn ds_less(a: Ds, b: Ds) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo < b.lo;
}

// Monotone (minmod) slope limiter, mirroring `limited_upwind_face` in
// `physis-discir::flux`. Returns zero on a local extremum, otherwise the
// smaller-magnitude one-sided difference.
fn minmod(upwind_difference: Ds, downwind_difference: Ds) -> Ds {
    let product = ds_mul(upwind_difference, downwind_difference);
    let non_positive = product.hi < 0.0 || (product.hi == 0.0 && product.lo <= 0.0);
    if (non_positive) {
        return Ds(0.0, 0.0);
    }
    if (ds_less(ds_abs(upwind_difference), ds_abs(downwind_difference))) {
        return upwind_difference;
    }
    return downwind_difference;
}

// TVD-limited second-order upwind face value: `upstream + 0.5 *
// minmod(upstream - far, downstream - upstream)`.
fn limited_upwind_face(upstream: Ds, far: Ds, downstream: Ds, one: f32) -> Ds {
    let slope = minmod(
        ds_sub(upstream, far, one),
        ds_sub(downstream, upstream, one),
    );
    return ds_add(upstream, ds_mul_f32(slope, 0.5), one);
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

fn harmonic(a: Ds, b: Ds, one: f32) -> Ds {
    let sum = ds_add(a, b, one);
    if (sum.hi + sum.lo <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let numerator = ds_mul_f32(ds_mul(a, b), 2.0);
    return ds_div(numerator, sum, one);
}

fn face_x(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_x_at(i, j, k);
    let upstream = non_negative(speed);
    let near_i = select(i, i - 1, upstream);
    var phi = state_at(near_i, j, k, one);
    if (params.dims.w == 1u) {
        let far_i = select(i + 1, i - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(far_i, j, k, one), 0.5), one);
    } else if (params.dims.w == 2u) {
        let far_i = select(i + 1, i - 2, upstream);
        let down_i = select(i - 1, i, upstream);
        phi = limited_upwind_face(
            state_at(near_i, j, k, one),
            state_at(far_i, j, k, one),
            state_at(down_i, j, k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(near_i, j, k));
    let gradient = ds_mul(
        ds_sub(state_at(i, j, k, one), state_at(i - 1, j, k, one), one),
        inv_dx(),
    );
    let face_k = harmonic(conductivity_at(i - 1, j, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn face_y(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_y_at(i, j, k);
    let upstream = non_negative(speed);
    let near_j = select(j, j - 1, upstream);
    var phi = state_at(i, near_j, k, one);
    if (params.dims.w == 1u) {
        let far_j = select(j + 1, j - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(i, far_j, k, one), 0.5), one);
    } else if (params.dims.w == 2u) {
        let far_j = select(j + 1, j - 2, upstream);
        let down_j = select(j - 1, j, upstream);
        phi = limited_upwind_face(
            state_at(i, near_j, k, one),
            state_at(i, far_j, k, one),
            state_at(i, down_j, k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, near_j, k));
    let gradient = ds_mul(
        ds_sub(state_at(i, j, k, one), state_at(i, j - 1, k, one), one),
        inv_dy(),
    );
    let face_k = harmonic(conductivity_at(i, j - 1, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn face_z(i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_z_at(i, j, k);
    let upstream = non_negative(speed);
    let near_k = select(k, k - 1, upstream);
    var phi = state_at(i, j, near_k, one);
    if (params.dims.w == 1u) {
        let far_k = select(k + 1, k - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(i, j, far_k, one), 0.5), one);
    } else if (params.dims.w == 2u) {
        let far_k = select(k + 1, k - 2, upstream);
        let down_k = select(k - 1, k, upstream);
        phi = limited_upwind_face(
            state_at(i, j, near_k, one),
            state_at(i, j, far_k, one),
            state_at(i, j, down_k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, j, near_k));
    let gradient = ds_mul(
        ds_sub(state_at(i, j, k, one), state_at(i, j, k - 1, one), one),
        inv_dz(),
    );
    let face_k = harmonic(conductivity_at(i, j, k - 1), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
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