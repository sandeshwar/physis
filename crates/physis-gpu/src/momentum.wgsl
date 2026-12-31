// Momentum prediction on the staggered MAC velocity: TVD-limited
// second-order-upwind advection, explicit viscosity, Boussinesq buoyancy and
// Brinkman penalization, mirroring `IncompressibleFlow::predict_velocity` in
// `physis-discir/src/flow`.
//
// Everything is double-single. The passes are:
//
//   1. `cell_velocity`  cell-centred velocity averages `uc`, `vc`;
//   2. `face_flux`      the limiter fluxes of `uc` and `vc` on x/y faces;
//   3. `adv_cell`       `-div(u phi)` back at cell centres;
//   4. `predict`        face-interpolated advection + Laplacian + body force +
//                       buoyancy, giving the unpenalized predictor `u*`, `v*`;
//   5. `penalize`       Brinkman relaxation on masked faces plus the drag and
//                       torque reduction;
//   6. `penalty_finalize` sums the per-workgroup partials;
//   7. `enforce`        wall/inflow/outflow/periodic face conditions.
//
// Boundary handling follows `momentum::u_at`/`v_at` for the staggered faces
// (mirrored no-slip ghosts, radial inflow profiles, periodic wraps) and
// `momentum::cell_sample` for cell-centred fields. All comparisons are decided
// on the double-single high parts; the TVD limiter uses the same minmod rule
// as the coupled thermal kernel.

struct MomentumParams {
    // (nx, ny, groups, unused)
    dims: vec4<u32>,
    // (left, right, bottom, top) boundary codes
    bounds: vec4<u32>,
    // (inflow_profile, has_buoyancy, has_body, has_brinkman)
    flags: vec4<u32>,
    // (brinkman_passes, unused, unused, unused)
    flags2: vec4<u32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    x0: vec2<f32>,
    y0: vec2<f32>,
    dt: vec2<f32>,
    nu: vec2<f32>,
    body_force_x: vec2<f32>,
    body_force_y: vec2<f32>,
    gravity_x: vec2<f32>,
    gravity_y: vec2<f32>,
    beta: vec2<f32>,
    t_ref: vec2<f32>,
    penalty_time: vec2<f32>,
    solid_velocity_x: vec2<f32>,
    solid_velocity_y: vec2<f32>,
    solid_angular_velocity: vec2<f32>,
    solid_pivot_x: vec2<f32>,
    solid_pivot_y: vec2<f32>,
    density: vec2<f32>,
    lid_velocity: vec2<f32>,
    inflow_velocity: vec2<f32>,
    volume: vec2<f32>,
    decay: vec2<f32>,
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dx2: vec2<f32>,
    inv_dy2: vec2<f32>,
    inv_extent_x: vec2<f32>,
    inv_extent_y: vec2<f32>,
    one: f32,
    pad: f32,
};

@group(0) @binding(0)
var<uniform> params: MomentumParams;

// Staggered velocity inputs, flat: `u[j * (nx + 1) + i]` and
// `v[j * nx + i]`.
@group(0) @binding(1)
var<storage, read> u_in: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read> v_in: array<vec2<f32>>;

// Cell-centred temperature and immersed-body mask.
@group(0) @binding(3)
var<storage, read> temperature: array<vec2<f32>>;
@group(0) @binding(4)
var<storage, read> body: array<u32>;

// Cell-centred velocity averages.
@group(0) @binding(5)
var<storage, read_write> uc: array<vec2<f32>>;
@group(0) @binding(6)
var<storage, read_write> vc: array<vec2<f32>>;

// Limiter fluxes for the u and v advected fields.
@group(0) @binding(7)
var<storage, read_write> flux_u_x: array<vec2<f32>>;
@group(0) @binding(8)
var<storage, read_write> flux_u_y: array<vec2<f32>>;
@group(0) @binding(9)
var<storage, read_write> flux_v_x: array<vec2<f32>>;
@group(0) @binding(10)
var<storage, read_write> flux_v_y: array<vec2<f32>>;

// Cell-centred advective tendencies.
@group(0) @binding(11)
var<storage, read_write> adv_cell_u: array<vec2<f32>>;
@group(0) @binding(12)
var<storage, read_write> adv_cell_v: array<vec2<f32>>;

// Predicted face velocity.
@group(0) @binding(13)
var<storage, read_write> u_pred: array<vec2<f32>>;
@group(0) @binding(14)
var<storage, read_write> v_pred: array<vec2<f32>>;

// Per-workgroup drag/torque partials, stored in three groups of `groups`.
@group(0) @binding(15)
var<storage, read_write> partials: array<vec2<f32>>;
// Three double-single diagnostics: drag_x, drag_y, torque.
@group(0) @binding(16)
var<storage, read_write> diag: array<vec2<f32>>;

const WG: u32 = 64u;
const BC_NOSLIP: u32 = 0u;
const BC_PERIODIC: u32 = 1u;
const BC_INFLOW: u32 = 2u;
const BC_OUTFLOW: u32 = 3u;

fn to_vec(value: Ds) -> vec2<f32> {
    return vec2<f32>(value.hi, value.lo);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn dims_nx() -> i32 {
    return i32(params.dims.x);
}

fn dims_ny() -> i32 {
    return i32(params.dims.y);
}

fn u_slot(i: i32, j: i32) -> u32 {
    return u32(j) * (params.dims.x + 1u) + u32(i);
}

fn v_slot(i: i32, j: i32) -> u32 {
    return u32(j) * params.dims.x + u32(i);
}

fn cell_slot(i: i32, j: i32) -> u32 {
    return u32(j) * params.dims.x + u32(i);
}

fn raw_u(i: i32, j: i32) -> Ds {
    return to_ds(u_in[u_slot(i, j)]);
}

fn raw_v(i: i32, j: i32) -> Ds {
    return to_ds(v_in[v_slot(i, j)]);
}

fn wrap_index(i: i32, n: i32) -> i32 {
    return ((i % n) + n) % n;
}

fn ds_ge_zero(a: Ds) -> bool {
    return a.hi > 0.0 || (a.hi == 0.0 && a.lo >= 0.0);
}

fn ds_abs(a: Ds) -> Ds {
    if (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) {
        return ds_neg(a);
    }
    return a;
}

fn ds_less(a: Ds, b: Ds) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo < b.lo;
}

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

fn limited_upwind_face(upstream: Ds, far: Ds, downstream: Ds) -> Ds {
    let slope = minmod(
        ds_sub(upstream, far, params.one),
        ds_sub(downstream, upstream, params.one),
    );
    return ds_add(upstream, ds_mul_f32(slope, 0.5), params.one);
}

fn inflow_speed(s: Ds, inv_extent: Ds) -> Ds {
    let base = to_ds(params.inflow_velocity);
    if (params.flags.x == 0u) {
        return base;
    }
    let normalized = ds_mul(s, inv_extent);
    let one_minus = ds_sub(Ds(1.0, 0.0), normalized, params.one);
    return ds_mul(ds_mul_f32(ds_mul(normalized, one_minus), 6.0), base);
}

fn inflow_u(j: i32) -> Ds {
    let s = ds_mul_f32(to_ds(params.dy), f32(j) + 0.5);
    return inflow_speed(s, to_ds(params.inv_extent_y));
}

fn inflow_v(i: i32) -> Ds {
    let s = ds_mul_f32(to_ds(params.dx), f32(i) + 0.5);
    return inflow_speed(s, to_ds(params.inv_extent_x));
}

fn neg_if(value: Ds, flip: bool) -> Ds {
    if (flip) {
        return ds_neg(value);
    }
    return value;
}

fn lid_mirror(value: Ds, flip: bool, add_lid: bool) -> Ds {
    var out = neg_if(value, flip);
    if (add_lid) {
        out = ds_add(
            ds_mul_f32(to_ds(params.lid_velocity), 2.0),
            out,
            params.one,
        );
    }
    return out;
}

// Enforced `x`-face velocity, applying `momentum::enforce_velocity_bounds`
// to the raw input without writing it back.
fn u_base(i: i32, j: i32) -> Ds {
    let nx = dims_nx();
    if (i == 0) {
        let bc = params.bounds.x;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return inflow_u(j);
        }
        if (bc == BC_OUTFLOW) {
            return raw_u(1, j);
        }
        return raw_u(0, j);
    }
    if (i == nx) {
        let bc = params.bounds.y;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return ds_neg(inflow_u(j));
        }
        if (bc == BC_OUTFLOW) {
            return raw_u(nx - 1, j);
        }
        if (params.bounds.x == BC_PERIODIC) {
            return raw_u(0, j);
        }
        return raw_u(nx, j);
    }
    return raw_u(i, j);
}

fn v_base(i: i32, j: i32) -> Ds {
    let ny = dims_ny();
    if (j == 0) {
        let bc = params.bounds.z;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return inflow_v(i);
        }
        if (bc == BC_OUTFLOW) {
            return raw_v(i, 1);
        }
        return raw_v(i, 0);
    }
    if (j == ny) {
        let bc = params.bounds.w;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return ds_neg(inflow_v(i));
        }
        if (bc == BC_OUTFLOW) {
            return raw_v(i, ny - 1);
        }
        if (params.bounds.z == BC_PERIODIC) {
            return raw_v(i, 0);
        }
        return raw_v(i, ny);
    }
    return raw_v(i, j);
}

// `momentum::u_at`: velocity at `x` face `(i, j)` with wall mirrors, inflow
// profiles and periodic wraps resolved logically.
fn u_at(i: i32, j: i32) -> Ds {
    let nx = dims_nx();
    let ny = dims_ny();
    var jj = j;
    var flip = false;
    var add_lid = false;
    if (j < 0) {
        let bc = params.bounds.z;
        if (bc == BC_PERIODIC) {
            jj = j + ny;
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            jj = 0;
            flip = true;
        } else {
            jj = 0;
        }
    } else if (j >= ny) {
        let bc = params.bounds.w;
        if (bc == BC_PERIODIC) {
            jj = j - ny;
        } else if (bc == BC_NOSLIP) {
            jj = ny - 1;
            flip = true;
            add_lid = true;
        } else if (bc == BC_INFLOW) {
            jj = ny - 1;
            flip = true;
        } else {
            jj = ny - 1;
        }
    }
    var ii = i;
    if (i < 0) {
        let bc = params.bounds.x;
        if (bc == BC_PERIODIC) {
            ii = wrap_index(i, nx);
        } else if (bc == BC_NOSLIP) {
            return lid_mirror(Ds(0.0, 0.0), flip, add_lid);
        } else if (bc == BC_INFLOW) {
            return lid_mirror(inflow_u(jj), flip, add_lid);
        } else {
            ii = 0;
        }
    } else if (i > nx) {
        let bc = params.bounds.y;
        if (bc == BC_PERIODIC) {
            ii = i % nx;
        } else if (bc == BC_NOSLIP) {
            return lid_mirror(Ds(0.0, 0.0), flip, add_lid);
        } else if (bc == BC_INFLOW) {
            return lid_mirror(ds_neg(inflow_u(jj)), flip, add_lid);
        } else {
            ii = nx;
        }
    } else {
        ii = i;
    }
    return lid_mirror(u_base(ii, jj), flip, add_lid);
}

// `momentum::v_at`: velocity at `y` face `(i, j)`.
fn v_at(i: i32, j: i32) -> Ds {
    let nx = dims_nx();
    let ny = dims_ny();
    var ii = i;
    var flip = false;
    if (i < 0) {
        let bc = params.bounds.x;
        if (bc == BC_PERIODIC) {
            ii = i + nx;
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = 0;
            flip = true;
        } else {
            ii = 0;
        }
    } else if (i >= nx) {
        let bc = params.bounds.y;
        if (bc == BC_PERIODIC) {
            ii = i - nx;
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = nx - 1;
            flip = true;
        } else {
            ii = nx - 1;
        }
    }
    var jj = j;
    if (j < 0) {
        let bc = params.bounds.z;
        if (bc == BC_PERIODIC) {
            jj = wrap_index(j, ny);
        } else if (bc == BC_INFLOW) {
            return neg_if(inflow_v(ii), flip);
        } else {
            return Ds(0.0, 0.0);
        }
    } else if (j > ny) {
        let bc = params.bounds.w;
        if (bc == BC_PERIODIC) {
            jj = j % ny;
        } else if (bc == BC_INFLOW) {
            return neg_if(ds_neg(inflow_v(ii)), flip);
        } else {
            return Ds(0.0, 0.0);
        }
    } else {
        jj = j;
    }
    return neg_if(v_base(ii, jj), flip);
}

// `momentum::cell_sample`: clamp/wrap into the cell indices (Neumann clamps).
fn simple_cell(i: i32, j: i32) -> vec2<i32> {
    let nx = dims_nx();
    let ny = dims_ny();
    var ii = i;
    if (i < 0) {
        ii = select(0, nx - 1, params.bounds.x == BC_PERIODIC);
    } else if (i >= nx) {
        ii = select(nx - 1, 0, params.bounds.y == BC_PERIODIC);
    }
    var jj = j;
    if (j < 0) {
        jj = select(0, ny - 1, params.bounds.z == BC_PERIODIC);
    } else if (j >= ny) {
        jj = select(ny - 1, 0, params.bounds.w == BC_PERIODIC);
    }
    return vec2<i32>(ii, jj);
}

// Ghost-layer resolution of `sample.apply_boundary()` followed by
// `sample.value(i, j)` for cell fields with Neumann/periodic sides. Unlike
// `simple_cell`, periodic indices beyond the one-cell halo wrap exactly.
fn advect_cell(i: i32, j: i32) -> vec2<i32> {
    let nx = dims_nx();
    let ny = dims_ny();
    var ii = i;
    if (i < -1) {
        ii = select(-1, wrap_index(i, nx), params.bounds.x == BC_PERIODIC);
    } else if (i > nx) {
        ii = select(nx, i % nx, params.bounds.y == BC_PERIODIC);
    }
    if (ii == -1) {
        ii = select(0, nx - 1, params.bounds.x == BC_PERIODIC);
    } else if (ii == nx) {
        ii = select(nx - 1, 0, params.bounds.y == BC_PERIODIC);
    }
    var jj = j;
    if (j < -1) {
        jj = select(-1, wrap_index(j, ny), params.bounds.z == BC_PERIODIC);
    } else if (j > ny) {
        jj = select(ny, j % ny, params.bounds.w == BC_PERIODIC);
    }
    if (jj == -1) {
        jj = select(0, ny - 1, params.bounds.z == BC_PERIODIC);
    } else if (jj == ny) {
        jj = select(ny - 1, 0, params.bounds.w == BC_PERIODIC);
    }
    return vec2<i32>(ii, jj);
}

// True when cell `(i, j)` lies behind an inlet side.
fn behind_inlet(i: i32, j: i32) -> bool {
    return (i < 0 && params.bounds.x == BC_INFLOW)
        || (i >= dims_nx() && params.bounds.y == BC_INFLOW)
        || (j < 0 && params.bounds.z == BC_INFLOW)
        || (j >= dims_ny() && params.bounds.w == BC_INFLOW);
}

// Velocity prescribed on the inlet side in front of cell `(i, j)`: the inflow
// profile for the normal component, zero for the tangential one.
fn inlet_u(i: i32, j: i32) -> Ds {
    if (i < 0) {
        return inflow_u(j);
    }
    if (i >= dims_nx()) {
        return ds_neg(inflow_u(j));
    }
    return Ds(0.0, 0.0);
}

fn inlet_v(i: i32, j: i32) -> Ds {
    if (j < 0) {
        return inflow_v(i);
    }
    if (j >= dims_ny()) {
        return ds_neg(inflow_v(i));
    }
    return Ds(0.0, 0.0);
}

// The ghost behind an inlet puts the prescribed velocity on the face.
fn uc_cell(i: i32, j: i32) -> Ds {
    let p = advect_cell(i, j);
    let value = to_ds(uc[cell_slot(p.x, p.y)]);
    if (behind_inlet(i, j)) {
        return ds_sub(ds_mul_f32(inlet_u(i, j), 2.0), value, params.one);
    }
    return value;
}

fn vc_cell(i: i32, j: i32) -> Ds {
    let p = advect_cell(i, j);
    let value = to_ds(vc[cell_slot(p.x, p.y)]);
    if (behind_inlet(i, j)) {
        return ds_sub(ds_mul_f32(inlet_v(i, j), 2.0), value, params.one);
    }
    return value;
}

fn adv_cell_u_at(i: i32, j: i32) -> Ds {
    let p = simple_cell(i, j);
    return to_ds(adv_cell_u[cell_slot(p.x, p.y)]);
}

fn adv_cell_v_at(i: i32, j: i32) -> Ds {
    let p = simple_cell(i, j);
    return to_ds(adv_cell_v[cell_slot(p.x, p.y)]);
}

fn temperature_at(i: i32, j: i32) -> Ds {
    let p = simple_cell(i, j);
    return to_ds(temperature[cell_slot(p.x, p.y)]);
}

fn is_body(i: i32, j: i32) -> bool {
    return body[cell_slot(i, j)] != 0u;
}

fn mask_u(i: i32, j: i32) -> bool {
    let nx = dims_nx();
    let wrap_x = params.bounds.x == BC_PERIODIC && params.bounds.y == BC_PERIODIC;
    let west = select(i > 0 && is_body(i - 1, j), is_body(nx - 1, j), i == 0 && wrap_x);
    let east = select(i < nx && is_body(i, j), is_body(0, j), i == nx && wrap_x);
    return west || east;
}

fn mask_v(i: i32, j: i32) -> bool {
    let ny = dims_ny();
    let wrap_y = params.bounds.z == BC_PERIODIC && params.bounds.w == BC_PERIODIC;
    let south = select(j > 0 && is_body(i, j - 1), is_body(i, ny - 1), j == 0 && wrap_y);
    let north = select(j < ny && is_body(i, j), is_body(i, 0), j == ny && wrap_y);
    return south || north;
}

fn u_len() -> u32 {
    return (params.dims.x + 1u) * params.dims.y;
}

fn v_len() -> u32 {
    return params.dims.x * (params.dims.y + 1u);
}

@compute @workgroup_size(64)
fn cell_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.dims.x * params.dims.y;
    let stride = params.dims.z * WG;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let i = i32(idx % params.dims.x);
        let j = i32(idx / params.dims.x);
        let centred_u = ds_mul_f32(
            ds_add(u_at(i, j), u_at(i + 1, j), params.one),
            0.5,
        );
        let centred_v = ds_mul_f32(
            ds_add(v_at(i, j), v_at(i, j + 1), params.one),
            0.5,
        );
        uc[idx] = to_vec(centred_u);
        vc[idx] = to_vec(centred_v);
        idx = idx + stride;
    }
}

@compute @workgroup_size(64)
fn face_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total = total_u + v_len();
    let stride = params.dims.z * WG;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let j = i32(idx / (params.dims.x + 1u));
            let rate = u_base(i, j);
            var near_i = i;
            var far_i = i;
            var down_i = i;
            if (ds_ge_zero(rate)) {
                near_i = i - 1;
                far_i = i - 2;
                down_i = i;
            } else {
                near_i = i;
                far_i = i + 1;
                down_i = i - 1;
            }
            var face_u = limited_upwind_face(
                uc_cell(near_i, j),
                uc_cell(far_i, j),
                uc_cell(down_i, j),
            );
            var face_v = limited_upwind_face(
                vc_cell(near_i, j),
                vc_cell(far_i, j),
                vc_cell(down_i, j),
            );
            // Flow entering through an inlet carries the prescribed velocity.
            if (behind_inlet(near_i, j)) {
                face_u = inlet_u(near_i, j);
                face_v = inlet_v(near_i, j);
            }
            flux_u_x[idx] = to_vec(ds_mul(rate, face_u));
            flux_v_x[idx] = to_vec(ds_mul(rate, face_v));
        } else {
            let k = idx - total_u;
            let i = i32(k % params.dims.x);
            let j = i32(k / params.dims.x);
            let rate = v_base(i, j);
            var near_j = j;
            var far_j = j;
            var down_j = j;
            if (ds_ge_zero(rate)) {
                near_j = j - 1;
                far_j = j - 2;
                down_j = j;
            } else {
                near_j = j;
                far_j = j + 1;
                down_j = j - 1;
            }
            var face_u = limited_upwind_face(
                uc_cell(i, near_j),
                uc_cell(i, far_j),
                uc_cell(i, down_j),
            );
            var face_v = limited_upwind_face(
                vc_cell(i, near_j),
                vc_cell(i, far_j),
                vc_cell(i, down_j),
            );
            // Flow entering through an inlet carries the prescribed velocity.
            if (behind_inlet(i, near_j)) {
                face_u = inlet_u(i, near_j);
                face_v = inlet_v(i, near_j);
            }
            flux_u_y[k] = to_vec(ds_mul(rate, face_u));
            flux_v_y[k] = to_vec(ds_mul(rate, face_v));
        }
        idx = idx + stride;
    }
}

@compute @workgroup_size(64)
fn adv_cell_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.dims.x * params.dims.y;
    let stride = params.dims.z * WG;
    let inv_dx = to_ds(params.inv_dx);
    let inv_dy = to_ds(params.inv_dy);
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let i = i32(idx % params.dims.x);
        let j = i32(idx / params.dims.x);
        let east = u_slot(i + 1, j);
        let west = u_slot(i, j);
        let north = v_slot(i, j + 1);
        let south = v_slot(i, j);
        let du = ds_add(
            ds_mul(
                ds_sub(to_ds(flux_u_x[east]), to_ds(flux_u_x[west]), params.one),
                inv_dx,
            ),
            ds_mul(
                ds_sub(to_ds(flux_u_y[north]), to_ds(flux_u_y[south]), params.one),
                inv_dy,
            ),
            params.one,
        );
        let dv = ds_add(
            ds_mul(
                ds_sub(to_ds(flux_v_x[east]), to_ds(flux_v_x[west]), params.one),
                inv_dx,
            ),
            ds_mul(
                ds_sub(to_ds(flux_v_y[north]), to_ds(flux_v_y[south]), params.one),
                inv_dy,
            ),
            params.one,
        );
        adv_cell_u[idx] = to_vec(ds_neg(du));
        adv_cell_v[idx] = to_vec(ds_neg(dv));
        idx = idx + stride;
    }
}

fn buoyancy_x(i: i32, j: i32) -> Ds {
    if (params.flags.y == 0u) {
        return Ds(0.0, 0.0);
    }
    if (params.flags.z != 0u) {
        if (mask_u(i, j)) {
            return Ds(0.0, 0.0);
        }
    }
    let t = ds_mul_f32(
        ds_add(temperature_at(i - 1, j), temperature_at(i, j), params.one),
        0.5,
    );
    let deviation = ds_neg(
        ds_mul(to_ds(params.beta), ds_sub(t, to_ds(params.t_ref), params.one)),
    );
    return ds_mul(deviation, to_ds(params.gravity_x));
}

fn buoyancy_y(i: i32, j: i32) -> Ds {
    if (params.flags.y == 0u) {
        return Ds(0.0, 0.0);
    }
    if (params.flags.z != 0u) {
        if (mask_v(i, j)) {
            return Ds(0.0, 0.0);
        }
    }
    let t = ds_mul_f32(
        ds_add(temperature_at(i, j - 1), temperature_at(i, j), params.one),
        0.5,
    );
    let deviation = ds_neg(
        ds_mul(to_ds(params.beta), ds_sub(t, to_ds(params.t_ref), params.one)),
    );
    return ds_mul(deviation, to_ds(params.gravity_y));
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total = total_u + v_len();
    let stride = params.dims.z * WG;
    let inv_dx2 = to_ds(params.inv_dx2);
    let inv_dy2 = to_ds(params.inv_dy2);
    let nu = to_ds(params.nu);
    let dt = to_ds(params.dt);
    let wrap_x = params.bounds.x == BC_PERIODIC && params.bounds.y == BC_PERIODIC;
    let wrap_y = params.bounds.z == BC_PERIODIC && params.bounds.w == BC_PERIODIC;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let j = i32(idx / (params.dims.x + 1u));
            var value = u_base(i, j);
            let evolves = wrap_x || (i >= 1 && i <= dims_nx() - 1);
            if (evolves) {
                let adv = ds_mul_f32(
                    ds_add(adv_cell_u_at(i - 1, j), adv_cell_u_at(i, j), params.one),
                    0.5,
                );
                let centre = u_at(i, j);
                let lap_x = ds_mul(
                    ds_add(
                        ds_sub(u_at(i + 1, j), ds_mul_f32(centre, 2.0), params.one),
                        u_at(i - 1, j),
                        params.one,
                    ),
                    inv_dx2,
                );
                let lap_y = ds_mul(
                    ds_add(
                        ds_sub(u_at(i, j + 1), ds_mul_f32(centre, 2.0), params.one),
                        u_at(i, j - 1),
                        params.one,
                    ),
                    inv_dy2,
                );
                let acc = ds_add(
                    ds_add(adv, ds_mul(nu, ds_add(lap_x, lap_y, params.one)), params.one),
                    ds_add(
                        to_ds(params.body_force_x),
                        buoyancy_x(i, j),
                        params.one,
                    ),
                    params.one,
                );
                value = ds_add(value, ds_mul(dt, acc), params.one);
            }
            u_pred[idx] = to_vec(value);
        } else {
            let k = idx - total_u;
            let i = i32(k % params.dims.x);
            let j = i32(k / params.dims.x);
            var value = v_base(i, j);
            let evolves = wrap_y || (j >= 1 && j <= dims_ny() - 1);
            if (evolves) {
                let adv = ds_mul_f32(
                    ds_add(adv_cell_v_at(i, j - 1), adv_cell_v_at(i, j), params.one),
                    0.5,
                );
                let centre = v_at(i, j);
                let lap_x = ds_mul(
                    ds_add(
                        ds_sub(v_at(i + 1, j), ds_mul_f32(centre, 2.0), params.one),
                        v_at(i - 1, j),
                        params.one,
                    ),
                    inv_dx2,
                );
                let lap_y = ds_mul(
                    ds_add(
                        ds_sub(v_at(i, j + 1), ds_mul_f32(centre, 2.0), params.one),
                        v_at(i, j - 1),
                        params.one,
                    ),
                    inv_dy2,
                );
                let acc = ds_add(
                    ds_add(adv, ds_mul(nu, ds_add(lap_x, lap_y, params.one)), params.one),
                    ds_add(
                        to_ds(params.body_force_y),
                        buoyancy_y(i, j),
                        params.one,
                    ),
                    params.one,
                );
                value = ds_add(value, ds_mul(dt, acc), params.one);
            }
            v_pred[k] = to_vec(value);
        }
        idx = idx + stride;
    }
}

var<workgroup> reduction: array<vec2<f32>, 192>;

@compute @workgroup_size(64)
fn penalize(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total_u = u_len();
    let total = total_u + v_len();
    let stride = params.dims.z * WG;
    let rho = to_ds(params.density);
    let volume = to_ds(params.volume);
    let decay = to_ds(params.decay);
    let passes = params.flags2.x;
    var drag_x = Ds(0.0, 0.0);
    var drag_y = Ds(0.0, 0.0);
    var torque = Ds(0.0, 0.0);
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let j = i32(idx / (params.dims.x + 1u));
            if (mask_u(i, j)) {
                let old = to_ds(u_pred[idx]);
                let x = ds_add(
                    to_ds(params.x0),
                    ds_mul_f32(to_ds(params.dx), f32(i)),
                    params.one,
                );
                let y = ds_add(
                    to_ds(params.y0),
                    ds_mul_f32(to_ds(params.dy), f32(j) + 0.5),
                    params.one,
                );
                let solid = ds_sub(
                    to_ds(params.solid_velocity_x),
                    ds_mul(
                        to_ds(params.solid_angular_velocity),
                        ds_sub(y, to_ds(params.solid_pivot_y), params.one),
                    ),
                    params.one,
                );
                var value = old;
                for (var iteration = 0u; iteration < passes; iteration = iteration + 1u) {
                    value = ds_add(
                        solid,
                        ds_mul(ds_sub(value, solid, params.one), decay),
                        params.one,
                    );
                }
                u_pred[idx] = to_vec(value);
                let delta = ds_sub(value, old, params.one);
                var weight = Ds(1.0, 0.0);
                if (i == 0 || i == dims_nx()) {
                    weight = Ds(0.5, 0.0);
                }
                let scale = ds_mul(ds_mul(weight, volume), rho);
                drag_x = ds_add(drag_x, ds_mul(scale, delta), params.one);
                let lever = ds_neg(ds_sub(y, to_ds(params.solid_pivot_y), params.one));
                torque = ds_add(torque, ds_mul(scale, ds_mul(lever, delta)), params.one);
            }
        } else {
            let k = idx - total_u;
            let i = i32(k % params.dims.x);
            let j = i32(k / params.dims.x);
            if (mask_v(i, j)) {
                let old = to_ds(v_pred[k]);
                let x = ds_add(
                    to_ds(params.x0),
                    ds_mul_f32(to_ds(params.dx), f32(i) + 0.5),
                    params.one,
                );
                let y = ds_add(
                    to_ds(params.y0),
                    ds_mul_f32(to_ds(params.dy), f32(j)),
                    params.one,
                );
                let solid = ds_add(
                    to_ds(params.solid_velocity_y),
                    ds_mul(
                        to_ds(params.solid_angular_velocity),
                        ds_sub(x, to_ds(params.solid_pivot_x), params.one),
                    ),
                    params.one,
                );
                var value = old;
                for (var iteration = 0u; iteration < passes; iteration = iteration + 1u) {
                    value = ds_add(
                        solid,
                        ds_mul(ds_sub(value, solid, params.one), decay),
                        params.one,
                    );
                }
                v_pred[k] = to_vec(value);
                let delta = ds_sub(value, old, params.one);
                var weight = Ds(1.0, 0.0);
                if (j == 0 || j == dims_ny()) {
                    weight = Ds(0.5, 0.0);
                }
                let scale = ds_mul(ds_mul(weight, volume), rho);
                drag_y = ds_add(drag_y, ds_mul(scale, delta), params.one);
                let lever = ds_sub(x, to_ds(params.solid_pivot_x), params.one);
                torque = ds_add(torque, ds_mul(scale, ds_mul(lever, delta)), params.one);
            }
        }
        idx = idx + stride;
    }
    let lane = lid.x;
    reduction[lane] = to_vec(drag_x);
    reduction[WG + lane] = to_vec(drag_y);
    reduction[2u * WG + lane] = to_vec(torque);
    workgroupBarrier();
    var offset = 32u;
    loop {
        if (offset == 0u) {
            break;
        }
        if (lane < offset) {
            for (var k = 0u; k < 3u; k = k + 1u) {
                let a = to_ds(reduction[k * WG + lane]);
                let b = to_ds(reduction[k * WG + lane + offset]);
                reduction[k * WG + lane] = to_vec(ds_add(a, b, params.one));
            }
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }
    if (lane == 0u) {
        let group = gid.x / WG;
        let groups = params.dims.z;
        partials[group] = reduction[0];
        partials[groups + group] = reduction[WG];
        partials[2u * groups + group] = reduction[2u * WG];
    }
}

@compute @workgroup_size(1)
fn penalty_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let groups = params.dims.z;
    var drag_x = Ds(0.0, 0.0);
    var drag_y = Ds(0.0, 0.0);
    var torque = Ds(0.0, 0.0);
    for (var k = 0u; k < groups; k = k + 1u) {
        drag_x = ds_add(drag_x, to_ds(partials[k]), params.one);
        drag_y = ds_add(drag_y, to_ds(partials[groups + k]), params.one);
        torque = ds_add(torque, to_ds(partials[2u * groups + k]), params.one);
    }
    diag[0] = to_vec(drag_x);
    diag[1] = to_vec(drag_y);
    diag[2] = to_vec(torque);
}

@compute @workgroup_size(64)
fn enforce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total = total_u + v_len();
    let stride = params.dims.z * WG;
    let nx = dims_nx();
    let ny = dims_ny();
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let j = i32(idx / (params.dims.x + 1u));
            if (i == 0) {
                let bc = params.bounds.x;
                if (bc == BC_NOSLIP) {
                    u_pred[idx] = to_vec(Ds(0.0, 0.0));
                } else if (bc == BC_INFLOW) {
                    u_pred[idx] = to_vec(inflow_u(j));
                } else if (bc == BC_OUTFLOW) {
                    u_pred[idx] = u_pred[u_slot(1, j)];
                }
            } else if (i == nx) {
                let bc = params.bounds.y;
                if (bc == BC_NOSLIP) {
                    u_pred[idx] = to_vec(Ds(0.0, 0.0));
                } else if (bc == BC_INFLOW) {
                    u_pred[idx] = to_vec(ds_neg(inflow_u(j)));
                } else if (bc == BC_OUTFLOW) {
                    u_pred[idx] = u_pred[u_slot(nx - 1, j)];
                } else if (params.bounds.x == BC_PERIODIC) {
                    u_pred[idx] = u_pred[u_slot(0, j)];
                }
            }
        } else {
            let k = idx - total_u;
            let i = i32(k % params.dims.x);
            let j = i32(k / params.dims.x);
            if (j == 0) {
                let bc = params.bounds.z;
                if (bc == BC_NOSLIP) {
                    v_pred[k] = to_vec(Ds(0.0, 0.0));
                } else if (bc == BC_INFLOW) {
                    v_pred[k] = to_vec(inflow_v(i));
                } else if (bc == BC_OUTFLOW) {
                    v_pred[k] = v_pred[v_slot(i, 1)];
                }
            } else if (j == ny) {
                let bc = params.bounds.w;
                if (bc == BC_NOSLIP) {
                    v_pred[k] = to_vec(Ds(0.0, 0.0));
                } else if (bc == BC_INFLOW) {
                    v_pred[k] = to_vec(ds_neg(inflow_v(i)));
                } else if (bc == BC_OUTFLOW) {
                    v_pred[k] = v_pred[v_slot(i, ny - 1)];
                } else if (params.bounds.z == BC_PERIODIC) {
                    v_pred[k] = v_pred[v_slot(i, 0)];
                }
            }
        }
        idx = idx + stride;
    }
}
