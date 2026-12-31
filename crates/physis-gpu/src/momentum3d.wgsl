// Three-dimensional momentum prediction on the staggered MAC velocity:
// TVD-limited second-order-upwind advection, explicit viscosity, Boussinesq
// buoyancy and Brinkman penalization, mirroring
// `IncompressibleFlow3D::predict_velocity` in `physis-discir/src/flow3d`.
//
// Everything is double-single. The passes are:
//
//   1. `cell_velocity`   cell-centred velocity averages `uc`, `vc`, `wc`;
//   2. `face_flux`       the limiter fluxes of `uc`, `vc`, `wc` on the three
//                        face families, stored component-major;
//   3. `adv_cell`        `-div(u phi)` back at cell centres;
//   4. `predict`         face-interpolated advection + Laplacian + body force +
//                        buoyancy, giving the unpenalized predictor;
//   5. `penalize`        Brinkman relaxation on masked faces plus the drag and
//                        torque reduction;
//   6. `penalty_finalize` sums the per-workgroup partials;
//   7. `enforce`         wall/inflow/periodic face conditions.
//
// Boundary handling follows `momentum3d::u_at`/`v_at`/`w_at` for the staggered
// faces and `momentum3d::cell_bounds` for cell-centred fields.

struct Momentum3DParams {
    // (nx, ny, nz, groups)
    dims: vec4<u32>,
    // (left, right, bottom, top) boundary codes
    bounds_a: vec4<u32>,
    // (back, front, advection scheme, has_buoyancy)
    bounds_b: vec4<u32>,
    // (has_body, has_brinkman, brinkman_passes, unused)
    flags: vec4<u32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    dz: vec2<f32>,
    x0: vec2<f32>,
    y0: vec2<f32>,
    z0: vec2<f32>,
    dt: vec2<f32>,
    nu: vec2<f32>,
    body_force_x: vec2<f32>,
    body_force_y: vec2<f32>,
    body_force_z: vec2<f32>,
    gravity_x: vec2<f32>,
    gravity_y: vec2<f32>,
    gravity_z: vec2<f32>,
    beta: vec2<f32>,
    t_ref: vec2<f32>,
    penalty_time: vec2<f32>,
    solid_velocity_x: vec2<f32>,
    solid_velocity_y: vec2<f32>,
    solid_velocity_z: vec2<f32>,
    solid_angular_velocity_x: vec2<f32>,
    solid_angular_velocity_y: vec2<f32>,
    solid_angular_velocity_z: vec2<f32>,
    solid_pivot_x: vec2<f32>,
    solid_pivot_y: vec2<f32>,
    solid_pivot_z: vec2<f32>,
    density: vec2<f32>,
    lid_velocity_x: vec2<f32>,
    lid_velocity_y: vec2<f32>,
    lid_velocity_z: vec2<f32>,
    inflow_velocity: vec2<f32>,
    volume: vec2<f32>,
    decay: vec2<f32>,
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    inv_dx2: vec2<f32>,
    inv_dy2: vec2<f32>,
    inv_dz2: vec2<f32>,
    one: f32,
    pad: f32,
};

@group(0) @binding(0)
var<uniform> params: Momentum3DParams;

// Staggered velocity inputs.
@group(0) @binding(1)
var<storage, read> u_in: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read> v_in: array<vec2<f32>>;
@group(0) @binding(3)
var<storage, read> w_in: array<vec2<f32>>;

// Cell-centred temperature and immersed-body mask.
@group(0) @binding(4)
var<storage, read> temperature: array<vec2<f32>>;
@group(0) @binding(5)
var<storage, read> body: array<u32>;

// Cell-centred velocity averages.
@group(0) @binding(6)
var<storage, read_write> uc: array<vec2<f32>>;
@group(0) @binding(7)
var<storage, read_write> vc: array<vec2<f32>>;
@group(0) @binding(8)
var<storage, read_write> wc: array<vec2<f32>>;

// Limiter fluxes, component-major: [u field, v field, w field].
@group(0) @binding(9)
var<storage, read_write> flux_x: array<vec2<f32>>;
@group(0) @binding(10)
var<storage, read_write> flux_y: array<vec2<f32>>;
@group(0) @binding(11)
var<storage, read_write> flux_z: array<vec2<f32>>;

// Cell-centred advective tendencies.
@group(0) @binding(12)
var<storage, read_write> adv_u: array<vec2<f32>>;
@group(0) @binding(13)
var<storage, read_write> adv_v: array<vec2<f32>>;
@group(0) @binding(14)
var<storage, read_write> adv_w: array<vec2<f32>>;

// Predicted face velocity.
@group(0) @binding(15)
var<storage, read_write> u_pred: array<vec2<f32>>;
@group(0) @binding(16)
var<storage, read_write> v_pred: array<vec2<f32>>;
@group(0) @binding(17)
var<storage, read_write> w_pred: array<vec2<f32>>;

// Per-workgroup drag/torque partials, six channels.
@group(0) @binding(18)
var<storage, read_write> partials: array<vec2<f32>>;
// Six double-single diagnostics: drag xyz and torque xyz.
@group(0) @binding(19)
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

fn dims_nz() -> i32 {
    return i32(params.dims.z);
}

fn u_len() -> u32 {
    return (params.dims.x + 1u) * params.dims.y * params.dims.z;
}

fn v_len() -> u32 {
    return params.dims.x * (params.dims.y + 1u) * params.dims.z;
}

fn w_len() -> u32 {
    return params.dims.x * params.dims.y * (params.dims.z + 1u);
}

fn u_slot(i: i32, j: i32, k: i32) -> u32 {
    return u32(i) + (params.dims.x + 1u) * (u32(j) + params.dims.y * u32(k));
}

fn v_slot(i: i32, j: i32, k: i32) -> u32 {
    return u32(i) + params.dims.x * (u32(j) + (params.dims.y + 1u) * u32(k));
}

fn w_slot(i: i32, j: i32, k: i32) -> u32 {
    return u32(i) + params.dims.x * (u32(j) + params.dims.y * u32(k));
}

fn cell_slot(i: i32, j: i32, k: i32) -> u32 {
    return u32(i) + params.dims.x * (u32(j) + params.dims.y * u32(k));
}

fn raw_u(i: i32, j: i32, k: i32) -> Ds {
    return to_ds(u_in[u_slot(i, j, k)]);
}

fn raw_v(i: i32, j: i32, k: i32) -> Ds {
    return to_ds(v_in[v_slot(i, j, k)]);
}

fn raw_w(i: i32, j: i32, k: i32) -> Ds {
    return to_ds(w_in[w_slot(i, j, k)]);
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

fn face_value(upstream: Ds, far: Ds, downstream: Ds) -> Ds {
    let scheme = params.bounds_b.z;
    if (scheme == 0u) {
        return upstream;
    }
    if (scheme == 1u) {
        return ds_sub(
            ds_mul_f32(upstream, 1.5),
            ds_mul_f32(far, 0.5),
            params.one,
        );
    }
    return limited_upwind_face(upstream, far, downstream);
}

fn advect_axis(i: i32, n: i32, low: u32, high: u32) -> i32 {
    let low_periodic = low == BC_PERIODIC;
    let high_periodic = high == BC_PERIODIC;
    var ii = i;
    if (i < -1) {
        ii = select(-1, wrap_index(i, n), low_periodic);
    } else if (i > n) {
        ii = select(n, i % n, high_periodic);
    }
    if (ii == -1) {
        ii = select(0, n - 1, low_periodic);
    } else if (ii == n) {
        ii = select(n - 1, 0, high_periodic);
    }
    return ii;
}

fn advect_cell(i: i32, j: i32, k: i32) -> vec3<i32> {
    let nx = dims_nx();
    let ny = dims_ny();
    let nz = dims_nz();
    let ii = advect_axis(i, nx, params.bounds_a.x, params.bounds_a.y);
    let jj = advect_axis(j, ny, params.bounds_a.z, params.bounds_a.w);
    let kk = advect_axis(k, nz, params.bounds_b.x, params.bounds_b.y);
    return vec3<i32>(ii, jj, kk);
}

// True when cell `(i, j, k)` lies behind an inlet side.
fn behind_inlet(i: i32, j: i32, k: i32) -> bool {
    return (i < 0 && params.bounds_a.x == BC_INFLOW)
        || (i >= dims_nx() && params.bounds_a.y == BC_INFLOW)
        || (j < 0 && params.bounds_a.z == BC_INFLOW)
        || (j >= dims_ny() && params.bounds_a.w == BC_INFLOW)
        || (k < 0 && params.bounds_b.x == BC_INFLOW)
        || (k >= dims_nz() && params.bounds_b.y == BC_INFLOW);
}

// Velocity prescribed on the inlet side in front of a cell, for the component
// whose axis has index `n` of `count`: the inflow speed for the normal
// component, zero for the tangential ones.
fn inlet_velocity(n: i32, count: i32) -> Ds {
    if (n < 0) {
        return to_ds(params.inflow_velocity);
    }
    if (n >= count) {
        return ds_neg(to_ds(params.inflow_velocity));
    }
    return Ds(0.0, 0.0);
}

// The ghost behind an inlet puts the prescribed velocity on the face.
fn uc_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    let value = to_ds(uc[cell_slot(p.x, p.y, p.z)]);
    if (behind_inlet(i, j, k)) {
        return ds_sub(ds_mul_f32(inlet_velocity(i, dims_nx()), 2.0), value, params.one);
    }
    return value;
}

fn vc_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    let value = to_ds(vc[cell_slot(p.x, p.y, p.z)]);
    if (behind_inlet(i, j, k)) {
        return ds_sub(ds_mul_f32(inlet_velocity(j, dims_ny()), 2.0), value, params.one);
    }
    return value;
}

fn wc_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    let value = to_ds(wc[cell_slot(p.x, p.y, p.z)]);
    if (behind_inlet(i, j, k)) {
        return ds_sub(ds_mul_f32(inlet_velocity(k, dims_nz()), 2.0), value, params.one);
    }
    return value;
}

fn adv_u_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    return to_ds(adv_u[cell_slot(p.x, p.y, p.z)]);
}

fn adv_v_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    return to_ds(adv_v[cell_slot(p.x, p.y, p.z)]);
}

fn adv_w_cell(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    return to_ds(adv_w[cell_slot(p.x, p.y, p.z)]);
}

fn temperature_at(i: i32, j: i32, k: i32) -> Ds {
    let p = advect_cell(i, j, k);
    return to_ds(temperature[cell_slot(p.x, p.y, p.z)]);
}

fn is_body(i: i32, j: i32, k: i32) -> bool {
    return body[cell_slot(i, j, k)] != 0u;
}

fn mask_u(i: i32, j: i32, k: i32) -> bool {
    let nx = dims_nx();
    let wrap_x = params.bounds_a.x == BC_PERIODIC && params.bounds_a.y == BC_PERIODIC;
    let west = select(i > 0 && is_body(i - 1, j, k), is_body(nx - 1, j, k), i == 0 && wrap_x);
    let east = select(i < nx && is_body(i, j, k), is_body(0, j, k), i == nx && wrap_x);
    return west || east;
}

fn mask_v(i: i32, j: i32, k: i32) -> bool {
    let ny = dims_ny();
    let wrap_y = params.bounds_a.z == BC_PERIODIC && params.bounds_a.w == BC_PERIODIC;
    let south = select(j > 0 && is_body(i, j - 1, k), is_body(i, ny - 1, k), j == 0 && wrap_y);
    let north = select(j < ny && is_body(i, j, k), is_body(i, 0, k), j == ny && wrap_y);
    return south || north;
}

fn mask_w(i: i32, j: i32, k: i32) -> bool {
    let nz = dims_nz();
    let wrap_z = params.bounds_b.x == BC_PERIODIC && params.bounds_b.y == BC_PERIODIC;
    let back = select(k > 0 && is_body(i, j, k - 1), is_body(i, j, nz - 1), k == 0 && wrap_z);
    let front = select(k < nz && is_body(i, j, k), is_body(i, j, 0), k == nz && wrap_z);
    return back || front;
}

// Enforced `x` face velocity, applying `enforce_velocity_bounds` to the raw
// input without writing it back.
fn u_base(i: i32, j: i32, k: i32) -> Ds {
    let nx = dims_nx();
    if (i == 0) {
        let bc = params.bounds_a.x;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return to_ds(params.inflow_velocity);
        }
        if (bc == BC_OUTFLOW) {
            return raw_u(1, j, k);
        }
        return raw_u(0, j, k);
    }
    if (i == nx) {
        let bc = params.bounds_a.y;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return ds_neg(to_ds(params.inflow_velocity));
        }
        if (bc == BC_OUTFLOW) {
            return raw_u(nx - 1, j, k);
        }
        if (params.bounds_a.x == BC_PERIODIC) {
            return raw_u(0, j, k);
        }
        return raw_u(nx, j, k);
    }
    return raw_u(i, j, k);
}

fn v_base(i: i32, j: i32, k: i32) -> Ds {
    let ny = dims_ny();
    if (j == 0) {
        let bc = params.bounds_a.z;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return to_ds(params.inflow_velocity);
        }
        if (bc == BC_OUTFLOW) {
            return raw_v(i, 1, k);
        }
        return raw_v(i, 0, k);
    }
    if (j == ny) {
        let bc = params.bounds_a.w;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return ds_neg(to_ds(params.inflow_velocity));
        }
        if (bc == BC_OUTFLOW) {
            return raw_v(i, ny - 1, k);
        }
        if (params.bounds_a.z == BC_PERIODIC) {
            return raw_v(i, 0, k);
        }
        return raw_v(i, ny, k);
    }
    return raw_v(i, j, k);
}

fn w_base(i: i32, j: i32, k: i32) -> Ds {
    let nz = dims_nz();
    if (k == 0) {
        let bc = params.bounds_b.x;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return to_ds(params.inflow_velocity);
        }
        if (bc == BC_OUTFLOW) {
            return raw_w(i, j, 1);
        }
        return raw_w(i, j, 0);
    }
    if (k == nz) {
        let bc = params.bounds_b.y;
        if (bc == BC_NOSLIP) {
            return Ds(0.0, 0.0);
        }
        if (bc == BC_INFLOW) {
            return ds_neg(to_ds(params.inflow_velocity));
        }
        if (bc == BC_OUTFLOW) {
            return raw_w(i, j, nz - 1);
        }
        if (params.bounds_b.x == BC_PERIODIC) {
            return raw_w(i, j, 0);
        }
        return raw_w(i, j, nz);
    }
    return raw_w(i, j, k);
}

// `momentum3d::u_at`: velocity at `x` face `(i, j, k)` with transverse wall
// mirrors, wall lid velocity and periodic wraps resolved logically.
fn u_at(i: i32, j: i32, k: i32) -> Ds {
    let nx = dims_nx();
    let ny = dims_ny();
    let nz = dims_nz();
    var kk = k;
    var k_neg = false;
    var k_lid = false;
    if (k < 0) {
        let bc = params.bounds_b.x;
        if (bc == BC_PERIODIC) {
            kk = wrap_index(k, nz);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            kk = 0;
            k_neg = true;
        } else {
            kk = 0;
        }
    } else if (k >= nz) {
        let bc = params.bounds_b.y;
        if (bc == BC_PERIODIC) {
            kk = wrap_index(k, nz);
        } else if (bc == BC_NOSLIP) {
            kk = nz - 1;
            k_lid = true;
        } else if (bc == BC_INFLOW) {
            kk = nz - 1;
            k_neg = true;
        } else {
            kk = nz - 1;
        }
    }
    var jj = j;
    var j_neg = false;
    if (j < 0) {
        let bc = params.bounds_a.z;
        if (bc == BC_PERIODIC) {
            jj = wrap_index(j, ny);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            jj = 0;
            j_neg = true;
        } else {
            jj = 0;
        }
    } else if (j >= ny) {
        let bc = params.bounds_a.w;
        if (bc == BC_PERIODIC) {
            jj = wrap_index(j, ny);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            jj = ny - 1;
            j_neg = true;
        } else {
            jj = ny - 1;
        }
    }
    var base = Ds(0.0, 0.0);
    if (i < 0) {
        let bc = params.bounds_a.x;
        if (bc == BC_PERIODIC) {
            base = raw_u(wrap_index(i, nx), jj, kk);
        } else if (bc == BC_NOSLIP) {
            base = Ds(0.0, 0.0);
        } else if (bc == BC_INFLOW) {
            base = to_ds(params.inflow_velocity);
        } else {
            base = u_base(0, jj, kk);
        }
    } else if (i > nx) {
        let bc = params.bounds_a.y;
        if (bc == BC_PERIODIC) {
            base = raw_u(wrap_index(i, nx), jj, kk);
        } else if (bc == BC_NOSLIP) {
            base = Ds(0.0, 0.0);
        } else if (bc == BC_INFLOW) {
            base = ds_neg(to_ds(params.inflow_velocity));
        } else {
            base = u_base(nx, jj, kk);
        }
    } else {
        base = u_base(i, jj, kk);
    }
    var value = base;
    if (k_neg) {
        value = ds_neg(value);
    }
    if (k_lid) {
        value = ds_sub(
            ds_mul_f32(to_ds(params.lid_velocity_x), 2.0),
            value,
            params.one,
        );
    }
    if (j_neg) {
        value = ds_neg(value);
    }
    return value;
}

// `momentum3d::v_at`: velocity at `y` face `(i, j, k)`.
fn v_at(i: i32, j: i32, k: i32) -> Ds {
    let nx = dims_nx();
    let ny = dims_ny();
    let nz = dims_nz();
    var kk = k;
    var k_neg = false;
    var k_lid = false;
    if (k < 0) {
        let bc = params.bounds_b.x;
        if (bc == BC_PERIODIC) {
            kk = wrap_index(k, nz);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            kk = 0;
            k_neg = true;
        } else {
            kk = 0;
        }
    } else if (k >= nz) {
        let bc = params.bounds_b.y;
        if (bc == BC_PERIODIC) {
            kk = wrap_index(k, nz);
        } else if (bc == BC_NOSLIP) {
            kk = nz - 1;
            k_lid = true;
        } else if (bc == BC_INFLOW) {
            kk = nz - 1;
            k_neg = true;
        } else {
            kk = nz - 1;
        }
    }
    var ii = i;
    var i_neg = false;
    if (i < 0) {
        let bc = params.bounds_a.x;
        if (bc == BC_PERIODIC) {
            ii = wrap_index(i, nx);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = 0;
            i_neg = true;
        } else {
            ii = 0;
        }
    } else if (i >= nx) {
        let bc = params.bounds_a.y;
        if (bc == BC_PERIODIC) {
            ii = wrap_index(i, nx);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = nx - 1;
            i_neg = true;
        } else {
            ii = nx - 1;
        }
    }
    var base = Ds(0.0, 0.0);
    if (j < 0) {
        let bc = params.bounds_a.z;
        if (bc == BC_PERIODIC) {
            base = raw_v(ii, wrap_index(j, ny), kk);
        } else if (bc == BC_INFLOW) {
            base = to_ds(params.inflow_velocity);
        }
    } else if (j > ny) {
        let bc = params.bounds_a.w;
        if (bc == BC_PERIODIC) {
            base = raw_v(ii, wrap_index(j, ny), kk);
        } else if (bc == BC_INFLOW) {
            base = ds_neg(to_ds(params.inflow_velocity));
        }
    } else {
        base = v_base(ii, j, kk);
    }
    var value = base;
    if (k_neg) {
        value = ds_neg(value);
    }
    if (k_lid) {
        value = ds_sub(
            ds_mul_f32(to_ds(params.lid_velocity_y), 2.0),
            value,
            params.one,
        );
    }
    if (i_neg) {
        value = ds_neg(value);
    }
    return value;
}

// `momentum3d::w_at`: velocity at `z` face `(i, j, k)`.
fn w_at(i: i32, j: i32, k: i32) -> Ds {
    let nx = dims_nx();
    let ny = dims_ny();
    let nz = dims_nz();
    var jj = j;
    var j_neg = false;
    if (j < 0) {
        let bc = params.bounds_a.z;
        if (bc == BC_PERIODIC) {
            jj = wrap_index(j, ny);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            jj = 0;
            j_neg = true;
        } else {
            jj = 0;
        }
    } else if (j >= ny) {
        let bc = params.bounds_a.w;
        if (bc == BC_PERIODIC) {
            jj = wrap_index(j, ny);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            jj = ny - 1;
            j_neg = true;
        } else {
            jj = ny - 1;
        }
    }
    var ii = i;
    var i_neg = false;
    if (i < 0) {
        let bc = params.bounds_a.x;
        if (bc == BC_PERIODIC) {
            ii = wrap_index(i, nx);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = 0;
            i_neg = true;
        } else {
            ii = 0;
        }
    } else if (i >= nx) {
        let bc = params.bounds_a.y;
        if (bc == BC_PERIODIC) {
            ii = wrap_index(i, nx);
        } else if (bc == BC_NOSLIP || bc == BC_INFLOW) {
            ii = nx - 1;
            i_neg = true;
        } else {
            ii = nx - 1;
        }
    }
    var base = Ds(0.0, 0.0);
    if (k < 0) {
        let bc = params.bounds_b.x;
        if (bc == BC_PERIODIC) {
            base = raw_w(ii, jj, wrap_index(k, nz));
        } else if (bc == BC_INFLOW) {
            base = to_ds(params.inflow_velocity);
        }
    } else if (k > nz) {
        let bc = params.bounds_b.y;
        if (bc == BC_PERIODIC) {
            base = raw_w(ii, jj, wrap_index(k, nz));
        } else if (bc == BC_INFLOW) {
            base = ds_neg(to_ds(params.inflow_velocity));
        }
    } else {
        base = w_base(ii, jj, k);
    }
    var value = base;
    if (j_neg) {
        value = ds_neg(value);
    }
    if (i_neg) {
        value = ds_neg(value);
    }
    return value;
}

fn buoyancy_u(i: i32, j: i32, k: i32) -> Ds {
    if (params.bounds_b.w == 0u) {
        return Ds(0.0, 0.0);
    }
    if (params.flags.x != 0u && mask_u(i, j, k)) {
        return Ds(0.0, 0.0);
    }
    let t = ds_mul_f32(
        ds_add(temperature_at(i - 1, j, k), temperature_at(i, j, k), params.one),
        0.5,
    );
    let deviation = ds_neg(ds_mul(
        to_ds(params.beta),
        ds_sub(t, to_ds(params.t_ref), params.one),
    ));
    return ds_mul(deviation, to_ds(params.gravity_x));
}

fn buoyancy_v(i: i32, j: i32, k: i32) -> Ds {
    if (params.bounds_b.w == 0u) {
        return Ds(0.0, 0.0);
    }
    if (params.flags.x != 0u && mask_v(i, j, k)) {
        return Ds(0.0, 0.0);
    }
    let t = ds_mul_f32(
        ds_add(temperature_at(i, j - 1, k), temperature_at(i, j, k), params.one),
        0.5,
    );
    let deviation = ds_neg(ds_mul(
        to_ds(params.beta),
        ds_sub(t, to_ds(params.t_ref), params.one),
    ));
    return ds_mul(deviation, to_ds(params.gravity_y));
}

fn buoyancy_w(i: i32, j: i32, k: i32) -> Ds {
    if (params.bounds_b.w == 0u) {
        return Ds(0.0, 0.0);
    }
    if (params.flags.x != 0u && mask_w(i, j, k)) {
        return Ds(0.0, 0.0);
    }
    let t = ds_mul_f32(
        ds_add(temperature_at(i, j, k - 1), temperature_at(i, j, k), params.one),
        0.5,
    );
    let deviation = ds_neg(ds_mul(
        to_ds(params.beta),
        ds_sub(t, to_ds(params.t_ref), params.one),
    ));
    return ds_mul(deviation, to_ds(params.gravity_z));
}

@compute @workgroup_size(64)
fn cell_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.dims.x * params.dims.y * params.dims.z;
    let stride = params.dims.w * WG;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let i = i32(idx % params.dims.x);
        let rem = idx / params.dims.x;
        let j = i32(rem % params.dims.y);
        let k = i32(rem / params.dims.y);
        let centred_u = ds_mul_f32(
            ds_add(u_at(i, j, k), u_at(i + 1, j, k), params.one),
            0.5,
        );
        let centred_v = ds_mul_f32(
            ds_add(v_at(i, j, k), v_at(i, j + 1, k), params.one),
            0.5,
        );
        let centred_w = ds_mul_f32(
            ds_add(w_at(i, j, k), w_at(i, j, k + 1), params.one),
            0.5,
        );
        uc[idx] = to_vec(centred_u);
        vc[idx] = to_vec(centred_v);
        wc[idx] = to_vec(centred_w);
        idx = idx + stride;
    }
}

@compute @workgroup_size(64)
fn face_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total_v = v_len();
    let total = total_u + total_v + w_len();
    let stride = params.dims.w * WG;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let rem1 = idx / (params.dims.x + 1u);
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            let rate = u_base(i, j, k);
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
            var du = face_value(
                uc_cell(near_i, j, k),
                uc_cell(far_i, j, k),
                uc_cell(down_i, j, k),
            );
            var dv = face_value(
                vc_cell(near_i, j, k),
                vc_cell(far_i, j, k),
                vc_cell(down_i, j, k),
            );
            var dw = face_value(
                wc_cell(near_i, j, k),
                wc_cell(far_i, j, k),
                wc_cell(down_i, j, k),
            );
            // Flow entering through an inlet carries the prescribed velocity.
            if (behind_inlet(near_i, j, k)) {
                du = inlet_velocity(near_i, dims_nx());
                dv = inlet_velocity(j, dims_ny());
                dw = inlet_velocity(k, dims_nz());
            }
            flux_x[idx] = to_vec(ds_mul(rate, du));
            flux_x[total_u + idx] = to_vec(ds_mul(rate, dv));
            flux_x[2u * total_u + idx] = to_vec(ds_mul(rate, dw));
        } else if (idx < total_u + total_v) {
            let k0 = idx - total_u;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % (params.dims.y + 1u));
            let k = i32(rem1 / (params.dims.y + 1u));
            let rate = v_base(i, j, k);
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
            var du = face_value(
                uc_cell(i, near_j, k),
                uc_cell(i, far_j, k),
                uc_cell(i, down_j, k),
            );
            var dv = face_value(
                vc_cell(i, near_j, k),
                vc_cell(i, far_j, k),
                vc_cell(i, down_j, k),
            );
            var dw = face_value(
                wc_cell(i, near_j, k),
                wc_cell(i, far_j, k),
                wc_cell(i, down_j, k),
            );
            // Flow entering through an inlet carries the prescribed velocity.
            if (behind_inlet(i, near_j, k)) {
                du = inlet_velocity(i, dims_nx());
                dv = inlet_velocity(near_j, dims_ny());
                dw = inlet_velocity(k, dims_nz());
            }
            flux_y[k0] = to_vec(ds_mul(rate, du));
            flux_y[total_v + k0] = to_vec(ds_mul(rate, dv));
            flux_y[2u * total_v + k0] = to_vec(ds_mul(rate, dw));
        } else {
            let k0 = idx - total_u - total_v;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            let rate = w_base(i, j, k);
            var near_k = k;
            var far_k = k;
            var down_k = k;
            if (ds_ge_zero(rate)) {
                near_k = k - 1;
                far_k = k - 2;
                down_k = k;
            } else {
                near_k = k;
                far_k = k + 1;
                down_k = k - 1;
            }
            var du = face_value(
                uc_cell(i, j, near_k),
                uc_cell(i, j, far_k),
                uc_cell(i, j, down_k),
            );
            var dv = face_value(
                vc_cell(i, j, near_k),
                vc_cell(i, j, far_k),
                vc_cell(i, j, down_k),
            );
            var dw = face_value(
                wc_cell(i, j, near_k),
                wc_cell(i, j, far_k),
                wc_cell(i, j, down_k),
            );
            // Flow entering through an inlet carries the prescribed velocity.
            if (behind_inlet(i, j, near_k)) {
                du = inlet_velocity(i, dims_nx());
                dv = inlet_velocity(j, dims_ny());
                dw = inlet_velocity(near_k, dims_nz());
            }
            let wl = w_len();
            flux_z[k0] = to_vec(ds_mul(rate, du));
            flux_z[wl + k0] = to_vec(ds_mul(rate, dv));
            flux_z[2u * wl + k0] = to_vec(ds_mul(rate, dw));
        }
        idx = idx + stride;
    }
}

@compute @workgroup_size(64)
fn adv_cell_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.dims.x * params.dims.y * params.dims.z;
    let stride = params.dims.w * WG;
    let inv_dx = to_ds(params.inv_dx);
    let inv_dy = to_ds(params.inv_dy);
    let inv_dz = to_ds(params.inv_dz);
    let total_u = u_len();
    let total_v = v_len();
    let total_w = w_len();
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let i = i32(idx % params.dims.x);
        let rem = idx / params.dims.x;
        let j = i32(rem % params.dims.y);
        let k = i32(rem / params.dims.y);
        let u_west = u_slot(i, j, k);
        let u_east = u_slot(i + 1, j, k);
        let v_south = v_slot(i, j, k);
        let v_north = v_slot(i, j + 1, k);
        let w_back = w_slot(i, j, k);
        let w_front = w_slot(i, j, k + 1);
        let dux = ds_mul(
            ds_sub(to_ds(flux_x[u_east]), to_ds(flux_x[u_west]), params.one),
            inv_dx,
        );
        let duy = ds_mul(
            ds_sub(
                to_ds(flux_y[v_north]),
                to_ds(flux_y[v_south]),
                params.one,
            ),
            inv_dy,
        );
        let duz = ds_mul(
            ds_sub(
                to_ds(flux_z[w_front]),
                to_ds(flux_z[w_back]),
                params.one,
            ),
            inv_dz,
        );
        let dvx = ds_mul(
            ds_sub(
                to_ds(flux_x[total_u + u_east]),
                to_ds(flux_x[total_u + u_west]),
                params.one,
            ),
            inv_dx,
        );
        let dvy = ds_mul(
            ds_sub(
                to_ds(flux_y[total_v + v_north]),
                to_ds(flux_y[total_v + v_south]),
                params.one,
            ),
            inv_dy,
        );
        let dvz = ds_mul(
            ds_sub(
                to_ds(flux_z[total_w + w_front]),
                to_ds(flux_z[total_w + w_back]),
                params.one,
            ),
            inv_dz,
        );
        let dwx = ds_mul(
            ds_sub(
                to_ds(flux_x[2u * total_u + u_east]),
                to_ds(flux_x[2u * total_u + u_west]),
                params.one,
            ),
            inv_dx,
        );
        let dwy = ds_mul(
            ds_sub(
                to_ds(flux_y[2u * total_v + v_north]),
                to_ds(flux_y[2u * total_v + v_south]),
                params.one,
            ),
            inv_dy,
        );
        let dwz = ds_mul(
            ds_sub(
                to_ds(flux_z[2u * total_w + w_front]),
                to_ds(flux_z[2u * total_w + w_back]),
                params.one,
            ),
            inv_dz,
        );
        adv_u[idx] = to_vec(ds_neg(ds_add(ds_add(dux, duy, params.one), duz, params.one)));
        adv_v[idx] = to_vec(ds_neg(ds_add(ds_add(dvx, dvy, params.one), dvz, params.one)));
        adv_w[idx] = to_vec(ds_neg(ds_add(ds_add(dwx, dwy, params.one), dwz, params.one)));
        idx = idx + stride;
    }
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total_v = v_len();
    let total = total_u + total_v + w_len();
    let stride = params.dims.w * WG;
    let inv_dx2 = to_ds(params.inv_dx2);
    let inv_dy2 = to_ds(params.inv_dy2);
    let inv_dz2 = to_ds(params.inv_dz2);
    let nu = to_ds(params.nu);
    let dt = to_ds(params.dt);
    let bc = params.bounds_a;
    let bc2 = params.bounds_b;
    let wrap_x = bc.x == BC_PERIODIC && bc.y == BC_PERIODIC;
    let wrap_y = bc.z == BC_PERIODIC && bc.w == BC_PERIODIC;
    let wrap_z = bc2.x == BC_PERIODIC && bc2.y == BC_PERIODIC;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let rem1 = idx / (params.dims.x + 1u);
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            var value = u_base(i, j, k);
            let evolves = wrap_x || (i >= 1 && i <= dims_nx() - 1);
            if (evolves) {
                let adv = ds_mul_f32(
                    ds_add(adv_u_cell(i - 1, j, k), adv_u_cell(i, j, k), params.one),
                    0.5,
                );
                let centre = u_at(i, j, k);
                let lap_x = ds_mul(
                    ds_add(
                        ds_sub(u_at(i + 1, j, k), ds_mul_f32(centre, 2.0), params.one),
                        u_at(i - 1, j, k),
                        params.one,
                    ),
                    inv_dx2,
                );
                let lap_y = ds_mul(
                    ds_add(
                        ds_sub(u_at(i, j + 1, k), ds_mul_f32(centre, 2.0), params.one),
                        u_at(i, j - 1, k),
                        params.one,
                    ),
                    inv_dy2,
                );
                let lap_z = ds_mul(
                    ds_add(
                        ds_sub(u_at(i, j, k + 1), ds_mul_f32(centre, 2.0), params.one),
                        u_at(i, j, k - 1),
                        params.one,
                    ),
                    inv_dz2,
                );
                let acc = ds_add(
                    ds_add(adv, ds_mul(nu, ds_add(ds_add(lap_x, lap_y, params.one), lap_z, params.one)), params.one),
                    ds_add(
                        to_ds(params.body_force_x),
                        buoyancy_u(i, j, k),
                        params.one,
                    ),
                    params.one,
                );
                value = ds_add(value, ds_mul(dt, acc), params.one);
            }
            u_pred[idx] = to_vec(value);
        } else if (idx < total_u + total_v) {
            let k0 = idx - total_u;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % (params.dims.y + 1u));
            let k = i32(rem1 / (params.dims.y + 1u));
            var value = v_base(i, j, k);
            let evolves = wrap_y || (j >= 1 && j <= dims_ny() - 1);
            if (evolves) {
                let adv = ds_mul_f32(
                    ds_add(adv_v_cell(i, j - 1, k), adv_v_cell(i, j, k), params.one),
                    0.5,
                );
                let centre = v_at(i, j, k);
                let lap_x = ds_mul(
                    ds_add(
                        ds_sub(v_at(i + 1, j, k), ds_mul_f32(centre, 2.0), params.one),
                        v_at(i - 1, j, k),
                        params.one,
                    ),
                    inv_dx2,
                );
                let lap_y = ds_mul(
                    ds_add(
                        ds_sub(v_at(i, j + 1, k), ds_mul_f32(centre, 2.0), params.one),
                        v_at(i, j - 1, k),
                        params.one,
                    ),
                    inv_dy2,
                );
                let lap_z = ds_mul(
                    ds_add(
                        ds_sub(v_at(i, j, k + 1), ds_mul_f32(centre, 2.0), params.one),
                        v_at(i, j, k - 1),
                        params.one,
                    ),
                    inv_dz2,
                );
                let acc = ds_add(
                    ds_add(adv, ds_mul(nu, ds_add(ds_add(lap_x, lap_y, params.one), lap_z, params.one)), params.one),
                    ds_add(
                        to_ds(params.body_force_y),
                        buoyancy_v(i, j, k),
                        params.one,
                    ),
                    params.one,
                );
                value = ds_add(value, ds_mul(dt, acc), params.one);
            }
            v_pred[k0] = to_vec(value);
        } else {
            let k0 = idx - total_u - total_v;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            var value = w_base(i, j, k);
            let evolves = wrap_z || (k >= 1 && k <= dims_nz() - 1);
            if (evolves) {
                let adv = ds_mul_f32(
                    ds_add(adv_w_cell(i, j, k - 1), adv_w_cell(i, j, k), params.one),
                    0.5,
                );
                let centre = w_at(i, j, k);
                let lap_x = ds_mul(
                    ds_add(
                        ds_sub(w_at(i + 1, j, k), ds_mul_f32(centre, 2.0), params.one),
                        w_at(i - 1, j, k),
                        params.one,
                    ),
                    inv_dx2,
                );
                let lap_y = ds_mul(
                    ds_add(
                        ds_sub(w_at(i, j + 1, k), ds_mul_f32(centre, 2.0), params.one),
                        w_at(i, j - 1, k),
                        params.one,
                    ),
                    inv_dy2,
                );
                let lap_z = ds_mul(
                    ds_add(
                        ds_sub(w_at(i, j, k + 1), ds_mul_f32(centre, 2.0), params.one),
                        w_at(i, j, k - 1),
                        params.one,
                    ),
                    inv_dz2,
                );
                let acc = ds_add(
                    ds_add(adv, ds_mul(nu, ds_add(ds_add(lap_x, lap_y, params.one), lap_z, params.one)), params.one),
                    ds_add(
                        to_ds(params.body_force_z),
                        buoyancy_w(i, j, k),
                        params.one,
                    ),
                    params.one,
                );
                value = ds_add(value, ds_mul(dt, acc), params.one);
            }
            w_pred[k0] = to_vec(value);
        }
        idx = idx + stride;
    }
}

var<workgroup> reduction: array<vec2<f32>, 384>;

@compute @workgroup_size(64)
fn penalize(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total_u = u_len();
    let total_v = v_len();
    let total = total_u + total_v + w_len();
    let stride = params.dims.w * WG;
    let rho = to_ds(params.density);
    let volume = to_ds(params.volume);
    let decay = to_ds(params.decay);
    let passes = params.flags.z;
    let sv_x = to_ds(params.solid_velocity_x);
    let sv_y = to_ds(params.solid_velocity_y);
    let sv_z = to_ds(params.solid_velocity_z);
    let om_x = to_ds(params.solid_angular_velocity_x);
    let om_y = to_ds(params.solid_angular_velocity_y);
    let om_z = to_ds(params.solid_angular_velocity_z);
    let pivot_x = to_ds(params.solid_pivot_x);
    let pivot_y = to_ds(params.solid_pivot_y);
    let pivot_z = to_ds(params.solid_pivot_z);
    let dx = to_ds(params.dx);
    let dy = to_ds(params.dy);
    let dz = to_ds(params.dz);
    let x0 = to_ds(params.x0);
    let y0 = to_ds(params.y0);
    let z0 = to_ds(params.z0);
    var drag = array<Ds, 3>(Ds(0.0, 0.0), Ds(0.0, 0.0), Ds(0.0, 0.0));
    var torque = array<Ds, 3>(Ds(0.0, 0.0), Ds(0.0, 0.0), Ds(0.0, 0.0));
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let rem1 = idx / (params.dims.x + 1u);
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            if (mask_u(i, j, k)) {
                let old = to_ds(u_pred[idx]);
                let x = ds_add(x0, ds_mul(dx, Ds(f32(i), 0.0)), params.one);
                let y = ds_add(
                    y0,
                    ds_mul(dy, Ds(f32(j) + 0.5, 0.0)),
                    params.one,
                );
                let z = ds_add(
                    z0,
                    ds_mul(dz, Ds(f32(k) + 0.5, 0.0)),
                    params.one,
                );
                let rx = ds_sub(x, pivot_x, params.one);
                let ry = ds_sub(y, pivot_y, params.one);
                let rz = ds_sub(z, pivot_z, params.one);
                let solid_value = ds_add(
                    sv_x,
                    ds_sub(ds_mul(om_y, rz), ds_mul(om_z, ry), params.one),
                    params.one,
                );
                var value = old;
                for (var iteration = 0u; iteration < passes; iteration = iteration + 1u) {
                    value = ds_add(
                        solid_value,
                        ds_mul(ds_sub(value, solid_value, params.one), decay),
                        params.one,
                    );
                }
                u_pred[idx] = to_vec(value);
                let delta = ds_sub(value, old, params.one);
                var weight = 1.0;
                if (i == 0 || i == dims_nx()) {
                    weight = 0.5;
                }
                let scale = ds_mul(ds_mul_f32(volume, weight), rho);
                let weighted = ds_mul(scale, delta);
                drag[0] = ds_add(drag[0], weighted, params.one);
                torque[1] = ds_add(torque[1], ds_mul(weighted, rz), params.one);
                torque[2] = ds_add(torque[2], ds_mul(weighted, ds_neg(ry)), params.one);
            }
        } else if (idx < total_u + total_v) {
            let k0 = idx - total_u;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % (params.dims.y + 1u));
            let k = i32(rem1 / (params.dims.y + 1u));
            if (mask_v(i, j, k)) {
                let old = to_ds(v_pred[k0]);
                let x = ds_add(
                    x0,
                    ds_mul(dx, Ds(f32(i) + 0.5, 0.0)),
                    params.one,
                );
                let y = ds_add(y0, ds_mul(dy, Ds(f32(j), 0.0)), params.one);
                let z = ds_add(
                    z0,
                    ds_mul(dz, Ds(f32(k) + 0.5, 0.0)),
                    params.one,
                );
                let rx = ds_sub(x, pivot_x, params.one);
                let ry = ds_sub(y, pivot_y, params.one);
                let rz = ds_sub(z, pivot_z, params.one);
                let solid_value = ds_add(
                    sv_y,
                    ds_sub(ds_mul(om_z, rx), ds_mul(om_x, rz), params.one),
                    params.one,
                );
                var value = old;
                for (var iteration = 0u; iteration < passes; iteration = iteration + 1u) {
                    value = ds_add(
                        solid_value,
                        ds_mul(ds_sub(value, solid_value, params.one), decay),
                        params.one,
                    );
                }
                v_pred[k0] = to_vec(value);
                let delta = ds_sub(value, old, params.one);
                var weight = 1.0;
                if (j == 0 || j == dims_ny()) {
                    weight = 0.5;
                }
                let scale = ds_mul(ds_mul_f32(volume, weight), rho);
                let weighted = ds_mul(scale, delta);
                drag[1] = ds_add(drag[1], weighted, params.one);
                torque[0] = ds_add(torque[0], ds_mul(weighted, ds_neg(rz)), params.one);
                torque[2] = ds_add(torque[2], ds_mul(weighted, rx), params.one);
            }
        } else {
            let k0 = idx - total_u - total_v;
            let i = i32(k0 % params.dims.x);
            let rem1 = k0 / params.dims.x;
            let j = i32(rem1 % params.dims.y);
            let k = i32(rem1 / params.dims.y);
            if (mask_w(i, j, k)) {
                let old = to_ds(w_pred[k0]);
                let x = ds_add(
                    x0,
                    ds_mul(dx, Ds(f32(i) + 0.5, 0.0)),
                    params.one,
                );
                let y = ds_add(
                    y0,
                    ds_mul(dy, Ds(f32(j) + 0.5, 0.0)),
                    params.one,
                );
                let z = ds_add(z0, ds_mul(dz, Ds(f32(k), 0.0)), params.one);
                let rx = ds_sub(x, pivot_x, params.one);
                let ry = ds_sub(y, pivot_y, params.one);
                let rz = ds_sub(z, pivot_z, params.one);
                let solid_value = ds_add(
                    sv_z,
                    ds_sub(ds_mul(om_x, ry), ds_mul(om_y, rx), params.one),
                    params.one,
                );
                var value = old;
                for (var iteration = 0u; iteration < passes; iteration = iteration + 1u) {
                    value = ds_add(
                        solid_value,
                        ds_mul(ds_sub(value, solid_value, params.one), decay),
                        params.one,
                    );
                }
                w_pred[k0] = to_vec(value);
                let delta = ds_sub(value, old, params.one);
                var weight = 1.0;
                if (k == 0 || k == dims_nz()) {
                    weight = 0.5;
                }
                let scale = ds_mul(ds_mul_f32(volume, weight), rho);
                let weighted = ds_mul(scale, delta);
                drag[2] = ds_add(drag[2], weighted, params.one);
                torque[0] = ds_add(torque[0], ds_mul(weighted, ry), params.one);
                torque[1] = ds_add(torque[1], ds_mul(weighted, ds_neg(rx)), params.one);
            }
        }
        idx = idx + stride;
    }
    let lane = lid.x;
    reduction[lane] = to_vec(drag[0]);
    reduction[WG + lane] = to_vec(drag[1]);
    reduction[2u * WG + lane] = to_vec(drag[2]);
    reduction[3u * WG + lane] = to_vec(torque[0]);
    reduction[4u * WG + lane] = to_vec(torque[1]);
    reduction[5u * WG + lane] = to_vec(torque[2]);
    workgroupBarrier();
    var offset = 32u;
    loop {
        if (offset == 0u) {
            break;
        }
        if (lane < offset) {
            for (var c = 0u; c < 6u; c = c + 1u) {
                let a = to_ds(reduction[c * WG + lane]);
                let b = to_ds(reduction[c * WG + lane + offset]);
                reduction[c * WG + lane] = to_vec(ds_add(a, b, params.one));
            }
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }
    if (lane == 0u) {
        let group = gid.x / WG;
        let groups = params.dims.w;
        for (var c = 0u; c < 6u; c = c + 1u) {
            partials[c * groups + group] = reduction[c * WG];
        }
    }
}

@compute @workgroup_size(1)
fn penalty_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let groups = params.dims.w;
    for (var c = 0u; c < 6u; c = c + 1u) {
        var sum = Ds(0.0, 0.0);
        for (var k = 0u; k < groups; k = k + 1u) {
            sum = ds_add(sum, to_ds(partials[c * groups + k]), params.one);
        }
        diag[c] = to_vec(sum);
    }
}

@compute @workgroup_size(64)
fn enforce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_u = u_len();
    let total_v = v_len();
    let total = total_u + total_v + w_len();
    let stride = params.dims.w * WG;
    let nx = dims_nx();
    let ny = dims_ny();
    let nz = dims_nz();
    let bc = params.bounds_a;
    let bc2 = params.bounds_b;
    var idx = gid.x;
    loop {
        if (idx >= total) {
            break;
        }
        if (idx < total_u) {
            let i = i32(idx % (params.dims.x + 1u));
            let j = i32((idx / (params.dims.x + 1u)) % params.dims.y);
            let k = i32(idx / ((params.dims.x + 1u) * params.dims.y));
            if (i == 0) {
                if (bc.x == BC_NOSLIP) {
                    u_pred[idx] = to_vec(Ds(0.0, 0.0));
                } else if (bc.x == BC_INFLOW) {
                    u_pred[idx] = to_vec(to_ds(params.inflow_velocity));
                }
            } else if (i == nx) {
                if (bc.y == BC_NOSLIP) {
                    u_pred[idx] = to_vec(Ds(0.0, 0.0));
                } else if (bc.y == BC_INFLOW) {
                    u_pred[idx] = to_vec(ds_neg(to_ds(params.inflow_velocity)));
                } else if (bc.x == BC_PERIODIC && bc.y == BC_PERIODIC) {
                    u_pred[idx] = u_pred[u_slot(0, j, k)];
                }
            }
        } else if (idx < total_u + total_v) {
            let k0 = idx - total_u;
            let i = i32(k0 % params.dims.x);
            let j = i32((k0 / params.dims.x) % (params.dims.y + 1u));
            let k = i32(k0 / (params.dims.x * (params.dims.y + 1u)));
            if (j == 0) {
                if (bc.z == BC_NOSLIP) {
                    v_pred[k0] = to_vec(Ds(0.0, 0.0));
                } else if (bc.z == BC_INFLOW) {
                    v_pred[k0] = to_vec(to_ds(params.inflow_velocity));
                }
            } else if (j == ny) {
                if (bc.w == BC_NOSLIP) {
                    v_pred[k0] = to_vec(Ds(0.0, 0.0));
                } else if (bc.w == BC_INFLOW) {
                    v_pred[k0] = to_vec(ds_neg(to_ds(params.inflow_velocity)));
                } else if (bc.z == BC_PERIODIC && bc.w == BC_PERIODIC) {
                    v_pred[k0] = v_pred[v_slot(i, 0, k)];
                }
            }
        } else {
            let k0 = idx - total_u - total_v;
            let i = i32(k0 % params.dims.x);
            let j = i32((k0 / params.dims.x) % params.dims.y);
            let k = i32(k0 / (params.dims.x * params.dims.y));
            if (k == 0) {
                if (bc2.x == BC_NOSLIP) {
                    w_pred[k0] = to_vec(Ds(0.0, 0.0));
                } else if (bc2.x == BC_INFLOW) {
                    w_pred[k0] = to_vec(to_ds(params.inflow_velocity));
                }
            } else if (k == nz) {
                if (bc2.y == BC_NOSLIP) {
                    w_pred[k0] = to_vec(Ds(0.0, 0.0));
                } else if (bc2.y == BC_INFLOW) {
                    w_pred[k0] = to_vec(ds_neg(to_ds(params.inflow_velocity)));
                } else if (bc2.x == BC_PERIODIC && bc2.y == BC_PERIODIC) {
                    w_pred[k0] = w_pred[w_slot(i, j, 0)];
                }
            }
        }
        idx = idx + stride;
    }
}
