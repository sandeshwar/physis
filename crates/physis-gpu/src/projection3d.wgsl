// Jacobi-preconditioned conjugate gradients for the cell-centred 3D pressure
// Poisson equation of `physis-discir`'s 3D flow, plus the staggered velocity
// correction on the three face families.
//
// The operator is the masked seven-point stencil of `flow3d`'s `pressure3d`:
// fluid cells carry the links to their fluid neighbours (periodic wraparound
// when the two opposite sides are periodic), a face touching the immersed body
// is a wall, and solid cells are pinned to zero. The unknown is the kinematic
// pressure `phi = p / rho`, so the velocity update is `u -= dt * grad(phi)`.
//
// Everything is double-single, with the same kernel structure and tolerances
// as the 2D projection (`projection.wgsl`): the host submits a chunk of CG
// iterations and reads the scalar block only at chunk boundaries, where the
// recursive residual is confirmed against `b - A x` and the convergence flag is
// evaluated on the device.
//
// The geometric V-cycle reuses these kernels on every coarsened level:
// `smooth_x` applies a damped-Jacobi sweep, `restrict_residual` averages the
// eight fine residuals of a coarse cell and `prolongate_add` adds the
// piecewise-constant coarse correction back. The coarsest level runs the same
// Jacobi-PCG recurrence through `restart_*`, `apply_*`, `update_*`,
// `direction` and `gauge_*`; `clear_x` resets the coarse corrections between
// cycles.

struct ProjectionParams {
    // (nx, ny, nz, cells)
    dims: vec4<u32>,
    // (wrap_x, wrap_y, wrap_z, groups)
    flags: vec4<u32>,
    // (no_slip_left, no_slip_right, no_slip_bottom, no_slip_top)
    flags2: vec4<u32>,
    // (no_slip_back, no_slip_front, fluid_count, 0)
    flags3: vec4<u32>,
    // Double-single scalars: (hi, lo) pairs.
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    inv_dx2: vec2<f32>,
    inv_dy2: vec2<f32>,
    inv_dz2: vec2<f32>,
    inv_dt: vec2<f32>,
    dt: vec2<f32>,
    tol2: vec2<f32>,
    one: f32,
    pad: f32,
};

@group(0) @binding(0)
var<uniform> params: ProjectionParams;

// 1 on fluid cells, 0 on the immersed body.
@group(0) @binding(1)
var<storage, read> fluid: array<u32>;

// Seven-point stencil diagonal and its reciprocal, double-single.
@group(0) @binding(2)
var<storage, read> diag: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> inv_diag: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read_write> b: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read_write> x: array<vec2<f32>>;

@group(0) @binding(6)
var<storage, read_write> r: array<vec2<f32>>;

@group(0) @binding(7)
var<storage, read_write> z: array<vec2<f32>>;

@group(0) @binding(8)
var<storage, read_write> p: array<vec2<f32>>;

@group(0) @binding(9)
var<storage, read_write> ap: array<vec2<f32>>;

@group(0) @binding(10)
var<storage, read_write> velocity_x: array<vec2<f32>>;

@group(0) @binding(11)
var<storage, read_write> velocity_y: array<vec2<f32>>;

@group(0) @binding(12)
var<storage, read_write> velocity_z: array<vec2<f32>>;

// Two partial sums per workgroup: [0..groups) for the first quantity and
// [groups..2*groups) for the second.
@group(0) @binding(13)
var<storage, read_write> partials: array<vec2<f32>>;

// rz, bn2, alpha, beta, residual2 (recursive), mean, residual2 (exact).
@group(0) @binding(14)
var<storage, read_write> scalars: array<vec2<f32>>;

// done flag and the exact-residual done flag.
@group(0) @binding(15)
var<storage, read_write> control: array<u32>;

// Kahan compensation for the pressure iterate: the CG update adds increments
// far smaller than the iterate itself, and at large grids their rounding would
// otherwise cap the achievable residual. The effective potential is `x + xc`.
@group(0) @binding(16)
var<storage, read_write> xc: array<vec2<f32>>;

// Transfer buffers for the geometric V-cycle. On level `l` these bind the
// right-hand side and iterate of level `l + 1` (the coarsest level binds a
// dummy buffer, since it has no coarser neighbour).
@group(0) @binding(17)
var<storage, read_write> coarse_b: array<vec2<f32>>;

@group(0) @binding(18)
var<storage, read_write> coarse_x: array<vec2<f32>>;

@group(0) @binding(19)
var<storage, read_write> coarse_xc: array<vec2<f32>>;

const WG: u32 = 256u;

var<workgroup> wg_a: array<vec2<f32>, 256>;
var<workgroup> wg_b: array<vec2<f32>, 256>;

struct Sums {
    a: vec2<f32>,
    b: vec2<f32>,
};

fn to_ds(v: vec2<f32>) -> Ds {
    return Ds(v.x, v.y);
}

fn from_ds(d: Ds) -> vec2<f32> {
    return vec2<f32>(d.hi, d.lo);
}

// Division to double-single accuracy: one Newton correction on the high parts.
fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = (residual.hi + residual.lo) / b.hi;
    let pair = ds_quick_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

fn ds_norm(a: Ds, one: f32) -> Ds {
    // Unconditional two-sum: the parts may have swapped magnitude after
    // cancellation in the stencil.
    let pair = ds_two_sum(a.hi, a.lo, one);
    return Ds(pair.x, pair.y);
}

fn ds_le(a: Ds, b: Ds) -> bool {
    if (a.hi < b.hi) {
        return true;
    }
    if (a.hi > b.hi) {
        return false;
    }
    return a.lo <= b.lo;
}

fn scalar(index: u32) -> Ds {
    return to_ds(scalars[index]);
}

// Effective pressure potential, including the Kahan compensation.
fn x_at(index: u32) -> Ds {
    return ds_add(to_ds(x[index]), to_ds(xc[index]), params.one);
}

// Difference `u[a] - u[b]` for the difference-form stencil. For the pressure
// the two Kahan parts are subtracted separately so the compensation survives
// the cancellation.
fn diff_at(a: u32, b: u32, from_x: bool) -> Ds {
    if (from_x) {
        let primary = ds_sub(to_ds(x[a]), to_ds(x[b]), params.one);
        let compensation = ds_sub(to_ds(xc[a]), to_ds(xc[b]), params.one);
        return ds_add(primary, compensation, params.one);
    }
    return ds_sub(to_ds(p[a]), to_ds(p[b]), params.one);
}

fn store_scalar(index: u32, value: Ds) {
    scalars[index] = from_ds(ds_norm(value, params.one));
}

// Reduces two double-single sums across the workgroup; result is valid in
// thread 0.
fn workgroup_reduce(tid: u32, a: Ds, b: Ds) -> Sums {
    let one = params.one;
    wg_a[tid] = from_ds(ds_norm(a, one));
    wg_b[tid] = from_ds(ds_norm(b, one));
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            let left = to_ds(wg_a[tid]);
            let right = to_ds(wg_a[tid + stride]);
            wg_a[tid] = from_ds(ds_norm(ds_add(left, right, one), one));
            let left_b = to_ds(wg_b[tid]);
            let right_b = to_ds(wg_b[tid + stride]);
            wg_b[tid] = from_ds(ds_norm(ds_add(left_b, right_b, one), one));
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return Sums(wg_a[0], wg_b[0]);
}

fn cell_index(i: i32, j: i32, k: i32) -> u32 {
    return (u32(k) * params.dims.y + u32(j)) * params.dims.x + u32(i);
}

// Applies the masked seven-point stencil `A` to either the pressure guess `x`
// or the search direction `p` at cell (i, j, k), in the difference form
// `sum(w * (u - u_neighbour))` so a smooth potential does not lose precision
// to cancellation.
fn stencil_at(i: i32, j: i32, k: i32, from_x: bool) -> Ds {
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let nz = i32(params.dims.z);
    let idx = cell_index(i, j, k);
    if (fluid[idx] == 0u) {
        return Ds(0.0, 0.0);
    }
    let one = params.one;
    var value = Ds(0.0, 0.0);
    let wx = to_ds(params.inv_dx2);
    let wy = to_ds(params.inv_dy2);
    let wz = to_ds(params.inv_dz2);

    // West neighbour.
    if (i > 0) {
        let kk = idx - 1u;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wx, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.x != 0u) {
        let kk = cell_index(nx - 1, j, k);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wx, diff_at(idx, kk, from_x)), one);
        }
    }

    // East neighbour.
    if (i + 1 < nx) {
        let kk = idx + 1u;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wx, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.x != 0u) {
        let kk = cell_index(0, j, k);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wx, diff_at(idx, kk, from_x)), one);
        }
    }

    // South neighbour.
    if (j > 0) {
        let kk = idx - params.dims.x;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wy, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.y != 0u) {
        let kk = cell_index(i, ny - 1, k);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wy, diff_at(idx, kk, from_x)), one);
        }
    }

    // North neighbour.
    if (j + 1 < ny) {
        let kk = idx + params.dims.x;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wy, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.y != 0u) {
        let kk = cell_index(i, 0, k);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wy, diff_at(idx, kk, from_x)), one);
        }
    }

    // Back neighbour.
    if (k > 0) {
        let kk = idx - params.dims.x * params.dims.y;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wz, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.z != 0u) {
        let kk = cell_index(i, j, nz - 1);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wz, diff_at(idx, kk, from_x)), one);
        }
    }

    // Front neighbour.
    if (k + 1 < nz) {
        let kk = idx + params.dims.x * params.dims.y;
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wz, diff_at(idx, kk, from_x)), one);
        }
    } else if (params.flags.z != 0u) {
        let kk = cell_index(i, j, 0);
        if (fluid[kk] != 0u) {
            value = ds_add(value, ds_mul(wz, diff_at(idx, kk, from_x)), one);
        }
    }
    return ds_norm(value, one);
}

// One damped-Jacobi smoothing sweep of the V-cycle:
// `x_next <- x + omega * D^-1 (b - A x)`, keeping the Kahan compensation.
// Writes into `r`/`z` (unused on non-coarsest V-cycle levels) so `x`/`xc` stay
// read-only during the sweep; `smooth_commit` copies them back afterwards.
@compute @workgroup_size(256)
fn smooth_x(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let stride = nwg.x * WG;
    let omega = Ds(0.8, 0.0);
    for (var k = gid.x; k < total; k = k + stride) {
        if (fluid[k] == 0u) {
            continue;
        }
        let i = i32(k % nx);
        let rem = k / nx;
        let j = i32(rem % ny);
        let kz = i32(rem / ny);
        let ax = stencil_at(i, j, kz, true);
        let residual = ds_norm(ds_sub(to_ds(b[k]), ax, one), one);
        let delta = ds_mul(ds_mul(residual, to_ds(inv_diag[k])), omega);
        let old_x = to_ds(x[k]);
        let xv = ds_norm(ds_add(old_x, delta, one), one);
        let lost = ds_add(ds_sub(old_x, xv, one), delta, one);
        let xcv = ds_add(to_ds(xc[k]), lost, one);
        r[k] = from_ds(xv);
        z[k] = from_ds(xcv);
    }
}

@compute @workgroup_size(256)
fn smooth_commit(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let total = params.dims.w;
    let stride = nwg.x * WG;
    for (var k = gid.x; k < total; k = k + stride) {
        if (fluid[k] == 0u) {
            continue;
        }
        x[k] = r[k];
        xc[k] = z[k];
    }
}

// Restricts the fine residual `b - A x` onto the cells of the 2x coarser
// level as the 8-child average, writing the coarse right-hand side.
@compute @workgroup_size(256)
fn restrict_residual(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let one = params.one;
    let f_nx = params.dims.x;
    let f_ny = params.dims.y;
    let c_nx = f_nx / 2u;
    let c_ny = f_ny / 2u;
    let c_nz = params.dims.z / 2u;
    let total = c_nx * c_ny * c_nz;
    let stride = nwg.x * WG;
    for (var k = gid.x; k < total; k = k + stride) {
        let ci = i32(k % c_nx);
        let rem = k / c_nx;
        let cj = i32(rem % c_ny);
        let ck = i32(rem / c_ny);
        var sum = Ds(0.0, 0.0);
        for (var dk = 0; dk < 2; dk = dk + 1) {
            for (var dj = 0; dj < 2; dj = dj + 1) {
                for (var di = 0; di < 2; di = di + 1) {
                    let fi = ci * 2 + di;
                    let fj = cj * 2 + dj;
                    let fk = ck * 2 + dk;
                    let idx = cell_index(fi, fj, fk);
                    if (fluid[idx] != 0u) {
                        let ax = stencil_at(fi, fj, fk, true);
                        let rv = ds_norm(ds_sub(to_ds(b[idx]), ax, one), one);
                        sum = ds_norm(ds_add(sum, rv, one), one);
                    }
                }
            }
        }
        coarse_b[k] = from_ds(ds_mul_f32(sum, 0.125));
    }
}

// Adds the piecewise-constant prolongation of the coarse correction to the
// fine iterate.
@compute @workgroup_size(256)
fn prolongate_add(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let stride = nwg.x * WG;
    let c_nx = nx / 2u;
    let c_ny = ny / 2u;
    for (var k = gid.x; k < total; k = k + stride) {
        if (fluid[k] == 0u) {
            continue;
        }
        let i = k % nx;
        let rem = k / nx;
        let j = rem % ny;
        let kz = rem / ny;
        let ck = ((kz / 2u) * c_ny + (j / 2u)) * c_nx + (i / 2u);
        let correction = ds_add(to_ds(coarse_x[ck]), to_ds(coarse_xc[ck]), one);
        let old_x = to_ds(x[k]);
        let xv = ds_norm(ds_add(old_x, correction, one), one);
        let lost = ds_add(ds_sub(old_x, xv, one), correction, one);
        let xcv = ds_add(to_ds(xc[k]), lost, one);
        x[k] = from_ds(xv);
        xc[k] = from_ds(xcv);
    }
}

// Clears a coarse iterate before it is used as a correction in the V-cycle.
@compute @workgroup_size(256)
fn clear_x(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let total = params.dims.w;
    let stride = nwg.x * WG;
    for (var k = gid.x; k < total; k = k + stride) {
        x[k] = vec2<f32>(0.0, 0.0);
        xc[k] = vec2<f32>(0.0, 0.0);
    }
}

// One thread per cell, workgroup-strided: builds `b = -div(u)/dt` from the
// staggered predictor velocity and accumulates its fluid sum.
@compute @workgroup_size(256)
fn rhs_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sum = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        let i = k % nx;
        let rem = k / nx;
        let j = rem % ny;
        let kz = rem / ny;
        var value = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            let u_base = (kz * ny + j) * (nx + 1u) + i;
            let u_w = to_ds(velocity_x[u_base]);
            let u_e = to_ds(velocity_x[u_base + 1u]);
            let v_base = (kz * (ny + 1u) + j) * nx + i;
            let v_s = to_ds(velocity_y[v_base]);
            let v_n = to_ds(velocity_y[v_base + nx]);
            let w_base = (kz * ny + j) * nx + i;
            let w_b = to_ds(velocity_z[w_base]);
            let w_f = to_ds(velocity_z[w_base + nx * ny]);
            let dudx = ds_mul(ds_sub(u_e, u_w, one), to_ds(params.inv_dx));
            let dvdy = ds_mul(ds_sub(v_n, v_s, one), to_ds(params.inv_dy));
            let dwdz = ds_mul(ds_sub(w_f, w_b, one), to_ds(params.inv_dz));
            let div = ds_add(ds_add(dudx, dvdy, one), dwdz, one);
            value = ds_norm(ds_neg(ds_mul(div, to_ds(params.inv_dt))), one);
        }
        b[k] = from_ds(value);
        sum = ds_norm(ds_add(sum, value, one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        partials[group] = sums.a;
    }
}

// Same sum for a right-hand side uploaded directly from the host.
@compute @workgroup_size(256)
fn rhs_sum_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sum = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        var value = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            value = to_ds(b[k]);
        }
        sum = ds_norm(ds_add(sum, value, one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        partials[group] = sums.a;
    }
}

// Reduces the RHS partials to the fluid mean.
@compute @workgroup_size(256)
fn mean_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sum = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sum = ds_norm(ds_add(sum, to_ds(partials[k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        if (params.flags3.z == 0u) {
            store_scalar(5u, Ds(0.0, 0.0));
        } else {
            let count = Ds(f32(params.flags3.z), 0.0);
            store_scalar(5u, ds_div(to_ds(sums.a), count, one));
        }
    }
}

// Subtracts the fluid mean from the RHS, pins body cells to zero and
// accumulates `||b||^2`.
@compute @workgroup_size(256)
fn center_rhs_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let mean = scalar(5u);
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sum = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        var value = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            value = ds_norm(ds_sub(to_ds(b[k]), mean, one), one);
        }
        b[k] = from_ds(value);
        sum = ds_norm(ds_add(sum, ds_mul(value, value), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        partials[group] = sums.a;
    }
}

// Finishes `||b||^2`; zero RHS is treated as a zero solve.
@compute @workgroup_size(256)
fn bnorm_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sum = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sum = ds_norm(ds_add(sum, to_ds(partials[k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        var bn2 = to_ds(sums.a);
        if (bn2.hi == 0.0 && bn2.lo == 0.0) {
            bn2 = Ds(1.0e-30, 0.0);
        }
        store_scalar(1u, bn2);
        store_scalar(4u, Ds(1.0, 0.0));
        store_scalar(2u, Ds(0.0, 0.0));
        store_scalar(3u, Ds(0.0, 0.0));
        control[0] = 0u;
        control[1] = 0u;
    }
}

// Rebuilds `r = b - A x`, the Jacobi-preconditioned `z` and `p = z` from the
// current iterate; used to initialise the solve and to restart from an exact
// residual.
@compute @workgroup_size(256)
fn restart_apply(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        let i = i32(k % nx);
        let rem = k / nx;
        let j = i32(rem % ny);
        let kz = i32(rem / ny);
        let ax = stencil_at(i, j, kz, true);
        var rv = Ds(0.0, 0.0);
        var zv = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            rv = ds_norm(ds_sub(to_ds(b[k]), ax, one), one);
            zv = ds_norm(ds_mul(rv, to_ds(inv_diag[k])), one);
        }
        r[k] = from_ds(rv);
        z[k] = from_ds(zv);
        p[k] = from_ds(zv);
        sa = ds_norm(ds_add(sa, ds_mul(rv, zv), one), one);
        sb = ds_norm(ds_add(sb, ds_mul(rv, rv), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        partials[group] = sums.a;
        partials[groups + group] = sums.b;
    }
}

@compute @workgroup_size(256)
fn restart_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sa = ds_norm(ds_add(sa, to_ds(partials[k]), one), one);
        sb = ds_norm(ds_add(sb, to_ds(partials[groups + k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        let rz = to_ds(sums.a);
        let rr = to_ds(sums.b);
        let bn2 = scalar(1u);
        store_scalar(0u, rz);
        store_scalar(2u, Ds(0.0, 0.0));
        store_scalar(3u, Ds(0.0, 0.0));
        let res2 = ds_div(rr, bn2, one);
        store_scalar(4u, res2);
        let done = ds_le(res2, to_ds(params.tol2));
        control[0] = select(0u, 1u, done);
    }
}

// Exact residual at a chunk boundary, without disturbing the CG recurrence.
@compute @workgroup_size(256)
fn verify_apply(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sum = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        let i = i32(k % nx);
        let rem = k / nx;
        let j = i32(rem % ny);
        let kz = i32(rem / ny);
        let ax = stencil_at(i, j, kz, true);
        var rv = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            rv = ds_norm(ds_sub(to_ds(b[k]), ax, one), one);
        }
        sum = ds_norm(ds_add(sum, ds_mul(rv, rv), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        partials[group] = sums.a;
    }
}

@compute @workgroup_size(256)
fn verify_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sum = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sum = ds_norm(ds_add(sum, to_ds(partials[k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        let res2 = ds_div(to_ds(sums.a), scalar(1u), one);
        store_scalar(6u, res2);
        control[1] = select(0u, 1u, ds_le(res2, to_ds(params.tol2)));
    }
}

// Evaluates `ap = A p` and the two dot products `p . ap` and `r . r`.
@compute @workgroup_size(256)
fn apply_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        let i = i32(k % nx);
        let rem = k / nx;
        let j = i32(rem % ny);
        let kz = i32(rem / ny);
        let apv = stencil_at(i, j, kz, false);
        ap[k] = from_ds(apv);
        let pv = to_ds(p[k]);
        let rv = to_ds(r[k]);
        sa = ds_norm(ds_add(sa, ds_mul(pv, apv), one), one);
        sb = ds_norm(ds_add(sb, ds_mul(rv, rv), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        partials[group] = sums.a;
        partials[groups + group] = sums.b;
    }
}

@compute @workgroup_size(256)
fn apply_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sa = ds_norm(ds_add(sa, to_ds(partials[k]), one), one);
        sb = ds_norm(ds_add(sb, to_ds(partials[groups + k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        let p_ap = to_ds(sums.a);
        let rr = to_ds(sums.b);
        let done = control[0];
        var alpha = Ds(0.0, 0.0);
        if (done == 0u && p_ap.hi + p_ap.lo > 0.0) {
            alpha = ds_div(scalar(0u), p_ap, one);
        }
        store_scalar(2u, alpha);
        let res2 = ds_div(rr, scalar(1u), one);
        store_scalar(4u, res2);
        if (done == 0u && ds_le(res2, to_ds(params.tol2))) {
            control[0] = 1u;
        }
    }
}

// Applies the CG update and the Jacobi preconditioner, accumulating `r . z`
// and `r . r`.
@compute @workgroup_size(256)
fn update_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let alpha = scalar(2u);
    let done = control[0];
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        var rv = to_ds(r[k]);
        if (done == 0u) {
            let pv = to_ds(p[k]);
            let old_x = to_ds(x[k]);
            let delta = ds_mul(alpha, pv);
            let xv = ds_norm(ds_add(old_x, delta, one), one);
            // Kahan residual: what the rounded sum dropped, added to `xc`.
            let lost = ds_add(ds_sub(old_x, xv, one), delta, one);
            let xcv = ds_add(to_ds(xc[k]), lost, one);
            rv = ds_norm(ds_sub(rv, ds_mul(alpha, to_ds(ap[k])), one), one);
            x[k] = from_ds(xv);
            xc[k] = from_ds(xcv);
            r[k] = from_ds(rv);
        }
        var zv = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            zv = ds_norm(ds_mul(rv, to_ds(inv_diag[k])), one);
        }
        z[k] = from_ds(zv);
        sa = ds_norm(ds_add(sa, ds_mul(rv, zv), one), one);
        sb = ds_norm(ds_add(sb, ds_mul(rv, rv), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        partials[group] = sums.a;
        partials[groups + group] = sums.b;
    }
}

@compute @workgroup_size(256)
fn update_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sa = Ds(0.0, 0.0);
    var sb = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sa = ds_norm(ds_add(sa, to_ds(partials[k]), one), one);
        sb = ds_norm(ds_add(sb, to_ds(partials[groups + k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sa, sb);
    if (lid.x == 0u) {
        let rz_new = to_ds(sums.a);
        let rr = to_ds(sums.b);
        let rz_old = scalar(0u);
        let done = control[0];
        var beta = Ds(0.0, 0.0);
        if (done == 0u && rz_old.hi + rz_old.lo > 0.0) {
            beta = ds_div(rz_new, rz_old, one);
        }
        store_scalar(0u, rz_new);
        store_scalar(3u, beta);
        let res2 = ds_div(rr, scalar(1u), one);
        store_scalar(4u, res2);
        if (done == 0u && ds_le(res2, to_ds(params.tol2))) {
            control[0] = 1u;
        }
    }
}

@compute @workgroup_size(256)
fn direction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let one = params.one;
    let beta = scalar(3u);
    let total = params.dims.w;
    let groups = params.flags.w;
    for (var k = gid.x; k < total; k = k + groups * WG) {
        var value = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            value = ds_norm(
                ds_add(to_ds(z[k]), ds_mul(beta, to_ds(p[k])), one),
                one,
            );
        }
        p[k] = from_ds(value);
    }
}

// Subtracts the fluid mean of the pressure potential (zero-mean gauge).
@compute @workgroup_size(256)
fn gauge_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let one = params.one;
    let total = params.dims.w;
    let groups = params.flags.w;
    let group = gid.x / WG;
    var sum = Ds(0.0, 0.0);
    for (var k = gid.x; k < total; k = k + groups * WG) {
        if (fluid[k] != 0u) {
            sum = ds_norm(ds_add(sum, x_at(k), one), one);
        }
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        partials[group] = sums.a;
    }
}

@compute @workgroup_size(256)
fn gauge_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.one;
    let groups = params.flags.w;
    var sum = Ds(0.0, 0.0);
    for (var k = lid.x; k < groups; k = k + WG) {
        sum = ds_norm(ds_add(sum, to_ds(partials[k]), one), one);
    }
    let sums = workgroup_reduce(lid.x, sum, Ds(0.0, 0.0));
    if (lid.x == 0u) {
        if (params.flags3.z == 0u) {
            store_scalar(5u, Ds(0.0, 0.0));
        } else {
            let count = Ds(f32(params.flags3.z), 0.0);
            store_scalar(5u, ds_div(to_ds(sums.a), count, one));
        }
    }
}

@compute @workgroup_size(256)
fn gauge_subtract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let one = params.one;
    let mean = scalar(5u);
    let total = params.dims.w;
    let groups = params.flags.w;
    for (var k = gid.x; k < total; k = k + groups * WG) {
        var value = Ds(0.0, 0.0);
        if (fluid[k] != 0u) {
            value = ds_norm(ds_sub(to_ds(x[k]), mean, one), one);
        }
        x[k] = from_ds(value);
    }
}

// Subtracts the pressure gradient on the staggered x faces:
// `u -= dt * (phi[i] - phi[i-1]) / dx`, keeping every face touching the body
// fixed and the wall/periodic velocity conditions enforced.
@compute @workgroup_size(256)
fn update_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let faces = (nx + 1u) * ny * nz;
    let groups = (faces + WG - 1u) / WG;
    let stride = groups * WG;
    let dt = to_ds(params.dt);
    let inv_dx = to_ds(params.inv_dx);
    for (var k = gid.x; k < faces; k = k + stride) {
        let i = k % (nx + 1u);
        let rem = k / (nx + 1u);
        let j = rem % ny;
        let kz = rem / ny;
        let base = (kz * ny + j) * nx;
        let west_solid = select(
            i > 0u && fluid[base + (i - 1u)] == 0u,
            fluid[base + (nx - 1u)] == 0u,
            i == 0u && params.flags.x != 0u,
        );
        let east_solid = select(
            i < nx && fluid[base + i] == 0u,
            fluid[base] == 0u,
            i == nx && params.flags.x != 0u,
        );
        if (west_solid || east_solid) {
            continue;
        }
        if (i == 0u && params.flags2.x != 0u) {
            velocity_x[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        if (i == nx && params.flags2.y != 0u) {
            velocity_x[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        var west = base;
        if (i == 0u) {
            if (params.flags.x != 0u) {
                west = base + nx - 1u;
            }
        } else {
            west = base + i - 1u;
        }
        var east = base + min(i, nx - 1u);
        if (i == nx) {
            if (params.flags.x != 0u) {
                east = base;
            } else {
                east = base + nx - 1u;
            }
        }
        let dx_pair = ds_add(
            ds_sub(to_ds(x[east]), to_ds(x[west]), one),
            ds_sub(to_ds(xc[east]), to_ds(xc[west]), one),
            one,
        );
        let gradient = ds_mul(dx_pair, inv_dx);
        let updated = ds_norm(
            ds_sub(to_ds(velocity_x[k]), ds_mul(dt, gradient), one),
            one,
        );
        velocity_x[k] = from_ds(updated);
    }
}

// The same update on the y faces.
@compute @workgroup_size(256)
fn update_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let faces = nx * (ny + 1u) * nz;
    let groups = (faces + WG - 1u) / WG;
    let stride = groups * WG;
    let dt = to_ds(params.dt);
    let inv_dy = to_ds(params.inv_dy);
    for (var k = gid.x; k < faces; k = k + stride) {
        let i = k % nx;
        let rem = k / nx;
        let j = rem % (ny + 1u);
        let kz = rem / (ny + 1u);
        let plane = kz * ny;
        let south_solid = select(
            j > 0u && fluid[(plane + j - 1u) * nx + i] == 0u,
            fluid[(plane + ny - 1u) * nx + i] == 0u,
            j == 0u && params.flags.y != 0u,
        );
        let north_solid = select(
            j < ny && fluid[(plane + j) * nx + i] == 0u,
            fluid[plane * nx + i] == 0u,
            j == ny && params.flags.y != 0u,
        );
        if (south_solid || north_solid) {
            continue;
        }
        if (j == 0u && params.flags2.z != 0u) {
            velocity_y[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        if (j == ny && params.flags2.w != 0u) {
            velocity_y[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        var south = (plane + min(j, ny - 1u)) * nx + i;
        if (j == 0u) {
            if (params.flags.y != 0u) {
                south = (plane + ny - 1u) * nx + i;
            }
        } else {
            south = (plane + j - 1u) * nx + i;
        }
        var north = (plane + min(j, ny - 1u)) * nx + i;
        if (j == ny) {
            if (params.flags.y != 0u) {
                north = plane * nx + i;
            } else {
                north = (plane + ny - 1u) * nx + i;
            }
        }
        let dy_pair = ds_add(
            ds_sub(to_ds(x[north]), to_ds(x[south]), one),
            ds_sub(to_ds(xc[north]), to_ds(xc[south]), one),
            one,
        );
        let gradient = ds_mul(dy_pair, inv_dy);
        let updated = ds_norm(
            ds_sub(to_ds(velocity_y[k]), ds_mul(dt, gradient), one),
            one,
        );
        velocity_y[k] = from_ds(updated);
    }
}

// The same update on the z faces.
@compute @workgroup_size(256)
fn update_w(@builtin(global_invocation_id) gid: vec3<u32>) {
    let one = params.one;
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let faces = nx * ny * (nz + 1u);
    let groups = (faces + WG - 1u) / WG;
    let stride = groups * WG;
    let dt = to_ds(params.dt);
    let inv_dz = to_ds(params.inv_dz);
    for (var k = gid.x; k < faces; k = k + stride) {
        let i = k % nx;
        let rem = k / nx;
        let j = rem % ny;
        let kz = rem / ny;
        let back_solid = select(
            kz > 0u && fluid[((kz - 1u) * ny + j) * nx + i] == 0u,
            fluid[((nz - 1u) * ny + j) * nx + i] == 0u,
            kz == 0u && params.flags.z != 0u,
        );
        let front_solid = select(
            kz < nz && fluid[(kz * ny + j) * nx + i] == 0u,
            fluid[j * nx + i] == 0u,
            kz == nz && params.flags.z != 0u,
        );
        if (back_solid || front_solid) {
            continue;
        }
        if (kz == 0u && params.flags3.x != 0u) {
            velocity_z[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        if (kz == nz && params.flags3.y != 0u) {
            velocity_z[k] = vec2<f32>(0.0, 0.0);
            continue;
        }
        var back = (min(kz, nz - 1u) * ny + j) * nx + i;
        if (kz == 0u) {
            if (params.flags.z != 0u) {
                back = ((nz - 1u) * ny + j) * nx + i;
            }
        } else {
            back = ((kz - 1u) * ny + j) * nx + i;
        }
        var front = (min(kz, nz - 1u) * ny + j) * nx + i;
        if (kz == nz) {
            if (params.flags.z != 0u) {
                front = j * nx + i;
            } else {
                front = ((nz - 1u) * ny + j) * nx + i;
            }
        }
        let dz_pair = ds_add(
            ds_sub(to_ds(x[front]), to_ds(x[back]), one),
            ds_sub(to_ds(xc[front]), to_ds(xc[back]), one),
            one,
        );
        let gradient = ds_mul(dz_pair, inv_dz);
        let updated = ds_norm(
            ds_sub(to_ds(velocity_z[k]), ds_mul(dt, gradient), one),
            one,
        );
        velocity_z[k] = from_ds(updated);
    }
}
