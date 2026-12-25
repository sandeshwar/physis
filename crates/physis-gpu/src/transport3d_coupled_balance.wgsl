// Boundary bookkeeping for the coupled 3D transport step.
//
// Sums the outward flux through every face of the six walls into two
// double-single totals (in, out), matching `FaceFluxes3D::boundary_balance` on
// the CPU: for Euler the wall flux is `F(state)`, for Heun it is the
// time-averaged `0.5 * (F(state) + F(predicted))`. The host multiplies the
// totals by the step length, exactly like `ConservationLedger3D::account_flux`.
//
// This is the staggered-velocity twin of `transport3d_balance.wgsl`: the face
// speeds come from the three flat face arrays, and the upwind reconstruction
// uses the same direction-consistent convention as the stage kernel.

struct CoupledBalanceParams3D {
    // (nx, ny, nz, slot: index of this step's pair in the totals ring)
    dims: vec4<u32>,
    // (stride_x, stride_y, scheme, time)
    shape: vec4<u32>,
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    pad0: vec2<f32>,
    pad1: vec2<f32>,
    pad2: vec2<f32>,
    pad3: vec2<f32>,
    pad4: vec2<f32>,
    area_x: vec2<f32>,
    area_y: vec2<f32>,
    area_z: vec2<f32>,
    pad5: vec2<f32>,
    // Boundary codes: 0 = Neumann, 1 = Dirichlet, 2 = periodic.
    // `bc_xy` holds (left, right, bottom, top); `bc_z` holds (back, front).
    bc_xy: vec4<u32>,
    bc_z: vec4<u32>,
    // Double-single wall values for (left, right), (bottom, top), (back, front).
    wall_x: vec4<f32>,
    wall_y: vec4<f32>,
    wall_z: vec4<f32>,
    // `one` is exactly 1.0 at runtime.
    control: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: CoupledBalanceParams3D;

@group(0) @binding(1)
var<storage, read> base: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> predicted: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> conductivity: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> velocity_x: array<vec2<f32>>;

@group(0) @binding(6)
var<storage, read> velocity_y: array<vec2<f32>>;

@group(0) @binding(7)
var<storage, read> velocity_z: array<vec2<f32>>;

// (in.hi, in.lo, out.hi, out.lo) for every step of a batch, selected by
// `params.dims.w`.
@group(0) @binding(8)
var<storage, read_write> totals: array<vec2<f32>>;

const THREADS: u32 = 256u;
var<workgroup> inflow_scratch: array<Ds, THREADS>;
var<workgroup> outflow_scratch: array<Ds, THREADS>;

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

fn state_at(which: u32, x: i32, y: i32, z: i32, one: f32) -> Ds {
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let nz = i32(params.dims.z);
    let rx = resolve_axis(x, nx, params.bc_xy.x, params.bc_xy.y);
    let ry = resolve_axis(y, ny, params.bc_xy.z, params.bc_xy.w);
    let rz = resolve_axis(z, nz, params.bc_z.x, params.bc_z.y);
    let ix = clamp(rx, 0, nx - 1);
    let iy = clamp(ry, 0, ny - 1);
    let iz = clamp(rz, 0, nz - 1);
    let index = slot(ix, iy, iz);
    let raw = select(base[index], predicted[index], which == 1u);
    var value = Ds(raw.x, raw.y);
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

fn face_x(which: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_x_at(i, j, k);
    let upstream = non_negative(speed);
    let near_i = select(i, i - 1, upstream);
    var phi = state_at(which, near_i, j, k, one);
    if (params.shape.z == 1u) {
        let far_i = select(i + 1, i - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, far_i, j, k, one), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_i = select(i + 1, i - 2, upstream);
        let down_i = select(i - 1, i, upstream);
        phi = limited_upwind_face(
            state_at(which, near_i, j, k, one),
            state_at(which, far_i, j, k, one),
            state_at(which, down_i, j, k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(near_i, j, k));
    let gradient = ds_mul(
        ds_sub(state_at(which, i, j, k, one), state_at(which, i - 1, j, k, one), one),
        inv_dx(),
    );
    let face_k = harmonic(conductivity_at(i - 1, j, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn face_y(which: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_y_at(i, j, k);
    let upstream = non_negative(speed);
    let near_j = select(j, j - 1, upstream);
    var phi = state_at(which, i, near_j, k, one);
    if (params.shape.z == 1u) {
        let far_j = select(j + 1, j - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, i, far_j, k, one), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_j = select(j + 1, j - 2, upstream);
        let down_j = select(j - 1, j, upstream);
        phi = limited_upwind_face(
            state_at(which, i, near_j, k, one),
            state_at(which, i, far_j, k, one),
            state_at(which, i, down_j, k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, near_j, k));
    let gradient = ds_mul(
        ds_sub(state_at(which, i, j, k, one), state_at(which, i, j - 1, k, one), one),
        inv_dy(),
    );
    let face_k = harmonic(conductivity_at(i, j - 1, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn face_z(which: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_z_at(i, j, k);
    let upstream = non_negative(speed);
    let near_k = select(k, k - 1, upstream);
    var phi = state_at(which, i, j, near_k, one);
    if (params.shape.z == 1u) {
        let far_k = select(k + 1, k - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, i, j, far_k, one), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_k = select(k + 1, k - 2, upstream);
        let down_k = select(k - 1, k, upstream);
        phi = limited_upwind_face(
            state_at(which, i, j, near_k, one),
            state_at(which, i, j, far_k, one),
            state_at(which, i, j, down_k, one),
            one,
        );
    }
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, j, near_k));
    let gradient = ds_mul(
        ds_sub(state_at(which, i, j, k, one), state_at(which, i, j, k - 1, one), one),
        inv_dz(),
    );
    let face_k = harmonic(conductivity_at(i, j, k - 1), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

// The wall flux the update applied: `F1` for Euler, `0.5 * (F1 + F2)` for Heun.
fn wall_flux(axis: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    var flux = Ds(0.0, 0.0);
    if (axis == 0u) {
        flux = face_x(0u, i, j, k, one);
    } else if (axis == 1u) {
        flux = face_y(0u, i, j, k, one);
    } else {
        flux = face_z(0u, i, j, k, one);
    }
    if (params.shape.w == 1u) {
        var second = Ds(0.0, 0.0);
        if (axis == 0u) {
            second = face_x(1u, i, j, k, one);
        } else if (axis == 1u) {
            second = face_y(1u, i, j, k, one);
        } else {
            second = face_z(1u, i, j, k, one);
        }
        flux = ds_mul_f32(ds_add(flux, second, one), 0.5);
    }
    return flux;
}

fn record(outward: Ds, inflow: ptr<function, Ds>, outflow: ptr<function, Ds>, one: f32) {
    if (outward.hi + outward.lo >= 0.0) {
        *outflow = ds_add(*outflow, outward, one);
    } else {
        *inflow = ds_add(*inflow, ds_neg(outward), one);
    }
}

@compute @workgroup_size(256)
fn balance(@builtin(local_invocation_id) lid: vec3<u32>) {
    let one = params.control.x;
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let nz = i32(params.dims.z);
    let area_x = Ds(params.area_x.x, params.area_x.y);
    let area_y = Ds(params.area_y.x, params.area_y.y);
    let area_z = Ds(params.area_z.x, params.area_z.y);
    let wall_x = u32(ny) * u32(nz);
    let wall_y = u32(nx) * u32(nz);
    let wall_z = u32(nx) * u32(ny);
    let x_span = 2u * wall_x;
    let y_span = x_span + 2u * wall_y;
    let total = y_span + 2u * wall_z;

    var inflow = Ds(0.0, 0.0);
    var outflow = Ds(0.0, 0.0);
    for (var f = lid.x; f < total; f = f + THREADS) {
        var outward = Ds(0.0, 0.0);
        if (f < x_span) {
            let side = f / wall_x;
            let rest = f % wall_x;
            let j = i32(rest / u32(nz));
            let k = i32(rest % u32(nz));
            let i = select(nx, 0, side == 0u);
            let flux = ds_mul(wall_flux(0u, i, j, k, one), area_x);
            if (side == 0u) {
                outward = ds_neg(flux);
            } else {
                outward = flux;
            }
        } else if (f < y_span) {
            let local = f - x_span;
            let side = local / wall_y;
            let rest = local % wall_y;
            let i = i32(rest / u32(nz));
            let k = i32(rest % u32(nz));
            let j = select(ny, 0, side == 0u);
            let flux = ds_mul(wall_flux(1u, i, j, k, one), area_y);
            if (side == 0u) {
                outward = ds_neg(flux);
            } else {
                outward = flux;
            }
        } else {
            let local = f - y_span;
            let side = local / wall_z;
            let rest = local % wall_z;
            let i = i32(rest / u32(ny));
            let j = i32(rest % u32(ny));
            let k = select(nz, 0, side == 0u);
            let flux = ds_mul(wall_flux(2u, i, j, k, one), area_z);
            if (side == 0u) {
                outward = ds_neg(flux);
            } else {
                outward = flux;
            }
        }
        record(outward, &inflow, &outflow, one);
    }

    inflow_scratch[lid.x] = inflow;
    outflow_scratch[lid.x] = outflow;
    workgroupBarrier();
    for (var stride = THREADS / 2u; stride > 0u; stride = stride / 2u) {
        if (lid.x < stride) {
            inflow_scratch[lid.x] = ds_add(inflow_scratch[lid.x], inflow_scratch[lid.x + stride], one);
            outflow_scratch[lid.x] = ds_add(outflow_scratch[lid.x], outflow_scratch[lid.x + stride], one);
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        totals[2u * params.dims.w] = vec2<f32>(inflow_scratch[0].hi, inflow_scratch[0].lo);
        totals[2u * params.dims.w + 1u] = vec2<f32>(outflow_scratch[0].hi, outflow_scratch[0].lo);
    }
}