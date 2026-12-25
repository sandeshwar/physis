// Coupled thermal step: minmod-limited second-order upwind advection from a
// staggered (x-face, y-face) velocity field, capacity from the upwind cell,
// harmonically averaged conductivity `k = capacity * diffusivity` and Heun
// (two-stage) time integration. This is `physis-discir`'s coupled thermal model
// (`flow.thermal_model`, `AdvectionScheme::LimitedSecondOrderUpwind`,
// `TimeScheme::Heun`) with Neumann walls: every far cell read clamps into the
// interior, the ghost value the CPU reference mirrors at a wall.
//
// Stage 1 computes the face fluxes of the base state into workgroup memory,
// writes the wall faces of that flux to `flux_first` for the balance pass, and
// writes `base - dt * div(F1) / capacity` to `out`.
//
// Stage 2 recomputes `F1` from `base` and `F2` from `predicted`, stages the
// time-averaged flux `0.5 * (F1 + F2)`, writes the wall faces of `F2` to
// `flux_second`, and writes `base - dt * div(0.5 * (F1 + F2)) / capacity` to
// `out`. The balance kernel averages the two wall planes again, so the audit
// sees the same time-averaged flux the update applied.

struct CoupledParams {
    // (nx, ny, stride, unused)
    dims: vec4<u32>,
    // (dx, dy, 0, 1) as f32, for reference only
    geom: vec4<f32>,
    // Double-single (hi, lo) scalars so spacing and dt keep f64 precision.
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    dt: vec2<f32>,
    one: f32,
    pad: f32,
};

@group(0) @binding(0)
var<uniform> params: CoupledParams;

@group(0) @binding(1)
var<storage, read> base: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> predicted: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> conductivity: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> inv_capacity: array<vec2<f32>>;

// Staggered face velocities, flat and halo-free:
// `velocity_x[j * (nx + 1) + i]` for `i in 0..=nx, j in 0..ny`,
// `velocity_y[j * nx + i]` for `i in 0..nx, j in 0..=ny`.
@group(0) @binding(6)
var<storage, read> velocity_x: array<vec2<f32>>;

@group(0) @binding(7)
var<storage, read> velocity_y: array<vec2<f32>>;

@group(0) @binding(8)
var<storage, read_write> flux_first_x: array<vec2<f32>>;

@group(0) @binding(9)
var<storage, read_write> flux_first_y: array<vec2<f32>>;

@group(0) @binding(10)
var<storage, read_write> flux_second_x: array<vec2<f32>>;

@group(0) @binding(11)
var<storage, read_write> flux_second_y: array<vec2<f32>>;

@group(0) @binding(12)
var<storage, read_write> out: array<vec2<f32>>;

const TILE: u32 = 8u;
var<workgroup> stage_x: array<vec2<f32>, 72>;
var<workgroup> stage_y: array<vec2<f32>, 72>;

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(params.dims.x) - 1);
}

fn clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(params.dims.y) - 1);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn inv_dx() -> Ds {
    return Ds(params.inv_dx.x, params.inv_dx.y);
}

fn inv_dy() -> Ds {
    return Ds(params.inv_dy.x, params.inv_dy.y);
}

fn step_dt() -> Ds {
    return Ds(params.dt.x, params.dt.y);
}

// Division to double-single accuracy: one Newton correction on the high parts.
// The residual can have cancelled high parts (for example when `a` and `b * q0`
// are both large and nearly equal), in which case the correction lives entirely
// in `residual.lo`; add the pair's parts before dividing.
fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = (residual.hi + residual.lo) / b.hi;
    let pair = ds_quick_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

fn harmonic(a: Ds, b: Ds, one: f32) -> Ds {
    let sum = ds_add(a, b, one);
    if (sum.hi <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let numerator = ds_mul_f32(ds_mul(a, b), 2.0);
    return ds_div(numerator, sum, one);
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

fn state_at(which: u32, x: i32, y: i32) -> Ds {
    let index = slot(clamp_x(x), clamp_y(y));
    let raw = select(base[index], predicted[index], which == 1u);
    return Ds(raw.x, raw.y);
}

fn capacity_at(x: i32, y: i32) -> Ds {
    let value = capacity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn conductivity_at(x: i32, y: i32) -> Ds {
    let value = conductivity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn speed_x_at(i: i32, j: i32) -> Ds {
    let index = u32(j) * (params.dims.x + 1u) + u32(i);
    let value = velocity_x[index];
    return Ds(value.x, value.y);
}

fn speed_y_at(i: i32, j: i32) -> Ds {
    let index = u32(j) * params.dims.x + u32(i);
    let value = velocity_y[index];
    return Ds(value.x, value.y);
}

fn face_x(which: u32, i: i32, j: i32) -> Ds {
    let one = params.one;
    let speed = speed_x_at(i, j);
    let positive = speed.hi + speed.lo >= 0.0;
    let upstream = select(i, i - 1, positive);
    let far = select(i + 1, i - 2, positive);
    let downstream = select(i - 1, i, positive);
    let phi = limited_upwind_face(
        state_at(which, upstream, j),
        state_at(which, far, j),
        state_at(which, downstream, j),
        one,
    );
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(upstream, j));
    let gradient = ds_mul(
        ds_sub(state_at(which, i, j), state_at(which, i - 1, j), one),
        inv_dx(),
    );
    let face_k = harmonic(conductivity_at(i - 1, j), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn face_y(which: u32, i: i32, j: i32) -> Ds {
    let one = params.one;
    let speed = speed_y_at(i, j);
    let positive = speed.hi + speed.lo >= 0.0;
    let upstream = select(j, j - 1, positive);
    let far = select(j + 1, j - 2, positive);
    let downstream = select(j - 1, j, positive);
    let phi = limited_upwind_face(
        state_at(which, i, upstream),
        state_at(which, i, far),
        state_at(which, i, downstream),
        one,
    );
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, upstream));
    let gradient = ds_mul(
        ds_sub(state_at(which, i, j), state_at(which, i, j - 1), one),
        inv_dy(),
    );
    let face_k = harmonic(conductivity_at(i, j - 1), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));
    return ds_add(advective, diffusive, one);
}

fn average(a: Ds, b: Ds) -> Ds {
    return ds_mul_f32(ds_add(a, b, params.one), 0.5);
}

fn stage_faces(stage: u32, x0: u32, y0: u32, tid: u32) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    for (var t = tid; t < 72u; t = t + 64u) {
        let lx = t % 9u;
        let ly = t / 9u;
        let i = x0 + lx;
        let j = y0 + ly;
        var pair = vec2<f32>(0.0, 0.0);
        if (i <= nx && j < ny) {
            let f1 = face_x(0u, i32(i), i32(j));
            if (stage == 0u) {
                if (i == 0u || i == nx) {
                    flux_first_x[slot(i32(i), i32(j))] = vec2<f32>(f1.hi, f1.lo);
                }
                pair = vec2<f32>(f1.hi, f1.lo);
            } else {
                let f2 = face_x(1u, i32(i), i32(j));
                if (i == 0u || i == nx) {
                    flux_second_x[slot(i32(i), i32(j))] = vec2<f32>(f2.hi, f2.lo);
                }
                let avg = average(f1, f2);
                pair = vec2<f32>(avg.hi, avg.lo);
            }
        }
        stage_x[t] = pair;
    }

    for (var t = tid; t < 72u; t = t + 64u) {
        let lx = t % 8u;
        let ly = t / 8u;
        let i = x0 + lx;
        let j = y0 + ly;
        var pair = vec2<f32>(0.0, 0.0);
        if (i < nx && j <= ny) {
            let f1 = face_y(0u, i32(i), i32(j));
            if (stage == 0u) {
                if (j == 0u || j == ny) {
                    flux_first_y[slot(i32(i), i32(j))] = vec2<f32>(f1.hi, f1.lo);
                }
                pair = vec2<f32>(f1.hi, f1.lo);
            } else {
                let f2 = face_y(1u, i32(i), i32(j));
                if (j == 0u || j == ny) {
                    flux_second_y[slot(i32(i), i32(j))] = vec2<f32>(f2.hi, f2.lo);
                }
                let avg = average(f1, f2);
                pair = vec2<f32>(avg.hi, avg.lo);
            }
        }
        stage_y[t] = pair;
    }
}

fn staged_update(x: u32, y: u32, lx: u32, ly: u32) -> vec2<f32> {
    let one = params.one;
    let flux_east = to_ds(stage_x[ly * 9u + lx + 1u]);
    let flux_west = to_ds(stage_x[ly * 9u + lx]);
    let flux_north = to_ds(stage_y[(ly + 1u) * 8u + lx]);
    let flux_south = to_ds(stage_y[ly * 8u + lx]);
    let divergence = ds_add(
        ds_mul(ds_sub(flux_east, flux_west, one), inv_dx()),
        ds_mul(ds_sub(flux_north, flux_south, one), inv_dy()),
        one,
    );
    let index = slot(i32(x), i32(y));
    let start = to_ds(base[index]);
    let rate = ds_mul(divergence, to_ds(inv_capacity[index]));
    let updated = ds_sub(start, ds_mul(rate, step_dt()), one);
    return vec2<f32>(updated.hi, updated.lo);
}

@compute @workgroup_size(8, 8)
fn stage1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let x0 = gid.x - lid.x;
    let y0 = gid.y - lid.y;
    let tid = lid.y * TILE + lid.x;
    stage_faces(0u, x0, y0, tid);
    workgroupBarrier();
    let x = x0 + lid.x;
    let y = y0 + lid.y;
    if (x >= params.dims.x || y >= params.dims.y) {
        return;
    }
    out[slot(i32(x), i32(y))] = staged_update(x, y, lid.x, lid.y);
}

@compute @workgroup_size(8, 8)
fn stage2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let x0 = gid.x - lid.x;
    let y0 = gid.y - lid.y;
    let tid = lid.y * TILE + lid.x;
    stage_faces(1u, x0, y0, tid);
    workgroupBarrier();
    let x = x0 + lid.x;
    let y = y0 + lid.y;
    if (x >= params.dims.x || y >= params.dims.y) {
        return;
    }
    out[slot(i32(x), i32(y))] = staged_update(x, y, lid.x, lid.y);
}