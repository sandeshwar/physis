// Domain-boundary bookkeeping for the tiled 3D transport layout.
//
// Mirrors `transport3d_balance.wgsl`: it sums the outward time-averaged flux
// through the six global domain walls into the two double-single totals
// (in, out) so the host ledger sees the same numbers the dense solver reports.
// Each global wall face maps onto the packed window coordinate of the brick
// that owns it; the packed halo cells already hold the clamped extra-domain
// values, so the dense wall stencil reproduces the Neumann wall flux exactly.

struct BalanceParams3DTiled {
    // (global_nx, global_ny, global_nz, slot)
    dims: vec4<u32>,
    // (packed_stride_x, packed_stride_y, scheme, time)
    shape: vec4<u32>,
    // (packed_width, packed_height, packed_depth, tile_x)
    tiled: vec4<u32>,
    // (tile_y, tile_z, side_x, side_y)
    tiles: vec4<u32>,
    // (side_z, halo, bricks_x, bricks_y)
    bricks: vec4<u32>,
    // (bricks_z, unused, unused, unused)
    extra: vec4<u32>,
    inv_dx: vec2<f32>,
    inv_dy: vec2<f32>,
    inv_dz: vec2<f32>,
    pad0: vec2<f32>,
    u_x: vec2<f32>,
    u_y: vec2<f32>,
    u_z: vec2<f32>,
    pad1: vec2<f32>,
    area_x: vec2<f32>,
    area_y: vec2<f32>,
    area_z: vec2<f32>,
    pad2: vec2<f32>,
    // `one` is exactly 1.0 at runtime.
    control: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: BalanceParams3DTiled;

@group(0) @binding(1)
var<storage, read> base: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> predicted: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> conductivity: array<vec2<f32>>;

// (in.hi, in.lo, out.hi, out.lo) for every step of a batch, selected by
// `params.dims.w`.
@group(0) @binding(5)
var<storage, read_write> totals: array<vec2<f32>>;

const THREADS: u32 = 256u;
var<workgroup> inflow_scratch: array<Ds, THREADS>;
var<workgroup> outflow_scratch: array<Ds, THREADS>;

fn slot(x: i32, y: i32, z: i32) -> u32 {
    return ((u32(z) + 1u) * params.shape.y + (u32(y) + 1u)) * params.shape.x + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn state_at(which: u32, x: i32, y: i32, z: i32) -> Ds {
    let index = slot(x, y, z);
    let raw = select(base[index], predicted[index], which == 1u);
    return Ds(raw.x, raw.y);
}

fn capacity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(capacity[slot(x, y, z)]);
}

fn conductivity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(conductivity[slot(x, y, z)]);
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
    let speed = speed_x();
    let upstream = non_negative(speed);
    let near_i = select(i, i - 1, upstream);
    var phi = state_at(which, near_i, j, k);
    if (params.shape.z == 1u) {
        let far_i = select(i + 1, i - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, far_i, j, k), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_i = select(i + 1, i - 2, upstream);
        let down_i = select(i - 1, i, upstream);
        phi = limited_upwind_face(
            state_at(which, near_i, j, k),
            state_at(which, far_i, j, k),
            state_at(which, down_i, j, k),
            one,
        );
    }
    let upstream_i = select(i, i - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(upstream_i, j, k));
    let gradient = ds_sub(state_at(which, i, j, k), state_at(which, i - 1, j, k), one);
    let face_k = harmonic(conductivity_at(i - 1, j, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dx())));
    return ds_add(advective, diffusive, one);
}

fn face_y(which: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_y();
    let upstream = non_negative(speed);
    let near_j = select(j, j - 1, upstream);
    var phi = state_at(which, i, near_j, k);
    if (params.shape.z == 1u) {
        let far_j = select(j + 1, j - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, i, far_j, k), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_j = select(j + 1, j - 2, upstream);
        let down_j = select(j - 1, j, upstream);
        phi = limited_upwind_face(
            state_at(which, i, near_j, k),
            state_at(which, i, far_j, k),
            state_at(which, i, down_j, k),
            one,
        );
    }
    let upstream_j = select(j, j - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, upstream_j, k));
    let gradient = ds_sub(state_at(which, i, j, k), state_at(which, i, j - 1, k), one);
    let face_k = harmonic(conductivity_at(i, j - 1, k), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dy())));
    return ds_add(advective, diffusive, one);
}

fn face_z(which: u32, i: i32, j: i32, k: i32, one: f32) -> Ds {
    let speed = speed_z();
    let upstream = non_negative(speed);
    let near_k = select(k, k - 1, upstream);
    var phi = state_at(which, i, j, near_k);
    if (params.shape.z == 1u) {
        let far_k = select(k + 1, k - 2, upstream);
        phi = ds_sub(ds_mul_f32(phi, 1.5), ds_mul_f32(state_at(which, i, j, far_k), 0.5), one);
    } else if (params.shape.z == 2u) {
        let far_k = select(k + 1, k - 2, upstream);
        let down_k = select(k - 1, k, upstream);
        phi = limited_upwind_face(
            state_at(which, i, j, near_k),
            state_at(which, i, j, far_k),
            state_at(which, i, j, down_k),
            one,
        );
    }
    let upstream_k = select(k, k - 1, upstream);
    let advective = ds_mul(ds_mul(phi, speed), capacity_at(i, j, upstream_k));
    let gradient = ds_sub(state_at(which, i, j, k), state_at(which, i, j, k - 1), one);
    let face_k = harmonic(conductivity_at(i, j, k - 1), conductivity_at(i, j, k), one);
    let diffusive = ds_neg(ds_mul(face_k, ds_mul(gradient, inv_dz())));
    return ds_add(advective, diffusive, one);
}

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

// Maps a global cell or face coordinate onto the packed window coordinate of
// the brick that owns it. A face at the high domain edge maps onto the last
// brick's high-side halo cell.
fn packed_coord(g: i32, side: u32, tile: u32, bricks: u32, halo: u32) -> i32 {
    if (g <= 0) {
        return i32(halo);
    }
    let total = i32(side) * i32(bricks);
    if (g >= total) {
        return i32(bricks - 1u) * i32(tile) + i32(halo) + i32(side);
    }
    let brick = g / i32(side);
    let local = g - brick * i32(side);
    return brick * i32(tile) + i32(halo) + local;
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
    let side_x = params.tiles.z;
    let side_y = params.tiles.w;
    let side_z = params.bricks.x;
    let tile_x = params.tiled.w;
    let tile_y = params.tiles.x;
    let tile_z = params.tiles.y;
    let bricks_x = params.bricks.z;
    let bricks_y = params.bricks.w;
    let bricks_z = params.extra.x;
    let halo = params.bricks.y;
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
            let pi = packed_coord(i, side_x, tile_x, bricks_x, halo);
            let pj = packed_coord(j, side_y, tile_y, bricks_y, halo);
            let pk = packed_coord(k, side_z, tile_z, bricks_z, halo);
            let flux = ds_mul(wall_flux(0u, pi, pj, pk, one), area_x);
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
            let pi = packed_coord(i, side_x, tile_x, bricks_x, halo);
            let pj = packed_coord(j, side_y, tile_y, bricks_y, halo);
            let pk = packed_coord(k, side_z, tile_z, bricks_z, halo);
            let flux = ds_mul(wall_flux(1u, pi, pj, pk, one), area_y);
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
            let pi = packed_coord(i, side_x, tile_x, bricks_x, halo);
            let pj = packed_coord(j, side_y, tile_y, bricks_y, halo);
            let pk = packed_coord(k, side_z, tile_z, bricks_z, halo);
            let flux = ds_mul(wall_flux(2u, pi, pj, pk, one), area_z);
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
