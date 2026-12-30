// 3D adaptive-brick upwind advection and diffusion, in double-single.
//
// This is the device counterpart of `physis-discir::amr3d::Patch3D::step_level`.
// The host owns the octree, the split/merge decisions and the coarse–fine
// register bookkeeping; this kernel only advances one refinement level over the
// dense level views uploaded by the host.
//
// Coordinates are fixed point in units of 1/8 of the finest (max-level) cell.
// A level-`lv` cell is `8 << (max_level - lv)` units wide, so a face probe
// `face ± 1` always lands strictly inside the adjacent cell and the
// sub-probe centres of a partially refined face land on integer units. The
// octree alignment means a coarser face covers the whole face of a finer cell,
// so a coarse neighbour is always found by the fast path and sub-probes only
// ever meet equal-or-finer cells.
//
// `step` reads the snapshot `values` and writes `out` (the host copies the
// level's slice back into `values` before the next level runs). Faces that
// hand flux to a coarser cell are written to `reg_slots` / `reg_values`; the
// host adds them to the patch's coarse–fine register. `drain` folds pending
// register mass back into the cells of a level before that level steps.

struct LevelOffsets {
    values: u32,
    cells: u32,
    // Diffusivity divided by centre spacing to this neighbour level.
    diffusion: vec2<f32>,
};

struct AmrParams {
    // (nx, ny, nz, 0) of the dense level grid, per level.
    dims: array<vec4<u32>, 4>,
    offsets: array<LevelOffsets, 4>,
    // (level, used_max_level, configured_max_level, cell count).
    control: vec4<u32>,
    // Fast-path (h^2 * dt) as a double-single pair.
    area_dt: vec2<f32>,
    // Sub-probe (step^2 * dt) as a double-single pair.
    area_sub_dt: vec2<f32>,
    // 1 / h^3 as a double-single pair.
    inv_volume: vec2<f32>,
    velocity_x: vec2<f32>,
    velocity_y: vec2<f32>,
    velocity_z: vec2<f32>,
    // (1.0, 0.0) at runtime; lights up `ds_opaque_sub`.
    one: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: AmrParams;
@group(0) @binding(1) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> occupancy: array<u32>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> reg_slots: array<u32>;
@group(0) @binding(6) var<storage, read_write> reg_values: array<vec2<f32>>;

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn floor_div(a: i32, b: i32) -> i32 {
    if (a >= 0) {
        return a / b;
    }
    return -((-a + b - 1) / b);
}

fn level_dims(lv: u32) -> vec3<i32> {
    let d = params.dims[lv];
    return vec3<i32>(i32(d.x), i32(d.y), i32(d.z));
}

fn cell_size_units(lv: u32) -> i32 {
    return i32(8u << (params.control.z - lv));
}

fn slot_of(lv: u32, g: vec3<i32>) -> u32 {
    let d = level_dims(lv);
    return params.offsets[lv].values + u32((g.z * d.y + g.y) * d.x + g.x);
}

// Positive flux leaves this cell. Only advection needs the face sign:
// diffusion always carries mass from higher to lower concentration.
fn face_flux(value: Ds, other: Ds, velocity: Ds, sign: i32, nb_level: u32) -> Ds {
    var upwind = other;
    if ((velocity.hi > 0.0) == (sign > 0)) {
        upwind = value;
    }
    var flux = ds_mul(velocity, upwind);
    if (sign < 0) {
        flux = ds_neg(flux);
    }
    let coefficient = to_ds(params.offsets[nb_level].diffusion);
    if (coefficient.hi != 0.0 || coefficient.lo != 0.0) {
        let difference = ds_sub(value, other, params.one.x);
        flux = ds_add(flux, ds_mul(coefficient, difference), params.one.x);
    }
    return flux;
}

// (level, gx, gy, gz) of the cell that owns `p`, searched coarsest first.
fn lookup(p: vec3<i32>) -> vec4<i32> {
    for (var lv: u32 = 0u; lv <= params.control.y; lv = lv + 1u) {
        let s = cell_size_units(lv);
        let g = vec3<i32>(floor_div(p.x, s), floor_div(p.y, s), floor_div(p.z, s));
        let d = level_dims(lv);
        if (g.x >= 0 && g.x < d.x && g.y >= 0 && g.y < d.y && g.z >= 0 && g.z < d.z) {
            let slot = slot_of(lv, g);
            if (occupancy[slot] != 0u) {
                return vec4<i32>(i32(lv), g.x, g.y, g.z);
            }
        }
    }
    return vec4<i32>(-1, 0, 0, 0);
}

fn covers_face(nb: vec4<i32>, b: i32, c: i32, b0: i32, b1: i32, c0: i32, c1: i32) -> bool {
    let s = cell_size_units(u32(nb.x));
    let gb = select(select(nb.w, nb.z, b == 1), nb.y, b == 0);
    let gc = select(select(nb.w, nb.z, c == 1), nb.y, c == 0);
    return gb * s <= b0 && (gb + 1) * s >= b1 && gc * s <= c0 && (gc + 1) * s >= c1;
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.control.w) {
        return;
    }
    let level = params.control.x;
    let slot = cells[params.offsets[level].cells + idx];
    let d = level_dims(level);
    let local = slot - params.offsets[level].values;
    let dx = u32(d.x);
    let lx = i32(local % dx);
    let ly = i32((local / dx) % u32(d.y));
    let lz = i32(local / (dx * u32(d.y)));
    let self_val = Ds(values[slot].x, values[slot].y);
    let s = cell_size_units(level);
    var origin = array<i32, 3>(lx * s, ly * s, lz * s);
    var delta = Ds(0.0, 0.0);
    let one = params.one.x;
    let diffusion = params.offsets[level].diffusion;

    for (var fi: u32 = 0u; fi < 6u; fi = fi + 1u) {
        if (level > 0u) {
            reg_slots[idx * 6u + fi] = 0u;
            reg_values[idx * 6u + fi] = vec2<f32>(0.0, 0.0);
        }
        let axis = i32(fi / 2u);
        let sign = select(-1, 1, fi % 2u == 0u);
        var vel: Ds;
        if (axis == 0) {
            vel = Ds(params.velocity_x.x, params.velocity_x.y);
        } else if (axis == 1) {
            vel = Ds(params.velocity_y.x, params.velocity_y.y);
        } else {
            vel = Ds(params.velocity_z.x, params.velocity_z.y);
        }
        if (vel.hi == 0.0 && vel.lo == 0.0 && diffusion.x == 0.0 && diffusion.y == 0.0) {
            continue;
        }
        var b = 0;
        var c = 1;
        if (axis == 0) {
            b = 1;
            c = 2;
        } else if (axis == 1) {
            b = 0;
            c = 2;
        }
        let face = origin[axis] + select(0, s, sign > 0);
        let tb0 = origin[b];
        let tb1 = tb0 + s;
        let tc0 = origin[c];
        let tc1 = tc0 + s;
        let inv_volume = to_ds(params.inv_volume);

        var centre = array<i32, 3>(origin[0], origin[1], origin[2]);
        centre[axis] = face + sign;
        centre[b] = tb0 + s / 2;
        centre[c] = tc0 + s / 2;
        let nb = lookup(vec3<i32>(centre[0], centre[1], centre[2]));
        if (nb.x >= 0 && nb.x <= i32(level)
            && covers_face(nb, b, c, tb0, tb1, tc0, tc1)) {
            let nb_slot = slot_of(u32(nb.x), vec3<i32>(nb.y, nb.z, nb.w));
            let other = Ds(values[nb_slot].x, values[nb_slot].y);
            let flux = face_flux(self_val, other, vel, sign, u32(nb.x));
            var transfer = ds_mul(flux, to_ds(params.area_dt));
            var received = transfer;
            if (arrayLength(&materials) > 1u) {
                let a = slot_of(0u, vec3<i32>(lx, ly, lz) / i32(1u << level));
                let b_slot = slot_of(0u, nb.yzw / i32(1u << u32(nb.x)));
                let amounts = heat_transfer(a, b_slot, level, u32(nb.x), ds_sub(self_val, other, one),
                                            to_ds(params.area_dt), one);
                transfer = to_ds(amounts.xy);
                received = to_ds(amounts.zw);
            }
            delta = ds_sub(delta, ds_mul(transfer, inv_volume), one);
            if (nb.x < i32(level)) {
                reg_slots[idx * 6u + fi] = nb_slot + 1u;
                reg_values[idx * 6u + fi] = vec2<f32>(received.hi, received.lo);
            }
            continue;
        }

        let subs = 1u << (params.control.z - level);
        for (var sb: u32 = 0u; sb < subs; sb = sb + 1u) {
            for (var sc: u32 = 0u; sc < subs; sc = sc + 1u) {
                var p = array<i32, 3>(origin[0], origin[1], origin[2]);
                p[axis] = face + sign;
                p[b] = tb0 + i32(sb) * 8 + 4;
                p[c] = tc0 + i32(sc) * 8 + 4;
                let nb2 = lookup(vec3<i32>(p[0], p[1], p[2]));
                if (nb2.x < 0 || nb2.x > i32(level)) {
                    continue;
                }
                let nb2_slot = slot_of(u32(nb2.x), vec3<i32>(nb2.y, nb2.z, nb2.w));
                let other2 = Ds(values[nb2_slot].x, values[nb2_slot].y);
                let flux2 = face_flux(self_val, other2, vel, sign, u32(nb2.x));
                let transfer2 = ds_mul(flux2, to_ds(params.area_sub_dt));
                delta = ds_sub(delta, ds_mul(transfer2, inv_volume), one);
            }
        }
    }

    let next = ds_add(self_val, delta, one);
    let rr = ds_two_sum(next.hi, next.lo, one);
    out[slot] = vec2<f32>(rr.x, rr.y);
}
