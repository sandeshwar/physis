// 2D adaptive-brick advection and diffusion sweep, in double-single.
//
// This is the device counterpart of `physis_space::refine::Patch::step_level`.
// The host owns the quadtree, the split/merge decisions and the coarse–fine
// register bookkeeping; this kernel only advances one refinement level over
// the dense level views uploaded by the host.
//
// Coordinates are fixed point in units of 1/8 of the finest (max-level) cell.
// A level-`lv` cell is `8 << (max_level - lv)` units wide, so a face probe
// `face ± 1` always lands strictly inside the adjacent cell and every cell
// boundary falls on an integer unit. A face walks its neighbour spans from the
// lower end: a coarser-or-equal neighbour covers one span, and the walk stops
// when a finer cell owns the rest of the face (matching the CPU sweep).
//
// `step` reads the snapshot `values` and writes `out` (the host copies the
// level's slice back into `values` before the next level runs). Faces that
// hand flux to a coarser cell are written to `reg_slots` / `reg_values`; the
// host adds them to the patch's coarse–fine register. `drain` folds pending
// register mass back into the cells of a level before that level steps.

struct LevelOffsets {
    values: u32,
    cells: u32,
    // Diffusivity divided by the center distance to this neighbour level.
    diffusion: vec2<f32>,
};

struct AmrParams {
    // (nx, ny, 0, 0) of the dense level grid, per level.
    dims: array<vec4<u32>, 4>,
    // Slot offset of each level in `values` / `occupancy`, per level.
    offsets: array<LevelOffsets, 4>,
    // (level, used_max_level, configured_max_level, cell count).
    control: vec4<u32>,
    // One fixed-point unit times `dt` as a double-single pair.
    unit_dt: vec2<f32>,
    // 1 / h^2 as a double-single pair.
    inv_area: vec2<f32>,
    velocity_x: vec2<f32>,
    velocity_y: vec2<f32>,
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

fn level_dims(lv: u32) -> vec2<i32> {
    let d = params.dims[lv];
    return vec2<i32>(i32(d.x), i32(d.y));
}

fn cell_size_units(lv: u32) -> i32 {
    return i32(8u << (params.control.z - lv));
}

fn slot_of(lv: u32, g: vec2<i32>) -> u32 {
    let d = level_dims(lv);
    return params.offsets[lv].values + u32(g.y * d.x + g.x);
}

// (level, gx, gy) of the cell that owns `p`, searched coarsest first.
fn lookup(p: vec2<i32>) -> vec3<i32> {
    for (var lv: u32 = 0u; lv <= params.control.y; lv = lv + 1u) {
        let s = cell_size_units(lv);
        let g = vec2<i32>(floor_div(p.x, s), floor_div(p.y, s));
        let d = level_dims(lv);
        if (g.x >= 0 && g.x < d.x && g.y >= 0 && g.y < d.y) {
            let slot = slot_of(lv, g);
            if (occupancy[slot] != 0u) {
                return vec3<i32>(i32(lv), g.x, g.y);
            }
        }
    }
    return vec3<i32>(-1, 0, 0);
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
    let diffusion = params.offsets[level].diffusion;
    let diffusing = diffusion.x != 0.0 || diffusion.y != 0.0;
    let lx = i32(local % u32(d.x));
    let ly = i32(local / u32(d.x));
    let self_val = Ds(values[slot].x, values[slot].y);
    let s = cell_size_units(level);
    let one = params.one.x;
    let inv_area = to_ds(params.inv_area);
    let unit_dt = to_ds(params.unit_dt);
    var origin = array<i32, 2>(lx * s, ly * s);
    var delta = Ds(0.0, 0.0);

    for (var fi: u32 = 0u; fi < 4u; fi = fi + 1u) {
        // Only fine levels have register storage and can transfer to a
        // coarser neighbour. Level zero may have more cells than the buffer.
        if (level > 0u) {
            reg_slots[idx * 4u + fi] = 0u;
            reg_values[idx * 4u + fi] = vec2<f32>(0.0, 0.0);
        }
        let axis = i32(fi / 2u);
        let sign = select(-1, 1, fi % 2u == 0u);
        var vel: Ds;
        if (axis == 0) {
            vel = to_ds(params.velocity_x);
        } else {
            vel = to_ds(params.velocity_y);
        }
        if (!diffusing && vel.hi == 0.0 && vel.lo == 0.0) {
            continue;
        }
        let b = 1 - axis;
        let face = origin[axis] + select(0, s, sign > 0);
        let seg_lo = origin[b];
        let seg_hi = seg_lo + s;
        let self_upwind = (vel.hi > 0.0) == (sign > 0);
        let subs = 1u << (params.control.z - level);

        var pos = seg_lo;
        for (var span: u32 = 0u; span < subs; span = span + 1u) {
            if (pos >= seg_hi) {
                break;
            }
            var probe = array<i32, 2>(origin[0], origin[1]);
            probe[axis] = face + sign;
            probe[b] = pos + 1;
            let nb = lookup(vec2<i32>(probe[0], probe[1]));
            if (nb.x < 0 || nb.x > i32(level)) {
                break;
            }
            let nb_size = cell_size_units(u32(nb.x));
            let nb_tangent = select(nb.z, nb.y, b == 0);
            let edge = (nb_tangent + 1) * nb_size;
            let end = min(edge, seg_hi);
            if (end <= pos) {
                break;
            }
            let nb_slot = slot_of(u32(nb.x), vec2<i32>(nb.y, nb.z));
            let other = Ds(values[nb_slot].x, values[nb_slot].y);
            var upwind = other;
            if (self_upwind) {
                upwind = self_val;
            }
            var flux = ds_mul(vel, upwind);
            if (sign < 0) {
                flux = ds_neg(flux);
            }
            if (diffusing) {
                let coefficient = to_ds(params.offsets[u32(nb.x)].diffusion);
                let jump = ds_sub(self_val, other, one);
                flux = ds_add(flux, ds_mul(coefficient, jump), one);
            }
            var transfer = ds_mul_f32(ds_mul(flux, unit_dt), f32(end - pos));
            var received = transfer;
            if (arrayLength(&materials) > 1u) {
                let a = slot_of(0u, vec2<i32>(lx, ly) / i32(1u << level));
                let b_slot = slot_of(0u, nb.yz / i32(1u << u32(nb.x)));
                let amounts = heat_transfer(a, b_slot, level, u32(nb.x), ds_sub(self_val, other, one),
                                            ds_mul_f32(unit_dt, f32(end - pos)), one);
                transfer = to_ds(amounts.xy);
                received = to_ds(amounts.zw);
            }
            delta = ds_sub(delta, ds_mul(transfer, inv_area), one);
            if (nb.x < i32(level)) {
                let entry = idx * 4u + fi;
                if (reg_slots[entry] == 0u) {
                    reg_slots[entry] = nb_slot + 1u;
                    reg_values[entry] = vec2<f32>(received.hi, received.lo);
                } else if (reg_slots[entry] == nb_slot + 1u) {
                    let prev = Ds(reg_values[entry].x, reg_values[entry].y);
                    let sum = ds_add(prev, received, one);
                    reg_values[entry] = vec2<f32>(sum.hi, sum.lo);
                }
            }
            pos = end;
        }
    }

    let next = ds_add(self_val, delta, one);
    let rr = ds_two_sum(next.hi, next.lo, one);
    out[slot] = vec2<f32>(rr.x, rr.y);
}
