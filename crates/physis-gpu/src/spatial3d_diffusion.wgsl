// Residual-carrying rounded continuum diffusion for the 3D spatial reaction
// solver, on the solver's arbitrary slot graph.
//
// This is the device counterpart of the edge loop in
// `physis_reaction::spatial3d::SpatialSsa3::advance_continuum`: every face
// touching a continuum cell carries the fractional part of
// `D * (c_left - c_right) * dt / h²` in a residual and materialises whole
// molecules, so the molecule ledger stays integer and conservative.
//
// Three dispatches run per step so no atomics are needed:
//
//   1. `edge_flux` computes every positive-axis face from the old counts,
//      writes the carried residual and the integer move for the face.
//   2. `budget_outflows` caps each unpinned slot's combined outgoing moves to
//      its pre-step count and returns any trimmed amount to the face residual.
//      Because each face has at most one sender, slots never race.
//   3. `apply_counts` gathers each slot's six incident moves and updates its
//      counts. Pinned slots never change.
//
// The host precomputes `alpha[k] = D_k * dt / h²` in double-single, so the
// kernel only reads counts, residuals and the slot graph.

struct DiffusionParams {
    // number of slots
    slots: u32,
    // species per slot
    species: u32,
    // runtime 1.0 that keeps `ds_opaque_sub` opaque
    one: f32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: DiffusionParams;
// [slot * species + kind] double-single molecule counts
@group(0) @binding(1) var<storage, read_write> counts: array<vec2<f32>>;
// [(slot * 3 + axis) * species + kind] carried fractional fluxes
@group(0) @binding(2) var<storage, read_write> residuals: array<vec2<f32>>;
// [(slot * 3 + axis) * species + kind] integer moves this step
@group(0) @binding(3) var<storage, read_write> moved: array<vec2<f32>>;
// per-slot flags: bit 0 stochastic, bit 1 pinned
@group(0) @binding(4) var<storage, read> flags: array<u32>;
// [slot * 6 + dir] neighbour slot (+x, -x, +y, -y, +z, -z) or NO_SLOT
@group(0) @binding(5) var<storage, read> neighbours: array<u32>;
// per-species D * dt / h^2
@group(0) @binding(6) var<storage, read> alpha: array<vec2<f32>>;

const NO_SLOT: u32 = 0xFFFFFFFFu;
const STOCHASTIC: u32 = 1u;
const PINNED: u32 = 2u;

fn pack(value: Ds) -> vec2<f32> {
    return vec2<f32>(value.hi, value.lo);
}

fn unpack(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn total(value: Ds) -> f32 {
    return value.hi + value.lo;
}

struct Truncated {
    whole: Ds,
    frac: Ds,
};

fn ds_norm(value: Ds, one: f32) -> Ds {
    let pair = ds_two_sum(value.hi, value.lo, one);
    return Ds(pair.x, pair.y);
}

// Splits `value` into `trunc(value)` and the leftover in (-1, 1). The whole
// part is kept as a double-single pair because the molecule counts run well
// past f32's exact-integer range.
fn ds_trunc_split(value: Ds, one: f32) -> Truncated {
    let canonical = ds_two_sum(value.hi, value.lo, one);
    let base = trunc(canonical.x);
    let remainder_pair = ds_two_sum(ds_opaque_sub(canonical.x, base, one), canonical.y, one);
    let remainder = Ds(remainder_pair.x, remainder_pair.y);
    let extra = trunc(remainder.hi + remainder.lo);
    let whole_pair = ds_two_sum(base, extra, one);
    let whole = Ds(whole_pair.x, whole_pair.y);
    let frac = ds_norm(ds_add(remainder, Ds(-extra, 0.0), one), one);
    return Truncated(whole, frac);
}

@compute @workgroup_size(64)
fn edge_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.slots * params.species) {
        return;
    }
    let slot = index / params.species;
    let kind = index % params.species;
    let one = params.one;
    let here = unpack(counts[index]);
    let here_total = total(here);
    let mine = flags[slot];
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let face = (slot * 3u + axis) * params.species + kind;
        let neighbour = neighbours[slot * 6u + axis * 2u];
        if (neighbour == NO_SLOT) {
            moved[face] = vec2<f32>(0.0, 0.0);
            continue;
        }
        let theirs = flags[neighbour];
        let both_pinned = (mine & PINNED) != 0u && (theirs & PINNED) != 0u;
        let both_stochastic = (mine & STOCHASTIC) != 0u && (theirs & STOCHASTIC) != 0u;
        if (both_pinned || both_stochastic) {
            moved[face] = vec2<f32>(0.0, 0.0);
            continue;
        }
        let there = unpack(counts[neighbour * params.species + kind]);
        let there_total = total(there);
        if (here_total == 0.0 && there_total == 0.0) {
            moved[face] = vec2<f32>(0.0, 0.0);
            continue;
        }
        let delta = ds_mul(ds_sub(here, there, one), unpack(alpha[kind]));
        let carried = ds_add(unpack(residuals[face]), delta, one);
        let split = ds_trunc_split(carried, one);
        var whole = split.whole;
        if (total(whole) > 0.0 && total(whole) > here_total) {
            whole = here;
        } else if (total(whole) < 0.0 && total(whole) < -there_total) {
            whole = ds_neg(there);
        }
        residuals[face] = pack(ds_norm(ds_sub(carried, whole, one), one));
        moved[face] = pack(ds_norm(whole, one));
    }
}

@compute @workgroup_size(64)
fn budget_outflows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.slots * params.species) {
        return;
    }
    let slot = index / params.species;
    let kind = index % params.species;
    if ((flags[slot] & PINNED) != 0u) {
        return;
    }
    let one = params.one;
    let here = ds_norm(unpack(counts[index]), one);
    var outflow = Ds(0.0, 0.0);
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let pos_nb = neighbours[slot * 6u + axis * 2u];
        if (pos_nb != NO_SLOT) {
            let face = (slot * 3u + axis) * params.species + kind;
            let m = ds_norm(unpack(moved[face]), one);
            if (total(m) > 0.0) {
                outflow = ds_norm(ds_add(outflow, m, one), one);
            }
        }
        let neg_nb = neighbours[slot * 6u + axis * 2u + 1u];
        if (neg_nb != NO_SLOT) {
            let face = (neg_nb * 3u + axis) * params.species + kind;
            let m = ds_norm(unpack(moved[face]), one);
            if (total(m) < 0.0) {
                outflow = ds_norm(ds_add(outflow, ds_neg(m), one), one);
            }
        }
    }
    var excess = ds_norm(ds_sub(outflow, here, one), one);
    if (total(excess) <= 0.0) {
        return;
    }
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        if (total(excess) <= 0.0) {
            break;
        }
        let pos_nb = neighbours[slot * 6u + axis * 2u];
        if (pos_nb != NO_SLOT) {
            let face = (slot * 3u + axis) * params.species + kind;
            let m = ds_norm(unpack(moved[face]), one);
            if (total(m) > 0.0) {
                var cut = excess;
                if (total(ds_sub(excess, m, one)) >= 0.0) {
                    cut = m;
                }
                moved[face] = pack(ds_norm(ds_sub(m, cut, one), one));
                residuals[face] = pack(ds_norm(ds_add(unpack(residuals[face]), cut, one), one));
                excess = ds_norm(ds_sub(excess, cut, one), one);
            }
        }
        if (total(excess) <= 0.0) {
            break;
        }
        let neg_nb = neighbours[slot * 6u + axis * 2u + 1u];
        if (neg_nb != NO_SLOT) {
            let face = (neg_nb * 3u + axis) * params.species + kind;
            let m = ds_norm(unpack(moved[face]), one);
            if (total(m) < 0.0) {
                let mag = ds_neg(m);
                var cut = excess;
                if (total(ds_sub(excess, mag, one)) >= 0.0) {
                    cut = mag;
                }
                moved[face] = pack(ds_norm(ds_add(m, cut, one), one));
                residuals[face] = pack(ds_norm(ds_sub(unpack(residuals[face]), cut, one), one));
                excess = ds_norm(ds_sub(excess, cut, one), one);
            }
        }
    }
}

@compute @workgroup_size(64)
fn apply_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.slots * params.species) {
        return;
    }
    let slot = index / params.species;
    let kind = index % params.species;
    if ((flags[slot] & PINNED) != 0u) {
        return;
    }
    let one = params.one;
    var current = unpack(counts[index]);
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let face = (slot * 3u + axis) * params.species + kind;
        current = ds_sub(current, unpack(moved[face]), one);
        let neighbour = neighbours[slot * 6u + axis * 2u + 1u];
        if (neighbour != NO_SLOT) {
            let incoming = (neighbour * 3u + axis) * params.species + kind;
            current = ds_add(current, unpack(moved[incoming]), one);
        }
    }
    if (total(current) < 0.0) {
        current = Ds(0.0, 0.0);
    }
    counts[index] = pack(current);
}
