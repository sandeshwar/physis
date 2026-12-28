// Pointwise reaction step: explicit-Euler diffusion, capillary wall exchange
// and implicit Michaelis-Menten uptake in one double-single dispatch.
//
// This is the device counterpart of the reaction operator split in
// `physis-cli`'s `advance_reaction_step`: with zero velocity, unit capacity and
// a uniform diffusivity the CPU reference's flat flux form reduces to the
// five-point Laplacian with clamped Neumann walls (or a Dirichlet ghost on the
// `x = 0` face when the wall is fixed-concentration), then the capillary wall
// exchange is applied to the wall column (x = 0) using the pre-diffusion value,
// and the implicit Euler Michaelis-Menten root is solved in every region cell.
// Product species are advanced by the same reaction extent and clamped at zero.
//
// Every quantity that depends on the step length is precomputed in double-single
// on the host, so the kernel needs only the two state planes, the product
// planes, the region mask and the running accumulators.

struct ReactionParams {
    // (nx, ny, stride, grid_len)
    dims: vec4<u32>,
    // (1.0, 0, 0, 0); the runtime one keeps `ds_opaque_sub` opaque.
    inv: vec4<f32>,
    // dt * diffusivity / dx^2
    alpha_x: vec2<f32>,
    // dt * diffusivity / dy^2
    alpha_y: vec2<f32>,
    // dy * dt, the face area times the step for the wall exchange
    wall_time_area: vec2<f32>,
    // 2 * diffusivity / dx, the half-cell conductance
    conductance: vec2<f32>,
    permeability: vec2<f32>,
    wall_value: vec2<f32>,
    // 4 * km
    four_km: vec2<f32>,
    // km + dt * stoichiometry * vmax
    a_base: vec2<f32>,
    // -substrate_delta, positive for a consumed substrate
    stoichiometry: vec2<f32>,
    // dx * dy
    volume: vec2<f32>,
    product_count: u32,
    // 1 selects the fixed-concentration (Dirichlet) wall on x = 0, where the
    // finite-permeability exchange is replaced by the ghost-face diffusion.
    dirichlet: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: ReactionParams;
@group(0) @binding(1) var<storage, read> state_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> state_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> products: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> product_deltas: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> region: array<f32>;
@group(0) @binding(6) var<storage, read_write> consumed: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> wall_in: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> wall_out: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> max_change: array<atomic<u32>>;

fn pack(value: Ds) -> vec2<f32> {
    return vec2<f32>(value.hi, value.lo);
}

fn unpack(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(params.dims.x) - 1);
}

fn clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(params.dims.y) - 1);
}

fn state_at(x: i32, y: i32) -> Ds {
    return unpack(state_in[slot(clamp_x(x), clamp_y(y))]);
}

fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    // `ds_add` leaves a cancelled residual in the low word, so renormalise
    // before taking the correction quotient.
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let normalised = ds_two_sum(residual.hi, residual.lo, one);
    let q1 = normalised.x / b.hi;
    let pair = ds_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

fn ds_sqrt(a: Ds, one: f32) -> Ds {
    let canonical = ds_two_sum(a.hi, a.lo, one);
    if (canonical.x <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let norm = Ds(canonical.x, canonical.y);
    // Metal's fast-math `sqrt` can be only 12-bit accurate, so refine twice:
    // each Newton step squares the relative error, reaching double-single
    // accuracy by the second.
    var root = Ds(sqrt(norm.hi), 0.0);
    root = ds_mul_f32(ds_add(root, ds_div(norm, root, one), one), 0.5);
    root = ds_mul_f32(ds_add(root, ds_div(norm, root, one), one), 0.5);
    return root;
}

fn ds_between(value: Ds, low: Ds, high: Ds) -> Ds {
    let total = value.hi + value.lo;
    if (total < low.hi + low.lo) {
        return low;
    }
    if (total > high.hi + high.lo) {
        return high;
    }
    return value;
}

fn ds_positive(value: Ds) -> Ds {
    if (value.hi + value.lo < 0.0) {
        return Ds(0.0, 0.0);
    }
    return value;
}

fn record_wall_exchange(y: i32, exchanged: Ds, one: f32) {
    if (exchanged.hi + exchanged.lo >= 0.0) {
        wall_in[u32(y)] = pack(ds_add(unpack(wall_in[u32(y)]), exchanged, one));
    } else {
        wall_out[u32(y)] = pack(ds_add(unpack(wall_out[u32(y)]), ds_neg(exchanged), one));
    }
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= nx || y >= ny) {
        return;
    }
    let one = params.inv.x;
    let idx = slot(x, y);
    let old = unpack(state_in[idx]);

    // Explicit Euler diffusion with clamped Neumann walls. A fixed-concentration
    // wall puts the prescribed value on the x = 0 face, so its ghost is
    // `2 * wall - old`; the boundary diffusive flux then comes straight out of
    // the Laplacian below.
    let alpha_x = params.alpha_x;
    let alpha_y = params.alpha_y;
    var west = state_at(x - 1, y);
    if (x == 0 && params.dirichlet != 0u) {
        let outside = unpack(params.wall_value);
        west = ds_sub(ds_mul_f32(outside, 2.0), old, one);
    }
    let laplacian_x = ds_sub(
        ds_add(west, state_at(x + 1, y), one),
        ds_mul_f32(old, 2.0),
        one,
    );
    let laplacian_y = ds_sub(
        ds_add(state_at(x, y - 1), state_at(x, y + 1), one),
        ds_mul_f32(old, 2.0),
        one,
    );
    var value = ds_add(
        old,
        ds_add(
            ds_mul(laplacian_x, Ds(alpha_x.x, alpha_x.y)),
            ds_mul(laplacian_y, Ds(alpha_y.x, alpha_y.y)),
            one,
        ),
        one,
    );

    // Capillary wall exchange on the x = 0 column, using the pre-diffusion
    // inside value. The finite-permeability exchange is in series with the
    // half-cell conductance; the fixed-concentration wall already entered the
    // Laplacian through the ghost, so only its boundary ledger is accumulated.
    if (x == 0) {
        let conductance = unpack(params.conductance);
        let outside = unpack(params.wall_value);
        if (params.dirichlet != 0u) {
            let exchanged = ds_mul(
                ds_mul(conductance, ds_sub(outside, old, one)),
                unpack(params.wall_time_area),
            );
            record_wall_exchange(y, exchanged, one);
        } else {
            let permeability = unpack(params.permeability);
            if (permeability.hi + permeability.lo > 0.0) {
                let face = ds_div(
                    ds_add(ds_mul(conductance, old), ds_mul(permeability, outside), one),
                    ds_add(conductance, permeability, one),
                    one,
                );
                let flux = ds_mul(permeability, ds_sub(outside, face, one));
                let exchanged = ds_mul(flux, unpack(params.wall_time_area));
                value = ds_add(value, ds_div(exchanged, unpack(params.volume), one), one);
                record_wall_exchange(y, exchanged, one);
            }
        }
    }

    var substrate = value;
    if (region[idx] > 0.5 && value.hi + value.lo > 0.0) {
        // Implicit Euler for dc/dt = -n Vmax c / (Km + c): the positive root
        // of (c_new - c)(Km + c_new) + n Vmax dt c_new = 0.
        let a = ds_sub(unpack(params.a_base), value, one);
        let discriminant = ds_add(
            ds_mul(a, a),
            ds_mul(unpack(params.four_km), value),
            one,
        );
        let root = ds_sqrt(discriminant, one);
        // When `a > 0`, rationalise the root to avoid the cancellation in
        // `root - a`: 0.5 (root - a) = 2 Km c / (root + a).
        var candidate = Ds(0.0, 0.0);
        if (a.hi + a.lo > 0.0) {
            candidate = ds_div(
                ds_mul(
                    ds_mul_f32(unpack(params.four_km), 0.5),
                    value,
                ),
                ds_add(root, a, one),
                one,
            );
        } else {
            candidate = ds_mul_f32(ds_add(ds_neg(a), root, one), 0.5);
        }
        let updated = ds_between(candidate, Ds(0.0, 0.0), value);
        let removed = ds_sub(value, updated, one);
        consumed[u32(y) * params.dims.x + u32(x)] = pack(ds_add(
            unpack(consumed[u32(y) * params.dims.x + u32(x)]),
            ds_mul(removed, unpack(params.volume)),
            one,
        ));
        let extent = ds_div(removed, unpack(params.stoichiometry), one);
        substrate = updated;
        for (var p = 0u; p < params.product_count; p = p + 1u) {
            let plane = p * params.dims.w + idx;
            let current = unpack(products[plane]);
            let delta = unpack(product_deltas[p]);
            let changed = ds_positive(ds_add(current, ds_mul(extent, delta), one));
            products[plane] = pack(changed);
        }
    }

    state_out[idx] = pack(substrate);

    if (region[idx] > 0.5) {
        let change = ds_sub(substrate, old, one);
        let magnitude = abs(change.hi + change.lo);
        if (magnitude > 0.0) {
            atomicMax(&max_change[0], bitcast<u32>(magnitude));
        }
    }
}
