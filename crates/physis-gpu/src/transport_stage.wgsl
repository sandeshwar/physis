// Fused fine stage: face fluxes and the masked update in one dispatch.
//
// Each workgroup owns an 8x8 tile of cells. It first computes the nine x faces
// and nine y faces that its cells need into workgroup memory, then a workgroup
// barrier makes them visible and every thread updates its own cell from the
// staged fluxes. No flux round-trips through global memory are needed for the
// update, so a stage costs one dispatch and one global write per cell instead
// of three dispatches.
//
// Face fluxes are the same expressions as `transport_flux.wgsl` (second-order
// upwind advection, capacity from the upwind cell, harmonically averaged
// conductivity, clamped Neumann walls) evaluated in double-single. The staged
// pair is the same `(hi, lo)` the old separate kernels wrote to global memory,
// so the update is bit-identical to the multi-dispatch path.
//
// Mixed buckets need all faces for the coarse update. Uniform fine buckets
// only need the physical walls for balance. In tiled layouts those walls
// are inset from the edges of the packed plane by the halo width.

struct TransportParams {
    // (nx, ny, stride, (halo << 1) | store_flux)
    dims: vec4<u32>,
    // (dx, dy, dt, one); `one` is exactly 1.0 at runtime.
    geom: vec4<f32>,
    // (u_x, u_y, 1/dx, 1/dy)
    speed: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: TransportParams;

@group(0) @binding(1)
var<storage, read> state: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> capacity: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> conductivity: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> inv_capacity: array<vec2<f32>>;

@group(0) @binding(5)
var<storage, read> mask: array<f32>;

@group(0) @binding(6)
var<storage, read_write> flux_x_out: array<vec2<f32>>;

@group(0) @binding(7)
var<storage, read_write> flux_y_out: array<vec2<f32>>;

@group(0) @binding(8)
var<storage, read_write> out: array<vec2<f32>>;

const TILE: u32 = 8u;
// Nine faces per row over eight rows, and eight faces per column over nine
// rows: one extra face on each axis for the far side of the tile.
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

fn state_at(x: i32, y: i32) -> Ds {
    let value = state[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn capacity_at(x: i32, y: i32) -> Ds {
    let value = capacity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn conductivity_at(x: i32, y: i32) -> Ds {
    let value = conductivity[slot(clamp_x(x), clamp_y(y))];
    return Ds(value.x, value.y);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

// Division to double-single accuracy: one Newton correction on the high parts.
fn ds_div(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = (residual.hi + residual.lo) / b.hi;
    let pair = ds_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

// Harmonic mean of two conductivities; zero when both are zero.
fn harmonic(a: Ds, b: Ds, one: f32) -> Ds {
    let sum = ds_add(a, b, one);
    if (sum.hi <= 0.0) {
        return Ds(0.0, 0.0);
    }
    let numerator = ds_mul_f32(ds_mul(a, b), 2.0);
    return ds_div(numerator, sum, one);
}

fn face_x(i: i32, j: i32, one: f32) -> Ds {
    let speed = params.speed.x;
    let direction = select(1, -1, speed >= 0.0);
    let upstream = select(i, i - 1, speed >= 0.0);
    let near = state_at(upstream, j);
    let far = state_at(upstream + direction, j);
    let phi = ds_sub(ds_mul_f32(near, 1.5), ds_mul_f32(far, 0.5), one);

    let advective = ds_mul(ds_mul_f32(phi, speed), capacity_at(upstream, j));

    let gradient = ds_mul_f32(
        ds_sub(state_at(i, j), state_at(i - 1, j), one),
        params.speed.z,
    );
    let face_k = harmonic(conductivity_at(i - 1, j), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));

    return ds_add(advective, diffusive, one);
}

fn face_y(i: i32, j: i32, one: f32) -> Ds {
    let speed = params.speed.y;
    let direction = select(1, -1, speed >= 0.0);
    let upstream = select(j, j - 1, speed >= 0.0);
    let near = state_at(i, upstream);
    let far = state_at(i, upstream + direction);
    let phi = ds_sub(ds_mul_f32(near, 1.5), ds_mul_f32(far, 0.5), one);

    let advective = ds_mul(ds_mul_f32(phi, speed), capacity_at(i, upstream));

    let gradient = ds_mul_f32(
        ds_sub(state_at(i, j), state_at(i, j - 1), one),
        params.speed.w,
    );
    let face_k = harmonic(conductivity_at(i, j - 1), conductivity_at(i, j), one);
    let diffusive = ds_neg(ds_mul(face_k, gradient));

    return ds_add(advective, diffusive, one);
}

@compute @workgroup_size(8, 8)
fn stage(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let one = params.geom.w;
    let store_flux = (params.dims.w & 1u) != 0u;
    let halo = params.dims.w >> 1u;
    let x0 = gid.x - lid.x;
    let y0 = gid.y - lid.y;
    let tid = lid.y * TILE + lid.x;

    // X faces: stage_x[ly * 9 + lx] is the face left of cell (x0 + lx, y0 + ly).
    for (var t = tid; t < 72u; t = t + 64u) {
        let lx = t % 9u;
        let ly = t / 9u;
        let i = x0 + lx;
        let j = y0 + ly;
        var pair = vec2<f32>(0.0, 0.0);
        if (i <= nx && j < ny) {
            let flux = face_x(i32(i), i32(j), one);
            pair = vec2<f32>(flux.hi, flux.lo);
            // Both neighbouring groups stage a shared face, but only the
            // group on its positive side writes it to global memory.
            if ((lx < TILE || i == nx) && (store_flux || i == halo || i == nx - halo)) {
                flux_x_out[slot(i32(i), i32(j))] = pair;
            }
        }
        stage_x[t] = pair;
    }

    // Y faces: stage_y[ly * 8 + lx] is the face below cell (x0 + lx, y0 + ly).
    for (var t = tid; t < 72u; t = t + 64u) {
        let lx = t % 8u;
        let ly = t / 8u;
        let i = x0 + lx;
        let j = y0 + ly;
        var pair = vec2<f32>(0.0, 0.0);
        if (i < nx && j <= ny) {
            let flux = face_y(i32(i), i32(j), one);
            pair = vec2<f32>(flux.hi, flux.lo);
            if ((ly < TILE || j == ny) && (store_flux || j == halo || j == ny - halo)) {
                flux_y_out[slot(i32(i), i32(j))] = pair;
            }
        }
        stage_y[t] = pair;
    }

    workgroupBarrier();

    let x = x0 + lid.x;
    let y = y0 + lid.y;
    if (x >= nx || y >= ny) {
        return;
    }
    let lx = lid.x;
    let ly = lid.y;
    let flux_east = to_ds(stage_x[ly * 9u + lx + 1u]);
    let flux_west = to_ds(stage_x[ly * 9u + lx]);
    let flux_north = to_ds(stage_y[(ly + 1u) * 8u + lx]);
    let flux_south = to_ds(stage_y[ly * 8u + lx]);
    let divergence = ds_add(
        ds_mul_f32(ds_sub(flux_east, flux_west, one), params.speed.z),
        ds_mul_f32(ds_sub(flux_north, flux_south, one), params.speed.w),
        one,
    );
    let index = slot(i32(x), i32(y));
    let base = to_ds(state[index]);
    let updated = ds_add(
        base,
        ds_mul_f32(ds_mul(divergence, to_ds(inv_capacity[index])), -params.geom.z),
        one,
    );
    var result = base;
    if (mask[index] > 0.5) {
        result = updated;
    }
    out[index] = vec2<f32>(result.hi, result.lo);
}
