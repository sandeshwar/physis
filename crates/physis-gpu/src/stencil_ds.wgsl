// Two-pass double-single five-point stencil.
//
// Pass 1 (`hi_pass`) evaluates `u + alpha * (L + R + U + D - 4u)` in
// double-single arithmetic over the high plane only and writes the pair
// `(hi, lo)` of the result: `hi` is the rounded update, `lo` the residual of
// that high-plane evaluation.
//
// Pass 2 (`lo_pass`) adds the linear contribution of the low plane, which pass 1
// deliberately did not read:
//
//     lo += alpha * (L.lo + R.lo + U.lo + D.lo - 4 u.lo) + u.lo
//
// The two dispatches are ordered by the queue, so no device-wide barrier is
// needed; only pass 1's high plane has to be visible before pass 2 corrects.
//
// Boundary modes: 0 = zero (Dirichlet) halo, 1 = reflective (Neumann), where the
// ghost cell mirrors the adjacent interior cell so the discrete sum is exactly
// conserved.

struct DsParams {
    // (width, height, stride, boundary)
    dims: vec4<u32>,
    // (alpha, one, 0, 0); `one` is exactly 1.0, held at runtime so the
    // compiler cannot fold the error-free transforms' subtractions.
    alpha: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: DsParams;

@group(0) @binding(1)
var<storage, read> src_hi: array<f32>;

@group(0) @binding(2)
var<storage, read> src_lo: array<f32>;

@group(0) @binding(3)
var<storage, read_write> dst_hi: array<f32>;

@group(0) @binding(4)
var<storage, read_write> dst_lo: array<f32>;

// Buffer index of cell (x, y); the halo occupies the first and last row/column.
fn cell_index(x: u32, y: u32) -> u32 {
    return (y + 1u) * params.dims.z + (x + 1u);
}

// Left, right, down and up neighbour indices of cell (x, y).
fn neighbours(x: u32, y: u32) -> vec4<u32> {
    var xs = vec4<i32>(i32(x) - 1, i32(x) + 1, i32(x), i32(x));
    var ys = vec4<i32>(i32(y), i32(y), i32(y) - 1, i32(y) + 1);
    if (params.dims.w == 1u) {
        let max_x = i32(params.dims.x) - 1;
        let max_y = i32(params.dims.y) - 1;
        xs = clamp(xs, vec4<i32>(0), vec4<i32>(max_x));
        ys = clamp(ys, vec4<i32>(0), vec4<i32>(max_y));
    }
    return vec4<u32>(
        cell_index(u32(xs.x), u32(ys.x)),
        cell_index(u32(xs.y), u32(ys.y)),
        cell_index(u32(xs.z), u32(ys.z)),
        cell_index(u32(xs.w), u32(ys.w)),
    );
}

@compute @workgroup_size(8, 8)
fn hi_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }
    let index = cell_index(gid.x, gid.y);
    let n = neighbours(gid.x, gid.y);

    let one = params.alpha.y;
    let centre = ds_from_f32(src_hi[index]);
    let lap_hi = ds_add(
        ds_add(ds_from_f32(src_hi[n.x]), ds_from_f32(src_hi[n.y]), one),
        ds_add(ds_from_f32(src_hi[n.z]), ds_from_f32(src_hi[n.w]), one),
        one,
    );
    // 4u is exact in binary, so this coefficient multiply is exact.
    let stencil_hi = ds_add(lap_hi, ds_mul_f32(centre, -4.0), one);
    let updated = ds_add(centre, ds_mul_f32(stencil_hi, params.alpha.x), one);

    dst_hi[index] = updated.hi;
    dst_lo[index] = updated.lo;
}

@compute @workgroup_size(8, 8)
fn lo_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }
    let index = cell_index(gid.x, gid.y);
    let n = neighbours(gid.x, gid.y);

    let centre_lo = src_lo[index];
    let lap_lo =
        src_lo[n.x] + src_lo[n.y] +
        src_lo[n.z] + src_lo[n.w] -
        4.0 * centre_lo;
    // The residual carried by pass 1 plus the low-plane contribution...
    let residual = dst_lo[index] + params.alpha.x * lap_lo + centre_lo;
    // ...renormalised against the high part so `|lo| <= ulp(hi) / 2` and the pair
    // keeps its full ~48 bits instead of staying a few ulps wide.
    let renorm = ds_quick_two_sum(dst_hi[index], residual, params.alpha.y);
    dst_hi[index] = renorm.x;
    dst_lo[index] = renorm.y;
}
