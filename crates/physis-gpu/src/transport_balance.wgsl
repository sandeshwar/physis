// Boundary bookkeeping for the local step: sums the outward time-averaged flux
// through every domain edge into two double-single totals (in, out), so the
// host ledger can apply `(final - initial) - (in - out)` exactly like the CPU
// reference does for its closed or driven domain.

struct TransportParams {
    // (nx, ny, stride, slot); `slot` selects this step's pair in the totals ring.
    dims: vec4<u32>,
    // (dx, dy, dt, one)
    geom: vec4<f32>,
    // unused
    speed: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: TransportParams;

@group(0) @binding(1)
var<storage, read> first_x: array<vec2<f32>>;

@group(0) @binding(2)
var<storage, read> first_y: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> second_x: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read> second_y: array<vec2<f32>>;

// (in.hi, in.lo, out.hi, out.lo) for every step of a batch, selected by
// `params.dims.w`.
@group(0) @binding(5)
var<storage, read_write> totals: array<vec2<f32>>;

fn slot(x: i32, y: i32) -> u32 {
    return (u32(y) + 1u) * params.dims.z + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

fn paired(first: vec2<f32>, second: vec2<f32>, one: f32) -> Ds {
    return ds_mul_f32(ds_add(to_ds(first), to_ds(second), one), 0.5);
}

@compute @workgroup_size(1)
fn balance() {
    let one = params.geom.w;
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    var inflow = Ds(0.0, 0.0);
    var outflow = Ds(0.0, 0.0);

    for (var j = 0; j < ny; j = j + 1) {
        let left = ds_mul_f32(
            ds_neg(paired(first_x[slot(0, j)], second_x[slot(0, j)], one)),
            params.geom.y,
        );
        let right = ds_mul_f32(
            paired(first_x[slot(nx, j)], second_x[slot(nx, j)], one),
            params.geom.y,
        );
        if (left.hi + left.lo >= 0.0) {
            outflow = ds_add(outflow, left, one);
        } else {
            inflow = ds_add(inflow, ds_neg(left), one);
        }
        if (right.hi + right.lo >= 0.0) {
            outflow = ds_add(outflow, right, one);
        } else {
            inflow = ds_add(inflow, ds_neg(right), one);
        }
    }
    for (var i = 0; i < nx; i = i + 1) {
        let bottom = ds_mul_f32(
            ds_neg(paired(first_y[slot(i, 0)], second_y[slot(i, 0)], one)),
            params.geom.x,
        );
        let top = ds_mul_f32(
            paired(first_y[slot(i, ny)], second_y[slot(i, ny)], one),
            params.geom.x,
        );
        if (bottom.hi + bottom.lo >= 0.0) {
            outflow = ds_add(outflow, bottom, one);
        } else {
            inflow = ds_add(inflow, ds_neg(bottom), one);
        }
        if (top.hi + top.lo >= 0.0) {
            outflow = ds_add(outflow, top, one);
        } else {
            inflow = ds_add(inflow, ds_neg(top), one);
        }
    }

    totals[2u * params.dims.w] = vec2<f32>(inflow.hi, inflow.lo);
    totals[2u * params.dims.w + 1u] = vec2<f32>(outflow.hi, outflow.lo);
}
