// Domain-boundary bookkeeping for the tiled transport layout.
//
// Mirrors `transport_balance.wgsl`: sums the outward time-averaged flux
// through the global domain edges into the two double-single totals (in, out)
// so the host ledger sees the same numbers the dense solver reports. The
// global edge faces sit on the outer bricks' baked-in halos in the packed tile
// layout, so this pass reads them at their tile-local slots.

struct BalanceParams {
    // (tiled_width, tiled_height, tiled_stride, slot)
    dims: vec4<u32>,
    // (tile_w, tile_h, halo, bricks_x)
    tiles: vec4<u32>,
    // (global_nx, global_ny, side_x, side_y)
    domain: vec4<u32>,
    // (dx, dy, unused, one)
    geom: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: BalanceParams;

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

fn slot(tx: u32, ty: u32) -> u32 {
    return (ty + 1u) * params.dims.z + (tx + 1u);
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
    let nx = params.domain.x;
    let ny = params.domain.y;
    let bricks_x = params.tiles.w;
    let side_x = params.domain.z;
    let side_y = params.domain.w;
    let tile_w = params.tiles.x;
    let tile_h = params.tiles.y;
    let halo = params.tiles.z;
    let last_x = (bricks_x - 1u) * tile_w + halo + side_x;
    let last_y = (params.dims.y / tile_h - 1u) * tile_h + halo + side_y;
    var inflow = Ds(0.0, 0.0);
    var outflow = Ds(0.0, 0.0);

    for (var j = 0u; j < ny; j = j + 1u) {
        let ty = (j / side_y) * tile_h + halo + (j % side_y);
        let left = ds_mul_f32(
            ds_neg(paired(first_x[slot(halo, ty)], second_x[slot(halo, ty)], one)),
            params.geom.y,
        );
        let right = ds_mul_f32(
            paired(first_x[slot(last_x, ty)], second_x[slot(last_x, ty)], one),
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
    for (var i = 0u; i < nx; i = i + 1u) {
        let tx = (i / side_x) * tile_w + halo + (i % side_x);
        let bottom = ds_mul_f32(
            ds_neg(paired(first_y[slot(tx, halo)], second_y[slot(tx, halo)], one)),
            params.geom.x,
        );
        let top = ds_mul_f32(
            paired(first_y[slot(tx, last_y)], second_y[slot(tx, last_y)], one),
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