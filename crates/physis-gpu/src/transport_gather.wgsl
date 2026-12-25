// Ghost-cell gather for the tiled transport layout.
//
// The tiled state plane packs every brick into one rectangular field: brick
// `(bx, by)` occupies a `tile_w x tile_h` window whose real cells sit `halo`
// cells inside the window, so a brick's stencil never reads a neighbour's
// storage. This kernel fills each brick's halo cells from the real cells of the
// brick that owns the corresponding global cell, clamping at the domain edge so
// the result matches the dense kernel's `clamp` Neumann walls.
//
// It only writes halo cells and only reads real cells, so the gather has no
// write-after-read hazard and can run in place on the state plane.

struct GatherParams {
    // (tiled_width, tiled_height, tiled_stride, tile_w)
    dims: vec4<u32>,
    // (tile_h, side_x, side_y, halo)
    tiles: vec4<u32>,
    // (global_nx, global_ny, unused, unused)
    domain: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> params: GatherParams;

@group(0) @binding(1)
var<storage, read_write> state: array<vec2<f32>>;

fn slot(x: u32, y: u32) -> u32 {
    return (y + 1u) * params.dims.z + (x + 1u);
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let tile_w = params.dims.w;
    let tile_h = params.tiles.x;
    let side_x = params.tiles.y;
    let side_y = params.tiles.z;
    let halo = params.tiles.w;
    let nx = i32(params.domain.x);
    let ny = i32(params.domain.y);

    let x = gid.x;
    let y = gid.y;
    if (x >= tw || y >= th) {
        return;
    }

    let lx = x % tile_w;
    let ly = y % tile_h;
    if (lx >= halo && lx < halo + side_x && ly >= halo && ly < halo + side_y) {
        return;
    }

    let bx = x / tile_w;
    let by = y / tile_h;
    let gx = clamp(i32(bx * side_x) + i32(lx) - i32(halo), 0, nx - 1);
    let gy = clamp(i32(by * side_y) + i32(ly) - i32(halo), 0, ny - 1);
    let ugx = u32(gx);
    let ugy = u32(gy);
    let source_x = (ugx / side_x) * tile_w + halo + (ugx % side_x);
    let source_y = (ugy / side_y) * tile_h + halo + (ugy % side_y);
    state[slot(x, y)] = state[slot(source_x, source_y)];
}