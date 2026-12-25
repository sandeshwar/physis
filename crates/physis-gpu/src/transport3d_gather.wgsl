// Ghost-cell gather for the tiled 3D transport layout.
//
// The packed 3D field lays every brick out as a `tile_x x tile_y x tile_z`
// window whose real cells sit `halo` cells inside the window on every side, so
// a brick's stencil never reads a neighbour's storage. This kernel fills each
// brick's halo cells from the real cells of the brick that owns the
// corresponding global cell, clamping at the domain edge so the result matches
// the dense kernel's Neumann walls.
//
// It only writes halo cells and only reads real cells, so the gather has no
// write-after-read hazard and can run in place on the state plane.

struct GatherParams3D {
    // (tiled_width, tiled_height, tiled_depth, tile_x)
    dims: vec4<u32>,
    // (tile_y, tile_z, side_x, side_y)
    tiles: vec4<u32>,
    // (side_z, halo, global_nx, global_ny)
    domain: vec4<u32>,
    // (global_nz, unused, unused, unused)
    extra: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> params: GatherParams3D;

@group(0) @binding(1)
var<storage, read_write> field: array<vec2<f32>>;

fn slot(x: u32, y: u32, z: u32) -> u32 {
    let stride_x = params.dims.x + 2u;
    let stride_y = params.dims.y + 2u;
    return ((z + 1u) * stride_y + (y + 1u)) * stride_x + (x + 1u);
}

@compute @workgroup_size(8, 8, 4)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let td = params.dims.z;
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= tw || y >= th || z >= td) {
        return;
    }

    let tile_x = params.dims.w;
    let tile_y = params.tiles.x;
    let tile_z = params.tiles.y;
    let side_x = params.tiles.z;
    let side_y = params.tiles.w;
    let side_z = params.domain.x;
    let halo = params.domain.y;

    let lx = x % tile_x;
    let ly = y % tile_y;
    let lz = z % tile_z;
    if (lx >= halo && lx < halo + side_x &&
        ly >= halo && ly < halo + side_y &&
        lz >= halo && lz < halo + side_z) {
        return;
    }

    let bx = x / tile_x;
    let by = y / tile_y;
    let bz = z / tile_z;
    let gx = clamp(i32(bx * side_x) + i32(lx) - i32(halo), 0, i32(params.domain.z) - 1);
    let gy = clamp(i32(by * side_y) + i32(ly) - i32(halo), 0, i32(params.domain.w) - 1);
    let gz = clamp(i32(bz * side_z) + i32(lz) - i32(halo), 0, i32(params.extra.x) - 1);
    let ugx = u32(gx);
    let ugy = u32(gy);
    let ugz = u32(gz);
    let source_x = (ugx / side_x) * tile_x + halo + (ugx % side_x);
    let source_y = (ugy / side_y) * tile_y + halo + (ugy % side_y);
    let source_z = (ugz / side_z) * tile_z + halo + (ugz % side_z);
    field[slot(x, y, z)] = field[slot(source_x, source_y, source_z)];
}
