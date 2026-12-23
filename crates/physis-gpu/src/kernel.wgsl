// 2D five-point stencil over a cell-centred grid with a one-cell halo.
//
// Layout: `index = (y + 1) * stride + (x + 1)` for cell (x, y). With
// `boundary = 0` (Dirichlet) halo cells are never written, which applies a zero
// boundary condition; with `boundary = 1` (reflective) the ghost cell mirrors the
// adjacent interior cell so the discrete sum is exactly conserved.

struct Params {
    // (width, height, stride, boundary)
    dims: vec4<u32>,
    // (alpha, 0, 0, 0)
    alpha: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: Params;

@group(0) @binding(1)
var<storage, read> src: array<f32>;

@group(0) @binding(2)
var<storage, read_write> dst: array<f32>;

fn neighbours(x: u32, y: u32) -> vec4<u32> {
    var xs = vec4<i32>(i32(x) - 1, i32(x) + 1, i32(x), i32(x));
    var ys = vec4<i32>(i32(y), i32(y), i32(y) - 1, i32(y) + 1);
    if (params.dims.w == 1u) {
        let max_x = i32(params.dims.x) - 1;
        let max_y = i32(params.dims.y) - 1;
        xs = clamp(xs, vec4<i32>(0), vec4<i32>(max_x));
        ys = clamp(ys, vec4<i32>(0), vec4<i32>(max_y));
    }
    let stride = params.dims.z;
    return vec4<u32>(
        (u32(ys.x) + 1u) * stride + (u32(xs.x) + 1u),
        (u32(ys.y) + 1u) * stride + (u32(xs.y) + 1u),
        (u32(ys.z) + 1u) * stride + (u32(xs.z) + 1u),
        (u32(ys.w) + 1u) * stride + (u32(xs.w) + 1u),
    );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }

    let index = (gid.y + 1u) * params.dims.z + (gid.x + 1u);
    let n = neighbours(gid.x, gid.y);
    let centre = src[index];
    let neighbours_sum = src[n.x] + src[n.y] + src[n.z] + src[n.w];

    dst[index] = centre + params.alpha.x * (neighbours_sum - 4.0 * centre);
}
