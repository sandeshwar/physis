// 2D five-point stencil over a cell-centred grid with a one-cell halo.
//
// Layout: `index = (y + 1) * stride + (x + 1)` for cell (x, y). Halo cells are
// never written, which applies a zero (Dirichlet) boundary condition.

struct Params {
    width: u32,
    height: u32,
    stride: u32,
    alpha: f32,
};

@group(0) @binding(0)
var<uniform> params: Params;

@group(0) @binding(1)
var<storage, read> src: array<f32>;

@group(0) @binding(2)
var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = (gid.y + 1u) * params.stride + (gid.x + 1u);
    let centre = src[index];
    let neighbours =
        src[index - 1u] + src[index + 1u] +
        src[index - params.stride] + src[index + params.stride];

    dst[index] = centre + params.alpha * (neighbours - 4.0 * centre);
}
