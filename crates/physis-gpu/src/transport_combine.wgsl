// Picks the fine-bucket result for fine cells and the coarse-bucket result for
// coarse cells, producing the state after one local step.

@group(0) @binding(0)
var<uniform> params: vec4<u32>;

@group(0) @binding(1)
var<storage, read> mask: array<f32>;

@group(0) @binding(2)
var<storage, read> fine: array<vec2<f32>>;

@group(0) @binding(3)
var<storage, read> coarse: array<vec2<f32>>;

@group(0) @binding(4)
var<storage, read_write> out: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.x || gid.y >= params.y) {
        return;
    }
    let stride = params.z;
    let index = (gid.y + 1u) * stride + (gid.x + 1u);
    let result = select(coarse[index], fine[index], mask[index] > 0.5);
    out[index] = vec2<f32>(result.x, result.y);
}
