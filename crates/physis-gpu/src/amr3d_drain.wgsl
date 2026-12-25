// Folds pending coarse–fine register mass into the cells of one level.
//
// The host only calls this when a level has register entries from the finer
// levels' previous substeps, so `slots` is a short list of distinct dense
// level slots and no two invocations touch the same cell.

struct DrainParams {
    // (nx, ny, nz, 0) of the dense level grid, per level.
    dims: array<vec4<u32>, 4>,
    // Slot offset of each level in `values` / `occupancy`, per level.
    offsets: array<vec4<u32>, 4>,
    // (level, used_max_level, configured_max_level, entry count).
    control: vec4<u32>,
    area_dt: vec2<f32>,
    area_sub_dt: vec2<f32>,
    inv_volume: vec2<f32>,
    velocity_x: vec2<f32>,
    velocity_y: vec2<f32>,
    velocity_z: vec2<f32>,
    one: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: DrainParams;
@group(0) @binding(1) var<storage, read_write> values: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> drain_slots: array<u32>;
@group(0) @binding(3) var<storage, read> drain_mass: array<vec2<f32>>;

@compute @workgroup_size(64)
fn drain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.control.w) {
        return;
    }
    let slot = drain_slots[idx];
    let add = Ds(drain_mass[idx].x, drain_mass[idx].y);
    let cur = Ds(values[slot].x, values[slot].y);
    let next = ds_add(cur, add, params.one.x);
    let rr = ds_two_sum(next.hi, next.lo, params.one.x);
    values[slot] = vec2<f32>(rr.x, rr.y);
}
