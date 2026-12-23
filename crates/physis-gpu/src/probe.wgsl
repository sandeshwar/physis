// Conformance probe for the double-single primitives.
//
// For every input pair `(a, b)` writes the raw `(hi, lo)` results of the
// error-free transforms so the host can check them against `f64`.

struct ProbeParams {
    count: u32,
    // Exactly 1.0 at runtime; keeps the error-free transforms opaque.
    one: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0)
var<uniform> params: ProbeParams;

@group(0) @binding(1)
var<storage, read> pairs: array<f32>;

@group(0) @binding(2)
var<storage, read_write> results: array<f32>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.count) {
        return;
    }
    let a = pairs[2u * gid.x];
    let b = pairs[2u * gid.x + 1u];

    let one = params.one;
    let sum = ds_two_sum(a, b, one);
    let quick = ds_quick_two_sum(a, b, one);
    let prod = ds_two_prod(a, b);
    let added = ds_add(ds_from_f32(a), ds_from_f32(b), one);
    let scaled = ds_mul_f32(ds_from_f32(a), b);

    let base = 10u * gid.x;
    results[base] = sum.x;
    results[base + 1u] = sum.y;
    results[base + 2u] = quick.x;
    results[base + 3u] = quick.y;
    results[base + 4u] = prod.x;
    results[base + 5u] = prod.y;
    results[base + 6u] = added.hi;
    results[base + 7u] = added.lo;
    results[base + 8u] = scaled.hi;
    results[base + 9u] = scaled.lo;
}
