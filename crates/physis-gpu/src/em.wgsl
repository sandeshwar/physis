// Periodic Yee curls, one invocation per cell. E and cB share units (V/m).
// Each dispatch writes only its local sample in one field and reads neighbors
// exclusively from the other field. The dispatch boundary orders the curls.
struct Parameters {
    size: vec3<u32>,
    cells: u32,
    courant_hi: f32,
    courant_lo: f32,
    one: f32,
    pad: f32,
}

struct Field {
    x: Ds,
    y: Ds,
    z: Ds,
}

@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read_write> e: array<Field>;
@group(0) @binding(2) var<storage, read_write> cb: array<Field>;
@group(0) @binding(3) var<storage, read> electric_factor: array<Field>;

fn neighbor(i: u32, stride: u32, n: u32, forward: bool) -> u32 {
    let j = i / stride % n;
    if forward {
        return select(i + stride, i - stride * (n - 1u), j + 1u == n);
    }
    return select(i - stride, i + stride * (n - 1u), j == 0u);
}

fn neighbors(i: u32, forward: bool) -> vec3<u32> {
    return vec3<u32>(
        neighbor(i, 1u, p.size.x, forward),
        neighbor(i, p.size.x, p.size.y, forward),
        neighbor(i, p.size.x * p.size.y, p.size.z, forward),
    );
}

fn sub(a: Ds, b: Ds) -> Ds {
    return ds_sub(a, b, p.one);
}

// This is dx times curl+ for forward neighbors, minus dx times curl-
// for backward neighbors, so both updates below use subtraction.
fn curl(base: Field, x: Field, y: Field, z: Field) -> Field {
    return Field(
        sub(sub(y.z, base.z), sub(z.y, base.y)),
        sub(sub(z.x, base.x), sub(x.z, base.z)),
        sub(sub(x.y, base.y), sub(y.x, base.x)),
    );
}

fn update(old: Ds, factor: Ds, derivative: Ds) -> Ds {
    let next = sub(old, ds_mul(factor, derivative));
    let pair = ds_two_sum(next.hi, next.lo, p.one);
    return Ds(pair.x, pair.y);
}

// Faraday: cB(t+dt/2) = cB(t-dt/2) - c dt curl+ E(t).
@compute @workgroup_size(128)
fn faraday(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.cells { return; }
    let n = neighbors(i, true);
    let d = curl(e[i], e[n.x], e[n.y], e[n.z]);
    let v = cb[i];
    let k = Ds(p.courant_hi, p.courant_lo);
    cb[i] = Field(update(v.x, k, d.x), update(v.y, k, d.y), update(v.z, k, d.z));
}

// Ampère without sources: E(t+dt) = E(t) + c dt curl- cB(t+dt/2) / er.
@compute @workgroup_size(128)
fn ampere(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.cells { return; }
    let n = neighbors(i, false);
    let d = curl(cb[i], cb[n.x], cb[n.y], cb[n.z]);
    let v = e[i];
    let k = electric_factor[i];
    e[i] = Field(update(v.x, k.x, d.x), update(v.y, k.y, d.y), update(v.z, k.z, d.z));
}
