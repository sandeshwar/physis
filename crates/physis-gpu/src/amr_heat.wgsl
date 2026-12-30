// The optional base grid contains (capacity, conductivity in base-cell
// units) as two double-single numbers. A single zero slot selects the
// uniform scalar kernel. Every child inherits its base cell's material.
@group(0) @binding(7) var<storage, read> materials: array<vec4<f32>>;

fn heat_ratio(a: Ds, b: Ds, one: f32) -> Ds {
    let q0 = a.hi / b.hi;
    let residual = ds_sub(a, ds_mul_f32(b, q0), one);
    let q1 = (residual.hi + residual.lo) / b.hi;
    let pair = ds_quick_two_sum(q0, q1, one);
    return Ds(pair.x, pair.y);
}

// The two halves of the face path act as thermal resistances in series.
// Return the temperature integrals lost and gained in the two materials.
fn heat_transfer(a: u32, b: u32, la: u32, lb: u32, jump: Ds, area_dt: Ds, one: f32) -> vec4<f32> {
    let ma = materials[a];
    let mb = materials[b];
    if (ma.z == 0.0 || mb.z == 0.0) {
        return vec4<f32>(0.0);
    }
    let ra = heat_ratio(Ds(0.5 / f32(1u << la), 0.0), Ds(ma.z, ma.w), one);
    let rb = heat_ratio(Ds(0.5 / f32(1u << lb), 0.0), Ds(mb.z, mb.w), one);
    let amount = heat_ratio(ds_mul(jump, area_dt), ds_add(ra, rb, one), one);
    let outgoing = heat_ratio(amount, Ds(ma.x, ma.y), one);
    let incoming = heat_ratio(amount, Ds(mb.x, mb.y), one);
    return vec4<f32>(outgoing.hi, outgoing.lo, incoming.hi, incoming.lo);
}
