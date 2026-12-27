// Double-single (float-float) arithmetic for WGSL.
//
// A value is carried as a pair of `f32`s `(hi, lo)` whose exact sum
// `hi + lo` represents roughly 45-48 bits of mantissa, enough to hold a
// `mixed_f32_f64` field above the 1e-9 relative drift target without `f64`
// support in the shader.
//
// The error-free transforms are the classic ones from Dekker and Knuth:
//
//   * `ds_two_sum`       unconditional exact sum (Knuth)
//   * `ds_quick_two_sum` exact sum for already-ordered operands
//   * `ds_two_prod`      exact product via a fused multiply-add
//
// Both the product and the sums are built out of fused multiply-adds because
// wgpu never calls `MTLCompileOptions::setFastMathEnabled`: Metal compiles this
// source with fast math on and freely reassociates expressions. Measured on an
// M4 Max, plain `(a - s) + b` residuals come back as exactly zero for 321 of 512
// random pairs, because reassociation rewrites them into `(a + b) - s`, and
// Dekker's split product loses its compensation the same way (8.1e-9 measured
// against a true residual of 3.4e-9).
//
// The fix is `opaque_sub`: a subtraction expressed as `fma(x, one, -y)` with
// `one` a *runtime* uniform holding exactly 1.0. The value is bit-identical to
// `x - y`, but the fused multiply-add is opaque to the reassociation pass, so
// the transformation chain survives. With it, Knuth's two-sum is exact for
// 512/512 random pairs (see `tests/ds_precision.rs`). Shaders must therefore
// pass a runtime `1.0` into the transform that needs it.
//
// All values are assumed finite and away from overflow/underflow.

struct Ds {
    hi: f32,
    lo: f32,
};

fn ds_from_f32(v: f32) -> Ds {
    return Ds(v, 0.0);
}

// `x - y`, written so that fast math cannot reassociate the result away.
// `one` must be exactly 1.0 at runtime; a literal 1.0 would be folded.
fn ds_opaque_sub(x: f32, y: f32, one: f32) -> f32 {
    return fma(x, one, -y);
}

// Knuth's two-sum: `(hi, lo)` with `hi + lo == a + b` exactly.
fn ds_two_sum(a: f32, b: f32, one: f32) -> vec2<f32> {
    let s = a + b;
    let b_virtual = ds_opaque_sub(s, a, one);
    let a_virtual = ds_opaque_sub(s, b_virtual, one);
    let b_round = ds_opaque_sub(b, b_virtual, one);
    let a_round = ds_opaque_sub(a, a_virtual, one);
    return vec2<f32>(s, a_round + b_round);
}

// Fast two-sum for operands ordered by magnitude (`|a| >= |b|`).
fn ds_quick_two_sum(a: f32, b: f32, one: f32) -> vec2<f32> {
    let s = a + b;
    return vec2<f32>(s, ds_opaque_sub(b, ds_opaque_sub(s, a, one), one));
}

// Compensated product: `(hi, lo)` with `hi + lo == a * b` exactly.
fn ds_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    if DS_SPLIT_PRODUCT {
        // Dekker split. Round each significand to 12 bits. Using integer
        // masks keeps the compiler from reassociating the split away.
        let ah = bitcast<f32>((bitcast<u32>(a) + 0x800u) & 0xfffff000u);
        let bh = bitcast<f32>((bitcast<u32>(b) + 0x800u) & 0xfffff000u);
        let al = a - ah;
        let bl = b - bh;
        let residual = (((ah * bh - p) + al * bh) + ah * bl) + al * bl;
        return vec2<f32>(p, residual);
    }
    let err = fma(a, b, -p);
    return vec2<f32>(p, err);
}

// Adds two pairs. The result is deliberately left non-canonical (`|lo|` may be a
// few `ulp(hi)` wide): adding the low parts is exact enough at that scale, and a
// second `ds_quick_two_sum` here would be redundant work. The stencil
// renormalises once per step, in the low pass.
fn ds_add(a: Ds, b: Ds, one: f32) -> Ds {
    let s = ds_two_sum(a.hi, b.hi, one);
    let t = a.lo + b.lo;
    return Ds(s.x, s.y + t);
}

fn ds_sub(a: Ds, b: Ds, one: f32) -> Ds {
    return ds_add(a, Ds(-b.hi, -b.lo), one);
}

fn ds_mul_f32(a: Ds, b: f32) -> Ds {
    let p = ds_two_prod(a.hi, b);
    return Ds(p.x, fma(a.lo, b, p.y));
}

fn ds_mul(a: Ds, b: Ds) -> Ds {
    let p = ds_two_prod(a.hi, b.hi);
    return Ds(p.x, fma(a.hi, b.lo, fma(a.lo, b.hi, p.y)));
}

fn ds_neg(a: Ds) -> Ds {
    return Ds(-a.hi, -a.lo);
}
