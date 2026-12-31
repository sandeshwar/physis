# 0009: Double-single precision for GPU stencils

## Context

ADR 0006 established the first Metal compute path and recorded that WGSL has no
`f64`: the GPU field is `f32` while the CPU oracle is `f64`. That leaves a
`mixed_f32_f64` program (blueprint 6.4, `gpu_auto(precision: mixed_f32_f64)`)
with a precision floor of one `f32` rounding per update:

- 512x512, 105 steps: max relative error **2.34e-6** against the `f64` reference.
- 512x512, 500 steps: **6.03e-6**.
- 5000 steps on a reflective (closed) domain: conserved mass drifts **4.36e-6**
  relative. The scheme is conservative on paper; the arithmetic is not.

A long Physis run cannot claim conservation at that level, and any target below
roughly 1e-6 is unreachable. The requirement is a path that holds a **1e-9**
relative drift target (and comfortably beats the 1e-6 drift figure the `f32`
path advertises) while staying within **4x** the `f32` throughput.

ADR 0006 already recommended, without having built it, a split-kernel
double-single scheme rather than Kahan summation. This ADR records the
implementation, its measured cost and accuracy, and the compiler obstacle that
shaped it.

## Decision

Carry each field value as a **double-single (float-float) pair** `(hi, lo)` of
`f32`s, so `hi + lo` holds roughly 45-48 bits of mantissa, and evaluate the
five-point stencil in that representation across **two dispatches per step**.

### 1. WGSL primitives (`src/float_float.wgsl`)

`Ds { hi, lo }` with Knuth's `ds_two_sum`, `ds_quick_two_sum`, an fma-based
`ds_two_prod`, and `ds_add` / `ds_sub` / `ds_mul_f32` / `ds_mul` built on them.
Each of them returns a normalised pair, `|lo| <= ulp(hi)/2`. `ds_add` used not
to: the pairs it left in the state lost bits at every step, and the energy of a
closed box drifted by 2.4e-7 in 119,798 steps.

The hardware path uses fused multiplication. wgpu never calls
`MTLCompileOptions::setFastMathEnabled`, so Metal compiles WGSL with fast math
on and freely reassociates the algebra behind an error-free transform. Measured
on this machine:

| Formulation | Result |
| --- | --- |
| Dekker split product for `0.693832 * -0.408451` | residual `8.1e-9`, true value `3.4e-9` |
| Knuth `two_sum`, plain `(a - s) + b` | residual exactly `0` for 321 of 512 random pairs |
| Same, forced through workgroup memory or atomics | still `0` (reassociation happens first) |
| `fma(x, one, -y)` with runtime `one = 1.0`, in Knuth's chain | exact for **512 of 512** pairs |
| fma-based `two_prod`: `p = a * b; lo = fma(a, b, -p)` | exact for **512 of 512** pairs |

The lesson: a subtraction must be expressed as a fused multiply-add whose
multiplier is a *runtime* value holding exactly `1.0`. It is bit-identical to
`x - y`, but the reassociate pass cannot rewrite a `sub`-chain through it, so
`(a - s) + b` is no longer folded into `(a + b) - s = 0`. Every kernel therefore
passes `one = 1.0` from its uniform block. `tests/ds_precision.rs` asserts the
exactness of all primitives on every run so a compiler change cannot silently
degrade the compensation.

Software adapters can implement WGSL `fma` as a multiply followed by a
separate add. On llvmpipe this makes `fma(a, b, -p)` return zero even when
the rounded product has a nonzero residual. For adapters classified as
`DeviceType::Cpu`, the shader prelude selects a split product at compile
time. Integer masks round each significand to 12 bits, and the high and low
parts recover the product residual. The same exactness probe covers both paths.

### 2. Two-pass kernel (`src/stencil_ds.wgsl`)

- **Pass 1** (`hi_pass`) reads only the high plane and evaluates
  `u + alpha * (L + R + U + D - 4u)` in double-single arithmetic, writing
  `(hi, lo)` of the result. `lo` here is the residual of the high-plane
  evaluation.
- **Pass 2** (`lo_pass`) adds the linear low-plane contribution
  `alpha * (L.lo + R.lo + U.lo + D.lo - 4 u.lo) + u.lo` and renormalises the pair
  against the stored high part with `ds_quick_two_sum`, restoring
  `|lo| <= ulp(hi)/2`.

The two dispatches are ordered by the queue, so no device-wide barrier is
needed. Renormalising in pass 2 is what buys back the last ~9 bits: without it
the low part grows to ~1e-5 of the high part and 500-step error stays at
~1.2e-11 instead of ~1.3e-13.

Boundary modes match the `f32` kernel: `0` zero halo (Dirichlet), `1`
reflective halo, where a ghost cell mirrors its interior neighbour so the
discrete sum is exactly conserved.

### 3. Host-side conservation audit (`src/audit.rs`)

`run_audited(steps, bucket_steps)` on either solver advances the field in
buckets, reads back at every boundary and accumulates the conserved quantity in
**`f64` with Neumaier compensation**, then reports initial/final totals, the
largest deviation, and the relative drift. The bucket size is configurable; the
readback cadence is the only tuning knob and does not affect the result.

The audit is only a conservation test on a closed domain, so run it with
`Boundary::Reflective`. On the open (zero-halo) domain the sum legitimately
decays and drift measures physics, not arithmetic.

## Measured results

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal backend,
release build. Throughput from
`cargo run --release -p physis-gpu --example throughput` (512x512, 100
iterations after 5 warm-up), four runs.

| Quantity | Plain `f32` | Double-single (two-pass) |
| --- | --- | --- |
| Throughput, 512x512 | 2.64-2.94e9 cells/s | 1.78-2.06e9 cells/s |
| Relative cost | 1.00x | **1.30-1.56x** |
| Max relative error, 512x512 | 2.34e-6 after 105 steps | **1.26e-13 after 500 steps** |
| Max relative error, 128x128 | 2.22e-6 after 500 steps | **1.42e-14 after 500 steps** |
| Conserved-mass drift, 256x256, 5000 steps, buckets of 500 | 4.36e-6 | **2.81e-14** |
| State per cell | 4 B | 8 B |
| Dispatches per step | 1 | 2 |

Acceptance criteria: error `< 1e-9` after 500 steps -> measured `1.26e-13`
(7,900x inside); throughput within `4x` -> measured `1.30-1.56x`; 5000-step
drift `< 1e-9` -> measured `2.81e-14` (35,000x inside). The `f32` drift figure
of `4.36e-6` is what the audit sees when the compensation is removed, i.e. the
audit is sensitive enough to matter.

Why the cost is only ~1.4x rather than the 2x the traffic suggests: at 512x512
this kernel is dominated by fixed per-dispatch cost, not bandwidth or ALU, so
the second dispatch and the extra ALU work hide behind dispatch overhead. On a
grid large enough to be bandwidth-bound expect the naive ~2x for 8 B/cell state.

## How other crates call it

```rust
use physis_gpu::{Boundary, DsStencilSolver, Grid};

let grid = Grid::new(512, 512)?;
let mut solver = DsStencilSolver::new(&device, grid, Boundary::Dirichlet)?;
solver.upload_f64(&initial_field_f64)?;   // splits each f64 into (hi, lo)
solver.step(500)?;                        // two dispatches per iteration
let field = solver.read_f64()?;           // pa_i: hi + lo recombined in f64
let (hi, lo) = solver.read_planes()?;      // raw pair, for fusion/FVM fluxes

// Conservation audit in f64 at bucket boundaries:
let mut audit = DsStencilSolver::new(&device, grid, Boundary::Reflective)?;
audit.upload_f64(&initial_field_f64)?;
let report = audit.run_audited(5_000, 500)?;
assert!(report.relative_drift < 1.0e-9);
```

`DsStencilSolver` is a drop-in alternative to `StencilSolver` for the same
haloed `Grid` layout; the flux-conservative FVM worker should keep its own
`(hi, lo)` pairs for cell values and fluxes, call `read_f64` only at audit
boundaries, and use `Boundary::Reflective` whenever it wants the audit to
measure arithmetic drift rather than physical flux.

## Alternatives rejected

- **Kahan/Neumaier summation only.** Compensates the rounding of a *sum*, but
  the stencil's error is not a sum: it is the rounding of `L+R+U+D-4u`, of the
  `alpha` multiply and of the `+u` that follows, plus the loss of the operand's
  own low bits. Kahan keeps one extra word in a single accumulator and cannot
  return the residual of an already-rounded field value, so the next iteration
  still starts from a 24-bit state. It would also need the same multi-pass
  structure to help at all, and would still leave the mass audit at ~1e-6.
- **Integer fixed-point emulation of `f64`.** Immune to fast math and exact, but
  needs an exponent convention baked into the kernel, 3+ lanes per value, and a
  rewrite of every stencil and boundary condition; it also breaks the
  "same kernel shape as the `f32` path" property the backend relies on.
- **Dekker's split product.** Exact on hardware with strict FP compilers; on
  Metal it silently loses the compensation (see the table above).
- **One fused double-single pass.** Fewer dispatches, but it cannot exploit the
  cheap second pass that reads only the low plane, and it was the point of the
  two-pass design in ADR 0006 to keep the residual correction separable.
- **Waiting for `f64` in WGSL.** Apple GPUs do not expose double precision, so
  there is nothing to wait for.

## Consequences

- `mixed_f32_f64` programs have a concrete execution strategy on Metal with
  measured numbers behind it, and the drift target can be *proved* per run
  rather than assumed.
- All double-single kernels must thread a runtime `1.0` into the error-free
  transforms. A literal `1.0` re-enables the fast-math collapse; this is
  documented in `float_float.wgsl` and guarded by tests.
- The primitives and their exactness are validated on every GPU test run; a
  toolchain upgrade that changes fast-math behaviour fails loudly instead of
  quietly halving precision.
- Still open: no sparse/adaptive memory (SpaceIR, ADR 0006), no surrogate
  fusion, and the compensated path has no tiling yet, so it inherits the 8x8
  workgroup and the `65535` workgroups-per-axis dispatch cap.
