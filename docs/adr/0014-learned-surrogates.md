# 0014: Conservation-bounded learned surrogates

## Context

Blueprint §6.4 lets the compiler "embed a Physics-Informed Neural Operator
(FNO/PINO) directly into the fused kernel while enforcing exact flux
conservation at the sub-domain boundary". §4.2 sets the limit on that licence:
Physis is "not a magic black-box AI world model", and learned surrogates live
"strictly inside bounded, conservation-checked sub-domains". §4.1 adds that the
laws must stay differentiable so a surrogate can be trained against the real
discretisation.

Both clauses are about the same thing: a learned operator may replace part of a
solve, but it may not be the only thing standing between the simulation and a
broken invariant. This ADR builds the smallest honest instance of that: one
operator, one coarse step, one conservation law, and an audit that fails loudly
instead of drifting quietly.

Scope is `crates/physis-surrogate` plus one `[workspace.dependencies]` line
(`physis-discir`, already in the workspace). No other crate, CI or example is
touched.

## Decision

`crates/physis-surrogate` is a CPU reference for a single-step learned advance
of a diffusing scalar on a 2D sub-domain with Neumann walls, with an exact
conservation fix-up and a checked input regime.

| Module | Contents |
| --- | --- |
| `fft` | `Complex`, in-place radix-2 `Fft`, and `Dct` — the even-symmetric transform implemented as one complex FFT of the field mirrored about the wall |
| `field` | `Field`, the dense `nx * ny` state, convertible to and from `physis_discir::Scalar2D` |
| `data` | `Solver` (the `physis-discir` finite-volume reference), `Rng` (SplitMix64), `smooth_field`, `Sample`, `Dataset` |
| `spectral` | `SpectralBasis` (orthonormal cosine analysis/synthesis), `SpectralOperator` (49 learned multipliers), analytic `measure` gradient, `diffusion_symbol` |
| `train` | `TrainConfig`, `train` (full-batch gradient descent), `standard_setup` |
| `regime` | `Regime` — the accepted inputs — and `RegimeError`, the documented precondition check |
| `conservation` | `ExactSum` (Shewchuk expansion), `ConservationGuard`, `Correction` |
| `runtime` | `Surrogate` trait, `SurrogateRuntime`, `StepAudit`, `RunReport` |

### 1. Training data comes from the solver, not from the model

A `Solver` wraps `physis_discir::AdvectionDiffusion::uniform(grid, [0, 0],
alpha)` on a 32×32 unit-square cell lattice with `Bounds::neumann()` and one
material of unit capacity, and advances the field with the crate's default
flux-form Heun step. The coarse step is `dt = 0.2 dx² / alpha` (with
`dx² = 1/1024`, `alpha = 1e-3 m²/s`, `dt = 0.1953 s`): the largest Laplacian
eigenvalue times `dt` is `-0.8`, well inside Heun's stability interval.

Initial fields are random smooth temperature fields: a sum of Neumann
eigenmodes `cos(pi p x) cos(pi q y)` for `p, q <= 6` with random signs and
amplitudes decaying as `1 / (1 + p² + q²)`, centred on 1 and rescaled so the
extreme deviation is 0.45 (inside the `[0.5, 1.5]` band the regime accepts).
Cosine modes are the eigenfunctions of the mirror-ghost Laplacian, so the
mirror image of the field is smooth across the wall and its cosine spectrum is
exactly the retained band. That matters for honesty: fields built with random
phases instead (`cos(pi p x + phi)`) have a kink at the wall and a broad
spectrum, and the first version of this generator produced such fields — the
data generator was fixed, not the acceptance test.

96 samples (64 train, 32 held out) come from two disjoint SplitMix64 streams
seeded from `SEED = 20_261_223`, so the set is reproducible bit-for-bit on
every platform. Each `Sample` is `(input, Solver::step(input))`; nothing in this
crate writes a target by any other route.

### 2. The operator is a truncated Fourier multiplier

`SpectralBasis::analysis` is the orthonormal cosine transform of the field:
reflect the field about each wall, FFT the mirrored sequence (length `2n`), and
twiddle. `synthesis` is its exact inverse. Reflecting is what makes the basis
the eigenbasis of the Neumann discrete Laplacian, so a diagonal operator in it
is the right hypothesis class for this one-step map.

`SpectralOperator` keeps one real multiplier `m[p, q]` for every mode with
`p, q <= k_band = 6` — 49 parameters — and drops everything above the band.
Multipliers are clipped to `±(1 - 2^-20)`, so the operator can contract or flip
a mode but never amplify one; a long run cannot blow up through the learned
part. The untrained operator is the identity.

Training is full-batch gradient descent on the mean squared L2 loss, no
autodiff framework. The gradient is analytic: with orthonormal input
coefficients `X`, target coefficients `T` and residual `R = m * X - T`, the
loss is `|R|² / (M N)` by Parseval and the gradient in each multiplier is
`2 X R / (M N)`; the update is then projected back into the clip box.
`tests/operator.rs::the_analytic_gradient_matches_central_differences` checks
that against central differences of the field-space loss to 2e-4 relative.

Measured, `cargo test -p physis-surrogate --test acceptance -- --nocapture`:

| Quantity | Value |
| --- | --- |
| iterations / learning rate | 15 000 full-batch steps at `lr = 20` (stable limit ≈ 22) |
| training loss, first → last | `3.469e-6 → 8.835e-10` |
| last gradient norm | `1.9e-6` |
| training cost | 1.32 s (debug), 91 ms (`--release`), single core |
| parameters | 49 |

Training starts from the identity, so the loss decrease is learning, not a
physics prior. Only afterwards is the result compared with the closed-form
diffusion symbol `h(z) = 1 + z + z²/2`, `z = -(lambda_p + lambda_q) alpha dt`:
the largest gap over the 49 modes is `1.29e-2`, on modes with the least
training energy (amplitudes decay as `1/(1+p²+q²)`, so the corner modes are
weakly exercised), and the DC multiplier sits at the clip. That gap is the
data-limited part of the fit, not a basis mismatch.

### 3. What it learns, and its error envelope against the solver

Held-out error is measured against the *solver's* output, one step at a time,
after the conservation fix-up:

| Quantity | Value |
| --- | --- |
| held-out per-step relative L2, mean | `3.0e-5` |
| held-out per-step relative L2, worst | `3.6e-5` |
| same, relative to the step size `|true - input|` | `1.6e-2` worst |
| identity baseline (`prediction = input`), worst | `2.2e-3` |

The identity baseline is quoted because one diffusion step at this `dt` changes
the field by only ~0.15 %: the acceptance bar is 2 %, and an honest error
report has to say how much of it a trivial predictor already clears. The
trained operator is 60× better than the identity on the same measure.

The envelope as the input's highest mode leaves the retained band (one step,
32×32, amplitude band respected):

| Highest mode in the input | Outcome | Relative L2 |
| --- | --- | --- |
| 2 | accepted | `9.4e-7` |
| 4 | accepted | `9.4e-7` |
| 6 (band edge) | accepted | `2.3e-5` |
| 7 | accepted | `1.1e-2` |
| 8 | accepted | `1.2e-2` |
| 10 | accepted | `1.4e-2` |
| 12 | accepted | `1.1e-2` |

Modes 7–12 are still accepted because the regime bounds the *energy* above the
band (1 %), and with the decaying amplitudes that energy is small; the error
rises to ~1.4 % and stays under the 2 % bar. This is the calibration that makes
the precondition meaningful: accepted ⇒ truncation error under the bar for this
regime.

### 4. Where conservation is enforced, and why the reported residual is 0

The walls are Neumann, so nothing crosses them and the volume integral of the
field must be unchanged by a step. The learned multiplier for the DC mode is
fitted and clipped, so it does change it — measured defect on the first step of
the long run: `-9.8e-4` absolute.

`ConservationGuard` therefore runs after every prediction:

1. measure the defect exactly, `d = Q(predicted) - Q(before)`, in Shewchuk
   expansions (no rounding);
2. add the uniform shift `-d / n` to every cell. For zero-flux walls this is
   the only correction that introduces no boundary flux — it is the rank-one
   projection of the prediction onto the subspace of fields with the required
   total;
3. account for the *rounding of step 2*: each cell write is done with an
   error-free two-sum whose residual is folded into the ledger, so
   `Q(after) + residue == Q(before)` holds in exact arithmetic.

The audit is therefore bitwise zero, every step: `drift` is computed as the
exact expansion difference and the guard asserts it is the empty expansion, then
reports `0.0`. `assert_eq!(correction.drift, 0.0)` is checked in the tests, and
so is `drift.to_bits() == 0.0_f64.to_bits()`.

Two numbers are reported next to it so nothing is hidden:

- **correction magnitude**: `|shift|` as a percentage of the field's range —
  worst over 200 steps `2.2e-4 %`;
- **field re-sum residue**: how far a naive exact re-sum of the *stored cells
  alone* sits from the target — worst over 200 steps `6.3e-14` absolute on a
  total of 1024 (≈ `6e-17` relative, i.e. a few ulps per cell).

The residue is not zero and cannot be made zero in general: a uniform shift
rounds differently in each cell, and no second per-cell write of a double can
cancel an arbitrary sum of those rounding errors exactly. That is a property of
`f64` storage, not of the scheme, and it is the same reason the MPM ADR keeps an
exact mass ledger next to its node masses. The claim here is precisely stated:
the *audited* total is conserved exactly; the stored field's own sum is
conserved to the fix-up's rounding floor.

### 5. Composable interface

```rust
pub trait Surrogate {
    type Error: std::error::Error;
    fn step(&self, state: &Field) -> Result<Field, Self::Error>;
}
```

`SurrogateRuntime<S: Surrogate>` wraps any implementation, applies the guard,
and audits every step (`StepAudit` per step, `RunReport` per run: steps, largest
`max |field|` relative to the initial one, largest correction, largest field
residue, and the exact drift). A CLI integration changes nothing here: it picks
an implementation of the trait and reads the report.

### 6. Measured acceptance

`cargo test -p physis-surrogate`, 2026-12-23, debug profile:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Held-out relative L2 per step, vs true solver | < 2 % | **3.6e-5 worst** (3.0e-5 mean) | `tests/acceptance.rs` |
| 200 surrogate steps stay bounded | no blow-up | **max abs ratio 0.9965**; final `1.168` vs initial `1.374` | `tests/acceptance.rs` |
| Drift of the conserved quantity | exactly 0 | **0.0, bitwise, every step** | `tests/conservation.rs` |
| 200-step trajectory vs solver | bounded | **3.6e-11 relative L2** | `tests/acceptance.rs` |
| Correction magnitude | small | **2.2e-4 % of range**, worst | `tests/acceptance.rs` |
| Surrogate step vs FVM step | measured | debug **1.99 ms vs 1.39 ms (1.44×)**; release **73.5 µs vs 80.5 µs (0.91×)** | `tests/acceptance.rs` |
| Out-of-regime input | rejected | lattice, NaN, amplitude and roughness each return a named error | `tests/regime.rs` |
| Analytic gradient | correct | matches central differences to 2e-4 relative | `tests/operator.rs` |

The speed number is reported as measured and is not a win at this size: on
32×32 the transform is `O(N² log N)` while the five-point stencil is `O(N²)`
with a small constant, and the debug figure is dominated by allocations in both
paths. The gain appears in release and is 9 %; at this lattice size the honest
statement is "a wash". The surrogate's advantage is not throughput per step —
it is that one step is a fixed 49-multiplier pass whose cost does not depend on
a stencil evaluation per face, which is what a batched GPU transform can
exploit.

### 7. Accepted regime (the "speed of sound" of the claim)

`Regime::check` runs inside `SpectralOperator::step` before anything else, and
returns a `RegimeError` naming the violation. The regime is:

- the training lattice (32×32 cells, unit square, Neumann walls);
- fields whose values lie in `[0.5, 1.5]` (the amplitude band of the training
  set);
- fields whose energy above `k_band = 6` is at most 1 % (smoothness — what the
  truncation can absorb);
- finite values;
- one step of the trained `dt`, with the trained diffusivity.

Outside that, the operator has no error bound and refuses to run. It is not
general: it does not know advection, other diffusivities, other `dt`, other
walls, 3D, or fields with structure below `2 dx`. Each of those would need its
own data and its own band.

## Alternatives rejected

- **Plain DFT of the field (periodic basis), multipliers truncated at 6.**
  Measured on the same data: 2.6 % mean relative error with the analytic
  symbol, and 2.0 % mean (3.95 % worst) with least-squares-optimal diagonal
  multipliers — over or at the 2 % bar, which is why the basis changed. The cause is structural: a cosine mode on a cell-centred
  lattice sits at a half-integer DFT frequency, so the DFT basis is not the
  eigenbasis and a diagonal operator cannot represent the step.
- **`m = tanh(param)` for the clip.** The gradient vanishes as `|m| → 1`, and
  the untrained model sits exactly there, so gradient descent could not leave
  the identity. Clipping the parameter with a projected step keeps the
  contractivity guarantee and a usable gradient.
- **Starting from the analytic diffusion symbol.** It fits the data to
  `1e-6`-level immediately, which would make "trained" decorative. The shipped
  setup starts at the identity; the symbol is only used afterwards as a check
  on what was learned.
- **Finite-difference training.** With 49 parameters the gradient costs 98
  forward passes per step instead of one analytic pass; the analytic gradient
  is verified against finite differences once, in a test.
- **A PINO/MLP.** Needs an autodiff framework or hand-written backprop through
  layers, adds parameters, and cannot represent this map better than the exact
  diagonal it already recovers.
- **Relying on the trained DC multiplier for conservation.** It is fitted, not
  derived; the guard is what makes conservation a construction rather than a
  hope.

## Consequences

- The DiscIR stage has a worked example of a surrogate that can be dropped into
  a sub-domain without weakening the invariants: the operator may be wrong by
  `3.6e-5` per step, but it cannot move the total.
- The audit is stated in two layers, and both are reported: exact for the
  audited ledger (bitwise zero), rounding-floor for the stored field
  (`6.3e-14` on 1024). Any future claim of "exact conservation" for this crate
  should quote both.
- The regime check is part of the value: it converts "does the surrogate work
  here?" into an error that the compiler or CLI can act on.
- Deferred — what moving it into the GPU kernel (§6.4) would need:
  - **Transform** — a warp-tiled batched FFT over the sub-domain instead of the
    scalar `O(N log N)` loop here; the mirrored extension doubles the length, so
    the first saving is to fold the mirror into a real-to-real kernel.
  - **Multipliers** — 49 constants in shared memory, keyed by `(p, q)`, applied
    between the two transform stages in the same kernel.
  - **Conservation** — the guard's expansion arithmetic has no device analogue
    yet. Either a single-CTA fix-up with double-double (compensated) sums,
    restating the zero claim as "compensated f64", or the fix-up stays on the
    host/leader rank for each sub-domain. The bitwise-zero statement does not
    survive an `f32` reduction and must not be carried over unchanged.
  - **Regime check** — finiteness and the amplitude band are one pass; the tail
    energy is available from the analysis stage the kernel already runs. The
    kernel should return a status bit for rejection instead of an error path.
  - **Sub-domain boundaries** — the transform already encodes the Neumann wall.
    A sub-domain coupled to an FVM neighbour needs the neighbour's wall flux
    handed in as an inhomogeneity, which is the interface stencil of §6.2 and is
    not in this crate.
  - **Beyond one linear step** — advection, variable or temperature-dependent
    diffusivity, other `dt`, Dirichlet or periodic walls, 3D, and multi-step
    composition all break the diagonalization this operator relies on. Each
    needs its own dataset and its own regime check.
