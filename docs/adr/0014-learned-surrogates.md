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
of a diffusing scalar on a 2D sub-domain with Neumann walls, plus a uniform
advection–diffusion regime on a periodic lattice, with an exact conservation
fix-up and a checked input regime.

| Module | Contents |
| --- | --- |
| `fft` | `Complex`, in-place radix-2 `Fft`, and `Dct` — the even-symmetric transform implemented as one complex FFT of the field mirrored about the wall |
| `field` | `Field`, the dense `nx * ny` state, convertible to and from `physis_discir::Scalar2D` |
| `data` | `Solver` (the `physis-discir` finite-volume reference, Neumann diffusion and periodic advection–diffusion), `Rng` (SplitMix64), `smooth_field`, `periodic_field`, `Sample`, `Dataset` |
| `spectral` | `SpectralBasis` (orthonormal cosine analysis/synthesis), `SpectralOperator` (49 learned multipliers), analytic `measure` gradient, `diffusion_symbol` |
| `fourier` | `FourierBasis` — orthonormal periodic 2D DFT, truncated at signed wavenumbers, Hermitian pair indexing |
| `advection` | `AdvectionOperator` (85 complex multipliers), `AdvectionPairs`, analytic complex `measure` gradient, `AdvectionTrainConfig`, `train_advection` |
| `train` | `TrainConfig`, `train` (full-batch gradient descent), `standard_setup`, `AdvectionSetup`, `advection_setup` |
| `regime` | `Regime` — the accepted inputs, velocity band included — and `RegimeError`, the documented precondition check |
| `conservation` | `ExactSum` (Shewchuk expansion), `ConservationGuard`, `Correction` |
| `runtime` | `Surrogate` trait, `SurrogateRuntime`, `StepAudit`, `RunReport` |
| `field3d`, `fourier3d`, `advection3d`, `regime3d`, `data3d`, `train3d`, `runtime3d` | the 3D periodic analogue: `Field3D`, `FourierBasis3D` (3D DFT, Hermitian pairs), `AdvectionOperator3D`, `Regime3D`/`RegimeError3D`, `Solver3D`/`Dataset3D`, `Setup3D`, `Surrogate3D`/`SurrogateRuntime3D` |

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

### 3a. Advection–diffusion: the basis changes with the walls

The brief asked for a uniform velocity field and suggested the cosine
multiplier could be extended to `exp(-i k·u dt)` times diffusion. That
extension is not sound for Neumann walls, and the measurements say so plainly:

- With a uniform velocity on a Neumann box the finite-volume wall face carries
  an upwind flux `u · phi` (there is an inlet and an outlet even though the
  *diffusive* wall is Neumann). Measured at `u = 0.1 m/s`: the total changes by
  `8.9` on `1024` every step, `0.87 %` per step, so the exact-total guard would
  have to undo physics it never learned.
- A least-squares diagonal multiplier in the cosine basis on that data is
  barely better than doing nothing: worst held-out relative L2 `0.78 %` at
  `u = 0.05` (identity baseline `0.85 %`) and `1.52 %` at `u = 0.1` (identity
  `1.66 %`). Translation mixes cosine into sine, so a real diagonal cosine
  multiplier cannot represent it.

The advection regime therefore uses **periodic walls**. No open inlet/outlet
boundary terms were added; the periodic net flux is zero, so the volume
integral is conserved exactly and the existing `ConservationGuard` needs no
change. The FVM step (uniform grid, second-order upwind, periodic) is
circulant, so it is exactly diagonal in the complex Fourier basis — the only
setting in which a *multiplier* is the right hypothesis class for uniform
advection.

**Basis and operator.** `FourierBasis` is the orthonormal 2D DFT on the
cell-centred lattice, truncated at signed wavenumbers `|p|, |q| <= k_band = 6`.
A real field has `X(-k) = conj(X(k))`, so `AdvectionOperator` stores one
complex multiplier per conjugate pair (`85` parameters) with
`m(-k) = conj(m(k))` and a real DC multiplier. Multipliers are clipped to
modulus `1 - 2^-20`: the learned map may rotate a mode (advection) and contract
it (diffusion), never amplify it. The multiplier target is the FVM's own step,
`exp(-i k·u dt)` times diffusion up to the second-order upwind's numerical
diffusion; the maximum gap to the continuous symbol is `1.4e-2` at rest and
`8.3e-2` at `u = 0.12 m/s`, which is the discretisation, not a fit error.

**Training.** `train_advection` is full-batch gradient descent on the mean
squared L2 loss with the analytic complex gradient
`weight * 2 conj(X) R / (M N)` (`weight = 2` for a conjugate pair, `1` for DC,
so the coefficient sum is exactly the field Parseval sum). Each parameter takes
the diagonal step `lr * gradient / curvature`, where curvature is the weighted
mean input energy of that mode — the natural metric for a diagonal linear model
and the reason `20` iterations at `lr = 0.5` converge to `1e-12` loss from the
identity. `tests/advection.rs::the_analytic_gradient_matches_central_differences`
checks the gradient against central differences of the field-space loss to
`2e-4` relative.

**Data and regimen.** 32×32 periodic fields of modes `|p|, |q| <= 6`, centred on
1 with extreme deviation 0.45, `64` train / `32` held-out pairs from the same
seed. The FVM step is `dt = 0.05 dx² / alpha = 0.0488 s` (diffusion number
`0.4` at the checkerboard), leaving room for the upwind advection: the Heun
step is stable when `cfl + diff <= 0.5`, so the shipped speed limit is
`|u| <= 0.12 m/s` (`cfl = 0.234` on an axis, `0.166` per axis diagonally).
The velocity is a single constant vector; a spatially varying velocity is out
of scope and is not faked (it is not diagonal in any fixed basis).

```text
velocity            held-out worst rel L2   identity worst   max |m - analytic|
[ 0.00,  0.00]          3.05e-9                 3.19e-3            1.37e-2
[+0.03,  0.00]          4.41e-9                 4.63e-3            1.66e-2
[ 0.00, +0.03]          4.55e-9                 4.78e-3            1.66e-2
[+0.03, +0.03]          5.45e-9                 5.71e-3            3.06e-2
[+0.06,  0.00]          6.86e-9                 7.19e-3            3.80e-2
[ 0.00, -0.06]          7.24e-9                 7.59e-3            3.80e-2
[+0.05, +0.05]          7.92e-9                 8.31e-3            5.84e-2
[+0.10, +0.05]          1.16e-8                 1.22e-2            9.68e-2
[-0.06, +0.06]          9.77e-9                 1.02e-2            7.32e-2
[+0.12,  0.00]          1.24e-8                 1.30e-2            8.33e-2
```

Worst held-out error over the sweep is `1.24e-8` against the `2 %` bar; the
identity baseline reaches `1.3 %` at the fastest velocity because the fields
are dominated by the mean, so the learned operator is `10^6` better than the
baseline rather than merely under the bar.

**Conservation and trajectory.** At `u = [0.08, 0.04]` over 200 steps:
`max_drift = 0.0` bitwise on every step (`max_field_residual < 1e-12`), largest
`max |T|` ratio `0.996238`, worst fix-up `2.866e-4 %` of the range, and the
200-step trajectory matches the solver to `2.801e-7` relative L2.

**Speed at 64² and 256²** (`tests/advection.rs::speed_at_64_and_256`, one
advection–diffusion step on the same held-out fields, single core):

| Lattice | Profile | FVM | Surrogate | Ratio |
| --- | --- | --- | --- | --- |
| 64×64 | release | 307.1 µs | 86.3 µs | 0.281 |
| 64×64 | debug | 6019 µs | 4105 µs | 0.682 |
| 256×256 | release | 4768 µs | 3471 µs | 0.728 |
| 256×256 | debug | 92670 µs | 71763 µs | 0.774 |

The surrogate wins at both sizes, but the FVM catches up as the grid grows
(`0.28` → `0.73` in release): the transform is `O(N² log N)` while the
five-point stencil is `O(N²)` with a small constant, and this scalar FFT
allocates a row vector per transform stage. The honest claim is therefore "a
win of 3.6× at 64² and 1.4× at 256² in release, shrinking with size", not a
scaling win.

**Regime.** `Regime::advection(32, 32, 6, 0.12)` adds the speed band to the
standard state bounds. A velocity above `0.12 m/s` is rejected at construction
with `RegimeError::OutOfVelocity { velocity, limit }`; the diffusion
`Regime::standard` has `max_speed = 0`, so it rejects any nonzero velocity too.
State rejections (lattice, finiteness, amplitude, roughness) are unchanged and
shared through the `Truncation` trait.

### 3b. Three dimensions: the periodic cube

The 2D advection operator lifts to 3D without changing any of the argument.
On a periodic cube a uniform velocity and uniform diffusivity are translation
invariant, so the 3D FVM step (`AdvectionDiffusion3D` with the seven-point
stencil and periodic walls) is circulant and exactly diagonal in the 3D complex
Fourier basis. A real field satisfies `X(-k) = conj(X(k))`, so the operator
stores one complex multiplier per conjugate pair with `m(-k) = conj(m(k))` and
a real DC multiplier — a real (Hermitian-symmetric) multiplier, not a separate
real/imaginary network.

**Basis and operator.** `FourierBasis3D` is the orthonormal 3D DFT on an
`n³` cell-centred cube truncated at `|p|, |q|, |r| <= k_band = 4`. The
transform is separable (one length-`n` FFT per lattice line along `x`, then `y`,
then `z`; synthesis in reverse). The retained cube has `(2 k_band + 1)³ = 729`
modes, so `AdvectionOperator3D` has `365` independent complex multipliers.
Multipliers are clipped to modulus `1 - 2^-20`, exactly as in 2D: the learned
map may rotate and contract a mode, never amplify it.

**Data and training.** The shipped setup is a `16³` cube on `[0, 1]³`,
`k_band = 4 = k_data`, `alpha = 1e-3 m²/s`, and the same `dt` fraction as 2D:
`dt = 0.05 dx² / alpha = 0.1953 s` at `dx = 1/16` (diffusion number `0.6` at
the 3D checkerboard, inside Heun's interval). The speed limit is
`|u| <= 0.06 m/s` (`cfl = 0.1875` per axis, `0.325` diagonally). Fields are
built directly in the Fourier basis: one random-phase coefficient per conjugate
pair for `|p|, |q|, |r| <= 4` with amplitudes decaying as `1/(1 + p² + q² + r²)`,
synthesized by the same transform, rescaled to an extreme deviation of `0.45`
from the mean, and centred on `1`. `64` train / `32` held-out pairs come from
two disjoint SplitMix64 streams seeded from `SEED_3D = 20_261_223`. Training is
the same diagonally preconditioned full-batch descent: `20` iterations at
`lr = 0.5`, loss `6.25e-5 → 9.10e-13` at rest, last gradient norm `1.9e-6`.
(The floor is the clipped DC multiplier, as in 2D.) The analytic gradient is
checked against central differences in
`tests/three_d.rs::the_analytic_gradient_matches_central_differences_3d`.

**Held-out error and conservation.** Across a 10-velocity sweep inside
`|u| <= 0.06` (axis, face-diagonal and body-diagonal directions), one step
against the FVM after the conservation fix-up:

| velocity (m/s) | held-out worst rel L2 | identity worst | max abs m - analytic |
| --- | --- | --- | --- |
| `[0.00, 0.00, 0.00]` | `8.50e-9` | `8.91e-3` | `5.43e-2` |
| `[+0.03, 0.00, 0.00]` | `1.32e-8` | `1.38e-2` | `7.03e-2` |
| `[0.00, +0.03, 0.00]` | `1.32e-8` | `1.38e-2` | `7.03e-2` |
| `[0.00, 0.00, +0.03]` | `1.32e-8` | `1.38e-2` | `7.03e-2` |
| `[+0.03, +0.03, +0.03]` | `1.95e-8` | `2.05e-2` | `2.04e-1` |
| `[+0.04, 0.00, 0.00]` | `1.55e-8` | `1.63e-2` | `1.00e-1` |
| `[0.00, +0.04, 0.00]` | `1.55e-8` | `1.63e-2` | `1.00e-1` |
| `[0.00, 0.00, +0.04]` | `1.55e-8` | `1.63e-2` | `1.00e-1` |
| `[+0.03, +0.03, 0.00]` | `1.67e-8` | `1.75e-2` | `1.30e-1` |
| `[+0.06, 0.00, 0.00]` | `2.05e-8` | `2.15e-2` | `1.63e-1` |

Worst held-out error over the sweep is `2.05e-8` against the 2 % bar. The
largest gap to the continuous symbol is on the highest wavenumbers, where
second-order upwind's numerical diffusion and dispersion dominate; the
operator fits the FVM step itself, not the continuum limit.

At `[0.04, 0.02, 0.01]` over 200 steps: `max_drift = 0.0` bitwise on every step
(`max_field_residual < 1e-12`), `max_abs_ratio = 0.9827`, worst fix-up
`1.453e-3 %` of range, and the 200-step trajectory matches the solver to
`8.92e-8` relative L2. The same `ConservationGuard` ledger is used, through a
3D entry point that shares the exact expansion code with the 2D path.

**Regime typing.** `Regime3D::periodic(16, 16, 16, 4, 0.06)` returns
`RegimeError3D::OutOfSize { expected, found }` for a field on a different
lattice, `RegimeError3D::OutOfVelocity { velocity, limit }` for a velocity
outside the speed band, and the same `NonFinite`, `OutOfAmplitude` and
`TooRough` rejections as 2D.

**Speed at the trained size and one size up.** One held-out step, single core:

| Lattice | Profile | FVM | Surrogate | Ratio |
| --- | --- | --- | --- | --- |
| 16³ (trained) | release | 571.6 µs | 108.8 µs | 0.190 |
| 16³ (trained) | debug | 12 607 µs | 5 743 µs | 0.456 |
| 32³ (one size up) | release | 4 283 µs | 1 246 µs | 0.291 |
| 32³ (one size up) | debug | 92 478 µs | 47 757 µs | 0.516 |

The surrogate is faster at both sizes, but the ratio moves towards 1 with size
(`0.190 → 0.291` in release): a 3D FFT is `O(N³ log N)` while the seven-point
stencil is `O(N³)` with a small constant. The honest claim is "5.3× faster at
16³ and 3.4× faster at 32³ in release", not a scaling win. The timing includes
the regime's tail-energy analysis, so each `step` runs two 3D analyses and one
synthesis; a kernel that fuses the tail check into the operator's own analysis
would remove one transform.

### 3c. A non-uniform velocity: the Taylor–Green cube

A uniform velocity is a translation, so its FVM step is diagonal in the
periodic Fourier basis. A spatially varying velocity is not, and a diagonal
multiplier cannot represent it: multiplication by `u(x)` convolves Fourier
modes. `physis-discir::TaylorGreen3D` supplies the standard divergence-free
vortex on `[0, 1]³` (`k = 2π`),

```text
u =  A sin(kx) cos(ky) cos(kz)
v = -A cos(kx) sin(ky) cos(kz)
w =  0
```

sampled on the staggered face centres. At `A = 0.05 m/s` its sampled peak
speed is `0.0481 m/s` inside the trained `0.06 m/s` band, and it vanishes on
the cube walls.

**Operator.** `NonUniformOperator3D` keeps a banded complex matrix over the
retained `16³` band (`|p|, |q|, |r| <= 4`, 365 independent modes). Each output
mode `k` is a learned linear combination of the input modes within
`|k - k'|∞ <= 1` (and their conjugate partners, so real fields stay real);
that band carries all but a few parts in `10⁵` of the one-step map's energy.
The DC row is fixed at the identity and the DC input does not feed non-DC
outputs, because periodic advection–diffusion with a divergence-free velocity
leaves the domain mean unchanged; this also keeps a constant field constant.
The shipped operator has `7,787` complex weights.

**Data and training.** 128 train / 32 held-out pairs on the same `16³` cube,
`dt = 0.05 dx² / alpha = 0.1953 s`, fields of modes `|p|, |q|, |r| <= 3`
(one below the band, so the velocity's wavenumber-one coupling stays nearly in
band), centred on 1 with extreme deviation 0.45. Training solves one
ridge-regularised (`1e-9`) least-squares problem per row directly with a
complex Cholesky factorisation; the initial operator is the identity. Loss
falls `7.69e-5 → 7.53e-7`.

**Held-out error and conservation.** One step against the FVM after the
conservation fix-up: worst held-out relative L2 `1.08e-3` (mean `9.30e-4`;
identity baseline worst `1.03e-2`). Over 200 steps: `max_drift = 0.0` bitwise
on every step (`max_field_residual < 1e-12`), `max_abs_ratio = 0.9885`, and
the trajectory matches the solver to `4.85e-4` relative L2. The regime is
`Regime3D::periodic(16, 16, 16, 4, 0.06)` with the sampled speed checked
against the same band; a faster vortex is rejected with
`RegimeError3D::OutOfVelocity`.

**CLI slice.** A 3D module may declare
`field v : Vector<m/s> @Edge over Tank = taylor_green(<amplitude>)`. For a
held body, no buoyancy, uniform material at the trained diffusivity and
capacity, and the trained coupled CFL step, the CLI runs the non-uniform
operator for the energy step instead of falling back. The report names
`Taylor–Green advection–diffusion (16x16x16 periodic)` (JSON
`taylor_green3d`) and gives the per-step drift and the agreement against the
periodic FVM reference of the same fixed vortex. The momentum step still runs;
the surrogate freezes the declared vortex for the energy advance, so a
velocity that evolves under momentum or buoyancy remains outside the regime.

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

The advection–diffusion regime (section 3a) is held to the same bar in
`tests/advection.rs`:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Held-out relative L2 per step, 10 velocities in `|u| <= 0.12` | < 2 % | **1.24e-8 worst** | `tests/advection.rs` |
| 200-step drift at `[0.08, 0.04]` | exactly 0 | **0.0, bitwise, every step** | `tests/advection.rs` |
| 200-step trajectory vs solver | bounded | **2.801e-7 relative L2** | `tests/advection.rs` |
| Out-of-regime input / velocity | typed error | lattice, NaN, amplitude, roughness, `OutOfVelocity` | `tests/advection.rs` |
| Analytic complex gradient | correct | matches central differences to 2e-4 relative | `tests/advection.rs` |
| Speed at 64² / 256² (release) | measured | **0.281× / 0.728×** of FVM | `tests/advection.rs` |
| 3D held-out relative L2 per step, 10 velocities in `|u| <= 0.06` | < 2 % | **2.05e-8 worst** | `tests/three_d.rs` |
| 3D 200-step drift at `[0.04, 0.02, 0.01]` | exactly 0 | **0.0, bitwise, every step** | `tests/three_d.rs` |
| 3D 200-step trajectory vs solver | bounded | **8.92e-8 relative L2** | `tests/three_d.rs` |
| 3D out-of-regime input / velocity | typed error | `OutOfSize`, `OutOfVelocity`, NaN, amplitude, roughness | `tests/three_d.rs` |
| 3D analytic complex gradient | correct | matches central differences to 2e-4 relative | `tests/three_d.rs` |
| 3D speed at 16³ / 32³ (release) | measured | **0.190× / 0.291×** of FVM | `tests/three_d.rs` |

### 7. Accepted regime (the "speed of sound" of the claim)

`Regime::check` runs inside the operator's `step` before anything else, and
returns a `RegimeError` naming the violation. The diffusion regime is:

- the training lattice (32×32 cells, unit square, Neumann walls);
- fields whose values lie in `[0.5, 1.5]` (the amplitude band of the training
  set);
- fields whose energy above `k_band = 6` is at most 1 % (smoothness — what the
  truncation can absorb);
- finite values;
- one step of the trained `dt`, with the trained diffusivity;
- zero velocity (`max_speed = 0`).

The advection–diffusion regime is the same state band on a periodic 32×32
lattice with `dt = 0.0488 s`, plus a speed limit `|u| <= 0.12 m/s`.
`Regime::check_velocity` returns `RegimeError::OutOfVelocity` outside it.

The 3D regime is `Regime3D::periodic(16, 16, 16, 4, 0.06)` on the periodic
unit cube with `dt = 0.1953 s`, a speed limit `|u| <= 0.06 m/s`, and the same
amplitude and tail-energy bounds. A wrong lattice returns the typed
`RegimeError3D::OutOfSize`; a velocity outside the band returns
`RegimeError3D::OutOfVelocity`.

The non-uniform 3D regime is the same cube and band with the prescribed
Taylor–Green face velocity, amplitude at most `0.06 m/s` (sampled peak
`0.0481 m/s` at `0.05`); the operator checks the same state band and its own
sampled speed. Other spatially varying velocity fields are not covered.

Outside those regimes, the operators have no error bound and refuse to run.
They are not general: a different spatially varying velocity, other
diffusivities, other `dt`, mixed walls, 3D lattices other than the trained 16³
cube, or fields with structure below `2 dx` each need their own data and their
own band. With Neumann walls and a uniform velocity there is no diagonal
multiplier to train (section 3a), so that combination is deliberately not
claimed.

## Alternatives rejected

- **Uniform advection with Neumann walls and a diagonal cosine multiplier.**
  Measured on the Neumann FVM data: the total carries a wall flux of `0.87 %`
  per step at `u = 0.1 m/s`, and the best diagonal cosine fit gives `0.78 %`
  worst held-out error at `u = 0.05` (identity `0.85 %`) and `1.52 %` at
  `u = 0.1` (identity `1.66 %`) — no useful learning, and a conservation guard
  that would have to remove the wall flux. A translation is not diagonal in the
  Neumann cosine basis; the periodic Fourier basis is the honest setting.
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
- The advection–diffusion regime extends the same construction to a uniform
  velocity. The basis changes with the walls: a translation is diagonal in the
  periodic Fourier basis, not in the Neumann cosine basis, and the periodic
  net flux is zero so the same exact-total guard applies unchanged. The
  operator is `1.24e-8` worst held-out error across the velocity sweep, with
  bitwise-zero drift over 200 steps and a 3.6× / 1.4× release speed-up at
  64² / 256².
- The same periodic construction lifts to a 3D cube: 365 Hermitian-pair complex
  multipliers at `16³`, `2.05e-8` worst held-out error, bitwise-zero drift over
  200 steps, typed `OutOfSize`/`OutOfVelocity` rejections, and a `5.3×` / `3.4×`
  release speed-up at `16³` / `32³` that narrows as `N³ log N` overtakes `N³`.
- The non-uniform Taylor–Green slice shows what changes when the diagonal
  assumption is dropped: the operator becomes a `7,787`-weight banded matrix
  (coupling within `|Δk|∞ <= 1`), trained by direct least squares per row, and
  reaches `1.08e-3` worst held-out error and `4.85e-4` over 200 steps with
  bitwise-zero drift. The CLI runs it for a coupled 3D module that declares
  `taylor_green(<amplitude>)`, reporting the regime, agreement and drift; the
  frozen-vortex restriction and the `0.06 m/s` amplitude band are part of the
  claim.
- Deferred — what moving it into the GPU kernel (§6.4) would need:
  - **Transform** — a warp-tiled batched FFT over the sub-domain instead of the
    scalar `O(N log N)` loop here; the mirrored extension doubles the length, so
    the first saving is to fold the mirror into a real-to-real kernel.
  - **Multipliers** — 49 real cosine constants or 85 complex Fourier constants
    in shared memory, keyed by `(p, q)`, applied between the two transform
    stages in the same kernel.
  - **Conservation** — the guard's expansion arithmetic has no device analogue
    yet. Either a single-CTA fix-up with double-double (compensated) sums,
    restating the zero claim as "compensated f64", or the fix-up stays on the
    host/leader rank for each sub-domain. The bitwise-zero statement does not
    survive an `f32` reduction and must not be carried over unchanged.
  - **Regime check** — finiteness and the amplitude band are one pass; the tail
    energy is available from the analysis stage the kernel already runs. The
    kernel should return a status bit for rejection instead of an error path.
  - **Sub-domain boundaries** — the cosine transform encodes the Neumann wall
    and the Fourier transform encodes the periodic one. A sub-domain coupled to
    an FVM neighbour needs the neighbour's wall flux handed in as an
    inhomogeneity, which is the interface stencil of §6.2 and is not in this
    crate; a uniform-velocity cell inside a larger flow needs that interface too.
  - **Beyond one linear step** — a spatially varying velocity, variable or
    temperature-dependent diffusivity, other `dt`, Dirichlet or mixed walls,
    3D lattices other than the trained periodic cube, and multi-step
    composition all break the diagonalization this operator relies on. Each
    needs its own dataset and its own regime check.
