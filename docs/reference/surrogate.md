# Surrogate reference

`physis-surrogate` advances one scalar field by one fixed coarse step with a
learned operator, then restores the conserved total exactly. A solve opts in
with a `surrogate` clause:

```text
surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
```

The only supported constructor is `learned_operator(...)`. `enforce_conservation`
must be `true`: every step is audited and corrected, so `false` is rejected at
lowering. `error_bound` is accepted as a positive number, but it does not tune
or reject the operator; the accepted regime is fixed per operator below.

The learned operator is a CPU reference, not a general accelerator. Outside the
regimes on this page the CLI runs the ordinary FVM reference and says why. The
design rationale, derivations and the full measurement record are in
[ADR 0014](../adr/0014-learned-surrogates.md).

## Regimes

The CLI selects one of four regimes from the lowered solve:

| Report label | JSON key | Selected for | Lattice and walls | Operator |
| --- | --- | --- | --- | --- |
| `diffusion (32x32 Neumann)` | `diffusion` | 2D conduction-only solve (no momentum law), velocity `(0, 0)` | 32×32 cells on the unit square, Neumann walls | 49 real cosine multipliers, `p, q <= 6` |
| `advection–diffusion (32x32 periodic)` | `advection` | 2D conduction-only solve, uniform nonzero velocity | 32×32 cells on the unit square, periodic walls | 85 complex Fourier multipliers (Hermitian pairs), `|p|, |q| <= 6` |
| `advection–diffusion (16x16x16 periodic)` | `advection3d` | 3D conduction-only solve, or 3D coupled thermal–flow with a held body, no buoyancy and zero velocity | 16×16×16 cells on the unit cube, periodic walls | 365 complex Fourier multipliers (Hermitian pairs), `|p|, |q|, |r| <= 4` |
| `Taylor–Green advection–diffusion (16x16x16 periodic)` | `taylor_green3d` | 3D coupled thermal–flow with a held body, no buoyancy and `field v = taylor_green(A)` | 16×16×16 cells on the unit cube, periodic walls | banded complex matrix, 7,787 weights, coupling `|Δk|∞ <= 1` over the 365 modes |

The 2D advection regime uses the declared constant velocity; it is not updated
by a momentum law. A 2D solve with a momentum law (2D coupled flow), an open
channel, a reaction–diffusion solve or an MPM solve is outside all four regimes
and lowers with a note that it falls back to the FVM reference.

The 3D coupled regimes still run the momentum step (momentum prediction,
Brinkman penalization, pressure projection). Only the energy advance is the
learned operator. The Taylor–Green vortex is frozen for that energy step: a
velocity that evolves under momentum or buoyancy is outside the regime.

### Shared acceptance conditions

Every regime is trained for one unit lattice, one coarse step and one
diffusivity. The CLI checks all of these before running the learned operator:

| Condition | Accepted value |
| --- | --- |
| Lattice | 2D: 32×32 cells, `dx = dy = 1/32 m` (`0.03125 m`). 3D: 16×16×16 cells, `dx = dy = dz = 1/16 m` (`0.0625 m`). |
| State | Every cell is finite and lies in `[0.5, 1.5]`. |
| Smoothness | At most 1 % of the field's L2 energy is above the retained band (`p, q <= 6` for 2D diffusion; `|p|, |q| <= 6` for 2D advection; `|p|, |q|, |r| <= 4` in 3D). |
| Material | Uniform volumetric heat capacity, and uniform diffusivity of exactly `1e-3 m²/s`. |
| Coarse step | The solve's `timestep : local_cfl(max_courant: …)` must give the trained `stable_dt` to within `1e-9` relative. |
| Velocity | 2D diffusion requires velocity `(0, 0)`. 2D advection requires a uniform velocity with `|u| <= 0.12 m/s`. The 3D periodic regime requires velocity zero. Taylor–Green requires `A <= 0.06 m/s`. |

The trained coarse step is `dt = 0.2 dx² / α` for 2D Neumann diffusion
(`0.1953125 s`) and `dt = 0.05 dx² / α` for 2D advection and all 3D regimes
(`0.048828125 s` in 2D, `0.1953125 s` in 3D). The 2D diffusion example therefore
uses `max_courant: 0.8` and the zero-velocity 3D example uses `max_courant: 0.3`.
For advection and Taylor–Green the required `max_courant` depends on the speed;
when the step does not match, the CLI's note prints the value to set.

The sampled Taylor–Green vortex has peak speed `0.0481 m/s` at the reference
amplitude `A = 0.05 m/s`, inside the `0.06 m/s` band. A spatially varying
velocity other than this prescribed vortex, mixed or Dirichlet walls, another
`dt`, another diffusivity, or a 3D lattice other than the trained 16³ cube is
not covered.

## What the report prints

A learned run adds these lines to the text report:

### 2D advection

<!-- surrogate-advection-output -->

```text
surrogate target: FluidThermal
solver: surrogate (learned_operator)
surrogate regime: advection–diffusion (32x32 periodic)
surrogate step: 0.048828125 s
surrogate conservation: 200/200 steps audited, max drift 0.0 (bitwise), worst correction n/a (uniform field), worst field residue 0.0, max |T| ratio 1.0
surrogate agreement vs FVM: 0.0 relative L2
```

### 3D Taylor–Green

<!-- surrogate-taylor-green-output -->

```text
surrogate target: FluidThermal
solver: surrogate (learned_operator)
surrogate regime: Taylor–Green advection–diffusion (16x16x16 periodic)
surrogate step: 0.1953125 s
surrogate conservation: 10/10 steps audited, max drift 0.0 (bitwise), worst correction n/a (uniform field), worst field residue 0.0, max |T| ratio 1.0
steps: 10
```

The fields mean:

- `surrogate target` is the law named by the solve's `surrogate` clause.
- `solver` is `surrogate (learned_operator)` when the learned operator ran. A
  fallback prints `solver: fvm (reference finite-volume)` instead and does not
  print the regime, agreement or audit lines.
- `surrogate regime` is one of the four labels in the table above. The JSON
  report uses the corresponding key from the same table.
- `surrogate step` is the fixed coarse step the operator was trained for.
- `surrogate conservation` is the per-step audit. It reports how many of the
  run's steps had bitwise-zero exact drift (`Z/N`), the largest exact drift
  (`max drift`, printed as `0.0` and bitwise zero), the largest uniform
  correction as a percentage of the initial field range (`n/a (uniform field)`
  when the range is zero), the largest naive re-sum residue of the stored
  cells, and the largest `max |T|` over the run relative to the initial one.
- `surrogate agreement vs FVM` is the relative L2 difference between the final
  surrogate field and the FVM reference of the same regime advanced for the
  same number of steps. A uniform initial field stays uniform in both, so the
  uniform-field 2D examples print `0.0`.

The JSON report carries the same information: `solver`, `surrogate_target`,
`surrogate_regime`, `surrogate_agreement`, the `surrogate_audit` object, and
`surrogate_fallback` when the run fell back. Their exact keys and units are in
the [JSON report reference](json.md#surrogate-fields).

### Conservation audit

The conservation guard runs after every learned step, for every regime. It
measures the exact defect `Q(predicted) - Q(before)` in Shewchuk expansions,
adds the uniform shift `-d / n` to every cell, and folds the rounding of each
cell write back into the ledger. The audited drift is therefore the empty
expansion on every step and is reported as `0.0` (JSON `max_drift_bits: 0`).

The report also exposes the two f64 caveats next to it:

- the worst correction is `|shift|` as a percentage of the initial field range;
- the worst field residue is how far a naive exact re-sum of the stored cells
  alone sits from the target. It is not zero in general: a uniform shift rounds
  differently in each cell, so the audited total is exact while the stored
  field's own sum is conserved to the fix-up's rounding floor.

## Training

The operator is fitted to the `physis-discir` finite-volume step, not to a
continuum symbol. The shipped datasets are generated from the solver (64
training and 32 held-out pairs, SplitMix64 seed `20_261_223`; the
Taylor–Green dataset uses 128 training and 32 held-out pairs) on smooth fields
centred on 1 with an extreme deviation of 0.45. The training loop starts from
the identity map.

- The 2D diffusion operator keeps 49 real cosine multipliers for modes
  `p, q <= 6`. It is trained by full-batch gradient descent with the analytic
  gradient: 15,000 iterations at learning rate 20. Each multiplier is clipped
  to `±(1 - 2^-20)`, so the learned map can contract or flip a mode but never
  amplify one.
- The 2D and 3D periodic advection–diffusion operators keep one complex
  multiplier per Hermitian pair (85 in 2D, 365 in 3D), clipped to modulus
  `1 - 2^-20`. Both train for 20 diagonally preconditioned iterations at
  learning rate 0.5.
- The Taylor–Green operator drops the diagonal assumption: a spatially varying
  velocity couples Fourier modes. It is a banded complex matrix over the
  retained 365 modes, coupling each output mode to input modes within
  `|Δk|∞ <= 1` and their conjugates. The DC row is fixed at the identity and
  does not feed non-DC rows. Each of the 7,787 weights is solved directly from
  the training data by ridge-regularised (`1e-9`) least squares per row.

The analytic gradients and training loop are described in
[ADR 0014](../adr/0014-learned-surrogates.md). The current reference-crate
tests report the following worst held-out one-step error against the FVM
reference and 200-step trajectory difference:

| Regime | Worst held-out one-step relative L2 | 200-step trajectory vs solver |
| --- | --- | --- |
| Diffusion (2D Neumann) | `3.576e-5` | `3.628e-11` |
| Advection–diffusion (2D periodic) | `1.242e-8` at `|u| <= 0.12` | `2.801e-7` at `[0.08, 0.04]` |
| Advection–diffusion (3D periodic) | `2.054e-8` at `|u| <= 0.06` | `8.915e-8` at `[0.04, 0.02, 0.01]` |
| Taylor–Green (3D non-uniform) | `1.081e-3` | `4.853e-4` |

These are library-test measurements on non-uniform fields; the CLI's constant
initial fields do not exercise the error envelope. The ADR records the full
error envelopes and the non-uniform Taylor–Green calibration.

## Fallback

An out-of-regime solve never runs the learned operator. The CLI runs the same
problem with the FVM reference and keeps its numbers. It prints the reason on
standard error, for example:

```text
note: surrogate `FluidThermal`: state is 64x64 but the surrogate was trained on 32x32; falling back to the FVM reference
```

and the text report carries `solver: fvm (reference finite-volume)` in place of
the regime, agreement and audit lines.

The JSON report then adds `surrogate_fallback` with the same reason string. The
planner falls back for any of these:

- the state is not on the trained lattice or spacing, contains a non-finite
  value, leaves the `[0.5, 1.5]` amplitude band, or has more than 1 % of its
  energy above the retained band;
- the diffusivity is non-uniform or differs from `1e-3 m²/s`, or the volumetric
  heat capacity is non-uniform;
- the solve's CFL step does not match the trained coarse step;
- the velocity is outside the trained band, a coupled 3D solve declares a
  nonzero uniform velocity, or a Taylor–Green amplitude exceeds `0.06 m/s`;
- a coupled 3D solve has a released body or buoyancy, both of which make the
  velocity evolve or become non-uniform;
- the learned operator itself rejects a state produced later in the run; the
  CLI discards the surrogate run and restarts from the reference FVM solve.

The 2D coupled, open-channel, reaction and MPM paths are outside the supported
solve kinds and report the fallback note at lowering. `--tiles`, `--amr` and
`--upscale` keep their reference FVM paths and note that the declared surrogate
is not used. A surrogate run always stays on the CPU.
