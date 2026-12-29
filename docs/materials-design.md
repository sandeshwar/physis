# Materials-by-design loop: MD moduli to FEM check to optimisation

Flagship pipeline demonstration (registry PM-31, evidence level **E2
bounded**): a molecular-dynamics estimate of elastic moduli for a model
solid is recorded as a versioned material, assigned to a beam mesh,
recovered by a continuum FEM solve, and used to size the beam against a
stiffness requirement. The claim is **pipeline consistency only** — the
MD-estimated modulus is recovered by FEM within 2.75% on the imposed-
extension check. It is not experimental validation of argon or of any
real alloy (see [Honest limits](#honest-limits)).

| Step | Implementation |
| --- | --- |
| 1. MD virial elastic estimate | [`crates/physis-sim/src/md.rs`](../crates/physis-sim/src/md.rs): `fcc_lattice`, `MdSystem::pressure_tensor`, `estimate_uniaxial_moduli` |
| 2. Versioned material record | [`crates/physis-sim/examples/materials_design.rs`](../crates/physis-sim/examples/materials_design.rs) step 2; record schema in [materials](materials.md) |
| 3. Registry write + assignment | `physis-materials` registry/assignment APIs (see [materials](materials.md)); example steps 3 |
| 4. P2 FEM continuum check | `physis-equations` P2 vector elasticity (`fem_elastic_p2`); example step 4 |
| 5. Displacement field export | `physis-io` `.npy` writer; example step 5 |
| 6. BFGS aspect optimisation | `physis-equations` `optimize::bfgs`; example step 6 |
| 7. Independent verification driver | [`examples/materials_design_loop.py`](../examples/materials_design_loop.py) (`verify_outputs`, `--self-test`) |

## Run it

```bash
# Rust example (writes loop_summary.json, materials_registry.json,
# displacement.npy into the output directory):
cargo run -p physis-sim --example materials_design -- <outdir>

# Python driver: run the example and verify its outputs,
# or verify an existing output directory without re-running cargo:
python3 examples/materials_design_loop.py --out <outdir>
python3 examples/materials_design_loop.py --skip-run --out <outdir>

# Driver self-test (synthetic fixture only; proves driver logic,
# not the physics — a real cargo run is the real evidence):
python3 examples/materials_design_loop.py --self-test

# MD estimator unit tests:
cargo test -p physis-sim --lib md
```

To inspect the displacement field interactively, serve the output with
the studio field viewer (server-required `.npy` endpoints; offline
`file://` viewing is not claimed) — see
[studio field viewer](studio.md#field-viewer-npy-heatmaps-field-streamlines-and-raymarching-server-required).
The written array has shape `[2197, 3, 1]` (P2 nodes x displacement
components x singleton), C-order from the `physis-io` writer.

## Step 1 — MD virial estimate (static lattice)

Setup: Lennard-Jones FCC solid, `3 x 3 x 3` conventional cells (108
atoms), `epsilon/kB = 120 K`, `sigma = 3.4e-10 m`, cutoff `2.5 sigma`,
reduced density `rho* = 1.09 sigma^-3` (lattice constant
`a = (4/1.09)^(1/3) sigma`), zero velocities. `estimate_uniaxial_moduli`
applies clamped uniaxial strains `-0.004, -0.002, 0.002, 0.004` along
x, recomputes forces and the virial `pressure_tensor` at each strain,
and takes OLS slopes of `stress_xx` (C11) and `stress_yy` (C12) against
strain; E, nu, K follow from the cubic-crystal relations. A regression
intercept absorbs any prestress, so the slopes are strain-derivative
(tangent) moduli at the reference state, not stresses themselves.

Measured reduced values at `rho* = 1.09`: C11 = 109.4, C12 = 63.0,
E = 63.4, nu = 0.365, K = 78.5, C11 slope standard error 0.638.
Equilibrium pressure at this density is 1.268 (reduced units;
1.268359 measured) — the reference lattice is prestressed, which the
slope estimator is designed to absorb. The unit test
`uniaxial_moduli_literature_ranges_and_validation` documents why its
C11 acceptance bound is the broad `[15, 180]`: the initially guessed
ceiling of 90 does not hold for the static T = 0 lattice at
`rho* = 1.09` with cutoff 2.5 (measured 109.43; a finite-difference
energy-derivative cross-check during development gave 110.7), so the
bound was widened around the measured value rather than forcing the
physics. The same tests cover the analytic ideal-gas kinetic term of
`pressure_tensor`, lattice counting, velocity-independence (the
estimate is static by construction), and rejection of degenerate
strain sets.

## Step 2 — Material record

The estimate is recorded as material `lj_fcc_argon_model`, revision 1,
class `Metal` (a registry classification label only — see limits),
applicable 10–80 K and 0–1e8 Pa, with the source string naming the
static virial procedure and the notes carrying the model-solid
disclaimer (below). SI values carried by the record:

| Property | Value | Record uncertainty |
| --- | --- | --- |
| density | 1839.78 kg/m^3 | 0.0 |
| Young's modulus E | 2.671948e9 Pa | 3.41e7 Pa (propagated C11 slope SE, C12 held fixed) |
| Poisson ratio nu | 0.365382 | 0.02 |
| bulk modulus K | 3.308054e9 Pa | slope SE / 3 (propagated) |
| C11 (summary only) | 4.612670e9 Pa | — |
| C12 (summary only) | 2.655746e9 Pa | — |

All temperature coefficients are zero, matching the T = 0 estimate.

## Step 3 — Registry and beam assignment

The record is appended to the 20-record builtin library (21 materials
written), serialised with the format-v1 registry writer, re-parsed,
and looked up by id (round-trip check in the example). A beam mesh
(`10 m x 1 m x 1 m`, verification mesh `n = 6`) has 343 nodes and 1296
elements; a full-coverage assignment of all 1296 elements to
`lj_fcc_argon_model` revision 1 is validated for exact cover and
revision agreement against the written library.

## Step 4 — FEM continuum check (imposed extension)

The MD moduli are converted to Lame parameters and imposed on the beam
in a P2 vector-elasticity solve: both ends clamped, far end displaced
axially by `delta = 1e-3 * L`. The recovered modulus is computed from
the strain energy, `E_check = 2U / (V * (delta/L)^2)`:

- `E_check = 2.745338e9 Pa` vs MD `E = 2.671948e9 Pa` — relative
  difference 2.75% (example self-check gate: 5%).
- Mesh choice is documented in the example: at `n = 2` the recovered
  modulus sits about 8% high because the clamped-end boundary layer is
  under-resolved; `n = 6` is used for the verification solve for that
  reason. (`n = 2` is still used for the coarse optimisation probe in
  step 6.)

This is an exactness-of-implementation / pipeline-consistency check:
the FEM implementation recovers the modulus that was handed to it, on
an imposed-extension problem whose strain field is nearly uniform away
from the ends. It validates the transfer plumbing, not the MD
modulus against nature.

## Step 5 — Displacement field

The P2 displacement solution is written to `displacement.npy` with
dims `[2197, 3, 1]` (2197 = 13^3 P2 nodes on the `n = 6` mesh).

## Step 6 — Aspect-ratio optimisation

Beam height (aspect) is sized by BFGS (100-iteration cap) minimising
mass plus a quadratic penalty on stiffness deficit and on leaving the
aspect bounds `[0.5, 3]`; required stiffness is
`k_req = E * 1.5 / L = 4.007922e8 N/m`. Stiffness at a trial aspect is
the coarse `n = 2` probe solve, `k = 2U/delta^2`. The raw objective
gradient (~1e22) is unusable from an identity initial inverse Hessian,
so the objective is divided by the positive constant
`10 * (1e6 * k_req^2) = 1e7 * k_req^2`, which leaves the minimiser
unchanged and makes the gradient O(1) (documented in the example).

Measured optimum: aspect 1.388712, mass 25549.21 kg, stiffness
4.008091e8 N/m against required 4.007922e8 N/m (aspect self-check gate
`[1.3, 1.7]`).

## Step 7 — Summary and driver verification

The example writes `loop_summary.json` (material id, density, E, nu,
K, C11, C12, FEM check value and relative difference, optimum aspect/
mass/stiffness, required stiffness). The Python driver independently
checks: registry record present at revision 1 with four positive
properties; E in `[0.5e9, 20e9]` Pa and sane GPa ranges for the other
moduli; FEM relative difference `< 0.05` (reported and recomputed);
optimum aspect in `[1.3, 1.7]`; optimum stiffness `>=` required; and
`displacement.npy` is a real `.npy` file. Its `--self-test` runs the
same verifier over a synthetic fixture in a temp dir — fixture
evidence only, never a substitute for the real cargo run.

## Honest limits

- **Static T = 0 lattice estimate.** Zero velocities, clamped small
  strains, tangent slopes at one density. No thermal expansion, no
  finite-temperature softening, no anharmonic/phase behaviour; all
  temperature coefficients are zero even though the record states a
  nominal 10–80 K applicable range inherited from the model scale.
- **Model potential, not a specific alloy.** A Lennard-Jones FCC
  solid with argon-like parameters, used as a generic model solid.
  The `Metal` class is a registry label; none of the values are
  measurements of argon or any alloy, and the recorded uncertainties
  cover only slope-regression propagation, not potential-form error.
- **FEM check is implementation consistency, not validation.**
  Recovering the input modulus within 2.75% on an imposed-extension
  solve shows the MD-to-continuum transfer is wired correctly; it
  says nothing about agreement with experiment.
- **Optimisation probe is coarse.** Trial stiffnesses come from an
  `n = 2` mesh with the documented boundary-layer error; the optimum
  is a single-variable, penalty-formulation probe, not a converged
  engineering sizing.
- **Isotropic summarisation.** E/nu/K are derived from C11, C12 via
  cubic-crystal relations; the record is isotropic linear elasticity.
  Shear response beyond that reduction is not estimated here.

## What would extend it

- Finite-temperature MD: temperature-dependent moduli from thermalised
  runs, and thermal conductivity via Green-Kubo integration of the
  heat-current autocorrelation (the `pressure_tensor` virial machinery
  is the starting point).
- Nonzero temperature coefficients fitted per property, replacing the
  current zero-coefficient static record.
- Other lattices (BCC/HCP) and potentials (e.g. EAM-style alloy
  potentials), with the same record/assign/check plumbing reused.
- Measured-property transfer: the same loop fed by, and compared
  against, experimental datasets with provenance — the step that
  would move this from pipeline demonstration toward validation.
- Finer optimisation probes and mesh-convergence reporting on the
  FEM check (the `n = 2` vs `n = 6` boundary-layer gap documented
  above is the first entry in that study).

Evidence level: **E2 (bounded, pipeline demonstration)** — PM-31.
See the [capability matrix](capability-matrix.md) row
"Materials-by-design loop".
