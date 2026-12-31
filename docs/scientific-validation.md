# Scientific verification, validation and uncertainty

This guide defines the evidence policy proposed in the
[scientific roadmap](scientific-roadmap.md). The [capability matrix](capability-matrix.md)
links to existing implementations and tests. A generated evidence registry
exists (`scripts/check-evidence.py`): 92 entries plus 8 constants at audit
revision `2026-12-29-review`. Every entry records a `review_status`: 27
entries from the Wave-1 slices (EQ-01…EQ-05, PM-01…PM-12, EX-01…EX-03,
EN-01…EN-07) are `independent`; the other 65 are `provisional` owner
assessments and have not been independently reviewed. The eight constants
are separately owner-audited and are not counted in the entry totals.

**Verification** asks whether the implementation solves its stated equations
correctly. **Validation** asks how well those equations represent observations
for a specific purpose. A model can conserve energy exactly and still predict
the wrong temperature distribution. Test both the balance and the quantity
a user intends to predict.

## Evidence levels

Assign a level to a specific model version, configuration, physical regime
and quantity of interest. Record results for each relevant backend and
precision. Higher levels require the applicable evidence at lower levels.

| Level | Classification | Required evidence |
| --- | --- | --- |
| E0 | Experimental | Governing equations, assumptions, intended use and known omissions |
| E1 | Functionally tested | Automated examples, input validation, failure handling and regression cases |
| E2 | Numerically verified | Exact or manufactured solutions, convergence and relevant physical balances |
| E3 | Independently benchmarked | Agreement with independent reference calculations or established solvers under matched conditions |
| E4 | Experimentally validated | Independent physical measurements, quantified uncertainties and documented agreement for the stated use |
| E5 | Application qualified | Independent expert review, defined operating limits, application-specific assurance and any required approvals |

An unassessed claim stays **Unassessed**. An owner-assessed level on a
`provisional` registry entry is not an independent review result and should
be treated as unconfirmed until a review covering that entry is recorded. An
unavailable backend stays **unverified**. A passing benchmark for one geometry or output cannot
qualify a different geometry, output or coupled system. Reassess affected
evidence when a method, implementation, dataset or operating regime changes.

## Evidence record

Each record should let another researcher reproduce the decision.

| Field | Contents |
| --- | --- |
| Claim | Model and revision, purpose, observable, units, spatial and temporal sampling, applicability bounds |
| Formulation | Equations, approximations, coordinates, material sources, initial and boundary conditions, external work and losses |
| Method | Geometry, mesh, integration, solver tolerances, interface transfers, adaptive decisions and stopping rules |
| Provenance | Input and dataset versions, licenses, checksums, build dependencies, command, random seeds, hardware, driver and precision |
| Reference | Independent derivation, benchmark citation or measurement protocol, calibration split and uncertainty |
| Decision rule | Error metric, tolerance, expected order or invariant and rationale agreed before comparison |
| Outcome | Raw outputs, residuals, failed and skipped cases, uncertainty, evidence level, reviewer and reproducibility instructions |

Keep raw observations separate from processed datasets. Record unit
conversions, interpolation, filtering and resampling. Archive enough
configuration and state to rerun the calculation from a clean checkout.

## Verification procedure

1. Check dimensions, sign conventions, coordinate frames and admissible
   material ranges. Exercise zero forcing, symmetry, limiting cases,
   invalid inputs and recovery from rejected steps.
2. Compare with an exact solution or manufacture a solution with consistent
   forcing and boundary data. Measure both local extrema and suitable field
   norms. Use volume or mass weights on irregular meshes.
3. Refine space, time and coupling intervals separately using at least three
   levels where applicable. Tighten algebraic tolerances to distinguish
   iteration error from discretization error. For errors against an exact
   solution and constant refinement ratio r, estimate observed order as
   `log(error_coarse / error_fine) / log(r)`. Report when errors reach
   roundoff or the sequence has no clear convergence trend.
4. Audit each applicable balance. Compare the change in stored quantity with
   integrated sources, losses and net boundary transfer. Count internal
   exchanges with opposite signs. Report absolute error and define a
   meaningful normalization when the initial total is near zero.
5. Test restart, rollback, domain decomposition and CPU/GPU agreement.
   Compare stochastic ensembles using sampling uncertainty and reproducible
   seeds. For chaotic systems compare physically meaningful statistics over
   a defined window.
6. Reproduce an independent benchmark using matching geometry, material
   data, boundary conditions, nondimensional parameters and sampling.
   Document differences in model assumptions and measurement definitions.

## Benchmark portfolio

These are targets for the program. The [matrix](capability-matrix.md)
identifies available checks. Obtain appropriately licensed data before
claiming an experimental comparison.

| Domain | Reference problems | Quantities to compare |
| --- | --- | --- |
| Mechanics | Pendulum, projectile motion, elastic collisions | Period, trajectory, impulse, momentum and energy |
| Structures | Cantilevers, Euler columns, applicable NAFEMS cases | Deflection, reactions, stress, modes and critical load |
| Fluids | Poiseuille, Ghia cavity, Taylor–Green vortex, DFG cylinder | Profiles, decay, drag and shedding frequency |
| Free surfaces | Ritter dam break and measured MARIN dam-break cases | Front position, water level, pressure history and impulse |
| Heat | Analytical diffusion, Stefan problem and natural convection | Temperature, interface position, heat flux and Nusselt number |
| Compressible flow | Sod shock tube and Sedov–Taylor scaling | Wave locations, density profiles, radius and energy |
| Electromagnetism | Plane waves, cavity resonance and electrostatics | Wave speed, frequencies, potential and field energy |
| Acoustics and optics | Standing waves, impedance interfaces, Snell and Fresnel laws | Phase, amplitude, refraction angle and reflected power |
| Chemistry | Analytical rate equations and independent kinetic data | Species histories, reaction rate and energy balance |
| Earth and structures | Analytical seismic waves and measured shake-table records | Travel time, acceleration, roof displacement and drift |
| Weather and oceans | Atmospheric profiles, convection experiments and wave gauges | Lapse rate, water budget, transport and surface elevation |
| Aerospace | Published airfoil and flight-dynamics datasets | Lift, drag, motion and stability derivatives |
| Astronomy | Kepler orbits and published ephemerides | Position, phase, energy and angular momentum |
| Ecology | Buoyancy and drag solutions, independent animal tracking | Terminal speed, trajectories and group statistics |

## Physical validation and uncertainty

Define the use case, tolerances and independent validation data before
calibration. Reserve held-out observations. When a comparison fails, retain
the failure, record the cause if known and version any revised model.
Reusing the failed case for calibration requires a new independent check.

Quantify measurement uncertainty, uncertain inputs and correlations,
parameter estimation error, numerical error and model discrepancy. Use
sensitivity analysis to identify influential parameters. Use Monte Carlo or
Latin hypercube sampling with recorded distributions and seeds. Report
ensemble size, sampling convergence, confidence or prediction intervals,
and the assumptions behind them. Explain any unquantified contributions.

For example, numerical agreement with a dam-release pressure solution can
support verification of the pressure operator. A claim about peak force on
a coastal building also needs comparable measured loads, sensor bandwidth,
impact timing, force integration and uncertainty in the boundary conditions.
A separate structural response check is required for a displacement claim.

## Release gates

| Gate | Required check |
| --- | --- |
| Engineering | Clean locked builds, formatting, strict Clippy, regression and interface compatibility tests |
| Numerical | Convergence, conservation, stability, applicable invariants and solver failure handling |
| Scientific | Versioned reference comparisons, validation status, uncertainty and known limitations |
| Reproducibility | Input and execution provenance, reproducible results, checkpoint and restart checks where supported |
| Performance | Equivalent-accuracy comparisons, memory profiles and backend-specific correctness on identified hardware |
| Documentation | Working examples, link checks, updated capability records and scientific change notes |

Use the [reproducibility guide](reproducibility.md), [benchmark baselines](benchmarks.md)
and [claims audit](claims-audit.md) as starting points. Preserve the
documented distinction between measured values and asserted bounds. Review
baseline changes with a recorded rationale. Never relax an acceptance
criterion solely to make a failing result pass. Keep experimental features
clearly labeled, surface unsupported configurations and require independent
qualification for safety-critical use.
