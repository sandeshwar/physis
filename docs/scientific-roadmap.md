# Physis — Universal scientific physics simulation platform

Physis aims to let scientists and engineers describe physical systems with
equations, materials, geometry and interactions, then compute, inspect and
independently reproduce the results. A researcher should be able to add a
physical law without writing a new command-line application.

This is a milestone-driven development plan. Each phase has an acceptance
criterion. Independent work can proceed in parallel, and every domain gets
verification work from the start. The [capability matrix](capability-matrix.md)
describes the current implementation. The [scientific validation guide](scientific-validation.md)
defines the evidence needed to claim accuracy for a specific use.

## Design principles

- **Scientific accuracy and transparency.** Publish governing equations,
  approximations, applicability limits, errors and uncertainties with results.
- **Physical consistency.** Check dimensions, reference frames, constraints
  and the balance of conserved quantities, including external sources and work.
- **Universality and composability.** Support independently developed
  models at different scales through explicit interfaces and exchange laws.
- **Reproducibility and reliability.** Capture inputs, versions and execution
  conditions. Detect instability and leave a recoverable state on failure.
- **Performance and scalability.** Compare CPU, GPU and distributed execution
  at equivalent accuracy. Include memory and data movement in the comparison.
- **Accessibility.** Give the language, Python, notebooks, CLI and interactive
  tools a common execution model and consistent diagnostics.

## Status at HEAD d48b05e

Snapshot against the tree at `d48b05e` (branch `main`). No dates, owners or
metrics are assigned in this table: none were grounded in the tree for these
phases as a whole. **Done** means the phase acceptance below is met as
written; **Partial** means a working slice exists but that acceptance is not
met; **Exploratory** means examples or a vision exist without a committed
programme for the broader items; **Not started** means no corresponding
implementation was found in the tree for the scope named. No phase is marked
Done, because each acceptance criterion as written is broader than the slices
evidenced at HEAD.

The workspace at HEAD has 15 crates under `crates/` (`physis-core`,
`physis-syntax`, `physis-physir`, `physis-equations`, `physis-sim`,
`physis-discir`, `physis-gpu`, `physis-space`, `physis-reaction`,
`physis-scale`, `physis-io`, `physis-ffi`, `physis-mpm`, `physis-surrogate`,
`physis-cli`) plus `xtask` (see [architecture](architecture.md)). Every
`physis-numerics`, `physis-mesh`, `physis-materials`, `physis-runtime`,
`physis-coupling`, `physis-distributed`, `physis-validation` and
`physis-uq` reference below is **PROPOSED** — no such crate exists at HEAD.

| Phase | Status | Evidence today | Blocker / next step |
| --- | --- | --- | --- |
| 0 — Scientific foundations and engineering reliability | Partial | Stage 1 (syntax, typed PhysIR, checker) is done (`README.md` Status; `CHANGELOG.md` "What this is"); dimensional/unit checks in `physis-core`/`physis-physir`; hand-maintained [capability matrix](capability-matrix.md), claims audit and `xtask bench --check` guard; Wave-1 registry landed and since grown slice by slice: machine-readable [`docs/evidence-registry.json`](evidence-registry.json) (92 entries — 85 capability areas plus 7 engineering gates — plus an 8-entry constants registry) generated from `docs/evidence/*.json` slices and validated by `scripts/check-evidence.py --check --check-matrix --check-registry` (run locally; there is no CI workflow in the tree); Wave-1 slices were independently reviewed ([equations](reviews/wave1-equations.md), [physical](reviews/wave1-physical.md), [execution/engineering/CI](reviews/wave1-execution-engineering.md)) with corrections applied (EQ-04 raised to bounded E2, EQ-05 cylinder/Clever & Busse subclaims downgraded from E3); production `g` migrated `9.81 -> 9.80665` with dependent outputs re-pinned; registry freshness gate (`--check-registry`) runs locally; tiers round: regression dashboard landed (`docs/dashboard.md`, 18 metrics from `docs/benchmarks.json` + registry counts via `scripts/bench-dashboard.py`, twice-run diff empty, dated 2314 test-count default kept) (EX-14) | Levels remain E1–E3 with no E4/E5 claimed, and the [validation guide](scientific-validation.md) formal-review programme is still planned beyond the Wave-1 pass; there is no CI workflow in the tree (a drafted workflow was removed before push: the push token lacks the `workflow` scope); gates bite locally via `scripts/fresh-build.sh`, `scripts/check-evidence.py` and the regeneration-checked dashboard (CI remains absent per user decision — local gates + dashboard). Next: formal review programme; re-adding CI requires a workflow-scoped token |
| 1 — Unified simulation runtime | Partial | Wave 2: shared `physis-runtime` crate — `Session` lifecycle (commit-on-success stepping; a rejected step leaves the accepted state, clock, step count and RNG stream unchanged), versioned `Checkpoint` JSON (format v1) preserving solver history (step/time), RNG state, pending events and declared coupled fields, with explicit rejection of incompatible restarts; acceptance tests prove interrupted and uninterrupted runs agree exactly, including a restart at a two-box exchange boundary (`crates/physis-runtime/tests/lifecycle.rs`; [runtime](runtime.md), ADR 0015). Extraction is now complete: `lower`/`constitutive` and then `simulate` with its `equations` reporting submodule moved from the CLI into `physis-runtime`, shared by CLI and FFI as ordinary dependencies (no cross-crate by-path inclusion remains in `physis-ffi` or `physis-cli`). Landed on top: library coupling graph (Jacobi exchange rounds, 1D conservative remap, all-or-nothing rollback) and in-process domain-extension registry trait in `physis-runtime`; `physis run --checkpoint-out` writes a v1 checkpoint for equation programs, `physis resume --model` continues an equation run from checkpoint fields (split-run drift 0 on the tested oscillator; exactness claimed only for fixed-timestep programs), and Python `checkpoint_info` inspects the same format (`crates/physis-cli/tests/checkpoint_cli.rs`). Session-driven CLI loop landed on top: eligible CPU equation programs now execute through the runtime `Session` (one internal equations step per committed session step, replica compensated clock, `--checkpoint-out` written from the session checkpoint) bitwise identical to the direct run on the tested oscillator / heat_3d / stiff-exchange / global-Newton programs (`crates/physis-runtime/tests/session_loop.rs`, EX-13); eligibility since extended: time-dependent terms bitwise via the seeded clock, `Auto` with non-constant self-diffusion bitwise via integrator pinning, isotropic/thermoelastic tensor bitwise via the stepper's `Elasticity2d` branch, pointwise DAE tolerance-level <1e-12 (measured drift 1.9e-13); tensor lowering reachability landed (`physis run` exits 0 for isotropic/thermoelastic, exit 2 with the explicit error for `TensorLaw`, no panic; `classification_cli`) | Session eligibility is extended (time-dependent bitwise, `Auto` non-constant bitwise, tensor/elasticity bitwise, pointwise DAE tolerance-level); remaining fallbacks: `TensorLaw` programs keep the direct path and surface the explicit not-executed error (lowering reachability landed: tensor-classified sources route to the equations path, isotropic/thermoelastic exit 0 via CLI, `TensorLaw` exit 2, no panic), and override-probe rejects keep the direct path; bare `resume` validates/reports only. The coupling graph is library-level with grid-exchange adoption proved (`GridExchangeParticipant` vs legacy `HeatExchange`, EX-04); other `physis-sim` scenario couplings are still bespoke code. Next: parallel/implicit session drivers |
| 2 — Universal equation-to-solver compiler | Partial | `physis-equations` compiles first-order scalar/vector laws on Cartesian 2D/3D grids (periodic/closed boundaries), explicit/line-implicit/auto modes, IMEX and global Newton for nonlinear reaction–diffusion; `physis compile` shows a plan without stepping (`README.md` Solver scope; capability matrix); Wave 3 library slices landed in `physis-equations`: semi-explicit index-1 DAE solver, 2D periodic tensor elasticity, P1 weak-form Poisson FEM, dense symmetric Jacobi eigensolver + BFGS optimisation, and stochastic Euler-Maruyama/Milstein integrators ([numerics](numerics.md), EQ-06..EQ-10); bucket-3 classification landed in the `.phys` compiler: explicit algebraic DAE elimination, nonlinear pointwise DAE in-loop Newton (`Program::dae_pointwise()`), tensor classification with isotropic-2D dispatch and the frozen-temperature `ThermoElastic2d` variant, plus library P1 vector-elasticity FEM (`fem_elastic.rs`) ([numerics](numerics.md), EQ-18/EQ-19/EQ-24); depth-2 library P2 quadratic Poisson FEM on the P1 lift (`fem_p2.rs`, EQ-25); depth-3: spatially coupled Helmholtz DAE classification (canonical `z == <expr> + a*div(grad z)` forms, discrete-eigenvalue note, EQ-18 updated), anisotropic tensor dispatch (`AnisotropicElasticity2d{c=[C11,C22,C12,C66,C16,C26]}`, Sylvester PD, Lame+C/alpha+C errors, isotropic-C bitwise, EQ-30) and P2 vector elasticity FEM (EQ-29); tiers round: DG-in-compiler routing landed — `AdvectionClassification::DgAdvection1d` per-fiber Dg1d (reflected fiber for negative velocity) and `DgAdvection2d` Dg2d at degree 2, bitwise vs direct library, fiber caveat (no 1D language domain; single-axis on 2D/3D periodic grids), initial overrides rejected so the Session probe stays direct (EQ-33) | Bucket-3 classification landed on the `.phys` path: explicit algebraic DAE laws (no `d/dt`; `z == <expr>` / `0 == z - <expr>` and additive analogues) are eliminated by substitution in dependency order, dropped from `Program`/`Solution` and recorded in `Program::algebraic_eliminated()` (EQ-18; analytic `y(1) = -0.5` within `1e-9`), and tensor laws classify as `None`/`TensorLaw`/`IsotropicElasticity2d`/`ThermoElastic2d` with runtime dispatch to `tensor::Elasticity2d` for the isotropic pattern and its frozen-temperature thermoelastic variant only (EQ-19; other tensor laws error honestly at run), while nonlinear pointwise algebraic laws solve in-loop by per-cell Newton (EQ-18; spatially coupled algebraic laws remain the library DAE solver). Remaining: weak-form beyond P1/P2 Poisson + elasticity and general variational compilation; tensor patterns beyond the isotropic/thermoelastic/anisotropic patterns (incl. anisotropic thermoelasticity, coupled thermal evolution); spatially coupled algebraic laws beyond the canonical Helmholtz form (library DAE solver only; spatial DAE classification itself landed in depth round 3); DG beyond the landed routing (3D classification, limiters, degree choice); and eigen/optimisation language integration (eigen/BFGS remain library APIs, sweep/optimize CLI landed separately). Extend classification and generated plans formulation by formulation |
| 3 — Advanced numerical methods | Partial | Flux-form finite volume in `physis-discir` (2D/3D, Heun, TVD-limited upwind, CFL, multigrid-preconditioned CG pressure), tiled/AMR bricks via `physis-discir`/`physis-space`, reaction RK4/Gillespie/tau-leaping, MPM transfers (architecture crate table and validation fixtures); Wave 3 library slices landed in `physis-discir`: BDF2/velocity-Verlet/RK45 integrators, D2Q9 lattice Boltzmann, fixed-particle SPH kernel/heat diffusion, and CSR-PCG sparse algebra with Gershgorin diagnostics ([numerics](numerics.md), EQ-11..EQ-14); bucket-3 slices landed in `physis-discir`, since deepened: 1D nodal LGL DG with SIPG diffusion (degree-2 order ~3, pure-diffusion amplitude error 8.2e-5 at t=1), Fourier spectral, PIC/FLIP MAC particle-grid with incompressible pressure projection on by default, and smoothed-aggregation AMG with anisotropic (`poisson2d_aniso`) and restarted/AMG-preconditioned GMRES robustness slices ([numerics](numerics.md), EQ-20..EQ-23); depth-2: 2D tensor-product nodal LGL DG with SIPG diffusion (EQ-26), PIC/FLIP opt-in free-surface pressure (Dirichlet half-cell packed CG, off by default) and opt-in Fedkiw vorticity confinement (off by default, ~35x retained KE measured vs unconfined baseline); depth-3: 3D tensor-product DG (EQ-27; p2 6.15e-2/1.61e-2/6.32e-3, diffusion rel err 1.9e-3), PIC multiphase opt-in (harmonic face densities) + CSF surface tension (Brackbill sign documented; Young-Laplace 0.936 vs 1.0; hydrostatic filled-tank variant rejected, free-surface pool used), AMG robustness-2 (rotated 9-point exactly symmetric, symmetrised strength fix, ILU(0) exact on tridiagonal 1.9e-15, stationary AMG diverges high-Peclet while AMG-GMRES 6 vs plain 99, ILU-GMRES 7), spectral nonlinear Burgers dealiased (EQ-28; inviscid drift 3.46e-15); tiers round: RANS Spalart-Allmaras + k-omega SST closures at library source-term level (EQ-31, E1 — caller couples `eddy_viscosity_field`, no coupled momentum validation), implicit Newton-Krylov matrix-free BDF1/BDF2 (EQ-32; reaction-diffusion vs dense BDF2 9.6e-14, stiff manufactured 6.3e-5), reacting-flow Strang slice in `physis-sim` (PM-28; see Phase 5), DG compiler routing (EQ-33; see Phase 2) | The slices are mostly library APIs (DG pure-advection laws are now compiler-routed, EQ-33; the rest is not compiler-selected), and each is bounded: DG is 1D/2D/3D periodic linear advection-diffusion only (remaining: limiters/shock capturing, 3D DG classification, non-periodic variants), RANS closures are uncoupled source terms (remaining: coupled flat-plate/channel validation vs the Phase 7 skin-friction dataset — the Tier-5 wiring), implicit Newton-Krylov is fixed-step matrix-free without preconditioning/adaptivity (remaining: preconditioners, adaptive BDF), spectral is 1D periodic linear operators plus dealiased nonlinear Burgers on power-of-two grids (remaining: general nonlinear spectral systems beyond Burgers), PIC/FLIP projection is on by default with opt-in multiphase/CSF (remaining: surface tension only CSF-smeared, no sharp interface; density/EOS physics and wider boundaries; unprojected vigorous FLIP remains documented unstable), and AMG — smoothed aggregation for SPD CSR plus GMRES/AMG-GMRES/ILU-GMRES on tested rotated/anisotropic/convection-diffusion classes (EQ-23) — diverges as stationary iteration on high-Peclet and claims no robustness beyond tested classes (remaining: AMG nonsymmetric beyond tested classes, indefinite systems). SPH here remains fixed-particle kernel/heat diffusion only — no momentum/pressure/advection. Order/stability evidence exists only for tested fixtures |
| 4 — Geometry, materials and physical representation | Partial | `physis solid` reads Gmsh `.msh` volumes and closed OBJ/STL surfaces (`docs/solid.md`); OBJ/STL region restriction for 3D equation systems; flat material bindings and material `phase` blocks in the language. Wave 4 slice landed: `physis-mesh` crate (mesh types, quality diagnostics, repair weld/flip/remove, OBJ/STL readers, Gmsh 2.2 and 4.1 ASCII readers routed by `read_gmsh_any`, STEP `CARTESIAN_POINT` extractor plus `MANIFOLD_SOLID_BREP` walker collecting reachable points, SDF primitives+CSG+marching tetrahedra with measured sphere-volume convergence, tet/hex refinement with volume-preserving reports, structured-grid cut-cell volume fractions, and Rivara longest-edge adaptive tet remeshing, and depth-3 2D Delaunay generation by Bowyer-Watson (empty-circle verified on 200pts, hull area exact, jittered-grid min angle 35.7deg; PM-27; [mesh](mesh.md)); tiers round: 3D Delaunay Bowyer-Watson + prism boundary layers (PM-29; cube layer 0.190 vs naive 0.300, corrected ideal 0.173 documented), 7-round Rivara adaptation-loop test on a manufactured FEM solve (912 elems L2 0.0284 below coarse 0.0342 with uniform 1296), and STEP planar-face brep meshing (PM-30; cube signed volume 1.0 to 1e-9, holes/curved skipped-and-counted) ([mesh](mesh.md)) and `physis-materials` crate (20 builtin records covering all 13 classes, revisioned properties with uncertainties and quadratic-in-T curves — most constant, with fitted water/air density coefficients, unit canonicalization via `physis-core`, physical-admissibility validation, format-v1 JSON registry accepting pre-quadratic files, material-assignment provenance validation; [materials](materials.md), ADR 0016), with CLI commands `physis mesh <file>` and `physis materials list/show/pair`. `physis solid` Gmsh volumes now parse via `physis-mesh` (former tolerated element types 1/2 now rejected); its OBJ/STL surfaces now parse via `physis-mesh` `io::read_obj`/`read_stl` with a validation layer preserving the legacy reader semantics (fixtures identical incl. weighted/bar/cross/STL suites, `solid_mesh_equivalence`) | Remaining: full STEP AP214/brep evaluation and a CAD-kernel decision (planar-face subset meshing landed; curved faces/holes/trimming curves still skipped-and-counted, no CAD kernel); mesher constraints/boundary recovery and constrained Delaunay recovery beyond the landed 2D/3D unconstrained generators (3D Delaunay landed); Gmsh binary 4.1 still rejected; general unstructured/hybrid mesh generation; cut-cell/immersed-boundary solver features beyond structured-grid fractions; dynamic remeshing beyond Rivara-on-tets; tabulated/IAPWS-quality material models, pressure dependence and per-alloy/per-grade material records |
| 5 — Physics domains developed in parallel | Partial | Working slices in many domains: coupled flow+thermal and conduction (2D/3D), reaction 2D/3D spatial SSA, MPM J2/damage/plastic-damage with fluid coupling, `physis-sim` experiments (Unreleased in `CHANGELOG.md`), and the physical-model rows of the capability matrix. Wave 5 domain slices landed as `physis-sim` library modules ([domains](domains.md)): radiation enclosure exchange and van der Waals EOS with the CO2 critical point within 0.2% of experiment, thermoelastic bar, Faraday/solenoid induction, Jones/Fresnel polarisation and two-stream transfer, Darcy groundwater with 1D seismic wave, atmosphere emission temperature/lapse/potential temperature, M2/S2/N2/K1/O1 tides, quaternion RK4 attitude dynamics, J2 orbital perturbations (ISS-like -5.02 deg/day), and Lotka-Volterra/logistic ecology — each with analytic or balance checks at bounded E2 (E1 for the reduced scenarios row); tiers round: reacting flow in `physis-sim` (PM-28 — Strang species+heat splitting, flame-speed ratio 0.829 vs thermal-theory/ZFK-type estimate, heat-proxy conserved 1.5e-11; coupling in sim using physis-reaction Arrhenius, not a discir flow solver) and RANS turbulence closures at library level (EQ-31, E1) ([domains](domains.md)) | The Phase 5 target table (e.g. LES/RANS turbulence, shocks, full electromagnetism, full multiphase, climate-scale atmosphere/ocean) is far broader than the tested slices; no listed domain meets this phase acceptance for every target named. The new slices are library APIs, not compiler-selected models. Reacting flow is a 1D quiescent slice (remaining: advective coupling, detailed chemistry/transport, production turbulence *validation* — coupled RANS vs flat-plate Cf datasets is the pending Tier-5 wiring) |
| 6 — General multiphysics coupling | Partial | Scenario-specific couplings: Brinkman coupled flow–thermal (2D/3D), two-way MPM–fluid drag, reaction wall couple, overlapping-grid heat exchange (`docs/grid-exchange.md`), the `physis-sim` electrothermal experiment, and the eight reduced coupled scenarios with balance checks. A general interaction graph now exists at library level in `physis-runtime` ([runtime](runtime.md)): Jacobi exchange rounds over a frozen per-round field slice, a 1D conservative remap helper, and all-or-nothing rollback of a failed round from pre-round snapshots (bounded E2, EX-04); depth-3: coastal_flooding + ocean_ecosystem scenarios migrated to run_exchange with ZERO measured deviation (bitwise coastal, exact ocean totals) + rollback test (PM-26) | The graph is library-level: six of eight `physis-sim` scenario couplings remain bespoke code (two migrated bitwise/exactly, see Evidence), and the driver has no parallel scheduling or implicit simultaneous solves (remaining: other scenarios bespoke + implicit solves). Architecture not-wired entries (e.g. non-constant traction falling back to Brinkman penalisation) are unchanged |
| 7 — Verification, validation and uncertainty | Partial | [Validation guide](scientific-validation.md) defines evidence levels E0–E5; many convergence/conservation/benchmark fixtures in `physis-discir`/`physis-mpm`/`physis-reaction` tests; `xtask bench --check` baseline guard; claims audit; evidence registry (92 entries / 85 areas, see Phase 0 row; the materials-by-design loop PM-31 is pipeline-consistency evidence only, no E4 follows from it). Wave 7 slice landed: `physis-validation` crate — convergence-order log-log fit, finite-difference Jacobian and simplified Morris screening, seeded Monte Carlo with first-order Sobol indices, and experiment comparison (bias, RMSE, descriptive tolerance-band coverage, normalized chi-squared and explicit reduced chi2) — exposed through the `physis verify/converge/uncertainty/validate/benchmark/inspect` study commands and `compile --explain` ([validation](validation.md)); tiers round: published-correlation datasets in `experiments_data` (Whitaker, Blasius/Schlichting flat plate, sphere drag curve, NACA0012 lift; `compare()` discrimination tests) landed as E1 machinery (EQ-34 — no E4 claimed by the worker or here), CLI `sweep`/`optimize` studying landed (EX-18), and a reproducibility-checked regression dashboard (EX-14) | The mechanism and correlation fixtures exist; **no E4 claim** follows: datasets are correlation-level values (three correlation equations, one approximate digitization), and E4 is pending solver-vs-dataset comparisons (a committed coupled solver prediction vs a provenance-documented dataset with pre-stated criteria, flat-plate Cf via the RANS coupling first) plus measurement campaigns with uncertainty budgets per regime. No E4/E5 is claimed anywhere in the matrix, and no entry was upgraded to E4 in the tiers round. Matrix levels beyond the 27 independently reviewed entries remain provisional owner assessments. Run-based study commands support compiled equation programs only |
| 8 — High-performance computing | Partial | CPU threads, local processes and launched workers for parallel diffusion (`docs/parallel.md`); `physis-gpu` wgpu/Metal paths for thermal steps, coupled momentum/projection, reaction diffusion and tiled/AMR bricks at measured cell thresholds (`README.md` Status). Wave 8 slice landed: `physis-distributed` crate — 1D decomposition with scoped-thread one-cell halo exchange reproducing the serial periodic stencil bitwise, weak/strong scaling-efficiency formulas with a measurement helper, and backend adapters; tiers round: process pipe transport landed (spawned workers over OS pipes, bitwise vs serial at ranks 1/2/4) and MPI transport behind the `mpi` feature landed (real `mpirun -n 3` halo exchange bitwise vs serial plus recompute; distinct tags + odd/even ordering deadlock fix; EX-15 E2) ([distributed](distributed.md)) | Multi-node cluster execution, multi-GPU execution and CUDA/ROCm adapters remain (MPI is localhost-only behind the `mpi` feature; the default build links no MPI library and reports `BackendUnavailable` naming the feature). The Phase 8 metric table is a target, not a met claim across backends; measured weak efficiencies on localhost pipes were 0.26-0.62 (overhead-dominated small sizes), honestly not cluster results |
| 9 — Scientific computing ecosystem | Partial | Actual CLI today: `check`, `compile` (including `--explain`), `fmt`, `run` (including `--backend auto` and `--checkpoint-out`), `simulate`, `environment`, `solid`, `mesh`, `materials`, plus the Wave 9 study commands `verify`, `converge`, `uncertainty`, `validate`, `benchmark`, `inspect`, `sweep` and `optimize`, and `resume` (validate/inspect a checkpoint, or continue an equation run with `--model`) (`crates/physis-cli/src/main.rs`, `crates/physis-cli/src/study.rs`); C ABI and Python ctypes `check`/`run_file`/`run_source`/`run_source_with_duration`/`version` with the Python `Model`/`Plan`/`Result` object layer and JSON-only `Result.export`; JSON/CSV reports; VTK/PNG export plus XDMF-subset, Zarr-like store, `.npy`, pure-`std` NetCDF Classic (CDF-1) and linked-HDF5 (feature `hdf5`) dataset exporters in `physis-io` ([visualization](visualization.md)); bucket-3 studio scene editing and ffmpeg video export landed as process slices (EX-11/EX-12; [studio](studio.md), [visualization](visualization.md)) | NetCDF Classic is real (pure-`std` CDF-1 subset, EX-16) and HDF5 writing is real behind the `hdf5` feature (system library linked, `UnsupportedBackend` without it, never faked; EX-17); MPI transport landed in `physis-distributed` behind the `mpi` feature (EX-15). Remaining: PETSc/SUNDIALS/FMI adapters, MPI libraries/integrations in other crates, notebook/Jupyter integration. Run-based study commands support compiled equation programs only; `uncertainty` perturbs plain-literal initial values only |
| 10 — Interactive scientific visualization | Partial | Collision studio and offline gallery/replays (`docs/studio.md`, `docs/simulations.md`); rendering kept separate from the solver in those examples; VTK/PNG/CSV export. Wave 9 visualisation slice landed at library level in `physis-io::viz` ([visualization](visualization.md)): emission-absorption volume ray marching (uniform-density centre pixel matching the analytic value to the 6 printed decimals), 2D streamlines, exact axis sections, and uncertainty overlays; bucket-3 slice landed: studio scene editing (copy-on-write add/remove/move/velocity ops with stable never-reused ids, `POST /edit/*` endpoints, HTML add/delete/click-move/numeric inputs, offline local-edit fallback) and ffmpeg video export (studio Export video button, CLI `--export-video`, `physis-io::viz` MP4 encoder) ([studio](studio.md), [visualization](visualization.md), EX-11/EX-12); depth-3: studio IDW/RK4 streamlines endpoint + canvas toggle, probe readout with units, Alt-highlight (raymarch skipped: no density field in scene schema) (EX-11 updated); tiers round: studio field viewer landed — server-required `.npy` endpoints (`POST /viz/field` heatmap PNG, `/viz/field-streamlines`, `/viz/raymarch` with the Python raymarcher mirroring `physis-io` conventions under a 64^3 guard; EX-19) | The studio editor remains scoped to collision scenes (spheres, cubes, rods; mesh scenes via modules); there is no general interactive viewer and no 3D streamlines. Remaining: general GUI viewer polish (editing beyond collision scenes, geometry import, material assignment) and in-scene density raymarching (scene schema still has no density field; general `.npy` fields raymarch through the field-viewer endpoints, server-required/offline-documented) — video export itself has landed (EX-12); streamlines/probe landed depth-3 as view-only toy-field features |
| 11 — Integrated physical environments | Partial | `physis environment` coastal scenario, `physis simulate` experiments tie several models together (`docs/environment.md`, `docs/simulations.md`; `README.md` describes the coastal run pieces), and eight reduced coupled scenarios (coastal flooding, earthquake response, bridge failure, landslide, aircraft flight, ocean ecosystem, planetary environment, wildfire) each with internal balance/analytic checks ([domains](domains.md), E1) | The scenarios are reduced toy couplings (1-4 state variables, prescribed forcing, hand-set parameters), not validated forecasts and not yet executions of the runtime coupling graph. Predictive use needs measured boundaries, calibration, convergence studies and observation comparison. Depends on Phase 6 coupling and Phase 4 geometry/materials |
| 12 — Molecular, atomic and quantum physics | Partial | Wave 11 slices landed in `physis-sim` ([domains](domains.md)): Lennard-Jones molecular dynamics in a periodic box (truncated-and-shifted 2.5-sigma potential, velocity Verlet; NVE argon-like relative energy drift measured 3.3e-5 over 2000 steps, asserted <1e-4) and 1D TDSE split-step FFT quantum propagation (norm drift measured 8e-14; harmonic-oscillator half-period sign flip to 1e-6; exact box/harmonic spectra) | Electronic structure and statistical mechanics beyond the MD/TDSE-box slices remain (no Ewald electrostatics, free energies, multi-particle or higher-dimensional quantum propagation), and no continuum benchmark yet checks a microscopically estimated property transferred to a larger scale, as the phase acceptance requires |
| 13 — Planetary and astrophysical simulation | Partial | Newtonian gravity/orbit and idealised solar-radiation examples in `physis-sim` (capability matrix "Gravity and orbits" row; `docs/orbit.md`) and the orbital replay in `docs/environment.md`. Wave 11 astro slice landed ([domains](domains.md)): softened Newtonian N-body (bound-binary leapfrog), Lane-Emden polytropes (n=1 sinc profile and n=1/n=3 first zeros reproduced to ~1e-8 relative in printed fixtures, assertions looser), Schwarzschild perihelion precession within 0.42% of the first-order formula on the tested configuration, plus secular J2 perturbations (ISS-like -5.02 deg/day) | Stellar evolution, galactic dynamics and cosmology remain, as do astrophysical fluids and relativistic interoperability beyond the single Schwarzschild-slice comparison. No astrophysics crate exists; these are `physis-sim` library modules |
| 14 — Multiscale simulation and scientific machine learning | Partial | `physis-space` bricks/AMR; `physis-scale` 2D/3D upscaling, zoom and unsteady zoom runtime; `physis-surrogate` guarded 2D/3D learned steps with FVM fallback inside documented regimes (README; architecture side systems). Wave 12 slices landed: laminate homogenisation bounds (parallel arithmetic / series harmonic identities exact to 1e-12 on hand values, plus a 2D cell problem reproducing them to solver tolerance), POD by method of snapshots reusing the `physis-equations` Jacobi eigensolver, and surrogate fidelity selection as a pure truth-table policy with hysteresis ([numerics](numerics.md), EQ-17) | Learned/scale methods work only in bounded regimes (the surrogate falls back outside its trained diffusion/advection regimes; POD truncation is ensemble energy, not an unseen-regime error bound). The phase acceptance — lower cost at tolerance on independent, out-of-training cases — is still shown only slice-wise, not as a general pipeline |
| 15 — Universal extensible platform | Partial | A vertical slice exists: language, checker, equation and specialised lowerings, CPU/GPU runs, JSON/CSV/VTK reports, and FFI/Python `check`/`run_file`/`run_source` with the `Model`/`Plan`/`Result` layer. Wave 12 slice landed: in-process domain-extension registry in `physis-runtime` (`DomainExtension` trait, `DomainRegistry` dispatch by domain id with duplicate/unknown rejection; [runtime](runtime.md), EX-05), alongside the library coupling graph and the `physis-distributed` domain layer | **Dynamic plugin loading is absent** (no dlopen/plugin ABI; extensions are Rust code linked into the binary — in-process trait registry only), and the `physis-uq`/`physis-coupling` crate names remain PROPOSED (their slices live inside `physis-validation`/`physis-runtime`). The acceptance test (an independent contributor adds a domain without redesigning the core) is demonstrated only at the in-process level; depends on Phases 0–2, 6 and 9 |

**How to use this roadmap.** Committed scope is Waves 1–3 (see
[Delivery and governance](#delivery-and-governance)) until the Phase 0
evidence registry lands. Later phases are exploratory: a phase (or a slice of
it, beyond what the table above already evidences) needs a spike and an
acceptance test before it becomes committed work. Existing Partial slices in
later phases do not by themselves commit the corresponding wave.

## Target architecture

Keep the native Rust core and introduce optional adapters for established
scientific software. Migrate working implementations incrementally. The
[architecture guide](architecture.md) describes existing execution paths.
The diagram below shows the intended destination.

```mermaid
flowchart TD
    A[Physis language, Python, SDKs and visual editor] --> B[Scientific model]
    B --> C[Physical and dimensional verification]
    C --> D[Equation compiler and solver planner]
    D --> E[Geometry, materials and discretization]
    E --> F[Multiphysics and multiscale runtime]
    F --> G[Native solvers]
    F --> H[External solvers]
    F --> I[Validated surrogate models]
    G --> J[Execution scheduler]
    H --> J
    I --> J
    J --> K[CPU, GPU and distributed execution]
    K --> L[Scientific results and diagnostics]
    L --> M[Verification, validation and uncertainty]
    L --> N[Visualization and scientific datasets]
```

The following names describe responsibilities. New crates are proposals.
Extract a library only when its interface and dependency direction are clear.
`physis-mesh`, `physis-materials`, `physis-runtime`, `physis-distributed`
and `physis-validation` now exist as landed slices (see the status table
above); `physis-numerics`, `physis-coupling` and `physis-uq` remain
**PROPOSED** names only — their landed slices live inside
`physis-equations`/`physis-discir`, `physis-runtime` and
`physis-validation` respectively, with no such crates. The actual CLI today is `check`, `compile`, `fmt`, `run`, `simulate`, `verify`, `converge`, `uncertainty`, `validate`, `benchmark`, `inspect` and `resume`, plus `environment`, `solid`, `mesh`, `materials` and `completions` (`crates/physis-cli/src/main.rs`; see the Phase 9 status row).

| Responsibility | Existing foundations | Proposed evolution (PROPOSED = not present at HEAD, not committed) |
| --- | --- | --- |
| Physical quantities, syntax and symbolic checks | `physis-core`, `physis-syntax`, `physis-physir` | PROPOSED: versioned constants registry and a common model of fields, entities, laws and interfaces |
| Compilation and discretization | `physis-equations`, `physis-discir` | PROPOSED: general solver planning, shared algebra and integration in a new `physis-numerics` crate (does not exist) |
| Geometry and physical properties | `physis-mesh` (types, quality, repair, OBJ/STL/Gmsh 2.2+4.1/STEP-point import, SDF meshing, cut-cell fractions, Rivara remeshing) and `physis-materials` (20 versioned records, quadratic-T model, sourced strength, toughness, friction and bounce values, format-v1 JSON registry) | PROPOSED: CAD kernel behind the STEP walker; general mesh generation (see Phase 4 row) |
| Execution and exchange | `physis-runtime` hosts the shared lowering, the `simulate` driver, `Session`/checkpoint lifecycle, the Jacobi coupling graph with rollback, and the in-process domain-extension registry | PROPOSED: `physis-coupling` crate (does not exist; the graph lives in `physis-runtime`); Session-driven CLI loop; parallel/implicit exchange drivers |
| Domain models | `physis-sim`, `physis-mpm`, `physis-reaction` | PROPOSED: independently tested models with common lifecycle and diagnostics |
| Spatial and scale management | `physis-space`, `physis-scale`, `physis-surrogate` | PROPOSED: adaptive resolution, multiscale exchange and guarded approximations beyond the existing slices |
| Compute | CPU solvers, `physis-gpu`, `physis-discir` process workers, and `physis-distributed` (thread halo exchange, scaling formulas, adapters) | Process-pipe transport landed (default build) and MPI transport landed behind the `mpi` feature (localhost measured); PROPOSED remaining: multi-node/multi-GPU transports under the same domain layer (multi-GPU adapters still report `BackendUnavailable`; default build links no MPI library) |
| Scientific assurance | Tests, claims audit, `xtask bench`, and `physis-validation` (convergence fit, FD Jacobian/Morris, Monte Carlo/Sobol UQ, experiment comparison) behind the study commands | PROPOSED: `physis-uq` crate (does not exist; UQ lives in `physis-validation`); E4 measurement campaigns per regime |
| Data and users | `physis-io` (VTK/PNG, XDMF subset, Zarr-like store, `.npy`, pure-`std` NetCDF Classic, linked HDF5 behind `hdf5` feature), `physis-ffi` (C ABI incl. `physis_run_source[_with_duration]`), `physis-cli` study commands, Python ctypes bindings with the `Model`/`Plan`/`Result` layer; simulation checkpoints (format v1) exist in `physis-runtime` | PROPOSED remaining: HDF5 reader and golden-file/version policy for the linked writer; PETSc/SUNDIALS/FMI adapters; notebook/Jupyter integration (MPI transport landed in `physis-distributed`) |

## Phase 0 — Scientific foundations and engineering reliability

Audit governing equations, supported regimes, missing implementations,
numerical approximations and known failure modes. Establish a versioned
physical constants registry with units, sources and uncertainties. Standardize
SI conversion and dimensional verification.

Build a machine-readable capability and evidence registry. Extend clean,
locked builds and automated testing across Linux, macOS and Windows. Track
formatting, strict Clippy, compatibility, resource usage, scientific changes,
documentation and separate numerical and performance baselines.

**Acceptance.** Each existing solver has a reproducible example, owner,
mathematical formulation, limitations, tests and a reviewed evidence record.

## Phase 1 — Unified simulation runtime

Extract shared lowering and execution from the CLI into reusable libraries.
Replace direct source imports by the FFI with calls into the shared runtime.
Keep existing programs and host interfaces working during migration.

Define a solver lifecycle covering initialization, input fields, stable step
estimation, trial advancement, diagnostics, acceptance, rollback and state
serialization. The runtime owns clocks, event scheduling, adaptive stepping,
pause and resume, deterministic execution options, resource allocation and
failure recovery. Checkpoints must preserve solver history, random streams,
pending events and coupled state. Reject incompatible restarts explicitly.

**Acceptance.** Rust, C, Python and CLI runs agree within declared tolerances.
Interrupted and uninterrupted runs agree, including a restart at an exchange
boundary. A rejected step leaves the previous accepted state usable.

## Phase 2 — Universal equation-to-solver compiler

Extend the [equation compiler](equations.md) to classify supported equations
and generate inspectable numerical plans.

| Formulation | Required capability |
| --- | --- |
| Ordinary and partial differential equations | Explicit and implicit evolution, spatial operators and general initial conditions |
| Differential-algebraic systems | Constraint-aware integration and consistent initialization |
| Nonlinear coupled systems | Sparse Jacobians, Newton–Krylov solvers and preconditioning |
| Stochastic systems | Reproducible random streams and stochastic integrators |
| Tensor equations | Indexed operations and coordinate transformations |
| Conservation laws | Conservative flux construction where mathematically justified |
| Variational forms | Weak-form finite element compilation |
| Eigenproblems and optimization | Modal analysis, stability, sensitivities and automatic differentiation |

Support prescribed values and fluxes, mixed and periodic conditions,
moving boundaries, contact interfaces and time-dependent forcing. Resolve
dependencies, verify dimensions, construct sparse operators and estimate
stability limits. Explain the selected discretization, solver, precision and
hardware. Diagnose unsupported formulations at the source location.

**Acceptance.** New heat, wave, transport, elasticity and coupled reaction
problems can be expressed without dedicated CLI implementations. Generated
solvers converge against independent reference solutions.

## Phase 3 — Advanced numerical methods

- **Space.** Develop finite differences, finite volumes, finite elements,
  discontinuous Galerkin and spectral methods. Support material points,
  smoothed particle hydrodynamics, PIC/FLIP, lattice Boltzmann and adaptive
  refinement where suitable.
- **Time.** Provide explicit and implicit Runge–Kutta methods, backward
  differentiation formulas, implicit-explicit and symplectic integration,
  adaptive and multirate methods, and event handling.
- **Algebra.** Share sparse matrices, matrix-free operators, direct solvers,
  conjugate gradients, GMRES, geometric and algebraic multigrid,
  preconditioners, nonlinear continuation and conditioning diagnostics.

**Acceptance.** Each supported method documents its order, stability
conditions, failure diagnostics and convergence against reference problems.

## Phase 4 — Geometry, materials and physical representation

Support convex, non-convex, parametric and constructive geometry, signed
distance fields, CAD interchange, moving and deformable boundaries, terrain,
bathymetry and geographic coordinates. Extend OBJ, STL and Gmsh support with
STEP adapters, mesh repair and quality diagnostics. Cover structured,
unstructured, triangular, tetrahedral, hexahedral and hybrid meshes, cut
cells, immersed boundaries, adaptation and dynamic remeshing.

Build a versioned library for metals, concrete and masonry, wood and
vegetation, soil and rock, liquids, gases, glass, ceramics, polymers,
composites and semiconductors. Record source, units, uncertainty,
temperature and pressure dependence, constitutive assumptions and
applicable ranges for each property.

**Acceptance.** Imported geometry can be assigned traceable material models,
discretized and refined with quantified error. Geometry checks identify
unsupported inputs and document what remains the mesher's responsibility.

## Phase 5 — Physics domains developed in parallel

Each domain shares numerical and verification infrastructure. These targets
include extensions to working capabilities in the [matrix](capability-matrix.md).

| Domain | Development objectives |
| --- | --- |
| Classical mechanics | Gravity and force fields, rigid bodies, continuous collision detection, spin, friction, rolling resistance, joints, articulated mechanisms and constraint stabilization |
| Structural mechanics | Nonlinear beams, shells and solids, plasticity, buckling, fatigue, fracture, vibration, progressive failure and soil interaction |
| Fluid dynamics | Compressible and incompressible flow, turbulence including LES and RANS, multiphase flow, free surfaces, surface tension, cavitation, non-Newtonian fluids, shocks and fluid–structure interaction |
| Thermodynamics | Conduction, convection, radiation, thermal expansion, phase transitions, melting, evaporation, condensation, equations of state, entropy and energy budgets |
| Electromagnetism | Electrostatics, circuits, currents, Maxwell equations, induction, magnetic materials, electromechanics and Joule heating |
| Optics | Reflection, refraction, absorption, scattering, diffraction, interference, polarization, spectral properties, radiative transfer and wave optics |
| Acoustics | Propagation, resonance, reflection, absorption, Doppler effects, environmental sound, vibration and structural coupling |
| Chemistry | Reaction kinetics, thermochemistry, equilibrium, reactive transport, combustion, mixing, stochastic reactions and temperature dependence |
| Earth and geology | Terrain, soil mechanics, sediments, erosion, landslides, rockfalls, earthquakes, seismic waves, deformation and groundwater |
| Atmosphere | Pressure, wind, turbulence, humidity, clouds, precipitation, convection, radiation, terrain-driven airflow, regional weather and climate |
| Ocean and marine environments | Currents, surface waves, tides, floods, pressure, salinity, stratification, sediment, animal movement and air–sea interactions |
| Aerospace | Six-degree-of-freedom flight, aerodynamics, stability, propulsion, controls, atmospheric entry and spacecraft mechanics |
| Astronomy | Gravitational systems, orbits, perturbations, tides, stellar radiation and evolution, astrophysical fluids, galaxies and relativistic models |
| Living systems and ecology | Biomechanics, animal movement, vegetation mechanics, population dynamics, ecological interactions, environmental adaptation and resource distribution |

**Acceptance.** Every domain has a numerically verified reference model,
documented equations and limitations, an independent validation strategy
and a backlog of remaining scientific gaps.

## Phase 6 — General multiphysics coupling

Replace scenario-specific orchestration incrementally with an interaction
graph. Each participant declares physical dimensions, state, spatial support,
input and output fields, conserved quantities, stable step, convergence
status and uncertainty. Distinguish prescribed one-way forcing from
two-way exchanges. Support conservative interpolation, subcycling,
adaptive interfaces, explicit and iterative implicit partitioned methods,
and monolithic solves where appropriate. Roll back all participants when
an exchange fails.

| Interface | Quantities to account for |
| --- | --- |
| Fluid and structure | Pressure, traction, displacement, velocity and mechanical work |
| Heat and material | Temperature, thermal strain and energy |
| Electricity and heat | Current, resistance and dissipated power |
| Magnetism and motion | Electromagnetic force and mechanical work |
| Atmosphere and ocean | Heat, wind stress and moisture |
| Earthquake and building | Ground forcing, structural response and reaction loads |
| Water and terrain | Hydraulic forces, sediment and erosion |
| Radiation and atmosphere | Absorbed and emitted energy |
| Vegetation and wind | Aerodynamic loads and motion |
| Gravity and matter | Gravitational acceleration, motion and potential energy |
| Aircraft and atmosphere | Aerodynamic forces and airflow |

**Acceptance.** Coupled solutions converge as the exchange interval and
interface mesh are refined. Each balance closes within a declared tolerance
after accounting for external work, sources, sinks and modeled losses.

## Phase 7 — Verification, validation and uncertainty

Apply the [scientific evidence framework](scientific-validation.md) throughout
development. Record evidence for each model version, configuration, regime
and quantity of interest. Extend the [benchmark suite](benchmarks.md) with
independent reference problems, measurements, convergence studies, parameter
sensitivity, calibration and uncertainty propagation.

**Acceptance.** Published predictions identify the evidence level, numerical
error, applicable regime, assumptions, uncertainty and any failed comparisons.

## Phase 8 — High-performance computing

- **CPU.** Use multicore scheduling, work stealing, SIMD, cache-efficient
  sparse layouts, memory pools, adaptive partitions and NUMA-aware placement.
- **GPU.** Extend wgpu, Metal and Vulkan with resident state, generated
  kernels, asynchronous execution, mixed-precision refinement, hardware
  double precision where available and multi-GPU execution. Evaluate optional
  CUDA and ROCm adapters against measured benefits.
- **Distributed computing.** Add MPI domain decomposition, asynchronous
  halo exchange, distributed sparse matrices, dynamic load balancing,
  cluster checkpoints and recovery.

These are engineering targets for controlled experiments at equivalent
accuracy. The [performance guide](performance.md) and [parallel diffusion
guide](parallel.md) describe existing measurements and deployment checks.

| Metric | Target |
| --- | --- |
| CPU scaling | At least 60% parallel efficiency on eight physical cores for suitable workloads |
| GPU acceleration | At least 3× the throughput of the optimized multicore CPU reference on selected workloads |
| Distributed weak scaling | At least 70% efficiency across four comparable nodes at fixed work per node |
| Regressions | Investigate sustained slowdowns exceeding 10% on controlled hardware |
| Accuracy | Meet the declared scientific tolerances on every supported backend |

Report hardware, core availability, adapter and driver, numerical precision,
initialization, simulation, rendering, data transfer and communication costs.
Include peak and median RAM and VRAM where measurable, CPU and GPU
utilization, throughput and conservation errors. Record unavailable
measurements explicitly.

**Acceptance.** Independent runs reproduce the performance gains on physical
hardware and pass the same scientific checks as the reference implementation.

## Phase 9 — Scientific computing ecosystem

Provide stable interfaces for defining experiments, inspecting execution
plans, running studies and publishing datasets. These examples illustrate
the **proposed** interface. See the [quickstart](quickstart.md) for commands
available today.

Available today (`crates/physis-cli/src/main.rs`,
`crates/physis-cli/src/study.rs`): `physis check`, `physis compile`
(including `--explain`), `physis run` (including `--backend auto` and
`--checkpoint-out`), `physis fmt`, `physis simulate`, plus
`physis environment`, `physis solid`, `physis mesh`, `physis materials`,
the study commands `verify`, `converge`, `uncertainty`, `validate`,
`benchmark`, `inspect`, `sweep` and `optimize`, `resume` (validate/inspect a checkpoint, or
continue an equation run with `--model`), and `physis completions`.
Honest restrictions: the run-based studies support compiled equation
programs only; `uncertainty` perturbs plain-literal initial values only;
`inspect` takes a checkpoint/report JSON or a Zarr directory — there is
no HDF5 reader. See [validation](validation.md) for the command mapping.

```text
physis check model.phys                     # available today
physis compile model.phys --explain         # available today
physis run model.phys --backend auto        # available today
physis verify model.phys                    # available today
physis validate model.phys --dataset measurements  # available today (equation programs)
physis converge model.phys --grids 4,8,16   # available today (equation programs)
physis uncertainty model.phys --param x=1±0.1  # available today (plain-literal params)
physis benchmark --suite scientific         # available today
physis resume checkpoint.json               # available today (validate/report; --model continues)
physis inspect checkpoint.json              # available today (also run reports and Zarr dirs)
```

Python workflow available today (`bindings/python/physis/__init__.py`,
ctypes over the C ABI): `check(source)`, `run_file(path)`,
`run_source(source, duration=None)`, `load(...)`/`Model(source)` with
`Model.check()`, `Plan(model).run(duration=…)` returning a `Result` with
`.json`, `.conservation` and `.validation_status`, and JSON-only
`Result.export(path)`. The duration override rewrites the solve horizon
before lowering; it is not a second integrator. There is no `.h5`
export (`.h5`/`.nc` paths raise honestly) and no notebook/Jupyter
integration. See [runtime](runtime.md#python-and-ffi-entry-points).

```python
import physis

model = physis.load("coastal_system.phys")
result = physis.Plan(model).run(duration=60.0)  # seconds; rewrites the solve horizon
print(result.conservation)
print(result.validation_status)
result.export("simulation.json")  # JSON only; .h5 raises ValueError
```

Dataset-format status today: `physis-io` *writes* VTK `.vti`/`.pvd`,
PNG, an XDMF subset (sidecar XML plus raw binaries, no coordinates), a
Zarr-like directory store (single whole-array `.npy` chunk per array;
no splitting/compression/sharding), `.npy` files, NetCDF Classic
(pure-`std` CDF-1 subset writer/reader, `netcdf_available()` true) and
HDF5 files (system library linked behind `--features hdf5`; without
it `write_hdf5` returns `UnsupportedBackend` naming the feature and
creates no file — never faked). The `solid`
path *reads* Gmsh `.msh` files via `physis-mesh`. The remaining rows
below stay **PROPOSED** integrations (see
[visualization](visualization.md)
for the formats and the backend version policy).

| Optional integration (PROPOSED) | Purpose |
| --- | --- |
| NumPy, SciPy and Jupyter | Arrays, numerical analysis and notebooks |
| HDF5 and XDMF | Scientific fields, mesh metadata and checkpoints (HDF5 writing landed behind the `hdf5` feature; reader remaining) |
| NetCDF and Zarr | Environmental data and chunked storage (NetCDF Classic CDF-1 landed pure-`std`) |
| VTK and ParaView | Visualization and post-processing (VTK `.vti`/`.pvd` writing exists via `physis-io`; a ParaView adapter does not) |
| Gmsh | Mesh generation (reading `.msh` exists via `physis solid`; a Gmsh adapter/API does not) |
| PETSc and SUNDIALS | Sparse algebra and differential equation integration |
| FMI and MPI | External simulation models and distributed communication |

**Acceptance.** A researcher can publish a complete experiment and an
independent user can reproduce it. Every optional adapter has a version
compatibility policy, a reference case and a clear missing-dependency error.

## Phase 10 — Interactive scientific visualization

Extend the [simulation studio](studio.md) with 2D and 3D editing, geometry
import, material assignment and inspection. Add vectors, pressure and
temperature maps, stress and strain, particles, fluid surfaces, volumetric
clouds and smoke, cross-sections, streamlines, trajectories and time series.
Support playback, frame inspection, slow motion, high-resolution image and
video export, side-by-side comparisons and uncertainty visualization.

Keep rendering independent of the simulation. Identify interpolation,
exaggerated scale, illustrative elements and sampled quantities in the view.

**Acceptance.** Users can inspect and compare results from multiple domains
without writing a separate renderer for each solver. Probe values and units
match the underlying datasets.

## Phase 11 — Integrated physical environments

Extend the [coastal experiment](environment.md) with surveyed terrain,
bathymetry, atmospheric circulation, rain, groundwater, rivers, lakes,
oceans, infrastructure, vegetation, marine systems, vehicles, flight,
ground motion, sunlight and gravity. Add interactions in independently
testable increments.

| Scenario | Physical connections to demonstrate |
| --- | --- |
| Coastal flooding | Rainfall drives runoff, water loads structures and deformation changes the flow |
| Earthquake response | Ground and soil motion load structures and release debris |
| Bridge failure | Structural loading, fatigue, contact and water interact |
| Landslide | Water and gravity act on deforming soil and terrain |
| Aircraft flight | Atmospheric conditions influence aerodynamics and controls |
| Ocean ecosystem | Currents, temperature and salinity influence animal movement |
| Planetary environment | Gravity and solar radiation drive atmospheric and climate models |
| Wildfire | Heat transfer, vegetation, airflow and combustion interact |

Provide interactive, research and reference modes for exploration, controlled
studies and high-resolution comparisons. Report the actual models, mesh,
precision, approximations and limitations for each run.

**Acceptance.** Component checks and coupled benchmarks pass independently.
Every claimed interaction has a documented direction and measured error.

## Phase 12 — Molecular, atomic and quantum physics

Introduce independently reviewed modules and external adapters for molecular
dynamics, interatomic interactions, statistical mechanics, microscopic
material characterization, quantum wave equations, electronic structure
and condensed matter. Pass estimated properties to larger scales together
with their uncertainty and domain of applicability.

**Acceptance.** Selected microscopic models reproduce established reference
solutions. A continuum benchmark checks the effect of transferring a
microscopically estimated property.

**Pipeline-level demonstration, acceptance not claimed met.** The materials-by-design loop ([materials-design](materials-design.md), PM-31, E2 bounded) now demonstrates the transfer plumbing: a microscopically estimated modulus (static LJ FCC virial estimate) is passed to a continuum FEM check, which recovers it within 2.75% on an imposed-extension problem. Remaining for acceptance: measured-property transfer backed by experimental data with provenance (not a model potential), finite-temperature microscopic estimates, and electronic-structure methods; the demonstrated check is implementation/pipeline consistency, not validation against experiment.

## Phase 13 — Planetary and astrophysical simulation

Extend gravitational systems and orbital dynamics toward stellar structure
and evolution, radiation transport, astrophysical fluids, planetary climate,
geodynamics, magnetic fields, galactic dynamics and relativistic model
interoperability.

**Acceptance.** Each supported regime demonstrates convergence, appropriate
invariants and agreement with independent reference calculations or
observations. State initial conditions, coordinate frames and time standards.

## Phase 14 — Multiscale simulation and scientific machine learning

Develop hierarchical domains, spatial and temporal adaptation,
homogenization, effective material properties, dynamic model selection,
reduced-order models and conservative resolution transitions. Evaluate
learned operators for parameter estimation, solver selection, error
prediction, workload prediction and acceleration.

Require training provenance, held-out evaluation, quantified error,
applicability bounds, physical checks, unsupported-regime detection and
fallback to a verified numerical method. Record every approximation and
fallback in the results.

The materials-by-design loop ([materials-design](materials-design.md), PM-31) is an in-tree pipeline demonstration, not held-out or out-of-training evidence for this acceptance criterion.

**Acceptance.** A multiscale or learned method reduces measured computational
cost while meeting the scientific tolerance on independent cases, including
tests outside its training regime.

## Phase 15 — Universal extensible platform

Unify user-defined laws, material libraries, solver plugins, reusable
environments, interaction graphs, distributed execution, scientific
visualization and automated experiments. A model author must be able to
specify a representation appropriate to the physical scale and account for
the approximation error when switching representations.

**Acceptance.** An independent contributor adds a scientific domain through
documented extension interfaces, supplies verification cases and publishes
a reproducible experiment without redesigning the platform core.

## Delivery and governance

Organize a lean core team around the following workstreams. Use parallel
agents for development, mathematical review, test design, profiling and
independent code inspection. Separate implementation and verification
responsibilities where practical. Domain experts review scientific
qualification for each intended application.

| Workstream | Responsibility |
| --- | --- |
| A | Programming language and mathematical compiler |
| B | Numerical algorithms and linear algebra |
| C | Geometry, mesh generation and materials |
| D | Runtime and multiphysics coupling |
| E | Domain-specific physics |
| F | CPU, GPU and distributed computing |
| G | Scientific verification and uncertainty |
| H | Python, APIs and scientific data |
| I | Visualization and interactive simulation |
| J | Independent review, integration and release engineering |

### Execution waves

The waves group work by dependency; they do **not** map 1:1 to Phases 0–15.
Each wave groups the phase(s) shown, and together the waves cover Phases
0–15 exactly once. Verification, performance analysis and documentation
accompany every wave.

**Committed scope is Waves 1–3 only**, and only until the Phase 0 evidence
registry lands does committed scope extend further. Waves 4 and above are
**exploratory and deferred until the Phase 0 evidence registry exists**;
each needs a spike and an acceptance test before commitment (see
[Status at HEAD d48b05e](#status-at-head-d48b05e)). Partial slices already in
the tree under later phases (see the status table) are evidence of what
exists, not a commitment to complete those waves.

| Wave | Phases grouped | Commitment | Deliverable |
| --- | --- | --- | --- |
| 1 | Phase 0 | Committed | Scientific audit, evidence registry and engineering foundations — registry landed and independently reviewed ([reviews](reviews/wave1-equations.md)), `g` migrated to 9.80665 (outputs re-pinned), registry freshness gate (`--check-registry`) (see [Status](#status-at-head-d48b05e) Phase 0 row); no CI workflow in tree — local gates only (draft removed: push token lacks workflow scope); the registry has since grown through Waves 2-12 slices and the tiers round to 92 entries / 85 capability areas (bucket-3 EQ-18..EQ-23, depth EQ-24/EX-13, depth-2 EQ-25/EQ-26, EX-11/EX-12 included; depth-3 EQ-27..EQ-30 + PM-27 and tiers EQ-31..EQ-34/PM-28..PM-30/EX-14..EX-19 plus flagship materials-by-design loop PM-31 included; regression dashboard landed, CI still absent per user decision) |
| 2 | Phase 1 | Committed | Shared runtime, state management and checkpoint architecture — `physis-runtime` session/checkpoint slice landed and Wave 2 extraction done: lowering shared via `physis-runtime`, CLI `run --checkpoint-out` + `physis resume` (validate/inspect) + Python `checkpoint_info` landed (see Phase 1 row); extraction since completed including `simulate`/`equations` into `physis-runtime` (no cross-crate by-path sharing remains); Session-driven CLI loop since landed for eligible programs (bitwise vs the direct run, EX-13; `resume --model` continues via `execute_from_state`, session-driven when eligible), and the library coupling graph/domain registry landed on top (see Phase 1 row) |
| 3 | Phases 2–3 | Committed | Equation compiler and numerical infrastructure — Wave 3 library slices landed: DAE, tensor elasticity, P1 weak-form FEM, eigen/BFGS and stochastic EM/Milstein in `physis-equations`; BDF2/velocity-Verlet/RK45, D2Q9 LBM, fixed-particle SPH kernel/heat and CSR-PCG sparse algebra in `physis-discir` ([numerics](numerics.md), EQ-06..EQ-14). Bucket-3/depth update: `.phys` DAE/tensor classification landed (explicit elimination plus nonlinear pointwise in-loop Newton, EQ-18; tensor classification with isotropic dispatch and the frozen-temperature `ThermoElastic2d` variant, EQ-19) and DG/spectral/PIC-FLIP/AMG library slices landed in `physis-discir` (EQ-20..EQ-23), since deepened with SIPG DG diffusion, default-on PIC incompressible projection, AMG anisotropic/GMRES robustness, and library P1 vector-elasticity FEM (EQ-24). Depth-2 update: 2D tensor-product DG (EQ-26), library P2 quadratic Poisson FEM (EQ-25), PIC/FLIP opt-in free-surface pressure and vorticity confinement (both off by default), tensor CLI reachability landed (isotropic/thermoelastic run via `physis run`, `TensorLaw` explicit exit-2 error), Session eligibility extended (EX-13), grid-exchange coupling adoption (EX-04). Depth-3 update: spatial Helmholtz DAE + anisotropic tensor dispatch (EQ-18/EQ-30), 3D DG (EQ-27), PIC multiphase/CSF opt-in, AMG robustness-2, spectral Burgers (EQ-28), P2 elasticity (EQ-29). Remaining: weak-form beyond P1/P2 Poisson + elasticity, general variational/DG-in-compiler, stochastic-form classification, tensor beyond patterns, spatial laws beyond Helmholtz, DG periodic-only/no limiters, general nonlinear spectral systems, sharp-interface PIC tension, AMG nonsymmetric beyond tested classes (see Phase 2-3 rows) |
| 4 | Phase 4 | Exploratory — deferred until Phase 0 registry | Geometry, materials and mesh capabilities — slice landed under the exploratory wave (`physis-mesh`/`physis-materials` crates, `physis mesh`/`materials` CLI commands, PM-13..PM-15; since extended with Gmsh 4.1 ASCII, the STEP brep walker, cut-cell fractions, Rivara remeshing, 20-record quadratic-T materials v2, the `physis solid` Gmsh migration onto `physis-mesh`, and depth-3 2D Delaunay generation (PM-27)); needs spike/acceptance before broader commitment per roadmap rules. Remaining: full STEP AP214/brep evaluation + CAD kernel, mesher constraints/boundary recovery + 3D Delaunay, general unstructured/hybrid mesh generation, cut-cell/immersed-boundary solver features, dynamic remeshing beyond Rivara-on-tets, data-backed material T/P dependence |
| 5 | Phase 5 | Exploratory — deferred until Phase 0 registry | Parallel upgrades and verification across every existing physics domain — slice landed under the exploratory wave: Wave 5 `physis-sim` domain modules (radiation enclosure, vdW EOS critical point, thermoelasticity, induction/solenoid, Jones/Fresnel/two-stream, Darcy groundwater + seismic wave1d, atmosphere, tides, aero6dof attitude, J2 perturbations, ecology; [domains](domains.md), PM-19..PM-25). Remaining: the broader Phase 5 target table (LES/RANS, shocks, full multiphase, climate-scale models) — spike/acceptance required before commitment |
| 6 | Phase 6 | Exploratory — deferred until Phase 0 registry | Conservative multiphysics integration — slice landed under the exploratory wave at library level: `physis-runtime` coupling graph (Jacobi exchange, 1D conservative remap, all-or-nothing rollback; EX-04). Depth-3: coastal_flooding + ocean_ecosystem graph-executed bitwise/exactly (PM-26). Remaining: other scenarios bespoke, parallel scheduling and implicit simultaneous solves |
| 7 | Phase 7 | Exploratory — deferred until Phase 0 registry | Independent validation and uncertainty analysis — slice landed under the exploratory wave as mechanism: `physis-validation` crate (convergence fit, FD Jacobian + Morris, MC/Sobol UQ, experiment compare) behind the study CLI commands (EQ-15/EQ-16, EX-09). Remaining: E4 measurement campaigns with provenance (no E4 claimed), and study support beyond equation programs |
| 8 | Phase 8 | Exploratory — deferred until Phase 0 registry | Hardware acceleration and distributed execution — slice landed under the exploratory wave: `physis-distributed` thread halo exchange (bitwise vs serial), scaling metrics, MPI/multi-GPU explicitly `BackendUnavailable` (EX-06). Remaining: MPI/multi-GPU/CUDA-ROCm backends and met Phase 8 metric targets across backends |
| 9 | Phases 9–10 | Exploratory — deferred until Phase 0 registry | Scientific APIs, interoperability and visualization — slices landed under the exploratory wave: study commands (`verify`/`converge`/`uncertainty`/`validate`/`benchmark`/`inspect`, `compile --explain`), Python `Model`/`Plan`/`Result` + FFI `run_source[_with_duration]`, XDMF/Zarr/npy dataset formats plus tiers-round NetCDF Classic (pure-std CDF-1) and linked HDF5 writing behind the `hdf5` feature, and MPI/process transports in physis-distributed (EX-15..EX-17), `physis-io` visualisation primitives (EX-07..EX-10), plus bucket-3 studio scene editing and ffmpeg video export (EX-11/EX-12). Remaining: HDF5 reader, PETSc/SUNDIALS/FMI adapters, MPI libraries in other crates, notebook/Jupyter integration, general interactive visualisation polish (video export and field viewer landed) |
| 10 | Phase 11 | Exploratory — deferred until Phase 0 registry | Integrated environments — slice landed under the exploratory wave: eight reduced coupled scenarios with balance checks in `physis-sim` (PM-26, E1). Remaining: validated two-way-coupled scenario forecasts (measured boundaries, calibration, observation comparison) and adoption of the runtime coupling graph |
| 11 | Phases 12–13 | Exploratory — deferred until Phase 0 registry | Molecular, quantum and astrophysical expansion — slices landed under the exploratory wave: Lennard-Jones MD (NVE drift 3.3e-5/2000 steps), TDSE split-step FFT (norm 8e-14, sign flip 1e-6), and astro reference models (N-body binary, Lane-Emden zeros, Schwarzschild precession 0.42%) (PM-16..PM-18). Remaining: electronic structure, statistical mechanics beyond MD/TDSE-box, stellar evolution, galactic dynamics and cosmology |
| 12 | Phases 14–15 | Exploratory — deferred until Phase 0 registry | Multiscale integration and extensibility — slices landed under the exploratory wave: laminate homogenisation bounds, POD via `physis-equations` eigen, surrogate fidelity-selection truth table (EQ-17), and the in-process domain-extension registry trait (EX-05). Remaining: general multiscale/ML pipeline with out-of-training acceptance shown beyond slices, and dynamic plugin loading (absent — in-process registry only) |

### Release and documentation

Apply the [release gates](scientific-validation.md#release-gates) to every
release. Preserve implementation history, document architectural decisions
in the [ADR collection](adr/) and include scientific changes in the
[changelog](../CHANGELOG.md). Keep the [README](../README.md),
[capability matrix](capability-matrix.md), [architecture](architecture.md),
[benchmarks](benchmarks.md) and [reproducibility guide](reproducibility.md)
consistent. Generate the matrix from model metadata and benchmark results
once the registry exists.

Add dedicated guides for materials, multiphysics, distributed computing and
plugin development as those interfaces stabilize. Keep proposed commands
clearly labeled until their documented examples pass the local gates (`scripts/fresh-build.sh`).

The platform succeeds when researchers can describe a physical problem,
import geometry and observations, assign traceable materials, choose suitable
methods, couple scales, run efficiently, inspect errors, test predictions
against measurements, publish reproducible results and extend the system.
Scientific credibility belongs to the tested prediction and its operating
conditions. No platform-wide label can establish it for every application.
