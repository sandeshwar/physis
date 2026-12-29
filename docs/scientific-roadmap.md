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
| 0 — Scientific foundations and engineering reliability | Partial | Stage 1 (syntax, typed PhysIR, checker) is done (`README.md` Status; `CHANGELOG.md` "What this is"); dimensional/unit checks in `physis-core`/`physis-physir`; hand-maintained [capability matrix](capability-matrix.md), claims audit and `xtask bench --check` guard; Wave-1 registry landed: machine-readable [`docs/evidence-registry.json`](evidence-registry.json) (27 entries, one per matrix row plus engineering gates, + 8-entry constants registry) generated from `docs/evidence/*.json` slices and validated by `scripts/check-evidence.py --check --check-matrix --check-registry` (run locally; there is no CI workflow in the tree); the slices were then independently reviewed in Wave 1 ([equations](reviews/wave1-equations.md), [physical](reviews/wave1-physical.md), [execution/engineering/CI](reviews/wave1-execution-engineering.md)) with corrections applied (EQ-04 raised to bounded E2, EQ-05 cylinder/Clever & Busse subclaims downgraded from E3); production `g` migrated `9.81 -> 9.80665` with dependent outputs re-pinned; a registry freshness gate (`--check-registry`, failing on a missing/stale merged registry) runs locally | Levels remain E1–E3 with no E4/E5 claimed, and the [validation guide](scientific-validation.md) formal-review programme is still planned beyond this Wave-1 pass; there is no CI workflow in the tree (a drafted workflow was removed before push: the push token lacks the `workflow` scope); gates bite locally via `scripts/fresh-build.sh` and `scripts/check-evidence.py`. Next: formal review programme; re-adding CI requires a workflow-scoped token |
| 1 — Unified simulation runtime | Partial | Wave 2: shared `physis-runtime` crate — `Session` lifecycle (commit-on-success stepping; a rejected step leaves the accepted state, clock, step count and RNG stream unchanged), versioned `Checkpoint` JSON (format v1) preserving solver history (step/time), RNG state, pending events and declared coupled fields, with explicit rejection of incompatible restarts; acceptance tests prove interrupted and uninterrupted runs agree exactly, including a restart at a two-box exchange boundary (`crates/physis-runtime/tests/lifecycle.rs`; [runtime](runtime.md), ADR 0015). Wave 2 extraction landed: `lower`/`constitutive` moved from the CLI into `physis-runtime`, shared by CLI and FFI (FFI no longer `#[path]`-includes them); `physis run --checkpoint-out` writes a v1 checkpoint for equation programs only, `physis resume` validates/inspects a checkpoint file (it does not continue the run), and Python `checkpoint_info` inspects the same format (`crates/physis-cli/tests/checkpoint_cli.rs`) | Remaining Phase 1 migration is narrow: `physis-ffi` still compiles CLI `simulate.rs` by path (transitional, keeping the embedded report identical to the CLI report — the only by-path include left), and the runtime `Session` does not yet drive the CLI `run` step loop: `--checkpoint-out` is written from a completed equation run and `resume` validates/reports, with solver continuation through the library `Session`/`Checkpoint` API |
| 2 — Universal equation-to-solver compiler | Partial | `physis-equations` compiles first-order scalar/vector laws on Cartesian 2D/3D grids (periodic/closed boundaries), explicit/line-implicit/auto modes, IMEX and global Newton for nonlinear reaction–diffusion; `physis compile` shows a plan without stepping (`README.md` Solver scope; capability matrix); Wave 3 library slices landed in `physis-equations`: semi-explicit index-1 DAE solver, 2D periodic tensor elasticity, P1 weak-form Poisson FEM, dense symmetric Jacobi eigensolver + BFGS optimisation, and stochastic Euler-Maruyama/Milstein integrators ([numerics](numerics.md), EQ-06..EQ-10) | Only the first-order Cartesian slice is on the `.phys` path: the Wave 3 DAE/tensor/eigen/FEM/stochastic modules are library APIs, not `.phys` language classification (no DAE/tensor-law classification in the compiler), and there is no general variational (weak-form) compiler beyond the P1 Poisson `fem` slice and the specific tetrahedral heat path. Extend classification and generated plans formulation by formulation |
| 3 — Advanced numerical methods | Partial | Flux-form finite volume in `physis-discir` (2D/3D, Heun, TVD-limited upwind, CFL, multigrid-preconditioned CG pressure), tiled/AMR bricks via `physis-discir`/`physis-space`, reaction RK4/Gillespie/tau-leaping, MPM transfers (architecture crate table and validation fixtures); Wave 3 library slices landed in `physis-discir`: BDF2/velocity-Verlet/RK45 integrators, D2Q9 lattice Boltzmann, fixed-particle SPH kernel/heat diffusion, and CSR-PCG sparse algebra with Gershgorin diagnostics ([numerics](numerics.md), EQ-11..EQ-14) | No DG, no general spectral method, no algebraic multigrid beyond the geometric-multigrid pressure path, and no PIC/FLIP; the Wave 3 slices are library APIs, not compiler-selected discretisations (SPH here is fixed-particle kernel/heat diffusion only — no momentum/pressure/advection). Order/stability evidence exists only for tested fixtures |
| 4 — Geometry, materials and physical representation | Partial | `physis solid` reads Gmsh `.msh` volumes and closed OBJ/STL surfaces (`docs/solid.md`); OBJ/STL region restriction for 3D equation systems; flat material bindings and material `phase` blocks in the language. Wave 4 slice landed: `physis-mesh` crate (mesh types, quality diagnostics, repair weld/flip/remove, OBJ/STL/Gmsh 2.2 readers, STEP `CARTESIAN_POINT` extractor, SDF primitives+CSG+marching tetrahedra with measured sphere-volume convergence, tet/hex refinement with volume-preserving reports; [mesh](mesh.md)) and `physis-materials` crate (14 builtin records covering all 13 classes, revisioned properties with uncertainties and linear-T curves plus applicability ranges, format-v1 JSON registry, material-assignment provenance validation; [materials](materials.md), ADR 0016), with CLI commands `physis mesh <file>` and `physis materials list/show` | Remaining: full STEP AP214/brep evaluation and a CAD-kernel decision (current STEP support is point extraction only; Gmsh support is 2.2 type-4 tetrahedra only); general unstructured/hybrid mesh generation; cut cells/immersed boundaries as general features; dynamic remeshing; richer material temperature/pressure dependence and per-alloy/per-grade records. The `physis solid` path is unchanged and does not yet use `physis-mesh` |
| 5 — Physics domains developed in parallel | Partial | Working slices in many domains: coupled flow+thermal and conduction (2D/3D), reaction 2D/3D spatial SSA, MPM J2/damage/plastic-damage with fluid coupling, `physis-sim` experiments (Unreleased in `CHANGELOG.md`), and the physical-model rows of the capability matrix | The Phase 5 target table (e.g. LES/RANS turbulence, shocks, full electromagnetism, climate-scale atmosphere/ocean) is far broader than the tested slices; no listed domain meets this phase's acceptance for every target named |
| 6 — General multiphysics coupling | Partial | Scenario-specific couplings only: Brinkman coupled flow–thermal (2D/3D), two-way MPM–fluid drag, reaction wall couple, overlapping-grid heat exchange (`docs/grid-exchange.md`), and the `physis-sim` electrothermal experiment | No general interaction graph, conservative subcycling or rollback on failed exchange; capability matrix (Grid exchange row) says a general interaction graph with rollback remains planned, and architecture's not-wired table records non-constant traction falling back to Brinkman penalisation |
| 7 — Verification, validation and uncertainty | Partial | [Validation guide](scientific-validation.md) defines evidence levels E0–E5; many convergence/conservation/benchmark fixtures in `physis-discir`/`physis-mpm`/`physis-reaction` tests; `xtask bench --check` baseline guard; claims audit | Matrix levels are owner-assessed from linked tests, not independent review (no E4/E5 claimed); no machine-readable evidence registry and no `physis-validation`/`physis-uq` crates (PROPOSED); no sensitivity/calibration/uncertainty-propagation pipeline, and per-regime experimental validation is mostly outstanding |
| 8 — High-performance computing | Partial | CPU threads, local processes and launched workers for parallel diffusion (`docs/parallel.md`); `physis-gpu` wgpu/Metal paths for thermal steps, coupled momentum/projection, reaction diffusion and tiled/AMR bricks at measured cell thresholds (`README.md` Status) | No `physis-distributed` crate (PROPOSED), no MPI or multi-GPU execution, no CUDA/ROCm adapter. The Phase 8 metric table is a target, not a met claim across backends |
| 9 — Scientific computing ecosystem | Partial | Actual CLI today: `check`, `compile`, `fmt`, `run`, `simulate`, plus `environment`, `solid` and `completions` (`crates/physis-cli/src/main.rs`); C ABI and Python ctypes `check`/`run_file`/`version`; JSON/CSV reports; VTK/PNG export via `physis-io` | Proposed `verify`/`validate`/`converge`/`uncertainty`/`benchmark`/`inspect` commands, `compile --explain`, and the Python `load`/`compile`/`run` API in Phase 9 do not exist (`physis resume` exists only to validate/inspect a checkpoint file; it does not continue a run); no HDF5/NetCDF/Zarr/PETSc/SUNDIALS/FMI/MPI adapters |
| 10 — Interactive scientific visualization | Partial | Collision studio and offline gallery/replays (`docs/studio.md`, `docs/simulations.md`); rendering kept separate from the solver in those examples; VTK/PNG/CSV export | Studio covers a limited shape/experiment set (spheres, cubes, rods; mesh scenes via modules). The broader Phase 10 list — volumetric rendering, streamlines, uncertainty visualisation, video export — remains to be built as a general layer |
| 11 — Integrated physical environments | Partial | `physis environment` coastal scenario and `physis simulate` experiments tie several models together (`docs/environment.md`, `docs/simulations.md`); `README.md` describes the coastal run's weather, flight, seismic, tree, boulder and marine pieces | Most Phase 11 scenario rows are not demonstrated as validated two-way-coupled scenarios; the environment docs describe a synthetic demonstration, not a forecast. Depends on Phase 6 coupling and Phase 4 geometry/materials |
| 12 — Molecular, atomic and quantum physics | Not started | No molecular-dynamics, interatomic-potential, statistical-mechanics, electronic-structure or quantum crate/module exists in the 15-crate workspace (README Crates table; architecture crate table). Reaction SSA is population kinetics, not molecular or quantum physics | Needs an independently reviewed spike and reference problems before any commitment; do not treat the Phase 12 text as planned-committed work |
| 13 — Planetary and astrophysical simulation | Exploratory | Newtonian gravity/orbit and idealised solar-radiation examples in `physis-sim` (capability matrix "Gravity and orbits" row; `docs/orbit.md`) and the orbital replay in `docs/environment.md` | Stellar structure/evolution, galactic dynamics, relativistic models, planetary climate and geodynamics named in Phase 13 remain planned — the capability matrix says stellar interiors and evolution remain planned. No astrophysics crate exists |
| 14 — Multiscale simulation and scientific machine learning | Partial | `physis-space` bricks/AMR; `physis-scale` 2D/3D upscaling, zoom and unsteady zoom runtime; `physis-surrogate` guarded 2D/3D learned steps with FVM fallback inside documented regimes (README; architecture side systems) | Learned/scale methods work only in bounded regimes (e.g. surrogate falls back outside its trained diffusion/advection regimes); no general homogenisation, dynamic model-selection or ML pipeline, and the phase acceptance (lower cost at tolerance on independent, out-of-training cases) is shown only slice-wise |
| 15 — Universal extensible platform | Exploratory | A vertical slice exists: language, checker, equation and specialised lowerings, CPU/GPU runs, JSON/CSV/VTK reports, and FFI/Python `check`/`run_file` | No plugin or documented domain-extension interface, and the shared runtime/coupling/distributed/validation/UQ crates are all PROPOSED below. The acceptance test (an independent contributor adds a domain without redesigning the core) is not demonstrated; depends on Phases 0–2, 6 and 9 |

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
At HEAD, none of `physis-numerics`, `physis-mesh`, `physis-materials`,
`physis-runtime`, `physis-coupling`, `physis-distributed`,
`physis-validation` or `physis-uq` exists; every such name in the right-hand
column is marked **PROPOSED**. The actual CLI today is `check`, `compile`,
`fmt`, `run` and `simulate`, plus `environment`, `solid` and `completions`
(`crates/physis-cli/src/main.rs`).

| Responsibility | Existing foundations | Proposed evolution (PROPOSED = not present at HEAD, not committed) |
| --- | --- | --- |
| Physical quantities, syntax and symbolic checks | `physis-core`, `physis-syntax`, `physis-physir` | PROPOSED: versioned constants registry and a common model of fields, entities, laws and interfaces |
| Compilation and discretization | `physis-equations`, `physis-discir` | PROPOSED: general solver planning, shared algebra and integration in a new `physis-numerics` crate (does not exist) |
| Geometry and physical properties | Geometry, field and material types in existing solvers | PROPOSED: new `physis-mesh` and `physis-materials` crates (neither exists) for shared geometry, quality checks and provenance |
| Execution and exchange | CLI orchestration in `crates/physis-cli/src/lower.rs`/`simulate.rs` and equation coupling | PROPOSED: new `physis-runtime` crate for simulation sessions and `physis-coupling` crate for transfers (neither exists) |
| Domain models | `physis-sim`, `physis-mpm`, `physis-reaction` | PROPOSED: independently tested models with common lifecycle and diagnostics |
| Spatial and scale management | `physis-space`, `physis-scale`, `physis-surrogate` | PROPOSED: adaptive resolution, multiscale exchange and guarded approximations beyond the existing slices |
| Compute | CPU solvers, `physis-gpu` and process workers | PROPOSED: common backend selection and a new `physis-distributed` crate for cluster execution (does not exist; no MPI crate) |
| Scientific assurance | Tests, claims audit and `xtask bench` | PROPOSED: new `physis-validation` and `physis-uq` crates for evidence, sensitivity and uncertainty (neither exists) |
| Data and users | `physis-io` (VTK/PNG), `physis-ffi` (C ABI), `physis-cli`, Python ctypes bindings exposing only `check`/`run_file`/`version` | PROPOSED: versioned datasets, simulation checkpoints and shared interfaces (none exists at HEAD; simulation checkpoint/restart remains planned) |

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

Available today (`crates/physis-cli/src/main.rs`): `physis check`,
`physis compile` (without `--explain`), `physis run` (including
`--backend auto`), `physis fmt`, `physis simulate`, plus `physis environment`,
`physis solid` and `physis completions`. **PROPOSED — these do not exist at
HEAD and are not committed:** the `verify`, `validate`, `converge`,
`uncertainty`, `benchmark`, `resume` and `inspect` commands, and the
`compile --explain` flag.

```text
physis check model.phys                     # available today
physis compile model.phys --explain         # PROPOSED flag: does not exist
physis run model.phys --backend auto        # available today
physis verify model.phys                    # PROPOSED: does not exist
physis validate model.phys --dataset measurements  # PROPOSED: does not exist
physis converge model.phys                  # PROPOSED: does not exist
physis uncertainty model.phys               # PROPOSED: does not exist
physis benchmark --suite scientific         # PROPOSED: does not exist
physis resume checkpoint                    # PROPOSED: does not exist
physis inspect results.h5                   # PROPOSED: does not exist
```

PROPOSED Python workflow (none of this API exists at HEAD) with a physical
simulation duration in seconds. The actual Python binding today
(`bindings/python/physis/__init__.py`) is a ctypes wrapper over the C ABI
exposing only `check(source)`, `run_file(path)` and `version()` — there is
no `physis.load`, `model.compile`, `plan.run`, `result.conservation`,
`result.uncertainty`, `result.validation_status` or `.h5` export.

```python
import physis

model = physis.load("coastal_system.phys")
plan = model.compile(backend="auto")
result = plan.run(duration="60 s")
print(result.conservation)
print(result.uncertainty)
print(result.validation_status)
result.export("simulation.h5")
```

All rows below are **PROPOSED** integrations — no adapter of these kinds
exists at HEAD, except that `physis-io` already *writes* VTK `.vti`/`.pvd`
files and the `solid` path already *reads* Gmsh `.msh` files (see
[architecture](architecture.md) and [solid heat transfer](solid.md)); those
file formats are not the adapter APIs implied by this table.

| Optional integration (PROPOSED) | Purpose |
| --- | --- |
| NumPy, SciPy and Jupyter | Arrays, numerical analysis and notebooks |
| HDF5 and XDMF | Scientific fields, mesh metadata and checkpoints |
| NetCDF and Zarr | Environmental data and chunked storage |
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
| 1 | Phase 0 | Committed | Scientific audit, evidence registry and engineering foundations — registry landed and independently reviewed ([reviews](reviews/wave1-equations.md)), `g` migrated to 9.80665 (outputs re-pinned), registry freshness gate (`--check-registry`) (see [Status](#status-at-head-d48b05e) Phase 0 row); no CI workflow in tree — local gates only (draft removed: push token lacks workflow scope) |
| 2 | Phase 1 | Committed | Shared runtime, state management and checkpoint architecture — `physis-runtime` session/checkpoint slice landed and Wave 2 extraction done: lowering shared via `physis-runtime`, CLI `run --checkpoint-out` + `physis resume` (validate/inspect) + Python `checkpoint_info` landed (see Phase 1 row); remaining: FFI `simulate.rs` by-path transitional only, runtime `Session` not yet driving the CLI step loop |
| 3 | Phases 2–3 | Committed | Equation compiler and numerical infrastructure — Wave 3 library slices landed: DAE, tensor elasticity, P1 weak-form FEM, eigen/BFGS and stochastic EM/Milstein in `physis-equations`; BDF2/velocity-Verlet/RK45, D2Q9 LBM, fixed-particle SPH kernel/heat and CSR-PCG sparse algebra in `physis-discir` ([numerics](numerics.md), EQ-06..EQ-14). Remaining: `.phys` classification for DAE/tensor/stochastic forms, general weak-form beyond Poisson P1, DG/general spectral/AMG-algebraic/PIC-FLIP (see Phase 2-3 rows) |
| 4 | Phase 4 | Exploratory — deferred until Phase 0 registry | Geometry, materials and mesh capabilities — exploratory slice landed (`physis-mesh`/`physis-materials` crates, `physis mesh`/`materials` CLI commands, PM-13..PM-15); needs spike/acceptance before broader commitment per roadmap rules. Remaining: full STEP AP214/brep + CAD kernel, general unstructured/hybrid mesh generation, cut cells/immersed boundaries as general features, dynamic remeshing, richer material T/P dependence and per-alloy records |
| 5 | Phase 5 | Exploratory — deferred until Phase 0 registry | Parallel upgrades and verification across every existing physics domain |
| 6 | Phase 6 | Exploratory — deferred until Phase 0 registry | Conservative multiphysics integration |
| 7 | Phase 7 | Exploratory — deferred until Phase 0 registry | Independent validation and uncertainty analysis |
| 8 | Phase 8 | Exploratory — deferred until Phase 0 registry | Hardware acceleration and distributed execution |
| 9 | Phases 9–10 | Exploratory — deferred until Phase 0 registry | Scientific APIs, interoperability and visualization |
| 10 | Phase 11 | Exploratory — deferred until Phase 0 registry | Integrated environments |
| 11 | Phases 12–13 | Exploratory — deferred until Phase 0 registry | Molecular, quantum and astrophysical expansion |
| 12 | Phases 14–15 | Exploratory — deferred until Phase 0 registry | Multiscale integration and extensibility |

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
