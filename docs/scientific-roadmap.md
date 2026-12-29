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

| Responsibility | Existing foundations | Planned evolution |
| --- | --- | --- |
| Physical quantities, syntax and symbolic checks | `physis-core`, `physis-syntax`, `physis-physir` | Versioned constants and a common model of fields, entities, laws and interfaces |
| Compilation and discretization | `physis-equations`, `physis-discir` | General solver planning, shared algebra and integration in `physis-numerics` |
| Geometry and physical properties | Geometry, field and material types in existing solvers | `physis-mesh` and `physis-materials` for shared geometry, quality checks and provenance |
| Execution and exchange | CLI orchestration and equation coupling | `physis-runtime` for simulation sessions and `physis-coupling` for transfers |
| Domain models | `physis-sim`, `physis-mpm`, `physis-reaction` | Independently tested models with common lifecycle and diagnostics |
| Spatial and scale management | `physis-space`, `physis-scale`, `physis-surrogate` | Adaptive resolution, multiscale exchange and guarded approximations |
| Compute | CPU solvers, `physis-gpu` and process workers | Common backend selection and `physis-distributed` for cluster execution |
| Scientific assurance | Tests, claims audit and `xtask bench` | `physis-validation` and `physis-uq` for evidence, sensitivity and uncertainty |
| Data and users | `physis-io`, `physis-ffi`, `physis-cli`, Python bindings | Versioned datasets, checkpoints and shared interfaces |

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

```text
physis check model.phys
physis compile model.phys --explain
physis run model.phys --backend auto
physis verify model.phys
physis validate model.phys --dataset measurements
physis converge model.phys
physis uncertainty model.phys
physis benchmark --suite scientific
physis resume checkpoint
physis inspect results.h5
```

Proposed Python workflow with a physical simulation duration in seconds.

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

| Optional integration | Purpose |
| --- | --- |
| NumPy, SciPy and Jupyter | Arrays, numerical analysis and notebooks |
| HDF5 and XDMF | Scientific fields, mesh metadata and checkpoints |
| NetCDF and Zarr | Environmental data and chunked storage |
| VTK and ParaView | Visualization and post-processing |
| Gmsh | Mesh generation |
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

The waves group work by dependency. Verification, performance analysis and
documentation accompany every wave.

| Wave | Deliverable |
| --- | --- |
| 1 | Scientific audit, evidence registry and engineering foundations |
| 2 | Shared runtime, state management and checkpoint architecture |
| 3 | Equation compiler and numerical infrastructure |
| 4 | Geometry, materials and mesh capabilities |
| 5 | Parallel upgrades and verification across every existing physics domain |
| 6 | Conservative multiphysics integration |
| 7 | Independent validation and uncertainty analysis |
| 8 | Hardware acceleration and distributed execution |
| 9 | Scientific APIs, interoperability and visualization |
| 10 | Integrated environments |
| 11 | Molecular, quantum and astrophysical expansion |
| 12 | Multiscale integration and extensibility |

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
clearly labeled until their documented examples run in CI.

The platform succeeds when researchers can describe a physical problem,
import geometry and observations, assign traceable materials, choose suitable
methods, couple scales, run efficiently, inspect errors, test predictions
against measurements, publish reproducible results and extend the system.
Scientific credibility belongs to the tested prediction and its operating
conditions. No platform-wide label can establish it for every application.
