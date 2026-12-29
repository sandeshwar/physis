# Changelog

## What this is

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings and
solver strategy in math-aligned syntax, with the long-term goal of a compiler
that checks dimensions, topological form, frame and conservation before
generating numerical code. The current tree is a 14-member workspace (13
crates in `crates/` plus `xtask`) that runs a vertical slice end to end:
**Stage 1 (syntax, typed PhysIR and the checker) is done**, much of
**Stages 2–3 (lowering and library-level solvers) is implemented across the
crates**, and **Stages 4–5 (hardware backend for the whole stack and the
scale/renormalisation runtime) have not been attempted** beyond the slices
listed below.

## Unreleased

- Moving rigid bodies conserve phase heat as the grid mask changes. Reports
  include remapping residuals and the cell-volume weights used to integrate
  exported fields. CPU and GPU paths share the displacement limit.
- Adaptive heat solves retain per-cell material properties. The energy ledger
  accounts for heat crossing the outer boundary.
- Particle transfers preserve translation at grid walls. Sparse advection
  observes the upwind stability limit and refreshes newly active tiles.
- Explicit reactant inventories limit reactions. Omitted co-reactants use
  a reported reservoir. Stochastic reactions and diffusion reserve available
  molecules before changing counts.
- The compiler checks spatial derivatives, initializers, interface conditions
  and reaction declarations. Formatting preserves unary equation boundaries.
- Host bindings and the CLI enable the same learned operator by default.
  Unsupported spectral sizes return an error. Grid reports preserve unequal
  axis spacing and upscaling supports single-cell axes.
- Fine adaptive steps now sample the same coarse state throughout each time
  window. This prevents artificial hot and cold cells at refinement boundaries.
- Wall contact balances volume and momentum. The solver accounts for cold
  bodies when limiting buoyancy steps and follows torque-induced rotation.
- Sparse reaction grids retain fractional transfers as they grow. Concurrent
  reaction channels share one inventory and wall settings can be replaced.
- Cyclic properties and ambiguous bindings produce diagnostics. Signed
  quantities preserve their units. Surrogate validation rejects incompatible
  grids, spectral bands and training inputs.
- See the [review and verification results](docs/code-review.md) for regression
  tests, measurements and build-tool changes.

## 0.2.0 — 2026-12-24

The first tagged release, covering the 215 commits landed since the Stage 1
scaffold (`7c671f6`).

### Language

- `physis-core`: exact dimensional type system with rational exponents.
- `physis-syntax`: lexer, AST, parser, formatter and the reference examples;
  3D domain and body declarations with geometry checks.
- `physis-physir`: typed symbolic calculus and discrete forms; 3D physical IR.

### Checker

- Dimensional, conservation, stoichiometry, frame and interface checking in
  `physis-physir`; all six reference examples check cleanly (`ok: 4`–`12`
  items depending on the module).
- Spec resolutions recorded in ADR 0005 (topological form from the type
  constructor, `conserves` term matching, species resolution, interface frames,
  domain set difference and boundary variables).

### Solvers

- `physis-discir`: 2D finite-volume core with CFL control and conservation
  accounting; 3D grid, field and flux-form solver; direction-consistent upwind
  faces in 2D and 3D with a four-direction regression test; incompressible
  momentum, pressure projection, Boussinesq buoyancy and immersed no-slip;
  rigid-body translation and rotation in the coupled flow; 3D lid-driven
  cavity benchmark with a strengthened pressure preconditioner; tiled solver,
  adaptive refinement (`--amr`) and 4-bucket reporting.
- `physis-space`: sparse hierarchical bricks with two-level local
  time-stepping and sleep/wake; brick split/merge with conservative reflux;
  n-bucket time stepping with refinement triggers; 3D sparse tiles, schedule
  and 3D octree refine split/merge.
- `physis-scale`: upscaled effective coefficients with bounds and on-demand
  zoom; unsteady zoom runtime with patch lifetime; 3D upscaling.
- `physis-mpm`: 3D material point method with neo-Hookean elasticity, APIC
  transfer, exact mass ledger, damage and fracture-energy accounting,
  viscoelasticity, J2 plasticity, and a library-level two-way coupling to the
  incompressible flow; 3D material validation.
- `physis-reaction`: mass-action, Michaelis–Menten and Arrhenius rate laws,
  RK4 and stochastic solvers, a continuum bridge; spatial stochastic chemistry
  on tiles with finite-permeability walls; multiple reactions and tracked
  products; 3D spatial stochastic chemistry and spatial tau-leaping.
- `physis-surrogate`: a conservation-bounded learned coarse step, plus
  advection–diffusion and 3D periodic regimes with regime fallback in the CLI.
- `physis-cli`: `run` lowers examples onto the FVM, reaction, MPM and 3D
  paths; coupled thermal-flow, tiled conduction (`--tiles BX BY`), adaptive
  refinement (`--amr`), surrogate `solve` clause, and `--vti`/`--png`/`--pvd`
  export flags.

### GPU

- `physis-gpu`: wgpu/Metal compute path with a throughput example; dense
  five-point stencil; double-single `(hi, lo)` mixed precision with a
  host-side conservation audit; delegated thermal transport kernels; pressure
  projection on the device with angular-body motion; coupled thermal step with
  a staggered velocity; fused transport, batched submission and device timing;
  device-resident velocity between 3D projection and transport; 3D pressure
  projection with coarse-grid correction; reaction diffusion on the device;
  Dirichlet and periodic boundaries for 3D transport.
- Device thresholds are documented in the README and language reference:
  reaction diffusion and the 2D coupled projection at 65,536 cells, the 3D
  coupled projection and thermal diffusion at 32,768 cells, with a host note
  below each threshold.

### Biology

- `examples/tissue_oxygen_2d.phys`: Michaelis–Menten aerobic respiration with a
  finite-permeability capillary wall coupled to the reservoir concentration;
  runs through the reaction path and `physis run --json`.
- 3D tissue example on the spatial 3D solver; multiple reactions with tracked
  products.

### Adaptation

- Sparse bricks with conservative reflux, local time stepping, sleep/wake,
  n-bucket stepping and refinement triggers; AMR with 3D flux-residual
  reporting (four buckets); unsteady zoom runtime with patch lifetime and
  retirement; tiled conduction example `examples/conduction_2d.phys`.

### Embedding

- `physis-ffi`: C ABI and pure-`ctypes` Python bindings; hosts emit the same
  JSON report as the CLI; rebuild lock serialises host library rebuilds.
- `physis-io`: 2D/3D and vector field export (VTK, PNG) and PVD time series.
- `examples/embed`: C and Python host examples.

### Docs / guards

- `docs/architecture.md`, language reference, grammar, quickstart,
  reproducibility and examples README, kept level with the running code.
- `docs/adr/0001`–`0014`: the implementation decisions behind each slice.
- `xtask bench` baseline guard (`docs/benchmarks.json`), `scripts/check-claims.sh`
  and `docs/claims-audit.md`, `scripts/fresh-build.sh` clean-checkout
  verification, CI matrix, and a mutation sweep for parser, checker and
  lowering.

### Measured highlights

Numbers below are quoted from the ADRs, README and `docs/benchmarks.md`; the
command listed reproduces each one.

| Area | Measurement | Reproduce |
| --- | --- | --- |
| GPU | `2.6e9` cell updates/s on an Apple M4 Max (512×512, 100 iterations, 40-core GPU) | `cargo run --release -p physis-gpu --example throughput` |
| GPU precision | double-single costs `1.30–1.56×` plain `f32`; 500-step error `1.26e-13`; 5000-step drift `2.81e-14` | `cargo test -p physis-gpu` (ADR 0009) |
| 2D accuracy | `advection_2d_order` `1.9498`, `advection_3d_order` `1.8821` | `cargo run --release -p xtask -- bench` |
| Conservation | hot-sphere energy drift `0`, tissue oxygen drift `2.764e-16` | `cargo run --release -p xtask -- bench` |
| MPM | bar wave speed error `−1.373e-3`, free-fall `2.3e-12` relative, undamped vibration energy drift `0.846 %` | `cargo test -p physis-mpm` (ADR 0013) |
| Spatial SSA | diffusion length `3.0029` cells | `cargo run --release -p xtask -- bench` |
| Upscaling | laminate tensor error `0` to `1.25e-15`; uniform coarse solve `< 1e-9` | `cargo test -p physis-scale` (ADR 0010) |
| Surrogate | held-out L2 `3.6e-5` worst, `0.0` bitwise drift every step | `cargo test -p physis-surrogate` (ADR 0014) |
| Coupled GPU | 4.5× faster at 256², 25.8× faster at 512² against the mixed path (release) | `physis run examples/hot_sphere_2d.phys --grid 256 --backend gpu` (README) |

### Known gaps

- `physis run` is not a general physics engine: five lowered paths only, with
  `SoftVolume3D` and the surrogate `solve` clause unsupported on the run path.
- `--tiles` and `--amr` are limited to the 2D conduction path; coupled, 3D and
  reaction runs reject them.
- MPM fluid coupling and damage integration are library-level only.
- The 3D coupled default grid stays conduction-only above the solver budget;
  semantic diagnostics name declarations rather than source spans.
- `docs/claims-audit.md` records 6 stale and 17 unguarded claims at this
  release; the README test count is among the stale entries.
