# Architecture: from a `.phys` file to a GPU kernel

This page follows one source file through the workspace as it exists on `main`:
the crates that touch it, the checks that can reject it, the configuration the
CLI builds from it, the numerical paths that can advance it
(plus the tiled and adaptive conduction modes), and the report that comes
out. It is written against the code, not the ADRs; where the prose and the code
disagree, the code wins. Every command and output block below was executed on
this worktree with the debug binary built from it.

Three diagrams accompany the text:

- [Pipeline](diagrams/pipeline.svg): source to report, with side systems attached.
- [Conservation](diagrams/conservation.svg): what each stage guarantees, and how.
- [GPU and host](diagrams/gpu-host.svg): which arithmetic runs on the device.

All three are hand-written SVG using `currentColor`, so they follow the reader's
light or dark theme.

## The system in one diagram

![Pipeline: source to report with side systems](diagrams/pipeline.svg)

The workspace contains nineteen libraries, the `physis-cli` driver and
the `xtask` repository task runner. The diagram predates the equation
compiler, simulation library and CLI field export through `physis-io`.
The [simulation commands](simulations.md) use the same 3D masks and 2D and
3D flow solvers as `physis-discir`. For a standalone `experiment`, the
PhysIR checker validates the model, computes constant quantities in SI and
builds a parameter list. `physis run` applies command-line overrides and
resolves input meshes relative to the module. It then uses the same driver
as `physis simulate`. The wave model can dispatch a periodic Yee update
through `physis-gpu`. Other experiments use the CPU.

`physis-mpm` runs through the `SoftBody<Material>` lowering,
`physis-space` runs through `physis-discir`'s tiled and adaptive brick modules
when `--tiles BX BY [BZ]` or `--amr` is passed for a 2D or 3D conduction path,
`physis-reaction`'s spatial 2D and 3D solvers run through the reaction
lowerings, `physis-scale` runs through `--upscale` and `--zoom-runtime` on the
2D and 3D conduction paths, and `physis-surrogate` runs a learned step in 2D or
3D when a `surrogate`
solve clause lies inside the operator's regime (and otherwise reports the FVM
fallback).

| Crate | Role | Depends on | On the `physis run` path? |
| --- | --- | --- | --- |
| `physis-core` | Exact rational dimensions, units and quantities | nothing | yes, through every stage |
| `physis-syntax` | Lexer, AST, parser, formatter | nothing | yes |
| `physis-physir` | Symbolic translation, dimensional/topological/frame/conservation/stoichiometry/interface checks | `core`, `syntax` | yes |
| `physis-equations` | Compile and integrate scalar and vector evolution laws and couple thermal fields | `core`, `syntax`, `physir` | yes |
| `physis-sim` | Geometry and simulation models | `discir` | yes, for `experiment` files and `physis simulate` |
| `physis-cli` | Driver for checking, compiling, formatting, execution, study commands and export | `clap`, `core`, `syntax`, `physir`, `equations`, `sim`, `blocks`, `discir`, `gpu`, `io`, `scale`, `reaction`, `mpm`, `mesh`, `materials`, `runtime`, `validation`, optional `surrogate` | yes |
| `physis-discir` | CPU finite-volume transport, coupled incompressible flow (2D/3D), CFL control, local sub-stepping, 2D/3D tiled bricks, 2D/3D adaptive refinement, multigrid 3D pressure, conservation ledger | `core`, `space` | yes (coupled 2D/3D flow, thermal 2D/3D and both reaction steps; tiled and adaptive 2D/3D conduction) |
| `physis-gpu` | `wgpu`/Metal double-single stencil, transport, tiled 2D/3D transport, 2D/3D adaptive brick stepping, 2D and 3D momentum-prediction and pressure-projection kernels, 3D V-cycle, device-resident 3D velocity | `wgpu` | yes (the 2D and 3D thermal steps including coupled flow, the 2D/3D `--tiles` brick layouts and the 2D/3D `--amr` brick stepping; the coupled 2D momentum prediction and projection and reaction diffusion at ≥ 65,536 cells; the 3D coupled momentum prediction, projection and advection–diffusion at ≥ 32,768 cells) |
| `physis-reaction` | Rate laws, reaction network, RK4, Gillespie/tau-leaping, spatial SSA (2D/3D) on space bricks with permeable walls, spatial 3D tau-leaping, 1D bridge | `space` | yes (2D Michaelis–Menten network and 3D spatial compartment SSA) |
| `physis-space` | Sparse Morton bricks (2D/3D), 2–4 bucket schedule, refinement trigger, sleep/wake, 2D/3D split/merge with reflux | nothing outside `std` | yes, via `discir::tiled`, `discir::tiled3d`, `discir::amr` and `discir::amr3d` for `--tiles` and `--amr` on 2D/3D conduction |
| `physis-scale` | Upscaled tensors (2D/3D), arithmetic/harmonic bounds, on-demand zoom, unsteady zoom runtime (2D/3D); laminate homogenisation bounds with a 2D cell problem, and POD by method of snapshots (eigenvalues from `physis-equations`) | `space`, `equations` (POD) | yes, for the 2D and 3D conduction `--upscale` steady comparison and zoom and the `--zoom-runtime` unsteady runtime; homogenisation/POD are library-level |
| `physis-io` | VTK `.vti`/`.pvd` and PNG export of 2D and 3D fields; XDMF-subset, Zarr-like store, `.npy`, pure-`std` NetCDF Classic (CDF-1) and feature-gated linked HDF5 dataset exporters (HDF5 without `--features hdf5` reports `UnsupportedBackend`); visualisation primitives (ray marching, streamlines, sections, uncertainty overlays) — see [visualization](visualization.md) | `discir` | yes, for VTK/PNG export; formats/viz are library-level (the Zarr store is readable by `physis inspect`) |
| `physis-ffi` | C ABI (`physis_check`, `physis_run_file`, `physis_run_source`, `physis_run_source_with_duration`, `physis_version`) and Python host; re-exports `physis_runtime::{lower, simulate}` so the embedded report is the CLI's report via an ordinary dependency | `core`, `syntax`, `physir`, `equations`, `discir`, `reaction`, `mpm`, `runtime` | no (separate CPU-only embed path) |
| `physis-mpm` | 3D material point method, quadratic B-spline transfer, neo-Hookean elasticity, scalar damage and fracture energy | `discir` | yes (the soft-body MPM path) |
| `physis-surrogate` | Conservation-bounded learned coarse step (2D/3D): spectral operator, regime check, per-step audit | `discir` | yes, for a 2D conduction or advection–diffusion `surrogate` clause inside its regime and a 3D conduction or coupled thermal–flow clause on the trained 16³ unit cube, including the prescribed Taylor–Green non-uniform velocity |
| `physis-runtime` | Shared lowering (`lower`/`constitutive`), the `simulate` CPU driver with its `equations` reporting submodule, simulation session lifecycle and checkpoint/restart (clock, step count, pending events, serializable RNG stream, commit-on-success stepping with rollback of rejected steps), the Jacobi coupling graph with all-or-nothing rollback, and the in-process domain-extension registry (see [runtime](runtime.md), ADR 0015) | `core`, `discir`, `equations`, `mpm`, `reaction`, `syntax` (optional `surrogate`) | yes, as the shared lowering and simulation driver for CLI and FFI, and for CLI `run --checkpoint-out` / `resume` checkpoints; the `Session` stepper drives eligible CPU equation programs in the CLI loop (other run kinds remain direct). Not on the run path as a solver: coupling and registry are library-level |
| `physis-mesh` | Mesh types, quality diagnostics and repair (weld/flip/remove), OBJ/STL import, Gmsh 2.2 and 4.1 ASCII import (`read_gmsh_any`), STEP `CARTESIAN_POINT` extraction plus a `MANIFOLD_SOLID_BREP` walker, SDF primitives+CSG with marching-tetrahedra meshing, tet/hex refinement with volume-preserving reports, structured-grid cut-cell volume fractions, and Rivara longest-edge adaptive tet remeshing (see [mesh](mesh.md), ADR 0016) | nothing (std only) | no for `physis run`; yes via the `physis mesh` inspection command. The `physis solid` Gmsh path uses it (`read_gmsh_any`); `solid` OBJ/STL loading deliberately stays on the legacy `physis-sim` loaders (documented in [mesh](mesh.md)) |
| `physis-materials` | Versioned material records (source, uncertainty, applicable T/P ranges, constitutive label, notes), 20-record builtin library covering all 13 classes, sourced strength, toughness, friction and bounce values, quadratic-in-T property model (nonzero fitted coefficients for water/air density; other properties constant), unit canonicalization via `physis-core`, physical-admissibility validation, format-v1 JSON registry with record-revision bumping (pre-quadratic files still parse), and material-assignment provenance validation (see [materials](materials.md), ADR 0016) | `core` (unit parsing/conversion) | no for `physis run` (no solver consumes assignments yet); yes via the `physis materials list/show/pair` inspection commands |
| `physis-blocks` | Physical building blocks (ADR 0017): spheres, boxes, cylinders and tubes of a library material, glued into objects that fall, bounce off each other, slide, tumble, cool, conduct heat through glue and where they touch, are slowed by air, turn on hinges, bend and break, with an energy record and a list of what was left out (see [blocks](blocks.md)); reads them from `import`, `object` and `scene` in `.phys` files | `core`, `syntax`, `materials`, `sim` | yes, for files of building blocks (not through `physis-ffi`) |
| `physis-validation` | Convergence-order fit, finite-difference Jacobian and simplified Morris screening, seeded Monte Carlo with first-order Sobol indices, and experiment comparison (bias, RMSE, descriptive tolerance-band coverage, normalized chi-squared and explicit `reduced_chi2`) — see [validation](validation.md) | `core` | no for `physis run`; yes via the CLI study commands (`verify`/`converge`/`uncertainty`/`validate`/`benchmark`/`inspect`, `compile --explain`), which are not the run path. Run-based studies support compiled equation programs only |
| `physis-distributed` | Transport-agnostic domain layer: 1D decomposition with scoped-thread one-cell halo exchange (bitwise vs serial), weak/strong scaling-efficiency formulas and a measurement helper, and backend adapters (working thread transport; MPI/multi-GPU report `BackendUnavailable`) — see [distributed](distributed.md) | nothing (std only) | no (library-level; complements the `physis-discir` process workers, neither is multi-node execution) |
| `xtask` | Benchmark measurements and the `bench --check` baseline guard | `clap`, `discir`, `gpu`, `mpm`, `reaction`, `space` | no (repository task) |

ADR 0004 fixed one crate per stage. The dependencies have grown since that
record: `physis-cli` links `equations`, `sim`, `blocks`, `discir`, `gpu`, `io`, `scale`, `reaction`, `mpm`, `mesh`, `materials`, `runtime`, `validation` and (by default)
`surrogate`; `physis-discir` links `physis-space` for its brick decomposition,
and `physis-reaction` links it for the spatial SSA; `physis-scale`, `physis-io`
and `physis-surrogate` hang off `discir` or `space`, and `physis-scale` also
links `equations` for the POD eigensolver. The dependency direction is
still the pipeline direction, and the former transitional exception is
gone: `lower`, `constitutive` and the `simulate` driver (with its
`equations` reporting submodule) now live in `physis-runtime`, which
hosts the shared lowering/simulation for both the CLI and `physis-ffi`
as an ordinary dependency — neither crate compiles the other's source
by path any more, so the embedded FFI report is the CLI's report by
construction, not by source sharing. (Inside `physis-runtime`,
`simulate.rs` still includes its sibling `equations.rs` with one
`#[path = "equations.rs"]` submodule attribute, and `physis-discir`
has one pre-existing intra-crate `#[path]` in `flow3d`; neither is
cross-crate sharing.) `physis-validation` (via `physis-core`) and
`physis-distributed` (std only) sit beside the pipeline: validation
feeds the CLI study commands, distributed is not on the run path.

## Stage 1: source → `physis-syntax`

`physis-syntax::parse(source)` returns either `Vec<Item>` or a `Vec<ParseError>`
with a byte `Span`. The four modules split the work:

| Module | Contents |
| --- | --- |
| `lexer.rs` | Tokens, including the Unicode operators (`∂`, `∇`, `∫`, `·`, `×`, `∩`) and unit-bearing numbers |
| `ast.rs` | `Item::{Domain, Material, Species, Field, Body, Population, Law, Reaction, Couple, Solve}` and expressions |
| `parser.rs` | Recursive-descent parser for the grammar in `docs/grammar.md` |
| `format.rs` | Canonical printer used by `physis fmt` and the docs round-trip test |

Two properties matter for everything downstream. The AST keeps names, structure
and declaration, statement, binding and expression source spans, so semantic
diagnostics can point at the offending expression, statement or declaration;
`PartialEq` ignores spans so structural
round-trips still compare the tree. And the parser accepts more than the runtime executes: `capillary_o2.phys`
parses and checks (`ok: 9 items`) even though its `SoftVolume3D` domains are
not runnable (its `surrogate` solve clause is accepted, with an FVM fallback
for this geometry).

## Stage 2: `physis-physir` — translation and checks

`check::check(&items)` is the function `physis check` and `physis run` both call
(`crates/physis-physir/src/check/mod.rs:228`). It walks declarations in source
order and returns `Vec<Diagnostic>`, each an error or a warning. There is a
second entry point, `check::diagnose`, that returns typed `DiagnosticKind`
values for tests.

The check is split into an index, a symbolic layer and five rule modules:

| Piece | File | Enforces |
| --- | --- | --- |
| Declaration index | `check/world.rs` | Names resolve: domains, materials, fields, bodies, species; builtin species formulas and charges |
| Symbolic translation | `calculus/scope.rs`, `calculus/term.rs` | Every expression becomes a `Term` carrying `Dimension`, topological `Form` and reference `Frame` |
| Dimensional balance | `check/balance.rs`, `calculus/analysis.rs` | Both sides of each law/couple equation, and declared field and `let` units, have the same canonical dimension |
| `conserves` claims | `check/conservation.rs` | A claim needs a divergence of the claimed flux, or a time derivative whose dimension is the claimed density rate (ADR 0005 §2) |
| Stoichiometry | `check/stoichiometry.rs` | Reactions balance atoms, molar mass and electric charge; species resolve through builtins, declarations and `_domain` suffixes |
| Frames and forms | `calculus/analysis.rs` | Eulerian fields cannot take a material derivative; operators are applied to legal operand forms |
| Interfaces and strategy | `check/interface.rs` | `couple` boundary variables and dimensions; `solve` targets, guard dimensions and `local_cfl` settings |

The calculus layer also simplifies each translated equation
(`calculus/simplify.rs`, including the exact `∇·(∇×F) = 0` identity), so a
malformed reduction cannot slip through the checking pass. A warning does not
fail a module; one error makes `physis check` exit `1` and stops `physis run`
before lowering.

The process is a *check*, not a proof. It verifies the dimension of a
`conserves` claim and the balance of a reaction, but not that the discretised
scheme conserves anything. That guarantee is built in the next two stages.

## Stage 3: `physis-cli` — lowering to a configuration

Both `physis compile` and `physis run` parse, check and call
`lower::lower_with_grid(&items, grid)` (`physis-runtime`, re-exported by
the CLI as `crate::lower`).
Only `run` advances the result in time.

```rust
pub enum Config {
    Equations(Box<EquationConfig>),
    Thermal(Box<ThermalConfig>),
    Thermal3D(Box<Thermal3DConfig>),
    Flow(Box<FlowThermalConfig>),
    Flow3D(Box<FlowThermal3DConfig>),
    Channel(Box<ChannelConfig>),
    Reaction(Box<ReactionConfig>),
    ReactionSpatial3D(Box<ReactionSpatial3DConfig>),
    Mpm(Box<MpmCase>),
    Population(Box<PopulationConfig>),
}
```

Laws on a single box without bodies, reactions, populations, inflow or
interfaces enter `physis-equations`. It resolves lexical bindings and SI
units, isolates each field's time derivative and separates pointwise
sources from spatial operators. The resulting `Program` records a grid,
initial conditions, normalized equations and time controls. It is reusable
across runs. The default two-stage explicit integrator evaluates all
equations from the same stage state and shares conservative fluxes between
adjacent cells. The IMEX path performs directional line solves for
self-diffusion. Vector components share stage data with the scalar fields.
The compiler resolves constant mass matrices before timestepping.
Two programs can synchronize at specified times and exchange heat with
`HeatExchange` or a precomputed `OverlapExchange` for different grids.
The CLI can dispatch eligible explicit linear reaction–diffusion systems to `physis-gpu`, leaving the core compiler independent of graphics APIs.
See the [equation compiler guide](equations.md) for the supported forms.

The specialized paths use separate lowerings for soft bodies, populations,
reaction networks, open channels and thermal or flow models with bodies.
Each lowering rejects unsupported declarations before stepping.

### Thermal and flow lowering (`lower.rs:1912`)

Both paths accept the same declarations:

- exactly one `Volume2D` domain with `box` and `adaptive` attributes and no
  `embedded_in`;
- exactly one `RigidBody<Material>` with a `Circle2D` shape and a `pos`; in the
  coupled path `vel`, `omega` and `gravity` release the body (a body that
  declares none of them is held);
- `Scalar<K> @Cell` temperature fields, one on the fluid domain and one on the
  body;
- exactly one energy law per phase; with a momentum law present the fluid
  momentum law becomes the coupled flow step instead of a note;
- one `couple` on `∂(domain ∩ body)` with temperature continuity; a constant
  `traction` binding (a `Vector<Pa>` literal) is applied as a uniform surface
  force on the body, and a stress-derived binding keeps the Brinkman default;
- one `solve` block whose only operational setting is
  `timestep: local_cfl(max_courant: …)`.

`lower_with_grid` builds a uniform `Grid2D` (`choose_grid`, `lower.rs:4455`):
start from the coarsest cell the `adaptive` range allows, then refine until the
body diameter spans a target number of cells, clamped to the `adaptive`
minimum. The target is `BODY_CELLS_ACROSS = 8` for the conduction-only path
(`lower.rs:58`) and `FLOW_BODY_CELLS_ACROSS = 4` for the coupled flow path
(`lower.rs:63`), because the momentum projection costs
`O(cells · CG iterations)` per step. `--grid N` overrides both with `N × N`.

For `examples/hot_sphere_2d.phys` that rule is visible in the report. The box
is 2 m and the adaptive maximum is 5 cm, but the 10 cm sphere must span 4
cells, so the cell is `0.1 / 4 = 0.025 m` and the grid is `80 × 80`. A module
with the same geometry and no momentum law would take the 8-cell rule:
`0.1 / 8 = 0.0125 m`, a `160 × 160` grid.

Materials become `physis_discir::Material` through `physis_core::Quantity`, so
unit conversion happens once, in `physis-core`, and the discretisation crate
works in SI `f64`. The body becomes a `Region` mask; the piecewise heat
capacity and diffusivity are written per cell from the solid/fluid material
values. With a momentum law the `Vector<m/s> @Edge` field only seeds the first
step; the projected velocity drives the energy equation afterwards. Without
one, the initial velocity is fixed forever and the run says so.

The coupled flow configuration adds the fluid's kinematic viscosity and density
from the material, a Boussinesq buoyancy when the momentum law reads the
temperature field, gravity (the law's `let g`, else the body's `gravity`, else
standard gravity `[0, -9.80665] m/s²`; two that disagree are an error), and a
Brinkman penalty time of `1e-4 s` on the faces touching
the body (`lower.rs:97`). A constant declared traction `t` on the body surface
is integrated over the unit-depth disk as the external force `t · 2πR` N
(`RigidBody2D::external_force`); a uniform traction has zero moment about the
centre. The body note and the report state the declared traction and its
integrated force. When the couple declares no constant traction, or declares a
stress-derived `traction` binding such as `sigma · n_out`, the body's traction
is the Brinkman penalization force and torque as before, with a note saying so.

### 3D conduction and coupled lowering (`lower.rs:2450`)

A `Volume3D` domain selects `lower_thermal3d`. It accepts the same shape of
module as the 2D path with three-dimensional types: one `Volume3D` box and
`adaptive` range, one `RigidBody<Material>` with a `Sphere3D` and a `pos`
(`vel`/`omega`/`gravity` are parsed), scalar temperature fields on the fluid
and the body, one energy law per phase, a temperature-continuity couple, and
the same `solve` setting. It lowers to a cell-centred `Grid3D`. A default grid
above the coupled solver's 64,000-cell budget (including the default 80³ grid)
turns the momentum law and velocity field into notes and stays conduction-only;
an explicit `--grid` runs the coupled solve. The 3D coupled path has the same
operator split as 2D, a multigrid-preconditioned CG projection, and a
`Flow3DBody` that applies Boussinesq buoyancy, Brinkman no-slip and interface
traction/torque: a body that declares `gravity`, `vel`, `omega` or a constant
couple `traction` translates and rotates through the grid, while a body that
declares none of them is held. A constant declared traction `t` is integrated
over the sphere as the external force `t · 4πR²` N
(`RigidBody3D::external_force`); a uniform traction has zero moment about the
centre, and the body and couple notes and the report state the declared
traction and its integrated force. A stress-derived `traction` binding such as
`sigma · n_out` keeps the Brinkman default.
Above 32,768 cells the coupled
path puts the momentum prediction, Brinkman penalization, projection and the
staggered advection–diffusion thermal step on the device (see ADR 0006).
The `Sphere3D` becomes a `Region3D` mask.

The grid is built by `choose_grid3d` with the same coarsest-adaptive-first
rule, but the target is `BODY_CELLS_3D_ACROSS = 4` because a 3D grid costs
`N³` cells. For `examples/hot_sphere_3d.phys` the 2 m box and 10 cm sphere give
`0.1 / 4 = 0.025 m`, an `80 × 80 × 80` grid. `--grid N` sets `N` cells on every
axis.

### Reaction lowering

Accepted: one reaction domain, a Michaelis–Menten `rate`, a substrate species
with a diffusivity `D` (or a material `D`), a `couple` of the form
`∂(Vessel ∩ Tissue)`, and a vessel field that sets the wall concentration. The
permeability is integrated as a finite-permeability wall
`J = p (c_blood - c_wall)` per boundary face (an undeclared permeability is the
fixed-concentration `p → ∞` limit). The grid is
sized from the first-order reaction–diffusion length `√(D·Km/(n·Vmax))`, at
`λ/8` clamped into the domain's `adaptive` range; `--grid N` overrides it with
an `N × N` grid. With buffered co-reactants, `--grid 256` reaches the device
diffusion path. A finite co-reactant field selects the CPU solver, which
limits uptake by each cell's available reactants during warm-up and measurement. A
`Volume3D` tissue instead selects `lower_reaction_spatial3d`: the same network
and wall couple lower onto a `SpatialGrid3` of cubic cells, with integer
molecule counts and a per-face wall channel. `--spatial` selects that path
explicitly and rejects a 2D reaction module.

A `surrogate` solve clause is accepted: lowering records it and the run checks
the problem against the learned operator's regime. In-regime 2D thermal solves
and in-regime 3D conduction or coupled thermal–flow solves on the trained 16³
periodic unit cube run the learned step; anything else (including 2D coupled
flow, MPM, reaction, a 3D coupled solve with a moving or buoyant body or a
non-uniform velocity, and 3D problems off the trained cube, diffusivity,
capacity or step) reports a note and falls back to the FVM reference. The 3D
`capillary_o2.phys` still checks without running because its `SoftVolume3D`
domain is outside the lowering subset.

### MPM lowering (`lower.rs:1206`)

A `SoftBody<Material>` body selects `lower_mpm`. It accepts one `Volume2D` or
`Volume3D` domain, one `SoftBody<Material>` with a `Box2D(size: (w, h))` or
`Box3D(size: (x, y, z))` shape, a `pos`, optional `spacing`, `gravity`, `vel`,
`yield_stress`/`hardening`, `fracture_strength`/`fracture_energy`, and
`grip_velocity`/`load_axis`, and one `solve` block. The material supplies `rho`
(or `rho0`) in kg/m³, with optional `E` (or `youngs`, defaulting to the crate
default) and `nu` (or `poisson`, defaulting to the crate default). `Box2D` is
extruded out of plane to a slab whose depth is the smaller in-plane extent. The
body is filled with material points at `min_extent / 8` unless `spacing` is
given, and the background grid is the domain box with the slab depth on the
out-of-plane axis. The time step is `MpmConfig::stable_dt` from the wave-speed
limit at the declared `max_courant`.

The grid carries a ring of nodes outside the domain, so the B-splines keep
their full weights, and exact gradients, up to its faces. `boundary:
free_slip` or `no_slip` makes the faces walls. Without it they are open, and
a body whose points leave the domain ends the run with an error. Any
declaration this path cannot honour, such as a second body or a population,
is an error too.

`yield_stress` (alias `sigma_y`) selects J2 plasticity with isotropic
`hardening` (default 0). A `fracture_strength`/`fracture_energy` pair selects
scalar tensile damage (with optional `fracture_band`, defaulting to five
spacings);
declaring both quantities selects the combined plastic-damage model, where
the J2 return map works on the effective stress and damage degrades the
result, and with it the apparent yield stress, by `(1 − d)`. `grip_velocity` moves the two
end layers apart (on `load_axis`, defaulting to the longest extent) and needs
one of those inelastic models.

The path emits notes naming the material, the `Box2D` extrusion, the particle
count and mass, the inelastic model when declared, the stability timestep, the
fluid coupling when `fluid` is declared (or that the body is not coupled to a
fluid solve), and whether scalar damage is integrated.
Ignored laws and couples are counted in a
note. `--mpm` is an explicit opt-in but a `SoftBody` selects the path
automatically; `--mpm` on a module without a `SoftBody` exits `2` naming the
body it found.

### Notes

Everything accepted but not integrated is emitted as a `note:` line on stderr
by `Config::notes()`. A coupled flow run notes what is *not* integrated
(refinement, sleep, the accelerator target, the unused pressure field, constant
material mass) and also what *is* (momentum with buoyancy, Brinkman no-slip,
interface traction/torque, the operator split, the grid rule, the projected
velocity, and whether the body is held). A conduction-only run notes that
momentum and the initial velocity stay fixed. Notes are produced during
lowering, before the backend is resolved, so a `--backend gpu` run still prints
the `target` note, and a CPU-only path adds the backend note.

## Stage 4a: `physis-discir` — CPU finite volume

`simulate::execute` dispatches on the configuration: `execute_flow`,
`execute_thermal`, `execute_thermal3d`, `execute_flow3d`,
`execute_reaction`, `execute_reaction_spatial3d` or `execute_mpm`. The flow
and thermal paths both build an `AdvectionDiffusion` model (2D) or
`AdvectionDiffusion3D` (3D) from the lowered fields; the flow paths also build
an `IncompressibleFlow` or `IncompressibleFlow3D`.

- **Grid.** `Grid2D` is cell-centred with a one-cell ghost ring and an
  `isize`-indexed interface for ghosts (`crates/physis-discir/src/grid.rs`).
  `Region` is the body mask; its `complement()` is the fluid. `Grid3D`,
  `Region3D` and `Scalar3D` are the 3D twins.
- **Flux form.** `face_fluxes` (`flux.rs:305`) computes one flux per face,
  `F = capacity·u·φ − k·∇φ`, with a selectable upwind reconstruction
  (`AdvectionScheme`: first-order upwind, unlimited second-order upwind, or the
  TVD-limited second-order upwind with a minmod slope limiter) and a
  harmonically averaged conductivity `k` across material faces. The same face
  value is applied to both adjacent cells, so the interior sum telescopes. The
  3D path uses the same flux form on the 7-point stencil.
- **Time integration.** `Scalar2D::advance` (`flux.rs:403`) is plain Heun
  (SSP-RK2), a convex combination of Euler stages; `Scalar3D::advance` is the
  same scheme.
- **CFL.** `CflControl::local_cfl` (`timestep.rs:63`) evaluates
  `dt(|u_E|+|u_W|)/dx + dt(|u_N|+|u_S|)/dy + 2α dt(1/dx²+1/dy²)` per cell;
  `stable_dt` (`timestep.rs:88`) returns the largest stable coarse step.
  `CflControl3D` is the 3D twin.
- **Local sub-stepping.** `Scalar2D::advance_local` (`timestep.rs:149`)
  implements the blueprint's time buckets reduced to two levels. Cells at or
  above `substep_threshold` take two `dt/2` steps; the rest take one `dt` step
  with the time-averaged flux. A face shared by a fine and a coarse cell carries
  the average of the two fine-stage fluxes, so energy at the interface cancels.
  A moving fluid is not split and takes one Heun step everywhere.
  This is *time* sub-cycling inside one uniform grid, not the tile-level
  scheduling in `physis-space`.
- **Tiled bricks.** `tiled::TiledDomain` lays a brick decomposition over the
  same `Grid2D` and runs the upwind stencil per brick with one halo layer; a
  shared face is exchanged through a face-keyed buffer, so mass is conserved
  however the domain is cut. Bricks are placed in the schedule's fine and
  coarse buckets by activity and sleep when quiet. `tiled3d` provides the 3D
  analogue (2×2×2 cubic bricks, bitwise-equivalent to the dense stencil, with
  the same bucket schedule and conservation). The CLI calls the 2D and 3D
  drivers for `--tiles BX BY [BZ]` on the 2D and 3D conduction lowerings;
  coupled and reaction lowerings reject those flags with exit code `2`.
- **Adaptive bricks.** `amr::AmrDomain` and `amr3d::AmrDomain3D` split and
  merge bricks on a gradient or flux-residual indicator and carry pending
  coarse–fine register mass across a split/merge (reflux). `--amr` and
  `--amr-max-level N` expose both drivers; the `physis-space::refine3d` octree
  geometry is a library API. A 2D or 3D `--amr` run with `--backend gpu` keeps
  the quadtree/octree and the split/merge decisions on the host and runs the
  per-level advection and diffusion sweep on the device through `physis-gpu::DsAmrTransport2D`
  / `physis-gpu::DsAmrTransport3D`.
- **Conservation ledger.** `ConservationLedger` (`conservation.rs:87`)
  accumulates boundary in/out per step and reports
  `drift = (final − initial) − (in − out)`, with every sum through a
  Kahan-compensated accumulator (`kahan.rs`); `ConservationLedger3D` is its
  3D twin.

### The coupled flow step

`IncompressibleFlow` (`flow.rs:122` for its configuration) stores velocity on
`x` and `y` faces and pressure at cell centres. `step` (`flow.rs:477`)
advances momentum explicitly,
`∂v/∂t = −(v·∇)v + ν∇²v + a_buoy(T) − (v − v_s)/η`, then removes the divergence
with a pressure projection `v ← v* − dt ∇φ`. The projection is a matrix-free
preconditioned conjugate-gradient solve on a Poisson equation (`flow/pressure.rs`)
warm-started from the previous potential; it accepts a relative residual of
`1e-12` in the CLI. Open domains (`FlowBounds::inflow_outflow()`) use a
homogeneous Dirichlet pressure on each outlet face (`pressure_bounds` in
`flow/momentum.rs` for 2D and the matching 3D boundary map), which anchors the
gauge and lets the projection adjust the outlet flux; no-slip walls and
prescribed-velocity inlets stay homogeneous Neumann. Without that boundary the open-domain Poisson problem was singular and
the projected velocity retained a uniform divergence equal to the net flux
imbalance. Buoyancy is `−β (T − T_ref) g`; the immersed body is a
Brinkman drag over the `Region` mask.

For a smooth 2D periodic flow, the Rust method
`IncompressibleFlow::step_periodic_centered(&cfl, dt)` advances the face
velocities with centered momentum fluxes, viscosity and a three-stage
Runge–Kutta method. Every stage projects its velocity using the periodic
five-point Laplacian. A real Fourier transform diagonalizes this operator.
The solver checks the residual and can refine with conjugate gradients.
The centered flux avoids artificial damping of resolved vortices but has
no upwind limiter. This method requires `FlowBounds::periodic()` and
supports uniform acceleration. Use `step` for walls, buoyancy or immersed
bodies.

`execute_flow` applies the operator split the report names: momentum
prediction (advection, viscosity, buoyancy), Brinkman penalization, pressure
projection, then energy advection–diffusion with the projected velocity. The
step is clamped by `clamp_coupled_dt` (`simulate.rs:1321`), the tightest of the
flow CFL limit, the thermal diffusion limit, and an acceleration bound
`dt · 2(|v| + a dt)/dx ≤ max_courant` derived from the hottest cell's buoyant
acceleration. That acceleration bound is why the coupled example takes 51
steps with a maximum CFL of `0.0158` rather than a handful at `0.5`: the first
steps are limited by how fast buoyancy can spin the plume up. Since the review
fix, the clamp also includes the buoyancy acceleration and thermal diffusion
bounds, and the reported Courant number is evaluated after the step.

The 3D conduction path (`execute_thermal3d`) is the same flux-form step on the
7-point stencil: `Grid3D`, `Scalar3D`, `AdvectionDiffusion3D`,
`CflControl3D` and `ConservationLedger3D` (`advection3d.rs`, `field3d.rs`,
`grid3d.rs`), with a zero velocity field and Neumann bounds, a `Region3D` body
mask, and the same Heun update and Kahan ledger. The conduction-only diffusion
limit allows a 4.4519675925925934 s first step at `max_courant = 0.5`, so the
5 s horizon takes two steps. Momentum, buoyancy and advection are not
integrated there.

The 3D coupled path (`execute_flow3d`) mirrors the 2D split on
`IncompressibleFlow3D`: momentum prediction (advection, viscosity, buoyancy),
Brinkman penalization, pressure projection, then 3D energy
advection–diffusion with the projected staggered velocity. Its projection is a
matrix-free geometric-multigrid-preconditioned CG (a symmetric V-cycle on the
masked seven-point Laplacian, ADR 0006): at 64³ the coarse hierarchy cuts the
iteration count from 563 to 16 (the multigrid hierarchy supports the Dirichlet
outlet boundary). `FlowBounds3D::inflow_outflow()` pins a uniform normal speed
on inlet faces and applies a homogeneous Dirichlet pressure on the outlet
faces, matching the 2D outlet treatment; no global outlet-flux shift is applied.
An open channel conserves volume with inlet/outlet flux mismatch at round-off.
Both the 2D and 3D projections reconstruct the pressure impulse and moment
delivered to an immersed body and pass them to the body advance; the CPU and
GPU paths reconstruct the same response from the projected potential. A
`Flow3DBody` adds the body's rigid-body
degrees of freedom, re-rasterises the `Region3D` each step, and reports the
body centre, velocity, torque, angular velocity and distance; a body that
declares `gravity`, `vel` or `omega` is released, while a body that declares
none of them is held. The
lid-driven cavity at Re = 100 is the 2D flow benchmark
(`crates/physis-discir/tests/flow_cavity.rs`): on a 32×32 grid it reaches
steady state in 1924 steps with a maximum u-profile error of 0.00410 against
Ghia, Ghia & Shin (1982). The CLI exposes the 3D tiled and adaptive conduction
drivers through `--tiles BX BY BZ` and `--amr`; `physis-space::refine3d`'s
octree geometry stays a library API.

### The advection scheme and its validation

The 2D momentum operator and the 2D and 3D thermal models advect with the
TVD-limited second-order upwind reconstruction
(`AdvectionScheme::LimitedSecondOrderUpwind`): the face value is
`φ_upstream + ½·minmod(φ_upstream − φ_far, φ_down − φ_upstream)`. On a smooth
monotone profile the two differences agree and the face value is the unlimited
second-order upwind reconstruction; across a jump (or a local extremum) the
minmod slope vanishes and the face value collapses to the upstream cell, so the
face value never leaves the bracket of the two cells it separates. The reason is
the immersed-body temperature jump: the hot-sphere tank carries a 600 K solid
against 293 K water, and an unlimited second-order reconstruction extrapolates
across that jump and leaves fluid below ambient beside the body. Buoyancy turns
a temperature error into a force, `a = −β (T − T_ref) g`, so a handful of kelvin
of overshoot becomes a flow several times stronger than the physical O(1 K)
signal. First-order upwind was monotone and conservative but limited the flow
and the plume to first order; the minmod limiter keeps the monotone jump
behaviour and recovers second order where the field is smooth.

The scheme is used by the 2D momentum operator (`flow/momentum.rs`, which
hard-codes the limited face value) and by the 2D and 3D thermal models
(`IncompressibleFlow::thermal_model` and `IncompressibleFlow3D::thermal_model`).
The 3D momentum operator takes the scheme from `FlowConfig3D::advection`; the
review made `LimitedSecondOrderUpwind` the `FlowConfig3D` default, so the 3D
cavity validation and the CLI's 3D flow configuration
(`flow_config_3d`/`flow_config_3d_gpu` in `crates/physis-cli/src`) run the same
limited scheme as production. The GPU coupled thermal kernels (`transport_coupled.wgsl` for
2D and `transport3d_coupled_stage.wgsl` for 3D) implement the same minmod
reconstruction, and the device and host steps agree to `1.4e-10` after 50 steps
on the coupled fixture (`2.6e-11` on a smooth field) with a 500-step energy
drift of `1.9e-15`.

The evidence is measured, not tuned. The 2D periodic manufactured solution in
`crates/physis-discir/tests/mms_coupled.rs` measures velocity L2 order
`1.907` and temperature order `1.972` on 32/64/128² grids (the previous
upwind momentum scheme measured velocity order `0.946`); the 3D thermal
manufactured solution in `mms_coupled3d.rs` measures order `1.911` on
16/32/64³. In `flux_direction` and `flux_direction_3d` a unit step stays inside
the initial `[0, 1]` range under the limited scheme (the unlimited 3D step
overshoots to `[-0.0576, 0.9678]`) while conserving the integral to `0`. The 3D
natural-convection fixture keeps the temperature in `[0, 1]` on every grid and
reports mirror asymmetry below `6e-13`.

The same wave added flow and coupling validation that runs on every change:

- **3D Rayleigh–Bénard** (`rayleigh_benard3d.rs`): a 16×16×4 box over a 2×1×1
  aspect ratio gives growth rate `−1.39` at `Ra = 1500` and `+0.97` at
  `Ra = 1800`; interpolating the growth rate between them lands at
  `Ra_c ≈ 1677.0`, 1.8% from the continuum `1707.762`.
- **3D lid-driven cavity** (`flow3d_cavity.rs`): at 16³ and `Re = 100`, 594
  steps take the mid-plane `u` profile within `0.0511` of the 2D cavity; the
  2D and 3D errors against Ghia are `0.0355` and `0.0541`.
- **3D lid-driven cavity at Re = 400** (`flow3d_cavity_re400.rs`): at 16³ the
  TVD-limited momentum solve settles in 857 steps (mean CG `6.0`, max `10`);
  the mid-plane `u` profile is within `0.1027` of the 2D cavity at the same
  resolution, and the 2D and 3D errors against Ghia at Re = 400 are `0.1342`
  and `0.1648` (asserted bands `< 0.15`, `< 0.15`, `< 0.18`).
- **3D natural convection** (`natural_convection3d.rs`): a hot sphere in a
  cold `20³` box takes 61 steps, reaches a peak upward plume of `0.3541 m/s`
  (mean `0.1882 m/s`), keeps the energy drift at `0`, and gives a Nusselt
  estimate of `4.71` against the Churchill correlation `6.21` at
  `Ra_D = 6400`, `Pr = 1`.
- **High-Re cavity** (`flow_cavity_high_re.rs`): the same 32×32 cavity against
  Ghia at `Re = 400` (3162 steps, max `|Δu| = 0.05554`) and `Re = 1000`
  (4205 steps, max `|Δu| = 0.10615`).
- **3D MPM coupling** (`coupling3d.rs`): a settling sphere reaches
  `4.326728e-3 m/s` against the `4.360000e-3 m/s` Stokes speed and the
  Schiller–Naumann-corrected `4.320076e-3 m/s` (`0.154%` error), with the
  particle+fluid momentum ledger closed to `1.8e-12` and a bounded neutral
  buoyancy excursion.

The newest validation wave adds the following fixtures, all deterministic and
run by `cargo test`:

- **Inflow/outflow channels** (`inflow_outflow_channel.rs`): plane Poiseuille
  between no-slip walls driven through a prescribed-velocity inlet and a
  Dirichlet pressure outlet. A developed channel reaches the analytic parabola
  to `0.0827%` mid-channel L2 error; a uniform plug inlet develops to `0.160%`
  at the outlet, and outlet flux matches inlet flux to `1.080e-13`. The
  homogeneous Dirichlet outlet pressure is the fix described under the coupled
  flow step.
- **Cylinder with a parabolic inlet** (`cylinder_drag.rs`): the Schäfer–Turek
  channel. At Re = 100 the published peak drag is `3.22`–`3.24` and `St` is
  `0.295`–`0.305`. The peak measures `3.39` (`St = 0.280`) at 6 cells/D and, in
  `#[ignore]`d runs, `3.51` (`0.290`) at 12 and `3.26` (`0.302`) at 24. The
  coarse-grid excess is discretisation error next to the cylinder, mostly from
  the advection limiter in the thin surface layer; the penalty time and the
  outlet do not contribute. At Re = 200 the 6-cell/D run measures a mean
  `Cd = 3.0640`, `St = 0.2926`. The steady flow at Re = 20 is within
  2.5% of the published drag `5.5795`.
- **de Vahl Davis natural convection** (`natural_convection_cavity.rs`): the
  differentially heated cavity at `Pr = 0.71` gives `Nu = 1.12012` at
  `Ra = 1e3` and `Nu = 2.26813` at `Ra = 1e4` on 32² grids, against the
  benchmark `1.118` and `2.243`.
- **Finite-amplitude Rayleigh–Bénard** (`rayleigh_benard_finite_amplitude.rs`):
  the periodic layer at `Ra = 3000` gives `Nu = 1.6772` and at `Ra = 5000`
  gives `Nu = 2.1393`, `+1.3%` from Clever & Busse's `2.112` at `Pr = 0.71`.
- **Conjugate natural convection** (`conjugate_convection.rs`): a hot solid
  disc in cold fluid at `Ra_D = 1382` cools while a buoyant plume rises; the
  32²/48²/64² solid temperature drops are `0.2803`/`0.2825`/`0.2838`, the 64²
  plume peaks at `0.27168 m/s`, and temperature stays in `[0, 1]`.
- **3D Taylor–Green** (`taylor_green3d_order.rs`) checks the decaying vortex
  on 16³, 32³ and 64³ grids with ten steps each. The decay-rate errors stay
  below `0.05%`. The order study refines the active x and z directions
  from 32 to 64 to 128 cells with 10, 40 and 160 steps respectively.
  The exact solution is independent of y. Four periodic layers span the
  same y extent and reproduce the 32³ velocity field at matching resolution.
  The mean observed velocity order is `1.885`.
- **3D multigrid Poisson** (`poisson3d_order.rs`): a manufactured pressure on
  16/32/64³ converges at mean observed order `2.001` with `10`/`11`/`13` CG
  iterations.
- **3D heat mode** (`heat3d_mode.rs`): the lowest Fourier mode on the unit cube
  with zero Dirichlet walls decays against the separable analytic solution
  `sin(πx) sin(πy) sin(πz) e^{-3π²αt}` with relative L2 errors `2.402e-4` at
  16³ and `5.961e-5` at 32³, an observed second-order rate of `2.011`.
- **3D square duct** (`flow3d_duct.rs`): Poiseuille flow against the series
  solution reaches `0.8920%` relative L2 error at `2×16×16` with a `3.89×`
  coarse/fine error ratio at `2×8×8` vs `2×16×16`.
- **3D inflow/outflow channel** (`flow3d_inflow.rs`): the uniform stream stays
  uniform to round-off; the developing channel matches the Poiseuille parabola
  to `0.4366%` mid-channel, with inlet/outlet flux mismatch `1.55e-14` and
  outlet-layer divergence `2.366e-12 1/s`.
- **Temporal order** (`mms_temporal.rs`): on a fixed 32² grid the coupled
  operator split is first order in time (`u` order `1.101`/`1.098`, `T` order
  `1.042`/`1.081`) because momentum uses a single explicit Euler prediction;
  the thermal Heun sub-step alone, with a prescribed velocity and Strang
  forcing, is second order (`T` order `1.947`/`1.968`).
- **3D temporal order** (`mms_temporal3d.rs`): the same split on a fixed 16³
  grid is first order in time (`u` order `1.047`/`1.083`, `T` order
  `1.035`/`1.077`); the 3D thermal Heun sub-step alone, with a prescribed
  velocity on a 24³ grid, is second order (`T` order `2.039`/`2.044`).
- **3D MPM resampling** (`resample3d.rs`): a stretched 3D bar is bounded from
  a `0.0298 m` particle axis to `0.0250 m` by 54 splits with exact mass, zero
  resampling energy change, and lower total-energy drift (`6.866e-2 J` against
  `3.002e-1 J` without resampling).
- **3D SSA threshold sensitivity** (`spatial3d_threshold.rs`): a threshold
  sweep over 1/100/1000 on the 5×2×2 tissue slab spreads the steady-state mean
  O₂ by `0.06%`; the resolved-continuum reference is `0.79%` from pure SSA
  while the `dt = 0.1 s` run is `5.28%` away.

### The tiled conduction run

Passing `--tiles BX BY` routes a 2D conduction lowering to
`discir::tiled::TiledDomain` via `run_tiled` / `simulate::execute_tiled`, and
`--tiles BX BY BZ` routes a 3D conduction lowering to
`discir::tiled3d::TiledDomain3D` via `run_tiled` / `simulate::execute_tiled3d`.
With `--backend gpu`, a 2D `--tiles BX BY` run instead routes to
`physis_gpu::DsTiledTransportSolver` via `run_tiled` / `gpu::execute_tiled`:
the bricks are packed into one device field with a device-side halo gather and
step through the same two-level transport kernel as the dense device path.
A 3D `--tiles BX BY BZ` run with `--backend gpu` routes to
`physis_gpu::DsTiledTransportSolver3D` via `run_tiled` / `gpu::execute_tiled3d`:
the cubic bricks are packed into one device field, a device-side halo gather
feeds the same 3D transport kernels as the dense device path, and a tiled
boundary-balance pass sums the domain walls. A 2D or 3D `--amr` run steps its
refined bricks on the device (`DsAmrTransport2D` / `DsAmrTransport3D`; the
quadtree/octree and the split/merge decisions stay on the host). Every brick
advances together in both drivers, so brick-level sleeping and skipped
brick-steps stay on the CPU `discir::tiled` / `discir::tiled3d` schedules; the
GPU paths also require each brick extent to be a multiple of the stage
workgroup (eight in 2D, eight by eight by four in 3D), and the 3D solver
supports the conduction path's Neumann walls. The brick counts must divide the
grid evenly (two in 2D, three in 3D). The new fifth
example, `examples/conduction_2d.phys`, lowers to 128×128 cells and at
`--tiles 4 4` becomes 16 bricks of 32×32 cells. Its stable tiled report lines
are:

<!-- architecture-tiled-run-output: docs_snippets.rs checks these lines -->

```text
grid: 128 x 128 cells (0.0125 m per cell)
backend: cpu (tiled)
steps: 3
simulated seconds: 5.0
energy drift: 0.0 (relative 0.0)
bricks: 16 (4 x 4 of 32 x 32 cells, level 2)
level distribution: fine 6.2% / coarse 62.5% / asleep 31.2%
brick-steps: fine 6, coarse 30, skipped 30 (coarse is intervals, not substeps)
skipped brick-steps: 30
tiling: a brick decomposition for adaptivity, not a speedup: measured about 1.5x slower at 4k cells
```

The `tiling:` line is the honest speed story: the brick decomposition is
measured about 1.5× slower than the dense grid at 4,000 cells; its value is
adaptivity and skipped work. On the device the packed brick layout matches the
dense device step (0.040 s for 16 bricks at 512² in 2D, 0.061 s for 8 bricks
at 80³ in 3D; see the numbers table). The tiled report omits `max CFL`,
temperature and `operator split` lines. On the device the 2D `--tiles` run uses
`DsTiledTransportSolver` for the brick layout: the halo gather and two-level
cell buckets run on the GPU, every brick advances together, and the report
names the cell buckets and dispatches instead of brick-level sleeps and skipped
brick-steps:

<!-- architecture-tiled-gpu-run-output: docs_snippets.rs checks these lines -->

```text
note: the 2D tiled conduction schedule steps on the device (device-side halo gather, every brick advancing together); brick-level sleeping stays on the CPU tiled path
grid: 128 x 128 cells (0.0125 m per cell)
backend: gpu (metal) (tiled)
steps: 3
simulated seconds: 5.0
bricks: 16 (4 x 4 of 32 x 32 cells)
cell buckets: fine 0.3% / coarse 99.7%
dispatches per step: 6
tiling: the 2D brick decomposition steps on the device with a device-side halo gather; every brick advances together, so brick-level sleeping and skipped brick-steps stay on the CPU tiled path
```

Coupled and reaction lowerings are rejected with exit
code `2`:

<!-- architecture-tiled-rejection-output: docs_snippets.rs checks these error lines -->

```text
$ ./target/debug/physis run examples/hot_sphere_2d.phys --tiles 2 2; echo "exit: $?"
error: --tiles only supports the 2D and 3D conduction thermal paths; this module lowers to a 2D coupled thermal–flow run
exit: 2
$ ./target/debug/physis run examples/hot_sphere_3d.phys --grid 32 --tiles 2 2 2; echo "exit: $?"
error: --tiles only supports the 2D and 3D conduction thermal paths; this module lowers to a 3D coupled thermal–flow run
exit: 2
$ ./target/debug/physis run examples/tissue_oxygen_2d.phys --tiles 2 2; echo "exit: $?"
error: --tiles only supports the 2D and 3D conduction thermal paths; this module lowers to a reaction–diffusion run
exit: 2
```

`--tiles` also rejects a decomposition that does not evenly divide the grid, a
wrong brick count (`--tiles takes two brick counts, BX and BY` in 2D,
`--tiles takes three brick counts, BX, BY and BZ, for 3D` in 3D), and a
missing `BY` count.

### The adaptive conduction run

Passing `--amr` routes a 2D conduction lowering to
`discir::amr::AmrDomain` via `run_amr` / `simulate::execute_amr`, and a 3D
conduction lowering to `discir::amr3d::AmrDomain3D` via `run_amr` /
`simulate::execute_amr3d`; `--amr-max-level N` sets the split limit. The
reference 2D run reports 268 bricks (16×16 base, up to level 1), 4 splits, 1024
fine cells, zero register residual and a relative energy drift of
`0.0`. Its stable lines are:

<!-- architecture-amr-run-output: docs_snippets.rs checks these lines -->

```text
grid: 128 x 128 cells (0.0125 m per cell)
backend: cpu (amr)
steps: 3
simulated seconds: 5.0
mass drift: 0.0 (relative 0.0)
temperature integral drift: -14.66156329587102 (relative 3.0424961712153804e-6)
energy drift: 0.0 (relative 0.0)
amr bricks: 268 (16 x 16 base bricks, up to level 1)
amr splits: 4
amr merges: 0
amr cells per level: [16128, 1024]
amr register residual: 0.0 (relative 0.0)
amr register traffic: 0.0 (peak pending 0.0)
```

Each adaptive cell inherits the base material's conductivity and volumetric
heat capacity. Heat crosses a face according to the temperature difference
and the sum of the two half-cell thermal resistances. The cells exchange
equal amounts of energy. Their temperature changes depend on their heat
capacities, so the unweighted temperature integral can change even in an
insulated domain. At a
coarse–fine interface the fine cell computes the transfer and records the
opposite contribution for its coarse neighbour. The solver subdivides each
interval further when the refined diffusion stability limit requires it.
Physical diffusivity is converted to base-cell units by dividing by the
squared cell width. The reported averages describe the input materials.
In 2D, a prescribed nonzero velocity selects the CPU boundary heat balance.
The device handles adaptive conduction with zero advection in 2D and 3D.

Like `--tiles`, `--amr` rejects the coupled and reaction lowerings with exit
code `2`. The 3D adaptive driver (`discir::amr3d`, `physis-space::refine3d`)
is wired to `--amr` on the 3D conduction lowering; on
`examples/hot_sphere_3d.phys --amr --steps 1` it reports
`backend: cpu (amr)` with 1056 bricks and 8 splits. With `--backend gpu`, the
3D adaptive path steps each refinement level's dense view on the device through
`physis-gpu::DsAmrTransport3D` (device-side multilevel neighbour lookup, the
same advection, diffusion and subcycling as the CPU patch, and a device
pass that folds the coarse–fine register back into the coarse cells); the host
keeps the octree and the split/merge decisions and reads the brick values and
register back once per interval. The same run reports
`backend: gpu (metal) (amr)` with the same 1056 bricks, 8 splits and
conservation numbers. The 2D adaptive path has the same device stepping
through `physis-gpu::DsAmrTransport2D`: on
`examples/conduction_2d.phys --amr --backend gpu` it reports
`backend: gpu (metal) (amr)` and matches the CPU adaptive run's 268 bricks, 4
splits and conservation numbers. Measured at 512² in 2D and 80³ in 3D, the
adaptive GPU path stays slower than the dense device step (0.310 s against
0.039 s, and 0.115 s against 0.060 s): the adaptive bricks are a resolvability
demonstration, not a speedup, because the host tree work and per-interval
readbacks dominate.

### The language-feature conduction example

`examples/thermal_phases_2d.phys` lowers through the same `lower_thermal`
conduction path as `conduction_2d.phys`, making it a compact end-to-end check of
the newer language surface: user-defined functions, material `phase` blocks and
phase references, string interpolation in a phase title, explicit field frames,
`eulerian(...)` / `lagrangian(...)` conversions, `v[i]` indexing, `%` modulo
and member assignment. The phase bindings and functions stay advisory to the
solver; the piecewise conductivity and heat capacity still come from the
material's flat bindings. Its stable lines are:

<!-- architecture-phases-run-output: docs_snippets.rs checks these lines -->

```text
grid: 128 x 128 cells (0.0125 m per cell)
backend: cpu
steps: 3
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.1600054702662 K
water mean temperature: 293.15539664715544 K
```

### The 3D language-feature conduction example

`examples/thermal_phases_3d.phys` is the `Volume3D` / `Sphere3D` twin: it
lowers through the same conduction path as `hot_sphere_3d.phys` and exercises
the newer declaration surface in three dimensions, with the same advisory phase
bindings and functions. The small 0.4 m box gives a default 16×16×16 grid, so
the pinned two-step run stays quick. Its stable lines are:

<!-- architecture-phases-3d-run-output: docs_snippets.rs checks these lines -->

```text
grid: 16 x 16 x 16 cells (0.025 m per cell)
backend: cpu
steps: 2
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.3089873403553 K
water mean temperature: 293.1622655395616 K
```

### The 3D spatial reaction run

`execute_reaction_spatial3d` runs `physis_reaction::spatial3d::SpatialSsa3` on
a `SpatialGrid3` built from the tissue slab. It takes integer molecule counts,
supports permeable walls on any axis, and switches between exact SSA and a
continuum hybrid where counts are large so the integer ledger closes exactly.
`--spatial` (or `--spatial-exact`) selects that exact hybrid explicitly;
`--spatial-tau` instead keeps every cell stochastic and advances it with
tau-leaping (`SpatialSsa3::run_tau` / `tau_step`), which the CLI reports as
`spatial engine: tau-leaping`. The 3D tissue example
`examples/tissue_oxygen_3d.phys` lowers to a 16×8×8 grid and its stable lines
are:

<!-- architecture-3d-tissue-run-output: docs_snippets.rs checks these lines -->

```text
grid: 16 x 8 x 8 cells (3.1497039417435604e-5 m per cell)
backend: cpu (spatial 3D)
spatial engine: exact
spatial solver: spatial3d continuum bridge (threshold 1 molecule)
steps: 605
simulated seconds: 4.999999999996021
max CFL: 0.1
steady-state warm-up steps: 4079
O2 molecules before: 32705054912
O2 inflow through wall: 19931239680 molecules
O2 outflow through wall: 0 molecules
O2 consumed by respiration: 19931116416 molecules
O2 molecules after: 32705178176
O2 integer balance: before + inflow - outflow - consumed - after = 0 (exact: true)
O2 wall flux: 1.042542967594135e-7 mol/(m² s)
min tissue O2: 0.00025633120445496776 mol/m³
mean tissue O2: 0.0016972888144443446 mol/m³
diffusion length: 0.00012926306828486194 m (analytic lambda 0.00012598815766974242 m, error 2.60%)
```

The spatial SSA has no full GPU path, but the exact hybrid engine's continuum
diffusion step runs on the device (`physis_gpu::SpatialDiffusion3D`) at 65,536
cells or more, leaving the continuum reactions, the permeable wall exchange
and the stochastic SSA on the host. `--backend gpu` prints a note naming the
device diffusion step and the host part; below the threshold it prints the
host note. Host and device both update every face from the pre-step counts, so
the steady tissue figures agree to single precision and the integer ledger
stays exact. `--spatial-tau` keeps the whole step on the CPU and says so.

With `--spatial-tau` every cell stays stochastic and the state advances with
tau-leaping; the integer ledger still closes exactly and the sampling noise
leaves the diffusion-length error at 2.65%:

```sh
./target/debug/physis run examples/tissue_oxygen_3d.phys --spatial-tau --backend cpu
```

<!-- architecture-3d-tissue-tau-run-output: docs_snippets.rs checks these lines -->

```text
grid: 16 x 8 x 8 cells (3.1497039417435604e-5 m per cell)
backend: cpu (spatial 3D)
spatial engine: tau-leaping
spatial solver: spatial3d tau-leaping (all cells stochastic)
steps: 605
simulated seconds: 5.000000000000327
max CFL: 0.1
steady-state warm-up steps: 5743
O2 molecules before: 32623103845
O2 inflow through wall: 48864679926 molecules
O2 outflow through wall: 28980243113 molecules
O2 consumed by respiration: 19889825550 molecules
O2 molecules after: 32617715108
O2 integer balance: before + inflow - outflow - consumed - after = 0 (exact: true)
O2 wall flux: 1.0400948509371939e-7 mol/(m² s)
min tissue O2: 0.00025585759223438833 mol/m³
mean tissue O2: 0.001692876836842195 mol/m³
diffusion length: 0.00012933308728009722 m (analytic lambda 0.00012598815766974242 m, error 2.65%)
```

### The MPM soft-body run

`execute_mpm` (`simulate.rs:4314`) builds an `Mpm` from the lowered grid,
neo-Hookean material, particles and `MpmConfig`, steps it to the horizon (or
`--steps`), and reports particle count, step count, gravity, the initial and
final centre-of-mass height and velocity, mechanical energy, declared and
current mass, mass drift and the particle-to-node transfer gap. The reference
example `examples/soft_block_2d.phys` lowers `SoftBody<Steel>` to 64 material
points on an 8×8×4 grid. Its stable report lines are:

<!-- architecture-mpm-run-output: docs_snippets.rs checks these lines -->

```text
grid: 8 x 8 x 8 cells (0.05 m per cell)
backend: cpu (mpm)
body: Block (material Steel)
particles: 64
steps: 1172
simulated seconds: 0.005003110589566113
gravity: (0.0, -9.81, 0.0) m/s^2
initial centre of mass height: 0.24999999999999958 m
centre of mass height: 0.24987722237812182 m
centre of mass velocity: (-3.531149618290013e-29, -0.0490595760974307, 4.906513846804572e-29) m/s
mass drift: 7.105427357601002e-14 (relative 1.1314374773249987e-15)
not coupled: fluid flow; damage is off unless a damage declaration is integrated
```

The path has no fluid coupling unless the body declares `fluid: <material>`;
with that property `lower_mpm` builds an `MpmFluid` from the named material's
density and dynamic viscosity and `execute_mpm` steps `physis-mpm`'s two-way
`Flow3D` coupling on the same grid. Body properties select J2 plasticity,
scalar tensile damage, or the combined plastic-damage model when both are
declared, and the report carries the resulting plasticity, damage or combined
figures. There is no
GPU path: `--backend gpu` prints
`note: there is no GPU path for MPM; the soft-body solve runs on the CPU backend`
and reports `backend: cpu (mpm)`.

The yielding example `examples/soft_bar_yield_3d.phys` declares
`yield_stress` and `hardening` plus `grip_velocity`; `lower_mpm` lowers it to
90 material points on a 9×9×16 grid. Its stable report lines are:

<!-- architecture-mpm-bar-run-output: docs_snippets.rs checks these lines -->

```text
grid: 9 x 9 x 16 cells (0.02 m per cell)
backend: cpu (mpm)
body: Bar (material Steel)
particles: 90
steps: 871
simulated seconds: 0.1501415180040865
gravity: (0.0, 0.0, 0.0) m/s^2
mass drift: 3.3306690738754696e-16 (relative 4.625929269271482e-16)
plasticity: J2 yield stress 1000.0 Pa, hardening 50.0 Pa
peak mean von Mises stress: 1000.9836892719228 Pa
mean plastic strain: 0.01967378397597389
plastic dissipation: 0.014172125934581416 J
not coupled: fluid flow; damage is off unless a damage declaration is integrated
```

The coupled example `examples/soft_block_fluid_3d.phys` declares
`fluid: Water` on a `SoftBody<Rubber>` block in a 3D tank. The fluid material
supplies `rho` and `mu`; the body volume sets the effective sphere radius
`a = (3V/4π)^(1/3)` for the Stokes / Schiller–Naumann drag closure. The block
settles under gravity while exchanging momentum with the 3D incompressible
flow on a 20×20×24 grid. Its stable report lines are:

<!-- architecture-mpm-fluid-run-output: docs_snippets.rs checks these lines -->

```text
grid: 20 x 20 x 24 cells (0.05 x 0.05 x 0.049999999999999996 m per cell)
backend: cpu (mpm)
body: Block (material Rubber)
particles: 64
steps: 33
simulated seconds: 0.10055915103630728
gravity: (0.0, -9.81, 0.0) m/s^2
initial centre of mass height: 0.5000000000000009 m
centre of mass height: 0.49956568817344343 m
centre of mass velocity: (1.2577131879755613e-23, -0.004324081066295037, 2.27236137192695e-23) m/s
mass drift: 1.3552527156068805e-20 (relative 1.6176895428196529e-15)
fluid coupling: Water (rho 1000.0 kg/m^3, mu 0.5 Pa*s), effective radius 0.0010000049913297998 m
terminal velocity: 0.0043237826568003936 m/s
Stokes terminal velocity: 0.004360043524504466 m/s
Reynolds number: 0.017295216952902464 (Schiller-Naumann factor 1.0092373294027985)
Schiller-Naumann terminal velocity: 0.004320136996007131 m/s (relative error 0.08438762003685638%)
```

## Stage 4b: `physis-gpu` — thermal and reaction diffusion on Metal

`crates/physis-cli/src/gpu.rs` is the CLI's adapter. `execute_gpu` handles
`Config::Thermal`: it copies the lowered state into the haloed GPU grid, builds
a `TransportModel`, computes the energy baseline and loops over
`DsTransportSolver::step`. `execute_gpu_3d` handles `Config::Thermal3D` with
the 3D double-single transport solver. `execute_coupled` handles
`Config::Flow`: it plugs a `CoupledGpu` energy step into
`simulate::execute_coupled`. When the grid has at least **65,536 cells**
(256×256), `DeviceFlow` runs the 2D momentum prediction — advection, viscosity,
Boussinesq buoyancy and Brinkman penalization through `MomentumPredictor` — and
the pressure projection on the device; below that threshold the prediction,
penalization and projection stay on the host, and the projection choice is
printed in a `note:` line. The device runs the energy advection–diffusion
step each step against the projected staggered velocity before the field is
read back. The coupled thermal kernel implements the same minmod-limited
second-order upwind reconstruction as the host thermal model, so device and
host steps agree on the coupled fixture (see the advection-scheme section).

`execute_coupled_3d` handles `Config::Flow3D`: `MomentumPredictor3D` runs the
prediction — advection, viscosity, Boussinesq buoyancy and Brinkman
penalization — on the device from **32,768 cells or more** (32³), matching
`IncompressibleFlow3D::predict_velocity` field by field, a device
`PressureProjection3D` projects the predicted faces, and a coupled
advection–diffusion Heun thermal step runs through
`DsTransportSolver3D::new_coupled_with_velocity` bound to the projection's
device-resident staggered velocity. The device projection wraps the same masked
seven-point operator in a geometric V-cycle: four damped-Jacobi sweeps per
level before and after the coarse correction, restriction of `b - A x`, a
coarsest Jacobi-PCG solve, and prolongation. On the 24³ body-in-fluid fixture
it takes 16 V-cycles against 192 Jacobi-only iterations (pressure agreement
1.32e-12, velocity 1.18e-10, divergence 1.28e-21 1/s) and at 64³ cuts cold
solves from 512 iterations to 16 (ADR 0006). On a 20³ body-in-fluid fixture the
device momentum predictor matches `IncompressibleFlow3D::predict_velocity` to
5.9e-14 relative, with the drag and torque diagnostics at 1.2e-13 and 5.5e-14.
Between the projection and
transport the projected 3D velocity stays device-resident
(`projection3d_resident`), so the thermal step reads the corrected faces with
no host velocity round trip. Below 32,768 cells the 3D coupled run stays on the
host with a note. A released body (declared `gravity`, `vel` or `omega`) moves
through `Flow3DBody`.

`execute_reaction` handles `Config::Reaction`: each step is one double-single
pointwise dispatch from `physis_gpu::ReactionSolver` that combines the explicit
Euler diffusion (clamped Neumann walls, or a Dirichlet ghost on the `x = 0`
face for a fixed-concentration wall), the capillary wall exchange on the
`x = 0` column (using the pre-diffusion value) and the implicit
Michaelis–Menten uptake in the reaction region, advancing the product species
by the same extent. The fixed-concentration `p → ∞` wall computes the same
`2 * wall - interior` ghost and boundary diffusive flux as the host
`Bc::Dirichlet` and records that flux in the wall inflow/outflow totals.
Consumption and the wall-channel inflow/outflow accumulate on the device, so
the field is only read back at warm-up convergence checkpoints, at a census
frame and at the end of the run. It runs on the device at **65,536 cells or
more** and stays on the host below with a note. In the 3D spatial reaction
solver (`Config::ReactionSpatial3D`) the exact hybrid engine's continuum
diffusion step runs on the device (`physis_gpu::SpatialDiffusion3D`) at 65,536
cells or more; the continuum reactions, the permeable wall exchange and the
stochastic SSA stay on the host.

The thresholds are measured crossovers, not guesses. The 2D device solve is a
V-cycle-preconditioned double-single CG, while the host solve uses an
IC(0)-preconditioned CG warm-started from the previous potential; the device
pays a fixed dispatch and host-sync cost per step. At 80×80 (6,400 cells) the
device momentum path is dispatch-bound and **1.8× slower** than the host path.
Measured end to end in release (`--steps 2`, best of three), the GPU backend is
**6.2× faster than the CPU at 256²** (0.124 s against 0.766 s) and **59× faster
at 512²** (0.193 s against 11.4 s); against the mixed path (device thermal step,
host prediction and projection) the device path is **7.9× faster at 256²** (0.978 s) and
**59× faster at 512²** (11.4 s). At 256² the reaction step on the device is **111× faster**
than the CPU reference in this run (8.8 s against 977 s over the full tissue
horizon; the CPU run shared the machine with other worktree jobs, and the
earlier clean 655 s reference gives ≈74×), and agrees with it to **2.6e-8**
relative in consumed O₂, **1.6e-8** in mean tissue O₂ and **7.2e-9** in
penetration depth. The 3D crossover is lower (32³ vs 256²) because a 3D
grid has three times as many faces per cell: the 28³ grid was 1.13× slower on
the device, 30³ was 1.05× faster and 32³ was 1.24× faster in the README's
measurement.

`main.rs` resolves `auto` or `gpu` to the device for the 2D thermal paths, the
3D conduction path and the 3D coupled path when an adapter is present and the
grid is above the path's threshold; `auto` falls back to the CPU without one
and an explicit `gpu` exits 3. A 2D reaction run resolves to the device only
when the grid has at least 65,536 cells (whether the wall is finite-permeability
or fixed-concentration); otherwise the run stays on the host and a note says
why.
`Config::Mpm` has no device kernels and stays on the CPU with a printed note.
A copy of `hot_sphere_2d.phys` with the
`FluidMomentum` law removed still reaches the uniform-velocity path: the run
reports `grid: 160 x 160 cells` (the 8-across rule), and with `--backend gpu`
reports `backend: gpu (metal)` and an energy residual of
`9.5367431640625e-7 J` (relative `1.9442298694112165e-16`) after two steps.

`DsTransportSolver` (`crates/physis-gpu/src/transport.rs:141`) reproduces the
CPU flux-form step, but every value is a double-single `(hi, lo)` pair of
`f32`s (`float_float.wgsl`, ADR 0009). One local step is nine dispatches of five
kernel programs: `flux_x`/`flux_y` on each fine stage, `update` for fine cells
on each stage, `average_update` for coarse cells with `½(F₁+F₂)`, `combine` to
select fine or coarse results per cell, and `balance` to total wall fluxes into
a 16-byte buffer. The host still owns the CFL decision:
`DsTransportSolver::new` computes each cell's rate in `f64`, derives `dt_limit`
and writes the fine/coarse mask to the device. It also clamps each requested
step to `stable_dt()`, the same rule as `CflControl::clamp_dt`.

The crate also ships a plain `f32` five-point stencil (`stencil.rs`), a
double-single variant (`ds_stencil.rs`) and a host-side bucketed drift audit
(`audit.rs`, `DriftReport`); those are tested directly and are not used by
`physis run`.

## Stage 5: the report

All paths produce `simulate::Outcome`; `Report` renders text and `to_json`
renders the same figures as one object (`simulate.rs:6311`, `simulate.rs:8047`). The MPM report
prints the grid, `backend: cpu (mpm)`, body and material names, particle
count, steps, simulated seconds, gravity, centre-of-mass height and velocity,
mechanical energy, declared and current mass, mass drift and the mass transfer
gap. The coupled flow report prints grid, backend, steps, simulated seconds,
max CFL, the operator split, max velocity, the plume averages and peak, the
return flow, pressure CG iterations, the post-projection divergence, the
residual slip on the body, mass and energy drift, the two phase means and
elapsed time; the 3D twin adds the body centre, velocity, torque and angular
velocity vectors and the body distance travelled. A conduction-only run (2D or
3D) prints the same core figures without the flow block, and the 3D grid line
reads `80 x 80 x 80 cells`. The 2D reaction path prints the O₂ inventory,
supplied and consumed amounts, the balance residual, tissue statistics and the
penetration depth next to the analytic `λ`; the 3D spatial path prints integer
molecule counts, the exact integer balance, the wall flux, the diffusion
length and the element totals.

`elapsed` includes parse, check, lowering and stepping, so it varies between
runs; the docs-snippet tests deliberately ignore it.

## Side systems: where they attach

### `physis-space`

Sparse hierarchical space IR, in 2D and 3D. `Space` holds non-overlapping
bricks of `8 << level` cells (level 0 is 8×8, up to `MAX_LEVEL = 3`), keyed in
Morton order; `Space3D` and `schedule3d` are the 3D twins.

`Schedule` (`schedule.rs`) is an `N`-bucket clock with `N` in `2..=4`
(`MAX_BUCKETS = 4`, default 2). A brick in bucket `b` advances with `2^b dt`;
a master interval spans `2^(N-1) dt`, so bucket `b` takes `2^(N-1-b)` steps per
interval and everything synchronises at the interval boundary. Bucket choice
follows a local activity budget, and `Plan::refine` reports the bricks whose
gradient (or a caller's residual projection) crossed a threshold. The schedule
never splits anything itself.

`refine::Patch` acts on those recommendations. `Patch::split` replaces a brick
with its four quadrants and injects the parent field; `Patch::merge` carries
the area-weighted average back and returns the parent bit for bit when the
children were only injected. Faces between levels share a flux register: the
fine side applies its share at once and the coarse share lands on the coarse
cell's next step, so mass is conserved across a resolution change. Splitting or
merging a brick with pending register mass moves that mass onto the surviving
cells — the reflux a mid-run resolution change needs. `advect.rs` is its own
conservative upwind solver so the crate can prove conservation without
depending on `physis-discir`. `refine3d` is the 3D octree version: a split
replaces a brick with its eight octants, with a conservative coarse–fine
register carrying pending mass through splits and merges; `advect3d.rs` is the
3D conservative solver.

Attach point: the space stage sits *between* DiscIR and execution in the
blueprint. `physis-discir` links the crate for its 2D/3D tiled bricks, bucket
report and adaptive drivers, and `physis-reaction` links it for the spatial
SSA's on-demand tiles, so the crate is compiled into the CLI and executed on
`--tiles` and `--amr`. `physis run` constructs a 2D
`TiledDomain`/`AmrDomain` or 3D `TiledDomain3D`/`AmrDomain3D` through `discir`
for those flags; no CLI code constructs a `Space` or `Schedule` directly.

### `physis-scale`

Renormalisation on top of the tile store, in 2D and 3D. `cell::upscale` solves
the two periodic cell problems and returns an effective tensor plus the mean
fine flux; `cell3d::upscale` does the same for a 3×3 tensor on periodic 3D
cells and `tensor3d::Bounds` checks the arithmetic and harmonic bounds.
`zoom::Model` spawns a `Patch` on a `physis_space` tile, solves the true `k(x)`
with macro boundary data, folds the aggregated flux back into the coarse
tensor and retires the patch when the sub-grid gradient falls below
`gradient_tol`. `runtime::Runtime` is the unsteady version; `zoom3d`, `coarse3d`
and `runtime3d` are their 3D twins and `zoom3d::Model` retires a 3D patch when
the sub-grid gradient is small.

Attach point: it consumes `physis-space` tiles and produces effective
coefficients for a coarse operator. `physis run --upscale K` on the 2D and 3D
conduction paths builds a `FineField` (or `FineField3D`) from the lowered
conductivity, checks the effective tensors against the arithmetic/harmonic
bounds, solves the steady coarse problem and optionally zooms coarse cells over
`--zoom-threshold`; it reports the coarse and zoomed errors against the dense
fine reference. Adding `--zoom-runtime` runs the unsteady `runtime`/`runtime3d`
loops instead, with `--upscale K` as the fine-to-coarse ratio and `--steps`
(default 10) as the number of coarse steps over the module horizon. Patches
spawn above `--zoom-threshold`, evolve with the coarse step and retire when
their internal gradient flattens; the report gives the coupling rounds, steps,
created and retired patches, and both the zoomed and coarse-only L2 errors
against the dense fine reference. Both modes run on the CPU and reject other
lowerings with exit code `2`.

### `physis-reaction`

`rate.rs` has mass action, Michaelis–Menten, Arrhenius and power laws;
`network.rs` holds integer stoichiometry over named species; `deterministic.rs`
is RK4 with step doubling; `stochastic.rs` is Gillespie direct plus
tau-leaping; `bridge.rs` is a 1D reaction–diffusion with a permeability wall and
a hybrid integer/continuum switch. `spatial/` is an exact spatial
Gillespie solver on `physis_space` tiles: reactions fire in-cell and diffusion
is a set of integer first-order hops, with a Fenwick tree for `O(log K)` event
selection. `spatial3d/` is the 3D compartment solver on `SpatialGrid3`, with
the same integer hops, permeable walls on any axis, a continuum hybrid where
counts are large, and spatial tau-leaping for large populations (`tau.rs`).
`SpatialSsa::set_wall` (and its 3D twin) replaces a pinned Dirichlet cell with
the finite-permeability wall of the blueprint's `couple CapillaryWall`: a
diffusive channel with rate `p·A·(c_outside − c_inside)` on each boundary face,
split into inward and outward channels, with per-step inflow/outflow counters
so the molecule balance holds exactly.

Attach points: for a 2D tissue the CLI uses `ReactionNetwork` +
`MichaelisMenten` during lowering and then runs its own operator split in
`simulate.rs` (diffuse, then consume with an implicit positive root), not the
crate's RK4 or bridge. It integrates the declared finite-permeability wall
`J = p (c_blood - c_wall)` per boundary face in series with the half-cell
diffusive resistance, and an undeclared permeability is the `p → ∞`
fixed-concentration limit. The 2D diffusion step is the host finite-volume
advance in `physis-discir` below 65,536 cells and `physis-gpu`'s double-single
transport kernel at or above it. For a 3D `Volume3D` tissue the CLI runs
`spatial3d::SpatialSsa3` directly, including the permeable wall and integer
ledger; `--spatial` names that path. The 1D bridge and the crate's RK4 solver
remain crate-level.

### `physis-io`

Writes VTK XML `ImageData` (`.vti`) for `Scalar2D`/`Scalar3D`, multi-array
frames for `Vector3D`/`Vector2D`, a `.pvd` series index and PNG heatmaps.
The CLI uses these writers for field exports. The `formats` module adds
XDMF-subset, Zarr-like-store, `.npy`, pure-`std` NetCDF Classic and
linked HDF5 (feature-gated) dataset exporters, and `viz` adds ray marching, streamlines,
sections and uncertainty overlays over plain fields; see
[visualization](visualization.md).

### `physis-ffi`

C entry points declared in `bindings/include/physis.h`, with panics caught
at the boundary. `physis_check` returns each diagnostic's message, severity and
1-based `line`/`column`, so a host can reproduce `physis check`'s
`path:line:column: severity: message` output. `physis_run_file`,
`physis_run_source` and `physis_run_source_with_duration` write the same
JSON as `physis run --json` by calling the shared `physis-runtime`
lowering and simulation driver (an ordinary dependency, re-exported at
this crate's root — no source is compiled by path); the duration entry
point overrides the solve horizon before lowering. The host
path is CPU-only: the crate does not depend on `physis-gpu`, so the report's
`backend` field always reads `"cpu"`, including for a module whose `physis run`
default (`auto`) would resolve a GPU adapter. `physis_version` returns the
crate version string. The Python binding under
`bindings/python` loads the same library (`run_source`, `Model`/`Plan`/
`Result`; see [runtime](runtime.md#python-and-ffi-entry-points)).

### `physis-mpm`

Three-dimensional material point method (`crates/physis-mpm`): quadratic
B-spline particle-to-grid and grid-to-particle transfer with a conservative
mass scatter, a neo-Hookean constitutive law, and APIC affine velocity in the
particle state. `damage.rs` adds a per-particle scalar damage `d ∈ [0, 1]` that
degrades stiffness by `(1 − d)`, driven by the energy-equivalent tensile strain
`κ = σ_eq/E`, where `σ_eq = √(2 E ψ₀(F))` when the largest principal Kirchhoff
stress of the undamaged material is positive and at least 10 % of `σ_eq`, and
`κ = 0` otherwise. That gate excludes compression-dominated states (including
the Poisson lateral expansion of a compressed bar) and rigid rotation; under
general 3-D stress the full energy norm enters, so `ψ₀ = ½ E κ²` in every
state and a fully failed band dissipates `G_c A` independent of triaxiality.
`crack.rs` solves the damage as a field with a gradient term, which gives a
crack the width `ℓ_c` and the energy `G_c` per area on any spacing that resolves
it ([ADR 0013](adr/0013-material-point-method.md#fracture-energy-of-a-crack)).
The crack-band law has onset `ε₀ = f_t/E` and failure `ε_f = 2 G_c/(f_t ℓ_c)`,
which calibrates the **total** work `½ f_t ε_f = G_c/ℓ_c` (the post-peak
softening triangle alone is `G_c/ℓ_c − ½ f_t ε₀`); when no softening range is
left, `ε_f` is clamped to `ε₀`. `damage::FractureBody` couples damage back into
the momentum balance, reports `damage_dissipation` against `G_c A`, and splits
grip work into gross `external_work = grip_kinetic_work + grip_override_work`
(`ΔK` plus the constraint's override work surplus, which is not physical
dissipation), closing the energy ledger two-sidedly (ADR 0013 §7). The elastic
`Mpm` report labels the staggered velocity with `velocity_time = t − dt/2` and
reports `total_energy` as the consistent leapfrog shadow energy (mid-step
potential, kinetic at `velocity_time`), with `instantaneous_energy` for the raw
sum; dissipative bodies (`FractureBody`, `PlasticBody`, `PlasticDamageBody`)
report instantaneous energy for closure. `viscoelastic.rs` adds an objective
reference-frame standard linear solid with equilibrium and Maxwell free-energy
branches and a consistent viscous-dissipation ledger, and `tests/material_3d.rs`
validates the 3-D material against the z-bar fixture.

`coupling.rs` adds a two-way coupling of the particles to an incompressible
`flow3d::Flow3D`: each particle sees Stokes drag `−6π μ a (vₚ − uₚ)`, the
fluid receives the opposite impulse through the transpose of the sampling
weights, and the momentum ledger `Σ Δpₚ + Σ Δp_face = 0` is checked every step
rather than assumed. `plastic_damage.rs` combines the two: the J2 return map
runs on the effective elastic stress against the undamaged yield surface, and
scalar damage, driven by the energy-equivalent elastic tensile strain rather
than total deformation, degrades the returned stress by `(1 − d)`, so that
`current_yield_stress` is `(1 − d)(σ_y + H α)` (the Lemaitre coupling); both
histories and one shared internal-dissipation ledger (`D_p + D_d`) are carried
per material point. `plasticity.rs` adds a J2 return map and
`tests/material_3d.rs` validates the 3-D material against the z-bar fixture: a
uniaxial stress wave yields at 1000.0 Pa, leaves the residual axial strain
0.019815 (analytic 0.019815), tracks the J2 equivalent stress and closes the
damage budget (peak mean τ_zz 190.909 Pa against f_t 200 Pa, internal damage
dissipation 6.1309e-3 J against G_c·A 5.7600e-3 J). The CLI lowers a `SoftBody`
box to material points and integrates gravity, elasticity and the declared
inelastic or two-way fluid coupling; fluid coupling is accepted on an elastic,
plastic, damaging or plastic-damage body.

Attach point: it reuses `physis_discir::Grid3D` for its background lattice.
The CLI's MPM path uses the particle fill, neo-Hookean material, quadratic
B-spline transfer and `Mpm` step; `xtask` still calls the crate directly for
its benchmarks.

### `physis-surrogate`

One conservation-bounded learned coarse step of a diffusing scalar on a
periodic sub-domain (ADR 0014), in 2D and 3D: an orthonormal cosine spectral
operator with one learned multiplier per retained mode, a training loop against
the `physis-discir` finite-volume solver, a `regime` check that rejects inputs
outside the trained band, and a `ConservationGuard` that makes each step's
total exactly unchanged. `runtime::SurrogateRuntime` reports the maximum drift
of every step; `runtime3d`, `regime3d`, `fourier3d` and `train3d` are the 3D
twins.

Attach point: it consumes `Scalar2D`/`Scalar3D` state and `discir` steps. A
`surrogate` solve clause is accepted by lowering and the CLI runs the 2D
learned step when the problem is inside a regime (32×32 Neumann pure diffusion
or 32×32 periodic uniform advection–diffusion, uniform diffusivity and
capacity), or the 3D learned step on the trained periodic 16×16×16 unit cube
when the conduction problem has uniform diffusivity `1e-3` m²/s, uniform
capacity, a smooth field inside `[0.5, 1.5]` and the trained coarse step. The 3D
coupled thermal–flow path uses the uniform operator for its held-body,
zero-velocity, non-buoyant slice on that cube (uniform material and the coupled
CFL step at `max_courant: 0.3`), and the non-uniform
`NonUniformOperator3D` for a held body driven by the prescribed Taylor–Green
velocity declared as `taylor_green(<amplitude>)` (amplitude at most `0.06 m/s`).
The uniform operator keeps one learned complex multiplier per Fourier mode; the
Taylor–Green operator is a learned banded matrix over the retained modes,
because a spatially varying velocity couples them. Both report the regime, FVM
agreement and per-step conservation drift. Otherwise the CLI reports a note and
falls back to the FVM reference; 2D coupled flow, MPM and reaction solves still
always fall back. The 3D CLI conduction path does not advect, so it only
exercises the zero-velocity 3D regime.

## Where conservation is enforced

![Conservation at each stage](diagrams/conservation.svg)

| Stage | What is guaranteed | Mechanism |
| --- | --- | --- |
| `physis-syntax` | nothing | Parses structure only |
| `physis-physir` | A `conserves X` claim is dimensionally supportable; reactions balance atoms, mass and charge | `check/conservation.rs`, `check/stoichiometry.rs`; a heuristic on dimensions, not a proof |
| `physis-cli` | Material mass is a fixed total | `V·(n_solid·ρ_solid + n_fluid·ρ_fluid)` computed once in `lower.rs` |
| `physis-discir` | A flux-form update can only change the total through the boundary | One face flux applied ±; harmonic face conductivity; Heun convexity; averaged fine/coarse flux; adaptive split/merge reflux; a divergence-free projected velocity carrying no mass; Kahan ledger |
| `physis-gpu` | The same statement, measured | Double-single flux kernels; on-device boundary totals; census readback and `f64` Kahan summation on the host; device-resident 3D velocity |
| `physis-reaction` | Integer molecules are conserved across every hop, reaction and permeable-wall transfer (the CLI's 3D spatial path) | Antisymmetric hops; wall inflow/outflow counters with `after + outflow == before + inflow`; the CLI 3D tissue report marks the ledger exact |
| report | A number the reader can check | `mass_drift`, `energy_drift` and their relative values; O₂ balance for 2D reactions and the exact integer balance for 3D reactions |

For the CPU paths, mass drift is printed as `0.0` by construction: no mass is
transported, and the CLI substitutes the constant material mass into the
report. Energy drift is the ledger residual, so a nonzero value is a statement
about the discrete fluxes and the census arithmetic, not about sum order.

## GPU versus host

![GPU and host responsibilities](diagrams/gpu-host.svg)

Host: parse, check, lower; below the 2D coupled threshold, run the momentum
prediction and Brinkman penalization and the pressure projection; in the 3D
coupled path below 32,768 cells, run the momentum prediction and Brinkman
penalization; in the 2D reaction path, run the operator split and conservation
ledger below 65,536 cells; in a 3D spatial reaction run, run the continuum
reactions, the wall exchange and the stochastic SSA, with the continuum
diffusion step uploaded to the device at 65,536 cells or more;
compute the CFL mask and `stable_dt` in `f64`; upload state, velocity and
material values; run the step loop; read the field back at census intervals
(`run / 8` steps, at least one) and at the end; accumulate energy, drift and
phase means. At 65,536 cells or more the 2D coupled host uploads the face
velocities to the device momentum predictor, receives the predicted and
projected velocity and warm-start pressure from the device, and uploads the
projected velocity to the thermal solver. A device reaction run reads the
field back only at warm-up checkpoints, census frames and the end.

Device: assemble face fluxes, update fine and coarse cells, combine them and
total the wall balance, all in double-single arithmetic; in the coupled path
the kernel reads the projected staggered velocity for limited second-order
upwind advection and the
body mask for zero-speed penalized faces. From 65,536 cells the device also
runs the double-single momentum prediction (advection, viscosity, buoyancy and
Brinkman penalization) and the V-cycle-preconditioned double-single 2D pressure
projection, and the 2D reaction path runs its diffusion, finite-permeability or
Dirichlet wall exchange, uptake and conservation accumulators in one
double-single kernel. The 3D coupled path reaches the device at 32,768 cells:
the device momentum predictor runs advection, viscosity, buoyancy and Brinkman
penalization, a geometric V-cycle projects the pressure, the
projected velocity stays device-resident, and the 3D coupled transport kernel
advances the temperature against it with the same TVD-limited staggered
advection and diffusion as the host.

Both 2D thermal paths reach the device, conduction-only and coupled; the 3D
conduction path reaches it at 65,536 cells, the 3D coupled path at 32,768, and
the 2D reaction path at 65,536. Below a path's threshold, a `--backend gpu`
request prints a note and keeps the host solve. `Config::Mpm` and an
out-of-regime `surrogate` run stay on the CPU with a note; a 3D spatial
reaction run keeps its reactions, wall exchange and stochastic SSA (and
tau-leaping) on the host, with only the continuum diffusion step on the device
at 65,536 cells or more. A 2D coupled run
predicts momentum and projects pressure on the device at 65,536 cells or more
and keeps both on the host below, stating the projection choice in a note: at
80×80 the device momentum path is
dispatch-bound and 1.8× slower, while end to end from 256² it is 7.9× faster
(and 59× faster at 512²) than the mixed path and 6.2× (59×) faster than the
CPU backend.

## What is not wired yet

> **Canonical limits table** ([docs/architecture.md#what-is-not-wired-yet](#what-is-not-wired-yet)):
> this section is the canonical source for what is not wired yet. Update this
> table first; the `README.md` Solver scope section and the
> `docs/language-reference.md` "Not yet implemented" section summarize it and
> must not become a second, drifting copy.

Each row was checked in the code, not in an ADR or the README. The 3D stack
now reaches parity at library level: flow (`IncompressibleFlow3D`,
`Flow3DBody` with rotation), projection (multigrid CPU and V-cycle GPU),
transport (3D coupled transport with device-resident velocity), tiles
(`discir::tiled3d`), AMR (`discir::amr3d`, `physis-space::refine3d`), spatial
SSA with walls and tau-leaping (the CLI reaches both the exact hybrid limit and
tau-leaping through `--spatial`/`--spatial-exact` and `--spatial-tau`),
upscaling/zoom, the periodic surrogate regime and MPM material validation.
Momentum is no longer a gap in 2D or 3D: a
momentum law lowers to `Config::Flow` or `Config::Flow3D` and the CLI
integrates it. In 3D the default grid above the coupled solver's 64,000-cell
budget is a note and the run is conduction only, while an explicit `--grid`
runs the coupled solve.

| Gap | What exists | Where the gap lives | How verified |
| --- | --- | --- | --- |
| General interface traction and held-body motion | `vel`/`omega`/`gravity` and a constant couple `traction` (a `Vector<Pa>` literal) release a body in the coupled 2D and 3D paths (`RigidBody2D`/`RigidBody3D`, translation and interface torque); the declared 2D traction integrates over the unit-depth disk as `traction × 2πR` N on the body and the declared 3D traction over the sphere as `traction × 4πR²` N, both with zero moment about the centre and both reported in text and JSON; a body that declares none of them is held at its initial position | Non-constant (stress-derived, e.g. `sigma · n_out`) `traction` bindings still take the interface traction from the Brinkman penalization force and torque; there is no general surface-traction boundary condition on the fluid | The body and couple notes state whether motion and a declared traction are integrated; `acceptance.rs::a_body_with_a_declared_traction_accelerates_and_reports_the_force`, `a_3d_body_with_a_declared_traction_accelerates_and_reports_the_force`, `a_body_with_a_declared_velocity_moves_without_gravity`, `a_3d_gravity_declared_body_settles_like_the_library` and `the_3d_coupled_run_raises_a_plume_and_conserves_energy` |
| Tiled and adaptive execution on the GPU | `physis-gpu::DsTiledTransportSolver` runs the 2D `--tiles BX BY` and `physis-gpu::DsTiledTransportSolver3D` runs the 3D `--tiles BX BY BZ` conduction brick layouts on the device (device-side halo gather, every brick advancing together); `physis-gpu::DsAmrTransport2D` and `physis-gpu::DsAmrTransport3D` run the 2D and 3D `--amr` per-level upwind sweeps on the device (multilevel neighbour lookup, `dt / 2^level` subcycling, and a device drain of the coarse–fine register), with the quadtree/octree and the split/merge decisions on the host | The 2D and 3D adaptive GPU paths read their bricks and register back once per interval for the host adaptation; brick-level sleeping and skipped brick-steps exist only on the CPU tiled schedules; the flags reject coupled and reaction lowerings with exit code `2` | `main.rs::run_tiled`/`run_amr`; `gpu::execute_tiled`/`execute_tiled3d`/`execute_amr`/`execute_amr3d`; `physis-gpu` `tests/amr2d.rs` and `tests/amr3d.rs`; `acceptance.rs::tiled_gpu_conduction_matches_the_dense_cpu_and_reports_the_device`; `acceptance.rs::tiled_3d_gpu_conduction_matches_the_dense_cpu_and_reports_the_device`; `acceptance.rs::amr_gpu_conduction_matches_the_cpu_and_reports_the_device`; `acceptance.rs::amr_3d_gpu_conduction_matches_the_cpu_and_reports_the_device`; a `--tiles 2 2 2 --backend gpu` run reports `backend: gpu (metal) (tiled)`, and the 2D/3D `--amr --backend gpu` examples report `backend: gpu (metal) (amr)` |
| MPM inelastic combinations in the CLI | `physis-mpm` with quadratic B-spline transfer, neo-Hookean elasticity, J2 plasticity, scalar damage and total-`G_c` fracture calibration, the combined plastic-damage model (`PlasticDamageBody`, J2 return map on the effective stress, degraded by `(1 − d)` — Lemaitre coupling — with one shared internal-dissipation ledger `D_p + D_d`), 3D material validation, and two-way drag coupling to a 3D incompressible flow for elastic, plastic, damaging and plastic-damage bodies; the CLI lowers a `SoftBody<Material>` box to an MPM solve, selects J2 plasticity, scalar damage or their combination from body properties, and couples any of those bodies to a fluid through `fluid: <material>` (`examples/soft_block_fluid_3d.phys`) | The fluid coupling is drag-only (Stokes/Schiller–Naumann, no hydrodynamic pressure/added-mass force), and the combined damage-plasticity parameters have no independent calibration or benchmark beyond the material-point limits and z-bar/plastic-damage fixtures; damage is driven by the elastic energy-equivalent tensile strain `κ = σ_eq/E` rather than total deformation, so plastic flow alone does not open a crack; the yield surface softening and shared ledger are implemented and checked against the softened surface | `acceptance.rs::coupled_soft_block_settles_at_schiller_naumann_terminal_velocity`; `acceptance.rs::mpm_coupled_plastic_block_settles_in_water`; `acceptance.rs::mpm_coupled_damage_block_settles_in_water`; `acceptance.rs::mpm_plastic_damage_body_lowers_and_runs`; `docs_snippets.rs::mpm_soft_block_fluid_run_matches_docs`; the `material_3d` and `plastic_damage` tests |
| Learned surrogate outside the 2D diffusion, 2D periodic-advection and 3D periodic-advection–diffusion regimes | `physis-surrogate` 2D learned steps for the 32×32 Neumann pure-diffusion and periodic uniform-velocity advection–diffusion regimes, the 3D periodic 16³ uniform-velocity operator/regime/runtime, and the 3D periodic 16³ `NonUniformOperator3D` trained on the divergence-free Taylor–Green vortex (a banded Fourier operator, because the velocity couples modes); the CLI runs a `surrogate` clause in 2D when inside a regime, in 3D conduction, in the held-body, zero-velocity, non-buoyant slice of the 3D coupled thermal–flow path on the trained 16³ unit cube (uniform diffusivity 1e-3 m²/s, uniform capacity, smooth field in `[0.5, 1.5]`, trained step under `max_courant: 0.3`), and in the held-body coupled 3D path driven by `taylor_green(<amplitude>)` (amplitude at most `0.06 m/s`), reporting the regime, FVM agreement and per-step drift | The CLI 2D coupled, MPM and reaction solves report a note and fall back to the FVM reference, as do 3D coupled solves with a moving or buoyant body, an unlisted non-uniform velocity, or a Taylor–Green amplitude above the trained band, 3D solves off the trained unit cube or with non-uniform or other diffusivity or capacity, a field outside the band, or another step; 2D solves fall back off the 32×32 unit grid or outside the trained band. The Taylor–Green surrogate freezes the declared vortex for the energy step; a velocity that evolves under momentum or buoyancy is still outside the regime | `simulate::plan_surrogate_thermal`/`plan_surrogate_thermal3d`/`plan_surrogate_flow3d`; `acceptance.rs::surrogate_advection_inside_regime_runs_with_the_periodic_operator`, `surrogate_3d_inside_regime_runs_with_the_periodic_operator`, `surrogate_3d_coupled_inside_regime_runs_with_the_periodic_operator`, `surrogate_3d_coupled_taylor_green_inside_regime_runs_with_the_nonuniform_operator`, `surrogate_outside_regime_falls_back_to_the_fvm_numbers`, `surrogate_3d_outside_regime_falls_back_to_the_fvm_numbers`, `surrogate_3d_coupled_outside_regime_falls_back_to_the_fvm_numbers`, `surrogate_3d_coupled_taylor_green_outside_regime_falls_back_to_the_fvm_numbers`; `physis-surrogate` `three_d` and `nonuniform3d` tests |
| Reaction GPU 3D path | `physis-gpu::ReactionSolver` runs the 2D diffusion, finite-permeability wall exchange and fixed-concentration (Dirichlet) wall exchange, implicit Michaelis–Menten uptake, product species and conservation accumulators on the device at ≥ 65,536 cells, reading the field back only at census; `physis-gpu::SpatialDiffusion3D` runs the 3D spatial reaction solver's exact hybrid continuum diffusion step on the device at ≥ 65,536 cells (`PHYSIS_GPU_SPATIAL3D_MIN_CELLS` overrides) | The 3D spatial reactions, permeable wall exchange and stochastic SSA stay on the host, and tau-leaping stays CPU | `gpu::execute_reaction` in `crates/physis-cli/src/gpu.rs`; `physis-gpu` `tests/reaction.rs`; `acceptance.rs::gpu_reaction_diffusion_matches_the_cpu`, `gpu_reaction_dirichlet_wall_matches_the_cpu` and `gpu_spatial_3d_diffusion_matches_the_cpu`; a 3D tissue `--backend gpu` run prints the split note |
| Unsteady upscaling and zoom outside the 2D/3D conduction paths | `physis-scale` 2D/3D upscaling, bounds, steady zoom and unsteady zoom runtime; `physis run --upscale K` (with `--zoom-threshold`) runs the steady comparison and `--zoom-runtime` runs the unsteady runtime on the 2D and 3D conduction paths through `physis-scale` | Coupled thermal–flow, reaction and MPM lowerings reject both flags with exit code `2`; both run on the CPU and ignore a GPU or surrogate request with a note | `crates/physis-cli/tests/upscale.rs::upscale_reports_bounds_zoom_and_l2_errors`, `upscale_3d_reports_bounds_zoom_and_l2_errors`, `zoom_runtime_2d_reports_rounds_steps_retired_and_l2`, `zoom_runtime_3d_reports_rounds_steps_retired_and_l2`; `physis-scale` `upscale3d`, `zoom3d`, `coarse3d`, `runtime3d` tests |

`physis-space` runs
through `discir::tiled` and `discir::tiled3d` and `discir::amr`/`discir::amr3d`
on the conduction `--tiles`/`--amr` flags; `physis run` on the default paths
steps one uniform grid.

## Numbers in this page, and where they came from

| Number | Value | Source |
| --- | --- | --- |
| Workspace tests | `cargo test --workspace -- --list` lists 3064 tests at 2027-01-01 (3005 library/integration + 59 doctests; two ignored cylinder refinements → 3062 non-ignored) | `cargo test --workspace -- --list` counted by the `N tests, 0 benchmarks` lines per binary, cross-checked against the `: test` lines; method is `--list` plus the ignored count, not a full-pass claim |
| Coupled hot-sphere grid | 80 × 80, 0.025 m cells | `physis run` output; follows `FLOW_BODY_CELLS_ACROSS = 4` in `lower.rs:63` |
| Coupled hot-sphere result | 598.9964179614548 K sphere, 293.15173665174956 K water, 51 steps, max CFL 0.015790723687658725, zero drift | `physis run --backend cpu` |
| Coupled hot-sphere GPU result | `backend: gpu (metal)`, 598.9964179614581 K sphere, 293.1517366517497 K water, peak 0.000792400559819552 m/s, energy residual 1.9073486328125e-6 J (relative 3.8889967949484136e-16), host-projection note for 6,400 cells | `physis run examples/hot_sphere_2d.phys --backend gpu` |
| Device pressure projection threshold | 65,536 cells (256×256); the 2D coupled momentum predictor uses the same gate | `DEVICE_PROJECTION_MIN_CELLS` in `crates/physis-cli/src/gpu.rs`; `physis run --grid 256 --backend gpu` note |
| Device vs host path | 1.8× slower at 80², 7.9× faster at 256², 59× faster at 512² end to end (release); CPU vs GPU 6.2× and 59× | measured against the mixed path (device thermal step, host prediction and projection) and the CPU backend (`--steps 2`, best of three); timing-dependent |
| Plume | peak 0.0007924005598230721 m/s at 0.75 R off the axis; column mean 0.00015403032286222552 m/s over 48 cells; edge return flow -0.00011259876702626804 m/s | same run |
| Pressure solve | 133.1764705882353 CG iterations per step on average, max 146; `max div v` 1.8839096949108125e-15 1/s after projection | same run |
| Conduction-only grid | 160 × 160, 0.0125 m cells | `physis run` of a copy of the module with the `FluidMomentum` law removed; follows `BODY_CELLS_ACROSS = 8` in `lower.rs:58` |
| Conduction-only GPU result | `backend: gpu (metal)`, energy residual 9.5367431640625e-7 J (relative 1.9442298694112165e-16) after two steps | the same copy with `--backend gpu --steps 2` |
| 3D conduction grid | 80 × 80 × 80, 0.025 m cells | `physis run` output; follows `BODY_CELLS_3D_ACROSS = 4` in `lower.rs:70` |
| 3D conduction result | 598.3089873403553 K sphere, 293.15009736380546 K water, 2 steps, max CFL 0.5, zero drift, first step 4.4519675925925934 s | `physis run examples/hot_sphere_3d.phys --backend cpu` |
| 3D conduction GPU result | `backend: gpu (metal)`, 598.3089873403551 K sphere, 293.15009736380557 K water, energy drift 3.814697265625e-6 J (relative 3.8952375049298194e-16), 4.8e-15 relative agreement with the CPU sphere mean | `physis run examples/hot_sphere_3d.phys --backend gpu` |
| 3D GPU speed at 96³ | 0.089 s GPU against 0.301 s CPU (3.4×, release); 48³ is dispatch-bound (0.038 s GPU against 0.021 s CPU) | `physis run examples/hot_sphere_3d.phys --grid 96 --backend gpu/cpu`; timing-dependent |
| 2D tiled and adaptive GPU wall clocks | 512², 3 steps: dense CPU 0.066 s, dense GPU 0.039 s, tiled GPU 0.040 s (16 bricks of 128×128, 6 dispatches/step), adaptive GPU 0.310 s against adaptive CPU 0.375 s (4,156 bricks, 20 splits) | `physis run examples/conduction_2d.phys --grid 512 --steps 3 --backend cpu/gpu`, `--tiles 4 4 --backend gpu`, `--amr --backend cpu/gpu`; best of three, timing-dependent |
| 3D tiled and adaptive GPU wall clocks | 80³, 2 steps: dense CPU 0.166 s, dense GPU 0.060 s, tiled GPU 0.061 s (8 bricks of 40×40×40, 5 dispatches/step), adaptive GPU 0.115 s against adaptive CPU 0.055 s (1,056 bricks, 8 splits) | `physis run examples/hot_sphere_3d.phys --steps 2 --backend cpu/gpu`, `--tiles 2 2 2 --backend gpu`, `--amr --backend cpu/gpu`; best of three, timing-dependent |
| 3D coupled result at 32³ | 32 steps, 599.5167872880277 K sphere, 293.15005434316697 K water, max CFL 0.0020964446116519203, mean pressure CG 9.84375, zero drift | `physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu` |
| 3D coupled GPU result at 32³ | device momentum prediction and Brinkman penalization, device projection and coupled advection–diffusion against the projected staggered velocity, max CFL 0.0021046618958859144, mean pressure CG 9.75 max 12, energy drift 3.814697265625e-6 J (relative 3.895032077081651e-16), sphere 599.5167872880274 K, water 293.1500543431671 K | `physis run examples/hot_sphere_3d.phys --grid 32 --backend gpu` |
| 3D momentum predictor (GPU) | 20³ body-in-fluid: max relative velocity difference 5.9e-14, drag 1.2e-13, torque 5.5e-14 | `physis-gpu` `tests/momentum3d.rs`; `cargo test -p physis-gpu --test momentum3d -- --nocapture` |
| 3D coupled device threshold | 32,768 cells (32³) for momentum prediction, projection and coupled thermal advection–diffusion | `DEVICE_PROJECTION3D_MIN_CELLS` in `crates/physis-cli/src/gpu.rs` |
| 3D pressure multigrid (CPU) | 64³: cold 16 iterations, warm mean 11, vs 563 documented for the old IC(0) solve; 24³ periodic: cold 9, warm 6 | `physis-discir` `flow3d_pressure` test; ADR 0006 |
| 3D projection V-cycle (GPU) | 24³: 16 V-cycles vs 192 Jacobi-only, pressure difference 1.32e-12, velocity 1.18e-10; 64³: 16 vs 512 cold iterations (32× fewer), warm 11.2 vs 460.8 (41× fewer) | `physis-gpu` `projection3d_coarse` test; ADR 0006 |
| Lid-driven cavity, Re = 100 | 32×32 grid, 1924 steps, maximum u-profile error 0.00410 against Ghia et al.; mean pressure CG 45.7 | `physis-discir` `flow_cavity` test; `cargo test -p physis-discir --test flow_cavity -- --nocapture` |
| TVD advection, manufactured solutions | 2D coupled: velocity order 1.907, temperature order 1.972 (velocity was 0.946 before the limiter); 3D thermal: order 1.911 | `physis-discir` `mms_coupled` and `mms_coupled3d` tests |
| TVD limiter monotonicity | 2D and 3D step limits stay in [0, 1] with zero integral drift; unlimited 3D step overshoots to [-0.0576, 0.9678] | `physis-discir` `flux_direction` and `flux_direction_3d` tests |
| GPU coupled limiter | 50-step coupled GPU vs CPU max relative difference 1.588e-14, smooth field 1.008e-14, 500-step energy drift 7.641e-16 | `physis-gpu` `coupled_transport` test; `cargo test -p physis-gpu --test coupled_transport -- --nocapture` |
| 3D Rayleigh–Bénard | interpolated critical Rayleigh number 1677.0 vs continuum 1707.762 (1.8% error); growth -1.39 at Ra=1500, +0.97 at Ra=1800 | `physis-discir` `rayleigh_benard3d` test |
| 3D lid-driven cavity, Re = 100 | 16³, 594 steps; mid-plane vs 2D max |Δu| 0.0511; 2D vs Ghia 0.0355; 3D vs Ghia 0.0541 | `physis-discir` `flow3d_cavity` test |
| 3D lid-driven cavity, Re = 400 | 16³, 857 steps, mean CG 6.0 (max 10); mid-plane vs 2D max |Δu| 0.1027; 2D vs Ghia 0.1342; 3D vs Ghia 0.1648 | `physis-discir` `flow3d_cavity_re400` test |
| 3D natural convection | 20³, 61 steps, plume peak 0.3541 m/s (mean 0.1882 m/s), symmetry < 6e-13, energy drift 0, steady Nu 4.71 vs Churchill 6.21 at Ra_D=6400 | `physis-discir` `natural_convection3d` test |
| High-Re cavity | Re = 400: 3162 steps, max |Δu| 0.05554; Re = 1000: 4205 steps, max |Δu| 0.10615 on 32² | `physis-discir` `flow_cavity_high_re` test |
| 3D MPM coupling | sphere terminal velocity 4.326728e-3 m/s vs Stokes 4.360000e-3 and Schiller–Naumann 4.320076e-3 (0.154% error); worst ledger 1.798e-12 | `physis-mpm` `coupling3d` test |
| Inflow/outflow channel (2D) | Poiseuille mid-channel L2 error 0.0827%; uniform inlet outlet error 0.160%; outlet/inlet flux mismatch 1.080e-13; outlet-layer divergence 2.205e-13 1/s | `physis-discir` `inflow_outflow_channel` test |
| Inflow/outflow channel (3D) | uniform stream drift 0; Poiseuille mid-channel L2 error 0.4366%; flux mismatch 1.55e-14; run max divergence 5.995e-11 1/s | `physis-discir` `flow3d_inflow` test |
| Cylinder at Re = 100 and 200 | Re = 100, peak Cd (published 3.22–3.24): 3.39, St 0.2797 (6 cells/D); 3.51, St ≈ 0.290 (12 cells/D); 3.26, St ≈ 0.302 (24 cells/D); Re = 200: mean Cd 3.0640, St 0.2926; uniform inlet drift 0 | `physis-discir` `cylinder_drag` test (`--ignored` for the 12 and 24 cells/D runs) |
| de Vahl Davis cavity | Ra = 1e3: Nu 1.12012 (benchmark 1.118); Ra = 1e4: Nu 2.26813 (benchmark 2.243); |u|max 3.703 / 19.618 on 32² | `physis-discir` `natural_convection_cavity` test |
| Rayleigh–Bénard at Ra = 5000 | Nu 2.1393 vs Clever & Busse 2.112 (+1.3%); Ra = 3000: Nu 1.6772; +27.6% rise; max speed 18.134 | `physis-discir` `rayleigh_benard_finite_amplitude` test |
| Conjugate convection | Ra_D 1382; solid temperature drops 0.2803/0.2825/0.2838 on 32²/48²/64²; 64² plume peak 0.27168 m/s; energy drift 1.528e-16 | `physis-discir` `conjugate_convection` test |
| 3D Taylor–Green | Relative L2 errors on 16³, 32³ and 64³ grids are 6.425e-6, 2.000e-6 and 5.320e-7. The separate x–z refinement study gives orders 1.840 and 1.930 with mean 1.885. | `physis-discir` `taylor_green3d_order` test |
| 3D multigrid Poisson | 16/32/64³ relative L2 3.219e-3, 8.036e-4, 2.008e-4; orders 2.002 and 2.001; CG 10/11/13 | `physis-discir` `poisson3d_order` test |
| 3D heat mode (unit cube) | 16/32³ relative L2 2.402e-4, 5.961e-5; order 2.011 | `physis-discir` `heat3d_mode` test |
| 3D square duct | 2×16×16 L2 error 0.8920%, peak u 0.734458 vs 0.736714; coarse/fine ratio 3.89 | `physis-discir` `flow3d_duct` test |
| Temporal order | Coupled split: u order 1.101/1.098, T 1.042/1.081 on 32²; Heun thermal alone: T 1.947/1.968 | `physis-discir` `mms_temporal` test |
| 3D temporal order | Coupled split: u order 1.047/1.083, T 1.035/1.077 on 16³; Heun thermal alone on 24³: T 2.039/2.044 | `physis-discir` `mms_temporal3d` test |
| 3D MPM resampling | 90 → 144 particles by 54 splits; max particle axis 0.0298 → 0.0250 m; max stretch 1.492 → 1.499; mass exact, energy change 0; total-energy drift 6.866e-2 vs 3.002e-1 J | `physis-mpm` `resample3d` test |
| 3D SSA threshold sweep | thresholds 1/100/1000 mean O₂ 242.27–242.41 (0.06% spread); resolved continuum 232.07 (0.79% from SSA); dt = 0.1 worst offset 5.28% | `physis-reaction` `spatial3d_threshold` test |
| 3D tissue result | 16×8×8 grid, 605 steps, 4079 warm-up steps, before 32,705,054,912, inflow 19,931,239,680, consumed 19,931,116,416, after 32,705,178,176 molecules, integer balance exact, diffusion length 1.2926306828486194e-4 m vs 1.2598815766974242e-4 m analytic (2.60%) | `physis run examples/tissue_oxygen_3d.phys --backend cpu` |
| 3D tissue tau-leaping | same grid via `--spatial-tau`: before 32,623,103,845, inflow 48,864,679,926, outflow 28,980,243,113, consumed 19,889,825,550, after 32,617,715,108 (exact); diffusion length 1.2933308728009722e-4 m (2.65% error) | `physis run examples/tissue_oxygen_3d.phys --spatial-tau --backend cpu` |
| 3D spatial tau-leaping (slab) | tissue slab: tau mean 188.27, exact SSA mean 188.05, continuum 188.40 (tau error 0.07%, SSA 0.19%) | `physis-reaction` `spatial3d_tau` test |
| Adaptive conduction result | 128×128 grid, 3 steps, 268 bricks, 4 splits, 0 merges, cells per level [16128, 1024], zero register residual, relative energy drift 0.0 | `physis run examples/conduction_2d.phys --amr` |
| 3D MPM material validation | z-bar J2 yields at 1000.001 Pa, residual ε_zz 0.019815; damage peak 190.909 Pa vs f_t 200 Pa, internal damage dissipation 6.1309e-3 J vs G_c·A 5.7600e-3 J; wave speed 9.9863 m/s | `physis-mpm` `material_3d` test |
| 3D refine (octree) | 18 splits, 9 merges, relative drift 1.453e-15, error gain 1.37× vs flat, 0.0 register residual | `physis-space` `refine3d` test |
| Tiled conduction result | 128 × 128 cells, 3 steps, 16 bricks of 32 × 32 cells, fine 6.2% / coarse 62.5% / asleep 31.2%, 30 skipped brick-steps, zero energy drift | `physis run examples/conduction_2d.phys --tiles 4 4 --backend cpu` |
| MPM soft-body result | 64 particles on an 8 × 8 × 4 grid, 1172 steps, centre of mass 0.24987722237812182 m, velocity -0.0490595760974307 m/s, relative mass drift 1.1314374773249987e-15 | `physis run examples/soft_block_2d.phys` |
| Coupled MPM soft block result | 64 particles on a 20 × 20 × 24 grid, 33 steps, terminal velocity 0.0043237826568003936 m/s vs Schiller–Naumann 0.004320136996007131 m/s (0.084% error), relative mass drift 1.6176895428196529e-15 | `physis run examples/soft_block_fluid_3d.phys` |
| Tissue run | 31 × 31 cells, 171 steps, 3942 warm-up steps, supplied 1.4942020171648122e-9 mol, consumed 1.4942019373283121e-9 mol, wall flux 7.47101008582406e-8 mol/(m² s) | `physis run examples/tissue_oxygen_2d.phys --backend cpu` |
| Penetration depth | 2.6406140421257493e-4 m measured vs 2.5819888974716116e-4 m analytic | same run |
| Reaction diffusion threshold | 65,536 cells (256×256); 961 cells prints the host note | `DEVICE_DIFFUSION_MIN_CELLS` in `crates/physis-cli/src/gpu.rs`; `physis run examples/tissue_oxygen_2d.phys --backend gpu` |
| Reaction GPU result at 256² | 196,864 warm-up + 11,651 steps, 8.8 s GPU vs 977 s CPU in this run (≈111× under concurrent load; the earlier clean 655 s reference gives ≈74×), mean O₂/depth/consumed agree to 1.6e-8/7.2e-9/2.6e-8 relative | `physis run examples/tissue_oxygen_2d.phys --grid 256 --backend cpu/gpu`; timing-dependent |
| 3D spatial reaction GPU diffusion | 16×8×8 tissue forced to the device: mean O₂ 1.6972888e-3 mol/m³ and diffusion length 1.2926307e-4 m on both, agreeing to 4e-11 and 2e-10 relative; integer ledger exact on both | `PHYSIS_GPU_SPATIAL3D_MIN_CELLS=1 physis run examples/tissue_oxygen_3d.phys --backend gpu`; `acceptance.rs::gpu_spatial_3d_diffusion_matches_the_cpu` |
| Metal stencil throughput | 2.6e9 cell updates/s, 512 × 512, 100 iterations | ADR 0006 measured table |
| Double-single overhead | 1.30–1.56× the `f32` throughput at about `1e-13` accuracy | ADR 0009 |
| Census buckets | 8 readbacks per run | `CENSUS_BUCKETS` in `crates/physis-cli/src/gpu.rs:16` |

Machine for the runs below: this worktree's host, Apple Silicon with a Metal
adapter available. Both the CPU and GPU coupled runs were measured on the
Metal adapter, as was the conduction-only copy for the two-step figures above.
The ADR throughput numbers were not re-benchmarked.

## Commands run

Workspace tests, formatting, lints and the benchmark guard:

```text
$ cargo test --workspace -- --list 2>&1 | rg -c ': test$'
3064 listed at 2027-01-01 (3005 library/integration + 59 doctests; two ignored → 3062 non-ignored; listed-only count, see Numbers table)

$ cargo fmt --all --check; echo "fmt exit: $?"
fmt exit: 0

$ cargo clippy --workspace --all-targets -- -D warnings; echo "clippy exit: $?"
clippy exit: 0

$ cargo run --release -p xtask -- bench --check 2>&1 | tail -1
xtask bench --check: all metrics within their bands
```

Checks:

```text
$ ./target/debug/physis check examples/hot_sphere_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/hot_sphere_3d.phys
ok: 12 items
$ ./target/debug/physis check examples/tissue_oxygen_2d.phys
ok: 9 items
$ ./target/debug/physis check examples/capillary_o2.phys
ok: 9 items
$ ./target/debug/physis check examples/conduction_2d.phys
ok: 10 items
$ ./target/debug/physis check examples/soft_block_2d.phys
ok: 4 items
$ ./target/debug/physis check examples/tissue_oxygen_3d.phys
ok: 9 items
$ ./target/debug/physis check examples/soft_bar_yield_3d.phys
ok: 4 items
$ ./target/debug/physis check examples/thermal_phases_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/thermal_phases_3d.phys
ok: 12 items
```

The 3D conduction run:

```sh
./target/debug/physis run examples/hot_sphere_3d.phys --backend cpu
```

<!-- architecture-3d-run-output: docs_snippets.rs checks these lines -->

```text
note: body `Sphere`: rigid-body motion (translation/rotation through the grid) is not integrated; the body stays at its initial position
note: couple `FluidSolid`: temperature continuity is realised by the piecewise material properties; interface traction/torque and body motion are not integrated
note: law `FluidMomentum`: momentum is not integrated in the 3D reference solve; the run is conduction only and buoyancy is advisory
note: field `v`: the 3D conduction solve does not advect; the declared velocity is not applied
note: refine `Tank`: the dense grid stays uniform. Adaptive runs use the built-in gradient criterion
note: sleep: cells are not woken or suspended by the reference CPU solve
note: target: the reference CPU solve ignores the accelerator hint
note: field `p`: its initial value is not used by the 3D conduction solve
note: mass: the 3D conduction solve transports no mass through the closed tank; the material mass total is constant
note: grid: the 3D conduction path resolves the body with 4 cells across its diameter (80x80x80 cells); `--grid` overrides it
grid: 80 x 80 x 80 cells (0.025 m per cell)
backend: cpu
steps: 2
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.3089873403553 K
water mean temperature: 293.15009736380546 K
```

With `--backend gpu` the 3D conduction thermal step runs on the Metal device,
agreeing with the CPU sphere mean to `3.8e-16` relative and keeping the
relative energy drift at `3.9e-16`; at 96³ the GPU run takes 0.089 s against
0.301 s for the CPU (release, 3.4×). The GPU report's stable lines:

<!-- architecture-3d-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the 3D thermal step runs on the device (512000 cells, at or above the 65536 cell threshold)
grid: 80 x 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 2
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 3.814697265625e-6 (relative 3.8952375049298194e-16)
sphere mean temperature: 598.3089873403551 K
water mean temperature: 293.15009736380557 K
```

The 3D coupled run at `--grid 32` (32,768 cells, the device threshold):

```sh
./target/debug/physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu
```

<!-- architecture-3d-coupled-run-output: docs_snippets.rs checks these lines -->

```text
grid: 32 x 32 x 32 cells (0.0625 m per cell)
backend: cpu
steps: 32
simulated seconds: 5.0
max CFL: 0.0020964446116519203
pressure CG iterations per step: mean 9.84375, max 11
body centre: (1.0, 1.0, 1.8) m (held; declare `gravity`, `vel` or `omega` to release translation and rotation)
body velocity: (0.0, 0.0, 0.0) m/s
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 599.5167872880277 K
water mean temperature: 293.15005434316697 K
```

With `--backend gpu` the projection and the coupled advection–diffusion thermal
step run on the device against the projected staggered velocity, as in the note
above the report; the GPU values agree with the CPU to about `1e-12` relative.

The 3D tissue run:

```sh
./target/debug/physis run examples/tissue_oxygen_3d.phys --backend cpu
```

<!-- architecture-3d-tissue-run-output: docs_snippets.rs checks these lines -->

```text
grid: 16 x 8 x 8 cells (3.1497039417435604e-5 m per cell)
backend: cpu (spatial 3D)
spatial solver: spatial3d continuum bridge (threshold 1 molecule)
steps: 605
simulated seconds: 4.999999999996021
max CFL: 0.1
steady-state warm-up steps: 4079
O2 molecules before: 32705054912
O2 inflow through wall: 19931239680 molecules
O2 outflow through wall: 0 molecules
O2 consumed by respiration: 19931116416 molecules
O2 molecules after: 32705178176
O2 integer balance: before + inflow - outflow - consumed - after = 0 (exact: true)
O2 wall flux: 1.042542967594135e-7 mol/(m² s)
min tissue O2: 0.00025633120445496776 mol/m³
mean tissue O2: 0.0016972888144443446 mol/m³
diffusion length: 0.00012926306828486194 m (analytic lambda 0.00012598815766974242 m, error 2.60%)
```

The `SoftVolume3D` capillary example checks but does not lower:

```text
$ ./target/debug/physis run examples/capillary_o2.phys; echo "exit: $?"
error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)
exit: 2
```

The coupled run on the CPU:

```sh
./target/debug/physis run examples/hot_sphere_2d.phys --backend cpu
```

<!-- architecture-flow-run-output: docs_snippets.rs checks these lines -->

```text
note: body `Sphere`: no gravity, velocity or angular velocity is declared, so the body is held at its initial position and the interface traction does not move it
note: couple `FluidSolid`: temperature continuity is realised by the piecewise material properties; the interface traction is integrated from the Brinkman penalization force and torque, though the body is held because neither gravity nor a velocity is declared
note: refine `Tank`: the dense grid stays uniform. Adaptive runs use the built-in gradient criterion
note: sleep: cells are not woken or suspended by the reference CPU solve
note: target: the reference CPU solve ignores the accelerator hint
note: field `p`: its initial value is not used; the pressure is the projection potential (zero-mean gauge)
note: mass: the flow transports no mass through the closed tank; the material mass total is constant
note: law `FluidMomentum`: incompressible momentum with buoyancy, Brinkman no-slip on `Sphere` and a pressure projection is integrated on the staggered grid
note: buoyancy: Boussinesq -beta (T - T_ref) g with beta 2.1e-4 1/K, T_ref 293.15 K, g [0.0, -9.80665] m/s² (standard gravity; none is declared)
note: immersed no-slip: Brinkman penalty time 1e-4 s on the faces touching the body
note: operator split per step: momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> pressure projection -> energy advection–diffusion with the projected velocity
note: grid: the coupled flow path resolves the body with 4 cells across its diameter (80x80 cells); `--grid` overrides it
note: advection uses the projected velocity; the declared initial velocity [0.0, 0.0] m/s only seeds the first step
grid: 80 x 80 cells (0.025 m per cell)
backend: cpu
steps: 51
simulated seconds: 5.0
max CFL: 0.015790723687658725
operator split: momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> pressure projection -> energy advection-diffusion with the projected velocity
max velocity: 0.001974347057006071 m/s
mean upward velocity above sphere: 0.00015403032286222552 m/s (48 cells; column mean over |x - x_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)
peak upward velocity above sphere: 0.0007924005598230721 m/s (0.75 R off the axis)
return flow at the column edge: -0.00011259876702626804 m/s (mean over |x - x_c| >= 1.5R at the peak's height)
pressure CG iterations per step: mean 133.1764705882353, max 146
max |div v| after projection: 1.8839096949108125e-15 1/s
max slip speed on body: 0.0 m/s
body centre: (1.0, 1.0) m
body velocity: (0.0, 0.0) m/s
body net force: (0.0, 0.0) N
body torque about centre: 0.0 N*m
body angular velocity: 0.0 rad/s
body angle: 0.0 rad
body distance travelled: 0.0 m
momentum residual: 0.0 (worst, body + fluid, relative, per step)
angular momentum residual: 0.0 (worst, body + fluid, relative, per step)
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.9964179614548 K
water mean temperature: 293.15173665174956 K
```

The same module with `--backend gpu` runs the coupled path's thermal step on
the Metal device. The 80×80 grid is below the 65,536-cell threshold, so momentum
prediction and the pressure projection stay on the host and the run prints a
note; from 256×256 the momentum prediction and pressure projection move to the
device. The stable GPU
lines are:

<!-- architecture-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
max CFL: 0.015790723687694776
max velocity: 0.00197434705701088 m/s
mean upward velocity above sphere: 0.0001540303228622904 m/s (48 cells; column mean over |x - x_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)
peak upward velocity above sphere: 0.000792400559819552 m/s (0.75 R off the axis)
return flow at the column edge: -0.00011259876702825411 m/s (mean over |x - x_c| >= 1.5R at the peak's height)
max |div v| after projection: 3.684552662974738e-15 1/s
mass drift: 0.0 (relative 0.0)
energy drift: 1.9073486328125e-6 (relative 3.8889967949484136e-16)
sphere mean temperature: 598.9964179614581 K
water mean temperature: 293.1517366517497 K
```

The reaction run:

```sh
./target/debug/physis run examples/tissue_oxygen_2d.phys
```

<!-- architecture-reaction-run-output: docs_snippets.rs checks these lines -->

```text
note: couple `CapillaryWall`: the permeable wall is integrated as `J = p (c_blood - c_wall)` per boundary face with p = 0.005 m/s and c_blood = 0.01 mol/m³ on the x = 0 face
note: reaction `AerobicRespiration`: diffusion and reaction are operator-split (diffuse, then consume); the splitting error is first order in dt
note: reaction `AerobicRespiration` products (CO2, H2O) are tracked as tissue totals
note: species `Glucose` has no tissue field and is buffered at 1 mol/m³. Its reservoir exchange contributes to element supply
note: target: the reference CPU solve ignores the accelerator hint
note: the reaction run keeps diffusion on the host because 961 cells is below the 65536 cell threshold where the device solve wins
grid: 31 x 31 cells (3.2258064516129034e-5 m per cell)
steps: 171
simulated seconds: 20.0
max CFL: 0.9
steady-state warm-up steps: 3942
O2 total before: 2.6138414416897335e-9 mol
O2 total after: 2.613841521526234e-9 mol
O2 supplied through wall: 1.4942020171648122e-9 mol
O2 consumed by respiration: 1.4942019373283121e-9 mol
O2 wall flux: 7.47101008582406e-8 mol/(m² s)
O2 conservation residual: -4.1359030627651384e-25 mol (relative 2.767967795019342e-16)
min tissue O2: 0.0004306222187829417 mol/m³
mean tissue O2: 0.002613841521526234 mol/m³
penetration depth: 0.00026406140421257493 m (analytic lambda 0.00025819888974716116 m)
Glucose total: 1.0000000000000002e-6 mol
CO2 total: 3.468551271306761e-8 mol
H2O total: 3.468551271306761e-8 mol
stoichiometry: atoms balance across 1 reaction(s)
element C: before 6.034685512713069e-6 mol, after 6.034685512713069e-6 mol (supplied 1.4942019373283113e-9 mol, relative drift 0.0)
element H: before 1.2069371025426137e-5 mol, after 1.2069371025426137e-5 mol (supplied 2.9884038746566226e-9 mol, relative drift 0.0)
element O: before 6.1092842211822564e-6 mol, after 6.1092842211822564e-6 mol (supplied 4.482605971657936e-9 mol, relative drift 0.0)
```

The TVD and validation fixtures (stable lines; wall-clock times omitted):

```text
$ cargo test -p physis-discir --test mms_coupled -- --nocapture
mean orders: velocity 1.907, temperature 1.972; second order (>= 1.8): velocity true, temperature true

$ cargo test -p physis-discir --test mms_coupled3d -- --nocapture
3D mean temperature order 1.911; TVD-limited second-order upwind in thermal_model

$ cargo test -p physis-discir --test mms_temporal3d -- --nocapture
temporal orders (fixed grid, vs dt=0.00025): u=[1.0468264067787207, 1.082654048869827] T=[1.0354637024546756, 1.0770839288419483]
heun-only 3d temporal orders: T=[2.039442195229421, 2.0442033676745663]

$ cargo test -p physis-discir --test rayleigh_benard3d -- --nocapture
interpolated critical Rayleigh number 1677.0 vs continuum 1707.762 (relative error 0.018)

$ cargo test -p physis-discir --test flow3d_cavity -- --nocapture
  mid-plane vs 2D max |Δu| = 0.05109; 2D vs Ghia max |Δu| = 0.03546; 3D vs Ghia max |Δu| = 0.05406

$ cargo test -p physis-discir --test flow3d_cavity_re400 -- --nocapture
3D cavity Re=400 n=16: 857 steps, mean CG 6.0 (max 10), steady 9.91e-6
2D cavity Re=400 n=16: 1143 steps, mean CG 27.5 (max 37), steady 1.00e-5
  mid-plane vs 2D max |Δu| = 0.10265; 2D vs Ghia max |Δu| = 0.13416; 3D vs Ghia max |Δu| = 0.16480

$ cargo test -p physis-discir --test flow_cavity_high_re -- --nocapture
cavity Re=400 n=32: 3162 steps, max |Δv|/dt 9.98e-6
cavity Re=1000 n=32: 4205 steps, max |Δv|/dt 9.99e-6
  max absolute error: 0.10615

$ cargo test -p physis-mpm --test coupling3d -- --nocapture
  measured terminal velocity = 4.326728e-3 m/s
  Schiller–Naumann v_t 4.320076e-3 m/s; sphere error 0.15%, block error 0.15%

$ cargo test -p physis-gpu --test coupled_transport -- --nocapture
50-step coupled GPU vs CPU max relative difference: 1.588e-14
smooth 50-step coupled GPU vs CPU max relative difference: 1.008e-14
500-step coupled energy drift: 7.641e-16
```

The `elapsed` line (present in the real output, omitted from each block above)
is wall-clock time for parse, check, lowering and stepping, so it changes
between runs and machines; the docs-snippet tests ignore it too. Every other
figure above is deterministic: fixed grids, fixed horizons and fixed step
counts. The pressure CG counts are deterministic for this fixture but depend on
the projection's convergence, which is why `examples/README.md` leaves them out
of its shorter pin.
