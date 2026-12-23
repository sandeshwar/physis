# Architecture: from a `.phys` file to a GPU kernel

This page follows one source file through the workspace as it exists on the
`physis-arch` branch: the crates that touch it, the checks that can reject it,
the configuration the CLI builds from it, the two numerical paths that can
advance it, and the report that comes out. It is written against the code, not
the ADRs; where the prose and the code disagree, the code wins and the
disagreement is listed at the end.

Three diagrams accompany the text:

- [Pipeline](diagrams/pipeline.svg): source to report, with side systems attached.
- [Conservation](diagrams/conservation.svg): what each stage guarantees, and how.
- [GPU and host](diagrams/gpu-host.svg): which arithmetic runs on the device.

All three are hand-written SVG using `currentColor`, so they follow the reader's
light or dark theme.

## The system in one diagram

![Pipeline: source to report with side systems](diagrams/pipeline.svg)

There are eleven crates: nine numerical or front-end stages, `physis-core`
underneath them, and the `physis-cli` driver on top. Four of the nine
(`physis-space`, `physis-scale`, `physis-io`, and the separate `physis-ffi`
embedding path) are not reachable from `physis run`, which is why the diagram
draws them dashed.

| Crate | Role | Depends on | On the `physis run` path? |
| --- | --- | --- | --- |
| `physis-core` | Exact rational dimensions, units and quantities | nothing | yes, through every stage |
| `physis-syntax` | Lexer, AST, parser, formatter | nothing | yes |
| `physis-physir` | Symbolic translation, dimensional/topological/frame/conservation/stoichiometry/interface checks | `core`, `syntax` | yes |
| `physis-cli` | `physis` binary: `check`, `fmt`, `run`; lowering to a solver config | `clap`, `core`, `syntax`, `physir`, `discir`, `gpu`, `reaction` | yes |
| `physis-discir` | CPU finite-volume transport, CFL control, local sub-stepping, conservation ledger, flow solver, 3D twins | `core` | yes (thermal and reaction) |
| `physis-gpu` | `wgpu`/Metal double-single stencil and transport kernels | `wgpu` | yes (thermal only) |
| `physis-reaction` | Rate laws, reaction network, RK4, Gillespie/tau-leaping, 1D bridge | nothing outside `std` | partly: network + Michaelis–Menten |
| `physis-space` | Sparse Morton bricks, two-level schedule, sleep/wake | nothing outside `std` | no |
| `physis-scale` | Upscaled tensors, arithmetic/harmonic bounds, on-demand zoom | `space` | no |
| `physis-io` | VTK `.vti` and PNG export of 2D and 3D fields, `.pvd` series | `discir` | no |
| `physis-ffi` | C ABI (`physis_check`, `physis_run_file`, `physis_version`) | `core`, `syntax`, `physir`, `discir`, `reaction` | no (separate embed path) |

ADR 0004 fixed one crate per stage. The dependencies have grown since that
record: `physis-cli` now links `discir`, `gpu` and `reaction`, and
`physis-scale` links `physis-space`. The dependency direction is still the
pipeline direction, with one exception: `physis-ffi` compiles
`physis-cli/src/lower.rs` and `simulate.rs` *by path* (`#[path = …]` in
`crates/physis-ffi/src/lib.rs`) so the embedded report is the CLI's report, not
a reimplementation.

## Stage 1: source → `physis-syntax`

`physis-syntax::parse(source)` returns either `Vec<Item>` or a `Vec<ParseError>`
with a byte `Span`. The four modules split the work:

| Module | Contents |
| --- | --- |
| `lexer.rs` | Tokens, including the Unicode operators (`∂`, `∇`, `∫`, `·`, `×`, `∩`) and unit-bearing numbers |
| `ast.rs` | `Item::{Domain, Material, Species, Field, Body, Population, Law, Reaction, Couple, Solve}` and expressions |
| `parser.rs` | Recursive-descent parser for the grammar in `docs/grammar.md` |
| `format.rs` | Canonical printer used by `physis fmt` and the docs round-trip test |

Two properties matter for everything downstream. The AST keeps names and
structure but deliberately drops source spans, so semantic diagnostics name a
declaration and quote the offending construct instead of pointing at a term.
And the parser accepts more than the runtime executes: `capillary_o2.phys`
parses and checks (`ok: 8 items`) even though its `SoftVolume3D` domains are not
runnable.

## Stage 2: `physis-physir` — translation and checks

`check::check(&items)` is the function `physis check` and `physis run` both call
(`crates/physis-physir/src/check/mod.rs:186`). It walks declarations in source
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
| Interfaces and strategy | `check/interface.rs` | `couple` boundary variables and dimensions; `solve` targets and parameters that name declarations |

The calculus layer also simplifies each translated equation
(`calculus/simplify.rs`, including the exact `∇·(∇×F) = 0` identity), so a
malformed reduction cannot slip through the checking pass. A warning does not
fail a module; one error makes `physis check` exit `1` and stops `physis run`
before lowering.

The process is a *check*, not a proof. It verifies the dimension of a
`conserves` claim and the balance of a reaction, but not that the discretised
scheme conserves anything. That guarantee is built in the next two stages.

## Stage 3: `physis-cli` — lowering to a configuration

`physis run` (`crates/physis-cli/src/main.rs`) parses, checks, then calls
`lower::lower_with_grid(&items, grid)` (`crates/physis-cli/src/lower.rs:158`).
The result is one of two configurations:

```rust
pub enum Config {
    Thermal(Box<ThermalConfig>),
    Reaction(Box<ReactionConfig>),
}
```

The dispatcher is literal: any `reaction` declaration selects `lower_reaction`;
everything else goes to `lower_thermal`. Each lowering is a whitelist. Anything
outside its subset fails with `error: <declaration>: <what is not supported yet>`
and exit status `2`.

### Thermal lowering (`lower.rs:165`)

Accepted:

- exactly one `Volume2D` domain with `box` and `adaptive` attributes and no
  `embedded_in`;
- exactly one `RigidBody<Material>` with a `Circle2D` shape and a `pos`; `vel`
  and `omega` are parsed and ignored;
- `Scalar<K> @Cell` temperature fields, one on the fluid domain and one on the
  body;
- exactly one energy law per phase; a momentum or mass law becomes a note;
- one `couple` on `∂(domain ∩ body)` with temperature continuity;
- one `solve` block whose only operational setting is
  `timestep: local_cfl(max_courant: …)`.

`lower_with_grid` builds a uniform `Grid2D` (`choose_grid`, `lower.rs:1084`):
start from the coarsest cell the `adaptive` range allows, then refine until the
body diameter spans `BODY_CELLS_ACROSS = 8` cells (`lower.rs:34`), clamped to the
`adaptive` minimum. `--grid N` overrides this with `N × N`.

For `examples/hot_sphere_2d.phys` that rule is visible in the report: the box is
2 m, the adaptive maximum is 5 cm, but the 10 cm sphere must span 8 cells, so
the cell is `0.1 / 8 = 0.0125 m` and the grid is `160 × 160`.

Materials become `physis_discir::Material` through `physis_core::Quantity`, so
unit conversion happens once, in `physis-core`, and the discretisation crate
works in SI `f64`. The body becomes a `Region` mask; the piecewise heat
capacity and diffusivity are written per cell from the solid/fluid material
values. The initial velocity comes from the one `Vector<m/s> @Edge` field and
is never updated.

### Reaction lowering (`lower.rs:473`)

Accepted: one reaction domain, a Michaelis–Menten `rate`, a substrate species
with a diffusivity `D` (or a material `D`), a `couple` of the form
`∂(Vessel ∩ Tissue)`, and a vessel field that sets the wall concentration. The
permeability is read but only used to decide the wall note; the wall is a fixed
Dirichlet reservoir. The grid is sized from the first-order
reaction–diffusion length `√(D·Km/(n·Vmax))`, at `λ/8` clamped into the
domain's `adaptive` range.

### Notes

Everything accepted but not integrated is emitted as a `note:` line on stderr
by `Config::notes()`. For a thermal run the note list is: body held fixed;
momentum held fixed; interface traction and body motion absent; refinement not
applied; sleep not applied; accelerator target ignored; unused fields; mass
constant. The notes are produced during lowering, so the `target` note prints
even when the GPU backend is actually selected (see "documentation drift").

## Stage 4a: `physis-discir` — CPU finite volume

`simulate::execute` (`crates/physis-cli/src/simulate.rs:75`) builds an
`AdvectionDiffusion` model from the lowered fields and steps it.

- **Grid.** `Grid2D` is cell-centred with a one-cell ghost ring and an
  `isize`-indexed interface for ghosts (`crates/physis-discir/src/grid.rs`).
  `Region` is the body mask; its `complement()` is the fluid.
- **Flux form.** `face_fluxes` (`flux.rs:305`) computes one flux per face,
  `F = capacity·u·φ − k·∇φ`, with second-order upwind advection and a
  harmonically averaged conductivity `k` across material faces. The same face
  value is applied to both adjacent cells, so the interior sum telescopes.
- **Time integration.** `Scalar2D::advance` (`flux.rs:403`) is plain Heun
  (SSP-RK2), a convex combination of Euler stages.
- **CFL.** `CflControl::local_cfl` (`timestep.rs:63`) evaluates
  `dt(|u_E|+|u_W|)/dx + dt(|u_N|+|u_S|)/dy + 2α dt(1/dx²+1/dy²)` per cell;
  `stable_dt` (`timestep.rs:88`) returns the largest stable coarse step.
- **Local sub-stepping.** `Scalar2D::advance_local` (`timestep.rs:149`)
  implements the blueprint's time buckets reduced to two levels. Cells at or
  above `substep_threshold` take two `dt/2` steps; the rest take one `dt` step
  with the time-averaged flux. A face shared by a fine and a coarse cell carries
  the average of the two fine-stage fluxes, so energy at the interface cancels.
  This is *time* sub-cycling inside one uniform grid, not the tile-level
  scheduling in `physis-space`.
- **Conservation ledger.** `ConservationLedger` (`conservation.rs:87`)
  accumulates boundary in/out per step and reports
  `drift = (final − initial) − (in − out)`, with every sum through a
  Kahan-compensated accumulator (`kahan.rs`).

The same crate also contains the pieces the CLI does not call: an incompressible
Chorin-projection solver with Boussinesq buoyancy and Brinkman penalisation
(`flow.rs`), and a complete 3D advection–diffusion/CFL/ledger stack
(`advection3d.rs`, `field3d.rs`, `grid3d.rs`). They are exercised by tests, not
by `physis run`.

## Stage 4b: `physis-gpu` — the thermal step on Metal

`crates/physis-cli/src/gpu.rs` is the CLI's adapter. It copies the lowered
state into the haloed GPU grid, builds a `TransportModel`, computes the energy
baseline and loops over `DsTransportSolver::step`.

`DsTransportSolver` (`crates/physis-gpu/src/transport.rs`) reproduces the CPU
flux-form step, but every value is a double-single `(hi, lo)` pair of `f32`s
(`float_float.wgsl`, ADR 0009). One local step is nine dispatches of five
kernel programs:

1. `flux_x`, `flux_y` on the first fine stage;
2. `update` for fine cells;
3. `flux_x`, `flux_y` on the second fine stage;
4. `update` again for fine cells;
5. `average_update` for coarse cells with `½(F₁+F₂)`;
6. `combine` to select fine or coarse results per cell;
7. `balance` to total wall fluxes into a 16-byte buffer.

The host still owns the CFL decision: `DsTransportSolver::new` computes each
cell's rate in `f64`, derives `dt_limit` and writes the fine/coarse mask to the
device. It also clamps each requested step to `stable_dt()`, the same rule as
`CflControl::clamp_dt`.

The crate also ships a plain `f32` five-point stencil (`stencil.rs`), a
double-single variant (`ds_stencil.rs`) and a host-side bucketed drift audit
(`audit.rs`, `DriftReport`); those are tested directly and are not used by
`physis run`.

## Stage 5: the report

Both paths produce `simulate::Outcome`; `Report` renders text and `to_json`
renders the same figures as one object (`simulate.rs:432`). Thermal runs print
grid, backend, steps, simulated seconds, max CFL, mass and energy drift, the two
phase means and elapsed time. Reaction runs print the O₂ inventory, supplied and
consumed amounts, the balance residual, tissue statistics and the penetration
depth next to the analytic `λ`.

`elapsed` includes parse, check, lowering and stepping, so it varies between
runs; the docs-snippet test deliberately ignores it.

## Side systems: where they attach

### `physis-space`

Sparse hierarchical space IR. `Space` holds non-overlapping bricks of
`8 << level` cells (level 0 is 8×8, up to `MAX_LEVEL = 3`), keyed in Morton
order. `Schedule` runs a two-level clock with sleep/wake: quiet bricks drop out
of both buckets and freeze until a boundary flux exceeds `wake_flux`.
`advect.rs` is its own conservative upwind solver so the crate can prove
conservation without depending on `physis-discir`.

Attach point: the space stage sits *between* DiscIR and execution in the
blueprint, and its schedule is the generalisation of `discir`'s two-level time
buckets. There is no code path from `physis-cli` to it: the CLI does not depend
on the crate, and one uniform grid is stepped directly.

### `physis-scale`

Renormalisation on top of the tile store. `cell::upscale` solves the two
periodic cell problems and returns an effective tensor plus the mean fine flux;
`tensor::Bounds` defines the arithmetic and harmonic bounds an effective value
must respect and checks it; `zoom::Model` spawns a `Patch` on a `physis_space`
tile, solves the true `k(x)` with macro boundary data, folds the aggregated flux
back into the coarse tensor and retires the patch when the sub-grid gradient
falls below `gradient_tol`.

Attach point: it consumes `physis-space` tiles and produces effective
coefficients for a coarse operator. Nothing in the CLI consumes tensors or
patches; `physis run` has no renormalised mode.

### `physis-reaction`

`rate.rs` has mass action, Michaelis–Menten, Arrhenius and power laws;
`network.rs` holds integer stoichiometry over named species; `deterministic.rs`
is RK4 with step doubling; `stochastic.rs` is Gillespie direct plus
tau-leaping; `bridge.rs` is a 1D reaction–diffusion with a permeability wall and
a hybrid integer/continuum switch.

Attach points: the CLI uses `ReactionNetwork` + `MichaelisMenten` during
lowering and then runs its own operator split in `simulate.rs:235`
(diffuse with `discir`, then consume with an implicit positive root), not the
crate's RK4 or bridge. The bridge and stochastic solvers are crate-level only.

### `physis-io`

Writes VTK XML `ImageData` (`.vti`) for `Scalar2D`/`Scalar3D`, multi-array
frames for `Vector3D`/`Vector2D`, a `.pvd` series index, and PNG heatmaps; no
physics and no dependency beyond `discir`. Attach point: it is a consumer of
the solver's output fields, adding no crate to the CLI.

### `physis-ffi`

Three C entry points declared in `bindings/include/physis.h`, with panics caught
at the boundary. `physis_run_file` writes the same JSON as `physis run --json`
by compiling the CLI's `lower.rs` and `simulate.rs` into the FFI crate. It is
the CPU reference path only: the graphics stack is not linked into the C ABI.

## Where conservation is enforced

![Conservation at each stage](diagrams/conservation.svg)

| Stage | What is guaranteed | Mechanism |
| --- | --- | --- |
| `physis-syntax` | nothing | Parses structure only |
| `physis-physir` | A `conserves X` claim is dimensionally supportable; reactions balance atoms, mass and charge | `check/conservation.rs`, `check/stoichiometry.rs`; a heuristic on dimensions, not a proof |
| `physis-cli` | Material mass is a fixed total | `V·(n_solid·ρ_solid + n_fluid·ρ_fluid)` computed once in `lower.rs` |
| `physis-discir` | A flux-form update can only change the total through the boundary | One face flux applied ±; harmonic face conductivity; Heun convexity; averaged fine/coarse flux; Kahan ledger |
| `physis-gpu` | The same statement, measured | Double-single flux kernels; on-device boundary totals; census readback and `f64` Kahan summation on the host |
| report | A number the reader can check | `mass_drift`, `energy_drift` and their relative values; O₂ balance for reactions |

For the thermal path, mass drift is printed as `0.0` by construction: no mass
is transported, and the CLI substitutes the constant material mass into the
report. Energy drift is the ledger residual, so a nonzero value is a statement
about the discrete fluxes and the census arithmetic, not about sum order.

## GPU versus host

![GPU and host responsibilities](diagrams/gpu-host.svg)

Host: parse, check, lower; compute the CFL mask and `stable_dt` in `f64`;
upload state and material values; run the step loop; read the field back at
census intervals (`run / 8` steps, at least one) and at the end; accumulate
energy, drift and phase means.

Device: assemble face fluxes, update fine and coarse cells, combine them and
total the wall balance, all in double-single arithmetic.

The reaction solve never reaches the device. `main.rs:118` routes
`Config::Reaction` to `simulate::execute` whatever `--backend` says, with an
explicit note when `--backend gpu` was requested.

## What is not wired yet

Each row was checked in the code, not in an ADR or the README.

| Gap | What exists | Where the gap lives | How verified |
| --- | --- | --- | --- |
| Momentum coupling | `IncompressibleFlow` with Chorin projection, Boussinesq buoyancy and Brinkman drag, plus five flow tests | `crates/physis-discir/src/flow.rs` is never constructed by the CLI; `lower.rs:334` turns a momentum law into a note | `rg -n IncompressibleFlow crates/physis-cli` → no matches; `rg -l IncompressibleFlow crates` → `flow.rs` and its tests only |
| Body motion and interface traction | `vel`/`omega` are parsed; body is a static `Region` mask | `lower.rs:242` (held fixed) and `lower.rs:365` (traction not integrated); `body_geometry` ignores `vel`/`omega` | The two `note:` lines appear in every hot-sphere run; no position update exists in `discir` |
| Tiled execution | `physis_space::Space`, `Schedule` (two-level + sleep/wake), `advect` | CLI depends on neither crate and steps one uniform `Grid2D` (`lower.rs:1084`, `simulate.rs:82`); `advance_local` is time sub-cycling, not tile scheduling | `crates/physis-cli/Cargo.toml` has no `physis-space`; the only two-level logic in the path is `discir/src/timestep.rs:149` |
| MPM | Nothing in code | `crates/physis-discir/src/lib.rs:86` is an empty `Discretizer` placeholder whose comment defers the scheme table | `rg -ni mpm crates` → no matches (only the blueprint markdown) |
| Reaction on GPU | `physis-reaction` and a CPU operator split | `crates/physis-cli/src/main.rs:118` forces reactions to the CPU; `physis-gpu` has transport kernels only | `rg -n reaction crates/physis-gpu/src` → no matches; the `--backend gpu` note in `main.rs` states the fallback |
| 3D from the CLI | `physis-discir` has `Grid3D`, `Scalar3D`, `AdvectionDiffusion3D`, `Sphere3D` and six 3D test files | `domain_geometry` accepts only `Volume2D` (`lower.rs:982`); no CLI code mentions the 3D types | `rg -n 'AdvectionDiffusion3D\|Grid3D' crates/physis-cli` → no matches; `Volume2D` check at `lower.rs:982` |

The same evidence says `physis-io` export, `physis-scale` zoom and the
`physis-space` sleep/wake schedule are crate-level features: none of the three
crates is a dependency of `physis-cli`.

## Numbers in this page, and where they came from

| Number | Value | Source |
| --- | --- | --- |
| Workspace tests | 360 passed, 0 failed | `cargo test --workspace` (below) |
| Hot-sphere grid | 160 × 160, 0.0125 m cells | `physis run` output; follows `BODY_CELLS_ACROSS = 8` in `lower.rs:34` |
| Hot-sphere CPU result | 598.1600054702662 K sphere, 293.15344989984897 K water, 3 steps, CFL 0.5, zero drift | `physis run --backend cpu` |
| Hot-sphere GPU result | 598.1600052808176 K sphere, 293.1534499002043 K water; energy residual 9.5367431640625e-7 J (relative 1.9442298694112165e-16) | `physis run --backend gpu` |
| Tissue run | 31 × 31 cells, 171 steps, 3942 warm-up steps, supplied 1.4963694108381566e-9 mol, consumed 1.496369331101071e-9 mol | `physis run examples/tissue_oxygen_2d.phys` |
| Penetration depth | 2.6445422268242525e-4 m measured vs 2.5819888974716116e-4 m analytic | same run |
| Metal stencil throughput | 2.6e9 cell updates/s, 512 × 512, 100 iterations | ADR 0006 measured table |
| Double-single overhead | 1.30–1.56× the `f32` throughput at about `1e-13` accuracy | ADR 0009 |
| Census buckets | 8 readbacks per run | `CENSUS_BUCKETS` in `crates/physis-cli/src/gpu.rs:16` |

Machine for the runs below: this worktree's host, Apple Silicon with a Metal
adapter available (`backend: gpu (metal)`). The ADR numbers are quoted as the
ADRs recorded them; I did not re-benchmark the stencil.

## Commands run

Workspace tests and formatting:

```text
$ cargo test --workspace 2>&1 | rg '^test result:' | awk '{p+=$4; f+=$6} END {print "passed", p, "failed", f}'
passed 360 failed 0

$ cargo fmt --all --check; echo "fmt exit: $?"
fmt exit: 0
```

Checks:

```text
$ ./target/debug/physis check examples/hot_sphere_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/capillary_o2.phys
ok: 8 items
$ ./target/debug/physis check examples/tissue_oxygen_2d.phys
ok: 9 items
```

The 3D blueprint example checks but does not lower:

```text
$ ./target/debug/physis run examples/capillary_o2.phys; echo "exit: $?"
error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)
exit: 2
```

Thermal run on the CPU:

```text
$ ./target/debug/physis run examples/hot_sphere_2d.phys --backend cpu
note: body `Sphere` is held fixed: rigid-body motion is not integrated
note: law `FluidMomentum`: momentum is held fixed, the thermal solve reads the initial velocity
note: couple `FluidSolid`: interface traction and body motion are not integrated; temperature continuity is realised by the piecewise material properties
note: refine `Tank`: the reference grid is uniform, so refinement is not applied
note: sleep: cells are not woken or suspended by the reference CPU solve
note: target: the reference CPU solve ignores the accelerator hint
note: field `p` is not used by the thermal solve
note: mass: the thermal solve transports no mass; the material mass total is constant
grid: 160 x 160 cells (0.0125 m per cell)
backend: cpu
steps: 3
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.1600054702662 K
water mean temperature: 293.15344989984897 K
elapsed: 0.1884145 s
```

The same module on Metal:

```text
$ ./target/debug/physis run examples/hot_sphere_2d.phys --backend gpu
note: body `Sphere` is held fixed: rigid-body motion is not integrated
note: law `FluidMomentum`: momentum is held fixed, the thermal solve reads the initial velocity
note: couple `FluidSolid`: interface traction and body motion are not integrated; temperature continuity is realised by the piecewise material properties
note: refine `Tank`: the reference grid is uniform, so refinement is not applied
note: sleep: cells are not woken or suspended by the reference CPU solve
note: target: the reference CPU solve ignores the accelerator hint
note: field `p` is not used by the thermal solve
note: mass: the thermal solve transports no mass; the material mass total is constant
grid: 160 x 160 cells (0.0125 m per cell)
backend: gpu (metal)
steps: 3
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 9.5367431640625e-7 (relative 1.9442298694112165e-16)
sphere mean temperature: 598.1600052808176 K
water mean temperature: 293.1534499002043 K
elapsed: 0.2623695 s
```

The reaction run:

```text
$ ./target/debug/physis run examples/tissue_oxygen_2d.phys
note: couple `CapillaryWall`: the permeable wall is realised as a fixed-concentration reservoir (the infinite-permeability limit) held at `0.01` on the x = 0 face; a finite permeability is not integrated
note: reaction `AerobicRespiration`: diffusion and reaction are operator-split (diffuse, then consume); the splitting error is first order in dt
note: products of `AerobicRespiration` (CO2, H2O, ATP) are not tracked by the reference solve
note: couple `CapillaryWall`: the declared permeability 0.005 m/s only sets the reservoir; the wall concentration is fixed
note: target: the reference CPU solve ignores the accelerator hint
grid: 31 x 31 cells (3.2258064516129034e-5 m per cell)
steps: 171
simulated seconds: 20.0
max CFL: 0.9
steady-state warm-up steps: 3942
O2 total before: 2.617816324414572e-9 mol
O2 total after: 2.617816404151657e-9 mol
O2 supplied through wall: 1.4963694108381566e-9 mol
O2 consumed by respiration: 1.496369331101071e-9 mol
O2 conservation residual: 4.1359030627651384e-25 mol (relative 2.76395857387148e-16)
min tissue O2: 0.0004312884279945514 mol/m³
mean tissue O2: 0.002617816404151657 mol/m³
penetration depth: 0.00026445422268242525 m (analytic lambda 0.00025819888974716116 m)
elapsed: 4.417195875 s
```

The `elapsed` lines are wall-clock and change run to run. The GPU run prints
the same `target` note as the CPU run because notes are generated during
lowering, before the backend is resolved.

## Documentation drift noticed

These existing statements are behind the code. They were not edited, because
this page is the only documentation in scope:

- `README.md` says the Metal backend and reaction bridge are "not yet through
  `physis run`". Both are: `--backend gpu` produces `backend: gpu (metal)`, and
  `examples/tissue_oxygen_2d.phys` runs a Michaelis–Menten reaction solve.
- `README.md` reports "269 tests"; the current workspace reports 360.
- `docs/language-reference.md` says reactions are rejected with status `2`,
  that species/reactions are outside the runtime, and that `physis run` never
  dispatches to the GPU. `capillary_o2.phys` still fails in the CLI, but the 2D
  `tissue_oxygen_2d.phys` reaction path runs, and the GPU path exists.
- `docs/language-reference.md` says `physis run` only supports a horizon and
  `local_cfl`; that is still true, but it omits `--grid`, `--steps` and
  `--json`.
- `examples/README.md` lists two examples and says "the dimensional checker and
  runtime are not implemented yet"; there are now three runnable/checkable
  examples and both stages exist.
