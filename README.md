# Physis

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings, and
solver strategy in math-aligned syntax. The long-term goal is a compiler that
checks dimensions, topological form, frame, and conservation before generating
numerical code; the blueprint in
[the specification](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
describes that target.

The repository now runs a vertical slice end to end: `physis check` parses and
semantically checks a module, and `physis run` lowers five reference examples
onto the finite-volume and material-point solvers. The hot-sphere module has a momentum law, so it
runs the coupled incompressible-flow and thermal path; a module without one
takes the conduction-only thermal path, in 2D or in 3D. Either conduction path
can step on a brick decomposition with `--tiles` (two brick counts in 2D,
three in 3D) and run adaptively with `--amr`; coupled and reaction runs reject
both flags. The thermal step runs on Metal with `--backend
gpu` in both 2D paths and on the 3D conduction path. A 2D coupled run also
puts the pressure projection on the device when the grid has at least 65,536
cells (256×256). Below that threshold the projection stays on the host and the
run prints a note; the 3D coupled path uses the same device projection and
thermal diffusion at 32,768 cells or more and stays on the host below with a
note. A reaction–diffusion
run also puts its diffusion step on the device at 65,536 cells or more and
keeps it on the host below with a note; the capillary wall exchange,
Michaelis–Menten uptake and conservation ledger stay on the host with one
readback per step. Momentum prediction and Brinkman penalization remain host
steps either way. Only the 3D `SoftVolume3D` example (`capillary_o2.phys`)
checks without being lowered.

## Status

- `physis check` accepts all six reference examples:
  `examples/hot_sphere_2d.phys` (`ok: 12 items`),
  `examples/tissue_oxygen_2d.phys` (`ok: 9 items`),
  `examples/capillary_o2.phys` (`ok: 8 items`),
  `examples/hot_sphere_3d.phys` (`ok: 12 items`),
  `examples/conduction_2d.phys` (`ok: 10 items`) and
  `examples/soft_block_2d.phys` (`ok: 4 items`). It checks names, units,
  dimensions, topological forms, frames, `conserves` claims, stoichiometry, and
  the `couple`/`solve` interfaces.
- `physis run examples/hot_sphere_2d.phys --backend cpu` advances the coupled
  flow and thermal solve: an 80×80 grid over 5.0 simulated seconds in 51
  local-CFL steps. Momentum is integrated with Boussinesq buoyancy, Brinkman
  no-slip on the body and a pressure projection, and the energy equation is
  advected by the projected velocity. The run reports zero relative energy and
  mass drift and ends at 598.9964007489493 K in the sphere and
  293.151736681535 K in the water, with the plume reaching
  0.0008047103805385288 m/s above the body. `--backend gpu` runs the same
  coupled solve with the thermal step on the Metal device: `backend: gpu
  (metal)`, energy drift `9.5367431640625e-7 J` (relative
  `1.9444983974742068e-16`), sphere `598.9964007489531 K`, water
  `293.1517366815351 K`, and a plume peak of `0.0008047103805236407 m/s`. The
  80×80 grid is below the 65,536-cell threshold, so momentum prediction and the
  pressure projection stay on the host and the run says so in a note; at that
  size the device projection is dispatch-bound and 2.3× slower. From 256×256 the
  projection runs on the device: measured end to end in release against the
  mixed path (device thermal step, host projection), the coupled run is 4.5×
  faster at 256² and 25.8× faster at 512². The GPU report's stable lines are
  pinned below.

<!-- readme-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
max CFL: 0.015208942520422849
peak upward velocity above sphere: 0.0008047103805236407 m/s (0.75 R off the axis)
mass drift: 0.0 (relative 0.0)
energy drift: 9.5367431640625e-7 (relative 1.9444983974742068e-16)
sphere mean temperature: 598.9964007489531 K
water mean temperature: 293.1517366815351 K
```

- `physis run examples/tissue_oxygen_2d.phys --backend cpu` runs the
  reaction–diffusion path on the CPU: a 31×31 grid, 171 steps over 20.0
  simulated seconds after 3942 steady-state warm-up steps, with
  `1.4942020171648122e-9 mol` of O₂ supplied through the capillary wall and
  `1.4942019373283121e-9 mol` consumed by respiration. At 961 cells
  `--backend gpu` keeps diffusion on the host and says so in a note; from
  65,536 cells the diffusion step moves to the device while the wall exchange,
  Michaelis–Menten uptake and ledger stay on the host. At 256², selected with
  `--grid 256`, the device run is 1.32× faster than the CPU reference (495 s
  against 655 s over the full tissue horizon) and agrees with it to `1.5e-8`
  relative in penetration depth and in supplied and consumed O₂.
- `physis run examples/hot_sphere_3d.phys --backend cpu` runs the 3D conduction
  path: an 80×80×80 grid in 2 steps over 5.0 simulated seconds, ending at
  598.3089873403553 K in the sphere and 293.15009736380546 K in the water with
  zero drift. Momentum, buoyancy and advection are not integrated on this
  80×80×80 conduction run, and the body stays at its initial position. With
  `--backend gpu` the 3D thermal step runs on the Metal device: `backend: gpu
  (metal)`, energy drift `3.814697265625e-6` (relative
  `3.8952375049298194e-16`), sphere `598.3089873403524 K` and water
  `293.15009736380557 K`, agreeing with the CPU sphere mean to `4.8e-15`
  relative. At 96³ the GPU run takes 0.091 s against 0.340 s for the CPU
  (release). A 3D coupled flow run uses the device projection and thermal
  diffusion at 32,768 cells or more. The GPU report's stable
  lines are pinned below.

<!-- readme-3d-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the 3D thermal step runs on the device (512000 cells, at or above the 65536 cell threshold)
grid: 80 x 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 2
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 3.814697265625e-6 (relative 3.8952375049298194e-16)
sphere mean temperature: 598.3089873403524 K
water mean temperature: 293.15009736380557 K
```
- `physis run examples/conduction_2d.phys --tiles 4 4` runs the 2D conduction
  path on a 4×4 brick decomposition: a 128×128 grid in 3 steps, 16 bricks of
  32×32 cells, 30 skipped brick-steps, and zero energy drift. The report states
  the honest speed story: tiling is measured about 1.5× slower at 4,000 cells
  and the win is adaptivity and skipped work, not raw speed. The 3D conduction
  path runs the same decomposition with `--tiles BX BY BZ` and `--amr`;
  coupled and reaction runs are rejected with exit code `2` and a message
  naming the lowering it refused.
- `physis run examples/soft_block_2d.phys` lowers the `SoftBody<Steel>`
  declaration to 64 material points on an 8×8×4 MPM grid and releases the
  block under gravity: `backend: cpu (mpm)`, 1172 steps over 0.005 simulated
  seconds, the centre of mass falling from 0.25 m to 0.24987722237812182 m
  with velocity -0.0490595760974307 m/s, and a relative mass drift of
  1.1314374773249987e-15. A `SoftBody<Material>` box declaration selects this
  path automatically. It is not coupled to a fluid solve, and damage stays off
  because no damage declaration is integrated on this path; `--backend gpu`
  prints a note and stays on the CPU.
- `capillary_o2.phys` checks but is outside the current run subset: it declares
  a 3D `SoftVolume3D` tissue domain and a `surrogate` solve clause, and
  `physis run` supports neither.
- The Metal backend in `physis-gpu` measures **2.6e9 cell updates/s** on an
  Apple M4 Max (40-core GPU), 512×512, 100 iterations after warm-up
  ([ADR 0006](docs/adr/0006-gpu-compute-model.md)). Its double-single path costs
  1.30–1.56× the plain `f32` throughput for roughly `1e-13` accuracy.
- `physis-reaction` implements mass-action, Michaelis–Menten and Arrhenius rate
  laws, RK4 and stochastic solvers, a spatial Gillespie solver on
  `physis-space` bricks with finite-permeability walls, and a 1D continuum
  bridge. `physis run` uses its Michaelis–Menten network for the 2D tissue
  example, with a finite-permeability wall coupled to the reservoir
  concentration.
- `cargo test --workspace` passes **660 tests** (632 library/integration plus 28
  doctests). `cargo fmt --all --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` are clean, and
  `cargo run -p xtask -- bench --check` reports every metric inside its band.
  The [reproducibility page](docs/reproducibility.md) records the clean-checkout
  run that measures this count.
- `physis-mpm` implements the 3D material point method with neo-Hookean
  elasticity, quadratic B-spline transfer and scalar damage with fracture
  energy accounting ([ADR 0013](docs/adr/0013-material-point-method.md)). A
  `SoftBody<Material>` body declaration lowers to MPM particles and runs from
  `physis run`; its two-way coupling to a 3D incompressible flow and damage
  integration remain library-level. `physis-surrogate` implements one
  conservation-bounded learned coarse step
  ([ADR 0014](docs/adr/0014-learned-surrogates.md)) and is not reachable from
  `physis run`.

See the [quickstart](docs/quickstart.md) for the five-minute path from a
checkout to a checked module and a running simulation.

## What changed most recently

2026-12-23: the default `physis run` for `hot_sphere_2d.phys` is now the
coupled flow path — momentum, buoyancy, immersed no-slip and pressure
projection are integrated each step, which moves the report from a 160×160
conduction grid at 598.1600 K to an 80×80 coupled grid at 598.9964 K with plume
metrics; the same day added n-bucket time stepping (2–4 buckets) with a
refinement trigger in `physis-space`, brick split/merge with conservative
reflux, a finite-permeability wall in the spatial reaction solver, MPM damage
and fracture energy, a conservation-bounded learned surrogate, an
unsteady zoom runtime, an FFI host path that emits exactly the CLI's JSON, and
the `xtask bench` baseline guard now wired into CI. The 3D run path landed in
the same window: `hot_sphere_3d.phys` now runs the conduction-only 3D step on
an 80×80×80 grid (598.3089873403553 K sphere), and `physis-mpm` gained a
library-level two-way coupling of its particles to a 3D incompressible flow.
The 3D momentum terms and the MPM fluid coupling are not reachable from the
default 80×80×80 run, but a `SoftBody<Material>` declaration now selects the
MPM path for a gravity-released soft block. A 3D `--grid` above the coupled solver's
64,000-cell default budget takes the coupled path; the default 80×80×80 grid
stays conduction-only with a note. A gravity-declared body translates and
rotates through the grid; a body without gravity is held. Above 32,768 cells
the coupled path puts the projection and thermal diffusion on the Metal device.
The tiled and adaptive paths are reachable from the CLI for 2D and 3D
conduction: `physis run --tiles BX BY` (or `BX BY BZ` in 3D) steps the brick
decomposition, `--amr` steps the adaptive bricks, and the new
`examples/conduction_2d.phys` runs at `--tiles 4 4` with 16 bricks and 30
skipped brick-steps.

## 30-second check

```sh
cargo run --quiet -p physis-cli -- check examples/hot_sphere_2d.phys
```

```text
ok: 12 items
```

To run the same program and see the report, follow the
[quickstart](docs/quickstart.md#4-run-the-hot-sphere-example). To reformat
instead, use `cargo run --quiet -p physis-cli -- fmt <file>`.

## What this is not yet

`physis run` is not a general physics engine. It has five lowered paths:

- a coupled 2D incompressible-flow and thermal path with one `Volume2D`
  domain, one circular rigid body, a fluid momentum law, fluid and solid
  thermal laws, and a temperature-continuity interface, split each step into
  momentum prediction, Brinkman penalization, pressure projection and energy
  advection–diffusion;
- a conduction-only 2D thermal path for the same geometry when no momentum law
  is declared; the GPU backend runs this thermal step as well as the coupled
  path's thermal step;
- a conduction-only 3D thermal path for one `Volume3D` domain and one
  `Sphere3D` rigid body, with the same thermal laws and couple but no momentum,
  buoyancy or advection;
- a 2D reaction–diffusion path with one `Volume2D` tissue domain, one
  Michaelis–Menten reaction consuming one substrate, a reservoir field, and a
  permeable-wall couple;
- a 3D material-point (MPM) path for one `SoftBody<Material>` with a `Box2D`
  or `Box3D` shape, material density `rho`/`rho0`, optional `E` and `nu`,
  optional `gravity`, `vel` and `spacing`; the body is filled with particles
  on a background lattice and released under its declared gravity, with no
  fluid coupling and no damage integration.

Rigid bodies without a declared `gravity` stay fixed; an MPM soft body moves
under its declared `gravity`. `refine`/`sleep`/`target` are advisory notes. The
GPU runs the thermal step for the 2D conduction-only and coupled paths and for
the 3D conduction path; a coupled 2D GPU run also projects pressure on the
device at 65,536 cells or more and keeps it on the host below, saying which in
a note. A reaction run puts its diffusion step on the device at 65,536 cells
or more, keeps it on the host below with a note, and always keeps the capillary
wall exchange, Michaelis–Menten uptake and conservation ledger on the host (one
readback per step). Momentum prediction and Brinkman penalization stay on the
host. The 3D coupled path puts its projection and thermal diffusion on the
device at 32,768 cells or more and keeps them on the host below with a note;
`Config::Mpm` stays on the CPU with a note. `--tiles BX BY` (and `BX BY BZ` in
3D) runs the conduction path on the brick decomposition, and `--amr` runs it
adaptively; coupled and reaction runs are rejected with status `2` and a
message naming the lowering.
`SoftVolume3D` domains are rejected with status `2`; a 3D momentum law on a
default grid above the coupled solver's 64,000-cell budget is reported as a note
and the run stays conduction-only (an explicit `--grid` runs the coupled solve). The precise list, with the
commands used to verify it, is in
[Runtime limits](docs/language-reference.md#runtime-limits). Semantic
diagnostics also name a declaration rather than a source span because the AST
does not retain spans.

## Documentation

- [Quickstart](docs/quickstart.md): toolchain, every example check, the full
  coupled-run report, the reaction example, and a minimal checking module.
- [Language reference](docs/language-reference.md): declarations, expressions,
  the dimensional type system, enforced topological and frame rules, runtime
  scope, and what is still missing.
- [Grammar](docs/grammar.md): EBNF for the grammar `parser.rs` accepts.
- [Examples](examples/README.md): the six reference programs and the C
  embedding example.
- [Architecture](docs/architecture.md): the crate map, the five lowered paths,
  the tiled conduction mode, the conservation story and the not-wired table.
- [Reproducibility](docs/reproducibility.md): the clean-checkout build script,
  the stages it runs and the measured cost of a cold build.

Every ` ```phys ` block in the reference, quickstart, architecture and example
documentation, all six example programs, and the documented check/run output
are exercised by `crates/physis-cli/tests/docs_snippets.rs`, so the
documentation cannot drift from the parser, checker or CLI without a test
failure.

## Crates

Twelve library crates, the `physis-cli` driver and the `xtask` task runner:

| Crate | Role |
| --- | --- |
| `physis-core` | Exact rational dimensions, units, and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser, and formatter for `.phys` source |
| `physis-physir` | Dimensional, topological, frame, conservation, stoichiometry and interface checks |
| `physis-discir` | CPU finite-volume advection–diffusion (2D, 3D, tiled), coupled incompressible flow, local CFL control and compensated conservation accounting |
| `physis-gpu` | `wgpu`/Metal dense stencil, double-single transport and pressure-projection steps; supplies the 2D thermal step (conduction-only or coupled), the coupled pressure projection at ≥ 65,536 cells, and the reaction diffusion step at ≥ 65,536 cells for `physis run --backend gpu` |
| `physis-space` | Sparse Morton-ordered bricks, 2–4 bucket local time schedule, sleep/wake, refinement trigger, and split/merge with conservative reflux |
| `physis-reaction` | Rate laws, RK4 and stochastic solvers, spatial SSA with permeable walls, 1D reaction–diffusion bridge; supplies the tissue network for `physis run` |
| `physis-scale` | Cell upscaling, effective-tensor bounds, on-demand zoom and an unsteady zoom runtime |
| `physis-io` | VTK `.vti` and `.pvd` series plus PNG field export |
| `physis-ffi` | C ABI and Python host embedding; CPU-only `check`/`run_file` entry points that emit the CLI's JSON |
| `physis-mpm` | 3D material point method for large-deformation soft bodies, with scalar damage and fracture energy |
| `physis-surrogate` | Conservation-bounded learned coarse step: spectral operator, regime check and per-step audit |
| `physis-cli` | The `physis` driver (`check`, `fmt`, `run`) |
| `xtask` | Repository tasks: benchmark measurements and the `bench --check` baseline guard |

## Development checks

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p xtask -- bench --check
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.95.0 with rustfmt and
clippy). CI runs the format, clippy and test commands on macOS, Ubuntu and
Windows, and the benchmark baseline check on macOS, where the GPU timing is
meaningful.
