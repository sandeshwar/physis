# Physis examples

The [simulation examples](../docs/simulations.md) include eight standalone
`.phys` experiments and an offline gallery. Start with
[colliding prisms](simulation/collide.phys) or [3D clouds](simulation/weather.phys).

Fifteen of the sixteen programs in the table below run through `physis run`. The 3D
`SoftVolume3D` program and the C embedding example exercise the checker.
The [equation compiler guide](../docs/equations.md) explains how to write
a new model and verify the result.

Five more files hold [building blocks](../docs/blocks.md#in-a-phys-file):
[hammer](blocks/hammer.phys), [table](blocks/table.phys), [cup](blocks/cup.phys),
[pendulum](blocks/pendulum.phys), where the hammer swings on a hinge, and
[kitchen](blocks/kitchen.phys), which imports the cup and the table.

| File | Blueprint | `physis run` | Demonstrates |
| --- | --- | --- | --- |
| [equations/exchange_2d.phys](equations/exchange_2d.phys) | Coupled transport | compiled equations (CPU) | periodic transport, diffusion and conservative exchange between two species |
| [equations/heat_3d.phys](equations/heat_3d.phys) | Heat equation | compiled equations (CPU) | insulated block with spatially varying heat capacity |
| [equations/scroll_wave_3d.phys](equations/scroll_wave_3d.phys) | Scroll wave | compiled equations (CPU) | twisted excitation with limited fourth-order diffusion |
| [equations/oscillator.phys](equations/oscillator.phys) | Local ODE system | compiled equations (CPU) | two coupled first-order laws and a fixed time step |
| `hot_sphere_2d.phys` | Example A, reduced to 2D | coupled flow + thermal path (GPU/CPU) | domains, materials, fields, a rigid body, three laws, a fluid-solid couple, and a solve block |
| `tissue_oxygen_2d.phys` | Example B, reduced to 2D | reaction path (CPU/GPU) | species, a Michaelis–Menten reaction, a reservoir field, a permeable-wall couple, and a solve block |
| `capillary_o2.phys` | Example B, 3D | not lowered | a 3D tube network, a stoichiometric reaction, a membrane couple, and a surrogate solve clause |
| `hot_sphere_3d.phys` | Example A, in 3D | 3D conduction path (GPU/CPU); coupled 3D with an explicit `--grid` | a `Volume3D` box, `Sphere3D` body, the same three laws, and a `Vector<m/s> @Edge` velocity field |
| `conduction_2d.phys` | Example A, reduced to 2D conduction | 2D conduction path (CPU, dense, `--tiles` or `--amr`) | a momentum-free thermal module, the same fluid-solid couple, and a tiled or adaptive brick run |
| `thermal_phases_2d.phys` | — (language-feature conduction) | 2D conduction path (CPU) | user functions, material phases and phase references, a string title, explicit frames, a frame conversion, vector indexing, modulo and member assignment |
| `thermal_phases_3d.phys` | — (language-feature conduction) | 3D conduction path (CPU) | the same newer declaration surface in 3D: user functions, material phases, a string title, explicit frames, a frame conversion, vector indexing, modulo and member assignment |
| `soft_block_2d.phys` | — (MPM soft body) | MPM path (CPU) | a `SoftBody<Steel>` box released under gravity, lowering to 64 material points on an 8×8×4 grid |
| `soft_bar_yield_3d.phys` | — (MPM plastic bar) | MPM path (CPU) | a `SoftBody<Steel>` bar pulled through its grips with J2 plasticity, lowering to 90 material points on a 9×9×16 grid |
| `soft_block_fluid_3d.phys` | — (MPM fluid-coupled block) | MPM path (CPU) | a `SoftBody<Rubber>` block settling in water via `fluid: Water`, exchanging momentum with a 3D incompressible flow on a 20×20×24 grid |
| `tissue_oxygen_3d.phys` | Example B, 3D | 3D spatial reaction path (CPU) | a `Volume3D` tissue slab, a `Volume3D` vessel, a Michaelis–Menten reaction, and a permeable capillary wall on the spatial 3D solver |
| `population_growth.phys` | — (stochastic population) | population path (CPU) | a `population` of `Bacterium` over a `Volume3D`, lowered to a Gillespie birth–death run with an exact molecule ledger |
| `embed/check.c` | — | — | a C host that links `physis-ffi` and checks a module in memory |

## Check every program

<!-- examples-check-output: docs_snippets.rs compares these ok lines -->

```text
$ cargo run --quiet -p physis-cli -- check examples/hot_sphere_2d.phys
ok: 12 items
$ cargo run --quiet -p physis-cli -- check examples/tissue_oxygen_2d.phys
ok: 9 items
$ cargo run --quiet -p physis-cli -- check examples/capillary_o2.phys
ok: 9 items
$ cargo run --quiet -p physis-cli -- check examples/hot_sphere_3d.phys
ok: 12 items
$ cargo run --quiet -p physis-cli -- check examples/conduction_2d.phys
ok: 10 items
$ cargo run --quiet -p physis-cli -- check examples/soft_block_2d.phys
ok: 4 items
$ cargo run --quiet -p physis-cli -- check examples/tissue_oxygen_3d.phys
ok: 9 items
$ cargo run --quiet -p physis-cli -- check examples/soft_bar_yield_3d.phys
ok: 4 items
$ cargo run --quiet -p physis-cli -- check examples/soft_block_fluid_3d.phys
ok: 5 items
$ cargo run --quiet -p physis-cli -- check examples/thermal_phases_2d.phys
ok: 12 items
$ cargo run --quiet -p physis-cli -- check examples/thermal_phases_3d.phys
ok: 12 items
$ cargo run --quiet -p physis-cli -- check examples/population_growth.phys
ok: 4 items
$ cargo run --quiet -p physis-cli -- check examples/equations/exchange_2d.phys
ok: 8 items
$ cargo run --quiet -p physis-cli -- check examples/equations/heat_3d.phys
ok: 6 items
$ cargo run --quiet -p physis-cli -- check examples/equations/oscillator.phys
ok: 5 items
$ cargo run --quiet -p physis-cli -- check examples/equations/scroll_wave_3d.phys
ok: 8 items
```

`ok` means the parser and the dimensional, topological, frame, conservation,
stoichiometry and interface checker all accepted the file. It does not imply
that `physis run` can lower it.

## Run the supported programs

The hot-sphere coupled run:

```sh
cargo run --quiet -p physis-cli -- run examples/hot_sphere_2d.phys --backend cpu
```

The stable report lines are:

<!-- examples-thermal-run-output: docs_snippets.rs checks these lines -->

```text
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
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.9964179614548 K
water mean temperature: 293.15173665174956 K
```

The same coupled run with `--backend gpu` puts the thermal step on the Metal
device. At 80×80 the grid is below the 65,536-cell threshold, so momentum
prediction and the pressure projection stay on the host and the run prints a
note; from 256×256 momentum prediction, Brinkman penalization and the pressure
projection move to the device. Its stable GPU lines are:

<!-- examples-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
max CFL: 0.015790723687694776
energy drift: 1.9073486328125e-6 (relative 3.8889967949484136e-16)
sphere mean temperature: 598.9964179614581 K
water mean temperature: 293.1517366517497 K
```

The 80×80 example stays on the host prediction and projection, where the
device solve is dispatch-bound and 2.3× slower. Measured end to end in release
against the mixed path (device thermal step, host prediction and projection),
the device path is 5.4× faster at 256² and 47× faster at 512².

The reaction–diffusion run:

```sh
cargo run --quiet -p physis-cli -- run examples/tissue_oxygen_2d.phys --backend cpu
```

Its stable lines are:

<!-- examples-reaction-run-output: docs_snippets.rs checks these lines -->

```text
grid: 31 x 31 cells (3.2258064516129034e-5 m per cell)
steps: 171
simulated seconds: 20.0
max CFL: 0.9
```

At 961 cells the grid is below the 65,536-cell threshold, so `--backend gpu`
keeps diffusion on the host and prints a note; from 256² the diffusion step
moves to the device. `--grid 256` selects the 256×256 tissue grid used for that
measurement: the device run is 1.32× faster than the CPU reference (495 s
against 655 s over the full horizon) and agrees to `1.5e-8` relative.

The 3D conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/hot_sphere_3d.phys --backend cpu
```

<!-- examples-3d-run-output: docs_snippets.rs checks these lines -->

```text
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

The 3D path is conduction only on the default 80×80×80 grid: momentum,
buoyancy and advection are notes, and the body stays at its initial position.
An explicit `--grid` runs the coupled 3D solve; at `--grid 32` (32,768 cells)
the run takes 32 steps and reaches 599.5167872880277 K in the sphere and
293.15005434316697 K in the water with zero drift, and a body that declares
`gravity`, `vel` or `omega` translates and rotates through the grid. With
`--backend gpu` the 3D thermal
step runs on the Metal device (`backend: gpu (metal)`), agrees with the CPU
sphere mean to `3.8e-16` relative, and keeps the relative energy drift at
`3.9e-16`; at 96³ it takes 0.091 s against 0.340 s for the CPU (release). A 3D
coupled flow run uses the device projection and coupled advection–diffusion at
32,768 cells or more and stays on the host below with a note.

The stable GPU lines:

<!-- examples-3d-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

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

The 3D tissue example:

```sh
cargo run --quiet -p physis-cli -- run examples/tissue_oxygen_3d.phys --backend cpu
```

A `Volume3D` reaction module lowers to the spatial 3D compartment SSA solver;
`--spatial` (or `--spatial-exact`) selects the same solver explicitly. Its
stable lines are:

<!-- examples-3d-tissue-run-output: docs_snippets.rs checks these lines -->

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

The oxygen ledger closes in whole molecules, and the measured diffusion length
is 2.60% from the analytic value. This 1,024-cell example stays on the CPU.
At 65,536 cells or more, `--backend gpu` runs the hybrid solver's continuum
diffusion step on the GPU. Reactions, wall exchange and stochastic sampling
stay on the CPU.

`--spatial-tau` runs the same example with every cell stochastic and
tau-leaped rather than at the default exact hybrid limit. The integer ledger
still closes exactly, and the extra sampling noise widens the diffusion-length
error to 2.65%.

```sh
cargo run --quiet -p physis-cli -- run examples/tissue_oxygen_3d.phys --spatial-tau --backend cpu
```

<!-- examples-3d-tissue-tau-run-output: docs_snippets.rs checks these lines -->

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

The tiled 2D conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/conduction_2d.phys --tiles 4 4 --backend cpu
```

<!-- examples-tiled-run-output: docs_snippets.rs checks these lines -->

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

`--tiles BX BY` runs a 2D conduction path on `BX x BY` bricks, and
`--tiles BX BY BZ` runs a 3D conduction path on `BX x BY x BZ` bricks; either
takes the same number of steps as the dense path with the same energy drift.
With `--backend gpu`, a 2D `--tiles BX BY` run steps the brick decomposition
on the device through `DsTiledTransportSolver`: a device-side halo gather and
two-level cell buckets, with every brick advancing together (brick-level
sleeping stays on the CPU tiled path). A 3D `--tiles` run or any `--amr` run
with `--backend gpu` prints a note and stays on the CPU. The tiling note is
deliberate: tiling is measured about 1.5× slower at 4,000 cells, and the win
is adaptivity and skipped work. Coupled and reaction modules reject `--tiles`
with exit code `2` and an `error:` line naming the lowering; see the exact
messages in the
[architecture page](../docs/architecture.md#the-tiled-conduction-run).

The adaptive 2D conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/conduction_2d.phys --amr
```

`--amr` steps the same 128×128 grid on an adaptive brick decomposition;
`--amr-max-level N` sets the split limit. Its stable lines are:

<!-- examples-amr-run-output: docs_snippets.rs checks these lines -->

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

Like tiling, the adaptive driver covers the 2D and 3D conduction lowerings and
rejects coupled and reaction modules with exit code `2`.

The language-feature conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/thermal_phases_2d.phys --backend cpu
```

`thermal_phases_2d.phys` keeps the 2D conjugate conduction physics of
`conduction_2d.phys` and exercises the newer declaration surface: a pair of
user-defined functions (including a `%` rate helper), material `phase` blocks
with `m.Solid.rho`-style references, an interpolated phase title, explicit
`[frame: eulerian]` / `[frame: lagrangian]` fields, a `eulerian(...)` frame
conversion, `v[0]` vector indexing, and member assignment in the laws and
couple. Its stable lines are:

<!-- examples-phases-run-output: docs_snippets.rs checks these lines -->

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

The 3D language-feature conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/thermal_phases_3d.phys --backend cpu
```

`thermal_phases_3d.phys` gives the same declaration surface a `Volume3D` box
and a `Sphere3D` body: user functions, material `phase` blocks and phase
references, an interpolated phase title, explicit field frames, a `eulerian(...)`
conversion, `v[0]` indexing and member assignment. Its small box keeps the
default grid at 16×16×16 cells, so the two-step run is quick. Its stable lines
are:

<!-- examples-phases-3d-run-output: docs_snippets.rs checks these lines -->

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

The reaction report has no `backend:` line on the host path. A `--backend gpu`
request below 65,536 cells adds a note saying diffusion stays on the host; at
65,536 cells or more the diffusion step runs on the device, the note says so,
and `--json` reports `backend: gpu (metal)`. The capillary wall exchange,
Michaelis–Menten uptake and conservation ledger stay on the host either way.

The soft-body MPM run:

```sh
cargo run --quiet -p physis-cli -- run examples/soft_block_2d.phys
```

<!-- examples-mpm-run-output: docs_snippets.rs checks these lines -->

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

`SoftBody<Steel>` lowers to 64 material points, releases the block under
gravity, and reports the mass total against its declared value. The path is
not coupled to a fluid solve, and damage stays off because this module declares
no damage model; `--backend gpu` prints a note and keeps the solve on the CPU.

The yielding MPM bar:

```sh
cargo run --quiet -p physis-cli -- run examples/soft_bar_yield_3d.phys
```

<!-- examples-mpm-bar-run-output: docs_snippets.rs checks these lines -->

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

The body properties select the inelastic model: `yield_stress` (with optional
`hardening`) lowers to J2 plasticity, and a `fracture_strength` /
`fracture_energy` pair selects scalar tensile damage. `grip_velocity` moves
the two end layers apart in tension, and `spacing` sets the material-point
lattice (0.02 m here, giving 90 points). The bar stays uncoupled from any fluid
solve; `--backend gpu` prints a note and keeps the solve on the CPU.

The coupled MPM soft block:

```sh
cargo run --quiet -p physis-cli -- run examples/soft_block_fluid_3d.phys
```

<!-- examples-mpm-fluid-run-output: docs_snippets.rs checks these lines -->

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

The `fluid: Water` body property couples the block to a 3D incompressible flow
on the same grid; the fluid material supplies `rho` and `mu`, and the body
volume sets the effective sphere radius used by the Schiller–Naumann drag
closure. Gravity drives the settling and the run reports the terminal velocity
against the Stokes and Schiller–Naumann references. `--backend gpu` prints a
note and keeps the coupled solve on the CPU.

The `elapsed` line is wall-clock time and the pressure CG iteration counts depend
on the solver's convergence, so both are excluded from this list; the run as a
whole is pinned in the quickstart. The full thermal report, with the grid notes,
the CG counts and every advisory note, is in the
[quickstart](../docs/quickstart.md#4-run-the-hot-sphere-example).

The 3D capillary program, `SoftVolume3D` tissue with a surrogate solve clause,
checks but does not lower:

<!-- examples-3d-capillary-run-output: docs_snippets.rs checks this error line -->

```text
$ cargo run --quiet -p physis-cli -- run examples/capillary_o2.phys
error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)
exit: 2
```

The limits behind this split — body motion released only by a declared body
`gravity`, 3D conduction without momentum on the default grid (an explicit
`--grid` runs the coupled 3D solve), the GPU running the 2D and 3D conduction
thermal steps (and, at ≥ 65,536 cells, the coupled 2D momentum prediction,
Brinkman penalization, pressure projection and the reaction diffusion step,
and at ≥ 32,768 cells the coupled 3D projection and advection–diffusion),
tiled and adaptive execution for the 2D and 3D conduction paths (`--tiles` and
`--amr` reject coupled and reaction modules), the CPU-only spatial 3D reaction
solver, and the limits of the MPM path (one
`SoftBody<Material>` box, optional fluid coupling via `fluid: <material>`
on an elastic, plastic, damaging or plastic-damage body, J2 plasticity,
scalar damage or the combined plastic-damage model selected by body
properties, and grips on one axis) — are listed in
[Runtime limits](../docs/language-reference.md#not-yet-implemented).

## Embedding example

[`embed/check.c`](embed/check.c) links `libphysis_ffi` and checks a module in
memory without going through the CLI. The build and expected output are in
[`embed/README.md`](embed/README.md).
