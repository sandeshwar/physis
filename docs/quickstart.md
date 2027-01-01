# Physis quickstart

This is the shortest path from a checkout to a checked module and a running
thermal simulation. It takes about five minutes on a machine with a Rust
toolchain.

## Walkthrough

This tour exercises the current CLI on the hot-sphere module. Run every command
from the repository root; the sections below link to the reference pages for
the full flag list and report fields.

Build the release binary:

```sh
cargo build --release -p physis-cli
```

The first build ends with (timing depends on your machine and cache):

```text
    Finished `release` profile [optimized] target(s) in 42.46s
```

To see how Physis builds a solver from equations, inspect and run a
one-cell oscillator. It reaches a quarter period with displacement near
zero and speed near −1 m/s.

```sh
./target/release/physis compile examples/equations/oscillator.phys
./target/release/physis run examples/equations/oscillator.phys --json
```

The [equation compiler guide](equations.md) extends this workflow to
diffusion, transport and nonlinear sources on 2D and 3D grids.

For the hot-sphere model, start with a type check. A successful `check`
prints one summary line and exits `0`.

```text
$ ./target/release/physis check examples/hot_sphere_2d.phys
ok: 12 items
```

`fmt` prints the canonically formatted module to stdout without changing the
file. Pipe or redirect it to save the result; the first lines are:

```text
$ ./target/release/physis fmt examples/hot_sphere_2d.phys | head -n 3
domain Tank : Volume2D<m> [box: (0..2, 0..2), adaptive: 2<mm>..5<cm>]

material Water {
```

To check a file without changing it, pass `--check`: `physis fmt --check <file>` prints nothing and
exits `0` when the file is byte-identical to its formatted form, exits `1`
when formatting would change it, and reports syntax errors like `physis check`.

Print a shell completion script with `physis completions <bash|zsh|fish>`. The
script goes to stdout and covers every subcommand and flag, including
`--backend`. For example, for zsh:

```sh
./target/release/physis completions zsh > _physis
```

Source the script from your shell configuration, or install the one for bash
under `~/.local/share/bash-completion/completions/physis` and the one for fish
under `~/.config/fish/completions/physis.fish`.

Run the simulation with the default `--backend auto`:

```sh
./target/release/physis run examples/hot_sphere_2d.phys
```

On this Metal machine `auto` selects the GPU. The stdout report starts:

```text
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
```

and ends with:

```text
mass drift: 0.0 (relative 0.0)
energy drift: 1.9073486328125e-6 (relative 3.8889967949484136e-16)
sphere mean temperature: 598.9964179614581 K
water mean temperature: 293.1517366517497 K
```

Advisory `note:` lines go to stderr and `elapsed:` varies per run. Without a
GPU adapter, `auto` chooses `backend: cpu` and the CPU energy drift is `0.0`;
the pinned CPU reference and a reading guide are in
[the hot-sphere section](#4-run-the-hot-sphere-example).

To require the device, ask for it explicitly:

```sh
./target/release/physis run examples/hot_sphere_2d.phys --backend gpu
```

It reports `backend: gpu (metal)` and exits `3` when no adapter exists. At this
80×80 grid the pressure projection stays on the host:

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
backend: gpu (metal)
```

Add `--png PATH` to the run to write the final temperature field as an
annotated PNG figure (inferno colour scale, physical-aspect plot, axes, title
and colourbar):

```sh
./target/release/physis run examples/hot_sphere_2d.phys --png hot_sphere_2d.png
```

The run writes the file and reports its size on stderr:

```text
export: hot_sphere_2d.png (1367868 bytes)
```

The plot keeps the grid's physical aspect ratio (`dx * nx` by `dy * ny`) and
letterboxes transparently when the canvas has a different aspect; values are
shown on the shared 256-entry inferno scale. `--png-size WxH` sets the outer
canvas size (the default is a 512-pixel plot plus legend margins); canvases
too small for labels fall back to a plain aspect-fitted heatmap. `--field
NAME` selects the scalar, and 3D runs reject `--png`.

`--vti PATH` writes the final scalar field as a VTK XML image, and `--pvd DIR`
writes a step-indexed `.vti` series; see
[ADR 0012](adr/0012-field-export.md) for the export formats.

For scripts, add `--json`. It prints one pretty-printed JSON object on stdout
that mirrors the text report plus `operator_split`, `grid` and `notes` (the
notes are still written to stderr as well). Shortening the run with `--steps`
keeps this first look small:

```text
$ ./target/release/physis run examples/hot_sphere_2d.phys --json --steps 1 --backend cpu | head -n 5
{
  "backend": "cpu",
  "steps": 1,
  "simulated_seconds": 0.0994335153889575,
  "max_courant": 0.000637649798085499,
```

Drop `--steps` to run the full 51-step horizon.

## 1. Install the pinned toolchain

The workspace pins Rust 1.95.0 with `rustfmt` and `clippy` in
`rust-toolchain.toml`. If you do not have `rustup`, install it from
<https://rustup.rs>, then check the toolchain that the checkout selects:

```text
$ rustc --version
rustc 1.95.0 (59807616e 2026-04-14)
$ cargo --version
cargo 1.95.0 (f2d3ce0bd 2026-03-21)
```

`rustup` downloads the pinned toolchain the first time a `cargo` command runs in
the checkout.

## 2. Build the CLI

```sh
cargo build -p physis-cli
```

The binary is `./target/debug/physis`. The rest of this page invokes it
directly; replace that path with an installed `physis` if you have one.

## 3. Check every reference example

<!-- quickstart-check-output: docs_snippets.rs compares the ok lines -->

```text
$ ./target/debug/physis check examples/hot_sphere_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/tissue_oxygen_2d.phys
ok: 9 items
$ ./target/debug/physis check examples/capillary_o2.phys
ok: 9 items
$ ./target/debug/physis check examples/hot_sphere_3d.phys
ok: 12 items
$ ./target/debug/physis check examples/conduction_2d.phys
ok: 10 items
$ ./target/debug/physis check examples/soft_block_2d.phys
ok: 4 items
$ ./target/debug/physis check examples/tissue_oxygen_3d.phys
ok: 9 items
$ ./target/debug/physis check examples/soft_bar_yield_3d.phys
ok: 4 items
$ ./target/debug/physis check examples/soft_block_fluid_3d.phys
ok: 5 items
$ ./target/debug/physis check examples/thermal_phases_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/thermal_phases_3d.phys
ok: 12 items
```

`ok` means the parser accepted the file and the semantic checker found no
errors. It checked names, units, dimensions, topological forms, frames,
`conserves` claims, reaction stoichiometry, and the `couple` and `solve`
interfaces. It does not mean the module can be simulated: `capillary_o2.phys`
checks clean but is a 3D `SoftVolume3D` module outside the current `physis run`
subset.

A semantic mistake instead prints one line per diagnostic and exits `1`:

```text
$ ./target/debug/physis check broken.phys
broken.phys:2:5: error: Broken: equation `1<m> == 1<s>` is dimensionally unbalanced
```

## 4. Run the hot-sphere example

```sh
./target/debug/physis run examples/hot_sphere_2d.phys --backend cpu
```

`--backend` accepts `auto` (the default), `cpu`, or `gpu` (which fails with
exit code 3 when no adapter exists). The hot-sphere module declares a momentum
law, so `physis run` lowers it to the coupled flow path. With an adapter
present, `auto` and `gpu` run the thermal step of that coupled solve on the
device: the report says `backend: gpu (metal)` and agrees with the CPU
reference to round-off. The coupled run also puts the momentum prediction, Brinkman penalization and
pressure projection on the device once the grid reaches 65,536 cells
(256×256); below that it keeps them on the host and prints a note, because the
device momentum path is dispatch-bound and 1.8× slower at 80×80. Measured end
to end in release
(`--steps 2`, best of three), the GPU backend is 6.2× faster than the CPU at
256² (0.124 s against 0.766 s) and 59× faster at 512² (0.193 s against 11.4 s);
against the mixed path (device thermal step, host prediction and projection)
the device path is 7.9× faster at 256² (0.978 s) and 59× faster at 512²
(11.4 s). The 3D coupled path puts its momentum prediction, Brinkman
penalization, pressure projection and coupled thermal advection–diffusion on
the device at 32,768 cells or more and keeps them on the host below with a
note. The
same GPU thermal step also runs for a conduction-only module (one with thermal
laws and no momentum law) and for the 3D conduction path. The reaction path
puts its diffusion step on the device at 65,536 cells or more.

The report below pins the CPU reference solver so it is reproducible on every
machine.

The advisory `note:` lines go to stderr and the report goes to stdout. Together
they look like this on this machine:

<!-- quickstart-run-output: docs_snippets.rs compares these deterministic lines -->

```text
note: body `Sphere`: no gravity, velocity or angular velocity is declared, so the body is held at its initial position and the interface traction does not move it
note: couple `FluidSolid`: temperature continuity is realised by the piecewise material properties; the interface traction is integrated from the Brinkman penalization force and torque, though the body is held because neither gravity nor a velocity is declared
note: constitutive `rho` in material `Water`: evaluated at T_ref = 293.15 K to 9.98e2 kg/m³ with slope -2.0958e-1 (kg/m³)/K in `T`; matches the Boussinesq buoyancy the coupled flow integrates from rho0 = 9.98e2 kg/m³, beta = 2.1e-4 1/K and T_ref = 293.15 K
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
elapsed: 8.860675417 s
```

The `elapsed` line is wall-clock time for parse, check, lowering and stepping,
so it changes between runs and machines. The snippet test ignores that one line
and compares everything else.

With an adapter present, `./target/debug/physis run
examples/hot_sphere_2d.phys --backend gpu` prints the same notes and a report
whose stable GPU lines are:

<!-- quickstart-gpu-run-output: docs_snippets.rs compares these lines and skips without an adapter -->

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

### How to read the report

- `grid` and `max CFL` describe the uniform 80×80 grid chosen from the
  domain's `adaptive` range and the `local_cfl(max_courant: 0.5)` setting. The
  coupled flow path resolves the body with four cells across its diameter; the
  thermal path uses eight.
- `operator split` states the order the coupled step applies: momentum
  prediction, Brinkman penalization, pressure projection, then the energy
  advection–diffusion with the projected velocity.
- The coupled momentum and energy equations advect with a TVD-limited
  second-order upwind reconstruction (a `minmod` slope limiter). On smooth
  monotone fields it is second order; across the immersed-body temperature jump
  the limiter collapses the face value to the upstream cell, so the advected
  temperature stays inside the known range and cannot drive a spurious buoyant
  force. The 2D coupled manufactured solution measures velocity order 1.907 and
  temperature order 1.972, and the 3D thermal manufactured solution 1.911.
- `steps` and `simulated seconds` show how far the horizon (`solve … for 5.0<s>`)
  was advanced. The step is clamped by the advection/diffusion limits, by the
  thermal limit and by the largest buoyant acceleration, so it stays stable
  while the plume spins up.
- `max velocity` and `mean upward velocity above sphere` are the peak face
  speed over the run and the mean cell-centred upward velocity in the column
  above the body. The column is two body radii each side of the axis, so its
  mean also averages the return flow that closes the circulation; it rises
  here, but it understates the plume.
- `peak upward velocity above sphere` is the fastest cell-centred upward
  sample in that column and how far it sits off the body's axis, in body radii.
  It is the number that describes the plume itself: it rises faster than the
  column mean and its core sits over the body.
- `return flow at the column edge` is the mean upward velocity over the outer
  band of the column (`|x - x_c| >= 1.5R`) at the peak's height. A rising core
  must be fed from somewhere, so this is negative.
- `pressure CG iterations per step` reports the conjugate-gradient work of
  the projection: the host solve is warm-started and preconditioned by an
  incomplete Cholesky factorisation; the device solve (from 256×256) is a
  V-cycle-preconditioned double-single CG with Jacobi smoothing, so its
  iteration count is higher and grows with the grid.
- `max |div v| after projection` is the largest discrete divergence over the
  fluid cells right after the projection (the immersed body is not fluid).
- `max slip speed on body` is the residual slip on a face touching the body
  after Brinkman penalization.
- `mass drift` is `0.0` by construction: the flow transports no mass through
  the closed tank, and the report says so in its final note.
- `energy drift` is the finite-volume ledger's conservation residual and the
  relative residual against the initial energy. Both are `0.0` for the CPU run
  below; the GPU run's double-single census leaves `1.9073486328125e-6 J`
  (`3.8889967949484136e-16` relative). The ledger uses compensated summation
  so a nonzero drift reflects the discrete fluxes rather than accumulation
  noise.
- `sphere mean temperature` and `water mean temperature` are the volume means of
  the two phases at the end of the horizon.
- Every `note:` line names something the run accepted but did not integrate
  (rigid-body motion, a stress-derived interface traction, refinement,
  sleep/wake, the accelerator target, the unused pressure field, and the
  structural mass argument), or states a solver choice. The momentum, buoyancy, no-slip and
  operator-split notes are there to state what *is* integrated, because those
  were notes-only in earlier revisions; the projection note states whether the
  coupled run used the device path (momentum prediction and projection move
  together) or kept the host solves (the 80×80 grid is below the 65,536-cell
  threshold). Notes are advisory and do not change the exit status.

For machine-readable output, add `--json`. To stop early, add `--steps 1`; the
report then shows `steps: 1` and a shorter simulated time. To override the grid
chosen from the `adaptive` range, add `--grid 48`; the report then shows
`grid: 48 x 48 cells`.

An unsupported declaration or a bad run setting exits `2` with an `error:` line
naming the declaration; a checker error exits `1` before any stepping starts.

The solver's quantitative validation lives in the crate test suites rather than
the CLI: `cargo test -p physis-discir` covers the 2D and 3D channel Poiseuille
flows (inflow/outflow boundaries with a homogeneous Dirichlet pressure outlet in
2D and 3D), the parabolic-inlet cylinder at Re = 100 and 200 (the 12- and 24-cell/D
refinements run with `--ignored` in release), de Vahl Davis and finite-amplitude
Rayleigh–Bénard convection, 3D Taylor–Green and Poisson convergence, the 3D
square duct, temporal order and conjugate convection;
`cargo test -p physis-mpm --test resample3d` covers 3D resampling and
`cargo test -p physis-reaction --test spatial3d_threshold` the threshold sweep.
[`docs/claims-audit.md`](claims-audit.md) lists every value with its
reproduction command.

### Run the reaction example

```sh
./target/debug/physis run examples/tissue_oxygen_2d.phys --backend cpu
```

This is the second runnable example. `physis run` takes its reaction path:
Michaelis–Menten oxygen consumption on a 31×31 tissue grid, with the capillary
wall coupled through its declared finite permeability (p = 0.005 m/s) to the
vessel concentration (0.01 mol/m³). The report shows 171 steps over 20.0
simulated seconds after the steady-state warm-up and an O₂ conservation residual
that is zero to about `2.8e-16` relative. The reaction report has no `backend:`
line, and the run above is the CPU reference. The notes say that the wall is
integrated as `J = p (c_blood - c_wall)` per boundary face, that diffusion and
reaction are operator-split, and that a reservoir keeps glucose at 1 mol/m³
when its concentration field is omitted. The report tracks CO₂ and H₂O
production and includes reservoir supply in the element balance. An explicit
glucose field gives a finite inventory. Once exhausted, it stops the reaction,
including during warm-up.

`--grid N` applies to this path too, so `--grid 256` runs a 256×256 tissue grid.
With buffered glucose the diffusion step moves to the device at 65,536 cells
or more. Smaller grids and finite co-reactant fields use the CPU with a note. At 31×31 (961 cells) `--backend gpu`
prints:

<!-- quickstart-reaction-gpu-note: docs_snippets.rs checks this line -->

```text
note: the reaction run keeps diffusion on the host because 961 cells is below the 65536 cell threshold where the device solve wins
```

On the device route above the threshold, the diffusion step, capillary wall
exchange, Michaelis–Menten uptake and conservation accumulators all run on the
device and the field is read back only at census.

### Run the 3D example

```sh
./target/debug/physis run examples/hot_sphere_3d.phys --backend cpu
```

The same hot-steel sphere in a `Volume3D` box takes the 3D conduction path: an
80×80×80 grid, 2 steps over 5.0 simulated seconds, ending at
598.3089873403553 K in the sphere and 293.15009736380546 K in the water, with
zero mass and energy drift. The 3D path resolves the body with four cells
across its diameter and integrates heat conduction only — momentum, buoyancy
and advection are notes, and the body stays at its initial position, exactly as
in the 2D conduction path.

With `--backend gpu` the 3D conduction thermal step runs on the Metal device:
the report says `backend: gpu (metal)`, agrees with the CPU sphere mean to
`3.8e-16` relative, and keeps the relative energy drift at `3.9e-16`. At 96³
the GPU run takes 0.089 s against 0.301 s for the CPU (release, 3.4×). A 3D
*coupled flow* run uses the device momentum prediction, Brinkman penalization,
pressure projection and coupled advection–diffusion at 32,768 cells or more and
stays on the host below, with a note.

Its stable CPU lines are:

<!-- quickstart-3d-run-output: docs_snippets.rs compares these lines -->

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

The GPU run's stable lines:

<!-- quickstart-3d-gpu-run-output: docs_snippets.rs compares these lines and skips without an adapter -->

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

The remaining 3D example, `capillary_o2.phys`, checks clean but `physis run`
exits `2`: its `SoftVolume3D` tissue domain is outside the lowering subset.
(`surrogate` solve clauses are accepted now and fall back to the FVM
reference when the problem leaves the learned operator's diffusion or periodic
advection regime; the [surrogate reference](reference/surrogate.md) lists the
exact conditions and report fields.)

### Run the 3D coupled flow with an explicit grid

```sh
./target/debug/physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu
```

The default 80×80×80 grid is above the coupled solver's 64,000-cell budget, so
the module takes the conduction-only path. An explicit `--grid` selects the
coupled 3D solve; at `--grid 32` (32,768 cells, the device threshold) the run
takes 32 steps and reaches 599.5167872880277 K in the sphere and
293.15005434316697 K in the water with zero drift. The body is held because it
declares no `gravity`, `vel` or `omega`; a body that declares any of them, or a
constant couple `traction`, translates and rotates through the grid. A uniform
3D traction integrates over the sphere as `traction × 4πR²` N and is reported
in both the text and JSON output. Its stable lines are:

<!-- quickstart-3d-coupled-run-output: docs_snippets.rs compares these lines -->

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

With `--backend gpu` the same 32³ run puts the momentum prediction, Brinkman
penalization, pressure projection and the advection–diffusion thermal step on
the Metal device, advecting against the projected staggered velocity:

<!-- quickstart-3d-coupled-gpu-run-output: docs_snippets.rs compares these lines and skips without an adapter -->

```text
note: the 3D coupled pressure projection runs on the device (32768 cells, at or above the 32768 cell threshold); the 3D momentum prediction and Brinkman penalization run on the device; the 3D thermal advection-diffusion step runs on the device with the projected staggered velocity
grid: 32 x 32 x 32 cells (0.0625 m per cell)
backend: gpu (metal)
steps: 32
simulated seconds: 5.0
energy drift: 3.814697265625e-6 (relative 3.895032077081651e-16)
sphere mean temperature: 599.5167872880274 K
water mean temperature: 293.1500543431671 K
```

Below 32,768 cells the 3D coupled run stays on the host and prints a note.
The CPU pressure solve is a geometric multigrid-preconditioned CG: at 64³ the
coarse hierarchy cuts the iteration count from 563 to 16 (ADR 0006).

### Run the 3D tissue example

```sh
./target/debug/physis run examples/tissue_oxygen_3d.phys --backend cpu
```

`examples/tissue_oxygen_3d.phys` is the 3D tissue reference example. A
`Volume3D` reaction module lowers to the spatial 3D compartment SSA solver;
`--spatial` (or `--spatial-exact`) selects the path explicitly and rejects a
2D reaction module with exit code `2`. At 65,536 cells or more, `--backend gpu`
puts the exact hybrid engine's continuum diffusion step on the device and
keeps the reactions, wall exchange and stochastic SSA on the host, naming the
split in a note; a smaller grid stays on the host with a note. Its stable lines
are:

<!-- quickstart-3d-tissue-run-output: docs_snippets.rs compares these lines -->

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

The integer ledger closes exactly, and the measured diffusion length is 2.60%
from the analytic `√(D·Km/Vmax)` length.

`--spatial-tau` runs the same 3D tissue grid with every cell stochastic and
tau-leaped instead of the default exact hybrid that switches the large
populations to the continuum limit. The integer ledger still closes exactly,
the wall now has both inflow and outflow because the stochastic wall channel
samples both directions, and the extra sampling noise costs some accuracy:

<!-- quickstart-3d-tissue-tau-run-output: docs_snippets.rs compares these lines -->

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

`--spatial-tau` is accepted only by the 3D spatial reaction solver and rejects
a 2D reaction module with exit code `2`.

### Run the adaptive conduction example

```sh
./target/debug/physis run examples/conduction_2d.phys --amr
```

`--amr` steps a 2D or 3D conduction path on an adaptive brick decomposition;
`--amr-max-level N` sets the split limit. Its stable lines are:

<!-- quickstart-amr-run-output: docs_snippets.rs checks these lines -->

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

Check the energy drift against the boundary heat balance. The temperature
integral can change as heat moves between steel and water because they have
different heat capacities. Adding `--backend gpu` steps the adaptive conduction
grid on the device. The host decides which bricks to split or merge. A 2D
run with nonzero advection uses the CPU to account for heat crossing the
boundary. Coupled and reaction models reject `--amr` with exit code `2`.

### Run the language-feature conduction example

```sh
./target/debug/physis run examples/thermal_phases_2d.phys --backend cpu
```

`thermal_phases_2d.phys` is the hot-steel disk reduced to 2D conduction, written
with the newer declaration surface: user-defined functions, material `phase`
blocks and phase references such as `m.Solid.rho`, an interpolated phase title,
explicit `[frame: eulerian]` / `[frame: lagrangian]` fields, a `eulerian(...)`
frame conversion, `v[0]` vector indexing, `%` modulo and member assignment. It
lowers to the same 128×128 conduction path as `conduction_2d.phys`. Its stable
lines are:

<!-- quickstart-phases-run-output: docs_snippets.rs checks these lines -->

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

### Run the 3D language-feature conduction example

```sh
./target/debug/physis run examples/thermal_phases_3d.phys --backend cpu
```

`thermal_phases_3d.phys` carries the same declaration surface into a `Volume3D`
box with a `Sphere3D` body: user-defined functions, material `phase` blocks and
phase references, an interpolated phase title, explicit
`[frame: eulerian]` / `[frame: lagrangian]` fields, a `eulerian(...)` frame
conversion, `v[0]` vector indexing, `%` modulo and member assignment. The small
box keeps the default grid at 16×16×16 cells. Its stable lines are:

<!-- quickstart-phases-3d-run-output: docs_snippets.rs checks these lines -->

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

### Run the tiled conduction example

```sh
./target/debug/physis run examples/conduction_2d.phys --tiles 4 4
```

`examples/conduction_2d.phys` is the fifth reference example: the hot-steel
disk reduced to 2D conduction only. It runs on the dense 128×128 path in 3
steps with zero energy drift, and `--tiles 4 4` runs the same horizon on the
brick decomposition. The stable tiled report lines are:

<!-- quickstart-tiled-run-output: docs_snippets.rs checks these lines -->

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

The tiled path reports its own `backend: cpu (tiled)` and has no `max CFL`,
temperature or `operator split` lines. Its honest speed story is in the
`tiling:` line: at this size the brick decomposition is measured about 1.5×
slower than the dense grid, and the win is adaptivity and skipped work, not raw
speed.

With `--backend gpu`, the 2D `--tiles 4 4` run instead steps the brick
decomposition on the device through `DsTiledTransportSolver`: the halo gather
and two-level cell buckets run on the GPU, every brick advances together, and
brick-level sleeping stays on the CPU tiled path. A 3D `--tiles BX BY BZ` run
with `--backend gpu` takes the same device path through
`DsTiledTransportSolver3D`, running the dense 3D transport kernels over the
packed cubic bricks with a device-side halo gather. The 2D run's stable report
lines are:

<!-- quickstart-tiled-gpu-run-output: docs_snippets.rs checks these lines -->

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

`--tiles BX BY [BZ]` is wired for the 2D and 3D conduction lowerings. Coupled
and reaction modules exit `2` and print one `error:` line naming the lowering
that was refused; `--tiles` also requires two brick counts in 2D (three in 3D)
and a decomposition that divides the grid evenly. A 2D or 3D `--amr` run with
`--backend gpu` executes its adaptive bricks on the device and reports
`backend: gpu (metal) (amr)`. The
exact rejection lines are pinned in the
[architecture page](architecture.md#the-tiled-conduction-run).

### Run the upscaled conduction comparison

```sh
./target/debug/physis run examples/conduction_2d.phys --upscale 8
```

On the 2D and 3D conduction paths, `--upscale K` groups the conductivity field
into K×K blocks (K×K×K cubes in 3D), solves the steady coarse problem with the
periodic effective tensors from `physis-scale`, checks each tensor against its
arithmetic/harmonic bounds, and compares the coarse field with the dense fine
reference. Coarse cells whose macro gradient exceeds `--zoom-threshold`
(default 1.0) are zoomed on the true `k(x)` and reported separately. The report
uses `backend: cpu (upscale)`; `--json` emits the same figures. Other lowerings
reject the flag with exit code `2`.

Add `--zoom-runtime` to run the unsteady zoom runtime on the same 2D or 3D
conduction path instead. `--upscale K` sets the fine-to-coarse ratio, coarse
cells above `--zoom-threshold` spawn patches that evolve with the coarse step
and retire when their internal gradient flattens, and `--steps N` (default 10)
sets the number of coarse steps over the module horizon:

```sh
./target/debug/physis run examples/conduction_2d.phys --upscale 8 --zoom-runtime --steps 4
```

The report (`backend: cpu (upscale runtime)`) gives the coupling rounds, steps,
created and retired patches, and both the zoomed and coarse-only L2 errors
against the dense fine reference. Other lowerings reject `--zoom-runtime` with
exit code `2`.

### Run the soft-body example

```sh
./target/debug/physis run examples/soft_block_2d.phys
```

A `SoftBody<Material>` declaration selects the MPM path. The example lowers the
steel block to 64 material points on an 8×8×4 background grid and releases it
under gravity; the report names `backend: cpu (mpm)` and reports the centre of
mass and its velocity. Its stable lines are:

<!-- quickstart-mpm-run-output: docs_snippets.rs checks these lines -->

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

The MPM path is not coupled to a fluid solve unless the body declares a
`fluid: <material>` property, and damage stays off because this module declares
no damage model. `--backend gpu` prints a note that there is no GPU path for
MPM and keeps the solve on the CPU.

### Run the yielding soft-body example

```sh
./target/debug/physis run examples/soft_bar_yield_3d.phys
```

`examples/soft_bar_yield_3d.phys` lowers a `SoftBody<Steel>` bar with
`yield_stress: 1000<Pa>` and `hardening: 50<Pa>` to J2 plasticity and pulls its
end layers apart with `grip_velocity: 0.02<m/s>`. Its stable lines are:

<!-- quickstart-mpm-bar-run-output: docs_snippets.rs checks these lines -->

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

The same body properties select the other inelastic model:
`fracture_strength` with `fracture_energy` enables scalar tensile damage,
`yield_stress` with `hardening` enables J2 plasticity, and declaring both
selects the combined plastic-damage model, where scalar damage softens the J2
yield surface and degrades the stress, and the report splits plastic and
damage dissipation. `spacing` sets the
material-point lattice, and the run stays on the CPU with no fluid coupling.

### Run the coupled soft-body example

```sh
./target/debug/physis run examples/soft_block_fluid_3d.phys
```

`examples/soft_block_fluid_3d.phys` adds `fluid: Water` to a `SoftBody<Rubber>`
block in a `Volume3D` tank. The referenced material supplies the fluid density
and dynamic viscosity, and the body's volume sets the effective sphere radius
for the Stokes / Schiller–Naumann drag closure. The block settles under gravity
and exchanges momentum with a 3D incompressible flow on the same grid. Its
stable lines are:

<!-- quickstart-mpm-fluid-run-output: docs_snippets.rs checks these lines -->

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

`fluid:` names a material with `rho` (or `rho0`) and `mu` (or `viscosity`).
The coupled path is 3D and runs on the CPU with `backend: cpu (mpm)`; omitting
`fluid` keeps the MPM solve uncoupled.

## 5. Write a minimal module that checks clean

Save this as `minimal.phys`:

```phys
domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1cm..1cm]

material Water {
    rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 300.0<K>

law Heat(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
}
```

```text
$ ./target/debug/physis check minimal.phys
ok: 4 items
```

The four items are the domain, material, field and law. The law passes because
both sides are `W/m³`: the left side is density × heat capacity × a temperature
rate, and the right side is the divergence of a heat flux. `conserves energy`
passes because the equation contains both a conserved-density time derivative
and the matching energy divergence.

To reformat a module without checking it, use `physis fmt minimal.phys`;
`physis fmt --check minimal.phys` exits `0` only when it is already formatted.

## Next steps

- [Language reference](language-reference.md) for the complete syntax and the
  precise remaining limits.
- [JSON report reference](reference/json.md) for every field of
  `physis run --json` by solver kind.
- [Surrogate reference](reference/surrogate.md) for the learned regimes, what
  the report prints, and the FVM fallback.
- [Examples](../examples/README.md) for the sixteen reference programs and the C
  embedding example.
- [Architecture](architecture.md) for the crate map, the available solver paths,
  the 3D parity map and what is not wired yet.
- [ADR 0006](adr/0006-gpu-compute-model.md) for the Metal backend and its
  measured throughput; `physis run --backend gpu` uses it for the 2D thermal
  step.
