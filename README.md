# Physis

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings, and
solver strategy in math-aligned syntax. The long-term goal is a compiler that
checks dimensions, topological form, frame, and conservation before generating
numerical code; the blueprint in
[the specification](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
describes that target.

The [scientific roadmap](docs/scientific-roadmap.md) describes how Physis
will support reproducible, coupled simulations across physical scales.
Use the [capability matrix](docs/capability-matrix.md) to find working
models, reference tests and limitations. The [scientific validation guide](docs/scientific-validation.md)
explains what evidence a prediction needs for a particular use.

Physis compiles coupled scalar and vector equations into finite-volume solvers
on 2D and 3D boxes. The CPU solver supports explicit and implicit diffusion.
The compiler can separate [mixed rates of change](examples/equations/coupled_rates.phys).
Uniform diffusion with [linear reactions](examples/equations/gpu_mixture.phys)
can run on a GPU. Write your own laws for diffusion, advection, local kinetics
or a combination of these. The [equation compiler guide](docs/equations.md)
walks through a model with an analytic solution.

```sh
cargo run -p physis-cli -- compile examples/equations/exchange_2d.phys --grid 32
cargo run -p physis-cli -- run examples/equations/exchange_2d.phys --grid 32 --json
```

Try the [coastal environment and orbital replay](docs/environment.md).
A single run samples weather, flight, earthquake response, trees, colliding
boulders and marine life. The setup accepts local terrain elevations and
recorded ground acceleration. The [global Newton solver](docs/equations.md)
advances nonlinear reaction and diffusion together. For a boundary-fitted
solid, the [tetrahedral heat solver](docs/solid.md) accepts Gmsh volumes
and star-shaped OBJ or STL surfaces.

```sh
cargo run --release -p physis-cli -- environment --seconds 16 --profile-run
cargo run --release -p physis-cli -- solid examples/equations/mesh_heat.phys examples/simulation/wedge.msh --refine 2
```

Run the [simulation experiments](docs/simulations.md) with
`physis simulate` or save the settings in a standalone `.phys` file.
Collide rotating concave OBJ or STL solids, [fracture a bar](docs/fracture.md) or
[shatter a vase](docs/fracture.md#shattering-a-vase),
splash water into a pool,
follow reacting gas, rain or snow, calculate electric heating,
propagate sound or trace light through glass. Try the
[3D editor and coupled examples](docs/simulations.md#edit-and-replay-collisions).

```sh
cargo run --release -p physis-cli -- run examples/simulation/collide.phys --csv impacts.csv
cargo run --release -p physis-cli -- run examples/simulation/rotors.phys
cargo run --release -p physis-cli -- run examples/simulation/cloud.phys
cargo run --release -p physis-cli -- run examples/simulation/reaction.phys
cargo run --release -p physis-cli -- run examples/simulation/wave.phys --backend gpu
cargo run --release -p physis-cli -- simulate optics --mesh examples/simulation/prism.obj
```

For a cinematic presentation of four scenes in one offline WebGL2 page, build
the [cinematic viewer](docs/simulations.md#cinematic-3d-viewer):

```sh
python3 examples/simulation/cinematic.py --binary target/debug/physis \
    --output /tmp/physis-cinematic.html
```

Specialized solvers also handle flow, spatial reactions, material-point
mechanics and stochastic populations. The
hot-sphere modules (2D and 3D) have a momentum law, so they can run the coupled
incompressible-flow and thermal path; a module without one takes the
conduction-only thermal path, in 2D or in 3D. The 2D and 3D conduction paths
can step on a brick decomposition with `--tiles BX BY [BZ]` (two counts in 2D,
three in 3D), or with adaptive brick refinement (`--amr`, `--amr-max-level`);
the coupled and reaction lowerings reject both flags. With `--backend gpu`, a
2D or 3D `--tiles` run steps its bricks on the device through
`DsTiledTransportSolver` / `DsTiledTransportSolver3D`, and a 2D or 3D `--amr`
run steps its refined bricks on the device through `DsAmrTransport2D` /
`DsAmrTransport3D` while the split and merge decisions stay on the host. Adaptive 2D runs with a
nonzero advection velocity use the CPU and print a note. A compatible
wgpu adapter runs the thermal step with `--backend gpu` in both
2D paths, on the 3D conduction path and, at 32,768 cells or more, in the 3D
coupled path. A 2D coupled run also puts the momentum prediction, Brinkman
penalization and pressure projection on the device
when the grid has at least 65,536 cells (256×256). Below that threshold they
stay on the host and the run prints a note. The 3D coupled path
puts the momentum prediction, Brinkman penalization, pressure projection and
coupled thermal advection–diffusion on the device at 32,768 cells or more (32³)
and stays on the host below with a note. A
reaction–diffusion run puts its diffusion step, capillary wall exchange,
Michaelis–Menten uptake and conservation accumulators on the device at 65,536
cells or more and keeps them on the host below with a note; the field is read
back only at census. A finite co-reactant field keeps this run on the
CPU so every reaction can be limited by the remaining inventory.
The 3D tissue module instead runs on the spatial 3D compartment solver (SSA);
its continuum diffusion step reaches the device at 65,536 cells or more, while
the reactions, wall exchange and stochastic SSA stay on the host. Only the 3D
`SoftVolume3D` example (`capillary_o2.phys`) checks without being lowered.

## Solver and experiment guides

| Task | Entry point |
| --- | --- |
| Restrict fields to an irregular region or OBJ/STL solid, or solve stiff nonlinear sources | [Equation compiler](docs/equations.md) |
| Compare collisions and sliding guides, inspect solver work | [Contact constraints](docs/contact-solver.md) |
| Load a bridge and measure yielding, fatigue and fracture | [Truss finite elements](docs/truss.md) |
| Model a moving shoreline or compressible gas with viscous stresses | [Flooding and gas flow](docs/fluids.md) |
| Divide a diffusion grid among threads or worker processes | [Parallel diffusion](docs/parallel.md) |
| Edit and replay a 3D scene | [Collision studio](docs/studio.md) |
| Measure runtime, memory and accuracy against independent references | [Profiling and benchmarks](docs/performance.md) |

Build `cargo build --release --locked -p physis-cli` and run
`python3 examples/simulation/gallery.py --engineering --output engineering.html`
to create a standalone replay of the bridge, dam break and pressure wave.

## Status

- `physis check` accepts all sixteen reference examples, including
  `examples/hot_sphere_2d.phys` (`ok: 12 items`),
  `examples/tissue_oxygen_2d.phys` (`ok: 9 items`),
  `examples/capillary_o2.phys` (`ok: 9 items`),
  `examples/hot_sphere_3d.phys` (`ok: 12 items`),
  `examples/conduction_2d.phys` (`ok: 10 items`),
  `examples/soft_block_2d.phys` (`ok: 4 items`),
  `examples/tissue_oxygen_3d.phys` (`ok: 9 items`),
  `examples/soft_bar_yield_3d.phys` (`ok: 4 items`),
  `examples/soft_block_fluid_3d.phys` (`ok: 5 items`),
  `examples/thermal_phases_2d.phys` (`ok: 12 items`),
  `examples/thermal_phases_3d.phys` (`ok: 12 items`),
  `examples/population_growth.phys` (`ok: 4 items`) and the four
  [equation models](examples/equations). It checks names, units,
  dimensions, topological forms, frames, `conserves` claims, stoichiometry, and
  the `couple`/`solve` interfaces.
- `physis run examples/hot_sphere_2d.phys --backend cpu` advances the coupled
  flow and thermal solve: an 80×80 grid over 5.0 simulated seconds in 51
  local-CFL steps. Momentum is integrated with Boussinesq buoyancy, Brinkman
  no-slip on the body and a pressure projection, and the energy equation is
  advected by the projected velocity. The run reports zero relative energy and
  mass drift and ends at 598.9964179614548 K in the sphere and
  293.15173665174956 K in the water, with the plume reaching
  0.0007924005598230721 m/s above the body. `--backend gpu` runs the same
  coupled solve with the thermal step on the Metal device: `backend: gpu
  (metal)`, energy drift `1.9073486328125e-6 J` (relative
  `3.8889967949484136e-16`), sphere `598.9964179614581 K`, water
  `293.1517366517497 K`, and a plume peak of `0.000792400559819552 m/s`. The
  80×80 grid is below the 65,536-cell threshold, so momentum prediction and the
  pressure projection stay on the host and the run says so in a note; at that
  size the device momentum path is dispatch-bound and 1.8× slower. From 256×256 the
  momentum prediction and projection run on the device: measured end to end in release (`--steps 2`,
  best of three), the GPU backend is 6.2× faster than the CPU at 256² (0.124 s
  against 0.766 s) and 59× faster at 512² (0.193 s against 11.4 s). Against the
  mixed path (device thermal step, host prediction and projection) the device path is
  7.9× faster at 256² (0.978 s) and 59× faster at 512² (11.4 s). The GPU report's stable lines
  are pinned below.

<!-- readme-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
max CFL: 0.015790723687694776
peak upward velocity above sphere: 0.000792400559819552 m/s (0.75 R off the axis)
mass drift: 0.0 (relative 0.0)
energy drift: 1.9073486328125e-6 (relative 3.8889967949484136e-16)
sphere mean temperature: 598.9964179614581 K
water mean temperature: 293.1517366517497 K
```

- `physis run examples/tissue_oxygen_2d.phys --backend cpu` runs the
  reaction–diffusion path on the CPU: a 31×31 grid, 171 steps over 20.0
  simulated seconds after 3942 steady-state warm-up steps, with
  `1.4942020171648122e-9 mol` of O₂ supplied through the capillary wall and
  `1.4942019373283121e-9 mol` consumed by respiration. At 961 cells
  `--backend gpu` keeps the reaction step on the host and says so in a note;
  from 65,536 cells the diffusion, wall exchange, Michaelis–Menten uptake and
  ledger all run on the device and the field is read back only at census. A finite co-reactant field keeps this run on the
CPU so every reaction can be limited by the remaining inventory. At
  256², selected with `--grid 256`, the device run takes 8.8 s against the CPU
  reference (≈111× in a run where the CPU shared the machine; the clean 655 s
  baseline gives ≈74×) and agrees with it to `2.6e-8` relative in consumed O₂
  and `1.6e-8` in mean tissue O₂.
- `physis run examples/tissue_oxygen_3d.phys --backend cpu` runs the 3D
  reaction–diffusion path on the spatial 3D compartment solver: a 16×8×8 grid
  in 605 steps over 5.0 simulated seconds after 4079 steady-state warm-up
  steps. The integer oxygen ledger closes exactly: 32,705,054,912 molecules
  before, 19,931,239,680 supplied through the capillary wall, 19,931,116,416
  consumed by respiration and 32,705,178,176 after (outflow zero). The
  diffusion length is `1.2926306828486194e-4 m` against the analytic
  `1.2598815766974242e-4 m` (2.60% error). `--spatial` selects the same solver
  explicitly; it rejects a 2D reaction module with exit code `2`. At 65,536
  cells or more, `--backend gpu` runs the exact hybrid engine's continuum
  diffusion step on the device and keeps the reactions, wall exchange and
  stochastic SSA on the host, reporting that split in a note; below the
  threshold it stays on the CPU with a note. `--spatial-tau` instead keeps every cell stochastic and advances it
  with tau-leaping (the default exact hybrid switches the large populations to
  the continuum limit): the integer ledger still closes exactly (32,623,103,845
  before, 48,864,679,926 in, 28,980,243,113 out, 19,889,825,550 consumed,
  32,617,715,108 after) and the diffusion-length error is 2.65%.
  `--spatial-exact` names the default exact hybrid explicitly.
- `physis run examples/hot_sphere_3d.phys --backend cpu` runs the 3D conduction
  path: an 80×80×80 grid in 2 steps over 5.0 simulated seconds, ending at
  598.3089873403553 K in the sphere and 293.15009736380546 K in the water with
  zero drift. Momentum, buoyancy and advection are not integrated on this
  80×80×80 conduction run, and the body stays at its initial position. With
  `--backend gpu` the 3D thermal step runs on the Metal device: `backend: gpu
  (metal)`, energy drift `3.814697265625e-6` (relative
  `3.8952375049298194e-16`), sphere `598.3089873403551 K` and water
  `293.15009736380557 K`, agreeing with the CPU sphere mean to `3.8e-16`
  relative. At 96³ the GPU run takes 0.089 s against 0.301 s for the CPU
  (release, 3.4×); at 48³ (110,592 cells) the 3D step is still dispatch-bound
  and 1.8× slower on the device (0.038 s against 0.021 s). An explicit `--grid` on the 3D module runs the coupled 3D flow
  instead; at `--grid 32` (32,768 cells, the device threshold) it takes 32
  steps to 599.5167872880277 K sphere and 293.15005434316697 K water with
  zero drift on the CPU. `--backend gpu` runs the device momentum prediction,
  Brinkman penalization, pressure projection and coupled thermal
  advection–diffusion at that size, agreeing with the CPU, while below 32,768
  cells all of them stay on the host with a note. A gravity-declared
  3D body translates and rotates through the grid; a body without `gravity` is
  held.
  The GPU report's stable lines are pinned below.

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
sphere mean temperature: 598.3089873403551 K
water mean temperature: 293.15009736380557 K
```
- `physis run examples/conduction_2d.phys --tiles 4 4` runs the 2D conduction
  path on a 4×4 brick decomposition: a 128×128 grid in 3 steps, 16 bricks of
  32×32 cells, 30 skipped brick-steps, and zero energy drift. The report states
  the honest speed story: tiling is measured about 1.5× slower at 4,000 cells
  and the win is adaptivity and skipped work, not raw speed. With `--backend
  gpu`, the same 2D `--tiles 4 4` run steps the brick layout on the device
  through `DsTiledTransportSolver` (a device-side halo gather with two-level
  cell buckets and every brick advancing together; brick-level sleeping stays
  on the CPU tiled path). `--tiles BX BY BZ --backend gpu` steps the 3D
  conduction brick layout on the device through `DsTiledTransportSolver3D`,
  and `--amr --backend gpu` steps both the 2D and 3D refined bricks on the
  device through `DsAmrTransport2D` / `DsAmrTransport3D`. `--tiles`
  rejects coupled and reaction runs with exit code `2` and a message naming the
  lowering it refused.
- `physis run examples/conduction_2d.phys --amr` runs the same 128×128 grid on
  the adaptive brick path: 3 steps, 268 bricks (16×16 base, up to level 1), 4
  splits, 1024 fine cells, zero register residual and a relative energy drift
  of `0.0`. `--amr-max-level N` raises the split limit.
  Adaptive bricks are a resolvability demonstration, not a speedup; `--amr`
  rejects the coupled and reaction lowerings with exit code `2`. With
  `--backend gpu`, the 2D and 3D `--amr` paths step their bricks on the device
  (`backend: gpu (metal) (amr)`) while the split and merge decisions stay on
  the host, matching the CPU adaptive run.
- `physis run examples/conduction_2d.phys --upscale 8` runs the steady 2D
  conduction comparison through `physis-scale`, and `--upscale` runs the same
  comparison with K×K×K cubes on a cubic 3D conduction module: the effective
  tensors are checked against their arithmetic/harmonic bounds, coarse cells
  above `--zoom-threshold` are zoomed, and the report
  (`backend: cpu (upscale)`) compares both fields with the dense fine
  reference. Adding `--zoom-runtime` runs the unsteady zoom runtime instead
  (`backend: cpu (upscale runtime)`), reporting the coupling rounds, steps,
  created and retired patches, and the zoomed and coarse-only L2 errors against
  the fine reference. Other lowerings reject the flags with exit code `2`.
- `physis run examples/thermal_phases_2d.phys --backend cpu` lowers the
  language-feature conduction module to the same 128×128 conduction path: 3
  steps over 5.0 simulated seconds with zero relative mass and energy drift,
  ending at 598.1600054702662 K in the sphere and 293.15539664715544 K in the
  water. The module exercises user-defined functions (including `%`), material
  `phase` blocks and `m.Solid.rho`-style phase references, an interpolated
  phase title, explicit field frames, a `eulerian(...)` conversion, `v[0]`
  indexing and member assignment. Its stable lines are:

<!-- readme-phases-run-output: docs_snippets.rs checks these lines -->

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
- `physis run examples/thermal_phases_3d.phys --backend cpu` lowers the 3D
  language-feature conduction module on a 16×16×16 grid: 2 steps over 5.0
  simulated seconds with zero relative mass and energy drift, ending at
  598.3089873403553 K in the sphere and 293.1622655395616 K in the water. It
  carries the same newer declaration surface into a `Volume3D` box and
  `Sphere3D` body. Its stable lines are:

<!-- readme-phases-3d-run-output: docs_snippets.rs checks these lines -->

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
- `physis run examples/soft_block_2d.phys` lowers the `SoftBody<Steel>`
  declaration to 64 material points on an 8×8×4 MPM grid and releases the
  block under gravity: `backend: cpu (mpm)`, 1172 steps over 0.005 simulated
  seconds, the centre of mass falling from 0.25 m to 0.24987722237812182 m
  with velocity -0.0490595760974307 m/s, and a relative mass drift of
  1.1314374773249987e-15. A `SoftBody<Material>` box declaration selects this
  path automatically. It is not coupled to a fluid solve unless the body
  declares `fluid: <material>`, and damage stays off
  because this module declares no damage model; `--backend gpu` prints a note
  and stays on the CPU.
- `physis run examples/soft_bar_yield_3d.phys` selects J2 plasticity from
  `yield_stress: 1000<Pa>` and `hardening: 50<Pa>` and pulls the bar's end
  layers apart with `grip_velocity: 0.02<m/s>`: 90 material points on a
  9×9×16 grid, 871 steps over 0.15 simulated seconds, peak mean von Mises
  stress 1000.9836892719228 Pa, mean plastic strain 0.01967378397597389 and
  plastic dissipation 0.014172125934581416 J. A `fracture_strength` /
  `fracture_energy` pair selects scalar tensile damage instead; `spacing` and
  `load_axis` tune the lattice and the loading axis.
- `physis run examples/soft_block_fluid_3d.phys` adds `fluid: Water` to a
  `SoftBody<Rubber>` block in a `Volume3D` tank and couples it two-way to a 3D
  incompressible flow: 64 material points on a 20×20×24 grid, 33 steps over
  0.10055915103630728 simulated seconds, terminal velocity 0.0043237826568003936
  m/s against the Schiller–Naumann reference 0.004320136996007131 m/s (relative
  error 0.08438762003685638%) and a relative mass drift of
  1.6176895428196529e-15. The referenced fluid material supplies `rho` and
  `mu`; the body volume sets the effective sphere radius for the drag closure.
- `capillary_o2.phys` checks but is outside the current run subset: it declares
  a 3D `SoftVolume3D` tissue domain, which `physis run` does not lower. Its
  `surrogate` solve clause is accepted; when a solve falls outside the learned
  operator's regime (as this one would) the run falls back to the FVM reference.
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
- `cargo test --workspace -- --list` lists **3064 tests** at 2027-01-01
  (3005 library/integration plus 59 doctests; two ignored cylinder
  refinements), so 3062 non-ignored tests run. `cargo fmt --all --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` are clean, and
  `cargo run -p xtask -- bench --check` reports every metric inside its band.
  The [reproducibility page](docs/reproducibility.md) records clean-checkout
  runs of these checks.
- `physis-mpm` implements the 3D material point method with neo-Hookean
  elasticity, quadratic B-spline transfer, J2 plasticity, scalar damage with
  fracture energy accounting and the combined plastic-damage model
  ([ADR 0013](docs/adr/0013-material-point-method.md)). A
  `SoftBody<Material>` body declaration lowers to MPM particles and runs from
  `physis run`; declaring `fluid: <material>` on the body couples it two-way to
  a 3D incompressible flow. `physis-surrogate` implements a
  conservation-bounded learned coarse step in 2D and 3D
  ([ADR 0014](docs/adr/0014-learned-surrogates.md)) and runs from a `surrogate`
  solve clause inside its diffusion or periodic-advection regimes. The
  [surrogate reference](docs/reference/surrogate.md) lists the accepted
  conditions, report fields and fallbacks.

See the [quickstart](docs/quickstart.md) for the five-minute path from a
checkout to a checked module and a running simulation.

## What changed most recently

2027-01-01 (building blocks and a third review): [objects](docs/blocks.md) can have hinged
parts, metal bars bend for good, air slows solid pieces, heat passes between objects that
touch, and runs are [compared with published experiments](docs/blocks.md#compared-with-experiments).
The [review](docs/reviews/finite-elements-readers-surrogates-2027-01-01.md) of the finite
elements, file readers and 3D surrogates found 11 faults, which are fixed. Linear elasticity
now rejects `lambda <= -2/3 mu`.

2026-12-29 (accuracy and realism review): the [review](docs/reviews/accuracy-realism-2026-12-29.md)
fixes are integrated. Flow: immersed bodies receive the pressure impulse and
moment in 2D and 3D on both CPU and GPU; the CFL bound accounts for acceleration
and temperature and reports the post-step Courant number; the absolute
divergence gate defaults to `1e-4 s^-1`; 3D momentum advection defaults to
`LimitedSecondOrderUpwind`; SST `ω` production uses `α(ω/k)P_k`; 2D and 3D
momentum ledgers include boundary pressure and net boundary momentum, and the
3D outlet is a homogeneous Dirichlet pressure outlet. Checker: strict `conserves`
rejects unaccounted sources and contradictory signs; reaction conservation
accepts only `atoms`, `mass` and `charge`, requires known formulas under a
claim, evaluates charge expressions as integers, and validates material and
species properties; ATP/ADP/HPO₄²⁻/H⁺ formulas and the `formula` binding replace
the old atomless table (`atoms` is rejected). MPM: the fracture calibration now
accounts for total work (`ε_f = 2G_c/(f_t ℓ_c)`), damage uses a multiaxial
energy-equivalent strain with a tension gate, grip work is reported gross with
the override work labelled as a work surplus rather than dissipation, and the
standard linear solid is objective in the reference frame with Maxwell free
energy and viscous dissipation, two-sided energy closures and a labelled shadow
velocity. Materials: water and air density fits hold over their stated ranges
(maximum 0.084% and 1.19% residuals), physical admissibility and SI unit
canonicalization are enforced, and the validation statistics are renamed
`chi2_per_observation` / `tolerance_coverage` with an explicit
`reduced_chi2(p)`. Contact: opt-in box contact manifolds, rolling and torsional
friction, material pairs, impulse restitution and solver residual/convergence
diagnostics join the existing solver. Visual: an inferno colour lookup table,
annotated aspect-fit PNG figures, a field viewer with axes, colourbar and
slice/field ranges, and data-derived gallery scales replace the old fixed
encodings; a new offline [cinematic WebGL2 viewer](docs/simulations.md#cinematic-3d-viewer)
renders rigid PBR, splash, reacting-gas and weather scenes. Evidence: all slices
carry the `2026-12-29-review` revision (27 independently reviewed), the astro and
reacting-flow bounds are tightened and guarded (DOM01–DOM08), and the
claims/evidence audits are refreshed. Remaining bounded limitations are listed
at the end of the review.

2026-12-25 (language and runtime wave): `physis-syntax` and `physis-physir`
gained material `phase` blocks, `constitutive` equations with per-binding
frames, explicit `[frame: …]` attributes and `eulerian()`/`lagrangian()`
conversions, vector indexing and `%`, pure user-defined expression functions,
string literals with interpolation and raw strings, narrow implicit
multiplication, member and compound assignment, typed `Reaction<A -> B>` rate
laws with `activation_energy`, and population declarations. The checker now
verifies couple geometry and boundary fluxes, rejects conservation claims
balanced only by a source and non-zero boundary terms, checks solve horizons,
guards and `gpu_auto`, and reports per-expression source spans. `physis run`
puts 3D momentum prediction, 3D `--tiles` and 3D `--amr` brick stepping, 3D
spatial continuum diffusion and the 3D periodic surrogate on the device;
`--zoom-runtime` and 3D `--upscale` reach the CLI; a declared couple `traction`
and `vel`/`omega` release a 2D body; and a population lowers to a Gillespie
birth–death run (`examples/population_growth.phys`). `physis-mpm` combines J2
plasticity with scalar damage, couples elastic, plastic, damaging and
plastic-damage bodies to a 3D flow, and exposes resampling. The claims audit
is refreshed to 278 verified rows, and the workspace listed 1777 tests then
(1776 non-ignored); the current dated count is given above.

2026-12-25 (newest validation wave): `physis-discir` gained inflow/outflow flow
boundaries and the pressure outlet became a homogeneous Dirichlet condition in
2D and 3D, which removes the singular
open-domain Poisson problem and keeps the outlet divergence at round-off. The
new channel fixtures match plane Poiseuille to 0.0827% at mid-channel in 2D and
0.4366% in 3D, with 3D inlet/outlet flux matching to 1.55e-14. The cylinder
benchmark now uses the parabolic inlet: at Re = 100 the peak drag is 3.39 on
the 6-cell/D grid, 3.51 at 12 cells/D and 3.26 at 24 cells/D, against the
published 3.22–3.24, and Re = 200 measures a mean Cd of 3.064 at St 0.293. Natural convection now includes de Vahl
Davis (Nu 1.12012 at Ra = 1e3, 2.26813 at Ra = 1e4), finite-amplitude
Rayleigh–Bénard (Nu 2.1393 at Ra = 5000 against Clever & Busse 2.112) and
conjugate convection around a hot disc (Ra_D = 1382). Spatial convergence is
measured at order 1.979 for 3D Taylor–Green and 2.001 for the 3D multigrid
Poisson solve, and the 3D square duct matches its series solution to 0.892%
with a 3.89× refinement ratio. The temporal study shows the coupled split is
first order (velocity 1.10, temperature 1.04–1.08) even though the thermal Heun
sub-step alone is second order (1.95). 3D MPM resampling bounds the particle
axis from 0.0298 m to 0.0250 m with exact mass and zero energy change, and
a threshold sweep over 1/100/1000 spreads the steady-state O2 mean by only
0.06%. The GPU speedups were refreshed after the 2D device momentum predictor
and coarse-grid V-cycle: 6.2× at 256² and 59× at 512² against the CPU
(7.9×/59× against the mixed path), and 3.4× at 96³.

2026-12-25: `examples/soft_block_fluid_3d.phys` adds an MPM–fluid coupling
example: a `fluid: Water` body property couples a settling `SoftBody<Rubber>`
block two-way to the 3D incompressible flow. The coupled advection is now TVD-limited second-order upwind (a
minmod slope limiter) in the 2D momentum and thermal operators, the 3D thermal
operator and the 3D momentum operator (`FlowConfig3D` defaults to
`LimitedSecondOrderUpwind`, matching the 2D coupled path). Across the
immersed-body temperature jump the limiter
collapses to first-order upwind, so the buoyant plume stays inside the
physical temperature range; on smooth fields it is second order, and the
manufactured solutions measure velocity order 1.907 and temperature order 1.972
in 2D (the velocity order was 0.946 with the previous scheme) and 1.911 in 3D.
The validation suite gained a 3D Rayleigh–Bénard critical-Rayleigh bracket
(interpolated 1677.0 against the continuum 1707.762), a 3D lid-driven cavity
against the 2D result and Ghia (mid-plane `|Δu|` 0.0511 at 16³), 3D natural
convection around a hot sphere, and Re = 400 and Re = 1000 cavity benchmarks.
The GPU coupled thermal kernel implements the same minmod limiter and agrees
with the host step to 1.4e-10 after 50 steps. `physis run --spatial-tau` runs
the 3D spatial reaction solver with every cell stochastic and tau-leaping, and
`--spatial-exact` names the default exact hybrid. `physis-mpm` gained a 3D
fluid-coupling validation (a sphere settles at the Schiller–Naumann-corrected
Stokes speed to 0.15% with the momentum ledger closed to 1.8e-12), and six new
benchmark baselines cover the 3D pressure iterations, 2D cavity error, 3D
conjugate error, coupled MMS order, and tau-leap accuracy and speedup.

2026-12-24: the 3D stack reached parity with the 2D one. The 3D coupled CLI
integrates momentum with buoyancy, Brinkman no-slip, body motion for a
gravity-declared body (translation and rotation), a multigrid-preconditioned
pressure projection, and advection–diffusion through the 3D staggered
velocity; above 32,768 cells the momentum prediction, Brinkman penalization,
projection and the coupled advection–diffusion
thermal step move to the Metal device, with a geometric V-cycle cutting the 3D
device projection's iterations about 32× at 64³. A 3D reaction module takes the
spatial 3D compartment SSA solver with permeable walls and tau-leaping, and the
new seventh example `examples/tissue_oxygen_3d.phys` runs on it (and checks with
`--spatial`). The library gained a 3D tiled solver, 3D adaptive refinement
(octree split/merge with reflux), 3D upscaling and zoom, a 3D periodic
surrogate regime, and 3D MPM material validation against the z-bar and J2
checks; `physis run --tiles BX BY [BZ]` and `--amr` (with `--amr-max-level`)
expose 2D and 3D tiled and adaptive brick refinement for the conduction thermal
paths, and a `surrogate` solve clause now runs the learned step when the
problem is inside its regime and falls back to the FVM reference otherwise.
The 3D conduction example on a default 80×80×80 grid is still conduction-only,
because the default grid exceeds the coupled solver's 64,000-cell budget.
Use `--grid 32` to run the coupled example.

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

## Solver scope

The equation compiler advances first-order scalar and vector evolution
systems on a Cartesian grid with periodic or closed boundaries. CPU
integration supports explicit, line-implicit and automatic modes.
Explicit scalar and vector systems with constant self-diffusion and
linear sources can also run on the GPU. Two equation programs on
[overlapping grids](docs/grid-exchange.md) can exchange heat. Physis also supports nine specialized
configurations.

- a coupled 2D incompressible-flow and thermal path with one `Volume2D`
  domain, one circular rigid body, a fluid momentum law, fluid and solid
  thermal laws, and a temperature-continuity interface, split each step into
  momentum prediction, Brinkman penalization, pressure projection and energy
  advection–diffusion;
- a conduction-only 2D thermal path for the same geometry when no momentum law
  is declared; the GPU backend runs this thermal step as well as the coupled
  path's thermal step;
- a coupled 3D incompressible-flow and thermal path on a cell-centred `Grid3D`,
  with Boussinesq buoyancy, Brinkman no-slip, a gravity-released `Sphere3D`
  body (translation and rotation) and the same operator split; an explicit
  `--grid` selects it, and the default 80³ grid stays conduction-only because
  it exceeds the coupled solver's 64,000-cell budget;
- a conduction-only 3D thermal path for one `Volume3D` domain and one
  `Sphere3D` rigid body, with the same thermal laws and couple but no momentum,
  buoyancy or advection;
- a 2D reaction–diffusion path with one `Volume2D` tissue domain, one
  Michaelis–Menten reaction consuming one substrate, a reservoir field, and a
  permeable-wall couple;
- a 3D reaction–diffusion path on the spatial 3D compartment SSA solver with a
  permeable capillary wall, an integer molecule ledger and hybrid
  continuum/stochastic switching; `--spatial` (or `--spatial-exact`) names the
  exact hybrid explicitly and `--spatial-tau` runs every cell stochastically
  with tau-leaping;
- a 3D material-point (MPM) path for one `SoftBody<Material>` with a `Box2D`
  or `Box3D` shape, material density `rho`/`rho0`, optional `E` and `nu`,
  optional `gravity`, `vel`, `spacing` and `fluid` (two-way coupling to an
  incompressible 3D flow with Schiller–Naumann drag), and body-property J2
  plasticity (`yield_stress`, `hardening`), scalar tensile damage
  (`fracture_strength`, `fracture_energy`), their combined plastic-damage
  model, or tension grips (`grip_velocity`);
  the body is filled with particles on a background lattice, with no GPU path;
- an open-channel incompressible momentum path for a module with `inflow`
  or outflow bounds that declares a momentum law;
- a well-mixed stochastic population path for one `population` over a domain,
  lowered to a Gillespie birth–death chain (`examples/population_growth.phys`).

The thermal solver recognizes the energy equations and temperature
continuity condition used in the hot-sphere examples. It rejects unsupported
factors and rearrangements during lowering. Both reaction solvers require
the vessel to cover the tissue's full minimum-x face. The CLI checks the
physical domain bounds after unit conversion.

Rigid bodies without a declared `gravity`, `vel` or `omega` stay fixed; an MPM
soft body moves under its declared `gravity`. The CLI's 2D and 3D momentum operators and the
2D and 3D thermal models advect with a TVD-limited second-order upwind
reconstruction: the minmod limiter falls back to first-order upwind across the
immersed-body temperature jump and is second order on smooth monotone fields,
so the buoyant plume cannot manufacture a new temperature extremum; the library
`FlowConfig3D` default is the same limiter. Immersed bodies in both dimensions
receive the pressure force and moment reconstructed from the projected potential
(the GPU paths reconstruct the same response). The 2D and 3D momentum ledgers
book boundary pressure and net boundary momentum, so open-channel residuals close
at round-off. The absolute divergence gate defaults to `1e-4 s^-1`; the CFL
clamp includes acceleration and temperature bounds and the report records the
post-step Courant number.
`refine`/`sleep`/`target`
are advisory notes;
`refine` is reported as advisory while the explicit `--amr` driver is what
steps the adaptive brick path. The GPU runs the thermal step for the 2D
conduction-only and coupled paths, for the 3D conduction path, and for the 3D
coupled path at 32,768 cells or more; a coupled 2D GPU run also puts momentum
prediction, Brinkman penalization and pressure projection on the device at
65,536 cells or more and keeps them on the host below, saying so in a note. A
2D reaction run puts its diffusion step, capillary wall exchange,
Michaelis–Menten uptake and conservation accumulators on the device at 65,536
cells or more, keeps them on the host below with a note, and reads the field
back only at census. A finite co-reactant field keeps this run on the
CPU so every reaction can be limited by the remaining inventory. The 3D coupled path puts its momentum prediction,
Brinkman penalization,
projection and coupled advection–diffusion thermal step on the device at
32,768 cells or more and keeps them on the host below with a note; the 3D
spatial reaction solver's reactions, wall exchange and stochastic SSA (and
tau-leaping) stay on the CPU with a note, while its continuum diffusion step
runs on the device at 65,536 cells or more; `Config::Mpm` stays on the CPU with
a note.
`--tiles BX BY [BZ]` and `--amr` run the 2D and 3D conduction paths on the
brick decomposition; a 2D or 3D `--tiles` run with `--backend gpu` uses
`DsTiledTransportSolver` / `DsTiledTransportSolver3D` so the brick layout steps
on the device, and a 2D or 3D `--amr` run with `--backend gpu` uses
`DsAmrTransport2D` / `DsAmrTransport3D` so the refined bricks step on the
device.
Coupled and reaction runs are rejected with status `2`
and a message naming the lowering. Open-channel inflow/outflow is a lowered
path for a body-less 2D momentum module whose domain declares `inflow`, and
MPM resampling is selected by an elastic body's `max_stretch` property.
`--upscale K` (with `--zoom-threshold`) runs the steady
2D and 3D conduction comparison through `physis-scale`, and `--zoom-runtime`
runs the unsteady zoom runtime on the same paths; unsteady upscaling outside
them stays library-level.
`SoftVolume3D` domains are rejected with status `2`; a 3D momentum law on a
default grid above the coupled solver's 64,000-cell budget is reported as a
note and the run stays conduction-only. An explicit `--grid` can override
the budget for a released body. The precise list, with the commands used to verify it, is in the
[Runtime limits](docs/language-reference.md#not-yet-implemented) and the
[not-wired table](docs/architecture.md#what-is-not-wired-yet). Semantic
diagnostics carry the offending expression's source span.

## Documentation

- [Quickstart](docs/quickstart.md): toolchain, every example check, the full
  coupled-run report, the reaction, 3D, tau-leaped, tiled, adaptive and
  soft-body runs, and a minimal checking module.
- [Equation compiler](docs/equations.md) covers the supported operators,
  timesteps, boundary conditions and worked numerical checks.
- [Language reference](docs/language-reference.md): declarations, expressions,
  the dimensional type system, enforced topological and frame rules, runtime
  scope, and what is still missing.
- [Grammar](docs/grammar.md): EBNF for the grammar `parser.rs` accepts.
- [JSON report reference](docs/reference/json.md): every field of
  `physis run --json` by solver kind, with units.
- [Surrogate reference](docs/reference/surrogate.md): the learned diffusion,
  advection and Taylor–Green regimes, the report fields, training and the FVM
  fallback.
- [Diagnostics reference](docs/reference/diagnostics.md): every checker
  diagnostic variant, its severity, and the CLI exit codes.
- [Examples](examples/README.md) covers the sixteen reference programs and the C
  embedding example.
- [Architecture](docs/architecture.md): the crate map, the equation compiler and specialized paths,
  the tiled and adaptive modes, the 3D parity map, the conservation story and
  the not-wired table.
- [Evidence registry](docs/evidence-registry.json): machine-readable
  evidence registry (92 entries + 8 constants; 85 capability areas; 27
  entries independently reviewed, 65 provisional owner assessments)
  behind the capability matrix, generated from `docs/evidence/*.json`
  and validated by `scripts/check-evidence.py`; see
  `docs/evidence/README.md`.
- [Validation studies](docs/validation.md): convergence, sensitivity,
  uncertainty and experiment-comparison APIs and the `physis` study
  commands (`verify`/`converge`/`uncertainty`/`validate`/`benchmark`/
  `inspect`, `compile --explain`).
- [Distributed execution](docs/distributed.md): halo exchange, scaling
  metrics, process-pipe and feature-gated MPI transport; multi-GPU
  adapters remain unavailable.
- [Physics domains](docs/domains.md): radiation/EOS, thermoelasticity,
  induction, polarisation, Earth/atmosphere/ocean, flight attitude,
  orbital perturbations, ecology, reduced scenarios, MD, quantum and
  astro reference models.
- [Visualisation and dataset formats](docs/visualization.md): ray
  marching, streamlines, sections, uncertainty overlays; XDMF/Zarr/npy
  export, pure-`std` NetCDF Classic, feature-gated HDF5 writing and PNG/
  video output.
- [Reproducibility](docs/reproducibility.md): the clean-checkout build script,
  the stages it runs and the measured cost of a cold build.
- [Changelog](CHANGELOG.md): what each release contains and the commits behind
  it.

Every ` ```phys ` block in `README.md`, the language reference, grammar,
quickstart, architecture and `examples/**/*.md`, the example programs, and the
documented check/run output are exercised by
`crates/physis-cli/tests/docs_snippets.rs`; guides outside that set (for
example all blocks in `docs/simulations.md`) are only partly covered and can
drift unless another test parses them.

## Crates

Twenty library crates, the `physis-cli` driver and the `xtask` task runner (21 crates in `crates/` plus `xtask` = 22 workspace members):

| Crate | Role |
| --- | --- |
| `physis-core` | Exact rational dimensions, units, and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser, and formatter for `.phys` source |
| `physis-physir` | Dimensional, topological, frame, conservation, stoichiometry and interface checks |
| `physis-equations` | Compile scalar and vector laws, select time integrators and exchange heat between programs |
| `physis-sim` | Geometry, collisions, free-surface liquids, compressible gas, moist air, electrothermal coupling, electric and magnetic fields, acoustics and optics |
| `physis-discir` | CPU finite-volume advection–diffusion (2D and 3D, dense, tiled or adaptive), coupled incompressible flow in 2D and 3D, multigrid-preconditioned 3D pressure, local CFL control and compensated conservation accounting |
| `physis-gpu` | `wgpu`/Metal dense stencil, scalar waves, compiled uniform diffusion, double-single transport, momentum-prediction and pressure-projection steps; supplies the 2D and 3D thermal steps (conduction-only or coupled), the coupled 2D momentum prediction and pressure projection and reaction diffusion step at ≥ 65,536 cells, the 3D coupled momentum prediction, projection and advection–diffusion at ≥ 32,768 cells with a geometric V-cycle and device-resident 3D velocity for `physis run --backend gpu` |
| `physis-space` | Sparse Morton-ordered bricks (2D and 3D), 2–4 bucket local time schedule, sleep/wake, 2D/3D octree refinement, and split/merge with conservative reflux |
| `physis-reaction` | Rate laws, RK4 and stochastic solvers, spatial SSA in 2D and 3D with permeable walls, spatial 3D tau-leaping, 1D reaction–diffusion bridge; supplies the 2D tissue network and the 3D spatial solver for `physis run` |
| `physis-scale` | Cell upscaling (2D/3D), effective-tensor bounds, on-demand zoom and an unsteady zoom runtime (2D/3D); laminate homogenisation bounds and POD by method of snapshots |
| `physis-io` | VTK `.vti` and `.pvd` series plus PNG field export; XDMF-subset, Zarr-like store, `.npy`, pure-`std` NetCDF Classic and feature-gated linked HDF5 exporters, and visualisation primitives (ray marching, streamlines, sections, uncertainty) — see [visualization](docs/visualization.md) |
| `physis-ffi` | C ABI and Python host embedding; CPU-only `check`/`run_file`/`run_source`/`run_source_with_duration` entry points over the shared `physis-runtime` driver that emit the CLI's JSON |
| `physis-mpm` | 3D material point method for large-deformation soft bodies, with scalar damage and fracture energy |
| `physis-surrogate` | Conservation-bounded learned coarse step in 2D and 3D: spectral operator, regime check and per-step audit |
| `physis-runtime` | Shared lowering (`lower`/`constitutive`) and `simulate` driver used by CLI and FFI, simulation session lifecycle and checkpoint/restart (clock, pending events, serializable RNG stream, rollback of rejected steps), Jacobi coupling graph with all-or-nothing rollback, and the in-process domain-extension registry; the `Session` stepper drives eligible CPU equation programs in the CLI run loop, while other run kinds remain direct |
| `physis-mesh` | Mesh types, quality diagnostics and repair, OBJ/STL import, Gmsh 2.2/4.1 ASCII import plus STEP point extraction and brep walker, SDF/CSG marching-tetrahedra meshing, tet/hex refinement, cut-cell volume fractions and Rivara remeshing (see [mesh](docs/mesh.md)) |
| `physis-materials` | Versioned material records with sources, uncertainties and applicable ranges, a 20-record builtin library with a quadratic-T model, sourced strength, toughness, friction and bounce values, format-v1 JSON registry (pre-quadratic files still parse) and assignment provenance validation (see [materials](docs/materials.md)) |
| `physis-blocks` | Physical building blocks (ADR 0017): spheres, boxes, cylinders and tubes of a library material, glued into objects that fall, bounce off each other, slide, tumble, cool, conduct heat through glue and where they touch, are slowed by air, turn on hinges, bend and break, with an energy record and a list of what was left out; from Rust or `.phys` files (see [blocks](docs/blocks.md)) |
| `physis-validation` | Convergence-order fits, finite-difference Jacobians and Morris screening, seeded Monte Carlo/Sobol uncertainty quantification, and experiment comparison — behind the `physis` study commands (see [validation](docs/validation.md)) |
| `physis-distributed` | Domain decomposition with thread halo exchange (bitwise vs serial), scaling-efficiency formulas, and backend adapters (MPI/multi-GPU explicitly unavailable) — see [distributed](docs/distributed.md) |
| `physis-cli` | The `physis` driver (`check`, `compile` incl. `--explain`, `fmt`, `run`, `simulate`, `verify`, `converge`, `uncertainty`, `validate`, `benchmark`, `inspect`, `resume`, `mesh`, `materials`) |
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
clippy). Run those commands locally
(or via `scripts/fresh-build.sh`) before pushing. The release benchmark
baseline check (`cargo run --release -p xtask -- bench --check`) guards the
deterministic CPU metrics; GPU throughput metrics are timing-dependent and
masked/skipped unless measured on the baseline-class hardware (see
`docs/benchmarks.md`, Masked GPU metrics). The evidence-registry freshness
check is likewise a local gate:
`python3 scripts/check-evidence.py --check --check-matrix --check-registry`.
