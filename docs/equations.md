# Compiling equations into a solver

Physis can assemble a solver from scalar and vector evolution laws on a 2D or
3D Cartesian grid. A static region can select an irregular set of cells. Field names, material names and the number of equations come
from the source file. A model can combine local ODEs, diffusion, advection and
nonlinear coupling. You can inspect its discrete operators before running it.

From the repository root, with the `physis` binary on your path, try

```sh
physis compile examples/equations/exchange_2d.phys --grid 32
physis run examples/equations/exchange_2d.phys --grid 32 --field b --vti mix.vti --json
physis run examples/equations/heat_3d.phys --backend cpu
physis run examples/equations/oscillator.phys
```

For a development build, replace `physis` with `cargo run -p physis-cli --`.
`check` verifies the language and physics. `compile` also checks whether the
model can run, resolves names and units, then prints the normalized plan
without advancing time. For a specialized model it identifies the selected
solver. `run` performs the same checks and advances the solution.

## A first model

Save this as `plate.phys` and run `physis run plate.phys --grid 16 --json`.

```phys
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field temp : Scalar<K> @Cell over Plate = 290<K> + 2<K> * cos(3.141592653589793 * x[0] / 1<m>)

law Heating() over Plate {
    d/dt(temp) == div(0.01<m²/s> * grad(temp)) + 2<K/s>
}

solve Warm for 3<s> {
    timestep: local_cfl(max_courant: 0.5)
    max_dt: 10<ms>
}
```

The left side of the plate starts warmer than the right. Diffusion reduces
the difference while uniform heating raises the mean by 6 K. The insulated
boundary keeps heat inside, so `fields.temp.mean_si` should be 296 to
roundoff. The exact final temperature is
`296 + 2 exp(-0.03 π²) cos(π x)` in kelvin for x in metres. Double the grid
resolution to check convergence of the spatial profile.

## Writing laws

Use one `Volume2D` or `Volume3D` box, initialized Eulerian fields, one or more
laws covering the whole domain, and one `solve` block with a positive duration.
The compiler accepts both `∂u/∂t` and `d/dt(u)`. Terms may appear on either
side of `==`. Each evolving field needs one independent first-order equation. A vector equation advances all
components together. The compiler lowers it to one scalar update per axis.
For example, [thermal drift](../examples/equations/thermal_drift_2d.phys)
uses temperature to accelerate a velocity field. The updated velocity
carries the temperature distribution. Inspect its vertical component with
`physis run examples/equations/thermal_drift_2d.phys --field 'drift[1]' --json`.
[Gyroscopic motion](../examples/equations/gyro_3d.phys) uses a cross product
to turn a velocity in 3D. Its final velocity should approach (0, −1, 0) m/s.

| Expression | Numerical meaning |
| --- | --- |
| `d/dt(u) == f(u, v, t)` | Pointwise source, evaluated for all cells at each stage |
| `d/dt(u) == div(D * grad(u))` | Diffusion with harmonic averaging of the cell coefficients at faces |
| `c * ∂u/∂t == ∇ · (k * ∇u)` | Heat capacity divides the cell update after the flux divergence |
| `d/dt(u) + div(velocity * u) == s` | Conservative first-order upwind transport with source `s` |
| `z == f(u, t)` | Definition, substituted wherever `z` is read and available as an output |
| `∂u/∂t + velocity · ∇u == s` | Advective form, which preserves a constant field even for a divergent velocity |

Use units that balance both sides. A field such as `c` outside the divergence
can vary across cells. Moving it inside changes the physics. Only constant
multipliers may move through a time derivative. Write `c * d/dt(u)` explicitly
for a local capacity. A derivative of a general product would also need a
chain rule term.

- Initialize each `Scalar<unit> @Cell`. A scalar without a time derivative
  keeps its initial profile. Initialize a `Vector<m/s> @Edge` with
  a tuple of two or three components. An evolving vector occupies one
  cell-centred array per component. A prescribed velocity can also supply
  face values for transport.
- `x[0]`, `x[1]` and, in 3D, `x[2]` are positions in metres. Initial profiles
  are sampled at cell centres. `t` is simulation time in seconds. Initial
  scalar profiles cannot reference other fields.
- A bare numeric field initializer inherits the declared unit. Explicit
  quantities such as `5<cm>` are converted to SI. Use dimensionless arguments
  for trigonometric, logarithmic and exponential functions.
- Use arithmetic, integer powers, `abs`, `min`, `max`, `sin`, `cos`, `exp`,
  `ln`, `log` and `sqrt` in scalar expressions. Local `let` bindings, material
  properties and nonrecursive functions with positional arguments expand
  before the compiler identifies the spatial operators.
- `boundary: no_flux` is the default. It closes exterior faces for both
  diffusion and transport. `boundary: periodic` wraps every axis.

### Irregular domains

Use a prescribed scalar field to select cells inside a boundary. For example,
this disk has radius 0.4 m and centre (0.5 m, 0.5 m).

```phys
domain Disk : Volume2D<m> [box: (0..1, 0..1), region: inside]
field inside : Scalar<m²> @Cell over Disk = 0.16<m²> - (x[0] - 0.5<m>)^2 - (x[1] - 0.5<m>)^2
field temp : Scalar<K> @Cell over Disk = 300<K>
law Heat() over Disk { d/dt(temp) == div(0.02<m²/s> * grad(temp)) + 2<K/s> }
solve Warm for 0.1<s> { max_dt: 10<ms> }
```

The compiler includes a cell when the region field is **positive at its
centre**. A value of zero excludes the cell. Use `min` for intersection
and `max` for union. The field must have a time-independent initializer
and no evolution equation. A grid with no selected cells fails compilation.
A region spanning the full box uses the regular unmasked path.

Diffusion and advection cannot cross a face next to an excluded cell, even
across a periodic seam. The outer box still follows its declared boundary.
A curved wall becomes a staircase of whole cells. Refine the grid to check
geometry error and resolve thin features. The compiler does not reconstruct
fractional cell volumes or track a moving boundary.

Run [the heated shell](../examples/equations/gpu_shell.phys) with
`physis run examples/equations/gpu_shell.phys --grid 13 --json`. At this
resolution 766 cells are active and the mean reaches 300.2 K. Masked reports
give `active_cells`, and summaries count only active cells. The full arrays
used by the observer and VTI exports use zero outside the material. Export
the region field itself to identify the shape. In Rust, use
`program.with_active_mask(flags)?` to replace the region with one Boolean
per grid cell, x varying fastest. `active_mask()` returns `None` for a full box.

### Importing a 3D solid

Pass `--region-mesh` to `compile` or `run` to use an OBJ or STL mesh with
a compiled 3D equation model. Try this non-convex cross made from seven
0.4 m cubes.

```sh
physis compile examples/equations/mesh_heat.phys --grid 16 \
    --region-mesh examples/simulation/cross.obj
physis run examples/equations/mesh_heat.phys --grid 16 \
    --region-mesh examples/simulation/cross.obj --json --vti cross.vti
```

The [model](../examples/equations/mesh_heat.phys) specifies the surrounding
box in metres. At this resolution the [solid](../examples/simulation/cross.obj)
occupies 448 of the 4,096 cells, matching its 0.448 m³ volume exactly. The
mean temperature rises from 300 K to 300.2 K. Add `--backend gpu` to run
the same problem on a compatible device.

Mesh coordinates are in metres in the model's coordinate system. The
compiler samples the solid once and includes cell centres on the surface.
It clips the solid to the box and any declared `region`. Use a closed,
consistently wound surface without self-intersections. The importer
checks topology but cannot detect all intersections. Nested shells use
even-odd filling. An open mesh or empty intersection fails before any
output files are opened. Refine the grid to check the volume and to
resolve narrow gaps and thin walls.

### Shared rates of change

[Shared capacity](../examples/equations/coupled_rates.phys) starts two
temperatures at 300 K. The first equation says twice the rate of change
of A plus the rate of B is 5 K/s. The second says the rate of A plus
three times the rate of B is also 5 K/s. The unique rates are 2 K/s and
1 K/s. Run `physis run examples/equations/coupled_rates.phys` to check
the final temperatures of 302 K and 301 K.

The compiler isolates rates once by eliminating the constant mass matrix
of each connected set of equations after conversion to SI. Terms on the
right can still contain nonlinear sources or spatial operators. Each
connected block must be square and numerically invertible and contain
at most 32 scalar components. Write separate derivatives for each field.
A single-field equation can still have a spatially varying capacity.

## Discretization and stability

`--grid N` sets N cells along each active axis. Otherwise the coarsest
spacing in an optional `adaptive` range sets an upper bound on uniform cell
width. The defaults are 64 × 64 and 16 × 16 × 16. The compiler limits a
program to 256 scalar fields and 16,777,216 scalar values in total.

Each interior face contributes one shared flux to the two adjacent cells.
By default all equations use the same stage state in a two-stage, second-order explicit
Runge–Kutta update (SSP-RK2). Equation order therefore does not determine
which updated values other equations read. When evolving fields feed back on
each other, or an algebraic law is solved in the loop, the update takes a third
stage (SSP-RK3). Such a system can oscillate without damping, as in
`d/dt(u) == w`, `d/dt(w) == div(k * grad(u))`. Two stages amplify that at any
step size, while three stages damp it slightly. The report names the method.

For a traveling wave, add `diffusion_scheme: limited_fourth_order` to the
`solve` block. In Rust the equivalent is
`program.with_diffusion_scheme(physis_equations::DiffusionScheme::LimitedFourthOrder)`.
This corrects each diffusive face flux using the two adjacent differences.
The correction is fourth order in space where the limiter is inactive. At
steep fronts the limiter keeps flux downhill and bounds the face coefficient
by 4/3 of the original value. The stability check uses this larger bound.
Time integration stays the same.

The option applies when a field diffuses into itself and both its scale and
diffusivity are constants after compilation. Variable coefficients, variable
capacities and cross-diffusion retain the two-point flux. Existing programs
default to `diffusion_scheme: second_order`.

The default `local_cfl(max_courant: 0.5)` estimates a stable step using
transport rates and local sensitivities of the coupled terms. The solver
checks the predictor too and can retry a shorter step. The Courant target
must be greater than zero and at most one. Add `max_dt: 5<ms>` to limit
temporal error. With no explicit ceiling, evolving sources and time-dependent
terms also limit the step to one hundredth of the duration.

Alternatively use `timestep: fixed(dt: 1<ms>)` alone. The solver rejects a
fixed step above its estimated stability limit. Both modes shorten the last
step to reach the requested time. `--steps N` can end a run early.

The estimate is a safeguard. It cannot guarantee accuracy or stability for
arbitrary nonlinear systems. Repeat a calculation with smaller steps and
finer grids, particularly for stiff reactions or rapidly changing forcing.
Variable matrices of coupled time derivatives, spatially coupled algebraic
constraints and implicit advection remain outside this compiler's scope.
Pointwise algebraic laws are inside it: explicit forms are eliminated by
substitution and nonlinear pointwise laws are solved in-loop by per-cell
Newton iteration (see [numerics](numerics.md#dae-and-tensor-classification-in-the-phys-equation-compiler)). Models with
bodies, populations, reaction networks or interfaces use the existing
specialized paths. Tensor-classified models are reachable through the
CLI: isotropic and thermoelastic (frozen-temperature) elasticity programs
run via `physis run` to completion, while a non-dispatchable `TensorLaw`
program exits 2 with the runtime's explicit not-executed error instead of
any lowering panic (see [numerics](numerics.md#dae-and-tensor-classification-in-the-phys-equation-compiler) and
`crates/physis-cli/tests/classification_cli.rs`).

### Choosing a time integrator

Set `integrator` in the `solve` block. The default `explicit` method is
at least second order in time. Choose `imex` to follow the explicit stage for
sources, transport and cross-diffusion with a backward Euler solve along
each axis for each field's own diffusion. This uses linear work per cell,
also for periodic boundaries. The split is first order in time. Coefficients
can vary in space. Reactions and transport can still require short steps.
The limited fourth-order spatial scheme requires explicit integration.

With `auto` the solver selects once at initialization, using the initial
diffusion rates, Courant target and requested step (or duration / 100).
It retains explicit stepping for limited fourth order. Selection targets
stability and does not estimate the solution error. Reduce `max_dt` until
the values of interest settle.

For stiff local reactions, use `integrator: newton`. The CPU advances
advection and cross-diffusion explicitly, applies the same line solves as
IMEX to self-diffusion, then solves all local sources together in each
active cell. Given the spatial result `w`, it solves
`u = w + dt * source(u, t + dt)` by damped Newton iterations. The compiler's
expression derivatives provide the Jacobian. Field order has no effect on
which state the source reads. This split has first-order time accuracy.
The reported Courant estimate covers the explicit terms.

Run [conversion inside a ring](../examples/equations/annulus.phys) with
`physis run examples/equations/annulus.phys --grid 28 --json`. The initial
integral of A is 296/784 and the final integrals of A and B should add
up to that value to roundoff. The conversion rate is proportional to A
squared. Halve `max_dt` to assess the time error in each species.

Each local solve reuses its workspace, differentiates only field dependencies
and uses dense elimination with row scaling and partial pivoting. Cost grows
cubically with the number of source equations in the worst case. The solver
accepts residuals up to `1e-14 + 1e-12 * max(abs(w), abs(u))` per component
in SI. It tries up to 32 corrections and halves a correction when the trial
fails to reduce the residual or leaves the expression domain. A failed solve
reports the cell and time before publishing the step. Reduce `max_dt` or the
fixed step when convergence fails or multiple nonlinear roots are possible.
All implicit integrators require second-order spatial diffusion.

#### Coupled reaction and diffusion

Choose `integrator: global_newton` to solve reactions and diffusion together
on a 2D or 3D Cartesian grid. After any explicit advection produces
a state `w`, the CPU solves

```text
u = w + dt * (source(u, t + dt) + diffusion(u, t + dt))
```

This backward Euler equation covers each evolving field in each active
cell. The new values determine self-diffusion, cross-diffusion, local scale
factors and harmonic face conductivities together. Closed and masked faces
have zero flux. Periodic faces connect only active cells. The Courant check
covers advection. The method is first order in time. It does not establish
that a chosen cross-diffusion law is physically stable.

Try [two reacting species with changing conductivity](../examples/equations/global_newton.phys).

```sh
physis run examples/equations/global_newton.phys --grid 20 --json
```

The combined integral stays at 1 to roundoff in this example. After 20 steps
the individual integrals are approximately 0.60802 and 0.39198. Repeat with
half the timestep to assess accuracy. The two species can change even when
their total stays fixed.

Damped Newton iterations use the same per-component residual tolerance
and 32-correction cap as the local solver. The analytic sparse Jacobian
includes derivatives of the face coefficients. At a face where both
conductivities vanish, the solver uses a zero conductivity derivative.
Each correction uses row and column scaling and restarted GMRES with
up to 20 basis vectors and 50 cycles. The inner solve checks a relative
residual of `1e-8` on the scaled system. The final acceptance check uses
the full physical residual. Memory for the linear solve grows with active
unknowns and their stencil connections. Each Newton correction can require
many sparse matrix products. For stiff, ill-conditioned systems, reduce the
timestep if the linear solve stalls or a damped correction fails. A failed
step returns an error before publishing any trial values.

Try [two exchanging fields](../examples/equations/stiff_exchange.phys).
Run `python3 scripts/benchmark-equations.py` after building the release CLI.
The script compares medians over five runs and reports errors in both
means and maxima against the continuous solution. Its optional `--baseline`
takes the path of an older CLI. The explicit case uses the default method.

### Exchanging heat between two modules

```sh
physis run examples/simulation/layers.phys --csv layers.csv
```

For different cell sizes, offsets or partially overlapping domains, see
[overlap.phys](../examples/simulation/overlap.phys) and the
[grid exchange guide](grid-exchange.md). The solver computes the volume
shared by each pair of cells and conserves the heat exchanged.

[Layers](../examples/simulation/layers.phys) names two equation files relative
to its own path. Each evolves `temp` in temperature units on the same grid.
Each retains its own internal steps. The exchange uses two exact half-steps
around the independent solves. Heat lost by one side goes to the other.
Set both capacities in J/(m³ K) and the conductance per volume in W/(m³ K).
Increase `frames` to refine the coupling interval and `--grid` to refine both
grids. The duration must fit inside both solve intervals. File contents and
grid compatibility are checked when running.

At one second the example's difference in mean temperatures should be
30 exp(−1.5) K, or about 6.694 K. The capacity-weighted mean remains
300 K throughout. Positive reported transfer goes from left to right.
For Rust hosts, [Evolution and HeatExchange](../crates/physis-equations/src/coupling.rs)
support importing SI field arrays at an absolute time, advancing to a
target time and linking two named temperature fields.

## Results and embedding

The JSON report includes grid spacing in metres, elapsed and simulated time,
step count and a `fields` object keyed by scalar field name. Each entry lists
the declared unit, whether it evolves, its operators, and the SI minimum,
mean, maximum and initial and final integrals. Integrals use cell area in
2D and cell volume in 3D. For variable capacity, the conserved energy is the
integral of capacity times temperature. Compute this separately from the
reported temperature integral.

`--field NAME` selects a scalar for `--vti`, a 2D `--png` annotated figure or a
`--pvd` time series.
It defaults to the first evolved field. All scalar summaries remain in the
report. C and Python hosts receive the same CPU report through
`physis_run_file` and `physis.run_file`.

In Rust, call `physis_syntax::parse`, then `physis_equations::compile`.
The resulting [program](../crates/physis-equations/src/lib.rs) can be
inspected and run repeatedly. `physis_equations::run` supplies a callback
with the step number, time and field slices after every accepted step.
Scalar fields follow declaration order, with the x coordinate varying fastest
within each array.

## Worked checks

- [Periodic exchange](../examples/equations/exchange_2d.phys) transports and
  diffuses two species while they exchange mass. Their integrals sum to 1.
  At 0.5 s the exact mean of `a` is `(1 + exp(-1)) / 2`, about 0.68394.
- [Heating a block](../examples/equations/heat_3d.phys) tests a spatially
  varying capacity and a closed 3D boundary. The capacity-weighted integral
  stays constant as the profile flattens.
- [Scroll wave](../examples/equations/scroll_wave_3d.phys) uses limited
  diffusion of the activator and a local recovery law. Run
  `physis run examples/equations/scroll_wave_3d.phys --grid 64 --backend cpu`
  for the 14.4 s demonstration. Use `--steps 2` for a quick check.
- [Harmonic oscillator](../examples/equations/oscillator.phys) uses a single
  cell and two coupled ODEs. At a quarter period the displacement approaches
  zero and the speed approaches −1 m/s.

## Running uniform diffusion on a GPU

```sh
physis compile examples/equations/gpu_heat.phys --grid 64
physis run examples/equations/gpu_heat.phys --grid 64 --backend gpu --json
physis run examples/equations/gpu_mixture.phys --backend gpu --field 'drift[1]' --vti drift.vti
```

The [example](../examples/equations/gpu_heat.phys) starts at a mean
temperature of 300 K. Uniform heating at 2 K/s for 0.1 s raises the mean to
300.2 K while diffusion smooths the temperature differences. Repeat with
`--backend cpu` to compare the results.

The [mixture](../examples/equations/gpu_mixture.phys) has two temperatures
that exchange heat and a decaying velocity vector. All four components
advance together in every stage. At 0.25 s the exact temperature means
are 300 ± 20 exp(−0.5) K and the y velocity is 2 exp(−0.125) m/s.

The compiler lists GPU eligibility for scalar and vector evolution systems
on a common 2D or 3D grid with periodic or zero-flux walls. Use explicit
integration with the default second-order spatial scheme. At least one
component must have a self-diffusion term. Each component can have its own
constant diffusion rate, constant forcing, and a linear combination of
evolving components with constant multipliers. Nonlinear sources, advection,
spatially varying coefficients and cross-diffusion require the CPU.
Requesting `--backend gpu`
fails if the program is unsupported or no usable adapter is available.
Compiled equations otherwise use the CPU by default.

For [masked diffusion](../examples/equations/gpu_shell.phys), add
`--backend gpu`. The GPU stores one byte of face connectivity per grid cell
shared by all components. The map is uploaded once and reused across
batches. The device's stability check uses the full box as a safe upper
bound, so a sparse mask can result in smaller steps than the CPU chooses.
Choose a common fixed step within that bound to compare solutions at the
same intermediate times. Both Newton methods and IMEX remain CPU-only.

The CPU evaluates the initial conditions and determines a common step from
diffusion rates and reaction sensitivities. The GPU packs all components
into two resident arrays. Each step takes two dispatches regardless of the
component count. It advances up to 128 steps per batch and returns data at
requested output frames and the end. Larger grids and longer
runs help amortize setup and transfer costs. Each cell uses a pair of
single-precision values for extra precision, so small differences from CPU
double precision are expected. The GPU path supports up to 16,777,216
scalar values across all fields, subject to adapter limits. Use the CPU for extreme dynamic ranges.
