# Compiling equations into a solver

Physis can assemble a CPU solver from scalar evolution laws on a rectangular
2D or 3D domain. Field names, material names and the number of equations come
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
side of `==`. Each equation must isolate a single first-order time derivative.
Every evolved scalar needs exactly one equation.

| Expression | Numerical meaning |
| --- | --- |
| `d/dt(u) == f(u, v, t)` | Pointwise source, evaluated for all cells at each stage |
| `d/dt(u) == div(D * grad(u))` | Diffusion with harmonic averaging of the cell coefficients at faces |
| `c * ∂u/∂t == ∇ · (k * ∇u)` | Heat capacity divides the cell update after the flux divergence |
| `d/dt(u) + div(velocity * u) == s` | Conservative first-order upwind transport with source `s` |
| `∂u/∂t + velocity · ∇u == s` | Advective form, which preserves a constant field even for a divergent velocity |

Use units that balance both sides. A field such as `c` outside the divergence
can vary across cells. Moving it inside changes the physics. Only constant
multipliers may move through a time derivative. Write `c * d/dt(u)` explicitly
for a local capacity. A derivative of a general product would also need a
chain rule term.

- Initialize each `Scalar<unit> @Cell`. A scalar without a time derivative
  keeps its initial profile. A `Vector<m/s> @Edge` can prescribe a velocity.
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

## Discretization and stability

`--grid N` sets N cells along each active axis. Otherwise the coarsest
spacing in an optional `adaptive` range sets an upper bound on uniform cell
width. The defaults are 64 × 64 and 16 × 16 × 16. The compiler limits a
program to 256 scalar fields and 16,777,216 scalar values in total.

Each interior face contributes one shared flux to the two adjacent cells.
All equations use the same stage state in a two-stage, second-order explicit
Runge–Kutta update (SSP-RK2). Equation order therefore does not determine
which updated values other equations read.

For a traveling wave, add `diffusion_scheme: limited_fourth_order` to the
`solve` block. In Rust the equivalent is
`program.with_diffusion_scheme(physis_equations::DiffusionScheme::LimitedFourthOrder)`.
This corrects each diffusive face flux using the two adjacent differences.
The correction is fourth order in space where the limiter is inactive. At
steep fronts the limiter keeps flux downhill and bounds the face coefficient
by 4/3 of the original value. The stability check uses this larger bound.
Time integration remains second order.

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
Mixed time derivatives, algebraic constraints, general implicit solves,
evolved vector fields, irregular geometry and GPU execution are outside this
compiler's scope. Models with bodies, populations, reaction networks or
interfaces use the existing specialized paths.

## Results and embedding

The JSON report includes grid spacing in metres, elapsed and simulated time,
step count and a `fields` object keyed by scalar field name. Each entry lists
the declared unit, whether it evolves, its operators, and the SI minimum,
mean, maximum and initial and final integrals. Integrals use cell area in
2D and cell volume in 3D. For variable capacity, the conserved energy is the
integral of capacity times temperature. Compute this separately from the
reported temperature integral.

`--field NAME` selects a scalar for `--vti`, a 2D `--png` or a `--pvd` time series.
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
