# Gas flow and flooding

Build the CLI with `cargo build --release --locked -p physis-cli`. Both
experiments run on the CPU. CSV destinations must be new files.

## Compressible gas

```sh
target/release/physis run examples/simulation/viscous.phys --csv pressure.csv
target/release/physis simulate blast --grid 24 --ratio 4 --muscl --viscosity 0.000015 --smagorinsky 0.16
cargo test -p physis-sim --test gas_reconstruction --test gas_viscosity
```

The original piecewise-constant Euler flux remains the default. The
[viscous gas example](../examples/simulation/viscous.phys) enables three
independent options.

* `muscl: true` uses a monotonized central limiter on density, pressure
  and velocity. An unsplit half-step prediction uses the primitive Euler
  equations on every active axis. The Riemann solver uses the resulting
  left and right face states. Invalid extrapolations revert to cell
  averages. A rejected high-order step retries with the lower-order flux.
  The first and last cells of a nonperiodic axis use zero normal slope.
* `viscosity` is the molecular kinematic viscosity in m²/s. Interior
  faces exchange equal and opposite viscous traction and its work at
  the average velocity. This converts kinetic energy into heat in a
  closed box. Exterior walls have zero viscous traction.
* `smagorinsky` sets a dimensionless coefficient between 0 and 1.
  Eddy viscosity is (Cₛ Δ)² √(2 S:S), with S the symmetric strain rate.
  Δ is the geometric mean spacing along active axes. The stress removes
  the isotropic dilatation term. The time step includes an explicit
  viscous stability restriction. Zero coefficients skip the extra
  stress arrays and calculations.

The Rust API exposes `Gas::with_muscl` and `Gas::with_viscosity`. Both
can run with the existing chemistry and heat transfer. The higher order
predictor applies to the Euler flux. Species fractions retain upwind
transport and the added stresses do not supply a subgrid combustion or
heat flux closure. A Smagorinsky coefficient needs calibration, especially
near shocks and walls. The option alone does not establish that the
resolution captures the relevant eddies.

The [transport tests](../crates/physis-sim/tests/gas_reconstruction.rs)
compare the density of a translated cosine with the analytic profile and
check the two intermediate states of the Sod shock tube. The
[stress tests](../crates/physis-sim/tests/gas_viscosity.rs) check Fourier
decay, coefficient scaling and conservation of the periodic box integrals.

## Flooding and shorelines

```sh
target/release/physis run examples/simulation/flood.phys --csv water.csv
target/release/physis simulate flood --grid 160 --upstream 1 --downstream 0 --island 0
cargo test -p physis-sim --test shallow -- --nocapture
```

The [flood example](../examples/simulation/flood.phys) releases water
from the first 4 m of a 10 × 5 m basin. `upstream` and `downstream`
are water levels relative to the flat bed. `island` gives the height of
a Gaussian hill centred at (6.5, 2.5) m. All lengths use metres. The
gate uses cell centres, so choose a multiple of 10 for an exactly aligned
gate with square cells. CSV rows include the bed, water depth and
depth-averaged velocity. Add depth to bed elevation to plot the surface.

Use `physis_sim::shallow::Basin::from_fn` with a closure for custom
terrain and initial velocity. The two-dimensional Saint-Venant equations
evolve depth and horizontal discharge. Hydrostatic reconstruction
balances water pressure over bed steps. An HLL flux accounts for the
speed of rarefaction into dry cells. Each adaptive two-stage Runge–Kutta
step checks the intermediate state and final depth. No depth floor adds
water. A failed call leaves the basin unchanged. Output intervals end
on solver steps, so keep the number of frames fixed in refinement studies.

Use this depth-averaged model for gravity waves and inundation where
horizontal scales exceed depth. It assumes a hydrostatic pressure profile,
fixed terrain and reflecting walls. It excludes viscosity, bed friction,
overturning, droplets and air entrainment. Use the existing particle
`splash` experiment for short-range 3D splashes.

The [water tests](../crates/physis-sim/tests/shallow.rs) compare a wetting
front against Ritter's analytic dam-break solution before reflection,
check a stationary sloping lake with dry cells and test diagonal flood
symmetry and volume conservation.

## Three-dimensional dam release

```sh
target/release/physis run examples/simulation/flood3d.phys --csv water3d.csv
target/release/physis simulate flood --volume --grid 80 --island 0.5 --duration 1.1 --frames 11 --profile-run
cargo test --release -p physis-sim -p physis-cli --test flood3d -- --nocapture
```

Set `volume: true` in a flood experiment to resolve vertical motion,
overturning and separation. The [3D example](../examples/simulation/flood3d.phys)
releases a 1 m reservoir around a Gaussian island. The 10 × 5 m tank has
cubic cells with spacing `10 / grid` metres, requiring an even grid. Its
closed ceiling lies at twice the larger starting water level rounded up
to a cell boundary, with at least four cells in the vertical direction.
The gate, water levels and terrain are sampled at cell centres. Choose
a multiple of 10 for the example so the grid resolves the initial gate
and reservoir exactly. Check that crest heights stay clear of the lid.
The solver rejects more than 2,000,000 cells including a one-cell halo,
more than 2,000,000 markers, and unresolved or empty reservoirs.

The [3D solver](../crates/physis-sim/src/flood3d.rs) starts eight markers in
each water cell at a density of 1,000 kg/m³. Trilinear interpolation
transfers momentum onto a staggered velocity grid. After gravity, a
matrix-free conjugate gradient solve removes divergence from occupied
cells. Solid faces block flow and air faces have zero gauge pressure.
Markers move with the projected velocity, with each displacement
component limited by adaptive stepping to half a cell. Their velocity
blend uses 95% FLIP (transfer the change in grid velocity) and 5% PIC
(transfer grid velocity directly) for numerical damping.

The CSV has one row per marker per frame with time, persistent marker
number, x, y, z and all three velocity components in SI units. The CLI
reports total marker mass and maximum absolute grid divergence after
projection. Marker mass stays constant. The volume of cells touched by
markers can change as water spreads into thin sheets. For custom
reservoirs, barriers and velocity distributions, use
`physis_sim::flood3d::Tank::from_fn`. The Rust API also exposes the pressure
from the last projection before advection, in pascals. A completely
water-filled compartment has pressure determined only up to a constant.

The [reference checks](../crates/physis-sim/tests/flood3d.rs) include a
stepped lake at rest, free fall, flow around a solid pier, and the exact
instantaneous pressure field after opening a gate. For that last test,
the mean absolute pressure error expressed as equivalent water height
in the upper three quarters of the reservoir falls from 0.725 to 0.178
to 0.044 mm at 8, 16 and 32 cells per metre. This measures the pressure
solve at release. It does not quantify later wave height or impact load
errors. The evolving interface has whole-cell resolution and advection
is first order in time. Refine space and time for the quantity of
interest. This single-phase model omits viscosity, air entrainment and
surface tension. The particle `splash` solver includes optional surface
forces and viscosity.
