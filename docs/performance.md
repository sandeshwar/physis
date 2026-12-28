# Profiling and independent reference checks

## Resource measurements

Add `--profile-run` to any CLI command. The last stderr line on a completed
command is a JSON record, separate from the result on stdout. Build in
release mode for measurements.

```sh
cargo build --release --locked -p physis-cli
target/release/physis run examples/simulation/flood.phys --profile-run --json
target/release/physis run examples/simulation/truss.phys --profile-run
```

Wall time starts after argument parsing and includes model loading,
compilation, numerical work and requested exports. Linux also reports
the process high-water RSS and median RSS from samples about 10 ms apart,
in KiB, when procfs is available. Samples include the monitoring thread.
Short commands can finish before the first timed interval. CPU time comes
from process user and system ticks where `getconf CLK_TCK` is available.
For runs spanning at least ten ticks, `avg_cpu_cores` gives the average
number of busy cores. A value of 1.5 on a four-core allocation is 37.5%.
GPU memory and child-process usage are outside these figures. Other
platforms currently report wall time only.

## Reference suite

```sh
cargo build --locked --release -p physis-cli
cargo build --locked --release -p physis-sim --example rigid_reference
python3 scripts/benchmark-physics.py --repeats 7
```

This [independent check](../scripts/benchmark-physics.py) uses only the
standard Python library for its default suite. It compares the exact
periodic mean for two exchanging species with the compiled solution,
then checks the flood experiment against Ritter's analytic dry-bed
solution on three grids. Volume drift, depth positivity, sample count,
error bounds and convergence are checked. Timings include CLI startup.
CSV export for validation runs separately from timing.

## Optional MuJoCo comparison

Install the official `mujoco` Python package in a separate environment
with NumPy, then run the following command.

```sh
python3 scripts/benchmark-physics.py --repeats 7 --mujoco --spheres 64
```

The [Rust fixture](../crates/physis-sim/examples/rigid_reference.rs)
and MuJoCo both step 1 kg spheres of radius 0.1 m at 240 Hz with gravity
9.81 m/s² and frictionless contact. Both time the native stepping loop
only. One warm-up precedes alternating trials. Statistics give median
milliseconds per step and the maximum final vertical position and velocity
errors relative to ideal free fall or static equilibrium.

| Scene | Initial state | Steps |
| --- | --- | ---: |
| Free fall | Separated spheres at 1.5 m, no floor | 96 |
| Landing | Same spheres above a floor at zero | 480 |
| Stacks | Columns of up to four touching spheres resting on the floor | 480 |

Physis uses its ballistic step, hard contact impulses and zero restitution.
MuJoCo uses its default integration and compliant contact settings with
one normal constraint per contact. Compliance permits some penetration
at rest. An exact static height alone says little about the quality of
a moving contact. These tests do not compare artistic quality, rolling
friction, robotics, mesh collisions or arbitrary scenes. Do not generalize
their speed ratios. Record the hardware, tool versions and concurrent
load and repeat with multiple scene sizes before drawing conclusions.

For separate worker and collision benchmarks, see [parallel diffusion](parallel.md)
and [rigid contacts](contact-solver.md). The [regression baselines](benchmarks.md)
track other discretization and solver metrics.
