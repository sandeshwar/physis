# Marine life in moving water

Run a 20-second coastal simulation of 48 fish at 0.05 s output intervals.

```sh
cargo run --release --locked -p physis-sim --example marine > fish.csv
cargo test --release --locked -p physis-sim --test marine
```

The [example](../crates/physis-sim/examples/marine.rs) streams a row per
fish with time, persistent fish ID, position, velocity, seabed elevation
and surface elevation. The shore slopes up toward increasing x. A
spatially varying current and a moving surface affect the school.

## Connecting a water model

Create a `physis_sim::marine::School` from a horizontal extent in metres
and a vector of `Fish` with initial positions and velocities. Coordinates
span zero to the supplied extent in x and y. The z axis points up. Use
the same elevation datum for fish, bed and surface.

```rust
use physis_sim::marine::{Fish, Habitat, School};

let mut school = School::new([20., 10.], vec![Fish {
    position: [5., 3., -1.],
    velocity: [0.75, 0., 0.],
}])?;
school.step(0.05, |[x, _y, z]| Habitat {
    bed: (x - 18.).max(-3.),
    surface: 0.,
    current: [0.2 + 0.03 * z, 0., 0.],
})?;
```

Supply the instantaneous local water velocity in m/s. For example,
interpolate the velocity and depth of nearby shallow-water columns,
set the surface to bed plus depth and use zero vertical velocity. A
depth-resolved model may supply all three components. The callback
must accept probes throughout the horizontal domain, including dry
columns, and return finite values. The sampler stays fixed during a
step. Update it between steps when coupling to time-dependent fields.
Fish respond to the sampled water without feeding momentum back into it.

## Forces and behaviour

The [model](../crates/physis-sim/src/marine.rs) treats a fish as a
prolate spheroid of length L with diameter 0.2 L. Archimedes' principle
gives upward acceleration g (ρwater / ρfish − 1). Drag on water-relative
velocity **v** gives acceleration −k |**v**| **v**, with
k = 3 Cd ρwater / (4 L ρfish). This uses frontal area in every direction.
The linearly implicit drag update reproduces exact passive speed decay
in a uniform current and preserves the terminal speed from a constant
buoyancy force. Position uses the mean of old and new velocities.

The default school is neutrally buoyant in seawater at 1025 kg/m³.
Each 0.30 m fish aims for 0.75 m/s relative to water with a drag
coefficient of 0.2. Use `School::with_species` to change these assumptions.
A cruise speed of zero disables swimming, alignment and avoidance.

Swimming uses bounded thrust, alignment and attraction within five
body lengths, and repulsion within 1.5 lengths. A 3D spatial hash
examines only nearby bins and visits each candidate pair once per
substep. Expected work is linear at bounded local density. Extremely
dense inputs with over 4096 candidate neighbours in one search are
rejected. `Report` exposes the candidate count, substeps and boundary
corrections.

Fish anticipate shallow water and turn away from shore. A clearance
equal to the body radius is enforced at the bed, surface and side walls.
The step fails atomically if a fish starts in a column too shallow for
its body. Use sufficiently frequent samples where the tide changes
quickly. Substeps are capped at 0.05 seconds and shortened based on body
length and velocity. Very thin obstacles between samples may be missed.

The [tests](../crates/physis-sim/tests/marine.rs) compare drag, buoyancy
and terminal velocity against analytic solutions. They exercise pair
separation, a receding coast, a 20-second moving habitat, sparse schools
and failure recovery. Flocking is a behavioural approximation with soft
separation. The model has no rigid-body collision guarantee, fin or wake
dynamics, predator interactions, growth or species-specific calibration.
