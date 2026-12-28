# Rigid contact and slider constraints

Try the [slider scene](../examples/simulation/slider.phys) with
`physis run examples/simulation/slider.phys`. Its sliding sphere starts
at a height of 1 m and comes to rest at 0.5 m. The first two slider values
are body IDs, followed by the three axis components and two travel limits.

In the Rust API, `World::add_slider(i, j, axis, limits)` keeps the initial
transverse centre offset between two bodies. The axis is a nonzero vector
in world coordinates. Positive travel moves body j relative to i along the
axis. Both bodies can move and exchange equal and opposite impulses.
The guide constrains translation only. It can supply an external torque
and does not constrain spin.

```rust
use physis_sim::contact::{Body, World};
let mut world = World::new([0., 0., -9.81]);
let base = world.add(Body::sphere([0.; 3], 0.1, 0.));
let load = world.add(Body::sphere([1., 0., 0.], 0.1, 1.));
world.add_slider(base, load, [0., 0., 1.], Some([-0.5, 0.5])).unwrap();
world.step(0.6).unwrap();
assert_eq!(world.bodies()[load].position[2], -0.5);
println!("{:?}", world.solver_stats());
```

The [slider experiment](../examples/simulation/slider.phys) uses the same
constraint with a 1 m initial height. The `slider` tuple contains two
zero-based body IDs, three axis components and the low and high limits
in metres. Both limits must include zero within the interval. Use
`--slider=0,1,0,0,1,-0.5,0.25` for the equivalent direct CLI option.

In Rust, pass `None` for unlimited travel. End stops are inelastic and resolved at
substep boundaries. Refine the step for the timing of a stop under impact.
The guide and distance rods act during prediction and the post-impact
iterations. Errors such as incompatible contact and guide constraints
leave the whole step uncommitted.

## Solver work

`world.solver_stats()` records the latest successful step. Its counters
include the initial pass, internal substeps and any shortened collision
trials. `sweep_pairs` counts intersections along the sweep axis.
`candidate_pairs` counts pairs sent to narrow-phase collision detection.
`warm_starts` counts reused support impulses. `velocity_sweeps` and
`position_sweeps` count contact and joint solver iterations.

- The sweep axis maximizes scene span divided by summed width. Remaining
  axes reject separated bounds before contact testing. Planes always pass.
  Dense fields of overlapping bounds can still require quadratic work.
- Solid-pair projection data and local mesh features persist across steps.
  Preparing all mesh pairs can still cost quadratic time and storage.
  Adding a body, fracturing a mesh or requesting mutable body access
  invalidates precomputed data.
- Single-point sphere, cuboid and plane supports reuse normal and friction
  impulses under gravity when the normal and time step remain similar.
  Reuse scales by elapsed time and enforces the Coulomb limit. For a
  converged support load the initial position correction uses half the
  substep duration times its normal impulse, weighted by inverse mass.
  The solver can withdraw this correction during the position solve.
  Rotating
  meshes and multi-point manifolds are recomputed without warm starting.
  The solver has a finite iteration budget. Monitor gaps and penetration
  and refine the time step in tall stacks.

## Reproduce the sparse-scene benchmark

```sh
cargo run --release -p physis-sim --example contact_scaling
cargo test -p physis-sim --test contact_solver
```

On one shared Xeon 8370C host, a line of 2,048 separated spheres along z
took 98.786 ms per step with the previous fixed x sweep and 0.285 ms with
the adaptive sweep. The favorable x-aligned case took 0.217 and 0.255 ms
respectively. These medians of seven timed samples illustrate an
axis-dependent worst case. For representative workloads compare candidate
counts and timings on the target scene. The test suite checks counters
and analytical motion without imposing machine-specific time limits.
