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
`position_sweeps` count contact and joint solver iterations. `contact_points`
counts solved contacts including every point of a multi-point manifold;
`velocity_converged`, `position_converged`, `velocity_cap_hits`,
`position_cap_hits`, `velocity_residual`, `angular_residual`,
`position_residual` and `max_penetration` report whether each solve finished
within its budget and how large the remaining error was. `SolverStats::truncated()`
is true when any budget was exhausted and `SolverStats::warnings()` gives
readable messages. The step still succeeds on truncation (existing behavior),
so callers inspecting tall stacks or tight fits should check those fields or
set explicit budgets through `World::solver_settings` /
`World::set_solver_settings` (`SolverSettings { velocity_sweeps,
position_sweeps }`; zero budgets are rejected).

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
  The solver has a finite iteration budget (128 position sweeps for
  contact-only scenes and 256 with links, sliders or pins by default). The resulting
  residuals and cap hits are reported in `SolverStats`; monitor gaps,
  penetration and truncation warnings and refine the time step in tall
  stacks.

### Pins and hinges

`World::add_pin(i, j, point, free)` holds two bodies together at a point, around which
they can turn. With a `free` direction they can also move apart along it.
`World::add_hinge(i, j, middle, axis, length)` is two pins, one at each end of an axle,
so that only turning is left. A pinned pair still collides elsewhere.

All pins are solved together and exactly, not one after the other. As for a
rod, one impulse makes the points meet at the end of a step, and a second one makes them
move alike (RATTLE), so a pendulum neither gains nor loses energy in the long run. Its
error shrinks with the square of the step. In each sweep the contacts are solved first
and then the pins. `World::pin_pushes` returns the impulses of the last step, and
`World::match_pins` restores matching speeds after you have set one.

`cargo test -p physis-sim --test contact_pins` compares a pendulum and a double pendulum
with their equations, a thrown pair with its momentum, and a struck bat with its sweet
spot. Pins cannot share a world with links or sliders. They have no friction and no
limits. A body that does not turn can be pinned only at its centre.

### Rolling, torsional, pair and manifold options

- **Rolling and torsional resistance:** `Body::rolling_friction` and
  `Body::torsional_friction` are nonnegative coefficients (default 0, which
  preserves the previous frictionless rolling/spin behavior). Rolling
  resistance opposes relative rotation tangent to the contact plane; torsional
  friction opposes relative spin about the contact normal. Their angular
  impulses are bounded by the coefficient times the effective contact radius
  times the normal impulse, so they can stop a rolling or spinning body
  without creating energy. A pair combines each coefficient with the larger
  of the two body values, matching how a configured sphere interacts with a
  default plane.
- **Per-pair material overrides:** `PairMaterial { friction, restitution,
  rolling_friction, torsional_friction }` overrides any subset of the
  combined pair coefficients for one unordered body pair. Use
  `World::set_pair_material(i, j, material)`,
  `World::pair_material(i, j)` and `World::clear_pair_material(i, j)`;
  overrides are validated atomically and invalidate cached warm starts.
  Friction, rolling and torsional overrides must be finite and nonnegative;
  restitution must lie in `[0, 1]`.
- **Multi-point manifolds:** mesh and solid-pair contacts already use
  manifold support points. `World::set_contact_manifolds(true)` enables
  multi-point manifolds (up to four supporting corners) for primitive
  cuboid-plane and cuboid-cuboid contacts as well; it is off by default so
  existing single-point trajectories stay unchanged.
- **Restitution mode:** the default `RestitutionMode::VelocityTarget` drives
  each contact's normal velocity toward `e` times its closing speed.
  `World::set_restitution_mode(RestitutionMode::Impulse)` selects an
  impulse-based scheme (inelastic compression, then an `e`-scaled restitution
  kick, then a locked re-solve). It is opt-in because simultaneous
  multi-contact impacts can differ from the default scheme; neither mode is
  a full complementarity/LCP impact solver.

- **No energy from a hit:** the default mode gives each contact its own bounce speed to
  reach. Where several contacts act at the same moment, with friction, these can ask for
  more energy than the hit brought in, as when a heavy ball hits a light board that
  leans on the floor. `World::set_bounce_limit(true)` compares the energy of motion
  before and after each solve. Touching bodies that gained some get the largest common
  part of their bounce that creates none. Without any bounce a hit always loses energy,
  so there is such a part. All other hits stay the same, bit for bit. The limit is off
  by default, so existing trajectories stay unchanged, and the impulse-based mode above
  does not use it.
- **Impact location:** a step normally stops at the moment of each new
  impact. `World::set_impact_location(false)` skips that search: bodies move
  for the whole internal step and all contacts at its end are resolved
  together. An impact can then be late, and bodies can overlap before
  projection, by up to one step of travel. Use it with short steps for dense
  debris such as the [shattering vase](fracture.md#shattering-a-vase), where
  locating each of thousands of small impacts dominates the cost. It is on by
  default, so existing trajectories stay unchanged.
- **Surface values per contact, and a report of each one:**
  `World::step_with(dt, &law)` steps like `World::step`, but asks `law` for the
  friction and restitution of every contact. The law sees the `ContactPoint`:
  the two bodies, the position and normal, and how fast the surfaces close and
  slide there. The step returns a `ContactEvent` for each contact that pushed,
  with its time, impulse, the velocity afterwards and the energy it took. The
  losses of all contacts add up to the kinetic energy that the solve removed.
  Used with constant values it gives the same trajectories, bit for bit.
- **Limit on internal steps:** `World::set_most_substeps(count)` makes a step fail
  sooner when bodies hit each other too often to follow every hit. The world then stays
  as it was, and you can repeat the step with `set_impact_location(false)`. The
  default is 65,536.
- **Several corners on a plane:** `World::set_mesh_plane_corners(true)` holds a
  turning mesh at up to four corners that touch a plane, instead of at the middle
  of its lowest feature. A body that stands on several corners then stays still
  instead of rocking between them, also when others lie on it. It also solves
  the friction of each contact exactly. For a single corner of a thin bar that
  takes about 20 sweeps instead of 240; for two close corners with very high
  friction it can take more. It is off by default, so existing trajectories stay
  unchanged.
- **A heavy body on a light one:** sweeps over one contact after the other hardly
  get anywhere here, and can go around in circles where friction nearly holds a light
  body like a strut. `World::set_direct_solve(true)` then solves each group of up to
  96 contact points at once, with Newton's method on contacts that start out a little
  soft and are made harder step by step. For velocities it starts after 1,024 sweeps,
  and again after twice as many each time, and its result is kept only if it leaves
  less uncorrected. For positions it starts after 16 sweeps. Velocities need the corners on a plane from
  above and the default restitution mode; rolling and torsional friction, links,
  sliders and pins are not covered. With pins it has another use: a pinned body that
  overlaps another one is pushed out at the place where they touch, together with what
  hangs on it. Otherwise it is only shifted, and then drawn back to its pins, which can
  move it much farther than the overlap. It is off by default.
- **Meshes that touch at several places:** two meshes can touch at more than one place,
  such as the legs of a table or the pieces of a glued object. Each place has a depth
  of its own, and the deepest one counts. Until 2027-01-01 only the shallowest did, so
  that while one leg stood, another one sank through the floor, and was pushed out at
  once when the first leg lifted off. Two convex meshes touch at one place, where nothing
  has changed.
- **New overlaps:** moving two overlapping bodies apart can push a light one into a
  third. By default the solver moves only pairs that it found before, so it
  reports success, and finds the new overlap in the next step.
  `World::set_overlap_recheck(true)` looks again until nothing overlaps, and
  `World::parted_pairs` names the pairs that it found, and those that it moved apart
  although they no longer pushed each other. It costs one more search for
  pairs in each internal step, and is off by default, so existing trajectories stay
  unchanged. Worlds with pins need `set_direct_solve` for it too, and it has no effect in worlds
  with links or sliders.
- **Bodies that nearly touch:** moving bodies apart leaves a gap of rounding errors. With
  `set_overlap_recheck(true)`, bodies less than 1 nm apart count as touching. Otherwise a heavy
  body that rests on a light one could miss the push that stops both, and gain energy when it is
  lifted back. Bodies that start farther apart still meet at exactly zero distance.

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
