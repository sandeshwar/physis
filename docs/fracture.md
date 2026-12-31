# Splitting a solid after an impact

Run the [fracture module](../examples/simulation/fracture.phys) or the
[Rust example](../crates/physis-sim/examples/fracture.rs) from the repository root.

```sh
cargo build --release --locked -p physis-cli
target/release/physis run examples/simulation/fracture.phys --csv impact.csv
cargo run --release --locked -p physis-sim --example fracture
```

A 1 kg ball hits one end of a free 3 kg bar at 5 m/s. The example checks
the change in the bar's linear momentum every 1/600 s. With gravity off and
only one collision, this measures the impulse delivered by the ball. An
impulse above 2 N s triggers a cut across the middle of the bar. The
threshold and plane are inputs to this example. The model does not infer a
crack path or predict the failure strength of the material.

The impact at 0.1 s delivers approximately 4.786 N s. The two pieces each
weigh 1.5 kg. The struck end was moving faster than the other end as the
bar began to rotate. A quarter second after the cut, the centres of the
fragments are about 0.87 m apart vertically.

## Configuring an impact

In an `experiment collide` module, set `auto_inertia: true` and specify
`fracture: (1, 1, 0, 0, 0<m>, 2<N*s>)`. The six values are the target
body ID, the three components of the plane normal, the signed plane offset
and the positive impulse threshold. IDs start at zero and follow spheres,
boxes, the optional floor and meshes, in that order. The target must be
a moving mesh without attached links. The CLI supports one cut per scene.

The same setup can run directly from the command line.

```sh
target/release/physis simulate collide --mesh examples/simulation/bar.obj \
    --mesh-mass 3 --auto-inertia --sphere=0.45,0,0.7,0.1,1,0,0,-5 \
    --fracture=1,1,0,0,0,2 --gravity 0 --friction 0 --duration 0.35 --frames 210
```

At the end of each output interval, the CLI subtracts the impulse from
gravity and compares the magnitude of the remaining momentum change
with the threshold. Multiple contacts can reinforce or cancel each
other. Sustained support forces can also contribute. Increase `frames`
to isolate short impacts and check whether the fracture time converges.

A cut changes the number of rows per frame. With fracture enabled the CSV
adds `mass_kg`, `fragment_of` and `fracture_impulse_Ns`. Both pieces carry
the original body ID in `fragment_of` from the cut onward. Other rows use
−1. Both pieces report the same triggering impulse on the cut frame and
zero afterward. Count this impulse only once. The summary also records the
split time and IDs or reports that the body remained intact.

## Using the Rust API

Construct the parent with `Body::uniform_mesh(mesh, mass)` and add it to a
`World`. Between calls to `world.step(dt)`, once the chosen failure condition
is met, use

```rust,ignore
let [left, right] = world.fracture(bar_id, [1., 0., 0.], 0.)?;
```

The plane lies in the rotating body's coordinate system. Its normal is
normalized internally. The final argument is the signed distance in metres
along this normal, measured from the centre of mass. In this example, the
plane is perpendicular to the bar's local x axis and passes through its
centre. The negative half keeps `bar_id` and the positive half receives a
new index. Other body indices and the simulation clock stay unchanged.
A failed cut leaves the entire world unchanged. Bodies attached to active
distance links must be freed before cutting. To handle the pieces yourself,
use `Body::fracture`. To split geometry alone, use `Mesh::split_by_plane`
with distances relative to the mesh's own origin.

The algorithm clips triangles, shares edge intersections and creates
matching faces with opposite winding to close the cut. It integrates each
fragment's volume, centre of mass and full inertia tensor. Each inherits
the parent's orientation, angular velocity, restitution and friction. Its
centre velocity is the parent's velocity plus the cross product of angular
velocity and centre displacement. This preserves linear momentum, angular
momentum and kinetic energy at the cut, up to roundoff. No energy is
added to push the pieces apart or deducted to form new surfaces. The
ordinary contact solver handles later collisions.

## Shattering a vase

The [`vase_shatter` example](../crates/physis-sim/examples/vase_shatter.rs)
drops a hollow 1.2 kg ceramic vase 1.1 m onto a hard floor, breaks it into 98
shards and follows them for about two seconds. The
[render script](../examples/simulation/vase_shatter_render.py) turns the motion
into a slow-motion film with Blender, which is not part of Physis.

```sh
cargo run --release -p physis-sim --example vase_shatter -- motion.json
blender -b --factory-startup -P examples/simulation/vase_shatter_render.py -- motion.json frames
```

Computed: the fall, the impact, and every later collision between shards and
with the floor. At the break the shards keep the vase's mass, momentum and
angular momentum to better than 1 part in 10,000. Chosen, not predicted: the
breaking impulse, where the cracks run, the bounce and friction values, and the
number and speed of the fine chips, which hit the floor but not the shards.

`World::fracture` cannot cut a hollow vase, because the section has a hole. The
example divides the wall into cells before the collision starts instead. Shards
collide as convex slabs with straight sides, so a drawn wavy edge can enter a
neighbour by up to half the wall thickness, 2.3 mm, and typically less than
1 mm.

## Geometry requirements and limits

- Supply a uniform solid with a single closed, consistently wound shell.
  Self-intersections must be ruled out by the caller.
- The cutting plane must pass through the interior. A plane through a
  vertex or an edge is supported. Coincidence with a complete triangle
  and geometrically unresolved cuts produce an error.
- The section must have one simple boundary visible from the average
  of its boundary vertices. This includes convex solids and some cuts
  of concave solids such as the [six-armed cross](../examples/simulation/cross.obj).
  Sections with holes or multiple contours are unsupported.
- A fragment can be cut again. The cost of repeated fracture includes
  new geometry and additional collision pairs. Request cuts only when
  the failure criterion is met.
- In a more complex scene, total momentum change over a sampling interval
  can include gravity and multiple contacts. Account for these before
  interpreting the result as an individual impact.
