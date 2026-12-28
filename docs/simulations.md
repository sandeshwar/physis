# Eight experiments with Physis

The `physis simulate` command runs configurable CPU models in the
[`physis-sim` library](../crates/physis-sim/src). Use it to try one of the
experiments below. Use the Rust API to supply your own particle positions,
initial fields, optical scenes or voltage sources. The separate
[`physis run` command](equations.md) continues to compile and run
`.phys` files. The new models do not add syntax to that language.

## See the results

From the repository root, build the release binary. Run the gallery script
with Python 3.9 or later to generate eight sets of measurements and an offline
player using only the Python standard library. Allow 200 MB of temporary space.
Open the resulting HTML file locally. Choose an experiment and press Play,
or drag the slider to inspect a specific time or position.

```sh
cargo build --locked --release -p physis-cli
python3 examples/simulation/gallery.py --output physis-gallery.html
```

For individual runs, add `target/release` to your PATH or substitute
`./target/release/physis` for `physis`. Every experiment prints a summary.
Add `--csv samples.csv` to write the numerical samples to a new file. Use a
different filename for each run. For time-dependent models, output starts
at time zero. Options use SI units. Use `--help` after a model name for defaults.

## Import a 3D object

```sh
physis simulate mesh examples/simulation/prism.obj --grid 20 --csv cells.csv
cargo run --release -p physis-sim --example mesh_flow -- examples/simulation/prism.obj
```

The [prism](../examples/simulation/prism.obj) has a triangular cross-section
2 m wide and 1.5 m high, and extends 1 m in depth. Its volume is 1.5 m³.
The first command marks occupied cells in its bounding box. With 20 cells
along each axis, 4,000 out of 8,000 cells are inside. Without `--grid`,
CSV rows contain triangle corners instead. The Rust example uses the same
geometry as a fixed obstacle in a moving fluid and checks momentum transfer.

Use an OBJ with triangle or planar convex polygon faces, or an ASCII or
binary STL. Triangulate concave polygons first. The importer expects metres.
For files in millimetres add `--scale 0.001` when inspecting a mesh. Other
commands take metres directly. Solid operations require a consistently
oriented closed surface without self-intersections. Avoid overlapping faces.
The topology check cannot rule out every self-intersection. Thin details
can disappear at coarse resolution.

## Collide objects

```sh
physis simulate collide --csv bounce.csv
physis simulate collide --gravity 0 --restitution 1 --friction 0 \
  --sphere=-1,0,0,0.5,2,3,0,0 --sphere=1,0,0,0.5,1,-1,0,0 --duration 0.5
physis simulate collide --box=0,0,0.25,0.4,0.4,0.25,2,0,0,0 \
  --sphere=0.15,0,1.2,0.15,1,0,0,0 --floor 0 --restitution 0.4
```

The default pair bounces above a floor. Supplying objects replaces the pair.
Repeat `--sphere=X,Y,Z,R,M,VX,VY,VZ` or
`--box=X,Y,Z,HX,HY,HZ,M,VX,VY,VZ`. The first three numbers give the centre.
Use the sphere radius or the three **half** widths, then mass and velocity.
Zero mass fixes a body. Add a floor explicitly for a custom scene.
The second command conserves momentum and kinetic energy. The final speeds
along x are 1/3 and 13/3 m/s.

Spheres can spin. Boxes stay aligned with the coordinate axes. Use `--mesh`
for a fixed two-sided obstacle against moving spheres. Meshes cannot collide
with one another or with moving boxes. The solver refines detected contact
times and applies bounce and friction impulses. A resting pair may contribute
many contact samples. Shorten the time between output frames to check
grazing impacts and dense stacks.

## Splash, gas and weather

```sh
physis simulate splash --duration 0.8 --frames 48 --csv water.csv
physis simulate blast --grid 28 --ratio 8 --duration 0.0006
physis simulate weather --duration 240 --grid 48
physis simulate weather --dry --duration 120
```

- **Splash.** A blob hits a shallow pool in a closed tank. Each of 2,099
  particles carries 0.125 kg. The particle solver models pressure, viscosity,
  gravity and wall contact. It omits air drag, wetting and surface tension.
  Individual particles in the spray cannot predict droplet size.
- **Blast.** A high-pressure sphere expands in a 1 m sealed cube. The
  finite-volume Euler solver tracks density, momentum and total energy.
  It models a pressure pulse after energy release. It omits combustion,
  fragments and heat transfer. The first-order solution spreads a sharp
  shock over several cells. Use `Gas::from_fn` to set up other gas states,
  including a one-dimensional shock tube.
- **Weather.** Watch warm air lift smoke, cool, form cloud and produce rain.
  A 1 km vertical slice uses the Physis 2D incompressible flow solver with
  buoyancy. The sides repeat. A ground and lid close the column. The
  moisture budget includes water deposited through the ground. The model
  assumes shallow warm air with a fixed reference density. It excludes ice,
  terrain, regional forcing and evaporation of falling rain. Use `--dry`
  to isolate smoke and heat. This experiment cannot forecast the weather.

## Electricity, magnetic fields and light

```sh
physis simulate plates --volts 5 --gap 0.01
physis simulate wave --index 1.5 --steps 100 --csv pulse.csv
physis simulate optics --mesh examples/simulation/prism.obj
physis simulate optics --mesh examples/simulation/prism.obj --mirror
```

- **Plates.** A 5 V difference across a 1 cm gap gives a uniform 500 V/m
  field in the empty gap with insulated sides. The Rust solver accepts
  electrode nodes and volume charge density in a homogeneous dielectric.
- **Wave.** A Gaussian pulse travels along a periodic 1 m line. Electric
  and magnetic fields advance at staggered locations and times. The CSV
  includes both positions and times. In a uniform medium the expected
  speed is the vacuum speed of light divided by the refractive index.
  The Rust Yee solver also accepts 2D and 3D grids, imposed current and
  spatially varying lossless nonmagnetic dielectrics. Waves wrap around.
- **Optics.** A ray enters glass, reflects inside the prism, then exits.
  A mirror reflects all power. Without a mesh the object is a glass sphere.
  `--origin=X,Y,Z` and `--direction=X,Y,Z` set the ray. Trace results
  record Fresnel losses along the primary transmitted path. Mirrors and
  total internal reflection keep the reflected path. Use disjoint or
  strictly nested objects. Ray tracing omits diffraction and interference.

### Use the same 3D shape as a conductor

The [prism test](../crates/physis-sim/tests/electrostatic.rs) shows how to
combine two models. It imports the prism used for optics, marks the grid
points inside it as a metal conductor held at 5 V and grounds the walls of
a 4 m box. The electric field vanishes at the centre of the metal. Half a
metre above the tip it points straight up, as expected from symmetry.

```sh
cargo test --release -p physis-sim --test electrostatic prism -- --nocapture
```

The 17³ grid gives about 1.80 V at that probe. The grid approximates the
sloping faces with steps, so refine it before using the field near a tip.

## Verification

```sh
cargo test --locked -p physis-sim
cargo test --locked -p physis-cli --test experiments
cargo doc --no-deps -p physis-sim
```

The [numerical tests](../crates/physis-sim/tests) compare against analytic
impacts, free fall, the Sod shock tube, a charged slab, electromagnetic
waves and Snell's law. They also check water and energy budgets. For new
scenes, repeat at a finer resolution and shorter time step. Conservation
alone cannot establish whether a particular splash or cloud shape is accurate.
