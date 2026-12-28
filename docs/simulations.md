# Eight experiments with Physis

Use `physis simulate` to try an experiment directly, or save a setup in a
`.phys` file and use `physis run`. Both use the same models. The
[Rust API](../crates/physis-sim/src) also accepts custom particle positions,
initial fields, optical scenes and voltage sources. The wave experiment
supports both CPU and GPU. The other seven run on the CPU.

## See the results

From the repository root, build the release binary. Run the gallery script
with Python 3.9 or later to build an offline player using only the Python
standard library. Allow 250 MB of temporary space. The extended gallery
adds three views from the checked example files. Omit `--extended` for
the original eight views. Add `--gpu-wave` to require GPU wave propagation.
Open the resulting HTML file locally. Choose an experiment and press Play,
or drag the slider to inspect a specific time or position.

```sh
cargo build --locked --release -p physis-cli
python3 examples/simulation/gallery.py --extended --output physis-gallery.html
```

For individual runs, add `target/release` to your PATH or substitute
`./target/release/physis` for `physis`. Every experiment prints a summary.
Add `--csv samples.csv` to write the numerical samples to a new file. Use a
different filename for each run. For time-dependent models, output starts
at time zero. Options use SI units. Use `--help` after a model name for defaults.

## Save an experiment

Start with [plates.phys](../examples/simulation/plates.phys). The voltage
adds up to 5 V and the plates are 1 cm apart. Doubling the gap to 2 cm
should halve the field from 500 to 250 volts per metre.

```phys
experiment plates {
    grid: 17,
    volts: 2<V> + 3000<mV>,
    gap: 1<cm>
}
```

```sh
physis check examples/simulation/plates.phys
physis compile examples/simulation/plates.phys
physis run examples/simulation/plates.phys --grid 9 --json
physis run examples/simulation/collide.phys --csv prisms.csv
```

An experiment is the only declaration in its module. The checker validates
parameter names, dimensions and ranges. `compile` shows explicit settings in
SI without running or opening input files. Mesh paths resolve relative to
the module at run time. Keep output paths on the command line. `--csv` creates
a new file and `--json` returns the model name, chosen backend and text report.

The model name matches its `simulate` subcommand. Parameter names use
underscores in place of hyphens. A flag such as `--volume` becomes
`volume: true`. Use a quoted path for `mesh` or the mesh inspection
model’s `file`. Use physical units for dimensional quantities and plain
numbers for counts and ratios. Numeric expressions allow signs, parentheses,
addition, subtraction, multiplication and division. For vectors with one
unit, use `(1, 0, 0)<m/s>`. In a tuple with mixed units, annotate each
component separately. Repeat `sphere`, `box`, `mesh` and the corresponding
mesh settings to specify multiple bodies.

| File | What to try |
| --- | --- |
| [mesh.phys](../examples/simulation/mesh.phys) | Rasterize the enclosed volume at different resolutions. |
| [collide.phys](../examples/simulation/collide.phys) | Change one prism's mass and compare the final velocities. |
| [splash.phys](../examples/simulation/splash.phys) | Reduce the acceleration due to gravity. |
| [blast.phys](../examples/simulation/blast.phys) | Set `combustion` to false and compare the pressure peaks. |
| [weather.phys](../examples/simulation/weather.phys) | Reverse the wind or try a 2D slice. |
| [plates.phys](../examples/simulation/plates.phys) | Change the gap between the plates. |
| [wave.phys](../examples/simulation/wave.phys) | Set `index` to 1.5 to slow light in a dielectric. |
| [optics.phys](../examples/simulation/optics.phys) | Change the direction of the incoming ray. |

A command-line `--grid` overrides a model's grid where applicable. Only
the wave accepts `--steps`. For other time-dependent models `duration` is
the requested physical time and `frames` is the number of output intervals.
Each interval may contain several solver steps. Reducing the interval can
change numerical error. Check convergence for the quantity of interest.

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

Spheres can spin. Boxes stay aligned with the coordinate axes. A mesh
defaults to fixed. Set `--mesh-mass` in kg for a moving mesh, then
`--mesh-position` in m and `--mesh-velocity` in m/s. For each optional mesh
setting, either omit it or give one value per `--mesh` in input order.
The [two-prism example](../examples/simulation/collide.phys) shows this.

Spheres and planes can hit open or closed meshes. To allow rotation,
place the mesh's centre of mass at its file origin and supply a positive
isotropic `--mesh-inertia` in kg m². Specify `--mesh-spin` in rad/s. The
CSV appends a unit quaternion in w, x, y, z order when rotation is enabled.
Mesh–mesh and mesh–box collisions require convex closed solids with locked
rotation. The [contact module](../crates/physis-sim/src/contact.rs) lists
the complexity limits. The solver refines detected contact times and applies
bounce and friction impulses. A resting pair may contribute
many contact samples. Shorten the time between output frames to check
grazing impacts and dense stacks.

## Splash, gas and weather

```sh
physis simulate splash --duration 0.8 --frames 48 --csv water.csv
physis simulate blast --grid 28 --ratio 8 --duration 0.0006
physis simulate weather --duration 240 --grid 48
physis simulate weather --dry --duration 120
physis run examples/simulation/weather.phys --csv weather3d.csv
physis run examples/simulation/blast.phys --csv burning.csv
```

- **Splash.** A blob hits a shallow pool in a closed tank. Each of 2,099
  particles carries 0.125 kg. The particle solver models pressure, viscosity,
  gravity and wall contact. It omits air drag, wetting and surface tension.
  Individual particles in the spray cannot predict droplet size.
- **Blast.** A high-pressure sphere expands in a 1 m sealed cube. The
  finite-volume Euler solver tracks density, momentum and total energy.
  By default the gas starts after an energy release. With `--combustion`,
  a premixed ideal gas burns above a temperature threshold. The solver
  transports unburned mass and converts a finite chemical energy reserve
  to heat. Energy accounting includes that reserve. The CSV adds unburned
  density in kg/m³. This illustrative one-step model omits detailed fuel
  chemistry, heat conduction and fragments. The first-order solution
  spreads a sharp shock over several cells. Use `Gas::from_fn` to set
  other initial states and `Gas::with_combustion` to specify the reaction.
- **Weather.** Watch warm air lift smoke, cool, form cloud and produce rain.
  Choose a 1 km vertical slice (48² cells by default) or a 1 km cube
  with `--volume` (16³ cells, up to 64³). Both use incompressible flow
  with buoyancy. The sides repeat. A ground and lid close the column.
  `--wind` sets the initial horizontal speed in m/s. `--rain-evaporation`
  sets the evaporation time in seconds, with zero disabling evaporation.
  The moisture budget includes water reaching the ground, reported in
  kg per metre of depth for the slice and kg for the volume. Use `--dry`
  to isolate smoke and heat. The model assumes shallow warm air and omits
  ice, terrain, radiation and regional forcing. It cannot forecast weather.

## Electricity, magnetic fields and light

```sh
physis simulate plates --volts 5 --gap 0.01
physis simulate wave --index 1.5 --steps 100 --csv pulse.csv
physis run examples/simulation/wave.phys --backend gpu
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
  Both the CPU `Yee` and GPU `YeeSolver` Rust APIs accept 1D, 2D and
  3D grids with spatially varying lossless nonmagnetic dielectrics.
  Waves wrap around. The CPU version also supports imposed currents.
  `simulate` defaults to CPU. `run` defaults to automatic selection.
  Request `--backend cpu` for reproducible CPU runs or `--backend gpu`
  to require a compatible device. Software Vulkan adapters also count.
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
cargo test --locked -p physis-cli --test experiments --test experiment_modules
cargo test --locked -p physis-gpu --test em
cargo doc --no-deps -p physis-sim
```

The [numerical tests](../crates/physis-sim/tests) compare against analytic
impacts, free fall, the Sod shock tube, a charged slab, electromagnetic
waves and Snell's law. They also check water and energy budgets. For new
scenes, repeat at a finer resolution and shorter time step. Conservation
alone cannot establish whether a particular splash or cloud shape is accurate.
