# Collision studio

Build the release CLI and start the local server with Python 3.9 or later.

```sh
cargo build --release --locked -p physis-cli
python3 examples/simulation/studio.py
```

Open the printed loopback URL. Everything runs locally. The browser needs
no third-party libraries. The server checks the request origin and accepts
numeric values for up to 24 spheres or axis-aligned cubes and 48 rods.

## Try three experiments

- **Bridge impact** starts with a falling sphere above a load supported by
  two breakable rods. Watch the orange links disappear. Change both rod
  limits to zero, click **Simulate** and compare the motion. The impulse
  threshold uses N s per internal substep. It is a simple fuse model.
- **Pendulum** hangs a moving sphere from a fixed cube using a blue,
  unbreakable rod. Change gravity and compare the period.
- **Head-on collision** sends two spheres toward each other. Reduce bounce
  and compare their speed after contact.

Click a body or use **Selected object**. Drag to orbit, scroll to zoom and
press **Fit** to frame the current positions. Use **Velocity** to show each
body's instantaneous velocity scaled to 0.2 s. **Trails** draws the last
48 sample intervals. The view uses orthographic projection and centre-depth
sorting. Check another angle if bodies appear to overlap.

**Link** connects the selected object to the chosen endpoint. Rod length
tracks the initial centre separation when editing. At least one end must be
movable. Removing a body removes its attached rods and remaps the remaining
ones. Exported IDs are zero-based and grouped by shape. The UI numbers
objects from one in insertion order.

## Read the measurements

The timeline steps through 181 samples including the initial state.
The selected speed plot uses the full replay. Kinetic energy includes
sphere spin. Cubes have locked orientation. Contact samples count the same
touching pair at multiple internal steps. **Solver + I/O** measures the
CLI wall time, including process startup and writing the CSV. This figure
excludes Python parsing and browser playback.

The CLI reports the first recorded frame showing each broken rod. Actual
breaks can occur between frames. The editor loads those events from the
server or its embedded default replay.

## Offline use

```sh
python3 examples/simulation/studio.py --offline studio.html
```

Open the generated file in a browser. **Save .phys** exports a reusable
scene, including rods and friction. To refresh the replay after offline
edits, run `physis run scene.phys --csv motion.csv` and load its CSV.
The importer checks IDs, sample times, initial positions and velocities.
Mass, geometry, forces and break events are absent from the CSV. Use the
matching file. Breakable rods appear as dashed references when event data
is missing, and command timing and contact counts remain blank.

Run `python3 examples/simulation/test_studio.py` after a release build
to test command validation, body ID ordering, origin checks and replay
data from the actual CLI.

## Library visualisation primitives (not the studio editor)

The studio above is the interactive editor/replay for collision
scenes. Separately, `physis-io` provides library-level visualisation
primitives over plain fields — volume ray marching, streamlines,
axis sections and uncertainty overlays — plus scientific dataset
export (XDMF subset, Zarr-like store, `.npy`; HDF5/NetCDF report
`UnsupportedBackend`). Those are pure computations on slices with no
window and no video export; see
[visualisation primitives and dataset formats](visualization.md).
