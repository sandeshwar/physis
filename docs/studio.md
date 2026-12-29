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

## Editing scenes

Scenes can be edited from Python, over the local server's JSON
endpoints, or in the browser page; all three paths share the same
validated operations and the same scene shape.

**Python operations (copy-on-write).** In `examples/simulation/studio.py`,
`add_body` / `remove_body` / `move_body` / `set_velocity` each return a
deep-copied new scene and never modify the caller's scene. `add_body`
accepts a `sphere` or `box` kind, a `[x, y, z]` position, an optional
velocity (default zero), a radius/half-size (default 0.2, via `radius`
or its `size` alias) and a mass (default 1); position, velocity, size
and mass are finite-number checked against the server ranges, a fixed
(mass 0) body must have zero velocity, and the 24-body cap is enforced.
`remove_body` drops rods attached to the removed body and remaps the
remaining link indices; `move_body` and `set_velocity` set one body's
position or velocity by id. `load_scene`/`save_scene` persist a scene
as validated JSON.

**Stable ids.** Every body carries a stable integer `id`. Legacy scenes
without ids are materialised in insertion order (`_ensure_ids`), and
`scene["next_id"]` only ever advances, so an id is **never reused**
after its body is deleted — deleting a body does not renumber the
survivors' ids. (This is separate from the solver-facing numbering:
`command()` still exports zero-based ids grouped by shape, spheres
before boxes, and link indices are remapped to insertion order when a
body is removed.)

**Endpoints.** `POST /edit/add`, `/edit/remove`, `/edit/move` and
`/edit/velocity` accept the same origin-checked JSON as `/run`, with a
payload of `{"scene": ..., ...}` (`kind`/`position`/`velocity`/
`radius`/`size`/`mass` for add, `id` for remove/move/velocity,
`position` for move, `velocity` for velocity); replies are
`{"scene": updated}` plus the new body's `id` for an add
(`apply_edit` in `studio.py` is the shared dispatcher). Invalid ids,
out-of-range numbers and fixed-body velocities are 400s; a wrong
origin is a 403.

**Browser editing.** The page has Add body / Delete selected controls
with kind, position (X/Y/height), radius-or-half-size and mass inputs;
per-body numeric inputs for position, size, mass and velocity; and
click-move: clicking/dragging a body on the canvas moves it
(`moveSelectedToScreen`, keeping its height, clamped to the scene
range) through the same `/edit/move` endpoint. The page numbers objects
from one in insertion order and selects by the stable id under the
hood.

**Offline fallback.** In the offline file (`--offline`, below) there is
no server: the page's `edit()` helper applies the move/velocity/add/
remove locally to the in-page scene instead of fetching, so editing
still works (a later **Save .phys** / CSV reload replays it through the
CLI). Two actions stay server-only offline and say so: **Simulate**
(disabled) and **Export video** (disabled, titled "needs the local
studio.py server and ffmpeg").

**Video export.** The page's **Export video** button captures the
canvas frame-by-frame as PNG data URLs and posts them (at 12 fps) to
`POST /edit/export-video`, which encodes them with ffmpeg and returns
the MP4 as a `studio.mp4` download. The same encoder is available
without the browser as `python3 examples/simulation/studio.py
--export-video out.mp4 --frames-dir DIR [--video-fps N]`, encoding the
`frame_0000.png, ...` files in DIR in filename order (a concat-list
fallback handles non-sequential names). Both need an `ffmpeg`
executable on PATH and fail honestly when it is missing (a
`RuntimeError` / HTTP 500, never a fake MP4); see
[visualisation](visualization.md#video-export-mp4-via-ffmpeg) for the
library pipeline.

Evidence: `test_studio` (tests incl. streamlines endpoint, `python3 -m unittest test_studio`
in `examples/simulation`) covers copy-on-write add/remove/move/velocity,
id non-reuse after delete, save/load round-trip, the live edit and
export-video endpoints, and the missing-ffmpeg error. Process-level
E1 (EX-11 for editing, EX-12 for video): functional round-trips only,
no claim about collision physics.

## Streamlines, probe and highlight (depth round 3)

**Streamlines (endpoint + canvas toggle).** `compute_streamlines(scene, seeds, dt, steps)` in `studio.py` advects seed points through a toy velocity field built from the bodies (classical RK4, mirroring `physis_io::viz::streamlines`) and is exposed at `POST /viz/streamlines` (`apply_viz_streamlines`). The page **Streamlines** checkbox fetches polylines from that endpoint (token/epoch guarded against stale replies) and overlays them on the canvas; unchecking clears them. Offline there is no endpoint and the toggle draws nothing rather than faking lines.

**Probe readout (with units).** With **Probe** ticked, clicking near a body (within 1.0 m) fills `#probe-readout` with inspection values **with units** (position m, velocity m/s, mass kg, radius/half-size m, id) in a `role="status"` region that explains itself when off. Probe is a page-side read of the in-page scene — no server call, no solver-state change.

**Alt-highlight.** Alt+click a body toggles a persistent highlight ring on it (clicking the same body again clears it); plain click still selects and click-empty/Shift+click still moves. View-only page state.

**Scene raymarch: skipped, with rationale.** No raymarched *scene* view was added: the scene schema carries bodies/rods only — **there is no density field in the scene schema** to march through. General `.npy` density fields are raymarched through the separate field-viewer endpoints below; integrating raymarching into collision scenes still needs a density-carrying scene format. Evidence: `test_studio` covers the streamlines endpoint/compute; page wiring (toggles, probe element, Alt handling) exercised by the studio tests. E1 (EX-11, updated).

## Field viewer: .npy heatmaps, field streamlines and raymarching (server-required)

General field viewing is served by `studio.py` over base64 `.npy`
payloads (usually written by `physis-io` formats), with shape/index
conventions matching `physis-io` field dims/values: 2D `(nx, ny)`,
3D `(nx, ny, nz)`, C-order with x fastest; image rows run top-to-bottom
with decreasing `j`. A pure-Python `.npy` parser (`parse_npy_bytes`)
and PNG encoder (`encode_png`) need no packages. Endpoints:

- `POST /viz/field` (`apply_viz_field`): renders a heatmap PNG (data
  URL in the JSON reply, with shape/min/max stats). 1D shapes render
  as one row; 3D shapes render their first z slice (`k = 0`, stated in
  the reply stats); values normalise by the whole-array finite
  min/max through a blue-red ramp.
- `POST /viz/field-streamlines` (`apply_viz_field_streamlines`):
  advects seeds through caller-supplied `u`/`v` `.npy` fields
  (RK4 via `compute_field_streamlines`, with the domain mapping
  documented in its docstring) and returns polylines plus shape/domain/
  stats.
- `POST /viz/raymarch` (`apply_viz_raymarch`): grayscale
  emission-absorption raymarching of a 3D density `.npy` (unit box
  `[0, 1]^3`, orthographic rays, trilinear density).
  **Honest provenance: this raymarcher is a Python implementation in
  the studio mirroring the `physis_io::viz::raymarch_volume`
  conventions** (same unit-box/camera/centre-pixel semantics) — it is
  not a call into the Rust library. Pure-Python performance is guarded:
  any dimension over 64 (over `64^3` voxels) is rejected with a
  downsample instruction; steps are bounded to 1–256.

**Server-required offline.** Field viewing needs this server running:
the offline `file://` page says so instead of parsing `.npy` in
JavaScript, and no field view is faked offline. Tests
(`test_field_endpoint_first_z_slice_stats_and_png`,
`test_field_streamlines_uniform_grid_are_straight`,
`test_raymarch_endpoint_centre_brighter_than_corner`,
`test_field_endpoint_guards`) cover the first-z-slice rendering,
uniform-field streamlines, centre-vs-corner raymarch brightness and
the guard rejections. E1 process evidence (EX-19): endpoint/function
behaviour, not rendering quality. The scene-schema raymarch remains
skipped for the rationale above; general GUI viewer polish is
remaining Phase 10 work.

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

Run `python3 examples/simulation/test_studio.py` (or
`python3 -m unittest test_studio` in `examples/simulation`) after a
release build to test command validation, body ID ordering, origin
checks, replay data, scene editing and video export from the actual
CLI. The video tests skip when ffmpeg is not on PATH.

## Library visualisation primitives (not the studio editor)

The studio above is the interactive editor/replay for collision
scenes with the server-required field viewer added above. Separately,
`physis-io` provides library-level visualisation primitives over plain
fields — volume ray marching, streamlines, axis sections and
uncertainty overlays — plus scientific dataset export (XDMF subset,
Zarr-like store, `.npy`, pure-`std` NetCDF Classic, and HDF5 writing
behind the `hdf5` feature) and an ffmpeg-backed MP4 video export (the
same encoder behind this page's Export video button). Those library
pieces are pure computations on slices with no window; see
[visualisation primitives and dataset formats](visualization.md).
