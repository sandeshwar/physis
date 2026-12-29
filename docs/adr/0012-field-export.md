# 0012: Field export outside the language core

## Context

Blueprint 4.2 is explicit that Physis is not a renderer: "Physis outputs
physical state streams (fields, meshes, particles) to external renderers or
analysis tools." A solver run that ends with a printed conservation report
proves the arithmetic but not the physics — nobody can see where the heat went.
The first step towards the blueprint's claim is therefore the smallest useful
seam: take a `Scalar2D` and write it where ParaView or an image viewer can open
it.

The source of truth for the data is `physis-discir`, which stores every field
with a one-cell ghost ring, a cell/face `Location`, and a uniform
`Grid2D`. Export must not change that layout, must not acquire physics, and
must not pull a new dependency into the workspace (ADR 0004 keeps each stage's
dependency tree minimal, and the workspace forbids `unsafe`).

Scope notes:

- The first cut exported 2D fields only, because `physis-discir` had no
  `Scalar3D` at the time. It now has `Grid3D`, `Scalar3D`, `Vector3D` and
  `FaceVector3D`, so this ADR is extended (not replaced) with a 3D path, a
  multi-array vector path and a time-series index.
- The CLI uses this crate for scalar snapshots and time series. The solver
  still owns the field layout and the times at which samples are available.

## Decision

Add `crates/physis-io`, depending only on `physis-discir`, with four modules.

### 1. VTK XML `ImageData` (`.vti`) writer and reader (`src/vti.rs`)

`VtiImage::from_scalar(&Scalar2D, name)` lays the field out on *its own sample
positions* as point data over a uniform lattice:

| Attribute | Value |
| --- | --- |
| `VTKFile type` | `ImageData`, `version="1.0"` |
| `byte_order` | `LittleEndian` |
| `header_type` | `UInt64` (8-byte block length prefix) |
| `WholeExtent` / `Piece Extent` | `0 nx-1 0 ny-1 0 0` |
| `Origin` | first sample position: `x0 + dx/2, y0 + dy/2` for cell data; `x0, y0 + dy/2` for `x` faces; `x0 + dx/2, y0` for `y` faces |
| `Spacing` | `dx dy 1` |
| `PointData/Scalars`, `DataArray/Name` | caller-supplied array name (XML-escaped) |
| `DataArray` | `type="Float64" NumberOfComponents="1" format="appended" offset="0"` |
| Appended block | `_` marker, `u64` little-endian byte count, then `f64` values little-endian, `i` fastest |

Placing cell values at cell *centres* (rather than at the grid corners with
`Extent 0 nx 0 ny`) keeps the geometry the solver actually used: a 4×3 grid
becomes a 4×3 lattice, and `Origin + i * Spacing` is exactly
`grid.cell_center(i, 0)`. The cost is that the image is half a cell narrower
than the physical domain; nudging the lattice to the corners would blur where
the values came from. Face fields are exported at their face positions so the
same rule holds for staggered data.

The reader parses the header fields this writer emits and returns the same
`VtiImage`, so a test can assert the payload is bit-identical. It rejects a
missing attribute, an `Extent`/`WholeExtent` mismatch, a non-`Float64` array, a
non-little-endian file, and a payload whose length disagrees with the extent.
Anything else a `.vti` may legally contain (compression, binary base64, other
array types) is out of scope and reported as malformed.

### 2. Three-dimensional scalars

`VtiImage::from_scalar3d(&Scalar3D, name)` reuses the same `VtiImage` type and
the same two-dimensional API (`from_scalar`, `write`, `to_bytes`,
`from_bytes`, `read_vti`); only a new constructor is added. The lattice comes
from the field's `Grid3D` and `Location3D`:

| Attribute | Value |
| --- | --- |
| `WholeExtent` / `Piece Extent` | `0 nx-1 0 ny-1 0 nz-1` |
| `Origin` | sample `(0, 0, 0)`: cell centres offset by half a cell on all three axes, faces on their own grid lines |
| `Spacing` | the true `dx dy dz`, never `1 1 1` |

The payload is `nx * ny * nz` `f64`s in `i`-fastest, then `j`, then `k` order
— VTK's point order for `ImageData`. A 4×3×2 field over `[0,2]×[0,3]×[0,1]`
therefore writes `WholeExtent="0 3 0 2 0 1"`,
`Origin="0.25 0.5 0.25"` and `Spacing="0.5 1 0.5"`, and the existing reader
returns it bit-for-bit. Face families (`Location3D::XFace` and friends) shift
only the axis they are normal to, exactly as in 2D.

### 3. Vector fields

`VtiFrame` is the multi-array sibling of `VtiImage`: shared
`extent`/`origin`/`spacing` plus a list of `VtiField { name, components,
values }`. Two constructors exist:

- `VtiFrame::from_vector3d(&Vector3D, "velocity")` writes the velocity as a
  `DataArray type="Float64" NumberOfComponents="3"` and its magnitude as a
  second scalar array named `velocity_magnitude`. `Vectors="velocity"` and
  `Scalars="velocity_magnitude"` make a viewer open on the magnitude while
  still offering the arrow field.
- `VtiFrame::from_vector2d(&Vector2D, "velocity")` writes the same shape with
  `w = 0`: VTK `ImageData` is three-dimensional even for a one-cell-deep slab,
  so the third component is present rather than a `NumberOfComponents="2"`
  special case.

Values are component-fastest per point: `u, v, w` for point 0, then point 1,
and so on, with points in the same `i`-fastest order as the scalar writer.
Each array has its own little-endian `UInt64` payload length followed by the
raw values. Its `offset` counts bytes from immediately after the `_` marker to
that array’s length prefix. The second array starts at `8 + 24 · point_count`.
`VtiFrame::from_bytes` also reads older Physis frames with one shared length
prefix.

Staggered velocities (`FaceVector3D`) are not exported yet: their components
live on different face families, and flattening them to cell-centred point
data needs an interpolation policy that belongs with the solver, not the
format writer.

### 4. Time series (`.pvd`)

`Pvd` writes the ParaView collection format:

```text
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
    <DataSet timestep="0" group="" part="0" file="frame-0000.vti"/>
  </Collection>
</VTKFile>
```

The writer only *indexes* frames. The caller writes the `.vti` files (through
`VtiImage`/`VtiFrame`) and hands the writer `(time, path)` pairs, so the crate
invents no naming scheme and never touches frame payloads. Frames keep their
insertion order, times are written in shortest round-trip form, and paths are
XML-escaped. Unlike the `.vti` container — whose raw appended block is binary
and therefore not byte-wise well-formed XML — the `.pvd` is plain text and
parses with any XML parser.

`SeriesWriter::create(dir, "series.pvd")` is the incremental form used by a
run: `add_frame(time, path)` appends the frame, rewrites the `.pvd`
by replacing the index with a complete temporary file, and stores frame paths
relative to the collection’s own directory when the frame lives under the
series directory. This keeps nested collections movable. Duplicate timestamps are
compared by exact bit pattern and rejected with `PvdError::DuplicateTime`;
NaN/infinite times are rejected with `PvdError::NonFiniteTime`. If the rewrite
fails, the frame is not recorded, so the in-memory list never claims a frame
the file lacks. A crashed run therefore leaves a valid collection for the
frames written so far.

### 5. PNG heatmap with a dependency-free encoder (`src/png.rs`, `src/heatmap.rs`)

The encoder writes the PNG signature, `IHDR` (8-bit, colour type 6 = RGBA, no
interlace), one or more `IDAT` chunks holding a zlib stream made entirely of
**stored** deflate blocks, and `IEND`. Each block is `BFINAL/LEN/NLEN/raw bytes` with
`LEN ^ NLEN == 0xFFFF`; rows carry filter byte `0`. CRC-32 is computed over
each chunk type and body; Adler-32 over the unfiltered scanlines, as zlib
requires. Stored blocks mean no Huffman code, no match finder, and a stream
that a test can decode byte-for-byte — exactly the trade this snapshot format
wants. The deflate overhead is 5 bytes per 65535-byte block (~0.008 %).

The colour table is the canonical 256-entry *inferno* LUT in `src/heatmap.rs`
(`INFERNO`, sRGB bytes from the CC0 matplotlib `mpl-colormaps` data; `RAMP`
is an alias for the same `[[u8; 3]; 256]`). `ramp_color` maps `t` to
`round(t * 255)`; the endpoints are `(0,0,4)` and `(252,255,164)`, and
relative luminance rises strictly across all 256 entries. This replaces the
earlier five-stop plasma/inferno hybrid. The field minimum maps to 0 and its
maximum to 1 (`HeatmapOptions::with_range` pins a shared scale for animation
frames); a constant field or zero-width range maps to the midpoint (0.5);
non-finite samples are transparent (alpha 0). Resampling defaults to
`Sampling::Auto`: when the output is smaller than the grid along either axis,
each pixel is the area-weighted mean of the finite cells it covers
(minification); otherwise samples are taken at pixel centres.
`Sampling::Nearest` and `Sampling::AreaAverage` force one mode. Rows are
flipped so `+y` points up.

`render_heatmap_figure` (with `FigureOptions`) adds the CLI legend: the
field is fitted into the outer canvas at its physical aspect ratio
(`dx * nx` by `dy * ny`) with transparent letterbox padding, a 12-pixel
inferno colourbar on the right is labelled with the range minimum, midpoint and
maximum, physical-coordinate x/y ticks are drawn at the start, middle and end,
and the uppercase field name is the title. Without an explicit size the longer
plot edge is 512 pixels plus legend margins; a canvas too small for readable
labels falls back to a plain aspect-fitted heatmap without a legend.

### 6. Round-trip and structure tests

- `vti::tests::four_by_three_round_trips_bit_for_bit` — a known 2D 4×3 field is
  written, re-read, and compared with `f64::to_bits` per value plus extent,
  origin and spacing.
- `vti::tests::three_d_non_cubic_round_trips_bit_for_bit` — the same for a
  4×3×2 grid over `[0,2]×[0,3]×[0,1]` (`dx = 0.5`, `dy = 1`, `dz = 0.5`);
  asserts `WholeExtent="0 3 0 2 0 1"` and every payload value by bits.
- `vti::tests::three_d_face_field_keeps_its_origin` — a `ZFace` field gets
  `nz + 1` samples and starts on the `z0` grid line.
- `vti::tests::vector_frame_writes_u_v_w_component_order` — a 3×2×2 velocity
  with `u = i`, `v = 10 + j`, `w = 100 + k` is written; the test then decodes
  the appended block *independently of the crate reader* and checks the
  `u, v, w` ordering of every point and the magnitude array, plus the
  `NumberOfComponents` and `Vectors`/`Scalars` attributes.
- `vti::tests::two_d_velocity_gets_a_zero_z_component` — a `Vector2D` keeps
  `u, v` and writes `w = 0`, with the 2D lattice geometry.
- `vti::tests::header_matches_the_spec_fields` — every attribute in the table
  above is asserted present in the emitted header.
- `pvd::tests::collection_round_trips_frame_times_in_order` — a hand-built
  collection is written, parsed back, and its times compared in order.
- `pvd::tests::duplicate_timestamp_is_a_typed_error` — pushing `0.25` twice
  returns `PvdError::DuplicateTime(0.25)` and leaves one frame.
- `pvd::tests::series_writer_indexes_frames_relative_to_the_directory` — a
  `SeriesWriter` records three frames with relative paths, rejects the
  repeated time, and the file on disk parses back equal.
- `png::tests::png_structure_and_pixels_decode_back` — decodes the zlib stream
  (FCHECK, LEN/NLEN complement, Adler-32) and every chunk CRC, then compares
  the unfiltered RGBA rows to the source image.
- `heatmap::tests::inferno_lut_has_256_entries_and_canonical_endpoints` —
  256 entries, `(0,0,4)`/`(252,255,164)` endpoints, midpoint, clamping and
  NaN-to-midpoint behaviour.
- `heatmap::tests::inferno_luminance_is_strictly_monotone` — relative
  luminance rises for every one of the 256 entries.
- `heatmap::tests::known_value_lands_on_expected_pixel` — a min/mid/max field
  at 3×1 yields the three ramp stops at the matching pixels.
- `heatmap::tests::downsampling_area_averages_and_nearest_is_opt_in` — a
  4→2 ramp area-averages to the midpoint by default while explicit nearest
  picks the cell-centre values; further tests cover extreme finite ranges,
  NaN skipping, transparency, the constant-field midpoint, row order, fixed
  ranges, zero-size rejection, physical-aspect figures with a colourbar and
  the small-canvas fallback.
- `tests/export.rs` — writes a 64×64 Gaussian hot spot as `.vti` and PNG
  (64×64 native and 512×512 scaled), re-reads the `.vti` from disk, and checks
  the PNG header dimensions; a public-API test checks the 256-entry monotone
  ramp, default area-averaging versus nearest, and a 2:1 physical-aspect
  figure with a separate colourbar run. It also measures a 64³ scalar frame,
  a 10-frame series and a 64³ velocity frame, and re-reads the series index.

Measured file sizes for that 64×64 hot spot (an `exp(-r²/2σ²)` bump, σ = 0.08,
on `[0,1]²`):

| File | Size |
| --- | --- |
| `hotspot.vti` (64×64 `Float64`) | **33,282 bytes** (32,768 payload + 514 header/marker) |
| `hotspot-64.png` (64×64 RGBA) | **16,516 bytes** |
| `hotspot-512.png` (512×512 RGBA, nearest-neighbour) | **1,049,236 bytes** |

The PNG size is close to `width × height × 4 + height` (16,448 and 1,048,576
bytes respectively) plus the stored-block and chunk overhead, as expected;
the stored-deflate output does not depend on the colour values. Annotated
figures are larger because they add margins and the legend (the default
hot-sphere CLI figure is 606×564 pixels, 1,367,868 bytes).

### Measured growth for 3D frames and a series

Measured by `tests/export.rs` on the same machine, from uncompressed appended
`f64` data:

| File | Size |
| --- | --- |
| `frame-64³.vti` (one `Float64` array) | **2,097,683 bytes** (2,097,152 payload + 531 header/marker) |
| `series.pvd` (10 frames) | **839 bytes** (83.9 bytes per `<DataSet>` line) |
| 10-frame series (10 × frame + index) | **20,977,669 bytes** |
| `velocity-64³.vti` (3-component velocity + magnitude) | **8,389,290 bytes** (6,291,456 + 2,097,152 payload + 682 header/marker) |

So a scalar 3D frame costs exactly `8 · nx · ny · nz` bytes plus ~530 bytes of
fixed header: **~2.0 MiB per 64³ frame**, and a 10-frame run is **~20.0 MiB**
because the `.pvd` index is negligible. A velocity frame costs `32 · nx · ny ·
nz` bytes (four `f64`s per point: three components and the magnitude), i.e.
four times a scalar frame. Nothing is compressed; see *Deferred*.

## How callers use it

```rust
use physis_io::{
    FigureOptions, HeatmapOptions, SeriesWriter, VtiFrame, VtiImage, render_heatmap,
    render_heatmap_figure, write_png,
};

VtiImage::from_scalar(&temperature, "temperature").write("step-0100.vti")?;
VtiImage::from_scalar3d(&tank3d, "temperature").write("frame-0100.vti")?;
VtiFrame::from_vector3d(&velocity, "velocity").write("velocity-0100.vti")?;
write_png(
    &render_heatmap(&temperature, &HeatmapOptions::new(512, 512))?,
    "step-0100.png",
)?;
// Annotated CLI-style figure at physical aspect with axes and a colourbar:
write_png(
    &render_heatmap_figure(
        &temperature,
        &FigureOptions::new("temperature").with_size(800, 500),
    )?,
    "step-0100-figure.png",
)?;

// The caller writes each frame; the writer only indexes it.
let mut series = SeriesWriter::create("out", "series.pvd")?;
series.add_frame(time, "out/frame-0100.vti")?;
```

`physis run` writes the final scalar field with `--vti <path>` for both 2D and
3D runs. For a 2D field, `--png <path>` writes the annotated figure
(`render_heatmap_figure`, field name as title) at the grid's physical aspect
ratio; `--png-size WxH` sets the outer canvas size (default: a 512-pixel plot
plus legend margins). Non-square domains keep their aspect and leftover canvas
is transparent; minification area-averages by default; a canvas too small for
labels falls back to an aspect-fitted heatmap. `--field NAME` selects the
scalar; 3D runs reject `--png` and `--png-size` requires `--png`.

`--pvd <dir>` writes `series.pvd` and `frame-0000.vti` in that directory.
The default series contains the final frame. With `--pvd-every N`, the CLI
also records every Nth step at the run's actual simulation time and avoids
duplicating a final frame already recorded at that time. Export paths must
be distinct from the source module and each other. The CLI checks the index
and first frame before creating the collection, then checks subsequent frame
names as they are generated. Velocity frames are available through
`VtiFrame` in the Rust API.

## Alternatives rejected

- **VTK legacy ASCII (`.vtk`)**: trivially written but lossy for `f64` (shortest
  `%g` output or fixed precision), slower to parse, and ParaView's modern path
  is the XML format. A bit-identical round trip would not be provable.
- **Base64/ASCII-encoded `DataArray`**: no binary framing, but 33 % larger and
  an extra codec; uncompressed appended data is simpler and matches what VTK
  writes for `format="appended"`.
- **Compressed `.vti` (`encoding="appended"` with `zlib`)**: needs a deflate
  compressor, i.e. an external dependency for a format we can already write
  uncompressed. Deferred.
- **A PNG crate (`png`, `image`)**: brings a dependency tree into a workspace
  that deliberately keeps third-party crates to `clap` and `wgpu`, for a
  feature whose output is 1 MB worst case. The stored-block encoder is ~60
  lines and is exercised by a real decoder (`zlib.decompress`) in review.
- **Putting exporters in `physis-discir`**: would make the numerical core know
  about file formats and viewer conventions, and would force every solver
  consumer to pull the IO code. Blueprint 4.2 puts state streams at the edge,
  not in the core.
- **Writing ASCII PPM instead of PNG**: no dependency, but most viewers and
  issue trackers do not display PPM; PNG is the lowest common denominator that
  still no-deps.

## Consequences

- A solver run can now be inspected: `.vti` for field values and geometry
  (2D or 3D), a `.vti` velocity frame with a magnitude for colouring, a `.pvd`
  index for animation, and PNG for a quick look in a report or PR.
- PNG output uses a canonical, luminance-monotone 256-entry inferno LUT and
  defaults to an annotated, physical-aspect figure with axes and a colourbar;
  `render_heatmap`/`HeatmapOptions` remain for raw RGBA snapshots and pinned
  colour ranges.
- The `.vti` writer covers `Scalar2D` and `Scalar3D` on the same lattice rules,
  so a 2D snapshot is the `nz = 1` case of the 3D one; the 2D constructors and
  reader behaviour are unchanged.
- Frame size is predictable and linear: `8 · nx · ny · nz` bytes per scalar
  array and four `f64`s per point for a velocity-plus-magnitude frame. A 10×
  64³ scalar series is ~20 MiB, so compression becomes worthwhile before very
  long 3D runs.
- The reader understands exactly what the writers emit. It is a round-trip and
  regression tool, not a general `.vti` loader; consuming third-party `.vti`
  files (compressed or base64) needs a real XML/byte parser later.
- Deferred:
  - **Compressed appended data** (`zlib`/`lz4`): the 64³ frames here are 2 MiB
    each and a 10-frame series is 20 MiB uncompressed. That is fine for a
    snapshot, not for a long 3D run. Needs a real deflate compressor, i.e. an
    external dependency or a much larger hand-written encoder than the stored
    blocks the PNG path uses.
  - **Staggered velocity export**: `FaceVector3D` components live on three
    different face lattices. A cell-centred point-data velocity needs an
    interpolation scheme (simple averaging vs. face-to-cell projection with
    the solver's boundary rules), which is a solver decision rather than a
    format one.
  - **General `.vti` reading**: compression, `binary`/`ascii` encodings,
    `Float32`, multi-piece and multi-block files are reported as malformed.
  - **Partitioned / multi-block series**: `.pvd` supports several
    `<DataSet>` rows per timestep with distinct `part`/`group` values for
    parallel runs. The writer emits one part per frame; adding partitions is
    mechanical once a run produces them.
  - **GPU-side readback paths**: `physis-gpu` holds `f32`/double-single planes
    on the device. Exporting straight from those (without a round trip through
    the CPU solver) needs a device-to-host readback API and a precision policy
    for double-single pairs; that belongs with the GPU backend, not here.
