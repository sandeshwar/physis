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

- `physis-discir` has no `Scalar3D` or `Grid3D` on `main` at the time of
  writing, so this crate exports 2D fields only. A 3D path is mechanical once a
  3D field type exists (a third extent axis and a third spacing component), but
  there is nothing to export yet.
- Nothing else in the pipeline changes: the crate is additive, one workspace
  dependency line, and the CLI wiring is deferred to the CLI owner.

## Decision

Add `crates/physis-io`, depending only on `physis-discir`, with three modules.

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

### 2. PNG heatmap with a dependency-free encoder (`src/png.rs`, `src/heatmap.rs`)

The encoder writes the PNG signature, `IHDR` (8-bit, colour type 6 = RGBA, no
interlace), a single `IDAT` holding a zlib stream made entirely of **stored**
deflate blocks, and `IEND`. Each block is `BFINAL/LEN/NLEN/raw bytes` with
`LEN ^ NLEN == 0xFFFF`; rows carry filter byte `0`. CRC-32 is computed over
each chunk type and body; Adler-32 over the unfiltered scanlines, as zlib
requires. Stored blocks mean no Huffman code, no match finder, and a stream
that a test can decode byte-for-byte — exactly the trade this snapshot format
wants. The deflate overhead is 5 bytes per 65535-byte block (~0.008 %).

The colour ramp is documented in `src/heatmap.rs`: five sRGB stops of an
inferno-like ramp (`(13,8,135)` → `(84,2,163)` → `(187,55,84)` → `(249,142,8)`
→ `(252,255,164)`), linearly interpolated and rounded. The field minimum maps
to 0 and its maximum to 1 (`HeatmapOptions::with_range` pins a shared scale for
animation frames); a constant field maps to 0.5; non-finite samples are
transparent. Scaling is nearest-neighbour, so every output pixel is exactly one
sample's colour, and rows are flipped so `+y` points up.

### 3. Round-trip and structure tests

- `vti::tests::four_by_three_round_trips_bit_for_bit` — a known 4×3 field is
  written, re-read, and compared with `f64::to_bits` per value plus extent,
  origin and spacing.
- `vti::tests::header_matches_the_spec_fields` — every attribute in the table
  above is asserted present in the emitted header.
- `png::tests::png_structure_and_pixels_decode_back` — decodes the zlib stream
  (FCHECK, LEN/NLEN complement, Adler-32) and every chunk CRC, then compares
  the unfiltered RGBA rows to the source image.
- `heatmap::tests::known_value_lands_on_expected_pixel` — a min/mid/max field
  at 3×1 yields the three ramp stops at the matching pixels.
- `tests/export.rs` — writes a 64×64 Gaussian hot spot as `.vti` and PNG (64×64
  native and 512×512 scaled) into a temporary directory, re-reads the `.vti`
  from disk, and checks the PNG header dimensions.

Measured file sizes for that 64×64 hot spot (an `exp(-r²/2σ²)` bump, σ = 0.08,
on `[0,1]²`):

| File | Size |
| --- | --- |
| `hotspot.vti` (64×64 `Float64`) | **33,282 bytes** (32,768 payload + 514 header/marker) |
| `hotspot-64.png` (64×64 RGBA) | **16,516 bytes** |
| `hotspot-512.png` (512×512 RGBA, nearest-neighbour) | **1,049,236 bytes** |

The PNG size is close to `width × height × 4 + height` (16,448 and 1,048,576
bytes respectively) plus the stored-block and chunk overhead, as expected.

## How callers use it

```rust
use physis_io::{HeatmapOptions, VtiImage, render_heatmap, write_png};

VtiImage::from_scalar(&temperature, "temperature").write("step-0100.vti")?;
write_png(
    &render_heatmap(&temperature, &HeatmapOptions::new(512, 512))?,
    "step-0100.png",
)?;
```

For the CLI, exposing this needs one additive flag on `physis run` (for
example `--vti <path>` and `--png <path>` plus `--png-size WxH`). The lowered
`ThermalConfig`/`ReactionConfig` already produce a `Scalar2D` temperature or O₂
field in `simulate.rs`; the handler only has to keep the final field instead of
dropping it after the report and hand it to `VtiImage`/`render_heatmap`. No
change to `physis-discir` or the solver is required. That wiring is not part of
this change.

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

- A solver run can now be inspected: `.vti` for field values and geometry,
  PNG for a quick look in a report or PR.
- `physis-io` is 2D-only until `physis-discir` grows a 3D field. The `.vti`
  writer's `extent`/`origin`/`spacing` are already three-component, so that
  extension is a new constructor, not a format change.
- The reader understands exactly what the writer emits. It is a round-trip and
  regression tool, not a general `.vti` loader; consuming third-party `.vti`
  files (compressed or base64) needs a real XML/byte parser later.
- Deferred:
  - **Time series `.pvd`**: a collection index over per-step `.vti` files, which
    is what a ParaView animation actually needs. Needs a stable naming and
    metadata contract from the run loop.
  - **Compressed appended data** (`zlib`/`lz4`): the files here are small for
    2D snapshots; a 512×512 `f64` field is already 2 MB uncompressed, so this
    becomes relevant with 3D or long series.
  - **GPU-side readback paths**: `physis-gpu` holds `f32`/double-single planes
    on the device. Exporting straight from those (without a round trip through
    the CPU solver) needs a device-to-host readback API and a precision policy
    for double-single pairs; that belongs with the GPU backend, not here.
  - **Multi-array and vector fields**: a `.vti` can carry several `DataArray`s
    (velocity, pressure, temperature) in one file; the writer currently emits
    one scalar. Deferred until a run exposes more than one field per step.
