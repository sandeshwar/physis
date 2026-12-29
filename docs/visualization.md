# Visualisation primitives and scientific dataset formats

Two `physis-io` layers that post-process plain fields: visualisation
primitives (volume ray marching, streamlines, sections, uncertainty
overlays) and scientific dataset exporters (XDMF sidecars, a Zarr-like
store, `.npy`), plus an optional ffmpeg-backed MP4 video export. The
primitives and dataset exporters are library-level pure computation on
slices — no interactive window. The interactive collision studio is
separate (see [studio](studio.md), including its Export video button
which uses the same ffmpeg pipeline); rendering stays outside the
solvers.

## Visualisation primitives (`physis-io::viz`)

Indexing convention throughout: 3D fields are
`field[(k * ny + j) * nx + i]` with `dims = [nx, ny, nz]` (x fastest,
then y, then z); 2D fields are `field[j * nx + i]`. Length/dimension
mismatches are `VizError::DimensionMismatch`; an out-of-range section
index is `VizError::OutOfRange`.

### Ray marching — `raymarch_volume`

Emission-absorption volume rendering of a 3D density field in the unit
box `[0, 1]^3`: orthographic rays parallel to the view direction
(camera placed by azimuth/elevation from the box centre), trilinearly
sampled density as the absorption coefficient, white emission.
Measured check: for uniform density the centre pixel matches the
analytic transmittance to the six printed decimals in the test
(`raymarch_uniform_centre_matches_analytic`, measured and analytic
values printed at 6 decimal places); zero density renders all-zero.
Limits: single scattering-free emission-absorption model, no transfer
function beyond the caller's density scaling, box-normalised geometry
(aspect and physical units are the caller's responsibility).

### Streamlines — `streamlines`

Streamlines of a 2D velocity grid spanning the unit square `[0, 1]^2`
(samples at `i / (nx - 1)`, `j / (ny - 1)`; a single sample along an
axis is constant along it), integrated from caller-supplied seeds;
returned points are in world coordinates on that square. Uniform-flow
and source/sink cases are the tested fixtures. 3D streamlines are not
provided.

### Sections — `section`, `section_x/y/z`

Axis-aligned planar slices of a 3D field by index
(`Axis::X/Y/Z`), returned as flat 2D arrays. A section is exact grid
data — no interpolation — so its meaning is exactly the sampled plane.

### Uncertainty overlays — `uncertainty_alpha`, `render_uncertainty_rgba`, `uncertainty_band_png`

`uncertainty_alpha` maps a per-point standard-deviation field to
alpha values; `render_uncertainty_rgba` composites a mean field with
that uncertainty (e.g. as band/alpha modulation) into an RGBA image;
`uncertainty_band_png` writes a band visualisation directly. The
overlay displays the caller's uncertainty field; it does not estimate
one — uncertainty propagation lives in
[validation](validation.md) (`physis-validation::uq`).

## Scientific dataset formats (`physis-io::formats`)

The exporters serialise plain `FieldData` arrays (a name, three
extents, a row-major payload, x fastest — the layout the `.vti` writer
emits) into dataset formats other programs open. Writers check
`values.len() == nx * ny * nz` before touching the filesystem and
report a mismatch as `FormatError::InvalidInput` instead of writing a
truncated payload. No physics and no filesystem policy live here.

- **XDMF subset — `write_xdmf`:** one raw little-endian `f64` binary
  per field (`<name>.bin`) plus one `fields.xdmf` XML file whose
  `DataItem` elements carry `Dimensions`, `NumberOfElements` and the
  binary file name. Coordinates are not emitted because `FieldData`
  carries none: this is a documented subset of XDMF, not a full
  geometry description.
- **Zarr-like store — `write_zarr_store`:** a directory store with a
  root `zarr.json` (`zarr_format` 2 metadata: per-array `shape`,
  `dtype` `<f8`, `chunks`, C `order`), one subdirectory per array
  holding a `.zarray` JSON file, and a single chunk file `0.0.0.npy`
  per array. Chunk contents are minimal NumPy `.npy` v1.0 files for
  the whole array: **no chunk splitting, compression or sharding**
  yet, however large the array is.
- **NumPy `.npy` subset — `write_npy_value`, `read_npy_header`,
  `parse_npy`:** a reusable writer and minimal reader (C order, `<f8`
  only).
- **NetCDF Classic (CDF-1) — `write_netcdf_classic`,
  `read_netcdf_classic`, `netcdf_available()`:** pure-`std` subset
  writer/reader, always available (next sections).
- **HDF5 (linked, feature-gated) — `write_hdf5`, `hdf5_available()`:**
  real system-library writer under `--features hdf5`; without the
  feature an honest `UnsupportedBackend` (next section).

### NetCDF Classic is real (pure-`std` CDF-1 subset)

`write_netcdf_classic` / `read_netcdf_classic` are a pure-`std` NetCDF
Classic (CDF-1) writer and reader needing no external library, and
`netcdf_available()` returns `true` in every build. The documented
subset: every variable is `NC_DOUBLE` with fixed (never
unlimited/record) dimensions, `numrecs` 0 and no attributes; trailing
singleton extents are trimmed (`[nx, ny, 1]` is 2D, `[nx, 1, 1]` is 1D,
`[1, 1, 1]` a scalar) with shared dimensions named
`x_dim_<size>` / `y_dim_<size>` / `z_dim_<size>`. The reader
reconstructs the trimmed trailing `1`s, skips attributes, and rejects
CDF-2/5 files, unlimited dimensions, non-`NC_DOUBLE` variables and
variables with more than three dimensions. Evidence: two-field
round-trip tests in `formats`; an `ncdump -h` header cross-check runs
when `ncdump` is present and **skips honestly when it is absent**
(verified by a Python parser on the landing machine). This is a
format-level round-trip (E1, EX-16): the writer makes no physics
claim, and CDF-2/CDF-5, record dimensions, attributes and other types
remain unsupported. (The `formats.rs` module doc still describes the
pre-NetCDF availability policy in prose; the code behaviour above —
`netcdf_available() == true` — is authoritative.)

### HDF5 writing is real behind the `hdf5` feature (linked)

`write_hdf5` writes real HDF5 files through a minimal hand-written
FFI to the system HDF5 C library (`src/hdf5_link.rs`, the crate's only
`unsafe`, compiled only under `--features hdf5`), and
`hdf5_available()` reports whether that build is linked. Install
notes: a system HDF5 library must be present and linkable — the
build script (`build.rs`) links `$HDF5_DIR/lib` when `HDF5_DIR` is set
and non-empty, else `/opt/homebrew/lib` (the Homebrew prefix on macOS);
no C headers are needed at build time (the handful of entry points
are declared in Rust from the installed headers). Trailing singleton
extents trim exactly as in the NetCDF writer. **Without the feature**
`write_hdf5` returns `FormatError::UnsupportedBackend` naming the
feature and creates no file — the crate never fakes an HDF5 container
under a `.h5` name, and the default build stays dependency-free.
Evidence: with the feature, two datasets (`temperature` 4x3,
`pressure` 2x2x2) write successfully, the file starts with the HDF5
magic bytes `\x89HDF\r\n\x1a\n`, and `h5dump -H` (when installed)
sees both datasets — format-level E1 (EX-17), strengthened by the
external-tool check but making no physics claim. There is no HDF5
reader. PETSc, SUNDIALS, FMI and MPI adapters are solver-coupling
concerns, not dataset export, and remain out of scope here.

`physis inspect <dir>` reads a Zarr directory (one containing
`zarr.json`) at the CLI level; see [validation](validation.md).


## Video export (MP4 via ffmpeg)

API in `physis-io::viz`: `ffmpeg_available()`,
`encode_video_mp4(frame_paths, fps, output)`,
`encode_video_from_images(frames, fps, output, scratch)`, and
`VideoError::{DimensionMismatch, FfmpegUnavailable, FfmpegFailed, Io}`.

Pipeline: frames are handed to the external `ffmpeg` binary (invoked
through `std::process::Command` only — no ffmpeg dependency at compile
time or link time) with the **concat demuxer**: a temporary list file
written beside the output names each frame by absolute path plus a
`duration 1/fps` directive, with the last frame repeated so its
duration is honoured, and the list is removed again whether encoding
succeeds or fails. Encoding is H.264 (`libx264`), `yuv420p`, `crf 18`,
at the caller's `fps`, with odd frame sizes padded up to even
dimensions (`yuv420p` requires them); a successful run is verified to
have produced a non-empty output file. `encode_video_from_images`
first writes each in-memory frame as `frameNNNN.png` in the caller's
scratch directory (all frames must share one size) and then encodes
those files; the scratch PNGs are left for the caller to inspect.

Unavailable behaviour is honest, never a fake success: with no
`ffmpeg` on `PATH`, `ffmpeg_available()` returns `false` (it probes
`ffmpeg -version`) and the encoders return
`VideoError::FfmpegUnavailable` before touching any frame. An empty
frame list, a non-positive/non-finite `fps`, or mismatched frame sizes
are `DimensionMismatch`; a missing frame is an `Io` error (resolved up
front, not an opaque ffmpeg failure); ffmpeg exiting non-zero, or
exiting cleanly with no/empty output, is `FfmpegFailed` carrying the
exit status and captured stderr. The studio's Export video button and
`studio.py --export-video` CLI use the same pipeline (see
[studio](studio.md#editing-scenes)).

Evidence: eight 64x48 gradient frames encode to an MP4 (measured
~2600 bytes on the landing machine; the test asserts >1000 bytes and
that no `.concat-` list is left behind), skipping cleanly when ffmpeg
is unavailable; empty/missing-frame, invalid-fps and mismatched-size
inputs error as above, and `ffmpeg_available()` matches an independent
`ffmpeg -version` probe. Process-level E1 (EX-12): the encode path and
its unavailable/error behaviour, not video quality or playback.
## Reproduce

```sh
cargo test --locked -p physis-io --lib viz
cargo test --locked -p physis-io --lib formats
cargo test --locked -p physis-io --lib viz::video_tests -- --nocapture
cargo test --locked --features hdf5 -p physis-io --lib formats
```
