# Visualisation primitives and scientific dataset formats

Two `physis-io` layers that post-process plain fields: visualisation
primitives (volume ray marching, streamlines, sections, uncertainty
overlays) and scientific dataset exporters (XDMF sidecars, a Zarr-like
store, `.npy`). Both are library-level pure computation on slices — no
interactive window, no video export. The interactive collision studio
is unchanged and separate (see [studio](studio.md)); rendering stays
outside the solvers.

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

### HDF5 and NetCDF are honestly unavailable

`write_hdf5` and `write_netcdf_classic` return
`FormatError::UnsupportedBackend` without creating any file. No HDF5
or NetCDF library is linked by this crate, and the module never fakes
a binary container by writing some other format under a `.h5` or
`.nc` name. The version-compatibility policy for adding such a
backend: (1) the external library is an optional Cargo feature so the
default build stays dependency-free (`std` only here); (2) the
feature ships a committed golden reference file with the tool/library
versions that produced it, tested byte-for-byte where deterministic
or by re-reading with the reference library; (3) without the feature,
opening the backend fails with the same explicit
`UnsupportedBackend` error naming the feature; (4) the supported
library version range is recorded with the reference case and bumped
only together with a new golden file. PETSc, SUNDIALS, FMI and MPI
adapters are solver-coupling concerns, not dataset export, and remain
out of scope here.

`physis inspect <dir>` reads a Zarr directory (one containing
`zarr.json`) at the CLI level; see [validation](validation.md).

## Reproduce

```sh
cargo test --locked -p physis-io --lib viz
cargo test --locked -p physis-io --lib formats
```
