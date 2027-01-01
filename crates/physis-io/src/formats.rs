//! Dataset exporters: XDMF sidecar files and a Zarr-like store.
//!
//! This module serialises plain [`FieldData`] arrays (a name, three
//! extents and a row-major payload) into dataset formats that other
//! programs open. It is deliberately pure `std`: no `physis-discir`
//! types, no filesystem policy and no physics live here, so a caller
//! in any crate can hand over the values it already holds.
//!
//! ## Layout convention
//!
//! `FieldData.values` is row-major with `x` fastest, exactly the
//! layout the `.vti` writer in [`crate::vti`] emits (`i` fastest,
//! then `j`, then `k`). For extents `(nx, ny, nz)` the value at
//! `(i, j, k)` is at `values[(k * ny + j) * nx + i]`, and
//! `values.len()` must equal `nx * ny * nz`. Every writer checks
//! that before touching the filesystem and reports a mismatch as
//! [`FormatError::InvalidInput`] instead of panicking or writing a
//! truncated payload.
//!
//! ## Supported output
//!
//! - [`write_xdmf`]: one raw little-endian `f64` binary per field
//!   (`<name>.bin`) plus one `fields.xdmf` XML file whose `DataItem`
//!   elements carry `Dimensions`, `NumberOfElements` and the binary
//!   file name. Coordinates are not emitted because `FieldData`
//!   carries none; this is a documented subset of XDMF, not a full
//!   geometry description.
//! - [`write_zarr_store`]: a directory store with a root
//!   `zarr.json` (`zarr_format` 2 metadata: per-array `shape`,
//!   `dtype` `<f8`, `chunks` and C `order`), one subdirectory per
//!   array holding a `.zarray` JSON file, and a single chunk file
//!   `0.0.0.npy` per array. Chunk contents are minimal NumPy `.npy`
//!   v1.0 files for the whole array: there is no chunk splitting,
//!   compression or sharding yet, however large the array is.
//! - [`write_npy_value`], [`read_npy_header`] and [`parse_npy`]: a
//!   reusable writer and a minimal reader for that `.npy` subset
//!   (C order, `<f8` only).
//! - [`write_netcdf_classic`] / [`read_netcdf_classic`]: a pure-`std`
//!   NetCDF Classic (CDF-1) subset writer and reader. Every variable
//!   is `NC_DOUBLE` with fixed (never unlimited/record) dimensions,
//!   `numrecs` 0 and no attributes. Trailing singleton extents are
//!   trimmed, so `[nx, ny, 1]` is a 2D variable and `[nx, 1, 1]` a
//!   1D one (`[1, 1, 1]` is a scalar); shared dimensions are named
//!   `x_dim_<size>` / `y_dim_<size>` / `z_dim_<size>`. The reader
//!   reconstructs the trimmed trailing `1`s, skips attributes, and
//!   rejects CDF-2/5 files, unlimited dimensions, non-`NC_DOUBLE`
//!   variables and variables with more than three dimensions.
//!
//! ## Backends that are honestly unavailable
//!
//! [`write_hdf5`] does not exist yet and says so: it returns
//! [`FormatError::UnsupportedBackend`] without creating any file.
//! No HDF5 library is linked by this crate, and this module never
//! fakes a binary container by writing some other format under a
//! `.h5` name. (NetCDF Classic above needs no library: it is the
//! documented CDF-1 subset written and read here in pure `std`.)
//!
//! The version-compatibility policy for adding such a backend is:
//!
//! 1. The external library is an *optional* Cargo feature, so the
//!    default build stays dependency-free (`std` only here).
//! 2. The feature ships a *reference case*: a committed golden file
//!    (plus the tool and library versions that produced it) that
//!    the writer is tested against byte-for-byte where the format
//!    is deterministic, or by re-reading with the reference library.
//! 3. Without the feature, opening the backend fails with a
//!    missing-dependency [`FormatError::UnsupportedBackend`] error
//!    that names the feature to enable - exactly what
//!    [`write_hdf5`] does today.
//! 4. The supported library version range is recorded with the
//!    reference case and bumped only together with a new golden
//!    file, so a library upgrade cannot silently change output.
//!
//! PETSc, SUNDIALS, FMI and MPI adapters are out of scope for this
//! module: they are solver-coupling concerns, not dataset export,
//! and belong in their own optional adapters rather than here.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Why a dataset export failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatError {
    /// A filesystem or writing operation failed; the message is the
    /// underlying [`std::io::Error`] rendered as text.
    Io(String),
    /// The requested backend is not available in this build (no
    /// matching library is linked). No output file was created.
    UnsupportedBackend(String),
    /// The caller supplied fields that cannot be written as asked
    /// for (a payload length that does not match the extents, an
    /// empty or duplicated field list, an unusable field name).
    InvalidInput(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Io(message) => write!(f, "I/O error: {message}"),
            FormatError::UnsupportedBackend(message) => {
                write!(f, "unsupported backend: {message}")
            }
            FormatError::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<io::Error> for FormatError {
    fn from(error: io::Error) -> Self {
        FormatError::Io(error.to_string())
    }
}

/// One named scalar array to export.
///
/// `values[(k * ny + j) * nx + i]` is the sample at `(i, j, k)` for
/// `dims = [nx, ny, nz]`: `x` fastest, then `y`, then `z`. This is
/// the same `i`-fastest order [`crate::vti`] writes, so a field can
/// be handed to either exporter unchanged. A 2D field uses
/// `dims = [nx, ny, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldData {
    /// Array name. It becomes a file name (`<name>.bin`,
    /// `<name>/0.0.0.npy`), so it must be non-empty and contain no
    /// path separator.
    pub name: String,
    /// Extents `[nx, ny, nz]` of the array.
    pub dims: [usize; 3],
    /// Row-major payload, `dims[0] * dims[1] * dims[2]` values,
    /// `x` fastest.
    pub values: Vec<f64>,
}

impl FieldData {
    /// Builds a field, checking that the payload matches `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidInput`] for an unusable name,
    /// overflowing `dims`, or a payload length that is not the
    /// product of `dims`.
    pub fn new(
        name: impl Into<String>,
        dims: [usize; 3],
        values: Vec<f64>,
    ) -> Result<Self, FormatError> {
        let name = name.into();
        validate_name(&name)?;
        let expected = checked_product(&dims)?;
        if values.len() != expected {
            return Err(FormatError::InvalidInput(format!(
                "field {name:?} has {} values for dims {dims:?}; expected {expected} (= nx * ny * nz)",
                values.len()
            )));
        }
        Ok(Self { name, dims, values })
    }
}

/// The parsed header of a NumPy `.npy` file.
///
/// Only the subset this module writes is understood: C order and
/// little-endian `f64` (`<f8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpyHeader {
    /// Array shape, e.g. `[2, 3, 4]` for a 3D array. An empty shape
    /// is a scalar.
    pub shape: Vec<usize>,
    /// Data type descriptor, always `<f8` for a header this reader
    /// accepts.
    pub descr: String,
    /// Whether the payload is Fortran order. Always `false` here:
    /// Fortran-order files are rejected by [`read_npy_header`].
    pub fortran_order: bool,
    /// Length of the header dictionary in bytes, excluding the
    /// version-dependent preamble.
    pub header_len: usize,
    /// Offset of the first payload byte from the start of the file.
    pub data_offset: usize,
    /// `.npy` format major version (1, 2 or 3).
    pub major: u8,
    /// `.npy` format minor version.
    pub minor: u8,
}

impl NpyHeader {
    /// The shape under the name the rest of this module uses.
    pub fn dims(&self) -> &[usize] {
        &self.shape
    }

    /// Number of axes in `shape`.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total element count (the product of `shape`), or `None` if
    /// that product overflows `usize`.
    pub fn num_elements(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

/// Writes `fields` as an XDMF dataset rooted at `dir`.
///
/// Creates `dir` if needed, writes one raw little-endian `f64`
/// binary per field (`<name>.bin`, values in stored order), and
/// writes `dir/fields.xdmf`: an XML document with one uniform
/// `Grid` per field, a `Time` element carrying `time`, and an
/// `Attribute` whose `DataItem` carries `Dimensions` (`nx ny nz`),
/// `NumberOfElements` and the binary file name as its text. Field
/// names are XML-escaped in attributes and in the file-name text.
/// Returns the path of the `.xdmf` file.
///
/// All fields are validated before anything is created, so a
/// length mismatch writes nothing.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] if `fields` is empty, a
/// name is unusable or duplicated, or a payload length does not
/// match its `dims`. Propagates filesystem failures as
/// [`FormatError::Io`].
pub fn write_xdmf(dir: &Path, fields: &[FieldData], time: f64) -> Result<PathBuf, FormatError> {
    validate_fields(fields)?;
    fs::create_dir_all(dir)?;
    for field in fields {
        let mut file = fs::File::create(dir.join(format!("{}.bin", field.name)))?;
        write_f64_le(&mut file, &field.values)?;
    }
    let mut xml = String::new();
    let _ = writeln!(xml, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(xml, r#"<Xdmf Version="3.0">"#);
    let _ = writeln!(xml, "  <Domain>");
    for field in fields {
        let count = checked_product(&field.dims)?;
        let name = xml_escape(&field.name);
        let bin = xml_escape(&format!("{}.bin", field.name));
        let _ = writeln!(xml, "    <Grid Name=\"{name}\" GridType=\"Uniform\">");
        let _ = writeln!(xml, "      <Time Type=\"Single\" Value=\"{time}\"/>");
        let _ = writeln!(
            xml,
            "      <Attribute Name=\"{name}\" AttributeType=\"Scalar\" Center=\"Cell\">"
        );
        let _ = writeln!(
            xml,
            "        <DataItem Name=\"{name}\" Dimensions=\"{} {} {}\" NumberOfElements=\"{count}\" Format=\"Binary\" DataType=\"Float\" Precision=\"8\" Endian=\"Little\">{bin}</DataItem>",
            field.dims[0], field.dims[1], field.dims[2]
        );
        let _ = writeln!(xml, "      </Attribute>");
        let _ = writeln!(xml, "    </Grid>");
    }
    let _ = writeln!(xml, "  </Domain>");
    let _ = writeln!(xml, "</Xdmf>");
    let xdmf_path = dir.join("fields.xdmf");
    fs::write(&xdmf_path, xml)?;
    Ok(xdmf_path)
}

/// Writes `fields` as a Zarr-like store rooted at `dir`.
///
/// Creates `dir` if needed and writes:
///
/// - `dir/zarr.json`: root metadata with `zarr_format` 2 and, per
///   array, `shape`, `dtype` `<f8`, `chunks` (the full shape) and
///   C `order`. This is the documented simplified subset described
///   in the module docs, not a complete Zarr v2 or v3 store.
/// - `dir/.zgroup`: `{"zarr_format": 2}`.
/// - `dir/<name>/.zarray`: per-array metadata with the same
///   `shape`, `dtype`, `chunks` and `order` fields.
/// - `dir/<name>/0.0.0.npy`: the single chunk, a minimal NumPy
///   `.npy` v1.0 file (see [`write_npy_value`]) holding the whole
///   array. There is no chunk splitting yet, however large the
///   array is.
///
/// Returns `dir`. All fields are validated before anything is
/// created, so a length mismatch writes nothing.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] under the same conditions
/// as [`write_xdmf`]. Propagates filesystem failures as
/// [`FormatError::Io`].
pub fn write_zarr_store(dir: &Path, fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    validate_fields(fields)?;
    fs::create_dir_all(dir)?;
    for field in fields {
        let array_dir = dir.join(&field.name);
        fs::create_dir_all(&array_dir)?;
        let shape = json_usize_array(&field.dims);
        let mut zarray = String::new();
        let _ = writeln!(zarray, "{{");
        let _ = writeln!(zarray, "  \"chunks\": {shape},");
        let _ = writeln!(zarray, "  \"compressor\": null,");
        let _ = writeln!(zarray, "  \"dtype\": \"<f8\",");
        let _ = writeln!(zarray, "  \"fill_value\": null,");
        let _ = writeln!(zarray, "  \"order\": \"C\",");
        let _ = writeln!(zarray, "  \"shape\": {shape},");
        let _ = writeln!(zarray, "  \"zarr_format\": 2");
        let _ = writeln!(zarray, "}}");
        fs::write(array_dir.join(".zarray"), zarray)?;
        let mut chunk = fs::File::create(array_dir.join("0.0.0.npy"))?;
        write_npy_value(&mut chunk, &field.dims, &field.values)?;
    }
    let mut root = String::new();
    let _ = writeln!(root, "{{");
    let _ = writeln!(root, "  \"arrays\": {{");
    for (index, field) in fields.iter().enumerate() {
        if index > 0 {
            let _ = writeln!(root, "    }},");
        }
        let shape = json_usize_array(&field.dims);
        let name = json_string(&field.name);
        let _ = writeln!(root, "    {name}: {{");
        let _ = writeln!(root, "      \"chunks\": {shape},");
        let _ = writeln!(root, "      \"dtype\": \"<f8\",");
        let _ = writeln!(root, "      \"order\": \"C\",");
        let _ = writeln!(root, "      \"shape\": {shape}");
    }
    let _ = writeln!(root, "    }}");
    let _ = writeln!(root, "  }},");
    let _ = writeln!(root, "  \"zarr_format\": 2");
    let _ = writeln!(root, "}}");
    fs::write(dir.join("zarr.json"), root)?;
    fs::write(dir.join(".zgroup"), "{\"zarr_format\": 2}\n")?;
    Ok(dir.to_path_buf())
}

/// Writes one NumPy `.npy` v1.0 value: C-order little-endian `f64`.
///
/// The header is the minimal dictionary
/// `{'descr': '<f8', 'fortran_order': False, 'shape': (...), }`,
/// space-padded (and newline-terminated) so preamble plus header
/// is a multiple of 16 bytes, followed by the payload. `dims` may
/// have any length: `[]` is a scalar (one value, shape `()`),
/// `[n]` a vector, `[nx, ny, nz]` a 3D array stored `x` fastest.
///
/// The length check happens before any byte is written, so a
/// mismatch leaves `writer` untouched.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] if the product of `dims`
/// overflows `usize` or differs from `values.len()`. Propagates
/// writer failures as [`FormatError::Io`].
pub fn write_npy_value(
    writer: &mut dyn Write,
    dims: &[usize],
    values: &[f64],
) -> Result<(), FormatError> {
    let expected = checked_product(dims)?;
    if values.len() != expected {
        return Err(FormatError::InvalidInput(format!(
            "NumPy value length mismatch for shape {dims:?}: expected {expected} values, got {}",
            values.len()
        )));
    }
    let dict = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': {}, }}",
        npy_shape_literal(dims)
    );
    let header_len = npy_header_len(dict.len())?;
    let mut header = dict;
    header.push_str(&" ".repeat(header_len - header.len() - 1));
    header.push('\n');
    writer.write_all(&[0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0])?;
    writer.write_all(
        &u16::try_from(header_len)
            .map_err(|_| {
                FormatError::InvalidInput(format!(
                    "NumPy header of {header_len} bytes exceeds the v1.0 limit"
                ))
            })?
            .to_le_bytes(),
    )?;
    writer.write_all(header.as_bytes())?;
    write_f64_le(writer, values)
}

/// Parses the header of a `.npy` byte string.
///
/// Accepts format versions 1.0, 2.0 and 3.0, but only the subset
/// [`write_npy_value`] produces: `descr` `<f8` and
/// `fortran_order` False. The payload (if any) is not inspected;
/// use [`parse_npy`] for a full round trip.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] for a short or
/// bad-magic preamble, an unsupported version, a missing or
/// unsupported `descr` or `fortran_order`, a malformed `shape`,
/// or a truncated header.
pub fn read_npy_header(bytes: &[u8]) -> Result<NpyHeader, FormatError> {
    parse_npy_header(bytes)
}

/// Parses a whole `.npy` byte string, header plus `<f8` payload.
///
/// Returns `(shape, values)` with values decoded little-endian in
/// stored (C) order, bit-for-bit as written by [`write_npy_value`].
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] for everything
/// [`read_npy_header`] rejects, and additionally when the payload
/// byte length is not exactly eight times the element count
/// implied by the shape (truncated or trailing data is an error,
/// never silently ignored or padded).
pub fn parse_npy(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f64>), FormatError> {
    let header = parse_npy_header(bytes)?;
    let expected = header.num_elements().ok_or_else(|| {
        FormatError::InvalidInput(format!("NumPy shape {:?} overflows usize", header.shape))
    })?;
    let data = &bytes[header.data_offset..];
    if !data.len().is_multiple_of(8) || data.len() / 8 != expected {
        return Err(FormatError::InvalidInput(format!(
            "NumPy payload has {} bytes for shape {:?}; expected {} f64 values ({} bytes)",
            data.len(),
            header.shape,
            expected,
            expected.saturating_mul(8)
        )));
    }
    let mut values = Vec::with_capacity(expected);
    for chunk in data.chunks_exact(8) {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(chunk);
        values.push(f64::from_le_bytes(raw));
    }
    Ok((header.shape, values))
}

/// Whether an HDF5 library is linked and [`write_hdf5`] can work.
///
/// True only with the optional `hdf5` feature, which links the system
/// HDF5 C library (see `build.rs` in the crate root).
pub fn hdf5_available() -> bool {
    cfg!(feature = "hdf5")
}

/// Writes an HDF5 file at `path`, one dataset per field.
///
/// With the optional `hdf5` feature this links the system HDF5 C
/// library and writes each field as a native-`f64` dataset whose
/// trailing singleton extents are trimmed, matching
/// [`write_netcdf_classic`]: `[nx, ny, 1]` is a 2D dataset,
/// `[nx, 1, 1]` a 1D one and `[1, 1, 1]` a scalar. All fields are
/// validated before the file is created, so an invalid field list
/// writes nothing.
///
/// Without the feature no HDF5 library is linked, so this always
/// fails with [`FormatError::UnsupportedBackend`] and creates
/// nothing; enable the `hdf5` feature instead. Use [`write_xdmf`] or
/// [`write_zarr_store`] in that case.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] if `fields` is empty, a name
/// is unusable or duplicated, a payload length does not match its
/// `dims`, or an extent is zero. Library and filesystem failures are
/// [`FormatError::Io`] (naming the failing HDF5 call where one is
/// involved); without the `hdf5` feature every call is
/// [`FormatError::UnsupportedBackend`] (availability is checked first).
pub fn write_hdf5(path: &Path, fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    #[cfg(feature = "hdf5")]
    {
        validate_fields(fields)?;
        crate::hdf5_link::write(path, fields)
    }
    #[cfg(not(feature = "hdf5"))]
    {
        let _ = (path, fields);
        Err(FormatError::UnsupportedBackend(
            "HDF5 output is unavailable because no HDF5 library is linked; enable the optional `hdf5` feature of physis-io to link the system HDF5 library - write XDMF or Zarr instead."
                .to_string(),
        ))
    }
}

/// Whether the NetCDF Classic writer/reader can work in this build.
///
/// Always true: [`write_netcdf_classic`] / [`read_netcdf_classic`] are
/// a pure-`std` CDF-1 subset needing no external library.
pub fn netcdf_available() -> bool {
    true
}

/// Writes `fields` as a NetCDF Classic (CDF-1) file at `path` and
/// returns `path`.
///
/// Subset written, per the NetCDF Classic Format Specification:
/// magic `CDF\x01`, `numrecs` 0 (there is no unlimited dimension),
/// a dimension list, an absent global-attribute list, and a
/// variable list in which every variable is `NC_DOUBLE` (type 6)
/// with an absent attribute list, its padded `vsize` and a 32-bit
/// `begin` offset. Names are a big-endian length followed by the
/// bytes padded with zeros to a 4-byte boundary; every other
/// header integer is big-endian. Variable data follows the header
/// contiguously, each value big-endian `f64`.
///
/// Dimensions are shared across fields by (axis, size) and named
/// `x_dim_<size>`, `y_dim_<size>` or `z_dim_<size>`. Trailing
/// singleton extents are trimmed: `[nx, ny, 1]` becomes a 2D
/// variable, `[nx, 1, 1]` a 1D variable and `[1, 1, 1]` a scalar.
/// [`read_netcdf_classic`] applies the inverse reconstruction, so
/// a write/read round trip preserves names, dims and values exactly.
///
/// Parent directories are created after validation. All fields are
/// validated before anything is created, so an invalid field list
/// writes nothing.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] if `fields` is empty, a
/// name is unusable, duplicated or not a valid NetCDF name (it must
/// start with an ASCII letter or `_` and then contain only ASCII
/// letters, digits, `_`, `-`, `.` or `+`), a payload length
/// does not match its `dims`, an extent is zero (0 would mean the
/// unlimited dimension) or exceeds the CDF-1 range, a generated
/// dimension name collides with a field name, or the file would
/// exceed the 32-bit CDF-1 offset range. Propagates filesystem
/// failures as [`FormatError::Io`].
pub fn write_netcdf_classic(path: &Path, fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    validate_fields(fields)?;
    // NetCDF-specific validation and the dimension plan, all before
    // the filesystem is touched.
    let axis_names = ["x", "y", "z"];
    let mut dims: Vec<NcDim> = Vec::new();
    let mut dim_index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut var_dim_ids: Vec<Vec<usize>> = Vec::with_capacity(fields.len());
    for field in fields {
        validate_netcdf_name(&field.name)?;
        for &size in &field.dims {
            if size == 0 {
                return Err(FormatError::InvalidInput(format!(
                    "field {:?} has a zero extent in dims {:?}; a NetCDF dimension size of 0 means the unlimited dimension, which this subset does not write",
                    field.name, field.dims
                )));
            }
            if size > i32::MAX as usize {
                return Err(FormatError::InvalidInput(format!(
                    "field {:?} has extent {size} in dims {:?}, exceeding the CDF-1 dimension range",
                    field.name, field.dims
                )));
            }
        }
        let ndims = nc_effective_ndims(field.dims);
        let mut ids = Vec::with_capacity(ndims);
        for (axis, &size) in field.dims.iter().enumerate().take(ndims) {
            let id = match dim_index.get(&(axis, size)) {
                Some(&id) => id,
                None => {
                    let id = dims.len();
                    dims.push(NcDim {
                        name: format!("{}_dim_{}", axis_names[axis], size),
                        size,
                    });
                    dim_index.insert((axis, size), id);
                    id
                }
            };
            ids.push(id);
        }
        var_dim_ids.push(ids);
    }
    for dim in &dims {
        if fields.iter().any(|f| f.name == dim.name) {
            return Err(FormatError::InvalidInput(format!(
                "generated dimension name {:?} collides with a field name",
                dim.name
            )));
        }
    }
    // First pass: header size. `begin` fields are fixed-width, so
    // the header length does not depend on their values.
    let mut header_len = 16usize; // magic + numrecs + dim_list tag/count (or ABSENT)
    for dim in &dims {
        header_len = nc_checked_add(header_len, nc_name_field_len(&dim.name)?)?;
        header_len = nc_checked_add(header_len, 4)?; // dim size
    }
    header_len = nc_checked_add(header_len, 8)?; // absent gatt_list
    header_len = nc_checked_add(header_len, 8)?; // var_list tag/count
    for (field, dim_ids) in fields.iter().zip(&var_dim_ids) {
        let mut entry = nc_name_field_len(&field.name)?;
        entry = nc_checked_add(entry, 4)?; // ndims
        entry = nc_checked_add(entry, 4 * dim_ids.len())?; // dimids
        entry = nc_checked_add(entry, 8)?; // absent vatt_list
        entry = nc_checked_add(entry, 12)?; // nc_type + vsize + begin
        header_len = nc_checked_add(header_len, entry)?;
    }
    // Second pass: per-variable padded size and begin offset.
    let mut vars: Vec<NcVarPlan> = Vec::with_capacity(fields.len());
    let mut cursor = u64::try_from(header_len)
        .map_err(|_| FormatError::InvalidInput("NetCDF header size overflows u64".to_string()))?;
    for (field, dim_ids) in fields.iter().zip(&var_dim_ids) {
        let raw = u64::try_from(field.values.len())
            .map_err(|_| {
                FormatError::InvalidInput("NetCDF variable length overflows u64".to_string())
            })?
            .checked_mul(8)
            .ok_or_else(|| {
                FormatError::InvalidInput("NetCDF variable size overflows u64".to_string())
            })?;
        let padded = nc_align4_u64(raw)?;
        let vsize = u32::try_from(padded).map_err(|_| {
            FormatError::InvalidInput(format!(
                "field {:?} data of {padded} padded bytes exceeds the CDF-1 range",
                field.name
            ))
        })?;
        let begin = u32::try_from(cursor).map_err(|_| {
            FormatError::InvalidInput(
                "NetCDF data offset exceeds the 32-bit CDF-1 range".to_string(),
            )
        })?;
        vars.push(NcVarPlan {
            dim_ids: dim_ids.clone(),
            vsize,
            begin,
        });
        cursor = cursor.checked_add(padded).ok_or_else(|| {
            FormatError::InvalidInput("NetCDF file size overflows u64".to_string())
        })?;
    }
    if cursor > u64::from(u32::MAX) {
        return Err(FormatError::InvalidInput(
            "NetCDF file would exceed the 32-bit CDF-1 range".to_string(),
        ));
    }
    // Serialise the header.
    let mut header: Vec<u8> = Vec::with_capacity(header_len);
    header.extend_from_slice(b"CDF\x01");
    nc_push_u32(&mut header, 0); // numrecs: no unlimited dimension
    if dims.is_empty() {
        nc_push_i32(&mut header, 0);
        nc_push_i32(&mut header, 0);
    } else {
        nc_push_i32(&mut header, NC_DIMENSION);
        nc_push_i32(&mut header, nc_count(dims.len())?);
        for dim in &dims {
            nc_push_name(&mut header, &dim.name)?;
            nc_push_i32(&mut header, nc_count(dim.size)?);
        }
    }
    nc_push_i32(&mut header, 0); // absent gatt_list
    nc_push_i32(&mut header, 0);
    nc_push_i32(&mut header, NC_VARIABLE);
    nc_push_i32(&mut header, nc_count(vars.len())?);
    for (field, var) in fields.iter().zip(&vars) {
        nc_push_name(&mut header, &field.name)?;
        nc_push_i32(&mut header, nc_count(var.dim_ids.len())?);
        for &id in &var.dim_ids {
            nc_push_i32(&mut header, nc_count(id)?);
        }
        nc_push_i32(&mut header, 0); // absent vatt_list
        nc_push_i32(&mut header, 0);
        nc_push_i32(&mut header, NC_DOUBLE);
        nc_push_u32(&mut header, var.vsize);
        nc_push_u32(&mut header, var.begin);
    }
    if header.len() != header_len {
        return Err(FormatError::Io(format!(
            "internal NetCDF header length mismatch: planned {header_len} bytes, wrote {}",
            header.len()
        )));
    }
    // Validation is complete; only now touch the filesystem.
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::File::create(path)?;
    file.write_all(&header)?;
    for (field, var) in fields.iter().zip(&vars) {
        for value in &field.values {
            file.write_all(&value.to_be_bytes())?;
        }
        let raw = field.values.len() * 8;
        let pad = usize::try_from(var.vsize)
            .ok()
            .and_then(|vsize| vsize.checked_sub(raw))
            .unwrap_or(0);
        if pad > 0 {
            file.write_all(&vec![0u8; pad])?;
        }
    }
    Ok(path.to_path_buf())
}

/// Reads a NetCDF Classic (CDF-1) file written by
/// [`write_netcdf_classic`] (or an external writer producing the
/// same subset) back into fields.
///
/// The header is parsed in full (dimensions, global and variable
/// attributes are read and skipped) and every variable must be
/// `NC_DOUBLE` with at most three dimensions; its big-endian
/// `f64` data is decoded from its `begin` offset. Reconstructed
/// dims pad missing trailing axes with `1`: a 0D variable is
/// `[1, 1, 1]`, 1D is `[n, 1, 1]`, 2D is `[nx, ny, 1]`.
///
/// # Errors
///
/// Returns [`FormatError::Io`] if the file cannot be read, and
/// [`FormatError::InvalidInput`] for a truncated or bad-magic
/// file, a non-CDF-1 version byte, an unlimited dimension, a
/// non-`NC_DOUBLE` or more-than-3D variable, a dimension id out
/// of range, a duplicated variable name, or variable data that
/// runs past the end of the file.
pub fn read_netcdf_classic(path: &Path) -> Result<Vec<FieldData>, FormatError> {
    let bytes = fs::read(path)?;
    if bytes.len() < 4 {
        return Err(FormatError::InvalidInput(format!(
            "truncated NetCDF Classic file: {} bytes, expected at least the 4-byte magic",
            bytes.len()
        )));
    }
    if &bytes[0..3] != b"CDF" {
        return Err(FormatError::InvalidInput(
            "not a NetCDF Classic file (bad magic)".to_string(),
        ));
    }
    if bytes[3] != 1 {
        return Err(FormatError::InvalidInput(format!(
            "unsupported NetCDF Classic version byte {}; only CDF-1 (1) is supported",
            bytes[3]
        )));
    }
    let mut cur = NcCursor {
        bytes: &bytes,
        pos: 4,
    };
    let _numrecs = cur.read_u32_be("numrecs")?;
    let mut dims: Vec<usize> = Vec::new();
    match cur.read_list_header(NC_DIMENSION, "dimension list")? {
        None => {}
        Some(count) => {
            for _ in 0..count {
                let name = cur.read_name("dimension name")?;
                let size_raw = cur.read_u32_be("dimension size")?;
                if size_raw == 0 {
                    return Err(FormatError::InvalidInput(format!(
                        "unlimited dimension {name:?} is not supported by this reader (all dimensions must be fixed)"
                    )));
                }
                let size = usize::try_from(size_raw).map_err(|_| {
                    FormatError::InvalidInput(format!(
                        "dimension {name:?} size {size_raw} exceeds the supported range"
                    ))
                })?;
                dims.push(size);
            }
        }
    }
    cur.skip_attribute_list("global attribute list")?;
    struct ParsedVar {
        name: String,
        dim_ids: Vec<usize>,
        nc_type: i32,
        begin: u32,
    }
    let mut parsed: Vec<ParsedVar> = Vec::new();
    match cur.read_list_header(NC_VARIABLE, "variable list")? {
        None => {}
        Some(count) => {
            for _ in 0..count {
                let name = cur.read_name("variable name")?;
                let ndims_raw = cur.read_i32_be("variable ndims")?;
                if ndims_raw < 0 {
                    return Err(FormatError::InvalidInput(format!(
                        "variable {name:?} has negative ndims {ndims_raw}"
                    )));
                }
                let ndims = usize::try_from(ndims_raw).map_err(|_| {
                    FormatError::InvalidInput(format!(
                        "variable {name:?} ndims {ndims_raw} exceeds the supported range"
                    ))
                })?;
                let mut dim_ids = Vec::new();
                for _ in 0..ndims {
                    let id_raw = cur.read_i32_be("variable dimid")?;
                    if id_raw < 0 {
                        return Err(FormatError::InvalidInput(format!(
                            "variable {name:?} has negative dimid {id_raw}"
                        )));
                    }
                    let id = usize::try_from(id_raw).map_err(|_| {
                        FormatError::InvalidInput(format!(
                            "variable {name:?} dimid {id_raw} exceeds the supported range"
                        ))
                    })?;
                    if id >= dims.len() {
                        return Err(FormatError::InvalidInput(format!(
                            "variable {name:?} references dimid {id} but the file has {} dimensions",
                            dims.len()
                        )));
                    }
                    dim_ids.push(id);
                }
                cur.skip_attribute_list("variable attribute list")?;
                let nc_type = cur.read_i32_be("variable nc_type")?;
                let _vsize = cur.read_u32_be("variable vsize")?;
                let begin = cur.read_u32_be("variable begin")?;
                parsed.push(ParsedVar {
                    name,
                    dim_ids,
                    nc_type,
                    begin,
                });
            }
        }
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<FieldData> = Vec::with_capacity(parsed.len());
    for var in &parsed {
        if var.nc_type != NC_DOUBLE {
            return Err(FormatError::InvalidInput(format!(
                "variable {:?} has nc_type {}; only NC_DOUBLE (6) is supported by this reader",
                var.name, var.nc_type
            )));
        }
        if var.dim_ids.len() > 3 {
            return Err(FormatError::InvalidInput(format!(
                "variable {:?} has {} dimensions; at most 3 are supported",
                var.name,
                var.dim_ids.len()
            )));
        }
        validate_name(&var.name)?;
        if !seen.insert(var.name.as_str()) {
            return Err(FormatError::InvalidInput(format!(
                "duplicate variable name {:?} in NetCDF file",
                var.name
            )));
        }
        let sizes: Vec<usize> = var.dim_ids.iter().map(|&id| dims[id]).collect();
        let count = checked_product(&sizes)?;
        let byte_len = count.checked_mul(8).ok_or_else(|| {
            FormatError::InvalidInput(format!("variable {:?} data size overflows usize", var.name))
        })?;
        let begin = usize::try_from(var.begin).map_err(|_| {
            FormatError::InvalidInput(format!(
                "variable {:?} begin offset {} exceeds the supported range",
                var.name, var.begin
            ))
        })?;
        let end = begin.checked_add(byte_len).ok_or_else(|| {
            FormatError::InvalidInput(format!(
                "variable {:?} data range overflows usize",
                var.name
            ))
        })?;
        if end > bytes.len() {
            return Err(FormatError::InvalidInput(format!(
                "truncated NetCDF data for variable {:?}: {} bytes at offset {begin} but the file has {} bytes",
                var.name,
                byte_len,
                bytes.len()
            )));
        }
        let mut values = Vec::with_capacity(count);
        for chunk in bytes[begin..end].chunks_exact(8) {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(chunk);
            values.push(f64::from_be_bytes(raw));
        }
        let dims3 = match sizes.len() {
            0 => [1, 1, 1],
            1 => [sizes[0], 1, 1],
            2 => [sizes[0], sizes[1], 1],
            _ => [sizes[0], sizes[1], sizes[2]],
        };
        out.push(FieldData {
            name: var.name.clone(),
            dims: dims3,
            values,
        });
    }
    Ok(out)
}

/// Tag of a dimension list in a CDF-1 header.
const NC_DIMENSION: i32 = 10;
/// Tag of a variable list in a CDF-1 header.
const NC_VARIABLE: i32 = 11;
/// Tag of an attribute list in a CDF-1 header.
const NC_ATTRIBUTE: i32 = 12;
/// NetCDF type code for an 8-byte big-endian float.
const NC_DOUBLE: i32 = 6;

/// One dimension in a planned CDF-1 header.
struct NcDim {
    name: String,
    size: usize,
}

/// One variable's planned `vsize` and `begin` in a CDF-1 file.
struct NcVarPlan {
    dim_ids: Vec<usize>,
    vsize: u32,
    begin: u32,
}

/// Number of dimensions a field occupies after trimming trailing
/// singleton extents: `[nx, ny, 1]` is 2, `[nx, 1, 1]` is 1 and
/// `[1, 1, 1]` is a scalar (0).
fn nc_effective_ndims(dims: [usize; 3]) -> usize {
    if dims[2] != 1 {
        3
    } else if dims[1] != 1 {
        2
    } else if dims[0] != 1 {
        1
    } else {
        0
    }
}

/// Validates a field name against the NetCDF name rules used here.
fn validate_netcdf_name(name: &str) -> Result<(), FormatError> {
    let invalid = || {
        FormatError::InvalidInput(format!(
            "field name {name:?} is not a valid NetCDF name (start with an ASCII letter or '_', then ASCII letters, digits, '_', '-', '.' or '+')"
        ))
    };
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return Err(invalid()),
    }
    for ch in chars {
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '+')) {
            return Err(invalid());
        }
    }
    Ok(())
}

fn nc_checked_add(a: usize, b: usize) -> Result<usize, FormatError> {
    a.checked_add(b)
        .ok_or_else(|| FormatError::InvalidInput("NetCDF header size overflows usize".to_string()))
}

/// `len` rounded up to a multiple of 4 (CDF-1 alignment).
fn nc_align4(len: usize) -> Result<usize, FormatError> {
    let padded = len
        .checked_add(3)
        .ok_or_else(|| FormatError::InvalidInput("NetCDF length overflows usize".to_string()))?;
    Ok(padded / 4 * 4)
}

fn nc_align4_u64(len: u64) -> Result<u64, FormatError> {
    let padded = len
        .checked_add(3)
        .ok_or_else(|| FormatError::InvalidInput("NetCDF length overflows u64".to_string()))?;
    Ok(padded / 4 * 4)
}

/// Bytes a name occupies in the header: length word plus padded name.
fn nc_name_field_len(name: &str) -> Result<usize, FormatError> {
    nc_checked_add(4, nc_align4(name.len())?)
}

fn nc_count(value: usize) -> Result<i32, FormatError> {
    i32::try_from(value).map_err(|_| {
        FormatError::InvalidInput(format!("NetCDF count {value} exceeds the i32 range"))
    })
}

fn nc_push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn nc_push_i32(buf: &mut Vec<u8>, value: i32) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn nc_push_name(buf: &mut Vec<u8>, name: &str) -> Result<(), FormatError> {
    nc_push_i32(buf, nc_count(name.len())?);
    buf.extend_from_slice(name.as_bytes());
    let pad = nc_align4(name.len())? - name.len();
    buf.extend(std::iter::repeat_n(0, pad));
    Ok(())
}

/// External size in bytes of one NetCDF Classic attribute value.
fn nc_type_size(nc_type: i32) -> Result<usize, FormatError> {
    match nc_type {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(4),
        6 => Ok(8),
        other => Err(FormatError::InvalidInput(format!(
            "unknown NetCDF attribute type {other}"
        ))),
    }
}

/// Forward cursor over CDF-1 header bytes with truncation checks.
struct NcCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl NcCursor<'_> {
    fn take(&mut self, n: usize, what: &str) -> Result<&[u8], FormatError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            FormatError::InvalidInput(format!("truncated NetCDF header while reading {what}"))
        })?;
        if end > self.bytes.len() {
            return Err(FormatError::InvalidInput(format!(
                "truncated NetCDF header while reading {what}: need {n} bytes at offset {}, file has {} bytes",
                self.pos,
                self.bytes.len()
            )));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_u32_be(&mut self, what: &str) -> Result<u32, FormatError> {
        let raw = self.take(4, what)?;
        let mut buf = [0u8; 4];
        buf.copy_from_slice(raw);
        Ok(u32::from_be_bytes(buf))
    }

    fn read_i32_be(&mut self, what: &str) -> Result<i32, FormatError> {
        Ok(self.read_u32_be(what)? as i32)
    }

    fn read_name(&mut self, what: &str) -> Result<String, FormatError> {
        let len_raw = self.read_i32_be(what)?;
        if len_raw < 0 {
            return Err(FormatError::InvalidInput(format!(
                "negative NetCDF name length {len_raw} for {what}"
            )));
        }
        let len = usize::try_from(len_raw).map_err(|_| {
            FormatError::InvalidInput(format!(
                "NetCDF name length {len_raw} for {what} is too large"
            ))
        })?;
        let raw = self.take(len, what)?.to_vec();
        let pad = nc_align4(len)? - len;
        self.take(pad, what)?;
        let name = String::from_utf8(raw)
            .map_err(|_| FormatError::InvalidInput(format!("NetCDF {what} is not valid UTF-8")))?;
        if name.is_empty() {
            return Err(FormatError::InvalidInput(format!("empty NetCDF {what}")));
        }
        Ok(name)
    }

    /// Reads a tagged list header: `Ok(None)` for the ABSENT pair
    /// (0, 0), `Ok(Some(count))` for `expected_tag`.
    fn read_list_header(
        &mut self,
        expected_tag: i32,
        what: &str,
    ) -> Result<Option<usize>, FormatError> {
        let tag = self.read_i32_be(what)?;
        let count_raw = self.read_i32_be(what)?;
        if tag == 0 && count_raw == 0 {
            return Ok(None);
        }
        if tag != expected_tag || count_raw < 0 {
            return Err(FormatError::InvalidInput(format!(
                "unexpected {what} tag {tag} / count {count_raw} (expected tag {expected_tag} or the ABSENT pair 0, 0)"
            )));
        }
        let count = usize::try_from(count_raw).map_err(|_| {
            FormatError::InvalidInput(format!("{what} count {count_raw} is too large"))
        })?;
        Ok(Some(count))
    }

    /// Reads and discards one attribute list (global or variable).
    fn skip_attribute_list(&mut self, what: &str) -> Result<(), FormatError> {
        match self.read_list_header(NC_ATTRIBUTE, what)? {
            None => Ok(()),
            Some(count) => {
                for _ in 0..count {
                    self.read_name("attribute name")?;
                    let nc_type = self.read_i32_be("attribute nc_type")?;
                    let nelems = self.read_u32_be("attribute nelems")?;
                    let size = nc_type_size(nc_type)?;
                    let nbytes = usize::try_from(nelems)
                        .map_err(|_| {
                            FormatError::InvalidInput(format!(
                                "{what}: attribute element count {nelems} is too large"
                            ))
                        })?
                        .checked_mul(size)
                        .ok_or_else(|| {
                            FormatError::InvalidInput(format!(
                                "{what}: attribute size overflows usize"
                            ))
                        })?;
                    let padded = nc_align4(nbytes)?;
                    self.take(padded, "attribute values")?;
                }
                Ok(())
            }
        }
    }
}
/// Product of `dims` (1 for a scalar), with overflow as an error.
fn checked_product(dims: &[usize]) -> Result<usize, FormatError> {
    let mut product = 1usize;
    for &dim in dims {
        product = product.checked_mul(dim).ok_or_else(|| {
            FormatError::InvalidInput(format!("dimensions {dims:?} overflow usize"))
        })?;
    }
    Ok(product)
}

fn validate_name(name: &str) -> Result<(), FormatError> {
    if name.is_empty() || name == "." || name == ".." {
        return Err(FormatError::InvalidInput(format!(
            "field name {name:?} is empty or a dot path"
        )));
    }
    if name.contains('/') || name.contains('\\') || name.contains(char::from(0u8)) {
        return Err(FormatError::InvalidInput(format!(
            "field name {name:?} contains a path separator or NUL and cannot be used as a file name"
        )));
    }
    Ok(())
}

fn validate_field(field: &FieldData) -> Result<(), FormatError> {
    validate_name(&field.name)?;
    let expected = checked_product(&field.dims)?;
    if field.values.len() != expected {
        return Err(FormatError::InvalidInput(format!(
            "field {:?} has {} values for dims {:?}; expected {expected} (= nx * ny * nz)",
            field.name,
            field.values.len(),
            field.dims
        )));
    }
    Ok(())
}

fn validate_fields(fields: &[FieldData]) -> Result<(), FormatError> {
    if fields.is_empty() {
        return Err(FormatError::InvalidInput(
            "at least one field is required".to_string(),
        ));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for field in fields {
        validate_field(field)?;
        if !seen.insert(field.name.as_str()) {
            return Err(FormatError::InvalidInput(format!(
                "duplicate field name {:?}; fields would overwrite each other on disk",
                field.name
            )));
        }
    }
    Ok(())
}

/// Minimal XML escaping for attribute values and text content,
/// matching the helper in [`crate::vti`].
fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// A JSON string literal for `text` (quotes included).
fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => {
                out.push('\\');
                out.push('"');
            }
            '\\' => {
                out.push('\\');
                out.push('\\');
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch < ' ' => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// `[1, 2, 3]` for a slice of extents, as used in JSON metadata.
fn json_usize_array(values: &[usize]) -> String {
    let mut out = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&value.to_string());
    }
    out.push(']');
    out
}

/// Writes each value as eight little-endian bytes.
fn write_f64_le(writer: &mut dyn Write, values: &[f64]) -> Result<(), FormatError> {
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

/// `(2, 3, 4)`, `(3,)` or `()` as a NumPy shape literal.
fn npy_shape_literal(dims: &[usize]) -> String {
    let mut out = String::from("(");
    for (index, dim) in dims.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&dim.to_string());
    }
    if dims.len() == 1 {
        out.push(',');
    }
    out.push(')');
    out
}

/// Smallest header length `>= dict_len + 1` (the newline) that
/// aligns preamble plus header to 16 bytes, as `.npy` requires.
fn npy_header_len(dict_len: usize) -> Result<usize, FormatError> {
    let mut header_len = dict_len.checked_add(1).ok_or_else(|| {
        FormatError::InvalidInput("NumPy header length overflows usize".to_string())
    })?;
    while !(10 + header_len).is_multiple_of(16) {
        header_len += 1;
    }
    Ok(header_len)
}

fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader, FormatError> {
    const MAGIC: [u8; 6] = [0x93, b'N', b'U', b'M', b'P', b'Y'];
    if bytes.len() < 10 {
        return Err(FormatError::InvalidInput(format!(
            "truncated NumPy preamble: {} bytes, expected at least 10",
            bytes.len()
        )));
    }
    if bytes[..6] != MAGIC {
        return Err(FormatError::InvalidInput(
            "not a NumPy .npy file (bad magic)".to_string(),
        ));
    }
    let (major, minor) = (bytes[6], bytes[7]);
    let (header_len, preamble) = match major {
        1 => (
            usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
            10usize,
        ),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(FormatError::InvalidInput(format!(
                    "truncated NumPy v{major} preamble: {} bytes, expected at least 12",
                    bytes.len()
                )));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(FormatError::InvalidInput(format!(
                "unsupported NumPy format version {other}.{} (only 1.x, 2.x and 3.x)",
                minor
            )));
        }
    };
    let data_offset = preamble.checked_add(header_len).ok_or_else(|| {
        FormatError::InvalidInput("NumPy header length overflows usize".to_string())
    })?;
    if bytes.len() < data_offset {
        return Err(FormatError::InvalidInput(format!(
            "truncated NumPy header: {} bytes available, header ends at {data_offset}",
            bytes.len()
        )));
    }
    let header = std::str::from_utf8(&bytes[preamble..data_offset])
        .map_err(|_| FormatError::InvalidInput("NumPy header is not valid UTF-8".to_string()))?;
    let descr = extract_quoted_after(header, "descr").ok_or_else(|| {
        FormatError::InvalidInput("NumPy header has no 'descr' entry".to_string())
    })?;
    if descr != "<f8" {
        return Err(FormatError::InvalidInput(format!(
            "unsupported NumPy descr {descr:?}: only '<f8' (C-order little-endian f64) is supported"
        )));
    }
    let fortran_order = extract_bool_after(header, "fortran_order")?;
    if fortran_order {
        return Err(FormatError::InvalidInput(
            "Fortran-order NumPy data is not supported; expected 'fortran_order': False"
                .to_string(),
        ));
    }
    let shape = extract_shape(header)?;
    checked_product(&shape)?;
    Ok(NpyHeader {
        shape,
        descr,
        fortran_order,
        header_len,
        data_offset,
        major,
        minor,
    })
}

/// The quoted value following `key` in a header dictionary, if any.
fn extract_quoted_after(header: &str, key: &str) -> Option<String> {
    let key_at = header.find(key)?;
    let rest = &header[key_at + key.len()..];
    // Skip the key's own closing quote: the value follows the colon.
    let colon = rest.find(':')?;
    let rest = &rest[colon + 1..];
    let quote_at = rest.find(['\'', '"'])?;
    let quote = rest[quote_at..].chars().next()?;
    let after = &rest[quote_at + quote.len_utf8()..];
    let end = after.find(quote)?;
    Some(after[..end].to_string())
}

/// The boolean following `key` in a header dictionary.
fn extract_bool_after(header: &str, key: &str) -> Result<bool, FormatError> {
    let missing = || FormatError::InvalidInput(format!("NumPy header has no '{key}' entry"));
    let key_at = header.find(key).ok_or_else(missing)?;
    let rest = &header[key_at + key.len()..];
    let colon = rest.find(':').ok_or_else(missing)?;
    let token = rest[colon + 1..].split(',').next().unwrap_or("").trim();
    match token {
        "True" => Ok(true),
        "False" => Ok(false),
        other => Err(FormatError::InvalidInput(format!(
            "NumPy header entry '{key}' is {other:?}, expected True or False"
        ))),
    }
}

/// The `shape` tuple following `shape` in a header dictionary.
fn extract_shape(header: &str) -> Result<Vec<usize>, FormatError> {
    let missing = || FormatError::InvalidInput("NumPy header has no 'shape' entry".to_string());
    let key_at = header.find("shape").ok_or_else(missing)?;
    let rest = &header[key_at + "shape".len()..];
    let open = rest.find('(').ok_or_else(missing)?;
    let after_open = &rest[open + 1..];
    let close = after_open.find(')').ok_or_else(missing)?;
    let inside = &after_open[..close];
    let mut shape = Vec::new();
    for token in inside.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        shape.push(token.parse::<usize>().map_err(|_| {
            FormatError::InvalidInput(format!("invalid NumPy shape element {token:?}"))
        })?);
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A unique temp directory that removes itself on drop
    /// (best effort). The directory is not created up front, so a
    /// test can assert that a rejected export created nothing.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "physis-io-formats-{tag}-{}-{nanos}-{n}",
                std::process::id()
            ));
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn field(name: &str, dims: [usize; 3], values: Vec<f64>) -> FieldData {
        FieldData {
            name: name.to_string(),
            dims,
            values,
        }
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn xdmf_writes_binaries_and_xml() {
        let dir = TempDir::new("xdmf");
        let fields = vec![
            field("temperature", [2, 3, 1], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            field(
                "pressure",
                [2, 2, 2],
                (0..8).map(|i| i as f64 * -0.5).collect(),
            ),
        ];
        let xdmf = write_xdmf(dir.path(), &fields, 1.25).unwrap();
        assert_eq!(xdmf, dir.path().join("fields.xdmf"));
        let xml = fs::read_to_string(&xdmf).unwrap();
        assert!(xml.contains("temperature"), "{xml}");
        assert!(xml.contains("Dimensions=\"2 3 1\""), "{xml}");
        assert!(xml.contains("NumberOfElements=\"6\""), "{xml}");
        assert!(xml.contains("Dimensions=\"2 2 2\""), "{xml}");
        assert!(xml.contains("Value=\"1.25\""), "{xml}");
        assert!(xml.contains(">temperature.bin<"), "{xml}");
        for f in &fields {
            let bytes = fs::read(dir.path().join(format!("{}.bin", f.name))).unwrap();
            assert_eq!(bytes.len(), 8 * f.values.len());
            let decoded: Vec<f64> = bytes
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(bits(&decoded), bits(&f.values));
        }
    }

    #[test]
    fn xdmf_xml_escapes_field_names() {
        let dir = TempDir::new("escape");
        let weird = "a&\"b<c>d";
        let fields = vec![field(weird, [1, 1, 1], vec![42.0])];
        let xdmf = write_xdmf(dir.path(), &fields, 0.0).unwrap();
        let xml = fs::read_to_string(&xdmf).unwrap();
        assert!(xml.contains("a&amp;&quot;b&lt;c&gt;d"), "{xml}");
        assert!(!xml.contains(weird), "{xml}");
        assert!(dir.path().join(format!("{weird}.bin")).is_file());
    }

    #[test]
    fn dims_mismatch_is_invalid_input_and_writes_nothing() {
        let dir = TempDir::new("mismatch");
        let bad = vec![field("bad", [2, 2, 1], vec![1.0, 2.0, 3.0])];
        let err = write_xdmf(dir.path(), &bad, 0.0).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(!dir.path().exists());
        let err = write_zarr_store(dir.path(), &bad).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(!dir.path().exists());
        assert!(matches!(
            write_xdmf(dir.path(), &[], 0.0),
            Err(FormatError::InvalidInput(_))
        ));
        assert!(matches!(
            write_zarr_store(dir.path(), &[]),
            Err(FormatError::InvalidInput(_))
        ));
        assert!(matches!(
            FieldData::new("x", [2, 1, 1], vec![1.0]),
            Err(FormatError::InvalidInput(_))
        ));
        let ok = FieldData::new("x", [2, 1, 1], vec![1.0, 2.0]).unwrap();
        assert_eq!(ok.values, vec![1.0, 2.0]);
    }

    #[test]
    fn zarr_store_writes_metadata_and_single_chunk() {
        let dir = TempDir::new("zarr");
        let values: Vec<f64> = (0..12)
            .map(|i| {
                if i % 2 == 0 {
                    i as f64 * -1.25
                } else {
                    i as f64 / 3.0
                }
            })
            .collect();
        let fields = vec![field("temperature", [2, 3, 2], values)];
        let root = write_zarr_store(dir.path(), &fields).unwrap();
        assert_eq!(root, dir.path());
        let meta = fs::read_to_string(dir.path().join("zarr.json")).unwrap();
        assert!(meta.contains("\"zarr_format\": 2"), "{meta}");
        assert!(meta.contains("\"dtype\": \"<f8\""), "{meta}");
        assert!(meta.contains("\"order\": \"C\""), "{meta}");
        assert!(meta.contains("\"shape\": [2, 3, 2]"), "{meta}");
        assert!(meta.contains("\"chunks\": [2, 3, 2]"), "{meta}");
        assert!(meta.contains("temperature"), "{meta}");
        let zarray = fs::read_to_string(dir.path().join("temperature").join(".zarray")).unwrap();
        assert!(zarray.contains("\"dtype\": \"<f8\""), "{zarray}");
        assert!(zarray.contains("\"chunks\": [2, 3, 2]"), "{zarray}");
        assert!(zarray.contains("\"shape\": [2, 3, 2]"), "{zarray}");
        let chunk = fs::read(dir.path().join("temperature").join("0.0.0.npy")).unwrap();
        let (shape, back) = parse_npy(&chunk).unwrap();
        assert_eq!(shape, vec![2, 3, 2]);
        assert_eq!(bits(&back), bits(&fields[0].values));
    }

    #[test]
    fn npy_round_trips_dims_and_values_exactly() {
        let dims = [2usize, 3, 4];
        let values: Vec<f64> = (0..24)
            .map(|i| {
                if i % 3 == 0 {
                    -(i as f64) - 0.125
                } else {
                    i as f64 / 3.0
                }
            })
            .collect();
        let mut bytes: Vec<u8> = Vec::new();
        write_npy_value(&mut bytes, &dims, &values).unwrap();
        assert_eq!(&bytes[0..6], &[0x93, b'N', b'U', b'M', b'P', b'Y']);
        assert_eq!((bytes[6], bytes[7]), (1, 0));
        let header = read_npy_header(&bytes).unwrap();
        assert_eq!(header.shape, dims);
        assert_eq!(header.dims(), &dims[..]);
        assert_eq!(header.ndim(), 3);
        assert_eq!(header.num_elements(), Some(24));
        assert_eq!(header.descr, "<f8");
        assert!(!header.fortran_order);
        assert_eq!(header.data_offset + values.len() * 8, bytes.len());
        assert!(header.data_offset.is_multiple_of(16));
        let (shape, back) = parse_npy(&bytes).unwrap();
        assert_eq!(shape, vec![2, 3, 4]);
        assert_eq!(bits(&back), bits(&values));
        // 1D and scalar shapes round-trip the same way.
        let mut bytes: Vec<u8> = Vec::new();
        write_npy_value(&mut bytes, &[5], &[-1.5, 0.0, 2.5, 3.25, -0.75]).unwrap();
        let (shape, back) = parse_npy(&bytes).unwrap();
        assert_eq!(shape, vec![5]);
        assert_eq!(bits(&back), bits(&[-1.5, 0.0, 2.5, 3.25, -0.75]));
        let mut bytes: Vec<u8> = Vec::new();
        write_npy_value(&mut bytes, &[], &[3.5]).unwrap();
        let (shape, back) = parse_npy(&bytes).unwrap();
        assert!(shape.is_empty());
        assert_eq!(bits(&back), bits(&[3.5]));
    }

    #[test]
    fn npy_rejects_mismatch_truncation_and_bad_headers() {
        let mut bytes: Vec<u8> = Vec::new();
        let err = write_npy_value(&mut bytes, &[2, 2], &[1.0, 2.0]).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(
            bytes.is_empty(),
            "a rejected value must not be partially written"
        );
        let mut good: Vec<u8> = Vec::new();
        write_npy_value(&mut good, &[2, 2], &[1.0, -2.5, 3.75, 4.0]).unwrap();
        let mut truncated = good.clone();
        truncated.pop();
        assert!(matches!(
            parse_npy(&truncated),
            Err(FormatError::InvalidInput(_))
        ));
        let mut bad_descr = good.clone();
        let at = bad_descr.windows(3).position(|w| w == b"<f8").unwrap();
        bad_descr[at] = b'>';
        assert!(matches!(
            parse_npy(&bad_descr),
            Err(FormatError::InvalidInput(_))
        ));
        let mut bad_magic = good.clone();
        bad_magic[0] = 0;
        assert!(matches!(
            read_npy_header(&bad_magic),
            Err(FormatError::InvalidInput(_))
        ));
        assert!(matches!(parse_npy(&[]), Err(FormatError::InvalidInput(_))));
    }

    #[cfg(not(feature = "hdf5"))]
    #[test]
    fn hdf5_reports_unsupported_backend() {
        assert!(!hdf5_available());
        let dir = TempDir::new("unsupported");
        let fields = vec![field("temperature", [1, 1, 1], vec![1.0])];
        let h5 = dir.path().join("out.h5");
        let err = write_hdf5(&h5, &fields).unwrap_err();
        match &err {
            FormatError::UnsupportedBackend(message) => {
                assert!(message.contains("no HDF5 library is linked"), "{message}");
            }
            other => panic!("expected UnsupportedBackend, got {other:?}"),
        }
        assert!(!h5.exists());
        // The error type itself: Display prefixes and From<io::Error>.
        let io_err: FormatError = io::Error::new(io::ErrorKind::InvalidData, "boom").into();
        assert!(matches!(io_err, FormatError::Io(_)));
        assert!(io_err.to_string().contains("boom"));
        assert!(
            FormatError::UnsupportedBackend("x".to_string())
                .to_string()
                .contains("x")
        );
    }

    #[cfg(feature = "hdf5")]
    #[test]
    fn hdf5_writes_two_fields_with_magic_bytes() {
        assert!(hdf5_available());
        let dir = TempDir::new("hdf5");
        let fields = vec![
            field(
                "temperature",
                [4, 3, 1],
                (0..12).map(|i| i as f64 * -1.5 + 0.25).collect(),
            ),
            field(
                "pressure",
                [2, 2, 2],
                (0..8).map(|i| i as f64 * 0.5 - 1.0).collect(),
            ),
        ];
        let h5 = dir.path().join("out.h5");
        let written = write_hdf5(&h5, &fields).unwrap();
        assert_eq!(written, h5);
        let bytes = fs::read(&h5).unwrap();
        assert!(
            bytes.starts_with(b"\x89HDF\r\n\x1a\n"),
            "not an HDF5 file (first bytes: {:?})",
            &bytes[..bytes.len().min(8)]
        );
        // When h5dump is installed it must see both datasets, under
        // their field names, in the file header listing.
        if let Ok(output) = std::process::Command::new("h5dump")
            .arg("-H")
            .arg(&h5)
            .output()
        {
            assert!(
                output.status.success(),
                "h5dump failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let header = String::from_utf8_lossy(&output.stdout);
            assert!(header.contains("temperature"), "{header}");
            assert!(header.contains("pressure"), "{header}");
        }
    }

    #[test]
    fn netcdf_classic_round_trips_two_fields() {
        assert!(netcdf_available());
        let dir = TempDir::new("netcdf-roundtrip");
        let fields = vec![
            field(
                "temperature",
                [4, 3, 1],
                (0..12).map(|i| i as f64 * -1.5 + 0.25).collect(),
            ),
            field("zprofile", [1, 1, 5], vec![-1.5, 0.0, 2.5, 3.25, -0.75]),
        ];
        let path = dir.path().join("fields.nc");
        let written = write_netcdf_classic(&path, &fields).unwrap();
        assert_eq!(written, path);
        let bytes = fs::read(&path).unwrap();
        // Header sanity: CDF-1 magic and numrecs 0 (no unlimited dim).
        assert_eq!(&bytes[0..4], b"CDF\x01");
        assert_eq!(&bytes[4..8], &0u32.to_be_bytes());
        for needle in [
            &b"x_dim_4"[..],
            b"y_dim_3",
            b"z_dim_5",
            b"temperature",
            b"zprofile",
        ] {
            assert!(
                bytes.windows(needle.len()).any(|w| w == needle),
                "header should contain {needle:?}"
            );
        }
        let back = read_netcdf_classic(&path).unwrap();
        assert_eq!(back.len(), fields.len());
        for (got, want) in back.iter().zip(&fields) {
            assert_eq!(got.name, want.name);
            assert_eq!(got.dims, want.dims);
            assert_eq!(bits(&got.values), bits(&want.values));
        }
    }

    #[test]
    fn netcdf_classic_name_padding_round_trips_odd_names() {
        let dir = TempDir::new("netcdf-padding");
        let names = ["a", "ab", "abc", "abcd", "abcde"];
        let fields: Vec<FieldData> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                field(
                    name,
                    [2, 1, 1],
                    vec![i as f64 - 0.5, i as f64 * 10.0 + 1.25],
                )
            })
            .collect();
        let path = dir.path().join("odd.nc");
        write_netcdf_classic(&path, &fields).unwrap();
        let back = read_netcdf_classic(&path).unwrap();
        assert_eq!(back.len(), fields.len());
        for (got, want) in back.iter().zip(&fields) {
            assert_eq!(got.name, want.name);
            assert_eq!(got.dims, want.dims);
            assert_eq!(bits(&got.values), bits(&want.values));
        }
    }

    #[test]
    fn netcdf_classic_scalar_round_trips() {
        let dir = TempDir::new("netcdf-scalar");
        let fields = vec![field("only", [1, 1, 1], vec![42.5])];
        let path = dir.path().join("scalar.nc");
        write_netcdf_classic(&path, &fields).unwrap();
        let back = read_netcdf_classic(&path).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].name, "only");
        assert_eq!(back[0].dims, [1, 1, 1]);
        assert_eq!(bits(&back[0].values), bits(&[42.5]));
    }

    #[test]
    fn netcdf_classic_rejects_truncated_and_bad_headers() {
        let dir = TempDir::new("netcdf-truncated");
        let fields = vec![field("temperature", [2, 2, 1], vec![1.0, -2.5, 3.75, 4.0])];
        let path = dir.path().join("good.nc");
        write_netcdf_classic(&path, &fields).unwrap();
        let good = fs::read(&path).unwrap();
        // Truncated payload (last byte missing).
        let truncated_path = dir.path().join("truncated.nc");
        fs::write(&truncated_path, &good[..good.len() - 1]).unwrap();
        assert!(matches!(
            read_netcdf_classic(&truncated_path),
            Err(FormatError::InvalidInput(_))
        ));
        // Truncated header.
        let short_path = dir.path().join("short.nc");
        fs::write(&short_path, &good[..10]).unwrap();
        assert!(matches!(
            read_netcdf_classic(&short_path),
            Err(FormatError::InvalidInput(_))
        ));
        // Bad magic.
        let mut bad_magic = good.clone();
        bad_magic[0] = 0;
        let bad_path = dir.path().join("badmagic.nc");
        fs::write(&bad_path, &bad_magic).unwrap();
        assert!(matches!(
            read_netcdf_classic(&bad_path),
            Err(FormatError::InvalidInput(_))
        ));
        // Unsupported version byte (CDF-2 is not CDF-1).
        let mut bad_version = good.clone();
        bad_version[3] = 2;
        let version_path = dir.path().join("badversion.nc");
        fs::write(&version_path, &bad_version).unwrap();
        assert!(matches!(
            read_netcdf_classic(&version_path),
            Err(FormatError::InvalidInput(_))
        ));
        // Empty file.
        let empty_path = dir.path().join("empty.nc");
        fs::write(&empty_path, b"").unwrap();
        assert!(matches!(
            read_netcdf_classic(&empty_path),
            Err(FormatError::InvalidInput(_))
        ));
    }

    #[test]
    fn netcdf_classic_invalid_input_creates_no_file() {
        let dir = TempDir::new("netcdf-invalid");
        let path = dir.path().join("bad.nc");
        // Payload length mismatch.
        let bad = vec![field("bad", [2, 2, 1], vec![1.0, 2.0, 3.0])];
        let err = write_netcdf_classic(&path, &bad).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(!path.exists());
        // Zero extent: NetCDF size 0 would mean the unlimited dim.
        let zero = vec![field("zero", [0, 2, 1], vec![])];
        let err = write_netcdf_classic(&path, &zero).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(!path.exists());
        // Name that is not a valid NetCDF name.
        let spaced = vec![field("bad name", [1, 1, 1], vec![1.0])];
        let err = write_netcdf_classic(&path, &spaced).unwrap_err();
        assert!(matches!(err, FormatError::InvalidInput(_)), "{err:?}");
        assert!(!path.exists());
        // Empty field list.
        assert!(matches!(
            write_netcdf_classic(&path, &[]),
            Err(FormatError::InvalidInput(_))
        ));
        assert!(!path.exists());
        assert!(!dir.path().exists());
    }

    #[test]
    fn netcdf_classic_ncdump_crosscheck_when_present() {
        use std::process::{Command, Stdio};
        // Independent probe, mirroring the ffmpeg_available pattern:
        // run the tool and check its exit status ourselves.
        let probe = Command::new("ncdump")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if !probe {
            eprintln!("ncdump absent; skipping NetCDF header cross-check");
            return;
        }
        let dir = TempDir::new("netcdf-ncdump");
        let fields = vec![
            field(
                "temperature",
                [4, 3, 1],
                (0..12).map(|i| i as f64).collect(),
            ),
            field("zprofile", [1, 1, 5], vec![10.0, 20.0, 30.0, 40.0, 50.0]),
        ];
        let path = dir.path().join("fields.nc");
        write_netcdf_classic(&path, &fields).unwrap();
        let output = Command::new("ncdump")
            .arg("-h")
            .arg(&path)
            .output()
            .unwrap();
        assert!(output.status.success(), "ncdump -h failed: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("double temperature("), "{text}");
        assert!(text.contains("double zprofile("), "{text}");
        assert!(text.contains("x_dim_4"), "{text}");
        assert!(text.contains("y_dim_3"), "{text}");
        assert!(text.contains("z_dim_5"), "{text}");
    }

    #[test]
    fn a_numpy_shape_too_large_for_memory_is_an_error() {
        let dict = format!(
            "{{'descr': '<f8', 'fortran_order': False, 'shape': ({},), }}",
            usize::MAX
        );
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        bytes.extend_from_slice(dict.as_bytes());
        assert!(matches!(
            parse_npy(&bytes),
            Err(FormatError::InvalidInput(_))
        ));
    }
}
