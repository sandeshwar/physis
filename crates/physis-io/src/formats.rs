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
//!
//! ## Backends that are honestly unavailable
//!
//! [`write_hdf5`] and [`write_netcdf_classic`] do not exist yet and
//! say so: they return [`FormatError::UnsupportedBackend`] without
//! creating any file. No HDF5 or NetCDF library is linked by this
//! crate, and this module never fakes a binary container by writing
//! some other format under a `.h5` or `.nc` name.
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
//!    [`write_hdf5`] and [`write_netcdf_classic`] do today.
//! 4. The supported library version range is recorded with the
//!    reference case and bumped only together with a new golden
//!    file, so a library upgrade cannot silently change output.
//!
//! PETSc, SUNDIALS, FMI and MPI adapters are out of scope for this
//! module: they are solver-coupling concerns, not dataset export,
//! and belong in their own optional adapters rather than here.

use std::collections::HashSet;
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
            expected * 8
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
/// Always `false` in this build: no HDF5 library is linked. See
/// the module docs for the optional-feature policy that governs
/// adding one.
pub fn hdf5_available() -> bool {
    false
}

/// Writes an HDF5 file at `path`. Not available in this build.
///
/// No HDF5 library is linked, so this always fails with
/// [`FormatError::UnsupportedBackend`] and creates nothing. Per
/// the module policy, a real implementation must be an optional
/// feature with a reference (golden) case and a missing-dependency
/// error when the feature is off; a fabricated writer is not an
/// option. Use [`write_xdmf`] or [`write_zarr_store`] instead.
///
/// # Errors
///
/// Always [`FormatError::UnsupportedBackend`] today, regardless of
/// `path` or `fields` (availability is checked first).
pub fn write_hdf5(_path: &Path, _fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    Err(FormatError::UnsupportedBackend(
        "HDF5 output is unavailable because no HDF5 library is linked; backend adapters must be optional features with a reference case and a missing-dependency error - write XDMF or Zarr instead."
            .to_string(),
    ))
}

/// Whether a NetCDF library is linked and
/// [`write_netcdf_classic`] can work.
///
/// Always `false` in this build: no NetCDF library is linked. See
/// the module docs for the optional-feature policy that governs
/// adding one.
pub fn netcdf_available() -> bool {
    false
}

/// Writes a NetCDF Classic file at `path`. Not available here.
///
/// No NetCDF library is linked, so this always fails with
/// [`FormatError::UnsupportedBackend`] and creates nothing; this
/// module does not fake a Classic writer. The version-compat
/// policy is the module-level one: an optional feature, a
/// reference case with recorded tool/library versions, and a
/// missing-dependency error without the feature. Use
/// [`write_xdmf`] or [`write_zarr_store`] instead.
///
/// # Errors
///
/// Always [`FormatError::UnsupportedBackend`] today, regardless of
/// `path` or `fields` (availability is checked first).
pub fn write_netcdf_classic(_path: &Path, _fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    Err(FormatError::UnsupportedBackend(
        "NetCDF Classic output is unavailable because no NetCDF library is linked; backend adapters must be optional features with a reference case and a missing-dependency error - write XDMF or Zarr instead."
            .to_string(),
    ))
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

    #[test]
    fn hdf5_and_netcdf_report_unsupported_backend() {
        assert!(!hdf5_available());
        assert!(!netcdf_available());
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
        let nc = dir.path().join("out.nc");
        let err = write_netcdf_classic(&nc, &fields).unwrap_err();
        match &err {
            FormatError::UnsupportedBackend(message) => {
                assert!(message.contains("no NetCDF library is linked"), "{message}");
            }
            other => panic!("expected UnsupportedBackend, got {other:?}"),
        }
        assert!(!nc.exists());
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
}
