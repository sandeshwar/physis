//! VTK XML `ImageData` (`.vti`) writing and reading.
//!
//! A `.vti` file is a uniform lattice of points with a payload of `Float64`
//! values. This writer emits the documented XML header and then an
//! uncompressed, little-endian appended block, so ParaView, VTK, PyVista and
//! anything else that speaks VTK XML can open it:
//!
//! ```text
//! <VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">
//!   <ImageData WholeExtent="0 nx-1 0 ny-1 0 0" Origin="..." Spacing="...">
//!     <Piece Extent="...">
//!       <PointData Scalars="name">
//!         <DataArray type="Float64" Name="name" NumberOfComponents="1"
//!                    format="appended" offset="0"/>
//!       </PointData>
//!     </Piece>
//!   </ImageData>
//!   <AppendedData encoding="raw">_<u64 length><f64 * count></AppendedData>
//! </VTKFile>
//! ```
//!
//! The lattice points are the field's own sample positions, so the geometry is
//! exactly the solver's: cell-centred samples sit at the cell centres, and the
//! origin and spacing are derived from the sample spacing, not the cell
//! corners. Values are written in `i`-fastest order, which is the point order
//! VTK expects for `ImageData`.
//!
//! A [`VtiImage`] carries one scalar array. A [`VtiFrame`] carries several
//! arrays over the same lattice, at least one of which may have
//! `NumberOfComponents="3"` (a velocity) alongside its magnitude as a second
//! scalar array. Velocities are stored component-fastest per point: `u, v, w`
//! for point 0, then point 1, and so on.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::mem::size_of;
use std::path::Path;

use physis_discir::{Grid3D, Location, Location3D, Scalar2D, Scalar3D, Vector2D, Vector3D};

/// A uniform-lattice image ready to be written as a `.vti`.
///
/// `extent` counts points along each axis (`[nx, ny, 1]` for a 2D field),
/// `origin` is the position of point `(0, 0, 0)`, and `spacing` is the
/// distance between neighbouring points. `values` are stored `i`-fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct VtiImage {
    /// Name of the scalar array, used for the `Scalars` and `Name` attributes.
    pub name: String,
    /// Number of points along `x`, `y` and `z`.
    pub extent: [usize; 3],
    /// Position of the first point.
    pub origin: [f64; 3],
    /// Distance between neighbouring points.
    pub spacing: [f64; 3],
    /// Scalar payload, `extent[0] * extent[1] * extent[2]` values.
    pub values: Vec<f64>,
}

impl VtiImage {
    /// Lays out a scalar field on its own sample positions.
    ///
    /// Face fields are exported where they live: `x` faces at the grid lines
    /// `x0 + i * dx`, `y` faces at `y0 + j * dy`. The result is still a single
    /// uniform lattice, so a face field is a valid `.vti` too.
    pub fn from_scalar(field: &Scalar2D, name: impl Into<String>) -> Self {
        let grid = field.grid();
        let (nx, ny) = field.extents();
        let [x0, y0] = grid.origin();
        let (dx, dy) = (grid.dx(), grid.dy());
        let origin = match field.location() {
            Location::Cell => [x0 + 0.5 * dx, y0 + 0.5 * dy, 0.0],
            Location::XFace => [x0, y0 + 0.5 * dy, 0.0],
            Location::YFace => [x0 + 0.5 * dx, y0, 0.0],
        };
        let mut values = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                values.push(field.value(i as isize, j as isize));
            }
        }
        Self {
            name: name.into(),
            extent: [nx, ny, 1],
            origin,
            spacing: [dx, dy, 1.0],
            values,
        }
    }

    /// Lays out a 3D scalar field on its own sample positions.
    ///
    /// The lattice is `extent[0] × extent[1] × extent[2]` points with the
    /// grid's true `dx`, `dy`, `dz`, so `Origin + (i, j, k) * Spacing` is
    /// exactly the solver's sample position for cell centres and for faces.
    pub fn from_scalar3d(field: &Scalar3D, name: impl Into<String>) -> Self {
        let (extent, origin, spacing) = lattice3d(field.grid(), field.location());
        let (nx, ny, nz) = field.extents();
        let mut values = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    values.push(field.get(i as isize, j as isize, k as isize)[0]);
                }
            }
        }
        Self {
            name: name.into(),
            extent,
            origin,
            spacing,
            values,
        }
    }

    /// Number of payload bytes the appended block declares.
    pub fn payload_len(&self) -> usize {
        self.values.len() * size_of::<f64>()
    }

    /// Serialises the whole file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let extent = extent_list(self.extent);
        let name = xml_escape(&self.name);
        let mut header = String::new();
        let _ = writeln!(header, r#"<?xml version="1.0"?>"#);
        let _ = writeln!(
            header,
            r#"<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        );
        let _ = writeln!(
            header,
            r#"  <ImageData WholeExtent="{}" Origin="{}" Spacing="{}">"#,
            extent,
            numbers(&self.origin),
            numbers(&self.spacing)
        );
        let _ = writeln!(header, r#"    <Piece Extent="{}">"#, extent);
        let _ = writeln!(header, r#"      <PointData Scalars="{}">"#, name);
        let _ = writeln!(
            header,
            r#"        <DataArray type="Float64" Name="{}" NumberOfComponents="1" format="appended" offset="0"/>"#,
            name
        );
        let _ = writeln!(header, "      </PointData>");
        let _ = writeln!(header, "    </Piece>");
        let _ = writeln!(header, "  </ImageData>");
        let _ = writeln!(header, r#"  <AppendedData encoding="raw">"#);
        header.push_str("   _");

        let mut out = header.into_bytes();
        out.extend_from_slice(&(self.payload_len() as u64).to_le_bytes());
        for value in &self.values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(b"\n</AppendedData>\n</VTKFile>\n");
        out
    }

    /// Writes the file to `path`.
    ///
    /// # Errors
    ///
    /// Propagates the filesystem error.
    pub fn write(&self, path: impl AsRef<Path>) -> io::Result<()> {
        fs::write(path, self.to_bytes())
    }

    /// Parses a `.vti` previously written by [`VtiImage::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`VtiError::Malformed`] when a required header field is missing
    /// or the appended block does not match the declared extent.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VtiError> {
        let frame = VtiFrame::from_bytes(bytes)?;
        let [field]: [VtiField; 1] = frame
            .fields
            .try_into()
            .map_err(|_| VtiError::Malformed("expected one scalar array".into()))?;
        if field.components != 1 {
            return Err(VtiError::Malformed("expected scalar data".into()));
        }
        Ok(Self {
            name: field.name,
            extent: frame.extent,
            origin: frame.origin,
            spacing: frame.spacing,
            values: field.values,
        })
    }
}

/// One named array inside a [`VtiFrame`].
///
/// `components` is 1 for a scalar and 3 for a velocity; `values` is
/// component-fastest inside each point and `i` fastest across points, so point
/// `p` of a vector starts at `3 * p`.
#[derive(Clone, Debug, PartialEq)]
pub struct VtiField {
    /// Array name, used for `Name` and the `Scalars`/`Vectors` attributes.
    pub name: String,
    /// Components per point: `1` (scalar) or `3` (vector).
    pub components: usize,
    /// Payload values, `components * extent[0] * extent[1] * extent[2]` long.
    pub values: Vec<f64>,
}

/// A uniform-lattice frame carrying one or more point arrays.
///
/// This is the multi-array sibling of [`VtiImage`]: it writes every field into
/// the same `<PointData>` section, which is what ParaView needs to show a
/// velocity coloured by its magnitude. The lattice geometry is shared, exactly
/// as in [`VtiImage`].
#[derive(Clone, Debug, PartialEq)]
pub struct VtiFrame {
    /// Number of points along `x`, `y` and `z`.
    pub extent: [usize; 3],
    /// Position of the first point.
    pub origin: [f64; 3],
    /// Distance between neighbouring points.
    pub spacing: [f64; 3],
    /// Point arrays in write order.
    pub fields: Vec<VtiField>,
    /// Active scalar array for the `Scalars` attribute, if any.
    pub scalars: Option<String>,
    /// Active vector array for the `Vectors` attribute, if any.
    pub vectors: Option<String>,
}

impl VtiFrame {
    /// Exports a 3D velocity as a three-component array plus its magnitude.
    ///
    /// The vector array is named `name`; the magnitude is `"{name}_magnitude"`.
    /// `Vectors` names the former and `Scalars` the latter, so a viewer opens
    /// on the magnitude and can still display the arrow field.
    pub fn from_vector3d(field: &Vector3D, name: impl Into<String>) -> Self {
        let (extent, origin, spacing) = lattice3d(field.grid(), field.location());
        let (nx, ny, nz) = field.extents();
        let name = name.into();
        let magnitude_name = magnitude_name(&name);
        let count = nx * ny * nz;
        let mut velocity = Vec::with_capacity(3 * count);
        let mut magnitude = Vec::with_capacity(count);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let [u, v, w] = field.get(i as isize, j as isize, k as isize);
                    velocity.extend_from_slice(&[u, v, w]);
                    magnitude.push(u.hypot(v).hypot(w));
                }
            }
        }
        Self {
            extent,
            origin,
            spacing,
            fields: vec![
                VtiField {
                    name: name.clone(),
                    components: 3,
                    values: velocity,
                },
                VtiField {
                    name: magnitude_name.clone(),
                    components: 1,
                    values: magnitude,
                },
            ],
            scalars: Some(magnitude_name),
            vectors: Some(name),
        }
    }

    /// Exports a 2D velocity as a three-component array with `w = 0`.
    ///
    /// `ImageData` is three-dimensional in VTK even for a one-cell-deep slab,
    /// so the `z` component is present and zero rather than omitted.
    pub fn from_vector2d(field: &Vector2D, name: impl Into<String>) -> Self {
        let grid = field.grid();
        let (nx, ny) = field.extents();
        let [x0, y0] = grid.origin();
        let (dx, dy) = (grid.dx(), grid.dy());
        let origin = match field.location() {
            Location::Cell => [x0 + 0.5 * dx, y0 + 0.5 * dy, 0.0],
            Location::XFace => [x0, y0 + 0.5 * dy, 0.0],
            Location::YFace => [x0 + 0.5 * dx, y0, 0.0],
        };
        let name = name.into();
        let magnitude_name = magnitude_name(&name);
        let count = nx * ny;
        let mut velocity = Vec::with_capacity(3 * count);
        let mut magnitude = Vec::with_capacity(count);
        for j in 0..ny {
            for i in 0..nx {
                let [u, v] = field.get(i as isize, j as isize);
                velocity.extend_from_slice(&[u, v, 0.0]);
                magnitude.push(u.hypot(v));
            }
        }
        Self {
            extent: [nx, ny, 1],
            origin,
            spacing: [dx, dy, 1.0],
            fields: vec![
                VtiField {
                    name: name.clone(),
                    components: 3,
                    values: velocity,
                },
                VtiField {
                    name: magnitude_name.clone(),
                    components: 1,
                    values: magnitude,
                },
            ],
            scalars: Some(magnitude_name),
            vectors: Some(name),
        }
    }

    /// Number of payload bytes across all arrays, excluding the length prefixes.
    pub fn payload_len(&self) -> usize {
        self.fields
            .iter()
            .map(|field| field.values.len() * size_of::<f64>())
            .sum()
    }

    /// Serialises the whole file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let extent = extent_list(self.extent);
        let mut header = String::new();
        let _ = writeln!(header, r#"<?xml version="1.0"?>"#);
        let _ = writeln!(
            header,
            r#"<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        );
        let _ = writeln!(
            header,
            r#"  <ImageData WholeExtent="{}" Origin="{}" Spacing="{}">"#,
            extent,
            numbers(&self.origin),
            numbers(&self.spacing)
        );
        let _ = writeln!(header, r#"    <Piece Extent="{}">"#, extent);
        let mut active = String::new();
        if let Some(name) = &self.scalars {
            let _ = write!(active, r#" Scalars="{}""#, xml_escape(name));
        }
        if let Some(name) = &self.vectors {
            let _ = write!(active, r#" Vectors="{}""#, xml_escape(name));
        }
        let _ = writeln!(header, "      <PointData{active}>");
        let mut offset = 0usize;
        for field in &self.fields {
            let _ = writeln!(
                header,
                r#"        <DataArray type="Float64" Name="{}" NumberOfComponents="{}" format="appended" offset="{}"/>"#,
                xml_escape(&field.name),
                field.components,
                offset
            );
            // Each DataArray offset points at its own UInt64 byte count.
            offset += size_of::<u64>() + field.values.len() * size_of::<f64>();
        }
        let _ = writeln!(header, "      </PointData>");
        let _ = writeln!(header, "    </Piece>");
        let _ = writeln!(header, "  </ImageData>");
        let _ = writeln!(header, r#"  <AppendedData encoding="raw">"#);
        header.push_str("   _");

        let mut out = header.into_bytes();
        for field in &self.fields {
            let bytes = field.values.len() * size_of::<f64>();
            out.extend_from_slice(&(bytes as u64).to_le_bytes());
            for value in &field.values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out.extend_from_slice(b"\n</AppendedData>\n</VTKFile>\n");
        out
    }

    /// Writes the file to `path`.
    ///
    /// # Errors
    ///
    /// Propagates the filesystem error.
    pub fn write(&self, path: impl AsRef<Path>) -> io::Result<()> {
        fs::write(path, self.to_bytes())
    }

    /// Parses a multi-array `.vti` previously written by [`VtiFrame::to_bytes`].
    ///
    /// Every `PointData` array is read at its declared `offset`, so the
    /// component ordering of a velocity can be checked byte-for-byte.
    ///
    /// # Errors
    ///
    /// Returns [`VtiError::Malformed`] when a header field is missing, an array
    /// is not `Float64`, or an offset/length falls outside the appended block.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VtiError> {
        let (head, body) = split_file(bytes)?;
        let mut origin = parse_triple(attr(head, "Origin")?)?;
        let spacing = parse_triple(attr(head, "Spacing")?)?;
        let extent = attr(head, "WholeExtent")?;
        let (first, whole) = parse_extent(extent)?;
        // `Origin` is where index 0 is, which need not be a point of the file.
        for axis in 0..3 {
            if first[axis] != 0 {
                origin[axis] += first[axis] as f64 * spacing[axis];
            }
        }
        if extent
            .split_whitespace()
            .ne(attr(head, "Extent")?.split_whitespace())
        {
            return Err(VtiError::Malformed(
                "Piece Extent differs from WholeExtent".into(),
            ));
        }
        let scalar_bytes = whole
            .iter()
            .try_fold(size_of::<f64>(), |bytes, &n| bytes.checked_mul(n))
            .ok_or_else(|| VtiError::Malformed("extent too large".into()))?;
        let (active, point_data) = head
            .split_once("<PointData")
            .and_then(|(_, rest)| rest.split_once("</PointData>"))
            .and_then(|(section, _)| section.split_once('>'))
            .ok_or(VtiError::Malformed("missing <PointData>".into()))?;
        let scalars = active_attr(active, "Scalars");
        let vectors = active_attr(active, "Vectors");

        // The original Physis vector writer packed all arrays under one
        // length prefix. Accept that exact layout for existing files.
        let (first_len, first_data) = block_header(body)?;
        let legacy = point_data.matches("<DataArray").count() > 1
            && first_data
                .get(first_len..)
                .is_some_and(|tail| tail.iter().all(u8::is_ascii_whitespace));
        let payload = if legacy {
            &first_data[..first_len]
        } else {
            body
        };
        let mut cursor = 0usize;
        let mut fields = Vec::new();
        for tag in point_data.split("<DataArray").skip(1) {
            let (tag, _) = tag
                .split_once('>')
                .ok_or_else(|| VtiError::Malformed("unterminated DataArray".into()))?;
            if attr(tag, "format")? != "appended" || attr(tag, "type")? != "Float64" {
                return Err(VtiError::Malformed(
                    "only Float64 arrays are supported".into(),
                ));
            }
            let name = unescape(attr(tag, "Name")?);
            let components = attr(tag, "NumberOfComponents")
                .map_err(|_| VtiError::Malformed("missing NumberOfComponents".into()))?
                .parse::<usize>()
                .map_err(|_| VtiError::Malformed("bad NumberOfComponents".into()))?;
            let offset = attr(tag, "offset")?
                .parse::<usize>()
                .map_err(|_| VtiError::Malformed("bad offset".into()))?;
            let expected = scalar_bytes
                .checked_mul(components)
                .filter(|&n| n > 0)
                .ok_or_else(|| VtiError::Malformed("invalid array size".into()))?;
            if offset != cursor {
                return Err(VtiError::Malformed(format!("invalid offset for {name}")));
            }
            let data = if legacy {
                &payload[cursor..]
            } else {
                let (declared, data) = block_header(&payload[cursor..])?;
                if declared != expected {
                    return Err(VtiError::Malformed(format!("wrong length for {name}")));
                }
                cursor += size_of::<u64>();
                data
            };
            let raw = data.get(..expected).ok_or_else(|| {
                VtiError::Malformed(format!("array {name} runs past the appended block"))
            })?;
            cursor += expected;
            let values = raw
                .chunks_exact(size_of::<f64>())
                .map(|chunk| {
                    let mut bytes = [0u8; 8];
                    bytes.copy_from_slice(chunk);
                    f64::from_le_bytes(bytes)
                })
                .collect();
            fields.push(VtiField {
                name,
                components,
                values,
            });
        }
        if (legacy && cursor != first_len) || !payload[cursor..].iter().all(u8::is_ascii_whitespace)
        {
            return Err(VtiError::Malformed("unexpected appended data".into()));
        }
        if fields.is_empty() {
            return Err(VtiError::Malformed("no point arrays".into()));
        }
        Ok(Self {
            extent: whole,
            origin,
            spacing,
            fields,
            scalars,
            vectors,
        })
    }

    /// Parses a `.vti` previously written by either writer.
    ///
    /// # Errors
    ///
    /// Propagates filesystem errors and malformed files as [`VtiError`].
    pub fn read(path: impl AsRef<Path>) -> Result<Self, VtiError> {
        Self::from_bytes(&fs::read(path)?)
    }
}

/// Writes `field` as a `.vti` file at `path`.
///
/// # Errors
///
/// Propagates the filesystem error.
pub fn write_vti(field: &Scalar2D, name: &str, path: impl AsRef<Path>) -> io::Result<()> {
    VtiImage::from_scalar(field, name).write(path)
}

/// Writes a 3D scalar `field` as a `.vti` file at `path`.
///
/// # Errors
///
/// Propagates the filesystem error.
pub fn write_vti3d(field: &Scalar3D, name: &str, path: impl AsRef<Path>) -> io::Result<()> {
    VtiImage::from_scalar3d(field, name).write(path)
}

/// Writes a multi-array `frame` as a `.vti` file at `path`.
///
/// # Errors
///
/// Propagates the filesystem error.
pub fn write_vti_frame(frame: &VtiFrame, path: impl AsRef<Path>) -> io::Result<()> {
    frame.write(path)
}

/// Reads a `.vti` file written by [`write_vti`].
///
/// # Errors
///
/// Propagates filesystem errors and reports malformed files as
/// [`VtiError::Malformed`].
pub fn read_vti(path: impl AsRef<Path>) -> Result<VtiImage, VtiError> {
    VtiImage::from_bytes(&fs::read(path)?)
}

/// Why a `.vti` could not be read.
#[derive(Debug)]
pub enum VtiError {
    /// The bytes are not a `.vti` this reader understands.
    Malformed(String),
    /// The file could not be read.
    Io(io::Error),
}

impl std::fmt::Display for VtiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VtiError::Malformed(message) => write!(f, "malformed .vti: {message}"),
            VtiError::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for VtiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            VtiError::Malformed(_) => None,
            VtiError::Io(error) => Some(error),
        }
    }
}

impl From<io::Error> for VtiError {
    fn from(error: io::Error) -> Self {
        VtiError::Io(error)
    }
}

/// Splits a file into its header text and the appended payload body.
fn split_file(bytes: &[u8]) -> Result<(&str, &[u8]), VtiError> {
    let marker = find_bytes(bytes, b"<AppendedData")
        .ok_or(VtiError::Malformed("no <AppendedData>".into()))?;
    let head = std::str::from_utf8(&bytes[..marker])
        .map_err(|_| VtiError::Malformed("header is not UTF-8".into()))?;
    if !head.contains(r#"type="ImageData""#) {
        return Err(VtiError::Malformed("not a VTK ImageData file".into()));
    }
    if !head.contains(r#"byte_order="LittleEndian""#) {
        return Err(VtiError::Malformed(
            "only LittleEndian data is supported".into(),
        ));
    }

    let after_tag = &bytes[marker..];
    let tag_end = find_bytes(after_tag, b">")
        .ok_or(VtiError::Malformed("unterminated <AppendedData>".into()))?;
    let tag = std::str::from_utf8(&after_tag[..tag_end])
        .map_err(|_| VtiError::Malformed("AppendedData tag is not UTF-8".into()))?;
    if attr(head, "header_type")? != "UInt64"
        || attr(head, "compressor").is_ok()
        || attr(tag, "encoding")? != "raw"
    {
        return Err(VtiError::Malformed(
            "expected uncompressed raw data with UInt64 headers".into(),
        ));
    }
    let rest = &after_tag[tag_end + 1..];
    let underscore = rest
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .ok_or(VtiError::Malformed("empty appended section".into()))?;
    if rest[underscore] != b'_' {
        return Err(VtiError::Malformed(
            "appended data missing '_' marker".into(),
        ));
    }
    let payload = &rest[underscore + 1..];
    let body = payload
        .trim_ascii_end()
        .strip_suffix(b"</VTKFile>")
        .map(<[u8]>::trim_ascii_end)
        .and_then(|s| s.strip_suffix(b"</AppendedData>"))
        .ok_or_else(|| VtiError::Malformed("missing appended data terminator".into()))?;
    // Consume trailing whitespace only after decoding all binary values.
    Ok((head, body))
}

fn block_header(bytes: &[u8]) -> Result<(usize, &[u8]), VtiError> {
    let (len, data) = bytes
        .split_first_chunk::<8>()
        .ok_or_else(|| VtiError::Malformed("truncated block length".into()))?;
    let declared = usize::try_from(u64::from_le_bytes(*len))
        .map_err(|_| VtiError::Malformed("block length too large".into()))?;
    Ok((declared, data))
}

/// Extents, origin and spacing of a 3D field's own sample positions.
fn lattice3d(grid: &Grid3D, location: Location3D) -> ([usize; 3], [f64; 3], [f64; 3]) {
    let (nx, ny, nz) = location.extents(grid.nx(), grid.ny(), grid.nz());
    let [x0, y0, z0] = grid.origin();
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    let origin = match location {
        Location3D::Cell => [x0 + 0.5 * dx, y0 + 0.5 * dy, z0 + 0.5 * dz],
        Location3D::XFace => [x0, y0 + 0.5 * dy, z0 + 0.5 * dz],
        Location3D::YFace => [x0 + 0.5 * dx, y0, z0 + 0.5 * dz],
        Location3D::ZFace => [x0 + 0.5 * dx, y0 + 0.5 * dy, z0],
    };
    ([nx, ny, nz], origin, [dx, dy, dz])
}

fn extent_list(extent: [usize; 3]) -> String {
    format!(
        "0 {} 0 {} 0 {}",
        extent[0].saturating_sub(1),
        extent[1].saturating_sub(1),
        extent[2].saturating_sub(1)
    )
}

fn magnitude_name(name: &str) -> String {
    format!("{name}_magnitude")
}

/// Reads an optional attribute that may be absent, without failing.
fn active_attr(text: &str, key: &str) -> Option<String> {
    attr(text, key).ok().map(unescape)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn attr<'a>(text: &'a str, key: &str) -> Result<&'a str, VtiError> {
    let mut from = 0;
    while let Some(offset) = text[from..].find(key) {
        let start = from + offset;
        let bounded = start == 0 || text.as_bytes()[start - 1].is_ascii_whitespace();
        let after = &text[start + key.len()..];
        if !bounded {
            from = start + key.len();
            continue;
        }
        if let Some(rest) = after.strip_prefix("=\"") {
            let end = rest
                .find('"')
                .ok_or_else(|| VtiError::Malformed(format!("unterminated {key}")))?;
            return Ok(&rest[..end]);
        }
        from = start + key.len();
    }
    Err(VtiError::Malformed(format!("missing {key}")))
}

fn parse_triple(text: &str) -> Result<[f64; 3], VtiError> {
    let mut out = [0.0; 3];
    let mut parts = text.split_whitespace();
    for slot in &mut out {
        let part = parts
            .next()
            .ok_or_else(|| VtiError::Malformed(format!("expected 3 numbers in \"{text}\"")))?;
        *slot = part
            .parse()
            .map_err(|_| VtiError::Malformed(format!("bad number \"{part}\"")))?;
    }
    if parts.next().is_some() {
        return Err(VtiError::Malformed(format!(
            "expected 3 numbers in \"{text}\""
        )));
    }
    Ok(out)
}

/// First index and number of points along each axis.
fn parse_extent(text: &str) -> Result<([usize; 3], [usize; 3]), VtiError> {
    let mut bounds = [0usize; 6];
    let mut parts = text.split_whitespace();
    for slot in &mut bounds {
        let part = parts
            .next()
            .ok_or_else(|| VtiError::Malformed(format!("expected 6 integers in \"{text}\"")))?;
        *slot = part
            .parse()
            .map_err(|_| VtiError::Malformed(format!("bad extent \"{part}\"")))?;
    }
    if parts.next().is_some() {
        return Err(VtiError::Malformed(format!(
            "expected 6 integers in \"{text}\""
        )));
    }
    let mut counts = [0usize; 3];
    for (axis, pair) in bounds.chunks_exact(2).enumerate() {
        if pair[1] < pair[0] {
            return Err(VtiError::Malformed(format!(
                "extent {}-{} on axis {axis} is inverted",
                pair[0], pair[1]
            )));
        }
        counts[axis] = (pair[1] - pair[0])
            .checked_add(1)
            .ok_or_else(|| VtiError::Malformed("extent too large".into()))?;
    }
    Ok(([bounds[0], bounds[2], bounds[4]], counts))
}

fn numbers(values: &[f64; 3]) -> String {
    values
        .iter()
        .map(|value| number(*value))
        .collect::<Vec<_>>()
        .join(" ")
}

fn number(value: f64) -> String {
    if value == 0.0 {
        "0".to_string()
    } else {
        format!("{value}")
    }
}

fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{VtiError, VtiFrame, VtiImage};
    use physis_discir::{
        Grid2D, Grid3D, Location, Location3D, Scalar2D, Scalar3D, Vector2D, Vector3D,
    };

    fn known_field() -> Scalar2D {
        let grid = Grid2D::new(0.0, 0.0, 4.0, 3.0, 4, 3).unwrap();
        let mut field = Scalar2D::cell(grid);
        for j in 0..3 {
            for i in 0..4 {
                field.set_value(i, j, (j * 4 + i) as f64 * 0.5 - 2.75);
            }
        }
        field
    }

    fn header_of(image: &VtiImage) -> String {
        let bytes = image.to_bytes();
        let split = super::find_bytes(&bytes, b"<AppendedData").unwrap();
        String::from_utf8(bytes[..split].to_vec()).unwrap()
    }

    #[test]
    fn header_matches_the_spec_fields() {
        let image = VtiImage::from_scalar(&known_field(), "temperature");
        let text = header_of(&image);
        assert!(text.starts_with(r#"<?xml version="1.0"?>"#));
        assert!(text.contains(r#"type="ImageData""#));
        assert!(text.contains(r#"byte_order="LittleEndian""#));
        assert!(text.contains(r#"header_type="UInt64""#));
        assert!(text.contains(r#"WholeExtent="0 3 0 2 0 0""#));
        assert!(text.contains(r#"Origin="0.5 0.5 0""#));
        assert!(text.contains(r#"Spacing="1 1 1""#));
        assert!(text.contains(r#"type="Float64""#));
        assert!(text.contains(r#"Name="temperature""#));
        assert!(text.contains(r#"format="appended""#));
        assert!(
            super::find_bytes(&image.to_bytes(), br#"<AppendedData encoding="raw">"#).is_some()
        );
    }

    #[test]
    fn four_by_three_round_trips_bit_for_bit() {
        let field = known_field();
        let image = VtiImage::from_scalar(&field, "t");
        let back = VtiImage::from_bytes(&image.to_bytes()).unwrap();

        assert_eq!(back, image);
        assert_eq!(back.extent, [4, 3, 1]);
        assert_eq!(back.origin, [0.5, 0.5, 0.0]);
        assert_eq!(back.spacing, [1.0, 1.0, 1.0]);
        for (index, (before, after)) in image.values.iter().zip(&back.values).enumerate() {
            assert_eq!(before.to_bits(), after.to_bits(), "value {index} changed");
        }
        for j in 0..3 {
            for i in 0..4 {
                assert_eq!(
                    back.values[j * 4 + i].to_bits(),
                    field.value(i as isize, j as isize).to_bits()
                );
            }
        }
    }

    #[test]
    fn face_fields_keep_their_own_origin() {
        let grid = Grid2D::new(1.0, 2.0, 3.0, 5.0, 4, 6).unwrap();
        let x_faces = Scalar2D::constant(grid.clone(), Location::XFace, 1.0);
        let image = VtiImage::from_scalar(&x_faces, "face");
        assert_eq!(image.extent, [5, 6, 1]);
        assert_eq!(image.origin, [1.0, 2.0 + 0.25, 0.0]);
        assert_eq!(image.spacing, [0.5, 0.5, 1.0]);
    }

    #[test]
    fn three_d_non_cubic_round_trips_bit_for_bit() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 3.0, 1.0, 4, 3, 2).unwrap();
        assert_eq!(
            (grid.dx(), grid.dy(), grid.dz()),
            (0.5, 1.0, 0.5),
            "the test needs a non-cubic spacing"
        );
        let mut field = Scalar3D::cell(grid.clone());
        for (i, j, k) in grid.iter_cells() {
            let value = 0.1 * (i as f64) - 1.7 * (j as f64) + 13.25 * (k as f64) + 0.3;
            field.set_value(i, j, k, value);
        }

        let image = VtiImage::from_scalar3d(&field, "temperature");
        assert_eq!(image.extent, [4, 3, 2]);
        assert_eq!(image.origin, [0.25, 0.5, 0.25]);
        assert_eq!(image.spacing, [0.5, 1.0, 0.5]);
        assert_eq!(image.values.len(), 24);

        let header = header_of(&image);
        assert!(header.contains(r#"WholeExtent="0 3 0 2 0 1""#));
        assert!(header.contains(r#"Origin="0.25 0.5 0.25""#));
        assert!(header.contains(r#"Spacing="0.5 1 0.5""#));

        let back = VtiImage::from_bytes(&image.to_bytes()).unwrap();
        assert_eq!(back, image);
        assert_eq!(back.extent, [4, 3, 2]);
        assert_eq!(back.origin, [0.25, 0.5, 0.25]);
        assert_eq!(back.spacing, [0.5, 1.0, 0.5]);
        for k in 0..2 {
            for j in 0..3 {
                for i in 0..4 {
                    let index = i + 4 * (j + 3 * k);
                    assert_eq!(
                        back.values[index].to_bits(),
                        field.value(i as isize, j as isize, k as isize).to_bits(),
                        "value ({i}, {j}, {k}) changed"
                    );
                }
            }
        }
    }

    #[test]
    fn three_d_face_field_keeps_its_origin() {
        let grid = Grid3D::new(1.0, 2.0, 3.0, 3.0, 5.0, 6.0, 4, 6, 3).unwrap();
        let z_faces = Scalar3D::constant(grid.clone(), Location3D::ZFace, 1.0);
        let image = VtiImage::from_scalar3d(&z_faces, "face");
        assert_eq!(image.extent, [4, 6, 4]);
        assert_eq!(image.origin, [1.25, 2.25, 3.0]);
        assert_eq!(image.spacing, [0.5, 0.5, 1.0]);
    }

    fn known_velocity() -> Vector3D {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 3.0, 2.0, 2.0, 3, 2, 2).unwrap();
        let mut velocity = Vector3D::vector_cell(grid);
        for (i, j, k) in
            (0..2).flat_map(|k| (0..2).flat_map(move |j| (0..3).map(move |i| (i, j, k))))
        {
            velocity.set(i, j, k, [i as f64, 10.0 + j as f64, 100.0 + k as f64]);
        }
        velocity
    }

    fn appended_start(bytes: &[u8]) -> usize {
        let marker = super::find_bytes(bytes, b"<AppendedData").unwrap();
        marker
            + bytes[marker..]
                .iter()
                .position(|byte| *byte == b'_')
                .unwrap()
            + 1
    }

    #[test]
    fn escaped_field_and_active_array_names_round_trip() {
        let frame = VtiFrame::from_vector3d(&known_velocity(), r#"a < "b" & c > &amp;"#);
        assert_eq!(VtiFrame::from_bytes(&frame.to_bytes()).unwrap(), frame);
    }

    #[test]
    fn malformed_sizes_are_errors() {
        let mut image = VtiImage::from_scalar(&known_field(), "s");
        let mut bytes = image.to_bytes();
        let start = appended_start(&bytes);
        bytes[start..start + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            VtiImage::from_bytes(&bytes),
            Err(VtiError::Malformed(_))
        ));

        image.extent = [usize::MAX, 2, 1];
        assert!(matches!(
            VtiImage::from_bytes(&image.to_bytes()),
            Err(VtiError::Malformed(_))
        ));
    }

    #[test]
    fn reads_legacy_vector_frame_with_a_shared_length_prefix() {
        let frame = VtiFrame::from_vector3d(&known_velocity(), "v");
        let bytes = frame.to_bytes();
        let start = appended_start(&bytes);
        let head = std::str::from_utf8(&bytes[..start]).unwrap();
        let mut legacy = head
            .replace(r#"offset="296""#, r#"offset="288""#)
            .into_bytes();
        legacy.extend_from_slice(&384_u64.to_le_bytes());
        legacy.extend_from_slice(&bytes[start + 8..start + 296]);
        legacy.extend_from_slice(&bytes[start + 304..]);
        assert_eq!(VtiFrame::from_bytes(&legacy).unwrap(), frame);
    }

    /// Decodes the appended payload straight from the bytes, without using the
    /// crate's reader, so the test can judge the file rather than trust it.
    fn independent_payload(bytes: &[u8], offset: usize) -> Vec<f64> {
        let start = appended_start(bytes) + offset;
        let mut len = [0u8; 8];
        len.copy_from_slice(&bytes[start..start + 8]);
        let declared = u64::from_le_bytes(len) as usize;
        let body = &bytes[start + 8..start + 8 + declared];
        body.chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn vector_frame_writes_u_v_w_component_order() {
        let velocity = known_velocity();
        let frame = VtiFrame::from_vector3d(&velocity, "velocity");

        let bytes = frame.to_bytes();
        let head = String::from_utf8(
            bytes[..super::find_bytes(&bytes, b"<AppendedData").unwrap()].to_vec(),
        )
        .unwrap();
        assert!(
            head.contains(r#"<DataArray type="Float64" Name="velocity" NumberOfComponents="3""#)
        );
        assert!(head.contains(
            r#"<DataArray type="Float64" Name="velocity_magnitude" NumberOfComponents="1""#
        ));
        assert!(head.contains(r#"Vectors="velocity""#));
        assert!(head.contains(r#"Scalars="velocity_magnitude""#));

        let payload = independent_payload(&bytes, 0);
        assert_eq!(payload.len(), 12 * 3);
        // The second offset includes the velocity array's length prefix.
        assert!(head.contains(r#"NumberOfComponents="1" format="appended" offset="296""#));
        let magnitude = independent_payload(&bytes, 296);
        assert_eq!(magnitude.len(), 12);
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..3 {
                    let point = i + 3 * (j + 2 * k);
                    let at = point * 3;
                    assert_eq!(payload[at], i as f64, "u of point {point}");
                    assert_eq!(payload[at + 1], 10.0 + j as f64, "v of point {point}");
                    assert_eq!(payload[at + 2], 100.0 + k as f64, "w of point {point}");
                    let expected = (i as f64).hypot(10.0 + j as f64).hypot(100.0 + k as f64);
                    assert_eq!(magnitude[point].to_bits(), expected.to_bits());
                }
            }
        }

        let back = VtiFrame::from_bytes(&bytes).unwrap();
        assert_eq!(back, frame);
        assert_eq!(back.fields[0].components, 3);
        assert_eq!(back.fields[0].values, frame.fields[0].values);
        assert_eq!(back.origin, [0.5, 0.5, 0.5]);
        assert_eq!(back.spacing, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn two_d_velocity_gets_a_zero_z_component() {
        let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 2, 2).unwrap();
        let mut velocity = Vector2D::vector_cell(grid);
        velocity.set(0, 0, [1.5, -2.0]);
        velocity.set(1, 0, [-0.5, 4.0]);
        velocity.set(0, 1, [0.25, 0.0]);
        velocity.set(1, 1, [7.0, -1.0]);

        let frame = VtiFrame::from_vector2d(&velocity, "velocity");
        assert_eq!(frame.extent, [2, 2, 1]);
        assert_eq!(frame.origin, [0.5, 0.25, 0.0]);
        assert_eq!(frame.spacing, [1.0, 0.5, 1.0]);

        let payload = independent_payload(&frame.to_bytes(), 0);
        assert_eq!(&payload[..3], &[1.5, -2.0, 0.0]);
        assert_eq!(&payload[3..6], &[-0.5, 4.0, 0.0]);
        assert_eq!(&payload[6..9], &[0.25, 0.0, 0.0]);
        assert_eq!(&payload[9..12], &[7.0, -1.0, 0.0]);

        let back = VtiFrame::from_bytes(&frame.to_bytes()).unwrap();
        assert_eq!(back, frame);
    }

    #[test]
    fn truncated_payload_is_rejected() {
        let image = VtiImage::from_scalar(&known_field(), "t");
        let mut bytes = image.to_bytes();
        let split = super::find_bytes(&bytes, b"<AppendedData").unwrap();
        bytes.truncate(split + 8 + 24);
        assert!(matches!(
            VtiImage::from_bytes(&bytes),
            Err(VtiError::Malformed(_))
        ));
    }

    #[test]
    fn missing_header_field_is_rejected() {
        let image = VtiImage::from_scalar(&known_field(), "t");
        let bytes = image.to_bytes();
        let split = super::find_bytes(&bytes, b"<AppendedData").unwrap();
        let head = header_of(&image);
        assert!(head.contains(r#"Origin="0.5 0.5 0""#));
        let mut broken = head.replace(r#" Origin="0.5 0.5 0""#, "").into_bytes();
        broken.extend_from_slice(&bytes[split..]);
        assert!(matches!(
            VtiImage::from_bytes(&broken),
            Err(VtiError::Malformed(_))
        ));
    }

    #[test]
    fn a_lattice_that_does_not_start_at_index_zero_keeps_its_place() {
        let image = VtiImage {
            name: "u".into(),
            extent: [2, 3, 1],
            origin: [1.0, 2.0, 3.0],
            spacing: [0.5, 0.25, 1.0],
            values: (0..6).map(f64::from).collect(),
        };
        let from = b"0 1 0 2 0 0";
        let to = b"4 5 2 4 0 0";
        let mut bytes = image.to_bytes();
        while let Some(at) = bytes.windows(from.len()).position(|part| part == from) {
            bytes[at..at + from.len()].copy_from_slice(to);
        }
        let read = VtiImage::from_bytes(&bytes).unwrap();
        assert_eq!(read.origin, [3.0, 2.5, 3.0]);
        assert_eq!((read.extent, read.values), (image.extent, image.values));
    }
}
