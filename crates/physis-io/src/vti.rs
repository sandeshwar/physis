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

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::mem::size_of;
use std::path::Path;

use physis_discir::{Location, Scalar2D};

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

    /// Number of payload bytes the appended block declares.
    pub fn payload_len(&self) -> usize {
        self.values.len() * size_of::<f64>()
    }

    /// Serialises the whole file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let extent = self.extent_list();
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
        let origin = parse_triple(attr(head, "Origin")?)?;
        let spacing = parse_triple(attr(head, "Spacing")?)?;
        let whole = parse_extent(attr(head, "WholeExtent")?)?;
        let piece = parse_extent(attr(head, "Extent")?)?;
        if whole != piece {
            return Err(VtiError::Malformed(
                "Piece Extent differs from WholeExtent".into(),
            ));
        }
        if !head.contains(r#"type="Float64""#) {
            return Err(VtiError::Malformed(
                "only Float64 arrays are supported".into(),
            ));
        }
        let name = attr(head, "Name")?.to_string();

        let after_tag = &bytes[marker..];
        let tag_end = find_bytes(after_tag, b">")
            .ok_or(VtiError::Malformed("unterminated <AppendedData>".into()))?;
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
        let mut len = [0u8; 8];
        len.copy_from_slice(
            payload
                .get(..8)
                .ok_or(VtiError::Malformed("truncated block length".into()))?,
        );
        let declared = u64::from_le_bytes(len);
        let body = payload
            .get(8..8 + declared as usize)
            .ok_or(VtiError::Malformed("truncated appended block".into()))?;

        let count = whole[0] * whole[1] * whole[2];
        if body.len() != count * size_of::<f64>() {
            return Err(VtiError::Malformed(format!(
                "block holds {} values, extent needs {count}",
                body.len() / size_of::<f64>()
            )));
        }
        let values = body
            .chunks_exact(size_of::<f64>())
            .map(|chunk| {
                let mut raw = [0u8; 8];
                raw.copy_from_slice(chunk);
                f64::from_le_bytes(raw)
            })
            .collect();
        Ok(Self {
            name,
            extent: whole,
            origin,
            spacing,
            values,
        })
    }

    fn extent_list(&self) -> String {
        format!(
            "0 {} 0 {} 0 {}",
            self.extent[0].saturating_sub(1),
            self.extent[1].saturating_sub(1),
            self.extent[2].saturating_sub(1)
        )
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

fn parse_extent(text: &str) -> Result<[usize; 3], VtiError> {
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
        counts[axis] = pair[1] - pair[0] + 1;
    }
    Ok(counts)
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
    use super::{VtiError, VtiImage};
    use physis_discir::{Grid2D, Location, Scalar2D};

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
}
