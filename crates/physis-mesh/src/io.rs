//! Mesh file readers for physis-mesh.

//! Supported input formats:
//!
//! - Wavefront OBJ: vertex (v) lines and face (f) lines. Face tokens may be
//!   plain vertex indices or slash forms carrying texture / normal indices
//!   (v, v/vt, v/vt/vn, v//vn). Polygons are fan-triangulated. Indices are
//!   1-based, with negative relative indices understood. All other lines
//!   (comments, vt, vn, o, g, s, materials, ...) are ignored.
//! - STL: ASCII STL (solid / facet / outer loop / vertex / endloop) and
//!   binary STL (80-byte header, little-endian uint32 triangle count at
//!   offset 80, 50 bytes per triangle). Vertices are welded by exact
//!   coordinates, so shared corners become shared nodes.
//! - Gmsh mesh format 2.2 only: the Nodes and Elements sections, keeping
//!   4-node tetrahedral elements (type 4) and ignoring point elements
//!   (type 15). Arbitrary node ids are remapped to 0-based positions.
//! - STEP (ISO 10303-21 text): a CARTESIAN_POINT extractor only; see the
//!   read_step_points documentation.
//!
//! Everything here is std-only and works on in-memory text or bytes; callers
//! own reading files from disk.

use crate::mesh::{MeshError, Point, TetMesh, TriMesh};
use std::collections::HashMap;

fn invalid_input(message: String) -> MeshError {
    MeshError::InvalidInput(message)
}

fn parse_f64(token: &str, context: &str) -> Result<f64, MeshError> {
    token
        .parse::<f64>()
        .map_err(|_| invalid_input(format!("invalid numeric value '{token}' in {context}")))
}

/// Resolve an OBJ face index token (already split at the first slash) to a
/// 0-based node index. Positive tokens are 1-based; negative tokens count
/// back from the most recently defined vertex. Zero is not a valid OBJ
/// vertex index. The error payload is the resolved 0-based index for
/// positive overflow, or the magnitude of the token for negative underflow.
fn resolve_obj_index(raw: i64, node_count: usize) -> Result<usize, MeshError> {
    if raw == 0 {
        return Err(MeshError::IndexOutOfBounds(0));
    }
    if raw > 0 {
        let resolved = (raw - 1) as usize;
        if resolved >= node_count {
            return Err(MeshError::IndexOutOfBounds(resolved));
        }
        Ok(resolved)
    } else {
        let resolved = node_count as i64 + raw;
        if resolved < 0 {
            return Err(MeshError::IndexOutOfBounds(raw.unsigned_abs() as usize));
        }
        Ok(resolved as usize)
    }
}

/// Read a Wavefront OBJ mesh from text.
///
/// Vertex lines contribute three coordinates each (any extra components,
/// such as a homogeneous w, are ignored). Face lines may name polygons of
/// any size; each polygon is fan-triangulated around its first vertex.
/// Face tokens may be in plain or slash form; only the part before the
/// first slash is the vertex index.
///
/// Errors: EmptyMesh when the text defines no faces, IndexOutOfBounds for
/// a face index that does not refer to an already-defined vertex, and
/// InvalidInput for malformed vertex or face tokens.
pub fn read_obj(text: &str) -> Result<TriMesh, MeshError> {
    let mut nodes: Vec<Point> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for (line_number, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        match kind {
            "v" => {
                let tokens: Vec<&str> = parts.take(3).collect();
                if tokens.len() < 3 {
                    return Err(invalid_input(format!(
                        "OBJ vertex on line {} has {} coordinate(s), expected 3",
                        line_number + 1,
                        tokens.len()
                    )));
                }
                let mut point: Point = [0.0; 3];
                for (slot, token) in tokens.iter().enumerate() {
                    point[slot] = parse_f64(token, "OBJ vertex")?;
                }
                nodes.push(point);
            }
            "f" => {
                let tokens: Vec<&str> = parts.collect();
                if tokens.len() < 3 {
                    return Err(invalid_input(format!(
                        "OBJ face on line {} has {} vertex token(s), expected at least 3",
                        line_number + 1,
                        tokens.len()
                    )));
                }
                let mut face: Vec<usize> = Vec::with_capacity(tokens.len());
                for token in &tokens {
                    let index_token = token.split('/').next().unwrap_or("");
                    let raw: i64 = index_token.parse().map_err(|_| {
                        invalid_input(format!(
                            "invalid OBJ face vertex token '{token}' on line {}",
                            line_number + 1
                        ))
                    })?;
                    face.push(resolve_obj_index(raw, nodes.len())?);
                }
                for window in 1..face.len() - 1 {
                    tris.push([face[0], face[window], face[window + 1]]);
                }
            }
            _ => continue,
        }
    }
    if tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriMesh { nodes, tris })
}

fn weld_vertex(
    nodes: &mut Vec<Point>,
    index_by_bits: &mut HashMap<(u64, u64, u64), usize>,
    point: Point,
) -> usize {
    let key = (point[0].to_bits(), point[1].to_bits(), point[2].to_bits());
    if let Some(&existing) = index_by_bits.get(&key) {
        return existing;
    }
    let fresh = nodes.len();
    nodes.push(point);
    index_by_bits.insert(key, fresh);
    fresh
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn parse_binary_stl(bytes: &[u8], triangle_count: usize) -> Result<TriMesh, MeshError> {
    let expected = triangle_count
        .checked_mul(50)
        .and_then(|body| 84usize.checked_add(body))
        .ok_or_else(|| {
            invalid_input(format!(
                "binary STL triangle count {triangle_count} overflows the size calculation"
            ))
        })?;
    if bytes.len() < expected {
        return Err(invalid_input(format!(
            "truncated binary STL: header declares {triangle_count} triangles ({expected} bytes) but input has {} bytes",
            bytes.len()
        )));
    }
    let mut nodes: Vec<Point> = Vec::new();
    let mut index_by_bits: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(triangle_count);
    for triangle in 0..triangle_count {
        let base = 84 + triangle * 50;
        let mut tri: [usize; 3] = [0; 3];
        for (corner, slot) in tri.iter_mut().enumerate() {
            let offset = base + 12 + corner * 12;
            let point: Point = [
                read_f32_le(bytes, offset) as f64,
                read_f32_le(bytes, offset + 4) as f64,
                read_f32_le(bytes, offset + 8) as f64,
            ];
            *slot = weld_vertex(&mut nodes, &mut index_by_bits, point);
        }
        tris.push(tri);
    }
    if tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriMesh { nodes, tris })
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<TriMesh, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| invalid_input(format!("ASCII STL is not valid UTF-8: {error}")))?;
    let mut nodes: Vec<Point> = Vec::new();
    let mut index_by_bits: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut facet: Vec<Point> = Vec::new();
    for raw_line in text.lines() {
        let tokens: Vec<&str> = raw_line.split_whitespace().collect();
        let Some(first) = tokens.first() else {
            continue;
        };
        if first.eq_ignore_ascii_case("vertex") {
            if tokens.len() < 4 {
                return Err(invalid_input(format!(
                    "ASCII STL vertex line has {} token(s), expected a keyword and 3 coordinates",
                    tokens.len()
                )));
            }
            facet.push([
                parse_f64(tokens[1], "ASCII STL vertex")?,
                parse_f64(tokens[2], "ASCII STL vertex")?,
                parse_f64(tokens[3], "ASCII STL vertex")?,
            ]);
        } else if first.eq_ignore_ascii_case("endfacet") {
            if facet.len() != 3 {
                return Err(invalid_input(format!(
                    "ASCII STL facet closed with {} vertex line(s), expected 3",
                    facet.len()
                )));
            }
            let mut tri: [usize; 3] = [0; 3];
            for (corner, point) in facet.iter().enumerate() {
                tri[corner] = weld_vertex(&mut nodes, &mut index_by_bits, *point);
            }
            tris.push(tri);
            facet.clear();
        }
    }
    if !facet.is_empty() {
        return Err(invalid_input(format!(
            "truncated ASCII STL: facet with {} vertex line(s) is missing its endfacet",
            facet.len()
        )));
    }
    if tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriMesh { nodes, tris })
}

fn starts_with_solid(bytes: &[u8]) -> bool {
    let mut start = 0;
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        start = 3;
    }
    while start < bytes.len() && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    bytes.len() - start >= 5 && bytes[start..start + 5].eq_ignore_ascii_case(b"solid")
}

/// Read an STL mesh from bytes, auto-detecting the binary and ASCII forms.
///
/// Binary detection: when the input is at least 84 bytes and its size
/// matches the triangle count stored at offset 80 (84 + 50 * count bytes
/// in total), the input is binary, even if the 80-byte header happens to
/// start with the word solid. A non-ASCII input whose declared size
/// exceeds the available bytes is reported as truncated. ASCII detection:
/// otherwise, input whose first word is solid is parsed as ASCII STL.
/// Vertices are welded by exact coordinate bits in both forms.
///
/// Errors: EmptyMesh for a well-formed STL with no triangles,
/// InvalidInput for truncated or malformed input.
pub fn read_stl(bytes: &[u8]) -> Result<TriMesh, MeshError> {
    if bytes.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    let ascii = starts_with_solid(bytes);
    if bytes.len() >= 84 {
        let triangle_count =
            u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let expected = triangle_count
            .checked_mul(50)
            .and_then(|body| 84usize.checked_add(body));
        let Some(expected) = expected else {
            return Err(invalid_input(format!(
                "binary STL triangle count {triangle_count} overflows the size calculation"
            )));
        };
        if bytes.len() == expected {
            return parse_binary_stl(bytes, triangle_count);
        }
        if !ascii {
            if bytes.len() < expected {
                return Err(invalid_input(format!(
                    "truncated binary STL: header declares {triangle_count} triangles ({expected} bytes) but input has {} bytes",
                    bytes.len()
                )));
            }
            return parse_binary_stl(bytes, triangle_count);
        }
    }
    if ascii {
        parse_ascii_stl(bytes)
    } else {
        Err(invalid_input(format!(
            "truncated or unrecognized STL input: {} bytes, neither a binary STL size nor an ASCII solid header",
            bytes.len()
        )))
    }
}

fn next_nonempty_line<'a>(lines: &[&'a str], index: &mut usize) -> Option<&'a str> {
    while *index < lines.len() {
        let line = lines[*index];
        *index += 1;
        if !line.trim().is_empty() {
            return Some(line);
        }
    }
    None
}

fn parse_gmsh_count(line: &str, section: &str) -> Result<usize, MeshError> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() != 1 {
        return Err(invalid_input(format!(
            "Gmsh {section} count line '{line}' does not hold exactly one count"
        )));
    }
    tokens[0]
        .parse::<usize>()
        .map_err(|_| invalid_input(format!("invalid Gmsh {section} count '{}'", tokens[0])))
}

fn gmsh_node_error(node_id: i64) -> MeshError {
    MeshError::IndexOutOfBounds(if node_id >= 0 { node_id as usize } else { 0 })
}

/// Read a Gmsh 2.2 tetrahedral mesh from text.
///
/// Only format version 2.2 is supported; any other version named in the
/// MeshFormat section is rejected as UnsupportedFormat, as is any element
/// type other than 4 (4-node tetrahedron, kept) and 15 (point, ignored).
/// Node ids may be arbitrary and non-contiguous; they are remapped to
/// 0-based positions in the order the nodes are listed, and every element
/// node reference is validated against that map.
///
/// Errors: UnsupportedFormat for the format version or an element type,
/// IndexOutOfBounds for a reference to an unlisted node id, EmptyMesh when
/// no tetrahedral elements survive, and InvalidInput for malformed or
/// truncated sections.
pub fn read_gmsh(text: &str) -> Result<TetMesh, MeshError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut version: Option<String> = None;
    let mut scan = 0;
    while let Some(line) = next_nonempty_line(&lines, &mut scan) {
        if line.trim() == "$MeshFormat" {
            if let Some(version_line) = next_nonempty_line(&lines, &mut scan) {
                version = version_line.split_whitespace().next().map(str::to_string);
            }
            break;
        }
    }
    let Some(version) = version else {
        return Err(MeshError::UnsupportedFormat(
            "Gmsh file has no MeshFormat section; only Gmsh 2.2 is supported".to_string(),
        ));
    };
    if version != "2.2" {
        return Err(MeshError::UnsupportedFormat(format!(
            "unsupported Gmsh format version {version}; only 2.2 is supported"
        )));
    }
    let mut nodes: Vec<Point> = Vec::new();
    let mut index_by_id: HashMap<i64, usize> = HashMap::new();
    let mut raw_tets: Vec<[i64; 4]> = Vec::new();
    let mut point_node_ids: Vec<i64> = Vec::new();
    let mut seen_nodes = false;
    let mut seen_elements = false;
    let mut index = 0;
    while index < lines.len() {
        let trimmed = lines[index].trim();
        index += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "$Nodes" {
            seen_nodes = true;
            let Some(count_line) = next_nonempty_line(&lines, &mut index) else {
                return Err(invalid_input(
                    "truncated Gmsh file: Nodes section has no count line".to_string(),
                ));
            };
            let count = parse_gmsh_count(count_line, "Nodes")?;
            for _ in 0..count {
                let Some(node_line) = next_nonempty_line(&lines, &mut index) else {
                    return Err(invalid_input(format!(
                        "truncated Gmsh Nodes section: expected {count} node lines"
                    )));
                };
                if node_line.trim().starts_with('$') {
                    return Err(invalid_input(format!(
                        "truncated Gmsh Nodes section: expected {count} node lines"
                    )));
                }
                let tokens: Vec<&str> = node_line.split_whitespace().collect();
                if tokens.len() < 4 {
                    return Err(invalid_input(format!(
                        "Gmsh node line '{node_line}' has {} token(s), expected an id and 3 coordinates",
                        tokens.len()
                    )));
                }
                let node_id: i64 = tokens[0]
                    .parse()
                    .map_err(|_| invalid_input(format!("invalid Gmsh node id '{}'", tokens[0])))?;
                let point: Point = [
                    parse_f64(tokens[1], "Gmsh node")?,
                    parse_f64(tokens[2], "Gmsh node")?,
                    parse_f64(tokens[3], "Gmsh node")?,
                ];
                if index_by_id.contains_key(&node_id) {
                    return Err(invalid_input(format!("duplicate Gmsh node id {node_id}")));
                }
                index_by_id.insert(node_id, nodes.len());
                nodes.push(point);
            }
        } else if trimmed == "$Elements" {
            seen_elements = true;
            let Some(count_line) = next_nonempty_line(&lines, &mut index) else {
                return Err(invalid_input(
                    "truncated Gmsh file: Elements section has no count line".to_string(),
                ));
            };
            let count = parse_gmsh_count(count_line, "Elements")?;
            for _ in 0..count {
                let Some(element_line) = next_nonempty_line(&lines, &mut index) else {
                    return Err(invalid_input(format!(
                        "truncated Gmsh Elements section: expected {count} element lines"
                    )));
                };
                if element_line.trim().starts_with('$') {
                    return Err(invalid_input(format!(
                        "truncated Gmsh Elements section: expected {count} element lines"
                    )));
                }
                let mut ints: Vec<i64> = Vec::new();
                for token in element_line.split_whitespace() {
                    let value: i64 = token.parse().map_err(|_| {
                        invalid_input(format!(
                            "invalid Gmsh element token '{token}' in line '{element_line}'"
                        ))
                    })?;
                    ints.push(value);
                }
                if ints.len() < 3 {
                    return Err(invalid_input(format!(
                        "Gmsh element line '{element_line}' has {} token(s), expected an id, a type and a tag count",
                        ints.len()
                    )));
                }
                let element_id = ints[0];
                let element_type = ints[1];
                let num_tags: i64 = ints[2];
                if num_tags < 0 {
                    return Err(invalid_input(format!(
                        "Gmsh element {element_id} has a negative tag count {num_tags}"
                    )));
                }
                let tags_end = 3 + num_tags as usize;
                match element_type {
                    4 => {
                        if ints.len() < tags_end + 4 {
                            return Err(invalid_input(format!(
                                "Gmsh tet element {element_id} has {} node id(s), expected 4",
                                ints.len().saturating_sub(tags_end)
                            )));
                        }
                        if ints.len() > tags_end + 4 {
                            return Err(invalid_input(format!(
                                "Gmsh tet element {element_id} has {} node id(s), expected 4",
                                ints.len() - tags_end
                            )));
                        }
                        raw_tets.push([
                            ints[tags_end],
                            ints[tags_end + 1],
                            ints[tags_end + 2],
                            ints[tags_end + 3],
                        ]);
                    }
                    15 => {
                        if ints.len() != tags_end + 1 {
                            return Err(invalid_input(format!(
                                "Gmsh point element {element_id} has {} node id(s), expected 1",
                                ints.len().saturating_sub(tags_end)
                            )));
                        }
                        point_node_ids.push(ints[tags_end]);
                    }
                    other => {
                        return Err(MeshError::UnsupportedFormat(format!(
                            "unsupported Gmsh element type {other} (element {element_id}); only type 4 (4-node tetrahedral) and type 15 (point) are supported"
                        )));
                    }
                }
            }
        }
    }
    if !seen_nodes || !seen_elements {
        return Err(invalid_input(format!(
            "Gmsh file is missing a required section (Nodes present: {seen_nodes}, Elements present: {seen_elements})"
        )));
    }
    for node_id in &point_node_ids {
        if !index_by_id.contains_key(node_id) {
            return Err(gmsh_node_error(*node_id));
        }
    }
    let mut tets: Vec<[usize; 4]> = Vec::with_capacity(raw_tets.len());
    for raw in &raw_tets {
        let mut tet: [usize; 4] = [0; 4];
        for (slot, node_id) in raw.iter().enumerate() {
            match index_by_id.get(node_id) {
                Some(&resolved) => tet[slot] = resolved,
                None => return Err(gmsh_node_error(*node_id)),
            }
        }
        tets.push(tet);
    }
    if tets.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TetMesh { nodes, tets })
}

fn find_keyword(bytes: &[u8], keyword: &[u8], from: usize) -> Option<usize> {
    if keyword.is_empty() || bytes.len() < keyword.len() || from > bytes.len() - keyword.len() {
        return None;
    }
    (from..=bytes.len() - keyword.len())
        .find(|&i| bytes[i..i + keyword.len()].eq_ignore_ascii_case(keyword))
}

/// Extract the coordinate triple of every CARTESIAN_POINT entity in STEP
/// text (ISO 10303-21), in file order.
///
/// This is a point extractor, not a STEP geometry kernel: full STEP brep
/// evaluation is unsupported. Surfaces, solids, placements, units and
/// every other entity are ignored; only the parenthesized coordinate
/// triple following each CARTESIAN_POINT keyword is read. Coordinates may
/// be written as integers, decimals, or in exponent form.
///
/// Errors: UnsupportedFormat when the text contains no CARTESIAN_POINT
/// entity at all, and InvalidInput when a CARTESIAN_POINT keyword is not
/// followed by a well-formed three-number coordinate list.
pub fn read_step_points(text: &str) -> Result<Vec<Point>, MeshError> {
    let bytes = text.as_bytes();
    let keyword: &[u8] = b"CARTESIAN_POINT";
    let mut points: Vec<Point> = Vec::new();
    let mut cursor = 0;
    while let Some(found) = find_keyword(bytes, keyword, cursor) {
        let search_from = found + keyword.len();
        let Some(outer_relative) = text[search_from..].find('(') else {
            return Err(invalid_input(format!(
                "malformed CARTESIAN_POINT near byte {found}: no coordinate list follows the keyword"
            )));
        };
        let outer_open = search_from + outer_relative;
        let Some(inner_relative) = text[outer_open + 1..].find('(') else {
            return Err(invalid_input(format!(
                "malformed CARTESIAN_POINT near byte {found}: coordinate list is missing"
            )));
        };
        let inner_open = outer_open + 1 + inner_relative;
        let Some(inner_close_relative) = text[inner_open + 1..].find(')') else {
            return Err(invalid_input(format!(
                "malformed CARTESIAN_POINT near byte {found}: coordinate list is not closed"
            )));
        };
        let inner_close = inner_open + 1 + inner_close_relative;
        let inner = &text[inner_open + 1..inner_close];
        let coords: Vec<&str> = inner.split(',').map(str::trim).collect();
        if coords.len() != 3 {
            return Err(invalid_input(format!(
                "CARTESIAN_POINT near byte {found} has {} coordinate(s) in '{inner}', expected 3",
                coords.len()
            )));
        }
        points.push([
            parse_f64(coords[0], "STEP CARTESIAN_POINT")?,
            parse_f64(coords[1], "STEP CARTESIAN_POINT")?,
            parse_f64(coords[2], "STEP CARTESIAN_POINT")?,
        ]);
        cursor = inner_close + 1;
    }
    if points.is_empty() {
        return Err(MeshError::UnsupportedFormat(
            "no CARTESIAN_POINT entities found; full STEP brep evaluation is unsupported and only CARTESIAN_POINT coordinate extraction is implemented".to_string(),
        ));
    }
    Ok(points)
}

/// Axis-aligned bounding box of a point set, as (minimum, maximum) corners.
///
/// Errors: EmptyMesh for an empty point set.
pub fn bbox(points: &[Point]) -> Result<(Point, Point), MeshError> {
    let Some(first) = points.first() else {
        return Err(MeshError::EmptyMesh);
    };
    let mut min = *first;
    let mut max = *first;
    for point in &points[1..] {
        for axis in 0..3 {
            if point[axis] < min[axis] {
                min[axis] = point[axis];
            }
            if point[axis] > max[axis] {
                max[axis] = point[axis];
            }
        }
    }
    Ok((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshError;

    #[test]
    fn obj_quad_face_becomes_two_triangles() {
        let text = r#"v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
"#;
        let mesh = read_obj(text).expect("quad OBJ should parse");
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.tris, [[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn obj_negative_indices_are_relative() {
        let text = r#"v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f -4 -3 -2 -1
"#;
        let mesh = read_obj(text).expect("negative-index OBJ should parse");
        assert_eq!(mesh.tris, [[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn obj_slash_token_faces() {
        let text = r#"v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vn 0 0 1
f 1/1/1 2/2/2 3/3/3
f 1/1 3/3 4/4
f 1//1 2//2 4//4
"#;
        let mesh = read_obj(text).expect("slash-token OBJ should parse");
        assert_eq!(mesh.tris, [[0, 1, 2], [0, 2, 3], [0, 1, 3]]);
    }

    #[test]
    fn obj_out_of_range_face_index_errors() {
        let text = r#"v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 99
"#;
        let error = read_obj(text).unwrap_err();
        assert!(matches!(error, MeshError::IndexOutOfBounds(_)));
    }

    #[test]
    fn obj_without_faces_is_empty_mesh() {
        let error = read_obj(
            "v 0 0 0
v 1 0 0
",
        )
        .unwrap_err();
        assert!(matches!(error, MeshError::EmptyMesh));
    }

    #[test]
    fn ascii_stl_single_triangle_is_welded() {
        let text = r#"solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
"#;
        let mesh = read_stl(text.as_bytes()).expect("ASCII STL should parse");
        assert_eq!(
            mesh.nodes,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(mesh.tris, [[0, 1, 2]]);
    }

    #[test]
    fn ascii_stl_shared_vertices_weld_across_facets() {
        let facet_a = "  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
";
        let facet_b = "  facet normal 0 0 1
    outer loop
      vertex 1 0 0
      vertex 1 1 0
      vertex 0 1 0
    endloop
  endfacet
";
        let text = format!(
            "solid pair
{facet_a}{facet_b}endsolid pair
"
        );
        let mesh = read_stl(text.as_bytes()).expect("two-facet ASCII STL should parse");
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.tris, [[0, 1, 2], [1, 3, 2]]);
    }

    fn binary_stl_one_triangle() -> Vec<u8> {
        let mut bytes = vec![0u8; 80];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let numbers: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for number in numbers {
            bytes.extend_from_slice(&number.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes
    }

    #[test]
    fn binary_stl_single_triangle() {
        let bytes = binary_stl_one_triangle();
        assert_eq!(bytes.len(), 84 + 50);
        let mesh = read_stl(&bytes).expect("binary STL should parse");
        assert_eq!(
            mesh.nodes,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(mesh.tris, [[0, 1, 2]]);
    }

    #[test]
    fn binary_stl_truncated_input_is_invalid() {
        let mut bytes = vec![0u8; 80];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 10]);
        let error = read_stl(&bytes).unwrap_err();
        assert!(matches!(error, MeshError::InvalidInput(_)));
    }

    const GMSH_22_SINGLE_TET: &str = r#"$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
10 0 0 0
20 1 0 0
30 0 1 0
42 0 0 1
$EndNodes
$Elements
2
1 15 2 0 1 10
2 4 2 0 1 10 20 30 42
$EndElements
"#;

    #[test]
    fn gmsh_22_single_tet_with_noncontiguous_ids() {
        let mesh = read_gmsh(GMSH_22_SINGLE_TET).expect("Gmsh 2.2 tet should parse");
        assert_eq!(
            mesh.nodes,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        );
        assert_eq!(mesh.tets, [[0, 1, 2, 3]]);
    }

    #[test]
    fn gmsh_41_header_is_unsupported() {
        let text = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
0
"#;
        let error = read_gmsh(text).unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
    }

    #[test]
    fn gmsh_other_element_type_is_unsupported_and_named() {
        let text = r#"$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
2
10 0 0 0
20 1 0 0
$EndNodes
$Elements
1
7 2 2 0 1 10 20
$EndElements
"#;
        let error = read_gmsh(text).unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
        assert!(error.to_string().contains("element type 2"));
    }

    #[test]
    fn gmsh_unknown_node_reference_is_out_of_bounds() {
        let text = "$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
10 0 0 0
20 1 0 0
30 0 1 0
42 0 0 1
$EndNodes
$Elements
1
2 4 2 0 1 10 20 30 99
$EndElements
";
        let error = read_gmsh(text).unwrap_err();
        assert!(matches!(error, MeshError::IndexOutOfBounds(_)));
    }

    #[test]
    fn step_cartesian_points_including_exponent_form() {
        let text = r#"ISO-10303-21;
HEADER;
ENDSEC;
DATA;
#1 = CARTESIAN_POINT ( 'origin', ( 0.0, 0.0, 0.0 ) );
#2 = DIRECTION ( '', ( 0.0, 0.0, 1.0 ) );
#3 = CARTESIAN_POINT ( '', ( 1, 2.5, -3.25 ) );
#4 = CARTESIAN_POINT ( 'far', ( 1.0E2, -2.5e-1, 3 ) );
ENDSEC;
END-ISO-10303-21;
"#;
        let points = read_step_points(text).expect("STEP points should parse");
        assert_eq!(
            points,
            [[0.0, 0.0, 0.0], [1.0, 2.5, -3.25], [100.0, -0.25, 3.0]]
        );
    }

    #[test]
    fn step_without_cartesian_points_is_unsupported() {
        let error = read_step_points(
            "ISO-10303-21;
DATA;
#1 = DIRECTION('',(0.,0.,1.));
ENDSEC;
",
        )
        .unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
    }

    #[test]
    fn bbox_covers_point_extremes() {
        let points: [Point; 3] = [[0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [-1.0, 5.0, 2.0]];
        let (min, max) = bbox(&points).expect("bbox of nonempty points");
        assert_eq!(min, [-1.0, -2.0, 0.0]);
        assert_eq!(max, [1.0, 5.0, 3.0]);
    }
}
