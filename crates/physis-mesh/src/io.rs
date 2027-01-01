//! Mesh file readers for physis-mesh.

//! Supported input formats:
//!
//! - Wavefront OBJ: vertex (v) lines and face (f) lines. Face tokens may be
//!   plain vertex indices or slash forms carrying texture / normal indices
//!   (v, v/vt, v/vt/vn, v//vn). Polygons are fan-triangulated. Indices are
//!   1-based, with negative relative indices understood. All other lines
//!   (comments, vt, vn, o, g, s, materials, ...) are ignored.
//!   A vertex line may carry a fourth homogeneous weight component w;
//!   the stored coordinates are then x/w, y/w, z/w, and w must be finite
//!   and nonzero. Inline `#` comments are stripped.
//! - STL: ASCII STL (solid / facet / outer loop / vertex / endloop) and
//!   binary STL (80-byte header, little-endian uint32 triangle count at
//!   offset 80, 50 bytes per triangle). Vertices are welded by exact
//!   coordinates, identifying -0.0 with 0.0, so shared corners become
//!   shared nodes. Facet normals (ASCII facet lines and the binary
//!   normal record) must be finite.
//! - Gmsh mesh format 2.2 (read_gmsh) and 4.1 ASCII (read_gmsh41), routed
//!   together by read_gmsh_any: the Nodes and Elements sections, keeping
//!   4-node tetrahedral elements (type 4) and ignoring point elements
//!   (type 15). Arbitrary node ids are remapped to 0-based positions.
//!   Binary Gmsh 4.1 is rejected as UnsupportedFormat.
//! - STEP (ISO 10303-21 text): a CARTESIAN_POINT extractor (read_step_points)
//!   plus a brep-entity walker (read_step_brep_points) that collects the
//!   CARTESIAN_POINTs reachable from MANIFOLD_SOLID_BREP entities, lists
//!   entity types outside its known walker set, and a planar-face mesher
//!   (read_step_brep_mesh_detailed / read_step_brep_mesh) that triangulates
//!   ADVANCED_FACE entities bounded by straight edges on PLANE surfaces.
//!   Surfaces, curves and placements outside that subset are not evaluated.
//!
//! Everything here is std-only and works on in-memory text or bytes; callers
//! own reading files from disk.

use crate::mesh::{MeshError, Point, TetMesh, TriMesh};
use std::collections::{BTreeSet, HashMap, HashSet};

fn invalid_input(message: String) -> MeshError {
    MeshError::InvalidInput(message)
}

fn parse_f64(token: &str, context: &str) -> Result<f64, MeshError> {
    token
        .parse::<f64>()
        .map_err(|_| invalid_input(format!("invalid numeric value '{token}' in {context}")))
}

/// A node coordinate: a number that is finite. Rust reads `nan` and `inf` as
/// numbers, but no node can be there.
fn parse_coordinate(token: &str, context: &str) -> Result<f64, MeshError> {
    let value = parse_f64(token, context)?;
    if !value.is_finite() {
        return Err(invalid_input(format!(
            "coordinate '{token}' in {context} is not finite"
        )));
    }
    Ok(value)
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
/// Vertex lines contribute three coordinates each, optionally followed by
/// a homogeneous weight w: when present (and finite and nonzero, as the
/// legacy physis-sim reader requires) the stored point is (x, y, z) / w.
/// More than four tokens on a vertex line is InvalidInput. Face lines may
/// name polygons of any size; each polygon is fan-triangulated around its
/// first vertex. Face tokens may be in plain or slash form; only the part
/// before the first slash is the vertex index. Trailing `#` comments are
/// stripped from every line before tokenizing.
///
/// Errors: EmptyMesh when the text defines no faces, IndexOutOfBounds for
/// a face index that does not refer to an already-defined vertex, and
/// InvalidInput for malformed vertex or face tokens.
pub fn read_obj(text: &str) -> Result<TriMesh, MeshError> {
    let mut nodes: Vec<Point> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for (line_number, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        match kind {
            "v" => {
                let tokens: Vec<&str> = parts.collect();
                if tokens.len() < 3 {
                    return Err(invalid_input(format!(
                        "OBJ vertex on line {} has {} coordinate(s), expected 3",
                        line_number + 1,
                        tokens.len()
                    )));
                }
                if tokens.len() > 4 {
                    return Err(invalid_input(format!(
                        "OBJ vertex on line {} has {} token(s), expected 3 coordinates and an optional weight",
                        line_number + 1,
                        tokens.len()
                    )));
                }
                let mut point: Point = [0.0; 3];
                for (slot, token) in tokens.iter().take(3).enumerate() {
                    point[slot] = parse_coordinate(token, "OBJ vertex")?;
                }
                if let Some(weight) = tokens.get(3) {
                    let w = parse_f64(weight, "OBJ vertex weight")?;
                    if !w.is_finite() || w == 0.0 {
                        return Err(invalid_input(format!(
                            "OBJ vertex on line {} has invalid weight '{weight}', expected a finite nonzero weight",
                            line_number + 1
                        )));
                    }
                    point = point.map(|x| x / w);
                    if point.iter().any(|x| !x.is_finite()) {
                        return Err(invalid_input(format!(
                            "OBJ vertex on line {} overflows when divided by its weight '{weight}'",
                            line_number + 1
                        )));
                    }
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
    // Identify -0.0 with 0.0 (as the legacy physis-sim STL reader does):
    // generators routinely emit -0.0 for some occurrences of a corner that
    // other facets spell 0.0, and those occurrences are the same vertex.
    let key_bit = |x: f64| {
        if x == 0.0 {
            0.0f64.to_bits()
        } else {
            x.to_bits()
        }
    };
    let key = (key_bit(point[0]), key_bit(point[1]), key_bit(point[2]));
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
        // The legacy reader rejects a non-finite binary facet normal even
        // though TriMesh stores no normals; preserve that check here so
        // callers migrating from it keep the same accept/reject decision.
        let normal_is_finite =
            (0..3).all(|corner| read_f32_le(bytes, base + corner * 4).is_finite());
        if !normal_is_finite {
            return Err(invalid_input(format!(
                "binary STL triangle {triangle} has a non-finite normal"
            )));
        }
        let mut tri: [usize; 3] = [0; 3];
        for (corner, slot) in tri.iter_mut().enumerate() {
            let offset = base + 12 + corner * 12;
            let point: Point = [
                read_f32_le(bytes, offset) as f64,
                read_f32_le(bytes, offset + 4) as f64,
                read_f32_le(bytes, offset + 8) as f64,
            ];
            if point.iter().any(|coordinate| !coordinate.is_finite()) {
                return Err(invalid_input(format!(
                    "binary STL triangle {triangle} has a non-finite vertex"
                )));
            }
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
                parse_coordinate(tokens[1], "ASCII STL vertex")?,
                parse_coordinate(tokens[2], "ASCII STL vertex")?,
                parse_coordinate(tokens[3], "ASCII STL vertex")?,
            ]);
        } else if first.eq_ignore_ascii_case("facet")
            && tokens
                .get(1)
                .is_some_and(|token| token.eq_ignore_ascii_case("normal"))
        {
            // TriMesh stores no normals, but the legacy reader required
            // finite facet-normal coordinates; keep rejecting malformed
            // or non-finite normals here instead of silently dropping them.
            if tokens.len() < 5 {
                return Err(invalid_input(format!(
                    "ASCII STL facet normal line has {} token(s), expected a facet normal keyword and 3 coordinates",
                    tokens.len()
                )));
            }
            for token in &tokens[2..5] {
                let value = parse_f64(token, "ASCII STL facet normal")?;
                if !value.is_finite() {
                    return Err(invalid_input(format!(
                        "ASCII STL facet normal has a non-finite component '{token}'"
                    )));
                }
            }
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
/// Vertices are welded by exact coordinate bits in both forms, except
/// that -0.0 and 0.0 are identified. Facet normals must be finite: an
/// ASCII `facet normal` line with a missing or non-finite component and
/// a binary record with a non-finite normal are both InvalidInput.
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
///
/// Use read_gmsh_any to also accept Gmsh 4.1 ASCII input.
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
                    parse_coordinate(tokens[1], "Gmsh node")?,
                    parse_coordinate(tokens[2], "Gmsh node")?,
                    parse_coordinate(tokens[3], "Gmsh node")?,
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

fn peek_gmsh_format_tokens(text: &str) -> Option<Vec<String>> {
    let lines: Vec<&str> = text.lines().collect();
    let mut scan = 0;
    while let Some(line) = next_nonempty_line(&lines, &mut scan) {
        if line.trim() == "$MeshFormat" {
            let format_line = next_nonempty_line(&lines, &mut scan)?;
            return Some(format_line.split_whitespace().map(str::to_string).collect());
        }
    }
    None
}

/// Read a Gmsh 4.1 ASCII tetrahedral mesh from text.
///
/// Only the ASCII form (MeshFormat file type 0) is supported; binary 4.1
/// (file type 1) is rejected as UnsupportedFormat, as is any format
/// version other than 4.1. The entity-blocked Nodes and Elements
/// sections are parsed (node tags remapped to 0-based positions in listed
/// order, every element node reference validated); PhysicalNames,
/// Entities, Periodic and any other sections are skipped to their
/// matching End marker. Element type 4 (4-node tetrahedron) is kept and
/// type 15 (point) is ignored; any other element type is
/// UnsupportedFormat naming the type. Declared header totals (node and
/// element counts) must match the blocks that follow.
///
/// Errors: UnsupportedFormat for the version, binary form or an element
/// type, IndexOutOfBounds for a reference to an unlisted node id,
/// EmptyMesh when no tetrahedral elements survive, and InvalidInput for
/// malformed or truncated sections.
pub fn read_gmsh41(text: &str) -> Result<TetMesh, MeshError> {
    let Some(format_tokens) = peek_gmsh_format_tokens(text) else {
        return Err(MeshError::UnsupportedFormat(
            "Gmsh file has no MeshFormat section; only Gmsh 4.1 ASCII is supported by read_gmsh41"
                .to_string(),
        ));
    };
    if format_tokens.len() < 3 {
        return Err(invalid_input(
            "Gmsh 4.1 MeshFormat line must hold a version, a file type and a size".to_string(),
        ));
    }
    if format_tokens[0] != "4.1" {
        return Err(MeshError::UnsupportedFormat(format!(
            "unsupported Gmsh format version {}; read_gmsh41 expects 4.1 (use read_gmsh_any to route 2.2 and 4.1)",
            format_tokens[0]
        )));
    }
    match format_tokens[1].as_str() {
        "0" => {}
        "1" => {
            return Err(MeshError::UnsupportedFormat(
                "binary Gmsh 4.1 (MeshFormat file type 1) is not supported; re-export as ASCII Gmsh 4.1 (file type 0)"
                    .to_string(),
            ));
        }
        other => {
            return Err(invalid_input(format!(
                "invalid Gmsh 4.1 MeshFormat file type '{other}', expected 0 (ASCII) or 1 (binary)"
            )));
        }
    }
    format_tokens[2].parse::<usize>().map_err(|_| {
        invalid_input(format!(
            "invalid Gmsh 4.1 MeshFormat size '{}'",
            format_tokens[2]
        ))
    })?;
    let lines: Vec<&str> = text.lines().collect();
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
        if trimmed.is_empty() || !trimmed.starts_with('$') || trimmed.starts_with("$End") {
            continue;
        }
        let section = trimmed;
        let body = gmsh41_section_body(&lines, &mut index, section)?;
        match section {
            "$Nodes" => {
                seen_nodes = true;
                parse_gmsh41_nodes(&body, &mut nodes, &mut index_by_id)?;
            }
            "$Elements" => {
                seen_elements = true;
                parse_gmsh41_elements(&body, &mut raw_tets, &mut point_node_ids)?;
            }
            _ => {}
        }
    }
    if !seen_nodes || !seen_elements {
        return Err(invalid_input(format!(
            "Gmsh 4.1 file is missing a required section (Nodes present: {seen_nodes}, Elements present: {seen_elements})"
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

/// Read a Gmsh tetrahedral mesh from text, routing on the MeshFormat
/// version: 2.2 goes to read_gmsh and 4.1 (ASCII only) to read_gmsh41.
/// Any other version, a missing MeshFormat section, or a binary 4.1 file
/// is UnsupportedFormat.
pub fn read_gmsh_any(text: &str) -> Result<TetMesh, MeshError> {
    match peek_gmsh_format_tokens(text).and_then(|tokens| tokens.first().cloned()) {
        Some(version) if version == "2.2" => read_gmsh(text),
        Some(version) if version == "4.1" => read_gmsh41(text),
        Some(version) => Err(MeshError::UnsupportedFormat(format!(
            "unsupported Gmsh format version {version}; only 2.2 and 4.1 ASCII are supported"
        ))),
        None => Err(MeshError::UnsupportedFormat(
            "Gmsh file has no MeshFormat section; only Gmsh 2.2 and 4.1 ASCII are supported"
                .to_string(),
        )),
    }
}

fn gmsh41_section_body<'a>(
    lines: &[&'a str],
    index: &mut usize,
    section: &str,
) -> Result<Vec<&'a str>, MeshError> {
    let end_marker = format!("$End{}", &section[1..]);
    let mut body = Vec::new();
    while *index < lines.len() {
        let line = lines[*index];
        *index += 1;
        if line.trim() == end_marker {
            return Ok(body);
        }
        body.push(line);
    }
    Err(invalid_input(format!(
        "truncated Gmsh section {section}: missing closing {end_marker}"
    )))
}

fn gmsh41_tokens<'a>(body: &[&'a str]) -> Vec<&'a str> {
    body.iter()
        .flat_map(|line| line.split_whitespace())
        .collect()
}

fn gmsh41_next<'a>(
    tokens: &[&'a str],
    pos: &mut usize,
    context: &str,
) -> Result<&'a str, MeshError> {
    let token = tokens
        .get(*pos)
        .copied()
        .ok_or_else(|| invalid_input(format!("truncated Gmsh 4.1 {context} section")))?;
    *pos += 1;
    Ok(token)
}

fn gmsh41_usize(tokens: &[&str], pos: &mut usize, context: &str) -> Result<usize, MeshError> {
    let token = gmsh41_next(tokens, pos, context)?;
    token
        .parse::<usize>()
        .map_err(|_| invalid_input(format!("invalid Gmsh 4.1 {context} value '{token}'")))
}

fn gmsh41_i64(tokens: &[&str], pos: &mut usize, context: &str) -> Result<i64, MeshError> {
    let token = gmsh41_next(tokens, pos, context)?;
    token
        .parse::<i64>()
        .map_err(|_| invalid_input(format!("invalid Gmsh 4.1 {context} value '{token}'")))
}

fn parse_gmsh41_nodes(
    body: &[&str],
    nodes: &mut Vec<Point>,
    index_by_id: &mut HashMap<i64, usize>,
) -> Result<(), MeshError> {
    let tokens = gmsh41_tokens(body);
    let mut pos = 0;
    let num_entity_blocks = gmsh41_usize(&tokens, &mut pos, "Nodes header")?;
    let num_nodes_declared = gmsh41_usize(&tokens, &mut pos, "Nodes header")?;
    gmsh41_usize(&tokens, &mut pos, "Nodes header")?;
    gmsh41_usize(&tokens, &mut pos, "Nodes header")?;
    let mut parsed = 0usize;
    for _ in 0..num_entity_blocks {
        let entity_dim = gmsh41_usize(&tokens, &mut pos, "Nodes entity block")?;
        gmsh41_i64(&tokens, &mut pos, "Nodes entity block")?;
        let parametric = gmsh41_usize(&tokens, &mut pos, "Nodes entity block")?;
        let count = gmsh41_usize(&tokens, &mut pos, "Nodes entity block")?;
        if parametric > 1 {
            return Err(invalid_input(format!(
                "invalid Gmsh 4.1 Nodes parametric flag {parametric}, expected 0 or 1"
            )));
        }
        if entity_dim > 3 {
            return Err(invalid_input(format!(
                "invalid Gmsh 4.1 Nodes entity dimension {entity_dim}, expected 0 to 3"
            )));
        }
        let mut tags: Vec<i64> = Vec::new();
        for _ in 0..count {
            tags.push(gmsh41_i64(&tokens, &mut pos, "Nodes node tag")?);
        }
        for node_id in tags {
            let mut point: Point = [0.0; 3];
            for coordinate in &mut point {
                let token = gmsh41_next(&tokens, &mut pos, "Nodes coordinates")?;
                *coordinate = parse_coordinate(token, "Gmsh 4.1 node")?;
            }
            if parametric == 1 {
                // A node on a curve, surface or volume carries its one, two
                // or three parameters there right after its own x, y, z.
                // They are not positions, so they are read and dropped.
                for _ in 0..entity_dim {
                    let token = gmsh41_next(&tokens, &mut pos, "Nodes parametric coordinates")?;
                    parse_f64(token, "Gmsh 4.1 parametric coordinate")?;
                }
            }
            if index_by_id.contains_key(&node_id) {
                return Err(invalid_input(format!("duplicate Gmsh node id {node_id}")));
            }
            index_by_id.insert(node_id, nodes.len());
            nodes.push(point);
            parsed += 1;
        }
    }
    if parsed != num_nodes_declared {
        return Err(invalid_input(format!(
            "Gmsh 4.1 Nodes header declares {num_nodes_declared} nodes but its entity blocks contain {parsed}"
        )));
    }
    if pos != tokens.len() {
        return Err(invalid_input(format!(
            "Gmsh 4.1 Nodes section has {} unexpected trailing token(s)",
            tokens.len() - pos
        )));
    }
    Ok(())
}

fn parse_gmsh41_elements(
    body: &[&str],
    raw_tets: &mut Vec<[i64; 4]>,
    point_node_ids: &mut Vec<i64>,
) -> Result<(), MeshError> {
    let tokens = gmsh41_tokens(body);
    let mut pos = 0;
    let num_entity_blocks = gmsh41_usize(&tokens, &mut pos, "Elements header")?;
    let num_elements_declared = gmsh41_usize(&tokens, &mut pos, "Elements header")?;
    gmsh41_usize(&tokens, &mut pos, "Elements header")?;
    gmsh41_usize(&tokens, &mut pos, "Elements header")?;
    let mut parsed = 0usize;
    for _ in 0..num_entity_blocks {
        gmsh41_usize(&tokens, &mut pos, "Elements entity block")?;
        gmsh41_i64(&tokens, &mut pos, "Elements entity block")?;
        let element_type = gmsh41_i64(&tokens, &mut pos, "Elements entity block")?;
        let count = gmsh41_usize(&tokens, &mut pos, "Elements entity block")?;
        let nodes_per_element = match element_type {
            4 => 4,
            15 => 1,
            other => {
                return Err(MeshError::UnsupportedFormat(format!(
                    "unsupported Gmsh element type {other}; only type 4 (4-node tetrahedral) and type 15 (point) are supported"
                )));
            }
        };
        for _ in 0..count {
            gmsh41_i64(&tokens, &mut pos, "Elements element tag")?;
            let mut refs: [i64; 4] = [0; 4];
            for slot in refs.iter_mut().take(nodes_per_element) {
                *slot = gmsh41_i64(&tokens, &mut pos, "Elements node tag")?;
            }
            if element_type == 4 {
                raw_tets.push(refs);
            } else {
                point_node_ids.push(refs[0]);
            }
            parsed += 1;
        }
    }
    if parsed != num_elements_declared {
        return Err(invalid_input(format!(
            "Gmsh 4.1 Elements header declares {num_elements_declared} elements but its entity blocks contain {parsed}"
        )));
    }
    if pos != tokens.len() {
        return Err(invalid_input(format!(
            "Gmsh 4.1 Elements section has {} unexpected trailing token(s)",
            tokens.len() - pos
        )));
    }
    Ok(())
}

/// Whether a STEP statement that could not be parsed is about a point.
fn step_names_a_point(statement: &str) -> bool {
    statement.split_once('=').is_some_and(|(_, rest)| {
        let rest = rest.trim_start().as_bytes();
        let keyword = b"CARTESIAN_POINT";
        rest.len() >= keyword.len() && rest[..keyword.len()].eq_ignore_ascii_case(keyword)
    })
}

/// Extract the coordinate triple of every CARTESIAN_POINT entity in STEP
/// text (ISO 10303-21), in file order.
///
/// This is a point extractor, not a STEP geometry kernel: full STEP brep
/// evaluation is unsupported. Surfaces, solids, placements, units and
/// every other entity are ignored; only the parenthesized coordinate
/// triple following each CARTESIAN_POINT keyword is read. Coordinates may
/// be written as integers, decimals, or in exponent form. A point of one or
/// two coordinates is left out: it lies in the own parameters of a curve or
/// surface, not in space. Text in comments and strings is not read.
///
/// Errors: UnsupportedFormat when the text contains no CARTESIAN_POINT
/// entity in space at all, and InvalidInput when a CARTESIAN_POINT has no
/// well-formed list of one to three finite numbers.
pub fn read_step_points(text: &str) -> Result<Vec<Point>, MeshError> {
    let mut points: Vec<Point> = Vec::new();
    for statement in step_statements(text) {
        let statement = statement.trim();
        if !statement.starts_with('#') {
            continue;
        }
        let Ok((_, entity)) = parse_step_entity(statement) else {
            if step_names_a_point(statement) {
                return Err(invalid_input(format!(
                    "malformed CARTESIAN_POINT: '{statement}'"
                )));
            }
            continue;
        };
        if entity.entity_type == "CARTESIAN_POINT" {
            points.extend(parse_step_cartesian_point(&entity.args)?);
        }
    }
    if points.is_empty() {
        return Err(MeshError::UnsupportedFormat(
            "no CARTESIAN_POINT entities found; full STEP brep evaluation is unsupported and only CARTESIAN_POINT coordinate extraction is implemented".to_string(),
        ));
    }
    Ok(points)
}

/// CARTESIAN_POINT coordinates collected by read_step_brep_points, plus
/// the entity types encountered during the walk that are outside the
/// walker known set (sorted, unique). See read_step_brep_points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepBrepPoints {
    /// Coordinates of every CARTESIAN_POINT entity reached, in
    /// depth-first encounter order; each entity contributes at most once.
    pub points: Vec<Point>,
    /// Sorted unique entity type names encountered during the walk that
    /// are not in the known walker set. Empty in the documented fallback
    /// (no MANIFOLD_SOLID_BREP present), where no walk takes place.
    pub unsupported_entities: Vec<String>,
}

/// Entity types the STEP brep walker understands structurally. Types
/// outside this set are still walked through (their referenced entities
/// are visited) but are also reported in StepBrepPoints::unsupported_entities.
const STEP_BREP_KNOWN_TYPES: &[&str] = &[
    "MANIFOLD_SOLID_BREP",
    "CLOSED_SHELL",
    "ADVANCED_FACE",
    "FACE_BOUND",
    "EDGE_LOOP",
    "ORIENTED_EDGE",
    "EDGE_CURVE",
    "VERTEX_POINT",
    "CARTESIAN_POINT",
    "AXIS2_PLACEMENT_3D",
    "PLANE",
    "CIRCLE",
    "LINE",
];

/// Maximum entity-reference depth followed from a MANIFOLD_SOLID_BREP
/// root; references deeper than this are not expanded.
const STEP_BREP_MAX_DEPTH: usize = 64;

/// Walk a STEP (ISO 10303-21) brep entity graph and collect points.
///
/// Entity statements of the form #id = TYPE(args); are parsed into an
/// id-to-(type, raw args) map (statements may wrap across lines; quoted
/// strings are not scanned for references). Starting from every
/// MANIFOLD_SOLID_BREP entity, referenced entity ids are followed
/// recursively (depth-first, in argument order, cycle-safe via a visited
/// set, at most 64 edges deep). Every CARTESIAN_POINT reached contributes
/// its coordinate triple once, in encounter order. Entity types
/// encountered that are not in the known walker set (MANIFOLD_SOLID_BREP,
/// CLOSED_SHELL, ADVANCED_FACE, FACE_BOUND, EDGE_LOOP, ORIENTED_EDGE,
/// EDGE_CURVE, VERTEX_POINT, CARTESIAN_POINT, AXIS2_PLACEMENT_3D, PLANE,
/// CIRCLE, LINE) are reported sorted and unique in unsupported_entities;
/// the walk still continues through them. This is an entity-graph walk,
/// not STEP geometry evaluation: surface/curve/placement arguments are
/// not interpreted geometrically. References to undefined entity ids are
/// ignored.
///
/// Fallback: when no MANIFOLD_SOLID_BREP entity is present, every
/// CARTESIAN_POINT in file order is returned (the read_step_points
/// extractor behavior) and unsupported_entities is empty.
///
/// Errors: UnsupportedFormat when no CARTESIAN_POINT is reachable (or
/// present, in the fallback), and InvalidInput for a malformed entity
/// statement, a duplicate entity id, or a malformed coordinate list.
pub fn read_step_brep_points(text: &str) -> Result<StepBrepPoints, MeshError> {
    let (entities, index_by_id) = parse_step_entity_map(text)?;
    let roots: Vec<u64> = entities
        .iter()
        .filter(|(_, entity)| entity.entity_type == "MANIFOLD_SOLID_BREP")
        .map(|(id, _)| *id)
        .collect();
    if roots.is_empty() {
        let mut points = Vec::new();
        for (_, entity) in &entities {
            if entity.entity_type == "CARTESIAN_POINT" {
                points.extend(parse_step_cartesian_point(&entity.args)?);
            }
        }
        if points.is_empty() {
            return Err(MeshError::UnsupportedFormat(
                "no CARTESIAN_POINT entities found and no MANIFOLD_SOLID_BREP to walk; full STEP brep evaluation is unsupported"
                    .to_string(),
            ));
        }
        return Ok(StepBrepPoints {
            points,
            unsupported_entities: Vec::new(),
        });
    }
    let mut points: Vec<Point> = Vec::new();
    let mut unsupported: BTreeSet<String> = BTreeSet::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let mut stack: Vec<(u64, usize)> = roots.iter().rev().map(|&id| (id, 0)).collect();
    while let Some((id, depth)) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(&entity_index) = index_by_id.get(&id) else {
            continue;
        };
        let entity = &entities[entity_index].1;
        if !STEP_BREP_KNOWN_TYPES.contains(&entity.entity_type.as_str()) {
            unsupported.insert(entity.entity_type.clone());
        }
        if entity.entity_type == "CARTESIAN_POINT" {
            points.extend(parse_step_cartesian_point(&entity.args)?);
        }
        if depth < STEP_BREP_MAX_DEPTH {
            for reference in step_entity_refs(&entity.args).into_iter().rev() {
                if index_by_id.contains_key(&reference) {
                    stack.push((reference, depth + 1));
                }
            }
        }
    }
    if points.is_empty() {
        return Err(MeshError::UnsupportedFormat(
            "no CARTESIAN_POINT entities reachable from any MANIFOLD_SOLID_BREP; full STEP brep evaluation is unsupported and only CARTESIAN_POINT extraction is implemented"
                .to_string(),
        ));
    }
    Ok(StepBrepPoints {
        points,
        unsupported_entities: unsupported.into_iter().collect(),
    })
}

struct StepEntityRecord {
    entity_type: String,
    args: String,
}

/// Split STEP text into statements at semicolons that appear outside
/// single-quoted strings (a doubled quote inside a string is an escaped
/// quote and does not end it). Comments (`/* ... */`) are left out.
fn step_statements(text: &str) -> Vec<String> {
    const QUOTE: char = '\u{27}';
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    let mut in_quote = false;
    while let Some(ch) = chars.next() {
        if in_quote {
            current.push(ch);
            if ch == QUOTE {
                if chars.peek() == Some(&QUOTE) {
                    current.push(chars.next().unwrap_or(QUOTE));
                } else {
                    in_quote = false;
                }
            }
        } else if ch == '/' && chars.peek() == Some(&'*') {
            chars.next();
            let mut previous = ' ';
            for inside in chars.by_ref() {
                if previous == '*' && inside == '/' {
                    break;
                }
                previous = inside;
            }
            current.push(' ');
        } else if ch == QUOTE {
            in_quote = true;
            current.push(ch);
        } else if ch == ';' {
            statements.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    if !current.trim().is_empty() {
        statements.push(current);
    }
    statements
}

/// Parse one `#id = TYPE(args)` statement. An entity of several types at once,
/// `#id = (TYPE_A(...) TYPE_B(...))`, which every CAD program writes for its
/// units, gets their names joined by `+` and the whole list as arguments.
fn parse_step_entity(statement: &str) -> Result<(u64, StepEntityRecord), MeshError> {
    let malformed = |detail: &str| {
        invalid_input(format!(
            "malformed STEP entity statement '{statement}': {detail}"
        ))
    };
    let rest = &statement[1..];
    let digit_end = rest
        .find(|ch: char| !ch.is_ascii_digit())
        .ok_or_else(|| malformed("missing entity id"))?;
    if digit_end == 0 {
        return Err(malformed("missing entity id"));
    }
    let id: u64 = rest[..digit_end]
        .parse()
        .map_err(|_| malformed("invalid entity id"))?;
    let after_id = rest[digit_end..].trim_start();
    let after_equals = after_id
        .strip_prefix('=')
        .ok_or_else(|| malformed("missing '='"))?
        .trim_start();
    if let Some(list) = after_equals.strip_prefix('(') {
        let list = list
            .trim_end()
            .strip_suffix(')')
            .ok_or_else(|| malformed("argument list is not closed"))?;
        return Ok((
            id,
            StepEntityRecord {
                entity_type: step_type_names(list).join("+"),
                args: list.to_string(),
            },
        ));
    }
    let type_end = after_equals
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .unwrap_or(after_equals.len());
    if type_end == 0 {
        return Err(malformed("missing entity type"));
    }
    let entity_type = after_equals[..type_end].to_ascii_uppercase();
    let arg_text = &after_equals[type_end..];
    let open = arg_text
        .find('(')
        .ok_or_else(|| malformed("missing argument list"))?;
    let close = arg_text
        .rfind(')')
        .ok_or_else(|| malformed("argument list is not closed"))?;
    if close < open {
        return Err(malformed("argument list is not closed"));
    }
    Ok((
        id,
        StepEntityRecord {
            entity_type,
            args: arg_text[open + 1..close].to_string(),
        },
    ))
}

/// The type names in the list of an entity of several types.
fn step_type_names(list: &str) -> Vec<String> {
    const QUOTE: char = '\u{27}';
    let mut names = Vec::new();
    let mut name = String::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    for ch in list.chars() {
        // A doubled quote closes the string and opens it again.
        if ch == QUOTE {
            in_quote = !in_quote;
        } else if in_quote {
            continue;
        } else if ch == '(' {
            if depth == 0 && !name.is_empty() {
                names.push(std::mem::take(&mut name));
            }
            depth += 1;
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && !ch.is_whitespace() {
            name.push(ch.to_ascii_uppercase());
        }
    }
    names
}

/// Parse every `#id = TYPE(args);` statement in STEP text into an
/// id-ordered entity list plus an id-to-position index. Shared by the
/// brep point walker and the planar-face mesher so both agree on what a
/// well-formed entity statement (and a duplicate id) is.
type StepEntityMap = (Vec<(u64, StepEntityRecord)>, HashMap<u64, usize>);

fn parse_step_entity_map(text: &str) -> Result<StepEntityMap, MeshError> {
    let mut entities: Vec<(u64, StepEntityRecord)> = Vec::new();
    let mut index_by_id: HashMap<u64, usize> = HashMap::new();
    for statement in step_statements(text) {
        let statement = statement.trim();
        if !statement.starts_with('#') {
            continue;
        }
        let (id, entity) = parse_step_entity(statement)?;
        if index_by_id.contains_key(&id) {
            return Err(invalid_input(format!("duplicate STEP entity id #{id}")));
        }
        index_by_id.insert(id, entities.len());
        entities.push((id, entity));
    }
    Ok((entities, index_by_id))
}

fn step_entity_of<'a>(
    entities: &'a [(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
    id: u64,
) -> Option<&'a StepEntityRecord> {
    index_by_id.get(&id).map(|&index| &entities[index].1)
}

/// Entity ids referenced from raw STEP arguments, in order of
/// appearance, ignoring #-sequences inside single-quoted strings.
fn step_entity_refs(args: &str) -> Vec<u64> {
    const QUOTE: char = '\u{27}';
    let mut refs = Vec::new();
    let mut chars = args.chars().peekable();
    let mut in_quote = false;
    while let Some(ch) = chars.next() {
        if in_quote {
            if ch == QUOTE {
                if chars.peek() == Some(&QUOTE) {
                    chars.next();
                } else {
                    in_quote = false;
                }
            }
        } else if ch == QUOTE {
            in_quote = true;
        } else if ch == '#' {
            let mut digits = String::new();
            while let Some(&next) = chars.peek() {
                if next.is_ascii_digit() {
                    digits.push(chars.next().unwrap_or('0'));
                } else {
                    break;
                }
            }
            if let Ok(id) = digits.parse::<u64>() {
                refs.push(id);
            }
        }
    }
    refs
}

/// The position in the arguments of a CARTESIAN_POINT, which are a name and
/// a list of numbers, or None if the list has one or two numbers: such a
/// point lies in the own parameters of a curve or surface.
fn parse_step_cartesian_point(args: &str) -> Result<Option<Point>, MeshError> {
    let invalid = |detail: &str| {
        invalid_input(format!(
            "malformed STEP CARTESIAN_POINT arguments '{args}': {detail}"
        ))
    };
    let parts = step_top_level_args(args);
    let inner = parts
        .iter()
        .find_map(|part| part.strip_prefix('('))
        .ok_or_else(|| invalid("coordinate list is missing"))?
        .strip_suffix(')')
        .ok_or_else(|| invalid("coordinate list is not closed"))?;
    let coords = inner
        .split(',')
        .map(|token| parse_coordinate(token.trim(), "STEP CARTESIAN_POINT"))
        .collect::<Result<Vec<f64>, MeshError>>()?;
    match coords[..] {
        [x, y, z] => Ok(Some([x, y, z])),
        [_] | [_, _] => Ok(None),
        _ => Err(invalid(&format!(
            "expected at most 3 coordinates, found {}",
            coords.len()
        ))),
    }
}

// --- STEP planar-face meshing ---
//
// Honest subset of STEP brep meshing (no CAD kernel): only ADVANCED_FACE
// entities whose surface is a PLANE, whose single bound is one loop of
// straight edges, and whose loop points lie in that plane are triangulated.
// Every other face is skipped and accounted for (see StepMeshResult).

/// Result of read_step_brep_mesh_detailed: the triangulated planar faces
/// plus accounting for the faces that were not triangulated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepMeshResult {
    /// Triangulated mesh built from every supported face. Nodes are welded
    /// by exact coordinates (-0.0 identified with 0.0), so corners shared
    /// through one CARTESIAN_POINT (or spelled identically by different
    /// points) become one node. Empty when every face was skipped.
    pub mesh: TriMesh,
    /// Number of ADVANCED_FACE entities that were not triangulated:
    /// non-PLANE surfaces, faces with inner bounds (holes), faces with no
    /// usable bound, non-planar or misaligned loops, degenerate loops,
    /// and loops whose edge/vertex/point chain cannot be resolved.
    pub skipped_faces: usize,
    /// Sorted unique entity type names of the skipped faces whose surface
    /// was not a PLANE (for example CIRCLE or CYLINDRICAL_SURFACE). Planar
    /// faces skipped for holes, misalignment or resolution failures are
    /// counted in skipped_faces only and do not appear here.
    pub unsupported_surfaces: Vec<String>,
}

/// Triangulate the planar ADVANCED_FACE entities of a STEP (ISO 10303-21)
/// brep, reporting skipped faces. This is an honest subset of STEP, not a
/// CAD kernel:
///
/// - The surface of a face is the first entity reference in its arguments
///   that is not a face bound. Only PLANE surfaces are supported; any
///   other surface type (CIRCLE, CYLINDRICAL_SURFACE, ...) skips the face
///   and is recorded in StepMeshResult::unsupported_surfaces.
/// - A face must have exactly one bound: a FACE_OUTER_BOUND, or a single
///   FACE_BOUND when there is no outer bound. Faces with additional
///   bounds have holes, which are unsupported: the face is skipped rather
///   than triangulating the outer loop alone and silently filling the hole.
/// - The bound loop is resolved through EDGE_LOOP -> ORIENTED_EDGE ->
///   EDGE_CURVE -> VERTEX_POINT -> CARTESIAN_POINT, honouring each
///   ORIENTED_EDGE orientation flag (.F. traverses the edge end-to-start).
///   Every edge must be straight: a face with an edge on a CIRCLE or another
///   curve that is not a LINE is skipped, since chords would change its shape.
/// - PLANE places its surface through an AXIS2_PLACEMENT_3D: the CARTESIAN_POINT
///   location, the AXIS direction (surface normal) and the REF_DIRECTION
///   give the projection basis. The loop's Newell normal must align with
///   the plane normal and every loop point must lie in the plane (both
///   within a tolerance scaled by the loop size), otherwise the face is
///   skipped. When no usable placement axis is present, the Newell normal
///   itself, turned round if the orientation flag of the bound is .F.,
///   defines the basis and no alignment check is possible. The
///   loop polygon is triangulated by ear clipping in the plane basis.
/// - Orientation convention: triangles are counter-clockwise around the
///   plane normal when the ADVANCED_FACE same_sense flag is .T. (or absent)
///   and clockwise - flipped - when it is .F., so a .F. face built on a
///   +Z plane has -Z triangle normals regardless of its loop winding. In
///   the no-placement fallback the winding follows the bound.
/// - A face that fails any step above contributes no triangles and no
///   nodes; it is counted in skipped_faces.
///
/// Errors: UnsupportedFormat when the text contains no ADVANCED_FACE
/// entity at all, and InvalidInput for a malformed entity statement or a
/// duplicate entity id. When ADVANCED_FACE entities are present but every
/// one is skipped, the result is Ok with an empty mesh so callers can
/// still inspect skipped_faces and unsupported_surfaces; use
/// read_step_brep_mesh when an empty result should be an error instead.
pub fn read_step_brep_mesh_detailed(text: &str) -> Result<StepMeshResult, MeshError> {
    let (entities, index_by_id) = parse_step_entity_map(text)?;
    let face_ids: Vec<u64> = entities
        .iter()
        .filter(|(_, entity)| entity.entity_type == "ADVANCED_FACE")
        .map(|(id, _)| *id)
        .collect();
    if face_ids.is_empty() {
        return Err(MeshError::UnsupportedFormat(
            "no ADVANCED_FACE entities found; planar STEP brep meshing requires ADVANCED_FACE entities on PLANE surfaces".to_string(),
        ));
    }
    let mut nodes: Vec<Point> = Vec::new();
    let mut index_by_bits: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut skipped_faces = 0usize;
    let mut unsupported: BTreeSet<String> = BTreeSet::new();
    for face_id in face_ids {
        let Some(face) = step_entity_of(&entities, &index_by_id, face_id) else {
            skipped_faces += 1;
            continue;
        };
        let face_args = step_top_level_args(&face.args);
        let face_refs = step_entity_refs(&face.args);
        let bound_refs: Vec<u64> = face_refs
            .iter()
            .copied()
            .filter(|&reference| {
                matches!(
                    step_entity_of(&entities, &index_by_id, reference)
                        .map(|entity| entity.entity_type.as_str()),
                    Some("FACE_BOUND" | "FACE_OUTER_BOUND")
                )
            })
            .collect();
        let bound_set: HashSet<u64> = bound_refs.iter().copied().collect();
        let Some(surface_ref) = face_refs
            .iter()
            .copied()
            .find(|reference| !bound_set.contains(reference))
        else {
            skipped_faces += 1;
            continue;
        };
        let Some(surface) = step_entity_of(&entities, &index_by_id, surface_ref) else {
            skipped_faces += 1;
            continue;
        };
        if surface.entity_type != "PLANE" {
            unsupported.insert(surface.entity_type.clone());
            skipped_faces += 1;
            continue;
        }
        // Exactly one bound is supported. Zero bounds leave nothing to
        // triangulate; more than one means inner bounds (holes), and
        // triangulating the outer loop alone would fill them wrongly.
        if bound_refs.len() != 1 {
            skipped_faces += 1;
            continue;
        }
        let same_sense = step_last_bool(&face_args).unwrap_or(true);
        let plane_axes = step_plane_axes(surface, &entities, &index_by_id);
        let Some(loop_points) = step_loop_points(bound_refs[0], &entities, &index_by_id) else {
            skipped_faces += 1;
            continue;
        };
        if loop_points.len() < 3
            || loop_points
                .iter()
                .any(|point| point.iter().any(|coord| !coord.is_finite()))
        {
            skipped_faces += 1;
            continue;
        }
        let Some(newell_unit) = step_normalize(step_newell_normal(&loop_points)) else {
            skipped_faces += 1;
            continue;
        };
        let (origin, normal, x_axis, y_axis, flip_for_sense) = match &plane_axes {
            Some(axes) => {
                if step_dot(newell_unit, axes.normal).abs() < 1.0 - 1e-6 {
                    skipped_faces += 1;
                    continue;
                }
                let (x_axis, y_axis) = step_plane_basis(axes.normal, axes.ref_direction);
                (
                    axes.origin.unwrap_or(loop_points[0]),
                    axes.normal,
                    x_axis,
                    y_axis,
                    !same_sense,
                )
            }
            None => {
                let (x_axis, y_axis) = step_plane_basis(newell_unit, None);
                let along = step_entity_of(&entities, &index_by_id, bound_refs[0])
                    .and_then(|bound| step_last_bool(&step_top_level_args(&bound.args)))
                    .unwrap_or(true);
                (loop_points[0], newell_unit, x_axis, y_axis, !along)
            }
        };
        let diagonal = step_bbox_diagonal(&loop_points);
        let plane_tolerance = 1e-7 * diagonal.max(1.0);
        if loop_points
            .iter()
            .any(|point| step_dot(step_sub(*point, origin), normal).abs() > plane_tolerance)
        {
            skipped_faces += 1;
            continue;
        }
        let polygon_2d: Vec<[f64; 2]> = loop_points
            .iter()
            .map(|point| {
                let offset = step_sub(*point, origin);
                [step_dot(offset, x_axis), step_dot(offset, y_axis)]
            })
            .collect();
        let Some(local_tris) = step_ear_clip(&polygon_2d) else {
            skipped_faces += 1;
            continue;
        };
        let mut global_indices: Vec<usize> = Vec::with_capacity(loop_points.len());
        for point in &loop_points {
            global_indices.push(weld_vertex(&mut nodes, &mut index_by_bits, *point));
        }
        for mut tri in local_tris {
            if flip_for_sense {
                tri.swap(1, 2);
            }
            tris.push([
                global_indices[tri[0]],
                global_indices[tri[1]],
                global_indices[tri[2]],
            ]);
        }
    }
    Ok(StepMeshResult {
        mesh: TriMesh { nodes, tris },
        skipped_faces,
        unsupported_surfaces: unsupported.into_iter().collect(),
    })
}

/// Triangulate the planar ADVANCED_FACE entities of a STEP brep and return
/// only the mesh, discarding the skip accounting of
/// read_step_brep_mesh_detailed. Faces outside the supported subset (see
/// that function) are silently omitted from the mesh, so callers that need
/// to know whether anything was skipped should use the detailed form.
///
/// Errors: EmptyMesh when no face could be triangulated, plus the errors
/// of read_step_brep_mesh_detailed.
pub fn read_step_brep_mesh(text: &str) -> Result<TriMesh, MeshError> {
    let result = read_step_brep_mesh_detailed(text)?;
    if result.mesh.tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(result.mesh)
}

struct StepPlaneAxes {
    origin: Option<Point>,
    normal: Point,
    ref_direction: Option<Point>,
}

/// Split raw STEP entity arguments on top-level commas: commas inside
/// single-quoted strings or nested parentheses do not split.
fn step_top_level_args(args: &str) -> Vec<String> {
    const QUOTE: char = '\u{27}';
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut chars = args.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quote {
            current.push(ch);
            if ch == QUOTE {
                if chars.peek() == Some(&QUOTE) {
                    current.push(chars.next().unwrap_or(QUOTE));
                } else {
                    in_quote = false;
                }
            }
        } else if ch == QUOTE {
            in_quote = true;
            current.push(ch);
        } else if ch == '(' {
            depth += 1;
            current.push(ch);
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            current.push(ch);
        } else if ch == ',' && depth == 0 {
            parts.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(ch);
        }
    }
    if !current.trim().is_empty() || !parts.is_empty() {
        parts.push(current.trim().to_string());
    }
    parts
}

/// The last STEP boolean (.T. / .F.) among top-level arguments, if any.
/// In ADVANCED_FACE and ORIENTED_EDGE arguments the sense flag follows the
/// entity references, so scanning from the end finds it without relying on
/// a fixed argument position.
fn step_last_bool(args: &[String]) -> Option<bool> {
    args.iter().rev().find_map(|arg| {
        let trimmed = arg.trim();
        if trimmed.eq_ignore_ascii_case(".T.") {
            Some(true)
        } else if trimmed.eq_ignore_ascii_case(".F.") {
            Some(false)
        } else {
            None
        }
    })
}

fn step_arg_ref(args: &[String], index: usize) -> Option<u64> {
    args.get(index)
        .and_then(|arg| step_entity_refs(arg).into_iter().next())
}

/// Parse the coordinate triple of the entity referenced at the given arg
/// position (a CARTESIAN_POINT location or a DIRECTION axis). Both spell
/// their triple as a parenthesized list, so the CARTESIAN_POINT argument
/// parser applies unchanged.
fn step_arg_point(
    entities: &[(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
    args: &[String],
    index: usize,
) -> Option<Point> {
    let reference = step_arg_ref(args, index)?;
    let entity = step_entity_of(entities, index_by_id, reference)?;
    parse_step_cartesian_point(&entity.args).ok().flatten()
}

/// Placement axes of a PLANE surface: origin point (when present), unit
/// normal from the AXIS2_PLACEMENT_3D axis, and unit REF_DIRECTION.
/// Returns None when the placement or its axis cannot be resolved, which
/// makes the caller fall back to the loop Newell normal.
fn step_plane_axes(
    surface: &StepEntityRecord,
    entities: &[(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
) -> Option<StepPlaneAxes> {
    let placement_ref = step_entity_refs(&surface.args).into_iter().next()?;
    let placement = step_entity_of(entities, index_by_id, placement_ref)?;
    if placement.entity_type != "AXIS2_PLACEMENT_3D" {
        return None;
    }
    let placement_args = step_top_level_args(&placement.args);
    let normal = step_normalize(step_arg_point(entities, index_by_id, &placement_args, 2)?)?;
    let origin = step_arg_point(entities, index_by_id, &placement_args, 1);
    let ref_direction =
        step_arg_point(entities, index_by_id, &placement_args, 3).and_then(step_normalize);
    Some(StepPlaneAxes {
        origin,
        normal,
        ref_direction,
    })
}

/// Ordered loop points of one face bound, resolved through bound ->
/// EDGE_LOOP -> ORIENTED_EDGE -> EDGE_CURVE -> VERTEX_POINT ->
/// CARTESIAN_POINT. Returns None if any link in the chain is missing or
/// malformed, if an edge is curved, or if there are fewer than 3 distinct
/// corners.
fn step_loop_points(
    bound_id: u64,
    entities: &[(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
) -> Option<Vec<Point>> {
    let bound = step_entity_of(entities, index_by_id, bound_id)?;
    let bound_refs = step_entity_refs(&bound.args);
    let loop_id = bound_refs
        .iter()
        .copied()
        .find(|&reference| {
            matches!(
                step_entity_of(entities, index_by_id, reference)
                    .map(|entity| entity.entity_type.as_str()),
                Some("EDGE_LOOP")
            )
        })
        .or_else(|| bound_refs.first().copied())?;
    let edge_loop = step_entity_of(entities, index_by_id, loop_id)?;
    let mut points: Vec<Point> = Vec::new();
    for oriented_ref in step_entity_refs(&edge_loop.args) {
        let oriented = step_entity_of(entities, index_by_id, oriented_ref)?;
        let oriented_refs = step_entity_refs(&oriented.args);
        let edge_ref = oriented_refs
            .iter()
            .copied()
            .find(|&reference| {
                matches!(
                    step_entity_of(entities, index_by_id, reference)
                        .map(|entity| entity.entity_type.as_str()),
                    Some("EDGE_CURVE")
                )
            })
            .or_else(|| oriented_refs.first().copied())?;
        let edge = step_entity_of(entities, index_by_id, edge_ref)?;
        let edge_refs = step_entity_refs(&edge.args);
        if step_edge_is_curved(&edge_refs, entities, index_by_id) {
            return None;
        }
        let vertex_refs: Vec<u64> = edge_refs
            .iter()
            .copied()
            .filter(|&reference| {
                matches!(
                    step_entity_of(entities, index_by_id, reference)
                        .map(|entity| entity.entity_type.as_str()),
                    Some("VERTEX_POINT")
                )
            })
            .collect();
        let (start_ref, end_ref) = if vertex_refs.len() >= 2 {
            (vertex_refs[0], vertex_refs[1])
        } else if edge_refs.len() >= 2 {
            (edge_refs[0], edge_refs[1])
        } else {
            return None;
        };
        let start = step_vertex_point(start_ref, entities, index_by_id)?;
        let end = step_vertex_point(end_ref, entities, index_by_id)?;
        let oriented_forward = step_last_bool(&step_top_level_args(&oriented.args)).unwrap_or(true);
        let first_corner = if oriented_forward { start } else { end };
        if points.last() != Some(&first_corner) {
            points.push(first_corner);
        }
    }
    if points.len() >= 2 && points.first() == points.last() {
        points.pop();
    }
    if points.len() < 3 {
        return None;
    }
    Some(points)
}

/// Whether the curve of an edge is known and is not a straight LINE. A curve
/// that also lies on a surface (SURFACE_CURVE and the like) names the curve
/// in space first.
fn step_edge_is_curved(
    edge_refs: &[u64],
    entities: &[(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
) -> bool {
    let of = |id: u64| step_entity_of(entities, index_by_id, id);
    let Some(mut curve) = edge_refs.iter().filter_map(|&id| of(id)).find(|entity| {
        !matches!(
            entity.entity_type.as_str(),
            "VERTEX_POINT" | "CARTESIAN_POINT"
        )
    }) else {
        return false;
    };
    if matches!(
        curve.entity_type.as_str(),
        "SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE"
    ) && let Some(in_space) = step_entity_refs(&curve.args).first().and_then(|&id| of(id))
    {
        curve = in_space;
    }
    curve.entity_type != "LINE"
}

fn step_vertex_point(
    vertex_ref: u64,
    entities: &[(u64, StepEntityRecord)],
    index_by_id: &HashMap<u64, usize>,
) -> Option<Point> {
    let vertex = step_entity_of(entities, index_by_id, vertex_ref)?;
    if vertex.entity_type == "CARTESIAN_POINT" {
        return parse_step_cartesian_point(&vertex.args).ok().flatten();
    }
    let point_ref = step_entity_refs(&vertex.args).into_iter().next()?;
    let point = step_entity_of(entities, index_by_id, point_ref)?;
    parse_step_cartesian_point(&point.args).ok().flatten()
}

fn step_sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn step_scale(a: Point, scale: f64) -> Point {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

fn step_dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn step_cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn step_normalize(vector: Point) -> Option<Point> {
    let length = step_dot(vector, vector).sqrt();
    if length.is_finite() && length > 0.0 {
        let unit = step_scale(vector, 1.0 / length);
        if unit.iter().all(|coord| coord.is_finite()) {
            return Some(unit);
        }
    }
    None
}

/// Right-handed basis (x, y) for a unit normal: x follows the reference
/// direction orthogonalized against the normal (or an arbitrary
/// perpendicular when no usable reference is given) and y = normal x x,
/// so x cross y = normal.
fn step_plane_basis(normal: Point, ref_direction: Option<Point>) -> (Point, Point) {
    let x_axis = ref_direction
        .and_then(|reference| {
            step_normalize(step_sub(
                reference,
                step_scale(normal, step_dot(reference, normal)),
            ))
        })
        .unwrap_or_else(|| step_any_perpendicular(normal));
    (x_axis, step_cross(normal, x_axis))
}

fn step_any_perpendicular(normal: Point) -> Point {
    let mut best_axis: Point = [1.0, 0.0, 0.0];
    let mut best_alignment = step_dot(best_axis, normal).abs();
    for axis in [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let alignment = step_dot(axis, normal).abs();
        if alignment < best_alignment {
            best_alignment = alignment;
            best_axis = axis;
        }
    }
    let candidate = step_sub(best_axis, step_scale(normal, step_dot(best_axis, normal)));
    step_normalize(candidate).unwrap_or([1.0, 0.0, 0.0])
}

/// Newell normal of a 3D polygon: twice the signed-area vector, with
/// direction given by the loop winding (right-hand rule).
fn step_newell_normal(points: &[Point]) -> Point {
    let mut normal = [0.0; 3];
    for index in 0..points.len() {
        let current = points[index];
        let next = points[(index + 1) % points.len()];
        normal[0] += (current[1] - next[1]) * (current[2] + next[2]);
        normal[1] += (current[2] - next[2]) * (current[0] + next[0]);
        normal[2] += (current[0] - next[0]) * (current[1] + next[1]);
    }
    normal
}

fn step_bbox_diagonal(points: &[Point]) -> f64 {
    let mut min = points[0];
    let mut max = points[0];
    for point in &points[1..] {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    let extent = step_sub(max, min);
    step_dot(extent, extent).sqrt()
}

fn step_cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn step_point_in_triangle(
    point: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    eps: f64,
) -> bool {
    // Triangle (a, b, c) is counter-clockwise; boundary counts as inside.
    step_cross_2d(a, b, point) >= -eps
        && step_cross_2d(b, c, point) >= -eps
        && step_cross_2d(c, a, point) >= -eps
}

/// Ear-clipping triangulation of a simple (non-self-intersecting) 2D
/// polygon. Returned triangles are counter-clockwise in the polygon's own
/// 2D coordinates and index into the input polygon. Returns None for
/// degenerate polygons and when no ear can be found (self-intersecting
/// input). Collinear points on a straight run of the boundary are left out
/// while ears are cut and then put back by splitting the triangle on that
/// edge: a neighbouring face may have a corner there, and without the point
/// the two faces would not share their edge.
fn step_ear_clip(polygon: &[[f64; 2]]) -> Option<Vec<[usize; 3]>> {
    let count = polygon.len();
    if count < 3 {
        return None;
    }
    let mut min = polygon[0];
    let mut max = polygon[0];
    for point in &polygon[1..] {
        min[0] = min[0].min(point[0]);
        min[1] = min[1].min(point[1]);
        max[0] = max[0].max(point[0]);
        max[1] = max[1].max(point[1]);
    }
    let scale = (max[0] - min[0]).max(max[1] - min[1]);
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    let eps = 1e-12 * scale * scale;
    let mut area2 = 0.0;
    for index in 0..count {
        let current = polygon[index];
        let next = polygon[(index + 1) % count];
        area2 += current[0] * next[1] - next[0] * current[1];
    }
    if area2.abs() <= eps {
        return None;
    }
    let mut remaining: Vec<usize> = (0..count).collect();
    if area2 < 0.0 {
        remaining.reverse();
    }
    let boundary = remaining.clone();
    // Leave out collinear points lying between their neighbours.
    let mut removed = true;
    while removed && remaining.len() > 3 {
        removed = false;
        for position in 0..remaining.len() {
            let len = remaining.len();
            let prev = polygon[remaining[(position + len - 1) % len]];
            let current = polygon[remaining[position]];
            let next = polygon[remaining[(position + 1) % len]];
            let along = (current[0] - prev[0]) * (next[0] - current[0])
                + (current[1] - prev[1]) * (next[1] - current[1]);
            if step_cross_2d(prev, current, next).abs() <= eps && along >= 0.0 {
                remaining.remove(position);
                removed = true;
                break;
            }
        }
    }
    let corners = remaining.clone();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(count - 2);
    while remaining.len() > 3 {
        let len = remaining.len();
        let mut ear_position: Option<usize> = None;
        for position in 0..len {
            let a = remaining[(position + len - 1) % len];
            let b = remaining[position];
            let c = remaining[(position + 1) % len];
            if step_cross_2d(polygon[a], polygon[b], polygon[c]) <= eps {
                continue;
            }
            let blocked = remaining.iter().any(|&other| {
                other != a
                    && other != b
                    && other != c
                    && step_point_in_triangle(
                        polygon[other],
                        polygon[a],
                        polygon[b],
                        polygon[c],
                        eps,
                    )
            });
            if !blocked {
                ear_position = Some(position);
                break;
            }
        }
        let position = ear_position?;
        let len = remaining.len();
        tris.push([
            remaining[(position + len - 1) % len],
            remaining[position],
            remaining[(position + 1) % len],
        ]);
        remaining.remove(position);
    }
    if remaining.len() != 3 {
        return None;
    }
    let (a, b, c) = (remaining[0], remaining[1], remaining[2]);
    if step_cross_2d(polygon[a], polygon[b], polygon[c]) <= eps {
        return None;
    }
    tris.push([a, b, c]);
    split_at_left_out(&boundary, &corners, &mut tris);
    Some(tris)
}

/// Puts the points of `boundary` that are not among `corners` back into the
/// triangles. Both lists run round the polygon the same way, and each side
/// from one corner to the next belongs to exactly one triangle.
fn split_at_left_out(boundary: &[usize], corners: &[usize], tris: &mut Vec<[usize; 3]>) {
    let count = boundary.len();
    let Some(start) = boundary.iter().position(|point| *point == corners[0]) else {
        return;
    };
    let mut run: Vec<usize> = vec![corners[0]];
    let mut next = 1;
    for step in 1..=count {
        let point = boundary[(start + step) % count];
        run.push(point);
        if point != corners[next % corners.len()] {
            continue;
        }
        next += 1;
        if run.len() > 2 {
            let (from, to) = (run[0], point);
            let on_side = tris
                .iter()
                .position(|tri| (0..3).any(|side| tri[side] == from && tri[(side + 1) % 3] == to));
            if let Some(index) = on_side {
                let tri = tris.swap_remove(index);
                let apex = tri
                    .into_iter()
                    .find(|&corner| corner != from && corner != to);
                if let Some(apex) = apex {
                    tris.extend(run.windows(2).map(|pair| [pair[0], pair[1], apex]));
                }
            }
        }
        run = vec![point];
    }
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
    fn obj_weighted_vertices_are_divided_by_weight() {
        // Legacy physis-sim OBJ semantics: a fourth vertex component is a
        // homogeneous weight and the stored point is (x, y, z) / w.
        let text = "v 0 0 0 1
v 2 0 0 2 # scaled x2 with weight 2
v 0 4 0 4
f 1 2 3 # inline comment after a face
";
        let mesh = read_obj(text).expect("weighted OBJ should parse");
        assert_eq!(
            mesh.nodes,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(mesh.tris, [[0, 1, 2]]);
    }

    #[test]
    fn obj_zero_or_nonfinite_weight_is_invalid() {
        for weight in ["0", "-0.0", "inf", "nan"] {
            let text = format!("v 0 0 0 {weight}\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
            let error = read_obj(&text).unwrap_err();
            assert!(
                matches!(error, MeshError::InvalidInput(_)),
                "weight {weight}: {error:?}"
            );
        }
    }

    #[test]
    fn no_reader_accepts_a_node_at_infinity() {
        let invalid = |error: MeshError| assert!(matches!(error, MeshError::InvalidInput(_)));
        for bad in ["nan", "inf", "-inf", "1e999"] {
            invalid(read_obj(&format!("v {bad} 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")).unwrap_err());
            let stl = format!(
                "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 {bad}\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid a\n"
            );
            invalid(read_stl(stl.as_bytes()).unwrap_err());
            let gmsh = GMSH_41_SINGLE_TET.replace("0 1 0\n0 0 1", &format!("0 1 0\n0 0 {bad}"));
            invalid(read_gmsh41(&gmsh).unwrap_err());
            invalid(
                read_step_points(&format!("#1=CARTESIAN_POINT('',(0.,{bad},0.));")).unwrap_err(),
            );
        }
        let mut binary = binary_stl_one_triangle();
        binary[84 + 12..84 + 16].copy_from_slice(&f32::NAN.to_le_bytes());
        invalid(read_stl(&binary).unwrap_err());
    }

    #[test]
    fn obj_vertex_with_extra_tokens_is_invalid() {
        let text = "v 0 0 0 1 2
v 1 0 0
v 0 1 0
f 1 2 3
";
        let error = read_obj(text).unwrap_err();
        assert!(matches!(error, MeshError::InvalidInput(_)));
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

    #[test]
    fn ascii_stl_signed_zero_vertices_weld() {
        // The legacy physis-sim reader welds -0.0 with 0.0; a corner
        // spelled -0.0 in one facet and 0.0 in another is one node.
        let text = "solid pair
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex -0.0 -0.0 -0.0
      vertex 0 1 0
      vertex 1 1 0
    endloop
  endfacet
endsolid pair
";
        let mesh = read_stl(text.as_bytes()).expect("signed-zero STL should parse");
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.tris, [[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn ascii_stl_nonfinite_normal_is_invalid() {
        for normal in ["nan 0 1", "0 inf 1", "0 0 -inf"] {
            let text = format!(
                "solid tri\n  facet normal {normal}\n    outer loop\n      vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n    endloop\n  endfacet\nendsolid tri\n"
            );
            let error = read_stl(text.as_bytes()).unwrap_err();
            assert!(
                matches!(error, MeshError::InvalidInput(_)),
                "normal {normal}: {error:?}"
            );
        }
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
    fn binary_stl_nonfinite_normal_is_invalid() {
        let mut bytes = vec![0u8; 80];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let numbers: [f32; 12] = [
            f32::NAN,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ];
        for number in numbers {
            bytes.extend_from_slice(&number.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        let error = read_stl(&bytes).unwrap_err();
        assert!(matches!(error, MeshError::InvalidInput(_)), "{error:?}");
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
    fn step_points_are_read_as_cad_programs_write_them() {
        // Units in an entity of several types, comments, a bracket in a name
        // and a point in the parameters of a surface.
        let text = "ISO-10303-21;\nDATA;\n/* CARTESIAN_POINT('no',(9.,9.,9.)); it's a comment */\n#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n/* first */ #2=CARTESIAN_POINT('p(1)',(1.,2.,3.E0));\n#3=CARTESIAN_POINT('uv',(0.5,0.25));\n#4=CARTESIAN_POINT('CARTESIAN_POINT; #9',(4.,5.,6.));\nENDSEC;\n";
        let expected = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert_eq!(read_step_points(text).unwrap(), expected);
        assert_eq!(read_step_brep_points(text).unwrap().points, expected);
        for bad in [
            "#1=CARTESIAN_POINT('',(1.,2.,3.,4.));",
            "#1=CARTESIAN_POINT('');",
            "#1=CARTESIAN_POINT;",
            "#1=CARTESIAN_POINT('',(1.,x,3.));",
        ] {
            let error = read_step_points(bad).unwrap_err();
            assert!(
                matches!(error, MeshError::InvalidInput(_)),
                "{bad}: {error}"
            );
        }
    }

    // --- Gmsh 4.1 ---

    const GMSH_41_SINGLE_TET: &str = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
1
3 1 tet
$EndPhysicalNames
$Entities
0 0 1 1
1 0 0 0 1 1 1 0
$EndEntities
$Nodes
2 4 10 42
3 1 0 2
10 20
0 0 0
1 0 0
3 2 0 2
30 42
0 1 0
0 0 1
$EndNodes
$Elements
2 2 1 8
3 1 4 1
7 10 20 30 42
0 1 15 1
8 10
$EndElements
"#;

    #[test]
    fn gmsh_41_single_tet_split_across_entity_blocks() {
        let mesh = read_gmsh41(GMSH_41_SINGLE_TET).expect("Gmsh 4.1 tet should parse");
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
    fn gmsh_41_parameters_stand_behind_each_position() {
        // Two nodes on a surface, each with x y z u v on its own line, as
        // the format says, and one on a curve with x y z u.
        let text = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n3 4 1 4\n2 1 1 2\n1\n2\n0 0 0 0.1 0.2\n1 0 0 0.3 0.4\n1 1 1 1\n3\n0 1 0 0.5\n0 1 1 1\n4\n0 0 1\n$EndNodes\n$Elements\n1 1 1 1\n3 1 4 1\n1 1 2 3 4\n$EndElements\n";
        let mesh = read_gmsh41(text).expect("parametric nodes should parse");
        assert_eq!(
            mesh.nodes,
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        );
    }

    #[test]
    fn gmsh_41_with_a_huge_node_count_is_an_error() {
        let count = usize::MAX;
        let text = format!(
            "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 {count} 1 {count}\n3 1 0 {count}\n1\n$EndNodes\n"
        );
        let error = read_gmsh41(&text).unwrap_err();
        assert!(matches!(error, MeshError::InvalidInput(_)), "{error}");
    }

    #[test]
    fn gmsh_41_binary_header_is_rejected() {
        let text = "$MeshFormat\n4.1 1 8\n$EndMeshFormat\n";
        let error = read_gmsh41(text).unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
        assert!(error.to_string().contains("binary"), "{error}");
    }

    #[test]
    fn gmsh_41_unsupported_element_type_is_named() {
        let text = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 2 10 20\n3 1 0 2\n10 20\n0 0 0\n1 0 0\n$EndNodes\n$Elements\n1 1 7 7\n3 1 2 1\n7 10 20\n$EndElements\n";
        let error = read_gmsh41(text).unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
        assert!(error.to_string().contains("element type 2"), "{error}");
    }

    #[test]
    fn gmsh_41_without_tets_is_empty_mesh() {
        let text = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 1 10 10\n0 1 0 1\n10\n0 0 0\n$EndNodes\n$Elements\n1 1 8 8\n0 1 15 1\n8 10\n$EndElements\n";
        let error = read_gmsh41(text).unwrap_err();
        assert!(matches!(error, MeshError::EmptyMesh));
    }

    #[test]
    fn gmsh_41_unknown_node_reference_is_out_of_bounds() {
        let text = GMSH_41_SINGLE_TET.replace("7 10 20 30 42", "7 10 20 30 99");
        let error = read_gmsh41(&text).unwrap_err();
        assert!(matches!(error, MeshError::IndexOutOfBounds(_)));
    }

    #[test]
    fn gmsh_any_routes_22_and_41_and_rejects_other_versions() {
        let mesh22 = read_gmsh_any(GMSH_22_SINGLE_TET).expect("2.2 via any should parse");
        assert_eq!(mesh22.tets, [[0, 1, 2, 3]]);
        let mesh41 = read_gmsh_any(GMSH_41_SINGLE_TET).expect("4.1 via any should parse");
        assert_eq!(mesh41.tets, [[0, 1, 2, 3]]);
        let error = read_gmsh_any("$MeshFormat\n4.2 0 8\n$EndMeshFormat\n").unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
        assert!(error.to_string().contains("4.2"), "{error}");
    }

    // --- STEP brep walker ---

    fn step_brep_fixture(with_unknown: bool) -> String {
        let coords = ["(0.,0.,0.)", "(1.,0.,0.)", "(0.,1.,0.)", "(0.,0.,1.)"];
        let mut text = String::from(
            "ISO-10303-21;\nDATA;\n#1 = MANIFOLD_SOLID_BREP('',#2);\n#2 = CLOSED_SHELL('',(#3));\n#3 = ADVANCED_FACE('',(#4),#60,.T.);\n#4 = FACE_BOUND('',#5,.T.);\n",
        );
        if with_unknown {
            text.push_str("#5 = EDGE_LOOP('',(#10,#11,#99,#13));\n#99 = FOO_BAR('',#12);\n");
        } else {
            text.push_str("#5 = EDGE_LOOP('',(#10,#11,#12,#13));\n");
        }
        for (i, coord) in coords.iter().enumerate() {
            text.push_str(&format!(
                "#{0} = ORIENTED_EDGE('',*,*,#{1},.T.);\n",
                10 + i,
                20 + i
            ));
            text.push_str(&format!(
                "#{0} = EDGE_CURVE('',#{1},#50,#50);\n",
                20 + i,
                30 + i
            ));
            text.push_str(&format!("#{0} = VERTEX_POINT('',#{1});\n", 30 + i, 40 + i));
            text.push_str(&format!("#{0} = CARTESIAN_POINT('',{1});\n", 40 + i, coord));
        }
        text.push_str("#50 = LINE('',#40,#40);\n#60 = PLANE('',#61);\n#61 = AXIS2_PLACEMENT_3D('',#40);\nENDSEC;\n");
        text
    }

    #[test]
    fn step_brep_chain_collects_four_points() {
        let result =
            read_step_brep_points(&step_brep_fixture(false)).expect("brep walk should parse");
        assert_eq!(
            result.points,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        );
        assert!(
            result.unsupported_entities.is_empty(),
            "{:?}",
            result.unsupported_entities
        );
    }

    #[test]
    fn step_brep_unknown_entity_type_is_listed_and_walked_through() {
        let result =
            read_step_brep_points(&step_brep_fixture(true)).expect("brep walk should parse");
        assert_eq!(result.points.len(), 4);
        assert_eq!(result.unsupported_entities, ["FOO_BAR"]);
    }

    #[test]
    fn step_brep_without_reachable_points_is_unsupported() {
        let text = "DATA;\n#1 = MANIFOLD_SOLID_BREP('',#2);\n#2 = CLOSED_SHELL('',());\n";
        let error = read_step_brep_points(text).unwrap_err();
        assert!(matches!(error, MeshError::UnsupportedFormat(_)));
    }

    #[test]
    fn step_brep_fallback_without_solid_collects_all_points() {
        let text = "DATA;\n#1 = DIRECTION('',(0.,0.,1.));\n#2 = CARTESIAN_POINT('',(1.,2.,3.));\n#3 = CARTESIAN_POINT('',(4.,5.,6.));\n";
        let result = read_step_brep_points(text).expect("fallback should parse");
        assert_eq!(result.points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert!(result.unsupported_entities.is_empty());
    }

    // --- STEP planar-face meshing ---

    struct StepFixtureBuilder {
        next_id: u64,
        text: String,
        point_ids: Vec<(Point, u64)>,
        vertex_ids: Vec<(u64, u64)>,
    }

    impl StepFixtureBuilder {
        fn new() -> Self {
            Self {
                next_id: 1,
                text: "ISO-10303-21;\nDATA;\n".to_string(),
                point_ids: Vec::new(),
                vertex_ids: Vec::new(),
            }
        }

        fn add(&mut self, entity_type: &str, args: String) -> u64 {
            let id = self.next_id;
            self.next_id += 1;
            self.text
                .push_str(&format!("#{id} = {entity_type}({args});\n"));
            id
        }

        fn cartesian_point(&mut self, point: Point) -> u64 {
            for &(existing, id) in &self.point_ids {
                if existing == point {
                    return id;
                }
            }
            let id = self.add(
                "CARTESIAN_POINT",
                format!("'',({},{},{})", point[0], point[1], point[2]),
            );
            self.point_ids.push((point, id));
            id
        }

        fn direction(&mut self, vector: Point) -> u64 {
            self.add(
                "DIRECTION",
                format!("'',({},{},{})", vector[0], vector[1], vector[2]),
            )
        }

        fn vertex_point(&mut self, point: Point) -> u64 {
            let point_id = self.cartesian_point(point);
            for &(known_point, id) in &self.vertex_ids {
                if known_point == point_id {
                    return id;
                }
            }
            let id = self.add("VERTEX_POINT", format!("'',#{point_id}"));
            self.vertex_ids.push((point_id, id));
            id
        }

        fn oriented_edge(&mut self, start: Point, end: Point) -> u64 {
            let start_vertex = self.vertex_point(start);
            let end_vertex = self.vertex_point(end);
            let start_point = self.cartesian_point(start);
            let delta = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
            let line_direction = self.direction(delta);
            let line = self.add("LINE", format!("'',#{start_point},#{line_direction}"));
            let curve = self.add(
                "EDGE_CURVE",
                format!("'',#{start_vertex},#{end_vertex},#{line},.T."),
            );
            self.add("ORIENTED_EDGE", format!("'',*,*,#{curve},.T."))
        }

        fn edge_loop(&mut self, corners: &[Point]) -> u64 {
            let mut edges: Vec<String> = Vec::new();
            for index in 0..corners.len() {
                let edge = self.oriented_edge(corners[index], corners[(index + 1) % corners.len()]);
                edges.push(format!("#{edge}"));
            }
            self.add("EDGE_LOOP", format!("'',({})", edges.join(",")))
        }

        fn bound(&mut self, loop_id: u64, outer: bool) -> u64 {
            let entity_type = if outer {
                "FACE_OUTER_BOUND"
            } else {
                "FACE_BOUND"
            };
            self.add(entity_type, format!("'',#{loop_id},.T."))
        }

        fn placement(&mut self, origin: Point, normal: Point, ref_direction: Point) -> u64 {
            let location = self.cartesian_point(origin);
            let axis = self.direction(normal);
            let reference = self.direction(ref_direction);
            self.add(
                "AXIS2_PLACEMENT_3D",
                format!("'',#{location},#{axis},#{reference}"),
            )
        }

        fn plane(&mut self, origin: Point, normal: Point, ref_direction: Point) -> u64 {
            let placement = self.placement(origin, normal, ref_direction);
            self.add("PLANE", format!("'',#{placement}"))
        }

        fn circle(&mut self, origin: Point, normal: Point, ref_direction: Point) -> u64 {
            let placement = self.placement(origin, normal, ref_direction);
            self.add("CIRCLE", format!("'',#{placement},1.0"))
        }

        fn face(&mut self, surface: u64, bounds: &[u64], same_sense: bool) -> u64 {
            let bound_refs: Vec<String> = bounds.iter().map(|id| format!("#{id}")).collect();
            let sense = if same_sense { ".T." } else { ".F." };
            self.add(
                "ADVANCED_FACE",
                format!("'',({}),#{surface},{sense}", bound_refs.join(",")),
            )
        }

        fn finish(mut self) -> String {
            self.text.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
            self.text
        }
    }

    fn step_fixture_tri_area(mesh: &TriMesh, tri: [usize; 3]) -> f64 {
        let a = mesh.nodes[tri[0]];
        let b = mesh.nodes[tri[1]];
        let c = mesh.nodes[tri[2]];
        let normal = step_cross(step_sub(b, a), step_sub(c, a));
        0.5 * step_dot(normal, normal).sqrt()
    }

    fn step_fixture_square(same_sense: bool) -> String {
        let mut builder = StepFixtureBuilder::new();
        let plane = builder.plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let loop_id = builder.edge_loop(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);
        let bound = builder.bound(loop_id, true);
        builder.face(plane, &[bound], same_sense);
        builder.finish()
    }

    #[test]
    fn step_brep_mesh_single_planar_square() {
        let text = step_fixture_square(true);
        let result = read_step_brep_mesh_detailed(&text).expect("planar square should mesh");
        assert_eq!(result.skipped_faces, 0);
        assert!(
            result.unsupported_surfaces.is_empty(),
            "{:?}",
            result.unsupported_surfaces
        );
        assert_eq!(result.mesh.nodes.len(), 4);
        assert_eq!(result.mesh.tris.len(), 2);
        let area: f64 = result
            .mesh
            .tris
            .iter()
            .map(|&tri| step_fixture_tri_area(&result.mesh, tri))
            .sum();
        assert!((area - 1.0).abs() < 1e-12, "area {area}");
        let (min, max) = result.mesh.bounding_box().expect("bbox of square mesh");
        assert_eq!(min, [0.0, 0.0, 0.0]);
        assert_eq!(max, [1.0, 1.0, 0.0]);
        for tri in &result.mesh.tris {
            let a = result.mesh.nodes[tri[0]];
            let b = result.mesh.nodes[tri[1]];
            let c = result.mesh.nodes[tri[2]];
            let normal = step_cross(step_sub(b, a), step_sub(c, a));
            assert!(
                normal[2] > 0.0,
                "triangle {tri:?} normal {normal:?} should be +z"
            );
        }
        let mesh = read_step_brep_mesh(&text).expect("convenience wrapper should mesh");
        assert_eq!(mesh, result.mesh);
    }

    #[test]
    fn step_brep_mesh_cube_of_six_planar_faces() {
        let corners: [Point; 8] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // (plane origin, plane normal, ref direction, corner loop wound
        // counter-clockwise around the outward normal)
        let faces: [(Point, Point, Point, [usize; 4]); 6] = [
            (
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0, 3, 2, 1],
            ),
            (
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [4, 5, 6, 7],
            ),
            (
                [0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0, 1, 5, 4],
            ),
            (
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [2, 3, 7, 6],
            ),
            (
                [0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [3, 0, 4, 7],
            ),
            (
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1, 2, 6, 5],
            ),
        ];
        let mut builder = StepFixtureBuilder::new();
        for (origin, normal, ref_direction, loop_corners) in faces {
            let plane = builder.plane(origin, normal, ref_direction);
            let loop_points: Vec<Point> =
                loop_corners.iter().map(|&index| corners[index]).collect();
            let loop_id = builder.edge_loop(&loop_points);
            let bound = builder.bound(loop_id, true);
            builder.face(plane, &[bound], true);
        }
        let text = builder.finish();
        let result = read_step_brep_mesh_detailed(&text).expect("cube should mesh");
        assert_eq!(result.skipped_faces, 0, "{:?}", result.unsupported_surfaces);
        assert!(result.unsupported_surfaces.is_empty());
        assert_eq!(result.mesh.nodes.len(), 8);
        assert_eq!(result.mesh.tris.len(), 12);
        result.mesh.validate().expect("cube mesh should validate");
        let volume = result.mesh.signed_volume();
        assert!((volume - 1.0).abs() < 1e-9, "signed volume {volume}");
    }

    #[test]
    fn step_brep_mesh_face_with_hole_is_skipped() {
        let mut builder = StepFixtureBuilder::new();
        let plane = builder.plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let outer_loop = builder.edge_loop(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);
        let outer_bound = builder.bound(outer_loop, true);
        let inner_loop = builder.edge_loop(&[
            [0.25, 0.25, 0.0],
            [0.75, 0.25, 0.0],
            [0.75, 0.75, 0.0],
            [0.25, 0.75, 0.0],
        ]);
        let inner_bound = builder.bound(inner_loop, false);
        builder.face(plane, &[outer_bound, inner_bound], true);
        let text = builder.finish();
        let result =
            read_step_brep_mesh_detailed(&text).expect("hole face should be skipped, not an error");
        assert!(
            result.skipped_faces >= 1,
            "skipped {}",
            result.skipped_faces
        );
        assert_eq!(result.skipped_faces, 1);
        assert!(
            result.mesh.tris.is_empty(),
            "hole face must not emit wrong triangles"
        );
        assert!(result.mesh.nodes.is_empty());
        let error = read_step_brep_mesh(&text).unwrap_err();
        assert!(matches!(error, MeshError::EmptyMesh), "{error:?}");
    }

    #[test]
    fn step_brep_mesh_circle_surface_is_skipped_and_named() {
        let mut builder = StepFixtureBuilder::new();
        let circle = builder.circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let loop_id = builder.edge_loop(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);
        let bound = builder.bound(loop_id, true);
        builder.face(circle, &[bound], true);
        let text = builder.finish();
        let result = read_step_brep_mesh_detailed(&text)
            .expect("circle face should be skipped, not an error");
        assert!(
            result.skipped_faces >= 1,
            "skipped {}",
            result.skipped_faces
        );
        assert!(result.mesh.tris.is_empty());
        assert!(
            result
                .unsupported_surfaces
                .iter()
                .any(|surface| surface == "CIRCLE"),
            "{:?}",
            result.unsupported_surfaces
        );
    }

    #[test]
    fn step_brep_mesh_flipped_sense_gives_negative_z_normals() {
        let text = step_fixture_square(false);
        let result = read_step_brep_mesh_detailed(&text).expect("flipped square should mesh");
        assert_eq!(result.skipped_faces, 0);
        assert_eq!(result.mesh.tris.len(), 2);
        for tri in &result.mesh.tris {
            let a = result.mesh.nodes[tri[0]];
            let b = result.mesh.nodes[tri[1]];
            let c = result.mesh.nodes[tri[2]];
            let normal = step_cross(step_sub(b, a), step_sub(c, a));
            assert!(
                (normal[2] + 1.0).abs() < 1e-12,
                "triangle {tri:?} normal {normal:?} should be -z"
            );
            assert!(normal[2] < 0.0);
        }
    }

    #[test]
    fn step_brep_mesh_concave_planar_face_ear_clips() {
        let mut builder = StepFixtureBuilder::new();
        let plane = builder.plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let loop_id = builder.edge_loop(&[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ]);
        let bound = builder.bound(loop_id, true);
        builder.face(plane, &[bound], true);
        let text = builder.finish();
        let result = read_step_brep_mesh_detailed(&text).expect("concave face should mesh");
        assert_eq!(result.skipped_faces, 0);
        assert_eq!(result.mesh.tris.len(), 4);
        let area: f64 = result
            .mesh
            .tris
            .iter()
            .map(|&tri| step_fixture_tri_area(&result.mesh, tri))
            .sum();
        assert!((area - 3.0).abs() < 1e-12, "area {area}");
    }

    #[test]
    fn step_brep_mesh_with_units_and_comments_is_the_same() {
        let text = step_fixture_square(true);
        let plain = read_step_brep_mesh(&text).unwrap();
        let with_units = text.replace(
            "DATA;\n",
            "DATA;\n/* it's in mm; really */\n#900=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n#901=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#900))REPRESENTATION_CONTEXT('a (b','3D'));\n",
        );
        assert_ne!(text, with_units);
        assert_eq!(read_step_brep_mesh(&with_units).unwrap(), plain);
    }

    #[test]
    fn step_brep_mesh_skips_a_face_with_a_curved_edge() {
        let straight = step_fixture_square(true);
        let first = straight.find("= LINE(").unwrap();
        let mut curved = straight.clone();
        curved.replace_range(first..first + 7, "= CIRCLE(");
        let result = read_step_brep_mesh_detailed(&curved).unwrap();
        assert_eq!((result.skipped_faces, result.mesh.tris.len()), (1, 0));
        // A line that also lies on a surface is still a line.
        let id = straight[..first].rfind('#').unwrap();
        let line = straight[id..first].trim();
        let wrapped = straight
            .replace(&format!("{line},.T."), "#950,.T.")
            .replace(
                "ENDSEC;",
                &format!("#950=SURFACE_CURVE('',{line},(),.CURVE_3D.);\nENDSEC;"),
            );
        assert!(wrapped.contains("#950,.T."));
        assert_eq!(
            read_step_brep_mesh_detailed(&wrapped)
                .unwrap()
                .skipped_faces,
            0
        );
    }

    #[test]
    fn step_brep_mesh_without_a_normal_follows_the_bound() {
        let text = step_fixture_square(true);
        let up = |text: &str| {
            let mesh = read_step_brep_mesh(text).unwrap();
            let [a, b, c] = mesh.tris[0].map(|node| mesh.nodes[node]);
            step_cross(step_sub(b, a), step_sub(c, a))[2] > 0.0
        };
        let start = text.find("AXIS2_PLACEMENT_3D('',").unwrap();
        let end = start + text[start..].find(';').unwrap();
        let first = text[start..end].split(',').nth(1).unwrap();
        let mut bare = text.clone();
        bare.replace_range(start..end, &format!("AXIS2_PLACEMENT_3D('',{first},$,$)"));
        assert!(up(&bare));
        let bound = bare.find("FACE_OUTER_BOUND").unwrap();
        let sense = bound + bare[bound..].find(".T.").unwrap();
        bare.replace_range(sense..sense + 3, ".F.");
        assert!(!up(&bare));
    }

    #[test]
    fn step_brep_mesh_keeps_a_corner_on_a_straight_side() {
        // The neighbour below has a corner in the middle of the shared side.
        let mut builder = StepFixtureBuilder::new();
        let plane = builder.plane([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let loops: [&[Point]; 3] = [
            &[
                [0., 0., 0.],
                [1., 0., 0.],
                [2., 0., 0.],
                [2., 1., 0.],
                [0., 1., 0.],
            ],
            &[[0., -1., 0.], [1., -1., 0.], [1., 0., 0.], [0., 0., 0.]],
            &[[1., -1., 0.], [2., -1., 0.], [2., 0., 0.], [1., 0., 0.]],
        ];
        for corners in loops {
            let loop_id = builder.edge_loop(corners);
            let bound = builder.bound(loop_id, true);
            builder.face(plane, &[bound], true);
        }
        let mesh = read_step_brep_mesh(&builder.finish()).unwrap();
        let area: f64 = mesh
            .tris
            .iter()
            .map(|&t| step_fixture_tri_area(&mesh, t))
            .sum();
        assert!((area - 4.0).abs() < 1e-12, "area {area}");
        // Only the seven outer sides belong to one triangle; the inner ones
        // are run through once each way.
        let sides: Vec<[usize; 2]> = mesh
            .tris
            .iter()
            .flat_map(|t| (0..3).map(|i| [t[i], t[(i + 1) % 3]]))
            .collect();
        let open = sides
            .iter()
            .filter(|[a, b]| !sides.contains(&[*b, *a]))
            .count();
        assert_eq!(open, 7);
    }

    #[test]
    fn step_brep_mesh_without_advanced_face_is_unsupported() {
        let text = "DATA;\n#1 = CARTESIAN_POINT('',(0.,0.,0.));\n";
        let error = read_step_brep_mesh_detailed(text).unwrap_err();
        assert!(
            matches!(error, MeshError::UnsupportedFormat(_)),
            "{error:?}"
        );
    }

    #[test]
    fn bbox_covers_point_extremes() {
        let points: [Point; 3] = [[0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [-1.0, 5.0, 2.0]];
        let (min, max) = bbox(&points).expect("bbox of nonempty points");
        assert_eq!(min, [-1.0, -2.0, 0.0]);
        assert_eq!(max, [1.0, 5.0, 3.0]);
    }
}
