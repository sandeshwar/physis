//! Core mesh data types and geometric helpers.
//!
//! A mesh is a node buffer plus an element buffer whose entries are node
//! indices. [`Point`] is a plain `[f64; 3]` coordinate triple, so nodes are
//! written as `[x, y, z]` literals.
//!
//! Signed volumes use the right-hand rule: swapping two vertices of a
//! tetrahedron (or reversing a triangle's orientation) negates its signed
//! volume. A positively oriented tetrahedron therefore has positive volume.

use std::f64;
use std::fmt;

/// A point (or vector) in 3D space as `[x, y, z]`.
pub type Point = [f64; 3];

/// Relative tolerance of the degenerate-tetrahedron rule shared by
/// [`crate::quality`] and [`crate::repair`]: a tetrahedron is degenerate
/// when `|signed_volume| < DEGENERATE_VOLUME_REL_TOL * max_edge^3` (or when
/// its longest edge is zero).
pub(crate) const DEGENERATE_VOLUME_REL_TOL: f64 = 1e-12;

/// Errors produced by mesh validation and mesh file handling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// The mesh has no nodes or no elements.
    EmptyMesh,
    /// An element refers to a node index that does not exist.
    IndexOutOfBounds(usize),
    /// A mesh reader was handed a format it does not support.
    UnsupportedFormat(String),
    /// The input data is structurally invalid.
    InvalidInput(String),
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshError::EmptyMesh => write!(f, "empty mesh"),
            MeshError::IndexOutOfBounds(index) => {
                write!(f, "node index {index} out of bounds")
            }
            MeshError::UnsupportedFormat(format) => {
                write!(f, "unsupported mesh format: {format}")
            }
            MeshError::InvalidInput(message) => write!(f, "invalid mesh input: {message}"),
        }
    }
}

impl std::error::Error for MeshError {}

fn point_at(nodes: &[Point], index: usize) -> Result<Point, MeshError> {
    nodes
        .get(index)
        .copied()
        .ok_or(MeshError::IndexOutOfBounds(index))
}

fn point_at_opt(nodes: &[Point], index: usize) -> Option<Point> {
    nodes.get(index).copied()
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean distance between two points.
pub(crate) fn distance(a: Point, b: Point) -> f64 {
    dot(sub(a, b), sub(a, b)).sqrt()
}

/// Area of the triangle with corners `a`, `b` and `c`.
pub(crate) fn tri_area(a: Point, b: Point, c: Point) -> f64 {
    0.5 * dot(cross(sub(b, a), sub(c, a)), cross(sub(b, a), sub(c, a))).sqrt()
}

/// The six edge lengths of a tetrahedron, in the order
/// `ab, ac, ad, bc, bd, cd`.
pub(crate) fn tet_edge_lengths(a: Point, b: Point, c: Point, d: Point) -> [f64; 6] {
    [
        distance(a, b),
        distance(a, c),
        distance(a, d),
        distance(b, c),
        distance(b, d),
        distance(c, d),
    ]
}

/// Longest edge length of a tetrahedron.
pub(crate) fn tet_max_edge(a: Point, b: Point, c: Point, d: Point) -> f64 {
    tet_edge_lengths(a, b, c, d)
        .into_iter()
        .fold(0.0_f64, f64::max)
}

/// Whether a tetrahedron of the given signed volume and longest edge is
/// degenerate under the shared rule
/// `|volume| < 1e-12 * max_edge^3` (a zero longest edge is degenerate).
pub(crate) fn tet_is_degenerate(volume: f64, max_edge: f64) -> bool {
    max_edge <= 0.0 || volume.abs() < DEGENERATE_VOLUME_REL_TOL * max_edge.powi(3)
}

/// Signed volume of the tetrahedron with corners `a`, `b`, `c` and `d`:
/// `dot(b - a, cross(c - a, d - a)) / 6`. The sign follows vertex
/// orientation; swapping any two corners negates the result.
pub fn tet_volume(a: Point, b: Point, c: Point, d: Point) -> f64 {
    dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.0
}

/// Divergence-theorem contribution of one oriented triangle to the signed
/// volume enclosed by a closed surface: `dot(a, cross(b, c)) / 6`.
pub fn tri_signed_volume(a: Point, b: Point, c: Point) -> f64 {
    dot(a, cross(b, c)) / 6.0
}

/// Axis-aligned bounding box `(min, max)` of a node slice, or `None` when
/// the slice is empty.
pub fn bounding_box(nodes: &[Point]) -> Option<(Point, Point)> {
    let mut iter = nodes.iter();
    let first = *iter.next()?;
    let mut min = first;
    let mut max = first;
    for point in iter {
        for ((lo, hi), coord) in min.iter_mut().zip(max.iter_mut()).zip(point.iter()) {
            *lo = lo.min(*coord);
            *hi = hi.max(*coord);
        }
    }
    Some((min, max))
}

/// A tetrahedral mesh: `nodes` plus one 4-tuple of node indices per
/// tetrahedron.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TetMesh {
    /// Node coordinates. Element indices refer into this buffer.
    pub nodes: Vec<Point>,
    /// Tetrahedra as quadruples of node indices.
    pub tets: Vec<[usize; 4]>,
}

impl TetMesh {
    /// Build a mesh from node and element buffers.
    pub fn new(nodes: Vec<Point>, tets: Vec<[usize; 4]>) -> Self {
        Self { nodes, tets }
    }

    /// Check that the mesh is non-empty and every tetrahedron index is in
    /// range.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.nodes.is_empty() || self.tets.is_empty() {
            return Err(MeshError::EmptyMesh);
        }
        for tet in &self.tets {
            for &index in tet {
                point_at(&self.nodes, index)?;
            }
        }
        Ok(())
    }

    /// Signed volume of one tetrahedron given by node indices.
    pub fn tet_signed_volume(&self, tet: &[usize; 4]) -> Result<f64, MeshError> {
        Ok(tet_volume(
            point_at(&self.nodes, tet[0])?,
            point_at(&self.nodes, tet[1])?,
            point_at(&self.nodes, tet[2])?,
            point_at(&self.nodes, tet[3])?,
        ))
    }

    /// Signed volume of the tetrahedron at position `index` in `tets`.
    pub fn element_signed_volume(&self, index: usize) -> Result<f64, MeshError> {
        let tet = self.tets.get(index).ok_or_else(|| {
            MeshError::InvalidInput(format!("tetrahedron index {index} out of bounds"))
        })?;
        self.tet_signed_volume(tet)
    }

    /// Total signed volume: the sum of the tetrahedra volumes. Tetrahedra
    /// referring to missing nodes contribute nothing, so validate the mesh
    /// first when the indices are untrusted.
    pub fn signed_volume(&self) -> f64 {
        self.tets
            .iter()
            .filter_map(|tet| self.tet_signed_volume(tet).ok())
            .sum()
    }

    /// Axis-aligned bounding box of the nodes, or `None` when empty.
    pub fn bounding_box(&self) -> Option<(Point, Point)> {
        bounding_box(&self.nodes)
    }
}

/// A triangular surface mesh: `nodes` plus one 3-tuple of node indices per
/// triangle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMesh {
    /// Node coordinates. Element indices refer into this buffer.
    pub nodes: Vec<Point>,
    /// Triangles as triples of node indices.
    pub tris: Vec<[usize; 3]>,
}

impl TriMesh {
    /// Build a mesh from node and element buffers.
    pub fn new(nodes: Vec<Point>, tris: Vec<[usize; 3]>) -> Self {
        Self { nodes, tris }
    }

    /// Check that the mesh is non-empty and every triangle index is in
    /// range.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.nodes.is_empty() || self.tris.is_empty() {
            return Err(MeshError::EmptyMesh);
        }
        for tri in &self.tris {
            for &index in tri {
                point_at(&self.nodes, index)?;
            }
        }
        Ok(())
    }

    /// Signed volume enclosed by the surface, by the divergence theorem:
    /// the sum of `dot(a, cross(b, c)) / 6` over all triangles. The result
    /// is positive when triangles are oriented with outward normals on a
    /// closed surface, and is meaningful only for a closed, consistently
    /// oriented surface. Triangles referring to missing nodes are skipped.
    pub fn signed_volume(&self) -> f64 {
        let mut total = 0.0;
        for tri in &self.tris {
            let (Some(a), Some(b), Some(c)) = (
                point_at_opt(&self.nodes, tri[0]),
                point_at_opt(&self.nodes, tri[1]),
                point_at_opt(&self.nodes, tri[2]),
            ) else {
                continue;
            };
            total += tri_signed_volume(a, b, c);
        }
        total
    }

    /// Axis-aligned bounding box of the nodes, or `None` when empty.
    pub fn bounding_box(&self) -> Option<(Point, Point)> {
        bounding_box(&self.nodes)
    }
}

/// A hexahedral mesh: `nodes` plus one 8-tuple of node indices per
/// hexahedron, ordered as the four corners of the bottom face followed by
/// the four corners of the top face.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HexMesh {
    /// Node coordinates. Element indices refer into this buffer.
    pub nodes: Vec<Point>,
    /// Hexahedra as octuples of node indices.
    pub hexes: Vec<[usize; 8]>,
}

impl HexMesh {
    /// Build a mesh from node and element buffers.
    pub fn new(nodes: Vec<Point>, hexes: Vec<[usize; 8]>) -> Self {
        Self { nodes, hexes }
    }

    /// Check that the mesh is non-empty and every hexahedron index is in
    /// range.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.nodes.is_empty() || self.hexes.is_empty() {
            return Err(MeshError::EmptyMesh);
        }
        for hex in &self.hexes {
            for &index in hex {
                point_at(&self.nodes, index)?;
            }
        }
        Ok(())
    }

    /// Axis-aligned bounding box of the nodes, or `None` when empty.
    pub fn bounding_box(&self) -> Option<(Point, Point)> {
        bounding_box(&self.nodes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn right_tet_nodes() -> Vec<Point> {
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn right_tet_volume_is_one_sixth() {
        let n = right_tet_nodes();
        let volume = tet_volume(n[0], n[1], n[2], n[3]);
        assert!((volume - 1.0 / 6.0).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn regular_tet_volume_matches_analytic_value() {
        let s3 = 3.0_f64.sqrt();
        let s2 = 2.0_f64.sqrt();
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.5, s3 / 2.0, 0.0];
        let d = [0.5, s3 / 6.0, (2.0_f64 / 3.0).sqrt()];
        let volume = tet_volume(a, b, c, d);
        let expected = 1.0 / (6.0 * s2);
        assert!((volume - expected).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn swapping_corners_negates_signed_volume() {
        let n = right_tet_nodes();
        let forward = tet_volume(n[0], n[1], n[2], n[3]);
        let swapped = tet_volume(n[0], n[2], n[1], n[3]);
        assert!((forward + swapped).abs() < 1e-12);
        assert!(swapped < 0.0);
    }

    #[test]
    fn tet_mesh_signed_volume_sums_elements() {
        let mesh = TetMesh::new(right_tet_nodes(), vec![[0, 1, 2, 3], [0, 1, 2, 3]]);
        assert!((mesh.signed_volume() - 1.0 / 3.0).abs() < 1e-12);
        assert!((mesh.element_signed_volume(0).unwrap() - 1.0 / 6.0).abs() < 1e-12);
        assert!(mesh.element_signed_volume(2).is_err());
    }

    #[test]
    fn closed_tri_surface_signed_volume_is_tet_volume() {
        // Outward-oriented faces of the right tetrahedron.
        let mesh = TriMesh::new(
            right_tet_nodes(),
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        );
        let volume = mesh.signed_volume();
        assert!((volume - 1.0 / 6.0).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn bounding_box_of_empty_is_none() {
        assert_eq!(bounding_box(&[]), None);
        assert_eq!(TetMesh::default().bounding_box(), None);
    }

    #[test]
    fn bounding_box_tracks_extremes() {
        let nodes = vec![[1.0, -2.0, 3.0], [-4.0, 5.0, 0.0], [2.0, 2.0, 2.0]];
        assert_eq!(
            bounding_box(&nodes),
            Some(([-4.0, -2.0, 0.0], [2.0, 5.0, 3.0]))
        );
    }

    #[test]
    fn validate_rejects_out_of_bounds_index() {
        let mesh = TetMesh::new(right_tet_nodes(), vec![[0, 1, 2, 4]]);
        assert_eq!(mesh.validate(), Err(MeshError::IndexOutOfBounds(4)));
        let tris = TriMesh::new(right_tet_nodes(), vec![[0, 1, 9]]);
        assert_eq!(tris.validate(), Err(MeshError::IndexOutOfBounds(9)));
        let hexes = HexMesh::new(right_tet_nodes(), vec![[0, 1, 2, 3, 0, 1, 2, 8]]);
        assert_eq!(hexes.validate(), Err(MeshError::IndexOutOfBounds(8)));
    }

    #[test]
    fn validate_rejects_empty_meshes() {
        assert_eq!(TetMesh::default().validate(), Err(MeshError::EmptyMesh));
        assert_eq!(TriMesh::default().validate(), Err(MeshError::EmptyMesh));
        assert_eq!(HexMesh::default().validate(), Err(MeshError::EmptyMesh));
        let nodes_only = TetMesh::new(right_tet_nodes(), Vec::new());
        assert_eq!(nodes_only.validate(), Err(MeshError::EmptyMesh));
    }

    #[test]
    fn validate_accepts_well_formed_hex_mesh() {
        let nodes: Vec<Point> = (0..8)
            .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
            .collect();
        let mesh = HexMesh::new(nodes, vec![[0, 1, 3, 2, 4, 5, 7, 6]]);
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(
            mesh.bounding_box(),
            Some(([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
        );
    }

    #[test]
    fn mesh_error_display_messages() {
        assert_eq!(MeshError::EmptyMesh.to_string(), "empty mesh");
        assert_eq!(
            MeshError::IndexOutOfBounds(7).to_string(),
            "node index 7 out of bounds"
        );
        assert_eq!(
            MeshError::UnsupportedFormat("stl".to_string()).to_string(),
            "unsupported mesh format: stl"
        );
        assert!(
            MeshError::InvalidInput("bad".to_string())
                .to_string()
                .contains("bad")
        );
    }
}
