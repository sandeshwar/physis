//! Boundary-layer prism extrusion from a triangular surface mesh.
//!
//! extrude_prism_layers offsets every surface vertex along its
//! area-weighted vertex normal and connects consecutive offset
//! levels with triangular prisms: one prism per surface triangle
//! per layer. A prism stores its six nodes as the bottom triangle
//! (offsets 0, 1, 2 along the extrusion) followed by the matching
//! top triangle (offsets 3, 4, 5), so local node 3+k sits above
//! local node k and shares its surface vertex.
//!
//! Vertex normals are area-weighted: each triangle contributes its
//! unnormalised cross product (twice its area, directed by winding)
//! to each of its three vertices, and the accumulated vectors are
//! normalised. Extrusion therefore follows the winding direction
//! of the surface. The intended input is a closed, consistently
//! outward-oriented surface, for which the prisms form a
//! boundary-layer volume outside the surface; an open surface
//! extrudes along its winding normals just as well, and a surface
//! oriented inward extrudes inward. Orientation is the caller's
//! responsibility.
//!
//! Layer thicknesses grow geometrically: layer i (1-based) has
//! thickness first_height * growth^(i-1), so level k sits at the
//! cumulative offset first_height * (growth^k - 1) / (growth - 1)
//! for growth other than 1, and at k * first_height for growth 1.
//! Cumulative offsets are accumulated iteratively, which agrees
//! with that closed form and stays accurate for growth near 1.
//!
//! The output node buffer holds one copy of every surface node per
//! level (levels + 1 copies in total): level 0 is the original
//! surface and level k is offset by the cumulative offset above.
//! Nodes belonging to no triangle have a zero normal and coincide
//! at every level.

use std::fmt;

use crate::mesh::{MeshError, Point, TriMesh};

/// Errors produced by prism layer extrusion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrismError {
    /// The surface mesh or the extrusion parameters were invalid:
    /// an empty or out-of-range mesh, non-finite coordinates, zero
    /// layers, or a non-positive or non-finite first height or
    /// growth factor, or a surface vertex whose accumulated normal
    /// vanishes.
    InvalidInput(String),
}

impl fmt::Display for PrismError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrismError::InvalidInput(message) => {
                write!(f, "invalid prism input: {message}")
            }
        }
    }
}

impl std::error::Error for PrismError {}

/// Convert a PrismError to the shared MeshError vocabulary, mapping
/// to MeshError::InvalidInput carrying the same message.
impl From<PrismError> for MeshError {
    fn from(error: PrismError) -> Self {
        match error {
            PrismError::InvalidInput(message) => MeshError::InvalidInput(message),
        }
    }
}

/// A triangular-prism mesh produced by extrusion: nodes plus one
/// sextuple per prism, ordered as bottom triangle (0, 1, 2) then
/// top triangle (3, 4, 5) with 3+k above k.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrismMesh {
    /// Node coordinates.
    pub nodes: Vec<Point>,
    /// Triangular prisms as sextuples of node indices.
    pub prisms: Vec<[usize; 6]>,
}

impl PrismMesh {
    /// Build a mesh from node and element buffers.
    pub fn new(nodes: Vec<Point>, prisms: Vec<[usize; 6]>) -> Self {
        Self { nodes, prisms }
    }

    /// Check that the mesh is non-empty and every prism index is in
    /// range.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.nodes.is_empty() || self.prisms.is_empty() {
            return Err(MeshError::EmptyMesh);
        }
        for prism in &self.prisms {
            for &index in prism {
                if index >= self.nodes.len() {
                    return Err(MeshError::IndexOutOfBounds(index));
                }
            }
        }
        Ok(())
    }
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn invalid(message: String) -> PrismError {
    PrismError::InvalidInput(message)
}

/// Area-weighted vertex normals of a validated surface, plus the set
/// of nodes used by at least one triangle. Degenerate (zero-area)
/// triangles contribute a zero vector.
fn vertex_normals(mesh: &TriMesh) -> (Vec<Point>, Vec<bool>) {
    let mut accumulated = vec![[0.0_f64; 3]; mesh.nodes.len()];
    let mut used = vec![false; mesh.nodes.len()];
    for tri in &mesh.tris {
        let a = mesh.nodes[tri[0]];
        let b = mesh.nodes[tri[1]];
        let c = mesh.nodes[tri[2]];
        let weighted = cross(sub(b, a), sub(c, a));
        for &index in tri {
            used[index] = true;
            accumulated[index][0] += weighted[0];
            accumulated[index][1] += weighted[1];
            accumulated[index][2] += weighted[2];
        }
    }
    let mut normals = vec![[0.0_f64; 3]; mesh.nodes.len()];
    for (index, vector) in accumulated.iter().enumerate() {
        let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        if length > 0.0 && length.is_finite() {
            normals[index] = [vector[0] / length, vector[1] / length, vector[2] / length];
        }
    }
    (normals, used)
}

/// Extrude boundary-layer prisms from a triangular surface mesh.
///
/// The surface is expected to be closed and consistently oriented
/// (outward for an exterior layer); see the module documentation.
/// layers is the number of prism layers, first_height the thickness
/// of the first layer and growth the geometric factor between
/// successive layer thicknesses. The returned PrismMesh has
/// nodes.len() * (layers + 1) nodes (one offset copy of every
/// surface node per level) and tris.len() * layers prisms.
///
/// # Errors
///
/// Returns PrismError::InvalidInput when layers is zero, when
/// first_height or growth is non-positive or non-finite, when the
/// mesh is empty, has a non-finite node coordinate, or refers to a
/// node outside its buffer, or when a node used by a triangle has a
/// vanishing accumulated normal (only degenerate triangles, or
/// exactly cancelling contributions).
pub fn extrude_prism_layers(
    mesh: &TriMesh,
    layers: usize,
    first_height: f64,
    growth: f64,
) -> Result<PrismMesh, PrismError> {
    if layers == 0 {
        return Err(invalid("at least one prism layer is required".to_string()));
    }
    if !first_height.is_finite() || first_height <= 0.0 {
        return Err(invalid(format!(
            "first_height must be positive and finite, got {first_height}"
        )));
    }
    if !growth.is_finite() || growth <= 0.0 {
        return Err(invalid(format!(
            "growth must be positive and finite, got {growth}"
        )));
    }
    mesh.validate()
        .map_err(|error| invalid(format!("surface mesh is invalid: {error}")))?;
    if mesh
        .nodes
        .iter()
        .any(|node| !node.iter().all(|value| value.is_finite()))
    {
        return Err(invalid(
            "all surface node coordinates must be finite".to_string(),
        ));
    }
    let (normals, used) = vertex_normals(mesh);
    for (index, &is_used) in used.iter().enumerate() {
        if is_used && normals[index] == [0.0, 0.0, 0.0] {
            return Err(invalid(format!(
                "node {index} has a vanishing vertex normal \
                 (degenerate or cancelling triangles)"
            )));
        }
    }
    // Cumulative level offsets, accumulated layer by layer.
    let mut offsets: Vec<f64> = Vec::with_capacity(layers + 1);
    offsets.push(0.0);
    let mut cumulative = 0.0_f64;
    let mut thickness = first_height;
    for _ in 0..layers {
        cumulative += thickness;
        if !cumulative.is_finite() {
            return Err(invalid(
                "cumulative prism offset overflowed to a non-finite value".to_string(),
            ));
        }
        offsets.push(cumulative);
        thickness *= growth;
    }
    let stride = mesh.nodes.len();
    let mut nodes: Vec<Point> = Vec::with_capacity(stride * (layers + 1));
    for &offset in &offsets {
        for (index, point) in mesh.nodes.iter().enumerate() {
            let normal = normals[index];
            nodes.push([
                point[0] + offset * normal[0],
                point[1] + offset * normal[1],
                point[2] + offset * normal[2],
            ]);
        }
    }
    let mut prisms: Vec<[usize; 6]> = Vec::with_capacity(mesh.tris.len() * layers);
    for layer in 0..layers {
        let bottom_base = layer * stride;
        let top_base = (layer + 1) * stride;
        for tri in &mesh.tris {
            prisms.push([
                bottom_base + tri[0],
                bottom_base + tri[1],
                bottom_base + tri[2],
                top_base + tri[0],
                top_base + tri[1],
                top_base + tri[2],
            ]);
        }
    }
    Ok(PrismMesh { nodes, prisms })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{tet_volume, tri_area};

    /// Volume of one prism by decomposition into three tetrahedra
    /// (0,1,2,3), (1,2,3,4), (2,3,4,5) in local prism numbering,
    /// summing absolute tetrahedron volumes. The decomposition
    /// tiles a (possibly warped) triangular prism exactly when the
    /// prism is convex, as in the flat and mildly offset cases
    /// tested here.
    fn prism_volume(nodes: &[Point], prism: &[usize; 6]) -> f64 {
        let p: Vec<Point> = prism.iter().map(|&index| nodes[index]).collect();
        let mut total = 0.0;
        for tet in [[0usize, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]] {
            total += tet_volume(p[tet[0]], p[tet[1]], p[tet[2]], p[tet[3]]).abs();
        }
        total
    }

    fn total_volume(mesh: &PrismMesh) -> f64 {
        mesh.prisms
            .iter()
            .map(|prism| prism_volume(&mesh.nodes, prism))
            .sum()
    }

    /// Outward-oriented unit cube surface: 8 corners, 12 triangles.
    fn cube_surface() -> TriMesh {
        let nodes: Vec<Point> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // Bottom (normal -z), top (+z), front (-y), back (+y),
        // left (-x), right (+x); two triangles per face.
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriMesh::new(nodes, tris)
    }

    #[test]
    fn single_triangle_extrudes_to_exact_volume() {
        let surface = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        );
        // Layers 0.1, 0.2, 0.4: total thickness 0.7 along +z.
        let mesh = extrude_prism_layers(&surface, 3, 0.1, 2.0).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.prisms.len(), 3);
        assert_eq!(mesh.nodes.len(), 3 * (3 + 1));
        // Flat triangle: all vertex normals are exactly +z.
        assert_eq!(mesh.nodes[0], [0.0, 0.0, 0.0]);
        assert!((mesh.nodes[3][2] - 0.1).abs() < 1e-15);
        assert!((mesh.nodes[6][2] - 0.3).abs() < 1e-15);
        assert!((mesh.nodes[9][2] - 0.7).abs() < 1e-15);
        assert_eq!(mesh.prisms[0], [0, 1, 2, 3, 4, 5]);
        assert_eq!(mesh.prisms[2], [6, 7, 8, 9, 10, 11]);
        let area = 1.0;
        let volume = total_volume(&mesh);
        let expected = area * 0.7;
        assert!(
            (volume - expected).abs() < 1e-12,
            "volume {volume} != area*thickness {expected}"
        );
    }

    #[test]
    fn uniform_growth_layers_have_equal_thickness() {
        let surface = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let mesh = extrude_prism_layers(&surface, 2, 0.25, 1.0).unwrap();
        assert_eq!(mesh.prisms.len(), 2);
        assert!((mesh.nodes[3][2] - 0.25).abs() < 1e-15);
        assert!((mesh.nodes[6][2] - 0.5).abs() < 1e-15);
        let expected = 0.5 * 0.5;
        let volume = total_volume(&mesh);
        assert!((volume - expected).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn cube_surface_prism_volume_is_close_to_area_times_thickness() {
        let surface = cube_surface();
        // Sanity: the fixture is a closed outward surface of volume 1.
        assert!((surface.signed_volume() - 1.0).abs() < 1e-12);
        let surface_area: f64 = surface
            .tris
            .iter()
            .map(|tri| {
                tri_area(
                    surface.nodes[tri[0]],
                    surface.nodes[tri[1]],
                    surface.nodes[tri[2]],
                )
            })
            .sum();
        assert!((surface_area - 6.0).abs() < 1e-12);
        let first_height = 0.02;
        let growth = 1.5;
        let layers = 2;
        let thickness = first_height + first_height * growth;
        let mesh = extrude_prism_layers(&surface, layers, first_height, growth).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.prisms.len(), 12 * layers);
        assert_eq!(mesh.nodes.len(), 8 * (layers + 1));
        for prism in &mesh.prisms {
            let volume = prism_volume(&mesh.nodes, prism);
            assert!(volume > 0.0, "prism {prism:?} has non-positive volume");
        }
        let volume = total_volume(&mesh);
        let ideal = surface_area * thickness;
        let relative_deviation = (volume - ideal).abs() / ideal;
        // First-order corrected ideal: every cube corner normal is a
        // body diagonal, whose component along each incident face
        // normal is 1/sqrt(3), so a thin layer grown along vertex
        // normals has volume near ideal/sqrt(3), not ideal. (The
        // remaining difference is the tangential spreading of the
        // offset surface, of order thickness/edge.) Measured here:
        // volume/ideal is about 0.63 for thickness 0.05.
        let corrected_ideal = ideal / 3.0_f64.sqrt();
        let corrected_deviation = (volume - corrected_ideal).abs() / corrected_ideal;
        eprintln!(
            "cube prism volume {volume} vs area*thickness {ideal} \
             (relative deviation {relative_deviation:.4}); corrected \
             ideal {corrected_ideal} (relative deviation {corrected_deviation:.4})"
        );
        assert!(
            relative_deviation < 0.40,
            "volume {volume} deviates from area*thickness {ideal} \
             by {relative_deviation:.4} (loose bound 0.40; the sharp \
             first-order factor is 1/sqrt(3) from corner normals)"
        );
        assert!(
            corrected_deviation < 0.20,
            "volume {volume} deviates from corrected ideal \
             {corrected_ideal} by {corrected_deviation:.4} (bound 0.20)"
        );
    }

    #[test]
    fn extrusion_follows_surface_winding() {
        // Reversed winding extrudes along -z.
        let surface = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 2, 1]],
        );
        let mesh = extrude_prism_layers(&surface, 1, 0.3, 1.0).unwrap();
        assert!((mesh.nodes[3][2] + 0.3).abs() < 1e-12);
        let volume = total_volume(&mesh);
        eprintln!("reversed prism volume {volume}");
        assert!((volume - 0.15).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        let surface = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        );
        for (layers, height, growth) in [
            (0, 0.1, 1.5),
            (1, 0.0, 1.5),
            (1, -0.1, 1.5),
            (1, f64::NAN, 1.5),
            (1, f64::INFINITY, 1.5),
            (1, 0.1, 0.0),
            (1, 0.1, -1.5),
            (1, 0.1, f64::NAN),
        ] {
            assert!(
                matches!(
                    extrude_prism_layers(&surface, layers, height, growth),
                    Err(PrismError::InvalidInput(_))
                ),
                "layers={layers} height={height} growth={growth} must be rejected"
            );
        }
    }

    #[test]
    fn invalid_meshes_are_rejected() {
        let empty = TriMesh::default();
        assert!(matches!(
            extrude_prism_layers(&empty, 1, 0.1, 1.0),
            Err(PrismError::InvalidInput(_))
        ));
        let out_of_range = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 3]],
        );
        assert!(matches!(
            extrude_prism_layers(&out_of_range, 1, 0.1, 1.0),
            Err(PrismError::InvalidInput(_))
        ));
        // A single degenerate (collinear) triangle has no normal.
        let degenerate = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            vec![[0, 1, 2]],
        );
        assert!(matches!(
            extrude_prism_layers(&degenerate, 1, 0.1, 1.0),
            Err(PrismError::InvalidInput(_))
        ));
        let nonfinite = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]],
            vec![[0, 1, 2]],
        );
        assert!(matches!(
            extrude_prism_layers(&nonfinite, 1, 0.1, 1.0),
            Err(PrismError::InvalidInput(_))
        ));
    }

    #[test]
    fn error_display_and_mesh_error_conversion() {
        let error = PrismError::InvalidInput("bad".to_string());
        assert!(error.to_string().contains("bad"));
        assert_eq!(
            MeshError::from(error),
            MeshError::InvalidInput("bad".to_string())
        );
    }
}
