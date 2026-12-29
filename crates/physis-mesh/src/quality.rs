//! Mesh quality diagnostics.
//!
//! [`tet_quality`] reports signed-volume statistics and edge-ratio quality
//! for every tetrahedron of a [`TetMesh`]. [`surface_quality`] reports
//! triangle, edge-incidence and degenerate-triangle counts for a
//! [`TriMesh`].

use std::collections::HashMap;

use crate::mesh::{MeshError, TetMesh, TriMesh, distance, tet_is_degenerate, tet_volume, tri_area};

/// Relative tolerance of the degenerate-triangle rule used by
/// [`surface_quality`]: a triangle is degenerate when
/// `area < 1e-14 * max_edge^2` (a zero longest edge is degenerate).
const DEGENERATE_TRI_AREA_REL_TOL: f64 = 1e-14;

/// Aggregate quality statistics for a tetrahedral mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct TetQualityReport {
    /// Number of tetrahedra examined.
    pub elements: usize,
    /// Smallest signed tetrahedron volume (negative when inverted).
    pub min_volume: f64,
    /// Largest signed tetrahedron volume.
    pub max_volume: f64,
    /// Sum of the signed tetrahedron volumes.
    pub total_volume: f64,
    /// Tetrahedra with `|volume| < 1e-12 * max_edge^3` (see module docs).
    pub degenerate: usize,
    /// Tetrahedra with negative signed volume.
    pub inverted: usize,
    /// Smallest per-tetrahedron `min_edge / max_edge` ratio over the mesh;
    /// 1.0 would be perfectly edge-balanced.
    pub min_edge_ratio: f64,
    /// Index in `TetMesh::tets` of a tetrahedron attaining
    /// `min_edge_ratio` (the first such tetrahedron on ties).
    pub worst_element: usize,
}

/// Aggregate quality statistics for a triangular surface mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceQualityReport {
    /// Number of triangles examined.
    pub triangles: usize,
    /// Undirected edges shared by more than two triangles.
    pub nonmanifold_faces: usize,
    /// Triangles with `area < 1e-14 * max_edge^2`.
    pub degenerate_tris: usize,
    /// Undirected edges belonging to exactly one triangle.
    pub boundary_edges: usize,
}

/// Compute quality statistics for every tetrahedron in `mesh`.
///
/// The per-tetrahedron edge ratio is `min_edge / max_edge` over its six
/// edges (0.0 when all four nodes coincide). A tetrahedron is degenerate
/// when `|signed_volume| < 1e-12 * max_edge^3`, the same rule [`crate::repair`] uses.
///
/// # Errors
///
/// Returns [`MeshError::EmptyMesh`] for an empty mesh and
/// [`MeshError::IndexOutOfBounds`] when an element index is out of range.
pub fn tet_quality(mesh: &TetMesh) -> Result<TetQualityReport, MeshError> {
    mesh.validate()?;
    let mut min_volume = f64::INFINITY;
    let mut max_volume = f64::NEG_INFINITY;
    let mut total_volume = 0.0;
    let mut degenerate = 0;
    let mut inverted = 0;
    let mut min_edge_ratio = f64::INFINITY;
    let mut worst_element = 0;
    for (index, tet) in mesh.tets.iter().enumerate() {
        let a = mesh.nodes[tet[0]];
        let b = mesh.nodes[tet[1]];
        let c = mesh.nodes[tet[2]];
        let d = mesh.nodes[tet[3]];
        let volume = tet_volume(a, b, c, d);
        let edges = crate::mesh::tet_edge_lengths(a, b, c, d);
        let max_edge = edges.into_iter().fold(0.0_f64, f64::max);
        let min_edge = edges.into_iter().fold(f64::INFINITY, f64::min);
        let edge_ratio = if max_edge > 0.0 {
            min_edge / max_edge
        } else {
            0.0
        };
        if edge_ratio < min_edge_ratio {
            min_edge_ratio = edge_ratio;
            worst_element = index;
        }
        min_volume = min_volume.min(volume);
        max_volume = max_volume.max(volume);
        total_volume += volume;
        if volume < 0.0 {
            inverted += 1;
        }
        if tet_is_degenerate(volume, max_edge) {
            degenerate += 1;
        }
    }
    Ok(TetQualityReport {
        elements: mesh.tets.len(),
        min_volume,
        max_volume,
        total_volume,
        degenerate,
        inverted,
        min_edge_ratio,
        worst_element,
    })
}

/// Compute quality statistics for a triangular surface mesh.
///
/// Undirected edges are counted by incidence: an edge in exactly one
/// triangle is a boundary edge, an edge in exactly two triangles is
/// manifold, and an edge in more than two triangles is non-manifold
/// (counted once per such edge in `nonmanifold_faces`). A triangle is
/// degenerate when `area < 1e-14 * max_edge^2`.
///
/// # Errors
///
/// Returns [`MeshError::EmptyMesh`] for an empty mesh and
/// [`MeshError::IndexOutOfBounds`] when an element index is out of range.
pub fn surface_quality(mesh: &TriMesh) -> Result<SurfaceQualityReport, MeshError> {
    mesh.validate()?;
    let mut edge_incidence: HashMap<(usize, usize), usize> = HashMap::new();
    let mut degenerate_tris = 0;
    for tri in &mesh.tris {
        let a = mesh.nodes[tri[0]];
        let b = mesh.nodes[tri[1]];
        let c = mesh.nodes[tri[2]];
        let max_edge = distance(a, b).max(distance(b, c)).max(distance(c, a));
        let area = tri_area(a, b, c);
        if max_edge <= 0.0 || area < DEGENERATE_TRI_AREA_REL_TOL * max_edge * max_edge {
            degenerate_tris += 1;
        }
        for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let edge = (u.min(v), u.max(v));
            *edge_incidence.entry(edge).or_insert(0) += 1;
        }
    }
    let mut nonmanifold_faces = 0;
    let mut boundary_edges = 0;
    for &incidence in edge_incidence.values() {
        if incidence == 1 {
            boundary_edges += 1;
        } else if incidence > 2 {
            nonmanifold_faces += 1;
        }
    }
    Ok(SurfaceQualityReport {
        triangles: mesh.tris.len(),
        nonmanifold_faces,
        degenerate_tris,
        boundary_edges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn right_tet() -> TetMesh {
        TetMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2, 3]],
        )
    }

    #[test]
    fn right_tet_quality() {
        let report = tet_quality(&right_tet()).unwrap();
        assert_eq!(report.elements, 1);
        assert!((report.min_volume - 1.0 / 6.0).abs() < 1e-12);
        assert!((report.max_volume - 1.0 / 6.0).abs() < 1e-12);
        assert!((report.total_volume - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(report.degenerate, 0);
        assert_eq!(report.inverted, 0);
        let expected_ratio = 1.0 / 2.0_f64.sqrt();
        assert!((report.min_edge_ratio - expected_ratio).abs() < 1e-12);
        assert_eq!(report.worst_element, 0);
    }

    #[test]
    fn inverted_tet_is_counted() {
        let mut mesh = right_tet();
        mesh.tets[0] = [0, 2, 1, 3];
        let report = tet_quality(&mesh).unwrap();
        assert_eq!(report.inverted, 1);
        assert!((report.min_volume + 1.0 / 6.0).abs() < 1e-12);
        assert!((report.total_volume + 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn flat_tet_is_degenerate() {
        let mesh = TetMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2, 3]],
        );
        let report = tet_quality(&mesh).unwrap();
        assert_eq!(report.degenerate, 1);
        assert!(report.min_volume.abs() < 1e-12);
    }

    #[test]
    fn worst_element_tracks_smallest_edge_ratio() {
        let mut mesh = right_tet();
        mesh.nodes.extend([
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 10.0],
            [0.0, 1.0, 10.0],
            [0.0, 0.0, 10.0 + 1e-4],
        ]);
        mesh.tets.push([4, 5, 6, 7]);
        let report = tet_quality(&mesh).unwrap();
        assert_eq!(report.elements, 2);
        assert_eq!(report.worst_element, 1);
        assert!(
            report.min_edge_ratio < 1e-3,
            "ratio = {}",
            report.min_edge_ratio
        );
        assert_eq!(report.degenerate, 0);
    }

    #[test]
    fn quality_rejects_empty_and_out_of_bounds() {
        assert_eq!(tet_quality(&TetMesh::default()), Err(MeshError::EmptyMesh));
        assert_eq!(
            surface_quality(&TriMesh::default()),
            Err(MeshError::EmptyMesh)
        );
        let bad = TetMesh::new(vec![[0.0, 0.0, 0.0]], vec![[0, 1, 2, 3]]);
        assert_eq!(tet_quality(&bad), Err(MeshError::IndexOutOfBounds(1)));
    }

    #[test]
    fn closed_tet_surface_is_manifold_without_boundary() {
        let mesh = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        );
        let report = surface_quality(&mesh).unwrap();
        assert_eq!(report.triangles, 4);
        assert_eq!(report.boundary_edges, 0);
        assert_eq!(report.nonmanifold_faces, 0);
        assert_eq!(report.degenerate_tris, 0);
    }

    #[test]
    fn single_open_triangle_has_three_boundary_edges() {
        let mesh = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let report = surface_quality(&mesh).unwrap();
        assert_eq!(report.triangles, 1);
        assert_eq!(report.boundary_edges, 3);
        assert_eq!(report.nonmanifold_faces, 0);
        assert_eq!(report.degenerate_tris, 0);
    }

    #[test]
    fn three_triangles_sharing_an_edge_are_nonmanifold() {
        let mesh = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        );
        let report = surface_quality(&mesh).unwrap();
        assert_eq!(report.triangles, 3);
        assert_eq!(report.nonmanifold_faces, 1);
        assert_eq!(report.boundary_edges, 6);
        assert_eq!(report.degenerate_tris, 0);
    }

    #[test]
    fn collinear_triangle_is_degenerate() {
        let mesh = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let report = surface_quality(&mesh).unwrap();
        assert_eq!(report.degenerate_tris, 1);
    }
}
