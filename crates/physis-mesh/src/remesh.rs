//! Adaptive tetrahedral refinement by longest-edge bisection (Rivara).
//!
//! [`adapt_tets`] bisects each marked tetrahedron by its longest edge:
//! the midpoint of that edge is connected to the two opposite vertices,
//! splitting the tet into two subtets. A midpoint inserted on a shared
//! edge would leave a hanging node in every neighbour that keeps the
//! unsplit edge, so the bisection is propagated Rivara-style: every
//! tetrahedron incident to the chosen edge (the marked tet and all
//! neighbours sharing the edge or a face containing it) is bisected by
//! that same edge, with the midpoint node shared through an edge-keyed
//! map. One propagation step therefore restores conformity exactly, and
//! each step clears the pending flag of the target tet and of every tet
//! it forces, so the loop runs for at most `marked.len()` steps and
//! always terminates; a hard cap of [`MAX_BISECTIONS`] tet bisections
//! additionally guards against pathological inputs and yields
//! [`RemeshError::NonConvergence`] if exceeded. Unmarked tets are left
//! untouched unless they share a bisected edge, in which case their
//! forced bisection keeps the mesh conforming. Subtets are re-oriented
//! to positive signed volume (two indices are swapped when the signed
//! volume is negative) and degenerate subtets are dropped.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

use crate::mesh::{Point, TetMesh, tet_is_degenerate, tet_max_edge, tet_volume};

/// Errors produced by adaptive remeshing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemeshError {
    /// The mesh or the marked/threshold argument was invalid.
    InvalidInput(String),
    /// The bisection loop exceeded the safety cap before converging.
    NonConvergence,
}

impl fmt::Display for RemeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RemeshError::InvalidInput(message) => {
                write!(f, "invalid remesh input: {message}")
            }
            RemeshError::NonConvergence => {
                write!(f, "remesh did not converge within the bisection limit")
            }
        }
    }
}

impl Error for RemeshError {}

/// Hard cap on the number of individual tet bisections performed by one
/// [`adapt_tets`] call; exceeding it returns
/// [`RemeshError::NonConvergence`].
pub const MAX_BISECTIONS: usize = 10_000;

fn invalid(message: String) -> RemeshError {
    RemeshError::InvalidInput(message)
}

fn dist2(a: Point, b: Point) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Local vertex pair `(i, j)` of the longest edge of a tet given by its
/// four corner points. Ties resolve to the first pair in the order
/// `ab, ac, ad, bc, bd, cd`, keeping the choice deterministic.
fn longest_edge_local(points: [Point; 4]) -> (usize, usize) {
    let mut best = (0usize, 1usize);
    let mut best_len2 = -1.0f64;
    for &(i, j) in &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        let len2 = dist2(points[i], points[j]);
        if len2 > best_len2 {
            best_len2 = len2;
            best = (i, j);
        }
    }
    best
}

fn validate_mesh(mesh: &TetMesh) -> Result<(), RemeshError> {
    for (index, node) in mesh.nodes.iter().enumerate() {
        if !node.iter().all(|component| component.is_finite()) {
            return Err(invalid(format!(
                "node {index} must have only finite components, got {node:?}"
            )));
        }
    }
    for (index, tet) in mesh.tets.iter().enumerate() {
        for &vertex in tet {
            if vertex >= mesh.nodes.len() {
                return Err(invalid(format!(
                    "tetrahedron {index} refers to node {vertex}, but the mesh has {} nodes",
                    mesh.nodes.len()
                )));
            }
        }
        let mut sorted = *tet;
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(invalid(format!(
                "tetrahedron {index} repeats a node index: {tet:?}"
            )));
        }
    }
    Ok(())
}

fn midpoint_id(
    nodes: &mut Vec<Point>,
    edge_map: &mut HashMap<(usize, usize), usize>,
    a: usize,
    b: usize,
) -> usize {
    let key = if a <= b { (a, b) } else { (b, a) };
    if let Some(&id) = edge_map.get(&key) {
        return id;
    }
    let p = nodes[a];
    let q = nodes[b];
    nodes.push([
        (p[0] + q[0]) * 0.5,
        (p[1] + q[1]) * 0.5,
        (p[2] + q[2]) * 0.5,
    ]);
    let id = nodes.len() - 1;
    edge_map.insert(key, id);
    id
}

/// Push a subtet with positive orientation, dropping it when degenerate.
fn push_oriented(nodes: &[Point], out: &mut Vec<[usize; 4]>, tet: [usize; 4]) {
    if tet.iter().any(|&index| index >= nodes.len()) {
        return;
    }
    let points = [nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]];
    let signed = tet_volume(points[0], points[1], points[2], points[3]);
    if !signed.is_finite() {
        return;
    }
    let scale = tet_max_edge(points[0], points[1], points[2], points[3]);
    if tet_is_degenerate(signed, scale) {
        return;
    }
    let mut fixed = tet;
    if signed < 0.0 {
        fixed.swap(1, 2);
    }
    out.push(fixed);
}

/// Bisect `tet` by the edge `(a, b)` through its shared midpoint `m`,
/// producing the two subtets `[a, m, c, d]` and `[m, b, c, d]` where
/// `c` and `d` are the remaining vertices. Degenerate subtets are
/// dropped by [`push_oriented`].
fn bisect_tet(nodes: &[Point], tet: [usize; 4], a: usize, b: usize, m: usize) -> Vec<[usize; 4]> {
    let others: Vec<usize> = tet
        .iter()
        .copied()
        .filter(|vertex| *vertex != a && *vertex != b)
        .collect();
    let mut out = Vec::new();
    if others.len() != 2 {
        return out;
    }
    let (c, d) = (others[0], others[1]);
    push_oriented(nodes, &mut out, [a, m, c, d]);
    push_oriented(nodes, &mut out, [m, b, c, d]);
    out
}

/// Adaptively refine `mesh` by longest-edge bisection of the marked tets.
///
/// `marked` must have one entry per tet (`marked.len() == mesh.tets.len()`).
/// Each marked tet is bisected by its longest edge, and Rivara
/// propagation forces every tet sharing that edge to be bisected by the
/// same edge (through the same midpoint node), so the result is
/// conforming: no hanging nodes are introduced. A forced tet that was
/// itself marked counts its forced bisection as its refinement. Unmarked
/// tets not sharing a bisected edge are carried over unchanged.
///
/// An empty mesh with an equally empty `marked` slice refines to an
/// empty mesh. Node indices are validated, so out-of-range or repeated
/// indices and non-finite coordinates are errors rather than panics.
///
/// # Errors
///
/// Returns [`RemeshError::InvalidInput`] when `marked.len()` differs
/// from the tet count, a node coordinate is non-finite, a tet index is
/// out of range, or a tet repeats a node index. Returns
/// [`RemeshError::NonConvergence`] if more than [`MAX_BISECTIONS`] tet
/// bisections would be performed.
pub fn adapt_tets(mesh: &TetMesh, marked: &[bool]) -> Result<TetMesh, RemeshError> {
    if marked.len() != mesh.tets.len() {
        return Err(invalid(format!(
            "marked has length {} but the mesh has {} tetrahedra",
            marked.len(),
            mesh.tets.len()
        )));
    }
    validate_mesh(mesh)?;
    if mesh.tets.is_empty() || marked.iter().all(|flag| !*flag) {
        return Ok(mesh.clone());
    }
    let mut nodes = mesh.nodes.clone();
    let mut tets = mesh.tets.clone();
    let mut pending: Vec<bool> = marked.to_vec();
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut bisections = 0usize;
    while let Some(target) = pending.iter().position(|flag| *flag) {
        let tet = tets[target];
        let points = [nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]];
        let (local_a, local_b) = longest_edge_local(points);
        let (a, b) = (tet[local_a], tet[local_b]);
        let m = midpoint_id(&mut nodes, &mut edge_map, a, b);
        let mut next_tets: Vec<[usize; 4]> = Vec::with_capacity(tets.len() + 4);
        let mut next_pending: Vec<bool> = Vec::with_capacity(pending.len() + 4);
        for (&current, &was_pending) in tets.iter().zip(pending.iter()) {
            if current.contains(&a) && current.contains(&b) {
                bisections += 1;
                if bisections > MAX_BISECTIONS {
                    return Err(RemeshError::NonConvergence);
                }
                for subtet in bisect_tet(&nodes, current, a, b, m) {
                    next_tets.push(subtet);
                    next_pending.push(false);
                }
            } else {
                next_tets.push(current);
                next_pending.push(was_pending);
            }
        }
        tets = next_tets;
        pending = next_pending;
    }
    Ok(TetMesh { nodes, tets })
}

/// Per-tet refinement indicator: the longest edge length of each tet, in
/// tet order. Tetrahedra referring to a missing node contribute `0.0`,
/// so this never panics on an invalid mesh; call [`adapt_tets`] (which
/// validates) for checked refinement.
pub fn edge_length_error_indicator(mesh: &TetMesh) -> Vec<f64> {
    mesh.tets
        .iter()
        .map(|tet| {
            let points = (
                mesh.nodes.get(tet[0]).copied(),
                mesh.nodes.get(tet[1]).copied(),
                mesh.nodes.get(tet[2]).copied(),
                mesh.nodes.get(tet[3]).copied(),
            );
            match points {
                (Some(a), Some(b), Some(c), Some(d)) => {
                    let corners = [a, b, c, d];
                    let (i, j) = longest_edge_local(corners);
                    dist2(corners[i], corners[j]).sqrt()
                }
                _ => 0.0,
            }
        })
        .collect()
}

/// Adaptively refine every tet whose [`edge_length_error_indicator`]
/// exceeds `threshold` (strictly), via [`adapt_tets`].
///
/// # Errors
///
/// Returns [`RemeshError::InvalidInput`] when `threshold` is not finite,
/// or any error from [`adapt_tets`] for an invalid mesh.
pub fn adapt_by_indicator(mesh: &TetMesh, threshold: f64) -> Result<TetMesh, RemeshError> {
    if !threshold.is_finite() {
        return Err(invalid(format!(
            "threshold must be finite, got {threshold}"
        )));
    }
    let marked: Vec<bool> = edge_length_error_indicator(mesh)
        .iter()
        .map(|indicator| *indicator > threshold)
        .collect();
    adapt_tets(mesh, &marked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::tet_volume;
    use std::collections::HashMap;

    fn unit_tet() -> TetMesh {
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3]],
        }
    }

    fn two_tets() -> TetMesh {
        // Second tet shares the face (1, 2, 3) and adds apex (1, 1, 1).
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
        }
    }

    fn disjoint_tets() -> TetMesh {
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
                [3.0, 0.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [4, 5, 6, 7]],
        }
    }

    fn kuhn_cube() -> TetMesh {
        // Unit cube [0,1]^3 split into six Kuhn tets around the body
        // diagonal 0-6, one per axis ordering. Odd permutations are
        // flipped so every tet has positive volume.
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
        let raw: Vec<[usize; 4]> = vec![
            [0, 1, 2, 6],
            [0, 1, 5, 6],
            [0, 3, 2, 6],
            [0, 3, 7, 6],
            [0, 4, 5, 6],
            [0, 4, 7, 6],
        ];
        let tets = raw
            .into_iter()
            .map(|mut tet| {
                if tet_volume(nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]) < 0.0 {
                    tet.swap(1, 2);
                }
                tet
            })
            .collect();
        TetMesh { nodes, tets }
    }

    fn total_volume(mesh: &TetMesh) -> f64 {
        mesh.tets
            .iter()
            .map(|tet| {
                tet_volume(
                    mesh.nodes[tet[0]],
                    mesh.nodes[tet[1]],
                    mesh.nodes[tet[2]],
                    mesh.nodes[tet[3]],
                )
            })
            .sum()
    }

    fn assert_positive(mesh: &TetMesh) {
        for tet in &mesh.tets {
            let volume = tet_volume(
                mesh.nodes[tet[0]],
                mesh.nodes[tet[1]],
                mesh.nodes[tet[2]],
                mesh.nodes[tet[3]],
            );
            assert!(volume > 0.0, "non-positive tet {tet:?} volume {volume}");
        }
    }

    /// Conformity check: every tet has positive volume, every face
    /// (sorted node triple) is incident to one or two tets, and no node
    /// lies in the interior of any tet edge (which would be a hanging
    /// node on that edge).
    fn assert_conforming(mesh: &TetMesh) {
        assert_positive(mesh);
        let mut incidence: HashMap<[usize; 3], usize> = HashMap::new();
        for tet in &mesh.tets {
            for face in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
                let mut key = [tet[face[0]], tet[face[1]], tet[face[2]]];
                key.sort_unstable();
                *incidence.entry(key).or_insert(0) += 1;
            }
        }
        for (face, count) in &incidence {
            assert!(
                *count == 1 || *count == 2,
                "face {face:?} incident to {count} tets"
            );
        }
        for tet in &mesh.tets {
            for &(i, j) in &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                let (u, v) = (tet[i], tet[j]);
                let pu = mesh.nodes[u];
                let pv = mesh.nodes[v];
                let edge = [pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]];
                let len2 = dist2(pu, pv);
                if len2 == 0.0 {
                    continue;
                }
                let len = len2.sqrt();
                for (w, pw) in mesh.nodes.iter().enumerate() {
                    if w == u || w == v {
                        continue;
                    }
                    let rel = [pw[0] - pu[0], pw[1] - pu[1], pw[2] - pu[2]];
                    let t = (rel[0] * edge[0] + rel[1] * edge[1] + rel[2] * edge[2]) / len2;
                    if t <= 1e-9 || t >= 1.0 - 1e-9 {
                        continue;
                    }
                    let perp = [
                        rel[0] - t * edge[0],
                        rel[1] - t * edge[1],
                        rel[2] - t * edge[2],
                    ];
                    let perp_len =
                        (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
                    assert!(
                        perp_len > 1e-9 * len,
                        "node {w} lies in the interior of edge {u}-{v} of tet {tet:?} (hanging node)"
                    );
                }
            }
        }
    }

    fn has_node(mesh: &TetMesh, point: Point) -> bool {
        mesh.nodes.iter().any(|node| {
            (node[0] - point[0]).abs() < 1e-12
                && (node[1] - point[1]).abs() < 1e-12
                && (node[2] - point[2]).abs() < 1e-12
        })
    }

    #[test]
    fn single_marked_tet_bisects_into_two_positive_subtets() {
        let mesh = unit_tet();
        let adapted = adapt_tets(&mesh, &[true]).unwrap();
        assert_eq!(adapted.tets.len(), 2);
        assert_eq!(adapted.nodes.len(), 5);
        assert_positive(&adapted);
        assert!((total_volume(&adapted) - total_volume(&mesh)).abs() < 1e-12);
        assert_conforming(&adapted);
        // The shared midpoint of one of the three sqrt(2) edges exists.
        assert!(
            has_node(&adapted, [0.5, 0.5, 0.0])
                || has_node(&adapted, [0.5, 0.0, 0.5])
                || has_node(&adapted, [0.0, 0.5, 0.5])
        );
    }

    #[test]
    fn unmarked_mesh_is_unchanged_and_inputs_are_validated() {
        let mesh = unit_tet();
        assert_eq!(adapt_tets(&mesh, &[false]).unwrap(), mesh);
        assert!(matches!(
            adapt_tets(&mesh, &[]),
            Err(RemeshError::InvalidInput(_))
        ));
        assert!(matches!(
            adapt_tets(&mesh, &[true, false]),
            Err(RemeshError::InvalidInput(_))
        ));
        let out_of_bounds = TetMesh {
            nodes: mesh.nodes.clone(),
            tets: vec![[0, 1, 2, 9]],
        };
        assert!(matches!(
            adapt_tets(&out_of_bounds, &[true]),
            Err(RemeshError::InvalidInput(_))
        ));
        let repeated = TetMesh {
            nodes: mesh.nodes.clone(),
            tets: vec![[0, 1, 2, 2]],
        };
        assert!(matches!(
            adapt_tets(&repeated, &[true]),
            Err(RemeshError::InvalidInput(_))
        ));
        let empty = adapt_tets(&TetMesh::default(), &[]).unwrap();
        assert!(empty.tets.is_empty());
    }

    #[test]
    fn two_tets_sharing_a_face_stay_conforming() {
        let mesh = two_tets();
        assert!((total_volume(&mesh) - 0.5).abs() < 1e-12);
        // Both marked: the shared longest edge bisects both tets once.
        let adapted = adapt_tets(&mesh, &[true, true]).unwrap();
        assert_eq!(adapted.tets.len(), 4);
        assert_eq!(adapted.nodes.len(), 6);
        assert!((total_volume(&adapted) - 0.5).abs() < 1e-12);
        assert_conforming(&adapted);
        // Only one marked: the neighbour sharing the bisected edge is
        // forced to split by the same edge, so the mesh stays conforming.
        let forced = adapt_tets(&mesh, &[true, false]).unwrap();
        assert_eq!(forced.tets.len(), 4);
        assert!(!forced.tets.contains(&[1, 2, 3, 4]));
        assert!((total_volume(&forced) - 0.5).abs() < 1e-12);
        assert_conforming(&forced);
    }

    #[test]
    fn kuhn_cube_partial_marking_is_conforming_and_cheaper_than_uniform() {
        let mesh = kuhn_cube();
        assert_eq!(mesh.tets.len(), 6);
        assert!((total_volume(&mesh) - 1.0).abs() < 1e-12);
        assert_conforming(&mesh);
        let marked = [true, true, true, false, false, false];
        let adapted = adapt_tets(&mesh, &marked).unwrap();
        // Every Kuhn tet carries the body diagonal as a longest edge, so
        // the first propagation bisects all six tets through the centre.
        assert_eq!(adapted.tets.len(), 12);
        assert_eq!(adapted.nodes.len(), 9);
        assert!(has_node(&adapted, [0.5, 0.5, 0.5]));
        assert!((total_volume(&adapted) - 1.0).abs() < 1e-12);
        assert_conforming(&adapted);
        let uniform = crate::refine::refine_tets(&mesh);
        assert_eq!(uniform.tets.len(), 48);
        assert!(adapted.tets.len() < uniform.tets.len());
    }

    #[test]
    fn marked_only_refinement_leaves_disjoint_unmarked_tet_untouched() {
        let mesh = disjoint_tets();
        let before = total_volume(&mesh);
        let adapted = adapt_tets(&mesh, &[true, false]).unwrap();
        assert_eq!(adapted.tets.len(), 3);
        assert!(adapted.tets.contains(&[4, 5, 6, 7]));
        assert!((total_volume(&adapted) - before).abs() < 1e-12);
        assert_conforming(&adapted);
        let global = adapt_tets(&mesh, &[true, true]).unwrap();
        assert_eq!(global.tets.len(), 4);
        assert!(adapted.tets.len() < global.tets.len());
    }

    #[test]
    fn indicator_and_adapt_by_indicator() {
        let mesh = unit_tet();
        let indicator = edge_length_error_indicator(&mesh);
        assert_eq!(indicator.len(), 1);
        assert!((indicator[0] - 2.0_f64.sqrt()).abs() < 1e-12);
        let refined = adapt_by_indicator(&mesh, 1.0).unwrap();
        assert_eq!(refined.tets.len(), 2);
        assert_eq!(adapt_by_indicator(&mesh, 2.0).unwrap(), mesh);
        assert!(matches!(
            adapt_by_indicator(&mesh, f64::NAN),
            Err(RemeshError::InvalidInput(_))
        ));
        let bad = TetMesh {
            nodes: mesh.nodes.clone(),
            tets: vec![[0, 1, 2, 99]],
        };
        assert_eq!(edge_length_error_indicator(&bad), vec![0.0]);
        // Kuhn cube: every tet indicator is the body diagonal sqrt(3).
        let cube = kuhn_cube();
        assert!(
            edge_length_error_indicator(&cube)
                .iter()
                .all(|value| (*value - 3.0_f64.sqrt()).abs() < 1e-12)
        );
        assert_eq!(adapt_by_indicator(&cube, 2.0).unwrap(), cube);
        assert_eq!(adapt_by_indicator(&cube, 1.4).unwrap().tets.len(), 12);
    }

    #[test]
    fn error_display_messages() {
        assert!(
            RemeshError::InvalidInput("bad marks".to_string())
                .to_string()
                .contains("bad marks")
        );
        assert!(
            RemeshError::NonConvergence
                .to_string()
                .contains("did not converge")
        );
    }
}
