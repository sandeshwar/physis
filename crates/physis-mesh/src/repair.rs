//! Tetrahedral mesh repair: weld, flip, prune and compact.

use std::collections::HashMap;

use crate::mesh::{Point, TetMesh, tet_is_degenerate, tet_max_edge, tet_volume};

/// Counts of the repairs performed by [`repair_tets`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepairReport {
    /// Nodes merged into an earlier representative during welding.
    pub welded_nodes: usize,
    /// Nodes dropped because no remaining tetrahedron references them.
    pub dropped_orphans: usize,
    /// Tetrahedra whose orientation was flipped (indices 1 and 2 swapped).
    pub flipped_tets: usize,
    /// Tetrahedra removed: welded into a repeated-index element, referring
    /// to a missing node, or degenerate by signed volume.
    pub removed_degenerate: usize,
}

fn cell_key(point: Point, cell_size: f64) -> (i64, i64, i64) {
    (
        (point[0] / cell_size).floor() as i64,
        (point[1] / cell_size).floor() as i64,
        (point[2] / cell_size).floor() as i64,
    )
}

fn has_repeated_index(tet: &[usize; 4]) -> bool {
    tet[0] == tet[1]
        || tet[0] == tet[2]
        || tet[0] == tet[3]
        || tet[1] == tet[2]
        || tet[1] == tet[3]
        || tet[2] == tet[3]
}

/// Repair a tetrahedral mesh in place and report what was done.
///
/// The steps run in this order:
///
/// 1. **Weld** duplicate nodes within `weld_tol` (skipped when
///    `weld_tol <= 0.0`). Nodes are visited in order and each node merges
///    into the first earlier representative within tolerance of it, found
///    through a spatial hash grid with cell size `weld_tol` (the 27
///    neighbouring cells are searched, so representatives are the only
///    candidates). Tetrahedra are remapped onto the representatives and
///    any tetrahedron left with a repeated node index is dropped.
/// 2. **Flip** every tetrahedron with negative signed volume by swapping
///    its indices 1 and 2.
/// 3. **Remove** degenerate tetrahedra under the shared rule
///    `|signed_volume| < 1e-12 * max_edge^3` documented in [`crate::quality`].
/// 4. **Drop orphan nodes** that no remaining tetrahedron references and
///    compact the node buffer, remapping element indices.
///
/// Tetrahedra referring to out-of-range nodes cannot be evaluated and are
/// dropped in step 1, counted in `removed_degenerate`. Nodes merged away
/// by welding are counted in `welded_nodes`, not in `dropped_orphans`.
pub fn repair_tets(mesh: &mut TetMesh, weld_tol: f64) -> RepairReport {
    let mut report = RepairReport::default();

    // Step 1: weld duplicate nodes via a spatial hash grid.
    let old_nodes = std::mem::take(&mut mesh.nodes);
    let mut mapping = vec![0_usize; old_nodes.len()];
    if weld_tol > 0.0 {
        let tol_sq = weld_tol * weld_tol;
        let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        let mut representatives: Vec<usize> = Vec::new();
        for (index, &point) in old_nodes.iter().enumerate() {
            let cell = cell_key(point, weld_tol);
            let mut best: Option<usize> = None;
            for dx in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dz in -1_i64..=1 {
                        let key = (
                            cell.0.saturating_add(dx),
                            cell.1.saturating_add(dy),
                            cell.2.saturating_add(dz),
                        );
                        if let Some(bucket) = buckets.get(&key) {
                            for &candidate in bucket {
                                let other = old_nodes[candidate];
                                let dist_sq = (point[0] - other[0]).powi(2)
                                    + (point[1] - other[1]).powi(2)
                                    + (point[2] - other[2]).powi(2);
                                if dist_sq <= tol_sq && best.is_none_or(|b| candidate < b) {
                                    best = Some(candidate);
                                }
                            }
                        }
                    }
                }
            }
            match best {
                Some(representative) => {
                    mapping[index] = mapping[representative];
                }
                None => {
                    mapping[index] = representatives.len();
                    buckets.entry(cell).or_default().push(index);
                    representatives.push(index);
                }
            }
        }
        report.welded_nodes = old_nodes.len() - representatives.len();
        mesh.nodes = representatives.iter().map(|&i| old_nodes[i]).collect();
    } else {
        for (index, slot) in mapping.iter_mut().enumerate() {
            *slot = index;
        }
        mesh.nodes = old_nodes;
    }

    // Remap tetrahedra; drop repeated-index and out-of-range elements.
    let old_tets = std::mem::take(&mut mesh.tets);
    let mut tets: Vec<[usize; 4]> = Vec::with_capacity(old_tets.len());
    for tet in old_tets {
        if tet.iter().any(|&index| index >= mapping.len()) {
            report.removed_degenerate += 1;
            continue;
        }
        let mapped = [
            mapping[tet[0]],
            mapping[tet[1]],
            mapping[tet[2]],
            mapping[tet[3]],
        ];
        if has_repeated_index(&mapped) {
            report.removed_degenerate += 1;
            continue;
        }
        tets.push(mapped);
    }

    // Step 2: flip inverted tetrahedra (swap indices 1 and 2).
    for tet in &mut tets {
        let volume = tet_volume(
            mesh.nodes[tet[0]],
            mesh.nodes[tet[1]],
            mesh.nodes[tet[2]],
            mesh.nodes[tet[3]],
        );
        if volume < 0.0 {
            tet.swap(1, 2);
            report.flipped_tets += 1;
        }
    }

    // Step 3: remove degenerate (zero-volume) tetrahedra.
    let mut kept: Vec<[usize; 4]> = Vec::with_capacity(tets.len());
    for tet in tets {
        let a = mesh.nodes[tet[0]];
        let b = mesh.nodes[tet[1]];
        let c = mesh.nodes[tet[2]];
        let d = mesh.nodes[tet[3]];
        let volume = tet_volume(a, b, c, d);
        if tet_is_degenerate(volume, tet_max_edge(a, b, c, d)) {
            report.removed_degenerate += 1;
        } else {
            kept.push(tet);
        }
    }

    // Step 4: drop orphan nodes and remap the survivors compactly.
    let mut used = vec![false; mesh.nodes.len()];
    for tet in &kept {
        for &index in tet {
            used[index] = true;
        }
    }
    let mut remap = vec![usize::MAX; mesh.nodes.len()];
    let mut new_nodes: Vec<Point> = Vec::new();
    for (index, &node) in mesh.nodes.iter().enumerate() {
        if used[index] {
            remap[index] = new_nodes.len();
            new_nodes.push(node);
        }
    }
    report.dropped_orphans = mesh.nodes.len() - new_nodes.len();
    mesh.tets = kept
        .into_iter()
        .map(|tet| [remap[tet[0]], remap[tet[1]], remap[tet[2]], remap[tet[3]]])
        .collect();
    mesh.nodes = new_nodes;
    report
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
    fn inverted_tet_is_flipped_positive() {
        let mut mesh = right_tet();
        mesh.tets[0] = [0, 2, 1, 3];
        assert!(mesh.signed_volume() < 0.0);
        let report = repair_tets(&mut mesh, 0.0);
        assert_eq!(report.flipped_tets, 1);
        assert_eq!(report.removed_degenerate, 0);
        assert!((mesh.signed_volume() - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(mesh.validate(), Ok(()));
    }

    #[test]
    fn duplicate_node_is_welded() {
        let mut mesh = right_tet();
        mesh.nodes.push([1.0 + 1e-7, 0.0, 0.0]);
        mesh.tets.push([0, 4, 2, 3]);
        let report = repair_tets(&mut mesh, 1e-6);
        assert_eq!(report.welded_nodes, 1);
        assert_eq!(report.dropped_orphans, 0);
        assert_eq!(report.removed_degenerate, 0);
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.tets.len(), 2);
        assert_eq!(mesh.validate(), Ok(()));
        assert!((mesh.signed_volume() - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn weld_collapsing_a_tet_drops_it() {
        let mut mesh = right_tet();
        mesh.nodes.push([1e-7, 0.0, 0.0]);
        mesh.tets.push([4, 1, 2, 3]);
        mesh.tets.push([0, 4, 2, 3]);
        let report = repair_tets(&mut mesh, 1e-6);
        assert_eq!(report.welded_nodes, 1);
        assert_eq!(report.removed_degenerate, 1);
        assert_eq!(mesh.tets.len(), 2);
        assert_eq!(mesh.validate(), Ok(()));
    }

    #[test]
    fn zero_weld_tol_skips_welding() {
        let mut mesh = right_tet();
        mesh.nodes.push([0.0, 0.0, 0.0]);
        mesh.tets.push([4, 1, 2, 3]);
        let report = repair_tets(&mut mesh, 0.0);
        assert_eq!(report.welded_nodes, 0);
        assert_eq!(mesh.nodes.len(), 5);
        assert_eq!(report.dropped_orphans, 0);
    }

    #[test]
    fn flat_degenerate_tet_is_removed() {
        let mut mesh = TetMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2, 3]],
        );
        let report = repair_tets(&mut mesh, 0.0);
        assert_eq!(report.removed_degenerate, 1);
        assert_eq!(report.flipped_tets, 0);
        assert!(mesh.tets.is_empty());
        assert_eq!(report.dropped_orphans, 4);
        assert!(mesh.nodes.is_empty());
    }

    #[test]
    fn orphan_node_is_dropped_and_indices_remapped() {
        let mut mesh = TetMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [9.0, 9.0, 9.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 3, 4]],
        );
        let volume_before = mesh.signed_volume();
        let report = repair_tets(&mut mesh, 0.0);
        assert_eq!(report.dropped_orphans, 1);
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.tets, vec![[0, 1, 2, 3]]);
        assert_eq!(mesh.validate(), Ok(()));
        assert!((mesh.signed_volume() - volume_before).abs() < 1e-12);
    }

    #[test]
    fn healthy_mesh_is_unchanged() {
        let mut mesh = right_tet();
        let original = mesh.clone();
        let report = repair_tets(&mut mesh, 1e-9);
        assert_eq!(report, RepairReport::default());
        assert_eq!(mesh, original);
    }

    #[test]
    fn negative_weld_tol_is_treated_as_skip() {
        let mut mesh = right_tet();
        let report = repair_tets(&mut mesh, -1.0);
        assert_eq!(report.welded_nodes, 0);
        assert_eq!(mesh.validate(), Ok(()));
    }
}
