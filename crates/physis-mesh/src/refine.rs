//! Uniform mesh refinement for tetrahedral and hexahedral meshes.
//!
//! Tetrahedra use red refinement: every edge is split at its midpoint and
//! each parent tet becomes four corner tets plus four tets filling the
//! central octahedron. The octahedron is split around the fixed diagonal
//! between the midpoints of opposite parent edges ab and cd. Surface faces
//! are subdivided identically from both sides of a shared face (four small
//! triangles from the three edge midpoints), so the refined mesh stays
//! conforming; the chosen internal diagonal only affects the interior.
//! Every emitted subtet is orientation-checked with a signed volume: a
//! negative subtet has two indices swapped, and a subtet whose signed
//! volume is zero within a relative threshold (see push_tet) is dropped.
//!
//! Hexahedra use trilinear subdivision. Node-order convention: corners
//! 0, 1, 2, 3 go in order around the bottom face, corners 4, 5, 6, 7 go
//! in the same in-order around the top face, and corner 4+k sits above
//! corner k. For the canonical unit cube the corners are
//! (0,0,0), (1,0,0), (1,1,0), (0,1,0) and
//! (0,0,1), (1,0,1), (1,1,1), (0,1,1).
//! Each hex gains twelve edge midpoints, six face centres and one body
//! centre (the averages of the respective corners, i.e. trilinear
//! interpolation at the half parameters), shared through maps keyed by
//! sorted node ids so neighbours stay conforming. Eight sub-hexes in the
//! same corner convention fill the parent.
//!
//! Elements with out-of-bounds or repeated node indices are skipped, as
//! are degenerate subtets. An empty mesh refines to an empty mesh.

use std::collections::HashMap;

use crate::mesh::{HexMesh, Point, TetMesh, tet_volume};

/// Before/after summary produced by the refinement reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RefinementReport {
    pub elements_before: usize,
    pub elements_after: usize,
    pub volume_before: f64,
    pub volume_after: f64,
    pub max_edge_before: f64,
    pub max_edge_after: f64,
}

fn edge_len(a: Point, b: Point) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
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

/// Push a tet with guaranteed positive orientation.
///
/// The signed volume comes from crate::mesh::tet_volume. A negative
/// volume is fixed by swapping two indices. A tet is dropped when its
/// signed volume is non-finite, or when its magnitude is at most 1e-15
/// times the cube of its longest edge (a relative zero-volume test).
fn push_tet(nodes: &[Point], out: &mut Vec<[usize; 4]>, tet: [usize; 4]) {
    let [a, b, c, d] = tet;
    if a >= nodes.len() || b >= nodes.len() || c >= nodes.len() || d >= nodes.len() {
        return;
    }
    let signed = tet_volume(nodes[a], nodes[b], nodes[c], nodes[d]);
    if !signed.is_finite() {
        return;
    }
    let mut scale = 0.0f64;
    for [i, j] in [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]] {
        let len = edge_len(nodes[i], nodes[j]);
        if len > scale {
            scale = len;
        }
    }
    if scale == 0.0 || signed.abs() <= 1e-15 * scale * scale * scale {
        return;
    }
    let mut fixed = tet;
    if signed < 0.0 {
        fixed.swap(1, 2);
    }
    out.push(fixed);
}

fn has_repeated<const N: usize>(elem: [usize; N]) -> bool {
    let mut sorted = elem;
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

/// Uniform red refinement of a tetrahedral mesh: 1 tet becomes 8 tets.
///
/// Edge midpoints are shared between neighbouring tets through a map
/// keyed by the sorted endpoint pair, so no duplicate nodes are created
/// and shared faces subdivide identically from both sides.
pub fn refine_tets(mesh: &TetMesh) -> TetMesh {
    let mut nodes = mesh.nodes.clone();
    let mut tets: Vec<[usize; 4]> = Vec::with_capacity(mesh.tets.len().saturating_mul(8));
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    for &tet in &mesh.tets {
        let [a, b, c, d] = tet;
        if a >= mesh.nodes.len()
            || b >= mesh.nodes.len()
            || c >= mesh.nodes.len()
            || d >= mesh.nodes.len()
            || has_repeated(tet)
        {
            continue;
        }
        let m_ab = midpoint_id(&mut nodes, &mut edge_map, a, b);
        let m_ac = midpoint_id(&mut nodes, &mut edge_map, a, c);
        let m_ad = midpoint_id(&mut nodes, &mut edge_map, a, d);
        let m_bc = midpoint_id(&mut nodes, &mut edge_map, b, c);
        let m_bd = midpoint_id(&mut nodes, &mut edge_map, b, d);
        let m_cd = midpoint_id(&mut nodes, &mut edge_map, c, d);
        // Four corner tets.
        push_tet(&nodes, &mut tets, [a, m_ab, m_ac, m_ad]);
        push_tet(&nodes, &mut tets, [b, m_ab, m_bc, m_bd]);
        push_tet(&nodes, &mut tets, [c, m_ac, m_bc, m_cd]);
        push_tet(&nodes, &mut tets, [d, m_ad, m_bd, m_cd]);
        // Central octahedron around the diagonal m_ab to m_cd, fanning
        // over the remaining cycle m_ac, m_bc, m_bd, m_ad.
        push_tet(&nodes, &mut tets, [m_ab, m_cd, m_ac, m_bc]);
        push_tet(&nodes, &mut tets, [m_ab, m_cd, m_bc, m_bd]);
        push_tet(&nodes, &mut tets, [m_ab, m_cd, m_bd, m_ad]);
        push_tet(&nodes, &mut tets, [m_ab, m_cd, m_ad, m_ac]);
    }
    TetMesh { nodes, tets }
}

fn face_center_id(
    nodes: &mut Vec<Point>,
    face_map: &mut HashMap<[usize; 4], usize>,
    face: [usize; 4],
) -> usize {
    let mut key = face;
    key.sort_unstable();
    if let Some(&id) = face_map.get(&key) {
        return id;
    }
    let mut centre = [0.0f64; 3];
    for &idx in &face {
        let p = nodes[idx];
        centre[0] += p[0];
        centre[1] += p[1];
        centre[2] += p[2];
    }
    nodes.push([centre[0] * 0.25, centre[1] * 0.25, centre[2] * 0.25]);
    let id = nodes.len() - 1;
    face_map.insert(key, id);
    id
}

fn corner_local_index(x_high: bool, y_high: bool, z_high: bool) -> usize {
    let base = match (x_high, y_high) {
        (false, false) => 0,
        (true, false) => 1,
        (true, true) => 2,
        (false, true) => 3,
    };
    if z_high { base + 4 } else { base }
}

/// Node at a half-grid position of a parent hex. Each coordinate is
/// 0 (low extreme), 1 (midpoint parameter) or 2 (high extreme). Zero
/// midpoints give a corner, one gives an edge midpoint, two give a face
/// centre of the face fixed by the remaining extreme coordinate, and
/// three give the per-hex body centre.
fn hex_node_id(
    nodes: &mut Vec<Point>,
    edge_map: &mut HashMap<(usize, usize), usize>,
    face_map: &mut HashMap<[usize; 4], usize>,
    corners: [usize; 8],
    coord: [u8; 3],
    body_center: usize,
) -> usize {
    let mids = coord.iter().filter(|&&v| v == 1).count();
    match mids {
        0 => corners[corner_local_index(coord[0] == 2, coord[1] == 2, coord[2] == 2)],
        1 => {
            let axis = coord.iter().position(|&v| v == 1).unwrap_or(0);
            let mut lo = coord;
            let mut hi = coord;
            lo[axis] = 0;
            hi[axis] = 2;
            let a = corners[corner_local_index(lo[0] == 2, lo[1] == 2, lo[2] == 2)];
            let b = corners[corner_local_index(hi[0] == 2, hi[1] == 2, hi[2] == 2)];
            midpoint_id(nodes, edge_map, a, b)
        }
        2 => {
            let axis = coord.iter().position(|&v| v != 1).unwrap_or(0);
            let bit = coord[axis] == 2;
            let mut face = [0usize; 4];
            let mut n = 0usize;
            for x_high in [false, true] {
                for y_high in [false, true] {
                    for z_high in [false, true] {
                        let bits = [x_high, y_high, z_high];
                        if bits[axis] == bit {
                            face[n] = corners[corner_local_index(x_high, y_high, z_high)];
                            n += 1;
                        }
                    }
                }
            }
            debug_assert_eq!(n, 4);
            face_center_id(nodes, face_map, face)
        }
        _ => body_center,
    }
}

/// Trilinear subdivision of a hexahedral mesh: 1 hex becomes 8 hexes.
///
/// Corner order follows the module convention: bottom face 0,1,2,3 in
/// order, top face 4,5,6,7 in the same order, 4+k above k. Edge
/// midpoints are keyed by sorted endpoint pairs and face centres by the
/// sorted four corner ids, so neighbours share nodes and stay
/// conforming. The body centre is created once per parent hex.
pub fn refine_hexes(mesh: &HexMesh) -> HexMesh {
    let mut nodes = mesh.nodes.clone();
    let mut hexes: Vec<[usize; 8]> = Vec::with_capacity(mesh.hexes.len().saturating_mul(8));
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut face_map: HashMap<[usize; 4], usize> = HashMap::new();
    for &hex in &mesh.hexes {
        if hex.iter().any(|&i| i >= mesh.nodes.len()) || has_repeated(hex) {
            continue;
        }
        let mut centre = [0.0f64; 3];
        for &idx in &hex {
            let p = mesh.nodes[idx];
            centre[0] += p[0];
            centre[1] += p[1];
            centre[2] += p[2];
        }
        nodes.push([centre[0] * 0.125, centre[1] * 0.125, centre[2] * 0.125]);
        let body_center = nodes.len() - 1;
        for oz in 0..2u8 {
            for oy in 0..2u8 {
                for ox in 0..2u8 {
                    let lx = if ox == 0 { 0 } else { 1 };
                    let hx = if ox == 0 { 1 } else { 2 };
                    let ly = if oy == 0 { 0 } else { 1 };
                    let hy = if oy == 0 { 1 } else { 2 };
                    let lz = if oz == 0 { 0 } else { 1 };
                    let hz = if oz == 0 { 1 } else { 2 };
                    let local = [
                        [lx, ly, lz],
                        [hx, ly, lz],
                        [hx, hy, lz],
                        [lx, hy, lz],
                        [lx, ly, hz],
                        [hx, ly, hz],
                        [hx, hy, hz],
                        [lx, hy, hz],
                    ];
                    let mut sub = [0usize; 8];
                    for (slot, coord) in sub.iter_mut().zip(local.iter()) {
                        *slot = hex_node_id(
                            &mut nodes,
                            &mut edge_map,
                            &mut face_map,
                            hex,
                            *coord,
                            body_center,
                        );
                    }
                    hexes.push(sub);
                }
            }
        }
    }
    HexMesh { nodes, hexes }
}

/// Geometric volume of one hex, by decomposition into the six tets
/// around the body diagonal from corner 0 to corner 6. Returns 0 for
/// out-of-bounds indices.
pub fn hex_volume(nodes: &[Point], hex: [usize; 8]) -> f64 {
    if hex.iter().any(|&i| i >= nodes.len()) {
        return 0.0;
    }
    let p0 = nodes[hex[0]];
    let p6 = nodes[hex[6]];
    let mut total = 0.0f64;
    for [a, b] in [[1usize, 2usize], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]] {
        let vol = tet_volume(p0, p6, nodes[hex[a]], nodes[hex[b]]).abs();
        if vol.is_finite() {
            total += vol;
        }
    }
    total
}

fn tet_mesh_volume(mesh: &TetMesh) -> f64 {
    let mut total = 0.0f64;
    for &tet in &mesh.tets {
        let [a, b, c, d] = tet;
        if a >= mesh.nodes.len()
            || b >= mesh.nodes.len()
            || c >= mesh.nodes.len()
            || d >= mesh.nodes.len()
        {
            continue;
        }
        let vol = tet_volume(mesh.nodes[a], mesh.nodes[b], mesh.nodes[c], mesh.nodes[d]).abs();
        if vol.is_finite() {
            total += vol;
        }
    }
    total
}

fn hex_mesh_volume(mesh: &HexMesh) -> f64 {
    mesh.hexes
        .iter()
        .map(|&hex| hex_volume(&mesh.nodes, hex))
        .sum()
}

/// Longest tet edge in the mesh; 0 for an empty mesh.
pub fn max_edge_tets(mesh: &TetMesh) -> f64 {
    let mut best = 0.0f64;
    for &tet in &mesh.tets {
        for [i, j] in [[0usize, 1usize], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]] {
            let a = tet[i];
            let b = tet[j];
            if a >= mesh.nodes.len() || b >= mesh.nodes.len() {
                continue;
            }
            let len = edge_len(mesh.nodes[a], mesh.nodes[b]);
            if len > best {
                best = len;
            }
        }
    }
    best
}

/// Longest hex edge (the twelve cube edges) in the mesh; 0 if empty.
pub fn max_edge_hexes(mesh: &HexMesh) -> f64 {
    let mut best = 0.0f64;
    for &hex in &mesh.hexes {
        for [i, j] in [
            [0usize, 1usize],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ] {
            let a = hex[i];
            let b = hex[j];
            if a >= mesh.nodes.len() || b >= mesh.nodes.len() {
                continue;
            }
            let len = edge_len(mesh.nodes[a], mesh.nodes[b]);
            if len > best {
                best = len;
            }
        }
    }
    best
}

/// Compare a tet mesh with its refinement: element counts, total
/// geometric volumes (sum of absolute signed tet volumes) and longest
/// edges. Invalid tets are ignored by the volume and edge measures.
pub fn tet_refinement_report(before: &TetMesh, after: &TetMesh) -> RefinementReport {
    RefinementReport {
        elements_before: before.tets.len(),
        elements_after: after.tets.len(),
        volume_before: tet_mesh_volume(before),
        volume_after: tet_mesh_volume(after),
        max_edge_before: max_edge_tets(before),
        max_edge_after: max_edge_tets(after),
    }
}

/// Hex analogue of tet_refinement_report, using hex_volume.
pub fn hex_refinement_report(before: &HexMesh, after: &HexMesh) -> RefinementReport {
    RefinementReport {
        elements_before: before.hexes.len(),
        elements_after: after.hexes.len(),
        volume_before: hex_mesh_volume(before),
        volume_after: hex_mesh_volume(after),
        max_edge_before: max_edge_hexes(before),
        max_edge_after: max_edge_hexes(after),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn unit_cube_hex() -> HexMesh {
        HexMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            hexes: vec![[0, 1, 2, 3, 4, 5, 6, 7]],
        }
    }

    fn signed_tet_volume(mesh: &TetMesh, tet: [usize; 4]) -> f64 {
        tet_volume(
            mesh.nodes[tet[0]],
            mesh.nodes[tet[1]],
            mesh.nodes[tet[2]],
            mesh.nodes[tet[3]],
        )
    }

    fn total_signed_volume(mesh: &TetMesh) -> f64 {
        mesh.tets.iter().map(|&t| signed_tet_volume(mesh, t)).sum()
    }

    fn rel_err(actual: f64, expected: f64) -> f64 {
        (actual - expected).abs() / expected.abs()
    }

    fn assert_nodes_distinct(nodes: &[Point]) {
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                assert!(edge_len(nodes[i], nodes[j]) > 1e-12);
            }
        }
    }

    #[test]
    fn refine_single_tet_preserves_volume_and_shrinks_edges() {
        let before = unit_tet();
        let refined = refine_tets(&before);
        assert_eq!(refined.tets.len(), 8);
        assert_eq!(refined.nodes.len(), 10);
        for &tet in &refined.tets {
            assert!(signed_tet_volume(&refined, tet) > 0.0);
        }
        let before_vol = total_signed_volume(&before);
        assert!((before_vol - 1.0 / 6.0).abs() < 1e-15);
        let after_vol = total_signed_volume(&refined);
        assert!(rel_err(after_vol, before_vol) < 1e-12);
        let max_before = max_edge_tets(&before);
        let max_after = max_edge_tets(&refined);
        assert!(max_after <= 0.8 * max_before);
        assert_nodes_distinct(&refined.nodes);
        println!(
            "single tet: vol {} -> {}, max_edge {} -> {}",
            before_vol, after_vol, max_before, max_after
        );
    }

    #[test]
    fn refine_two_tet_conforming_mesh_shares_midpoints() {
        // Second tet shares the face (1,2,3) and adds apex (1,1,1).
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
        };
        let before_vol = total_signed_volume(&mesh);
        let refined = refine_tets(&mesh);
        assert_eq!(refined.tets.len(), 16);
        // 5 corners + 9 distinct edge midpoints (3 shared-face edges deduped).
        assert_eq!(refined.nodes.len(), 14);
        assert_nodes_distinct(&refined.nodes);
        for &tet in &refined.tets {
            assert!(signed_tet_volume(&refined, tet) > 0.0);
        }
        let after_vol = total_signed_volume(&refined);
        assert!((before_vol - 0.5).abs() < 1e-12);
        assert!(rel_err(after_vol, before_vol) < 1e-12);
        println!("two tets: vol {} -> {}", before_vol, after_vol);
    }

    #[test]
    fn refine_tets_twice_preserves_volume() {
        let once = refine_tets(&unit_tet());
        let twice = refine_tets(&once);
        assert_eq!(once.tets.len(), 8);
        assert_eq!(twice.tets.len(), 64);
        for &tet in &twice.tets {
            assert!(signed_tet_volume(&twice, tet) > 0.0);
        }
        let after_vol = total_signed_volume(&twice);
        assert!(rel_err(after_vol, 1.0 / 6.0) < 1e-12);
        println!("refine twice: 64 tets, vol {}", after_vol);
    }

    #[test]
    fn refine_single_hex_gives_eight_hexes_volume_one() {
        let before = unit_cube_hex();
        assert!((hex_volume(&before.nodes, before.hexes[0]) - 1.0).abs() < 1e-12);
        let refined = refine_hexes(&before);
        assert_eq!(refined.hexes.len(), 8);
        // 8 corners + 12 edge midpoints + 6 face centres + 1 body centre.
        assert_eq!(refined.nodes.len(), 27);
        assert_nodes_distinct(&refined.nodes);
        let mut total = 0.0f64;
        for &hex in &refined.hexes {
            assert!(!has_repeated(hex));
            let vol = hex_volume(&refined.nodes, hex);
            assert!(vol > 0.0);
            total += vol;
        }
        assert!(rel_err(total, 1.0) < 1e-12);
        println!("single hex: 8 sub-hexes, vol {}", total);
    }

    #[test]
    fn refine_two_hexes_sharing_a_face_stays_conforming() {
        let mesh = HexMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [2.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [2.0, 1.0, 1.0],
            ],
            hexes: vec![[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]],
        };
        let refined = refine_hexes(&mesh);
        assert_eq!(refined.hexes.len(), 16);
        // 12 corners + 20 edges + 11 faces (shared face centre deduped) + 2 body centres.
        assert_eq!(refined.nodes.len(), 45);
        assert_nodes_distinct(&refined.nodes);
        let report = hex_refinement_report(&mesh, &refined);
        assert!(rel_err(report.volume_after, report.volume_before) < 1e-12);
        assert!((report.volume_before - 2.0).abs() < 1e-12);
        println!(
            "two hexes: nodes {}, vol {} -> {}",
            refined.nodes.len(),
            report.volume_before,
            report.volume_after
        );
    }

    #[test]
    fn refine_empty_meshes_stay_empty() {
        let tets = refine_tets(&TetMesh::default());
        assert!(tets.nodes.is_empty());
        assert!(tets.tets.is_empty());
        let hexes = refine_hexes(&HexMesh::default());
        assert!(hexes.nodes.is_empty());
        assert!(hexes.hexes.is_empty());
        let report = tet_refinement_report(&TetMesh::default(), &TetMesh::default());
        assert_eq!(report.elements_before, 0);
        assert_eq!(report.elements_after, 0);
        assert_eq!(report.volume_before, 0.0);
        assert_eq!(report.volume_after, 0.0);
        assert_eq!(report.max_edge_before, 0.0);
        assert_eq!(report.max_edge_after, 0.0);
    }

    #[test]
    fn tet_refinement_report_matches_refinement() {
        let before = unit_tet();
        let refined = refine_tets(&before);
        let report = tet_refinement_report(&before, &refined);
        assert_eq!(report.elements_before, 1);
        assert_eq!(report.elements_after, 8);
        assert!(rel_err(report.volume_before, 1.0 / 6.0) < 1e-12);
        assert!(rel_err(report.volume_after, report.volume_before) < 1e-12);
        assert!(report.max_edge_after <= 0.8 * report.max_edge_before);
        println!("tet report: {:?}", report);
    }
}
