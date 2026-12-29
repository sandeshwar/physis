//! Three-dimensional Delaunay tetrahedralization by Bowyer-Watson.
//!
//! The entry point takes 3D points and returns a TetMesh whose nodes
//! are exactly those points, in input order. Every returned
//! tetrahedron is oriented to positive signed volume and the
//! tetrahedra together tile the convex hull of the input points.
//!
//! Algorithm: a regular supertetrahedron whose circumradius is
//! SUPERTETRAHEDRON_FACTOR (20) times the bounding-box diagonal,
//! centred on the bounding box, is inserted first, so it strictly
//! contains every input point. Each input point in turn replaces
//! every existing tetrahedron whose circumsphere strictly contains
//! it (its cavity) by tetrahedra joining the point to each cavity
//! boundary face (a face belonging to exactly one cavity
//! tetrahedron). Tetrahedra touching a supertetrahedron vertex are
//! discarded at the end, leaving a tetrahedralization of the convex
//! hull. The cavity search is a plain scan over all current
//! tetrahedra, so the cost is O(n^2) in the number of points; this
//! generator targets the modest point sets typical of test and
//! meshing setups rather than very large inputs.
//!
//! Circumsphere tests: the circumcenter of a tetrahedron is found by
//! solving the 3x3 linear system obtained by equating squared
//! distances to the four vertices, translated to the first vertex
//! for conditioning. A point is treated as inside a circumsphere
//! only when its squared distance to the center is below
//! (1 - CIRCUMSPHERE_REL_TOL) times the squared radius, so points
//! (nearly) cospherical with a tetrahedron count as on, not inside,
//! its sphere. Either triangulation of a cospherical configuration
//! is a valid Delaunay tetrahedralization, so this convention only
//! fixes a deterministic choice among cospherical alternatives.
//! Tetrahedra whose absolute volume is at most 1e-12 times the cube
//! of their longest edge (the shared crate rule in mesh) are
//! treated as degenerate and never emitted; this matters when a
//! point lies exactly on an existing edge or face (common for
//! points on cube faces), where the joining tetrahedron has zero
//! volume and contributes nothing.
//!
//! Input validation rejects fewer than four points, non-finite
//! coordinates, duplicates, collinear sets and coplanar sets. Two
//! points are duplicates when their distance is at most 1e-14 times
//! the bounding-box diagonal. The collinearity and coplanarity
//! checks use a plane through the first point, the farthest point
//! from it, and the point farthest off that line (the Newell-style
//! normal of that first non-collinear triple): every point must lie
//! more than 1e-12 times the diagonal away from the plane, and the
//! triple itself must have a cross product above 1e-12 times the
//! squared diagonal.

use std::collections::BTreeMap;
use std::fmt;

use crate::mesh::{MeshError, Point, TetMesh, tet_is_degenerate, tet_max_edge, tet_volume};

/// Duplicate threshold, relative to the bounding-box diagonal.
const DUPLICATE_REL_TOL: f64 = 1e-14;
/// Collinearity threshold on the largest cross product of the anchor
/// triple, relative to the squared bounding-box diagonal.
const COLLINEAR_REL_TOL: f64 = 1e-12;
/// Coplanarity threshold on the largest point-to-plane distance,
/// relative to the bounding-box diagonal.
const COPLANAR_REL_TOL: f64 = 1e-12;
/// Circumsphere containment tolerance: squared distances within this
/// relative fraction of the squared radius count as on the sphere.
const CIRCUMSPHERE_REL_TOL: f64 = 1e-12;
/// Supertetrahedron circumradius as a multiple of the bounding-box
/// diagonal.
const SUPERTETRAHEDRON_FACTOR: f64 = 20.0;

/// Errors produced by three-dimensional Delaunay tetrahedralization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delaunay3dError {
    /// The point set cannot be tetrahedralized: fewer than four
    /// points, non-finite coordinates, or duplicate points.
    InvalidInput(String),
    /// The point set passed validation but is geometrically
    /// degenerate (collinear or coplanar), or tetrahedralization
    /// produced no usable mesh.
    DegenerateInput(String),
}

impl fmt::Display for Delaunay3dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Delaunay3dError::InvalidInput(message) => {
                write!(f, "invalid Delaunay3D input: {message}")
            }
            Delaunay3dError::DegenerateInput(message) => {
                write!(f, "degenerate Delaunay3D input: {message}")
            }
        }
    }
}

impl std::error::Error for Delaunay3dError {}

/// Convert a Delaunay3dError to the shared MeshError vocabulary.
/// Both variants map to MeshError::InvalidInput carrying the same
/// message, since MeshError has no dedicated Delaunay3D variant.
impl From<Delaunay3dError> for MeshError {
    fn from(error: Delaunay3dError) -> Self {
        match error {
            Delaunay3dError::InvalidInput(message) | Delaunay3dError::DegenerateInput(message) => {
                MeshError::InvalidInput(message)
            }
        }
    }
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

fn dist2(a: Point, b: Point) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}

fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

/// Solve a 3x3 linear system by Gaussian elimination with partial
/// pivoting. Returns None for a singular or non-finite system.
fn solve3(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<Point> {
    for col in 0..3 {
        let pivot = (col..3).max_by(|&a, &b| {
            matrix[a][col]
                .abs()
                .partial_cmp(&matrix[b][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if matrix[pivot][col] == 0.0 || !matrix[pivot][col].is_finite() {
            return None;
        }
        if pivot != col {
            matrix.swap(col, pivot);
            rhs.swap(col, pivot);
        }
        let pivot_row = matrix[col];
        let divisor = pivot_row[col];
        let pivot_rhs = rhs[col];
        for (target, target_rhs) in matrix
            .iter_mut()
            .skip(col + 1)
            .zip(rhs.iter_mut().skip(col + 1))
        {
            let factor = target[col] / divisor;
            if factor != 0.0 {
                for (value, pivot_value) in
                    target.iter_mut().skip(col).zip(pivot_row.iter().skip(col))
                {
                    *value -= factor * *pivot_value;
                }
                *target_rhs -= factor * pivot_rhs;
            }
        }
    }
    let mut solution = [0.0_f64; 3];
    for row in (0..3).rev() {
        let mut value = rhs[row];
        for k in (row + 1)..3 {
            value -= matrix[row][k] * solution[k];
        }
        if matrix[row][row] == 0.0 {
            return None;
        }
        solution[row] = value / matrix[row][row];
    }
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some(solution)
}

/// Circumcenter and circumradius of a tetrahedron, or None when the
/// tetrahedron is degenerate (zero volume within exact arithmetic)
/// or the linear system is singular.
fn circumcenter_opt(tet: &[[f64; 3]; 4]) -> Option<(Point, f64)> {
    let origin = tet[0];
    let mut matrix = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for row in 0..3 {
        let edge = sub(tet[row + 1], origin);
        matrix[row] = [2.0 * edge[0], 2.0 * edge[1], 2.0 * edge[2]];
        rhs[row] = dot(edge, edge);
    }
    let offset = solve3(matrix, rhs)?;
    let center = [
        origin[0] + offset[0],
        origin[1] + offset[1],
        origin[2] + offset[2],
    ];
    if !center.iter().all(|value| value.is_finite()) {
        return None;
    }
    let radius = dist2(center, origin).sqrt();
    radius.is_finite().then_some((center, radius))
}

/// Circumcenter and circumradius of the tetrahedron tet.
///
/// A degenerate (zero-volume) tetrahedron has no finite
/// circumsphere; for such input the center is [NaN, NaN, NaN] and
/// the radius is infinity, matching the infinite limiting radius.
/// Well-formed input is a non-degenerate tetrahedron with finite
/// coordinates.
#[must_use]
pub fn circumcenter(tet: &[[f64; 3]; 4]) -> (Point, f64) {
    circumcenter_opt(tet).unwrap_or(([f64::NAN, f64::NAN, f64::NAN], f64::INFINITY))
}

/// Whether point lies strictly inside the circumsphere of tet,
/// under the documented relative tolerance: points on (or within
/// 1e-12 relative squared distance of) the sphere are not contained.
/// A degenerate tetrahedron has no circumsphere and contains
/// nothing.
#[must_use]
pub fn circumsphere_contains(tet: &[[f64; 3]; 4], point: &Point) -> bool {
    let Some((center, radius)) = circumcenter_opt(tet) else {
        return false;
    };
    if radius == 0.0 {
        return false;
    }
    let radius2 = radius * radius;
    dist2(center, *point) < radius2 * (1.0 - CIRCUMSPHERE_REL_TOL)
}

/// Whether four points form a degenerate tetrahedron under the
/// shared crate rule (absolute volume at most 1e-12 times the cube
/// of the longest edge, or a zero longest edge).
fn tet_is_degenerate_pts(a: Point, b: Point, c: Point, d: Point) -> bool {
    let signed = tet_volume(a, b, c, d);
    if !signed.is_finite() {
        return true;
    }
    tet_is_degenerate(signed, tet_max_edge(a, b, c, d))
}

/// Validate the point set and return (min, max, diagonal) of its
/// bounding box. See the module docs for the tolerance definitions.
fn validate_points(points: &[Point]) -> Result<(Point, Point, f64), Delaunay3dError> {
    if points.len() < 4 {
        return Err(Delaunay3dError::InvalidInput(format!(
            "at least 4 points are required, got {}",
            points.len()
        )));
    }
    if points
        .iter()
        .any(|point| !point.iter().all(|value| value.is_finite()))
    {
        return Err(Delaunay3dError::InvalidInput(
            "all point coordinates must be finite".to_string(),
        ));
    }
    let (min, max) = crate::mesh::bounding_box(points)
        .ok_or_else(|| Delaunay3dError::InvalidInput("point set is empty".to_string()))?;
    let diag = norm(sub(max, min));
    let duplicate_threshold2 = (DUPLICATE_REL_TOL * diag).powi(2);
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            if dist2(points[i], points[j]) <= duplicate_threshold2 {
                return Err(Delaunay3dError::InvalidInput(format!(
                    "duplicate points at indices {i} and {j}"
                )));
            }
        }
    }
    // Anchor triple: the first point, the point farthest from it
    // (defining the base line), and the point farthest off that line.
    let anchor = points[0];
    let mut farthest = anchor;
    let mut farthest2 = 0.0_f64;
    for &point in points {
        let d2 = dist2(anchor, point);
        if d2 > farthest2 {
            farthest2 = d2;
            farthest = point;
        }
    }
    let base = sub(farthest, anchor);
    let mut best: Option<Point> = None;
    let mut best_cross_norm = 0.0_f64;
    for &point in points {
        let crossed = norm(cross(base, sub(point, anchor)));
        if crossed > best_cross_norm {
            best_cross_norm = crossed;
            best = Some(point);
        }
    }
    let Some(best) = best else {
        return Err(Delaunay3dError::DegenerateInput(
            "all points are collinear".to_string(),
        ));
    };
    if best_cross_norm <= COLLINEAR_REL_TOL * diag * diag {
        return Err(Delaunay3dError::DegenerateInput(
            "all points are collinear".to_string(),
        ));
    }
    let normal_raw = cross(base, sub(best, anchor));
    let normal_len = norm(normal_raw);
    if normal_len == 0.0 || !normal_len.is_finite() {
        return Err(Delaunay3dError::DegenerateInput(
            "all points are collinear".to_string(),
        ));
    }
    let unit_normal = [
        normal_raw[0] / normal_len,
        normal_raw[1] / normal_len,
        normal_raw[2] / normal_len,
    ];
    let max_plane_distance = points
        .iter()
        .map(|&point| dot(sub(point, anchor), unit_normal).abs())
        .fold(0.0_f64, f64::max);
    if max_plane_distance <= COPLANAR_REL_TOL * diag {
        return Err(Delaunay3dError::DegenerateInput(
            "all points are coplanar".to_string(),
        ));
    }
    Ok((min, max, diag))
}

/// Bowyer-Watson tetrahedralization of a validated point set,
/// returning tetrahedra as index quadruples into points, each
/// positively oriented.
fn bowyer_watson(
    points: &[Point],
    min: Point,
    max: Point,
    diag: f64,
) -> Result<Vec<[usize; 4]>, Delaunay3dError> {
    let n = points.len();
    if diag == 0.0 || !diag.is_finite() {
        return Err(Delaunay3dError::DegenerateInput(
            "point set has zero extent".to_string(),
        ));
    }
    let center = [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ];
    let radius = SUPERTETRAHEDRON_FACTOR * diag;
    let scale = radius / 3.0_f64.sqrt();
    let directions: [Point; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let mut coords: Vec<Point> = points.to_vec();
    for direction in directions {
        coords.push([
            center[0] + scale * direction[0],
            center[1] + scale * direction[1],
            center[2] + scale * direction[2],
        ]);
    }
    let mut tets: Vec<[usize; 4]> = vec![[n, n + 1, n + 2, n + 3]];
    const LOCAL_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    for point_index in 0..n {
        let point = coords[point_index];
        let mut bad_flags = vec![false; tets.len()];
        let mut bad_count = 0_usize;
        for (tet_index, tet) in tets.iter().enumerate() {
            let corners = [
                coords[tet[0]],
                coords[tet[1]],
                coords[tet[2]],
                coords[tet[3]],
            ];
            if circumsphere_contains(&corners, &point) {
                bad_flags[tet_index] = true;
                bad_count += 1;
            }
        }
        if bad_count == 0 {
            return Err(Delaunay3dError::DegenerateInput(format!(
                "inserting point {point_index} produced an empty cavity"
            )));
        }
        // Boundary faces are those belonging to exactly one bad tet.
        let mut face_counts: BTreeMap<[usize; 3], usize> = BTreeMap::new();
        for (tet_index, &is_bad) in bad_flags.iter().enumerate() {
            if !is_bad {
                continue;
            }
            let tet = tets[tet_index];
            for local in LOCAL_FACES {
                let mut face = [tet[local[0]], tet[local[1]], tet[local[2]]];
                face.sort_unstable();
                *face_counts.entry(face).or_insert(0) += 1;
            }
        }
        let mut next_tets: Vec<[usize; 4]> = Vec::new();
        for (tet_index, tet) in tets.into_iter().enumerate() {
            if !bad_flags[tet_index] {
                next_tets.push(tet);
            }
        }
        for (&face, &count) in &face_counts {
            if count != 1 {
                continue;
            }
            let candidate = [face[0], face[1], face[2], point_index];
            if tet_is_degenerate_pts(coords[face[0]], coords[face[1]], coords[face[2]], point) {
                continue;
            }
            next_tets.push(candidate);
        }
        if next_tets.is_empty() {
            return Err(Delaunay3dError::DegenerateInput(format!(
                "inserting point {point_index} produced an empty cavity"
            )));
        }
        tets = next_tets;
    }
    let mut result: Vec<[usize; 4]> = Vec::new();
    for mut tet in tets {
        if tet.iter().any(|&index| index >= n) {
            continue;
        }
        let corners = [
            coords[tet[0]],
            coords[tet[1]],
            coords[tet[2]],
            coords[tet[3]],
        ];
        let signed = tet_volume(corners[0], corners[1], corners[2], corners[3]);
        if tet_is_degenerate_pts(corners[0], corners[1], corners[2], corners[3]) {
            continue;
        }
        if signed < 0.0 {
            tet.swap(1, 2);
        }
        result.push(tet);
    }
    result.sort_unstable();
    Ok(result)
}

/// Delaunay-tetrahedralize a 3D point set, returning a TetMesh with
/// nodes equal to the input points in input order and
/// positively-oriented tetrahedra exactly covering the convex hull
/// of the points.
///
/// # Errors
///
/// Returns Delaunay3dError::InvalidInput for fewer than four points,
/// non-finite coordinates or duplicate points (within 1e-14 times
/// the bounding-box diagonal), Delaunay3dError::DegenerateInput for
/// collinear or coplanar point sets, and DegenerateInput if no
/// usable tetrahedralization can be produced from an otherwise
/// valid point set.
pub fn delaunay_3d(points: &[Point]) -> Result<TetMesh, Delaunay3dError> {
    let (min, max, diag) = validate_points(points)?;
    let tets = bowyer_watson(points, min, max, diag)?;
    if tets.is_empty() {
        return Err(Delaunay3dError::DegenerateInput(
            "tetrahedralization produced no tetrahedra".to_string(),
        ));
    }
    let mesh = TetMesh::new(points.to_vec(), tets);
    mesh.validate().map_err(|error| {
        Delaunay3dError::DegenerateInput(format!("generated mesh failed validation: {error}"))
    })?;
    if mesh.signed_volume() <= 0.0 {
        return Err(Delaunay3dError::DegenerateInput(
            "tetrahedralization produced non-positive total volume".to_string(),
        ));
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 64-bit LCG (Numerical Recipes constants)
    /// producing values in [0, 1) from the top 53 bits of the state.
    struct Lcg(u64);

    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    fn assert_all_positive(mesh: &TetMesh) {
        for tet in &mesh.tets {
            let volume = mesh.tet_signed_volume(tet).unwrap();
            assert!(volume > 0.0, "tet {tet:?} has non-positive volume {volume}");
        }
    }

    fn cube_corners() -> Vec<Point> {
        let mut points = Vec::new();
        for z in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                for x in [0.0, 1.0] {
                    points.push([x, y, z]);
                }
            }
        }
        points
    }

    #[test]
    fn single_tet_volume_is_exact() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mesh = delaunay_3d(&points).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.nodes, points.to_vec());
        assert_eq!(mesh.tets.len(), 1, "tets: {:?}", mesh.tets);
        let volume = mesh.signed_volume();
        assert!((volume - 1.0 / 6.0).abs() < 1e-12, "volume = {volume}");
        assert_all_positive(&mesh);
    }

    #[test]
    fn cube_corners_fill_cube_volume() {
        let points = cube_corners();
        let mesh = delaunay_3d(&points).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.nodes.len(), 8);
        assert!(
            mesh.tets.len() == 5 || mesh.tets.len() == 6,
            "cube corners should give 5 or 6 tets, got {}: {:?}",
            mesh.tets.len(),
            mesh.tets
        );
        let volume = mesh.signed_volume();
        assert!((volume - 1.0).abs() < 1e-9, "volume = {volume}");
        assert_all_positive(&mesh);
    }

    #[test]
    fn cube_with_face_and_body_centers_fills_cube_volume() {
        let mut points = cube_corners();
        points.extend([
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 1.0],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [0.0, 0.5, 0.5],
            [1.0, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ]);
        let mesh = delaunay_3d(&points).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        let volume = mesh.signed_volume();
        assert!((volume - 1.0).abs() < 1e-9, "volume = {volume}");
        assert_all_positive(&mesh);
        for index in 0..points.len() {
            assert!(
                mesh.tets.iter().any(|tet| tet.contains(&index)),
                "point {index} is unused"
            );
        }
    }

    #[test]
    fn random_points_use_every_point_and_satisfy_empty_sphere() {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        let points: Vec<Point> = (0..60)
            .map(|_| [rng.next_f64(), rng.next_f64(), rng.next_f64()])
            .collect();
        let mesh = delaunay_3d(&points).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.nodes, points);
        assert!(mesh.signed_volume() > 0.0);
        assert_all_positive(&mesh);
        for index in 0..points.len() {
            assert!(
                mesh.tets.iter().any(|tet| tet.contains(&index)),
                "point {index} is unused"
            );
        }
        // Empty-sphere property on a deterministic sample of tets,
        // checked geometrically through the public circumcenter.
        for tet in mesh.tets.iter().take(5) {
            let corners = tet.map(|index| points[index]);
            let (center, radius) = circumcenter(&corners);
            assert!(radius.is_finite() && radius > 0.0, "radius = {radius}");
            for (index, point) in points.iter().enumerate() {
                if tet.contains(&index) {
                    continue;
                }
                let distance = dist2(center, *point).sqrt();
                assert!(
                    distance >= radius * (1.0 - 1e-9),
                    "point {index} inside circumsphere of {tet:?}: \
                     distance {distance} < radius {radius}"
                );
                assert!(
                    !circumsphere_contains(&corners, point),
                    "point {index} inside circumsphere of {tet:?}"
                );
            }
        }
    }

    #[test]
    fn circumcenter_of_right_tet_is_known() {
        let tet = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let (center, radius) = circumcenter(&tet);
        assert!((center[0] - 0.5).abs() < 1e-12);
        assert!((center[1] - 0.5).abs() < 1e-12);
        assert!((center[2] - 0.5).abs() < 1e-12);
        let expected = 3.0_f64.sqrt() / 2.0;
        assert!((radius - expected).abs() < 1e-12, "radius = {radius}");
        for corner in tet {
            assert!((dist2(center, corner).sqrt() - radius).abs() < 1e-12);
        }
        // The interior point (0.1, 0.1, 0.1) is inside, a far point outside.
        assert!(circumsphere_contains(&tet, &[0.1, 0.1, 0.1]));
        assert!(!circumsphere_contains(&tet, &[2.0, 2.0, 2.0]));
        // A coplanar tet has no finite circumsphere.
        let flat = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let (_, flat_radius) = circumcenter(&flat);
        assert_eq!(flat_radius, f64::INFINITY);
        assert!(!circumsphere_contains(&flat, &[0.5, 0.5, 0.0]));
    }

    #[test]
    fn coplanar_points_are_rejected() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        assert!(matches!(
            delaunay_3d(&points),
            Err(Delaunay3dError::DegenerateInput(_))
        ));
    }

    #[test]
    fn collinear_points_are_rejected() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ];
        assert!(matches!(
            delaunay_3d(&points),
            Err(Delaunay3dError::DegenerateInput(_))
        ));
    }

    #[test]
    fn too_few_duplicate_and_nonfinite_points_are_rejected() {
        assert!(matches!(
            delaunay_3d(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            Err(Delaunay3dError::InvalidInput(_))
        ));
        let duplicated = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ];
        assert!(matches!(
            delaunay_3d(&duplicated),
            Err(Delaunay3dError::InvalidInput(_))
        ));
        let nonfinite = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, f64::NAN],
        ];
        assert!(matches!(
            delaunay_3d(&nonfinite),
            Err(Delaunay3dError::InvalidInput(_))
        ));
    }

    #[test]
    fn error_display_and_mesh_error_conversion() {
        let invalid = Delaunay3dError::InvalidInput("bad".to_string());
        assert!(invalid.to_string().contains("bad"));
        assert_eq!(
            MeshError::from(invalid),
            MeshError::InvalidInput("bad".to_string())
        );
        let degenerate = Delaunay3dError::DegenerateInput("flat".to_string());
        assert!(degenerate.to_string().contains("flat"));
        assert_eq!(
            MeshError::from(degenerate),
            MeshError::InvalidInput("flat".to_string())
        );
    }
}
