//! Planar Delaunay triangulation by the Bowyer-Watson algorithm.
//!
//! The public entry points take 2D points and return a TriMesh whose
//! nodes are those points embedded at z = 0, so the resulting mesh is a
//! planar point set in 3D: node i is exactly [x_i, y_i, 0.0] for input
//! point i. Every returned triangle is oriented counter-clockwise in
//! the xy-plane (positive signed area) and the node order of the mesh
//! is exactly the input order.
//!
//! Algorithm: a supertriangle comfortably containing the bounding box
//! is inserted first, then each input point in turn replaces every
//! triangle whose circumcircle contains it (its cavity) by triangles
//! joining the point to each cavity boundary edge. Triangles touching
//! a supertriangle vertex are discarded at the end, leaving a
//! triangulation of the convex hull of the input points. The cavity
//! search is a plain scan over all current triangles, so the cost is
//! O(n^2) in the number of points; this generator targets the modest
//! point sets typical of test and meshing setups rather than very
//! large inputs.
//!
//! Robustness: circumcircle (incircle) tests use the standard 3x3
//! determinant evaluated in f64 after translating the query point to
//! the origin. A point is treated as inside a circumcircle only when
//! the determinant exceeds a relative tolerance of 1e-12 times the
//! fourth power of the largest distance from the query point to a
//! triangle vertex, so points (nearly) cocircular with a triangle -
//! determinants at rounding-error scale - count as on, not inside, the
//! circle. Either diagonal of a cocircular quadrilateral is a valid
//! Delaunay diagonal, so this convention still yields a Delaunay
//! triangulation, just with a deterministic choice among cocircular
//! alternatives. Triangles whose area is at most 1e-12 relative to
//! their longest edge squared are treated as degenerate and never
//! emitted; this matters when a point lies exactly on an existing edge
//! or hull edge (common on grids).
//!
//! Input validation rejects fewer than three points, non-finite
//! coordinates, duplicates, and collinear point sets. Two points are
//! duplicates when their distance is at most 1e-14 times the
//! bounding-box diagonal. All-collinear sets are rejected under the
//! analogous relative tolerance on the largest cross product.

use std::collections::BTreeMap;
use std::fmt;

use crate::mesh::{MeshError, Point, TriMesh};

/// Relative tolerance of the incircle determinant: a determinant whose
/// magnitude is at most this fraction of the fourth power of the largest
/// query-to-vertex distance is treated as zero (cocircular).
const INCIRCLE_REL_TOL: f64 = 1e-12;
/// Duplicate threshold, relative to the bounding-box diagonal.
const DUPLICATE_REL_TOL: f64 = 1e-14;
/// Collinearity threshold on the largest cross product, relative to the
/// squared bounding-box diagonal.
const COLLINEAR_REL_TOL: f64 = 1e-14;
/// A triangle with twice its area at most this fraction of its longest
/// edge squared is degenerate.
const DEGENERATE_TRI_REL_TOL: f64 = 1e-12;
/// Supertriangle margin as a multiple of the larger bounding-box side.
const SUPERTRIANGLE_FACTOR: f64 = 20.0;

/// Errors produced by Delaunay triangulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DelaunayError {
    /// The point set cannot be triangulated: fewer than three points,
    /// non-finite coordinates, duplicate points, or collinear points.
    InvalidInput(String),
    /// The point set passed validation but triangulation produced no
    /// usable (or an invalid) mesh.
    DegenerateInput(String),
}

impl fmt::Display for DelaunayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DelaunayError::InvalidInput(message) => {
                write!(f, "invalid Delaunay input: {message}")
            }
            DelaunayError::DegenerateInput(message) => {
                write!(f, "degenerate Delaunay input: {message}")
            }
        }
    }
}

impl std::error::Error for DelaunayError {}

/// Convert a DelaunayError to the shared MeshError vocabulary. Both
/// variants map to MeshError::InvalidInput carrying the same message,
/// since MeshError has no dedicated Delaunay variant.
impl From<DelaunayError> for MeshError {
    fn from(error: DelaunayError) -> Self {
        match error {
            DelaunayError::InvalidInput(message) | DelaunayError::DegenerateInput(message) => {
                MeshError::InvalidInput(message)
            }
        }
    }
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn cross_z(u: [f64; 2], v: [f64; 2]) -> f64 {
    u[0] * v[1] - u[1] * v[0]
}

/// Twice the signed area of triangle (a, b, c); positive when CCW.
fn signed_area2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    cross_z(sub(b, a), sub(c, a))
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = sub(a, b);
    d[0] * d[0] + d[1] * d[1]
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    dist2(a, b).sqrt()
}

/// Incircle determinant of triangle (a, b, c) and query point d, with
/// the triangle normalised to counter-clockwise order first. The
/// result is positive exactly when d lies inside the circumcircle of
/// (a, b, c) (for a non-degenerate triangle), zero when d is on it.
fn incircle_determinant(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (b, c) = if signed_area2(a, b, c) < 0.0 {
        (c, b)
    } else {
        (b, c)
    };
    let ad = sub(a, d);
    let bd = sub(b, d);
    let cd = sub(c, d);
    let adl = ad[0] * ad[0] + ad[1] * ad[1];
    let bdl = bd[0] * bd[0] + bd[1] * bd[1];
    let cdl = cd[0] * cd[0] + cd[1] * cd[1];
    ad[0] * (bd[1] * cdl - cd[1] * bdl) - ad[1] * (bd[0] * cdl - cd[0] * bdl)
        + adl * (bd[0] * cd[1] - cd[0] * bd[1])
}

/// Whether point d lies strictly inside the circumcircle of triangle
/// (a, b, c), under the documented relative determinant tolerance.
/// Collinear triangles have no circumcircle and contain nothing.
fn incircle_contains(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    if signed_area2(a, b, c) == 0.0 {
        return false;
    }
    let determinant = incircle_determinant(a, b, c, d);
    if determinant <= 0.0 {
        return false;
    }
    let max_dist2 = [dist2(a, d), dist2(b, d), dist2(c, d)]
        .into_iter()
        .fold(0.0_f64, f64::max);
    determinant > INCIRCLE_REL_TOL * max_dist2 * max_dist2
}

/// Whether point lies strictly inside the circumcircle of tri.
///
/// The circumcircle is unsigned, so tri may be given in either
/// orientation; it is normalised to counter-clockwise order internally
/// and the sign convention of the incircle determinant then applies.
/// Points on (or within the documented relative tolerance of) the
/// circle are not contained. A collinear tri has no circumcircle and
/// contains nothing.
#[must_use]
pub fn circumcircle_contains(tri: &[[f64; 2]; 3], point: &[f64; 2]) -> bool {
    incircle_contains(tri[0], tri[1], tri[2], *point)
}

/// Circumradius of the triangle tri: side product over four times the
/// triangle area. A degenerate (zero-area) triangle returns
/// f64::INFINITY, matching the infinite radius of its limiting circle.
#[must_use]
pub fn circumradius(tri: &[[f64; 2]; 3]) -> f64 {
    let area2 = signed_area2(tri[0], tri[1], tri[2]).abs();
    if area2 == 0.0 {
        return f64::INFINITY;
    }
    let sides = distance(tri[1], tri[2]) * distance(tri[0], tri[2]) * distance(tri[0], tri[1]);
    sides / (2.0 * area2)
}

/// Whether triangle (a, b, c) is degenerate under the module rule:
/// twice its area is at most 1e-12 times its longest edge squared.
fn tri_is_degenerate(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let max_edge2 = [dist2(a, b), dist2(b, c), dist2(c, a)]
        .into_iter()
        .fold(0.0_f64, f64::max);
    max_edge2 == 0.0 || signed_area2(a, b, c).abs() <= DEGENERATE_TRI_REL_TOL * max_edge2
}
fn cross_turn(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    cross_z(sub(a, o), sub(b, o))
}

/// Convex hull vertices in counter-clockwise order via the monotonic
/// chain algorithm, excluding collinear points on hull edges. Returns
/// an empty vector for fewer than three distinct points.
fn convex_hull_points(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if points.len() < 3 {
        return Vec::new();
    }
    let mut sorted: Vec<[f64; 2]> = points.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() < 3 {
        return Vec::new();
    }
    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &point in &sorted {
        while lower.len() >= 2
            && cross_turn(lower[lower.len() - 2], lower[lower.len() - 1], point) <= 0.0
        {
            lower.pop();
        }
        lower.push(point);
    }
    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &point in sorted.iter().rev() {
        while upper.len() >= 2
            && cross_turn(upper[upper.len() - 2], upper[upper.len() - 1], point) <= 0.0
        {
            upper.pop();
        }
        upper.push(point);
    }
    // Each chain repeats the endpoints; drop one copy of each.
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Area of the convex hull of points, computed by the monotonic chain
/// algorithm and the shoelace formula. Returns 0.0 for fewer than three
/// points and for collinear point sets. Duplicate and interior points
/// do not affect the result; coordinates are assumed finite.
#[must_use]
pub fn convex_hull_area(points: &[[f64; 2]]) -> f64 {
    let hull = convex_hull_points(points);
    if hull.len() < 3 {
        return 0.0;
    }
    let mut twice_area = 0.0;
    for index in 0..hull.len() {
        let a = hull[index];
        let b = hull[(index + 1) % hull.len()];
        twice_area += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * twice_area.abs()
}

/// Bounding box (min, max) of a non-empty finite point set.
fn bounding_box_2d(points: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let mut min = points[0];
    let mut max = points[0];
    for point in points {
        for axis in 0..2 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    (min, max)
}

/// Validate the input point set for triangulation. See the module docs
/// for the duplicate and collinearity tolerance definitions.
fn validate_points(points: &[[f64; 2]]) -> Result<(), DelaunayError> {
    if points.len() < 3 {
        return Err(DelaunayError::InvalidInput(format!(
            "at least 3 points are required, got {}",
            points.len()
        )));
    }
    if points
        .iter()
        .any(|point| !point[0].is_finite() || !point[1].is_finite())
    {
        return Err(DelaunayError::InvalidInput(
            "all point coordinates must be finite".to_string(),
        ));
    }
    let (min, max) = bounding_box_2d(points);
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let diag2 = dx * dx + dy * dy;
    let diag = diag2.sqrt();
    let duplicate_threshold2 = (DUPLICATE_REL_TOL * diag).powi(2);
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            if dist2(points[i], points[j]) <= duplicate_threshold2 {
                return Err(DelaunayError::InvalidInput(format!(
                    "duplicate points at indices {i} and {j}"
                )));
            }
        }
    }
    // Collinearity: every point must lie (within tolerance) on the line
    // through the first point and the point farthest from it.
    let anchor = points[0];
    let mut farthest = points[0];
    let mut farthest2 = 0.0_f64;
    for &point in points {
        let d2 = dist2(anchor, point);
        if d2 > farthest2 {
            farthest2 = d2;
            farthest = point;
        }
    }
    let base = sub(farthest, anchor);
    let max_cross = points
        .iter()
        .map(|&point| cross_z(base, sub(point, anchor)).abs())
        .fold(0.0_f64, f64::max);
    if max_cross <= COLLINEAR_REL_TOL * diag2 {
        return Err(DelaunayError::InvalidInput(
            "all points are collinear".to_string(),
        ));
    }
    Ok(())
}

/// Bowyer-Watson triangulation of a validated point set, returning
/// triangles as index triples into points in arbitrary orientation.
fn bowyer_watson(points: &[[f64; 2]]) -> Result<Vec<[usize; 3]>, DelaunayError> {
    let n = points.len();
    let (min, max) = bounding_box_2d(points);
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dmax = dx.max(dy);
    if dmax == 0.0 {
        return Err(DelaunayError::DegenerateInput(
            "point set has zero extent".to_string(),
        ));
    }
    let cx = 0.5 * (min[0] + max[0]);
    let margin = SUPERTRIANGLE_FACTOR * dmax;
    // Strictly contains the bounding box: the base sits a full margin
    // below the box and spans far beyond it on both sides.
    let supertriangle = [
        [cx - margin, min[1] - margin],
        [cx + margin, min[1] - margin],
        [cx, max[1] + margin],
    ];
    let mut coords: Vec<[f64; 2]> = points.to_vec();
    coords.extend(supertriangle);
    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
    for point_index in 0..n {
        let point = coords[point_index];
        let mut bad_flags = vec![false; tris.len()];
        let mut bad_count = 0_usize;
        for (tri_index, tri) in tris.iter().enumerate() {
            if incircle_contains(coords[tri[0]], coords[tri[1]], coords[tri[2]], point) {
                bad_flags[tri_index] = true;
                bad_count += 1;
            }
        }
        if bad_count == 0 {
            return Err(DelaunayError::DegenerateInput(format!(
                "inserting point {point_index} produced an empty cavity"
            )));
        }
        // Boundary edges are those belonging to exactly one bad triangle.
        let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (tri_index, &is_bad) in bad_flags.iter().enumerate() {
            if !is_bad {
                continue;
            }
            let tri = tris[tri_index];
            for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let mut next_tris: Vec<[usize; 3]> = Vec::new();
        for (tri_index, tri) in tris.into_iter().enumerate() {
            if !bad_flags[tri_index] {
                next_tris.push(tri);
            }
        }
        for (&(u, v), &count) in &edge_counts {
            if count == 1 && !tri_is_degenerate(coords[u], coords[v], point) {
                next_tris.push([u, v, point_index]);
            }
        }
        tris = next_tris;
    }
    let mut result: Vec<[usize; 3]> = Vec::new();
    for tri in tris {
        if tri.iter().any(|&index| index >= n) {
            continue;
        }
        if tri_is_degenerate(coords[tri[0]], coords[tri[1]], coords[tri[2]]) {
            continue;
        }
        result.push(tri);
    }
    Ok(result)
}
/// Delaunay-triangulate a planar point set, returning a TriMesh with
/// nodes embedded at z = 0 (node i equals [points[i][0], points[i][1],
/// 0.0] exactly, in input order) and counter-clockwise triangles in
/// the xy-plane. The triangles exactly cover the convex hull of the
/// points.
///
/// # Errors
///
/// Returns DelaunayError::InvalidInput for fewer than three points,
/// non-finite coordinates, duplicate points (within 1e-14 of the
/// bounding-box diagonal), or collinear points, and
/// DelaunayError::DegenerateInput if no usable triangulation can be
/// produced from an otherwise valid point set.
pub fn delaunay_2d(points: &[[f64; 2]]) -> Result<TriMesh, DelaunayError> {
    validate_points(points)?;
    let index_tris = bowyer_watson(points)?;
    let nodes: Vec<Point> = points
        .iter()
        .map(|point| [point[0], point[1], 0.0])
        .collect();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(index_tris.len());
    for mut tri in index_tris {
        let area2 = signed_area2(points[tri[0]], points[tri[1]], points[tri[2]]);
        if area2 == 0.0 {
            continue;
        }
        if area2 < 0.0 {
            tri.swap(1, 2);
        }
        tris.push(tri);
    }
    tris.sort();
    if tris.is_empty() {
        return Err(DelaunayError::DegenerateInput(
            "triangulation produced no triangles".to_string(),
        ));
    }
    let mesh = TriMesh::new(nodes, tris);
    mesh.validate().map_err(|error| {
        DelaunayError::DegenerateInput(format!("generated mesh failed validation: {error}"))
    })?;
    Ok(mesh)
}

/// Delaunay-triangulate points together with boundary_points, by
/// concatenating the two sets (interior points first, then boundary
/// points) and calling delaunay_2d.
///
/// This is an unconstrained triangulation: no constraint enforcement
/// is performed, so edges between consecutive boundary points are NOT
/// guaranteed to appear in the output. Callers that need boundary
/// edges present must verify them (for example by checking the
/// resulting edge set, or by comparing convex_hull_area against the
/// summed triangle areas) and are responsible for sampling
/// boundary_points densely enough on the boundary for their
/// application. Duplicate detection applies across the concatenated
/// set, so a boundary point coinciding with an interior point is
/// rejected.
///
/// # Errors
///
/// Propagates the errors of delaunay_2d for the concatenated set.
pub fn delaunay_2d_with_boundary(
    points: &[[f64; 2]],
    boundary_points: &[[f64; 2]],
) -> Result<TriMesh, DelaunayError> {
    let mut combined: Vec<[f64; 2]> = Vec::with_capacity(points.len() + boundary_points.len());
    combined.extend_from_slice(points);
    combined.extend_from_slice(boundary_points);
    delaunay_2d(&combined)
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 64-bit LCG (Numerical Recipes constants) producing
    /// values in [0, 1) from the top 53 bits of the state.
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

    fn tri_points(mesh: &TriMesh, tri: &[usize; 3]) -> [[f64; 2]; 3] {
        [
            [mesh.nodes[tri[0]][0], mesh.nodes[tri[0]][1]],
            [mesh.nodes[tri[1]][0], mesh.nodes[tri[1]][1]],
            [mesh.nodes[tri[2]][0], mesh.nodes[tri[2]][1]],
        ]
    }

    fn total_area(mesh: &TriMesh) -> f64 {
        mesh.tris
            .iter()
            .map(|tri| {
                let pts = tri_points(mesh, tri);
                0.5 * signed_area2(pts[0], pts[1], pts[2]).abs()
            })
            .sum()
    }

    fn min_angle_degrees(mesh: &TriMesh) -> f64 {
        let mut best = f64::INFINITY;
        for tri in &mesh.tris {
            let pts = tri_points(mesh, tri);
            for corner in 0..3 {
                let apex = pts[corner];
                let u = sub(pts[(corner + 1) % 3], apex);
                let v = sub(pts[(corner + 2) % 3], apex);
                let denom =
                    distance(apex, pts[(corner + 1) % 3]) * distance(apex, pts[(corner + 2) % 3]);
                let cos = ((u[0] * v[0] + u[1] * v[1]) / denom).clamp(-1.0, 1.0);
                best = best.min(cos.acos().to_degrees());
            }
        }
        best
    }

    fn circumcenter(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> [f64; 2] {
        let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
        let a2 = a[0] * a[0] + a[1] * a[1];
        let b2 = b[0] * b[0] + b[1] * b[1];
        let c2 = c[0] * c[0] + c[1] * c[1];
        [
            (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
            (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d,
        ]
    }

    #[test]
    fn delaunay_single_triangle_area_is_exact() {
        let points = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]];
        let mesh = delaunay_2d(&points).unwrap();
        assert_eq!(mesh.tris.len(), 1);
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(
            mesh.nodes,
            vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
        );
        assert!((total_area(&mesh) - 6.0).abs() < 1e-12);
        let pts = tri_points(&mesh, &mesh.tris[0]);
        assert!(signed_area2(pts[0], pts[1], pts[2]) > 0.0);
    }

    #[test]
    fn delaunay_square_with_center_gives_four_triangles() {
        let points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
        let mesh = delaunay_2d(&points).unwrap();
        assert_eq!(mesh.tris.len(), 4);
        let center_tris = mesh.tris.iter().filter(|tri| tri.contains(&4)).count();
        assert_eq!(center_tris, 4, "center must connect to all corners");
        assert!((total_area(&mesh) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn delaunay_random_points_cover_hull_and_satisfy_empty_circle() {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let points: Vec<[f64; 2]> = (0..200).map(|_| [rng.next_f64(), rng.next_f64()]).collect();
        let mesh = delaunay_2d(&points).unwrap();
        assert_eq!(mesh.validate(), Ok(()));
        // Nodes are exactly the input points embedded at z = 0.
        let expected_nodes: Vec<Point> = points.iter().map(|p| [p[0], p[1], 0.0]).collect();
        assert_eq!(mesh.nodes, expected_nodes);
        // Every triangle is CCW with positive area.
        for tri in &mesh.tris {
            let pts = tri_points(&mesh, tri);
            assert!(
                signed_area2(pts[0], pts[1], pts[2]) > 0.0,
                "non-CCW triangle {tri:?}"
            );
        }
        // Delaunay triangles exactly cover the convex hull.
        let hull = convex_hull_area(&points);
        let area = total_area(&mesh);
        assert!(
            (area - hull).abs() < 1e-9,
            "triangulated area {area} != hull area {hull}"
        );
        // Empty-circle property, checked geometrically and independently
        // of the implementation determinant: no point may lie inside
        // any triangle circumcircle by more than 1e-9.
        let mut max_violation = f64::NEG_INFINITY;
        for tri in &mesh.tris {
            let pts = tri_points(&mesh, tri);
            let center = circumcenter(pts[0], pts[1], pts[2]);
            let radius = circumradius(&pts);
            for (index, point) in points.iter().enumerate() {
                if tri.contains(&index) {
                    continue;
                }
                // Positive only when the point lies inside the circle.
                let violation = radius - distance(center, *point);
                if violation > max_violation {
                    max_violation = violation;
                }
                assert!(
                    !circumcircle_contains(&pts, point),
                    "point {index} inside circumcircle of {tri:?}"
                );
            }
        }
        assert!(
            max_violation <= 1e-9,
            "max empty-circle violation {max_violation:e} exceeds 1e-9"
        );
    }

    #[test]
    fn delaunay_grid_5x5_gives_32_triangles_covering_square() {
        let mut points = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                points.push([x as f64, y as f64]);
            }
        }
        let mesh = delaunay_2d(&points).unwrap();
        assert_eq!(mesh.nodes.len(), 25);
        assert_eq!(mesh.tris.len(), 32);
        assert!((total_area(&mesh) - 16.0).abs() < 1e-9);
        assert!((convex_hull_area(&points) - 16.0).abs() < 1e-12);
        for tri in &mesh.tris {
            let pts = tri_points(&mesh, tri);
            assert!(signed_area2(pts[0], pts[1], pts[2]) > 0.0);
        }
    }

    #[test]
    fn delaunay_rejects_too_few_points() {
        assert!(matches!(
            delaunay_2d(&[]),
            Err(DelaunayError::InvalidInput(_))
        ));
        assert!(matches!(
            delaunay_2d(&[[0.0, 0.0], [1.0, 0.0]]),
            Err(DelaunayError::InvalidInput(_))
        ));
    }

    #[test]
    fn delaunay_rejects_non_finite_points() {
        let points = [[0.0, 0.0], [1.0, 0.0], [f64::NAN, 1.0]];
        assert!(matches!(
            delaunay_2d(&points),
            Err(DelaunayError::InvalidInput(_))
        ));
    }

    #[test]
    fn delaunay_rejects_collinear_points() {
        let points = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let err = delaunay_2d(&points).unwrap_err();
        assert!(matches!(err, DelaunayError::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("collinear"), "{err}");
    }

    #[test]
    fn delaunay_rejects_duplicate_points() {
        let exact = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
        let err = delaunay_2d(&exact).unwrap_err();
        assert!(matches!(err, DelaunayError::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("duplicate"), "{err}");
        // Within 1e-14 relative to the bounding-box diagonal.
        let near = [[0.0, 0.0], [1e-15, 0.0], [0.0, 1.0], [1.0, 1.0]];
        assert!(matches!(
            delaunay_2d(&near),
            Err(DelaunayError::InvalidInput(_))
        ));
        // Conversion into the shared mesh error vocabulary.
        let mesh_err = MeshError::from(err);
        assert!(matches!(mesh_err, MeshError::InvalidInput(_)));
    }

    #[test]
    fn delaunay_2d_with_boundary_concatenates_unconstrained() {
        let interior = [[0.5, 0.5]];
        let boundary = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mesh = delaunay_2d_with_boundary(&interior, &boundary).unwrap();
        // Interior points first, then boundary points, all at z = 0.
        assert_eq!(mesh.nodes.len(), 5);
        assert_eq!(mesh.nodes[0], [0.5, 0.5, 0.0]);
        assert_eq!(mesh.nodes[4], [0.0, 1.0, 0.0]);
        assert_eq!(mesh.tris.len(), 4);
        assert!((total_area(&mesh) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn delaunay_jittered_grid_min_angle_exceeds_five_degrees() {
        // 5x5 grid, spacing 1. Interior points jittered uniformly in
        // [-0.15, 0.15] from a fixed-seed LCG (seed 42); boundary
        // points stay on the square. Boundary points are kept fixed
        // deliberately: jittering them off the hull edges creates
        // arbitrarily flat ears along the hull (measured minimum
        // angles below 1 degree for all-point jitter variants of
        // this set), which says nothing about interior quality.
        // For this seed and jitter the measured minimum angle is
        // about 35.7 degrees; the 5-degree bound asserted below is
        // therefore loose, and the failure message reports the
        // measured value if it ever regresses.
        let mut rng = Lcg(42);
        let mut points = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                let (jx, jy) = if ix > 0 && ix < 4 && iy > 0 && iy < 4 {
                    ((rng.next_f64() - 0.5) * 0.3, (rng.next_f64() - 0.5) * 0.3)
                } else {
                    (0.0, 0.0)
                };
                points.push([ix as f64 + jx, iy as f64 + jy]);
            }
        }
        let mesh = delaunay_2d(&points).unwrap();
        assert_eq!(mesh.tris.len(), 32);
        let hull = convex_hull_area(&points);
        assert!((hull - 16.0).abs() < 1e-12);
        assert!((total_area(&mesh) - hull).abs() < 1e-9);
        // The triangulation must still be Delaunay: verify with the
        // geometric empty-circle check before trusting the angle bound.
        for tri in &mesh.tris {
            let pts = tri_points(&mesh, tri);
            let center = circumcenter(pts[0], pts[1], pts[2]);
            let radius = circumradius(&pts);
            for (index, point) in points.iter().enumerate() {
                if !tri.contains(&index) {
                    assert!(
                        radius - distance(center, *point) <= 1e-9,
                        "empty-circle violation for point {index} in {tri:?}"
                    );
                }
            }
        }
        let min_angle = min_angle_degrees(&mesh);
        assert!(
            min_angle > 5.0,
            "min triangle angle {min_angle} degrees does not exceed 5"
        );
    }

    #[test]
    fn circumcircle_contains_and_circumradius_behave() {
        // Right triangle with hypotenuse from (0,0) to (1,1) as diameter;
        // circumcenter (0.5, 0.5), circumradius sqrt(2)/2.
        let tri = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        assert!(circumcircle_contains(&tri, &[0.5, 0.5]));
        assert!(!circumcircle_contains(&tri, &[2.0, 2.0]));
        // On the circle is not contained.
        assert!(!circumcircle_contains(&tri, &[1.0, 1.0]));
        // Orientation of the input triangle does not matter.
        let reversed = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
        assert!(circumcircle_contains(&reversed, &[0.5, 0.5]));
        assert!(!circumcircle_contains(&reversed, &[2.0, 2.0]));
        let radius = circumradius(&tri);
        assert!((radius - std::f64::consts::SQRT_2 / 2.0).abs() < 1e-12);
        // Collinear triangles: infinite radius, contain nothing.
        let flat = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        assert_eq!(circumradius(&flat), f64::INFINITY);
        assert!(!circumcircle_contains(&flat, &[1.0, 0.0]));
    }

    #[test]
    fn convex_hull_area_matches_known_values() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        assert!((convex_hull_area(&square) - 1.0).abs() < 1e-12);
        // Interior points do not change the hull area.
        let with_interior = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [0.25, 0.75],
        ];
        assert!((convex_hull_area(&with_interior) - 1.0).abs() < 1e-12);
        let triangle = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]];
        assert!((convex_hull_area(&triangle) - 6.0).abs() < 1e-12);
        // Degenerate inputs have zero hull area.
        assert_eq!(convex_hull_area(&[]), 0.0);
        assert_eq!(convex_hull_area(&[[0.0, 0.0], [1.0, 1.0]]), 0.0);
        assert_eq!(convex_hull_area(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), 0.0);
    }
}
