//! Triangle surfaces in metres. Load an OBJ or STL, call [Mesh::transformed]
//! for unit conversion or placement, then [Mesh::rasterize] to get a
//! [Region3D] for grid-based flow. Thin features can vanish between cell
//! centres. Refine the grid until volume and the measured flow converge.
//!
//! Open surfaces support closest-point and ray queries. Solids require a
//! closed oriented manifold with shared indices. Nested shells use even-odd
//! filling. The caller must supply non-self-intersecting shells. File normals
//! and materials are ignored. Orient outer faces counterclockwise as seen
//! from outside for outward normals.

use physis_discir::{Grid3D, Region3D};
use std::collections::{HashMap, HashSet};

mod import;
mod search;
mod split;

type Point = [f64; 3];
type Face = [usize; 3];

/// Surface query result. The normal follows the triangle's vertex order,
/// independent of the direction of incidence.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Hit {
    pub point: Point,
    pub normal: Point,
    /// Euclidean distance from the query origin, in metres.
    pub distance: f64,
    /// Index into [Mesh::triangles].
    pub triangle: usize,
}

/// Immutable indexed mesh with a bounding-volume tree and a cached topology check.
#[derive(Debug, Clone)]
pub struct Mesh {
    vertices: Vec<Point>,
    triangles: Vec<Face>,
    normals: Vec<Point>,
    tree: search::Node,
    solid: Result<usize, String>,
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
pub(super) fn along(a: Point, d: Point, t: f64) -> Point {
    std::array::from_fn(|i| a[i] + d[i] * t)
}
pub(super) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(super) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(super) fn norm(v: Point) -> f64 {
    dot(v, v).sqrt()
}
pub(super) fn unit(v: Point) -> Option<Point> {
    let scale = v.into_iter().map(f64::abs).fold(0., f64::max);
    if !finite(v) || scale == 0. {
        return None;
    }
    let scaled = v.map(|x| x / scale);
    let length = norm(scaled);
    Some(scaled.map(|x| x / length))
}
pub(super) fn finite(v: Point) -> bool {
    v.into_iter().all(f64::is_finite)
}

impl Mesh {
    /// Triangle indices start at zero. Rejects invalid indices, non-finite
    /// coordinates and faces too thin to resolve in double precision.
    pub fn new(vertices: Vec<Point>, triangles: Vec<Face>) -> Result<Self, String> {
        if triangles.is_empty() || !vertices.iter().copied().all(finite) {
            return Err("mesh needs triangles and finite vertices".into());
        }
        let mut normals = Vec::with_capacity(triangles.len());
        for (i, &face) in triangles.iter().enumerate() {
            if face.iter().any(|&v| v >= vertices.len()) {
                return Err(format!("invalid vertex index in triangle {i}"));
            }
            let [a, b, c] = face.map(|j| vertices[j]);
            let e = sub(b, a);
            let f = sub(c, a);
            let n = cross(e, f);
            let largest = norm(e).max(norm(f)).max(norm(sub(c, b)));
            let area = norm(n);
            if !area.is_finite() || area <= 64. * f64::EPSILON * largest * largest {
                return Err(format!("degenerate triangle {i}"));
            }
            normals.push(n.map(|x| x / area));
        }
        let tree = search::Node::build(
            &vertices,
            &triangles,
            &mut (0..triangles.len()).collect::<Vec<_>>(),
        );
        if !norm(sub(tree.high, tree.low)).is_finite() {
            return Err("mesh spans an unrepresentable distance".into());
        }
        let solid = topology(&vertices, &triangles);
        Ok(Self {
            vertices,
            triangles,
            normals,
            tree,
            solid,
        })
    }

    pub fn vertices(&self) -> &[Point] {
        &self.vertices
    }
    pub fn triangles(&self) -> &[Face] {
        &self.triangles
    }

    /// Axis-aligned bounds of the triangles, ignoring unused vertices.
    pub fn bounds(&self) -> (Point, Point) {
        (self.tree.low, self.tree.high)
    }

    /// Apply a nonsingular row-major linear map, then a translation.
    /// A reflection reverses face order to preserve outward normals.
    pub fn transformed(&self, linear: [Point; 3], translation: Point) -> Result<Self, String> {
        let det = dot(linear[0], cross(linear[1], linear[2]));
        if !det.is_finite() || det == 0. {
            return Err("mesh transform must be finite and invertible".into());
        }
        let vertices = self
            .vertices
            .iter()
            .map(|&p| std::array::from_fn(|i| dot(linear[i], p) + translation[i]))
            .collect();
        let mut triangles = self.triangles.clone();
        if det < 0. {
            for t in &mut triangles {
                t.swap(1, 2);
            }
        }
        Self::new(vertices, triangles)
    }

    /// Checks face duplication, opposite winding along shared edges, a single
    /// closed fan at each used vertex and nonzero volume for each connected
    /// shell. Does not detect intersections.
    pub fn validate_solid(&self) -> Result<(), String> {
        self.shell_count().map(|_| ())
    }

    /// Number of connected shells after checking solid topology.
    pub(crate) fn shell_count(&self) -> Result<usize, String> {
        self.solid.clone()
    }

    /// Closest surface point in Euclidean distance. Non-finite queries return None.
    pub fn closest_point(&self, point: Point) -> Option<Hit> {
        if !finite(point) {
            return None;
        }
        let mut best = None;
        self.tree.nearest(self, point, &mut best);
        best
    }

    /// Nearest forward intersection from either side. Direction need not be unit.
    /// Coplanar rays and hits within roundoff of the origin are skipped.
    pub fn ray_hit(&self, origin: Point, direction: Point) -> Option<Hit> {
        if !finite(origin) {
            return None;
        }
        let dir = unit(direction)?;
        let mut best: Option<Hit> = None;
        self.tree.cast(self, origin, dir, &mut |hit, _| {
            if best.is_none_or(|b| hit.distance < b.distance) {
                best = Some(hit);
            }
        });
        best
    }

    /// Closed-solid containment, including points on the boundary.
    pub fn contains(&self, point: Point) -> Result<bool, String> {
        self.validate_solid()?;
        if !finite(point) {
            return Err("query point must be finite".into());
        }
        Ok(self.inside(point))
    }

    /// Select cells whose centres are in the solid or on its surface.
    pub fn rasterize(&self, grid: &Grid3D) -> Result<Region3D, String> {
        self.validate_solid()?;
        Ok(Region3D::from_fn(grid, |p| self.inside(p)))
    }

    fn inside(&self, p: Point) -> bool {
        let (lo, hi) = self.bounds();
        if (0..3).any(|i| p[i] < lo[i] || p[i] > hi[i]) {
            return false;
        }
        // For a point on a face a ray may point inward or outward. Classify
        // the boundary independently before counting strict intersections.
        let tol = 64. * f64::EPSILON * norm(sub(hi, lo));
        if self.closest_point(p).is_some_and(|h| h.distance <= tol) {
            return true;
        }

        // Rays grazing a vertex/edge can count both incident triangles.
        // Retry from the same point in a different direction for those rays.
        for d in [[1., 0., 0.], [0.421, 1., 0.367], [-0.723, 0.273, 1.]] {
            let (mut odd, mut ambiguous) = (false, false);
            self.tree.cast(self, p, unit(d).unwrap(), &mut |_, edge| {
                odd = !odd;
                ambiguous |= edge;
            });
            if !ambiguous {
                return odd;
            }
        }
        // Solid angle is slower but does not depend on choosing a ray.
        let angle: f64 = self
            .triangles
            .iter()
            .map(|face| {
                let [a, b, c] = face.map(|i| unit(sub(self.vertices[i], p)).unwrap());
                2. * dot(a, cross(b, c)).atan2(1. + dot(a, b) + dot(b, c) + dot(c, a))
            })
            .sum();
        (angle / (4. * std::f64::consts::PI)).round() as i64 % 2 != 0
    }
}

// A directed edge (a,b) maps to the next neighbour c around vertex a.
// Opposite edges ensure consistent orientation. Traversing the neighbour
// cycles also rejects two otherwise closed shells pinched at one vertex.
fn topology(vertices: &[Point], faces: &[Face]) -> Result<usize, String> {
    let mut fans = HashMap::new();
    let mut unique = HashSet::new();
    let mut starts = HashMap::new();
    for &[a, b, c] in faces {
        let mut face = [a, b, c];
        face.sort_unstable();
        if !unique.insert(face) {
            return Err("duplicate triangle in solid".into());
        }
        for (v, u, w) in [(a, b, c), (b, c, a), (c, a, b)] {
            starts.insert(v, u);
            if fans.insert((v, u), w).is_some() {
                return Err("non-manifold or inconsistently wound edge".into());
            }
        }
    }
    let mut shells = 0;
    for &[root, _, _] in faces {
        if !starts.contains_key(&root) {
            continue;
        }
        // Integrate signed tetrahedron volumes separately for each shell so
        // an oppositely wound second shell cannot cancel a real volume.
        let origin = vertices[root];
        shells += 1;
        let mut volume6 = 0.;
        let mut total6 = 0.;
        let mut stack = vec![root];
        while let Some(v) = stack.pop() {
            let Some(start) = starts.remove(&v) else {
                continue;
            };
            let mut u = start;
            loop {
                let w = fans.remove(&(v, u)).ok_or("open edge in solid")?;
                if v < u && v < w {
                    let [a, b, c] = [v, u, w].map(|i| sub(vertices[i], origin));
                    let term = dot(a, cross(b, c));
                    volume6 += term;
                    total6 += term.abs();
                }
                if starts.contains_key(&u) {
                    stack.push(u);
                }
                u = w;
                if u == start {
                    break;
                }
            }
        }
        if !total6.is_finite() || volume6.abs() <= 64. * f64::EPSILON * total6 {
            return Err("unresolved or zero-volume shell".into());
        }
    }
    if !fans.is_empty() {
        return Err("non-manifold vertex in solid".into());
    }
    Ok(shells)
}
