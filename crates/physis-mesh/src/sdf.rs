//! Signed distance fields, constructive solid geometry and surface meshing.
//!
//! An [`Sdf`] describes a solid by a scalar field whose value is negative
//! inside the solid, zero on the surface and positive outside. The sign
//! convention is load-bearing: [`mesh_sdf`] extracts the zero level set and
//! orients every emitted triangle so that its geometric normal agrees with
//! the SDF gradient, which points outward for a field with this convention.
//!
//! Primitives use exact Euclidean distance formulas. A sphere uses the
//! distance to its centre minus the radius. A box uses the standard
//! Inigo Quilez box formula: the length of the positive part of
//! `abs(p - centre) - half_extents` outside, plus the dominant (largest,
//! hence closest to zero) component clamped above by zero inside. A finite
//! cylinder uses the analogous two-dimensional formula in the
//! (radial distance, axial coordinate) plane, which is exact because the
//! closest point of a cylinder shares the radial direction of the query
//! point (when the query point is off the axis).
//!
//! Constructive combinations follow the usual field rules. Union takes the
//! minimum, intersection takes the maximum and subtraction `a - b` takes
//! `max(a, -b)`. These rules are exact for the sign of the field and give
//! lower bounds on the true distance of the combined solid (they can
//! underestimate distance near union seams, as is standard for CSG fields).
//!
//! [`Sdf::SmoothUnion`] uses the polynomial smooth minimum with smoothing
//! parameter `k`. With `h = clamp(0.5 + 0.5 * (b - a) / k, 0, 1)` the result
//! is `mix(b, a, h) - k * h * (1 - h)`. This is an approximation, not an
//! exact distance: the result lies between `min(a, b) - k / 4` and
//! `min(a, b)`, so the zero level set bulges outward near the junction by
//! up to `k / 4` in field value and the gradient magnitude is not
//! identically one. Larger `k` blends over a wider region and lowers the
//! field at points where the two inputs are comparable.
//!
//! [`mesh_sdf`] samples the field on a structured grid over an
//! axis-aligned domain box, splits every grid cube into six tetrahedra
//! with the Kuhn (Freudenthal) decomposition around the body diagonal, and
//! runs marching tetrahedra on each tetrahedron, placing vertices on edges
//! by linear interpolation of the field values. The decomposition is
//! translation invariant, so the diagonal chosen on a shared cube face is
//! the same from both neighbouring cubes and the tet mesh is conforming.
//! Crossing points on a grid edge are welded into a single mesh vertex
//! keyed by the sorted pair of global grid-node indices, so triangles from
//! adjacent tetrahedra share vertices consistently instead of duplicating
//! near-identical points. If the field has no sign change inside the
//! domain the result is an empty [`TriMesh`] returned as `Ok`, since an
//! empty surface is a legitimate outcome of sampling a distant solid.
//!
//! Note on volume: `mesh.rs` already provides `TriMesh::signed_volume`,
//! so this module deliberately does not define a duplicate free
//! `signed_volume` function. Callers who need the enclosed volume of a
//! surface produced here should use `mesh.signed_volume()`.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

use crate::mesh::{Point, TriMesh};

/// Error returned by SDF validation, construction and meshing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SdfError {
    /// A parameter was non-finite, non-positive where positivity is
    /// required, or structurally invalid (for example a zero-length
    /// cylinder axis or a domain with `max` not above `min`).
    InvalidParameter(String),
}

impl fmt::Display for SdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SdfError::InvalidParameter(message) => {
                write!(f, "invalid SDF parameter: {message}")
            }
        }
    }
}

impl Error for SdfError {}

fn invalid(message: String) -> SdfError {
    SdfError::InvalidParameter(message)
}

fn finite_point(name: &str, p: Point) -> Result<(), SdfError> {
    if p.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must have only finite components, got {p:?}"
        )))
    }
}

fn positive_finite(name: &str, value: f64) -> Result<(), SdfError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be finite and greater than zero, got {value}"
        )))
    }
}

fn vsub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vadd(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vscale(a: Point, s: f64) -> Point {
    [a[0] * s, a[1] * s, a[2] * s]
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

fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

fn unit_vector(a: Point) -> Option<Point> {
    let n = norm(a);
    if n > 0.0 && n.is_finite() {
        Some(vscale(a, 1.0 / n))
    } else {
        None
    }
}

fn smooth_union_value(a: f64, b: f64, k: f64) -> f64 {
    if !(k > 0.0 && k.is_finite()) {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + h * (a - b) - k * h * (1.0 - h)
}

/// A signed distance field over three-dimensional space.
///
/// Values are negative inside the described solid, zero on its surface and
/// positive outside. Primitive variants can be constructed directly and
/// then checked with [`Sdf::validate`]; [`mesh_sdf`] validates before
/// sampling. The finite cylinder is the one primitive with a preferred
/// constructor, [`Sdf::cylinder`], because it normalizes the axis so the
/// stored field denotes a unit direction.
#[derive(Clone, Debug, PartialEq)]
pub enum Sdf {
    /// Sphere with the given centre and radius.
    Sphere {
        /// Centre of the sphere.
        center: Point,
        /// Radius of the sphere; must be finite and greater than zero.
        radius: f64,
    },
    /// Axis-aligned box with the given centre and half extents.
    Box {
        /// Centre of the box.
        center: Point,
        /// Half extents along each axis; every component must be finite
        /// and greater than zero.
        half_extents: Point,
    },
    /// Finite capped cylinder starting at `base` and extending `height`
    /// along `axis`. The stored axis should be a unit vector; use
    /// [`Sdf::cylinder`] to have one normalized for you. Evaluation also
    /// normalizes defensively, so a directly constructed non-unit axis
    /// still denotes the same solid.
    Cylinder {
        /// Centre of the base cap.
        base: Point,
        /// Unit direction from the base cap to the top cap.
        axis: Point,
        /// Distance from base to top cap; must be finite and positive.
        height: f64,
        /// Radius of the circular caps; must be finite and positive.
        radius: f64,
    },
    /// Union of two solids: value is the minimum of the two fields.
    Union(Box<Sdf>, Box<Sdf>),
    /// Intersection of two solids: value is the maximum of the fields.
    Intersection(Box<Sdf>, Box<Sdf>),
    /// Subtraction `a - b`: value is `max(a, -b)`. The zero set contains
    /// the part of the surface of `a` outside `b` plus the part of the
    /// surface of `b` inside `a`, oriented outward from the remaining
    /// solid when extracted by [`mesh_sdf`].
    Subtraction(Box<Sdf>, Box<Sdf>),
    /// Polynomial smooth union of two fields with smoothing parameter
    /// `k`; see the module documentation for the approximation bounds.
    SmoothUnion(Box<Sdf>, Box<Sdf>, f64),
}

impl Sdf {
    /// Construct a finite cylinder from `base` along `axis`, normalizing
    /// the axis. The cylinder extends `height` from the base cap and has
    /// the given radius.
    ///
    /// # Errors
    ///
    /// Returns [`SdfError::InvalidParameter`] if any coordinate is
    /// non-finite, if `axis` has zero length, or if `height` or `radius`
    /// is not finite and greater than zero.
    pub fn cylinder(base: Point, axis: Point, height: f64, radius: f64) -> Result<Self, SdfError> {
        finite_point("cylinder base", base)?;
        finite_point("cylinder axis", axis)?;
        let axis = unit_vector(axis).ok_or_else(|| {
            invalid(format!(
                "cylinder axis must be a nonzero finite vector, got {axis:?}"
            ))
        })?;
        positive_finite("cylinder height", height)?;
        positive_finite("cylinder radius", radius)?;
        Ok(Sdf::Cylinder {
            base,
            axis,
            height,
            radius,
        })
    }

    /// Check every parameter of this field recursively.
    ///
    /// Radii, box half extents, cylinder height and the smooth-union
    /// parameter must be finite and greater than zero. Centres, bases and
    /// the cylinder axis must be finite, and the axis must be nonzero. A
    /// non-unit cylinder axis is accepted because evaluation normalizes
    /// it; the [`Sdf::cylinder`] constructor stores a normalized axis.
    ///
    /// # Errors
    ///
    /// Returns [`SdfError::InvalidParameter`] describing the first invalid
    /// parameter found.
    pub fn validate(&self) -> Result<(), SdfError> {
        match self {
            Sdf::Sphere { center, radius } => {
                finite_point("sphere center", *center)?;
                positive_finite("sphere radius", *radius)
            }
            Sdf::Box {
                center,
                half_extents,
            } => {
                finite_point("box center", *center)?;
                for (axis_index, component) in half_extents.iter().enumerate() {
                    positive_finite(&format!("box half_extent[{axis_index}]"), *component)?;
                }
                Ok(())
            }
            Sdf::Cylinder {
                base,
                axis,
                height,
                radius,
            } => {
                finite_point("cylinder base", *base)?;
                finite_point("cylinder axis", *axis)?;
                if unit_vector(*axis).is_none() {
                    return Err(invalid(format!(
                        "cylinder axis must be a nonzero finite vector, got {axis:?}"
                    )));
                }
                positive_finite("cylinder height", *height)?;
                positive_finite("cylinder radius", *radius)
            }
            Sdf::Union(a, b) | Sdf::Intersection(a, b) | Sdf::Subtraction(a, b) => {
                a.validate()?;
                b.validate()
            }
            Sdf::SmoothUnion(a, b, k) => {
                a.validate()?;
                b.validate()?;
                positive_finite("smooth union k", *k)
            }
        }
    }

    /// Evaluate the field at `p`: negative inside, zero on the surface
    /// and positive outside.
    ///
    /// Primitive formulas are exact Euclidean distances. Combinations
    /// use min, max and max-with-negation, except smooth union which uses
    /// the polynomial blend documented at module level. Evaluation does
    /// not validate parameters (use [`Sdf::validate`] for that): a
    /// non-positive smooth-union `k` falls back to the plain minimum and
    /// a zero or non-finite cylinder axis yields positive infinity
    /// (outside everywhere) instead of a panic or a NaN.
    pub fn eval(&self, p: Point) -> f64 {
        match self {
            Sdf::Sphere { center, radius } => norm(vsub(p, *center)) - radius,
            Sdf::Box {
                center,
                half_extents,
            } => {
                let q = [
                    (p[0] - center[0]).abs() - half_extents[0],
                    (p[1] - center[1]).abs() - half_extents[1],
                    (p[2] - center[2]).abs() - half_extents[2],
                ];
                let outside = norm([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]);
                let inside = q[0].max(q[1]).max(q[2]).min(0.0);
                outside + inside
            }
            Sdf::Cylinder {
                base,
                axis,
                height,
                radius,
            } => {
                let Some(axis) = unit_vector(*axis) else {
                    return f64::INFINITY;
                };
                let rel = vsub(p, *base);
                let axial = dot(rel, axis);
                let radial = norm(vsub(rel, vscale(axis, axial)));
                let du = radial - radius;
                let dv = (axial - 0.5 * height).abs() - 0.5 * height;
                let outside = ((du.max(0.0)).powi(2) + (dv.max(0.0)).powi(2)).sqrt();
                let inside = du.max(dv).min(0.0);
                outside + inside
            }
            Sdf::Union(a, b) => a.eval(p).min(b.eval(p)),
            Sdf::Intersection(a, b) => a.eval(p).max(b.eval(p)),
            Sdf::Subtraction(a, b) => a.eval(p).max(-b.eval(p)),
            Sdf::SmoothUnion(a, b, k) => smooth_union_value(a.eval(p), b.eval(p), *k),
        }
    }
}

fn sdf_gradient(sdf: &Sdf, p: Point, step: f64) -> Point {
    let mut gradient = [0.0; 3];
    for (axis, component) in gradient.iter_mut().enumerate() {
        let mut plus = p;
        plus[axis] += step;
        let mut minus = p;
        minus[axis] -= step;
        *component = (sdf.eval(plus) - sdf.eval(minus)) / (2.0 * step);
    }
    gradient
}

struct Mesher {
    values: Vec<f64>,
    positions: Vec<Point>,
    welded: HashMap<(usize, usize), usize>,
    nodes: Vec<Point>,
}

impl Mesher {
    fn crossing(&mut self, a: usize, b: usize) -> usize {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(index) = self.welded.get(&key) {
            return *index;
        }
        let (lo, hi) = key;
        let flo = self.values[lo];
        let fhi = self.values[hi];
        let denom = flo - fhi;
        let t = if denom == 0.0 {
            0.5
        } else {
            (flo / denom).clamp(0.0, 1.0)
        };
        let plo = self.positions[lo];
        let phi = self.positions[hi];
        let point = [
            plo[0] + t * (phi[0] - plo[0]),
            plo[1] + t * (phi[1] - plo[1]),
            plo[2] + t * (phi[2] - plo[2]),
        ];
        let index = self.nodes.len();
        self.nodes.push(point);
        self.welded.insert(key, index);
        index
    }

    fn emit(&mut self, sdf: &Sdf, gradient_step: f64, tri: [usize; 3], tris: &mut Vec<[usize; 3]>) {
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            return;
        }
        let a = self.nodes[tri[0]];
        let b = self.nodes[tri[1]];
        let c = self.nodes[tri[2]];
        let normal = cross(vsub(b, a), vsub(c, a));
        if dot(normal, normal) == 0.0 {
            return;
        }
        let centroid = vscale(vadd(vadd(a, b), c), 1.0 / 3.0);
        let gradient = sdf_gradient(sdf, centroid, gradient_step);
        let mut tri = tri;
        if dot(normal, gradient) < 0.0 {
            tri.swap(1, 2);
        }
        tris.push(tri);
    }

    fn process_tet(
        &mut self,
        sdf: &Sdf,
        gradient_step: f64,
        tet: [usize; 4],
        tris: &mut Vec<[usize; 3]>,
    ) {
        let inside: [bool; 4] = std::array::from_fn(|local| self.values[tet[local]] < 0.0);
        let count = inside.iter().filter(|flag| **flag).count();
        match count {
            0 | 4 => {}
            1 | 3 => {
                let apex = if count == 1 {
                    inside.iter().position(|flag| *flag)
                } else {
                    inside.iter().position(|flag| !*flag)
                };
                let Some(apex) = apex else { return };
                let mut others = [0usize; 3];
                let mut slot = 0;
                for (local, vertex) in tet.iter().enumerate() {
                    if local != apex {
                        others[slot] = *vertex;
                        slot += 1;
                    }
                }
                let apex_vertex = tet[apex];
                let tri = [
                    self.crossing(apex_vertex, others[0]),
                    self.crossing(apex_vertex, others[1]),
                    self.crossing(apex_vertex, others[2]),
                ];
                self.emit(sdf, gradient_step, tri, tris);
            }
            2 => {
                let mut inside_vertices = [0usize; 2];
                let mut outside_vertices = [0usize; 2];
                let mut in_slot = 0;
                let mut out_slot = 0;
                for (local, vertex) in tet.iter().enumerate() {
                    if inside[local] {
                        inside_vertices[in_slot] = *vertex;
                        in_slot += 1;
                    } else {
                        outside_vertices[out_slot] = *vertex;
                        out_slot += 1;
                    }
                }
                let [a, b] = inside_vertices;
                let [c, d] = outside_vertices;
                let ac = self.crossing(a, c);
                let bc = self.crossing(b, c);
                let bd = self.crossing(b, d);
                let ad = self.crossing(a, d);
                self.emit(sdf, gradient_step, [ac, bc, bd], tris);
                self.emit(sdf, gradient_step, [ac, bd, ad], tris);
            }
            _ => unreachable!("tet sign count is between zero and four"),
        }
    }
}

/// Extract the zero level set of `sdf` over the domain box from `min` to
/// `max` (inclusive) as a triangle surface mesh.
///
/// `resolution` is the number of grid cells along the longest domain
/// axis; the other axes use proportionally many cells, with a minimum of
/// one cell per axis, so cells stay roughly cubic. The field is sampled
/// at grid nodes, each cube is split into six Kuhn tetrahedra and marching
/// tetrahedra emits the surface with vertices welded by global grid-edge
/// identity and triangles oriented outward (face normal aligned with the
/// SDF gradient at the triangle centroid).
///
/// If the field has no sign change inside the domain, an empty
/// [`TriMesh`] is returned as `Ok`. Because a surface that cuts through
/// the domain boundary is truncated there, callers should choose a domain
/// that strictly contains the solid for a closed result and a meaningful
/// signed volume.
///
/// # Errors
///
/// Returns [`SdfError::InvalidParameter`] if the field fails
/// [`Sdf::validate`], if any bound is non-finite, if `max` is not above
/// `min` on every axis, if `resolution` is zero, or if the grid size
/// overflows `usize`.
pub fn mesh_sdf(sdf: &Sdf, min: Point, max: Point, resolution: usize) -> Result<TriMesh, SdfError> {
    sdf.validate()?;
    finite_point("domain min", min)?;
    finite_point("domain max", max)?;
    if resolution == 0 {
        return Err(invalid("resolution must be greater than zero".to_string()));
    }
    let extents = vsub(max, min);
    for (axis, extent) in extents.iter().enumerate() {
        if *extent <= 0.0 {
            return Err(invalid(format!(
                "domain max must be above domain min on axis {axis}, got min {min:?} and max {max:?}"
            )));
        }
    }
    let longest = extents[0].max(extents[1]).max(extents[2]);
    let cells: [usize; 3] = std::array::from_fn(|axis| {
        ((resolution as f64 * extents[axis] / longest).round() as usize).max(1)
    });
    let nodes_per_axis = [cells[0] + 1, cells[1] + 1, cells[2] + 1];
    let total = nodes_per_axis[0]
        .checked_mul(nodes_per_axis[1])
        .and_then(|partial| partial.checked_mul(nodes_per_axis[2]))
        .ok_or_else(|| invalid("grid dimensions overflow usize".to_string()))?;
    let mut positions = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);
    for k in 0..nodes_per_axis[2] {
        for j in 0..nodes_per_axis[1] {
            for i in 0..nodes_per_axis[0] {
                let point = [
                    min[0] + extents[0] * (i as f64 / cells[0] as f64),
                    min[1] + extents[1] * (j as f64 / cells[1] as f64),
                    min[2] + extents[2] * (k as f64 / cells[2] as f64),
                ];
                positions.push(point);
                values.push(sdf.eval(point));
            }
        }
    }
    let node_index = |i: usize, j: usize, k: usize| -> usize {
        (k * nodes_per_axis[1] + j) * nodes_per_axis[0] + i
    };
    let spacings = [
        extents[0] / cells[0] as f64,
        extents[1] / cells[1] as f64,
        extents[2] / cells[2] as f64,
    ];
    let min_spacing = spacings.iter().copied().fold(f64::INFINITY, f64::min);
    let raw_step = min_spacing * 1e-3;
    let gradient_step = if raw_step > 0.0 && raw_step.is_finite() {
        raw_step
    } else {
        min_spacing
    };
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut mesher = Mesher {
        values,
        positions,
        welded: HashMap::new(),
        nodes: Vec::new(),
    };
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for k in 0..cells[2] {
        for j in 0..cells[1] {
            for i in 0..cells[0] {
                for permutation in PERMUTATIONS {
                    let mut offsets = [[0usize; 3]; 4];
                    offsets[1][permutation[0]] = 1;
                    offsets[2][permutation[0]] = 1;
                    offsets[2][permutation[1]] = 1;
                    offsets[3] = [1, 1, 1];
                    let tet: [usize; 4] = std::array::from_fn(|corner| {
                        let offset = offsets[corner];
                        node_index(i + offset[0], j + offset[1], k + offset[2])
                    });
                    mesher.process_tet(sdf, gradient_step, tet, &mut tris);
                }
            }
        }
    }
    Ok(TriMesh {
        nodes: mesher.nodes,
        tris,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual} differs from expected {expected} by more than {tolerance}"
        );
    }

    fn sphere(center: Point, radius: f64) -> Sdf {
        Sdf::Sphere { center, radius }
    }

    #[test]
    fn sphere_sdf_exact_values() {
        let sdf = sphere([1.0, 2.0, 3.0], 2.0);
        assert_close(sdf.eval([1.0, 2.0, 3.0]), -2.0, 1e-12);
        assert_close(sdf.eval([3.0, 2.0, 3.0]), 0.0, 1e-12);
        assert_close(sdf.eval([1.0, 2.0, -1.0]), 2.0, 1e-12);
        assert_close(sdf.eval([1.0, 5.5, 3.0]), 1.5, 1e-12);
        assert_close(sdf.eval([0.0, 2.0, 3.0]), -1.0, 1e-12);
    }

    #[test]
    fn box_sdf_exact_values() {
        let sdf = Sdf::Box {
            center: [0.0, 0.0, 0.0],
            half_extents: [1.0, 2.0, 3.0],
        };
        assert_close(sdf.eval([0.0, 0.0, 0.0]), -1.0, 1e-12);
        assert_close(sdf.eval([1.0, 0.0, 0.0]), 0.0, 1e-12);
        assert_close(sdf.eval([0.0, -2.0, 0.0]), 0.0, 1e-12);
        assert_close(sdf.eval([1.5, 0.0, 0.0]), 0.5, 1e-12);
        assert_close(sdf.eval([0.5, 0.0, 0.0]), -0.5, 1e-12);
        assert_close(sdf.eval([0.0, 1.5, 0.0]), -0.5, 1e-12);
        assert_close(sdf.eval([2.0, 3.0, 4.0]), 3.0_f64.sqrt(), 1e-12);
        assert_close(sdf.eval([2.0, 0.0, 5.0]), 5.0_f64.sqrt(), 1e-12);
    }

    #[test]
    fn cylinder_sdf_exact_values_and_axis_normalization() {
        let sdf = Sdf::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 2.5], 2.0, 0.5).unwrap();
        let Sdf::Cylinder { axis, .. } = sdf.clone() else {
            panic!("cylinder constructor must produce the Cylinder variant")
        };
        assert_close(axis[0], 0.0, 1e-12);
        assert_close(axis[1], 0.0, 1e-12);
        assert_close(axis[2], 1.0, 1e-12);
        assert_close(sdf.eval([0.5, 0.0, 1.0]), 0.0, 1e-12);
        assert_close(sdf.eval([0.8, 0.0, 1.0]), 0.3, 1e-12);
        assert_close(sdf.eval([0.0, 0.0, 2.0]), 0.0, 1e-12);
        assert_close(sdf.eval([0.0, 0.0, 2.4]), 0.4, 1e-12);
        assert_close(sdf.eval([0.0, 0.0, -0.2]), 0.2, 1e-12);
        assert_close(sdf.eval([0.0, 0.0, 1.0]), -0.5, 1e-12);
        assert_close(sdf.eval([0.4, 0.0, 1.0]), -0.1, 1e-12);
        assert_close(sdf.eval([0.0, 0.0, 1.8]), -0.2, 1e-12);
        let rim = (0.3_f64 * 0.3 + 0.3 * 0.3).sqrt();
        assert_close(sdf.eval([0.8, 0.0, 2.3]), rim, 1e-12);
        let direct = Sdf::Cylinder {
            base: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 7.0],
            height: 2.0,
            radius: 0.5,
        };
        assert_close(direct.eval([0.8, 0.0, 2.3]), rim, 1e-12);
    }

    #[test]
    fn csg_signs_at_chosen_points() {
        let a = sphere([0.0, 0.0, 0.0], 1.0);
        let b = sphere([0.8, 0.0, 0.0], 1.0);
        let union = Sdf::Union(Box::new(a.clone()), Box::new(b.clone()));
        let intersection = Sdf::Intersection(Box::new(a.clone()), Box::new(b.clone()));
        let subtraction = Sdf::Subtraction(Box::new(a.clone()), Box::new(b.clone()));
        let inside_both = [0.4, 0.0, 0.0];
        let inside_a_only = [-0.8, 0.0, 0.0];
        let inside_b_only = [1.6, 0.0, 0.0];
        let outside_both = [0.4, 2.0, 0.0];
        assert!(union.eval(inside_both) < 0.0);
        assert!(union.eval(inside_a_only) < 0.0);
        assert!(union.eval(inside_b_only) < 0.0);
        assert!(union.eval(outside_both) > 0.0);
        assert!(intersection.eval(inside_both) < 0.0);
        assert!(intersection.eval(inside_a_only) > 0.0);
        assert!(intersection.eval(inside_b_only) > 0.0);
        assert!(intersection.eval(outside_both) > 0.0);
        assert!(subtraction.eval(inside_a_only) < 0.0);
        assert!(subtraction.eval(inside_both) > 0.0);
        assert!(subtraction.eval(inside_b_only) > 0.0);
        assert!(subtraction.eval(outside_both) > 0.0);
    }

    #[test]
    fn smooth_union_bounds_and_monotonicity_in_k() {
        let a = sphere([0.0, 0.0, 0.0], 1.0);
        let b = sphere([0.8, 0.0, 0.0], 1.0);
        let midpoint = [0.4, 0.0, 0.0];
        let plain_min = a.eval(midpoint).min(b.eval(midpoint));
        assert_close(plain_min, -0.6, 1e-12);
        let mut previous = f64::INFINITY;
        for k in [0.2, 0.4, 0.8] {
            let sdf = Sdf::SmoothUnion(Box::new(a.clone()), Box::new(b.clone()), k);
            let value = sdf.eval(midpoint);
            assert_close(value, -0.6 - k / 4.0, 1e-12);
            assert!(value <= plain_min + 1e-12);
            assert!(value >= plain_min - k / 4.0 - 1e-12);
            assert!(value < previous);
            previous = value;
        }
        let sdf = Sdf::SmoothUnion(Box::new(a.clone()), Box::new(b.clone()), 0.5);
        for point in [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.9, 0.0],
            [2.0, 0.0, 0.0],
        ] {
            let minimum = a.eval(point).min(b.eval(point));
            let value = sdf.eval(point);
            assert!(value <= minimum + 1e-12);
            assert!(value >= minimum - 0.5 / 4.0 - 1e-12);
            assert!(value <= minimum + 0.5 / 4.0 + 1e-12);
        }
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(sphere([0.0, 0.0, 0.0], 0.0).validate().is_err());
        assert!(sphere([0.0, 0.0, 0.0], -1.0).validate().is_err());
        assert!(sphere([f64::NAN, 0.0, 0.0], 1.0).validate().is_err());
        let bad_box = Sdf::Box {
            center: [0.0, 0.0, 0.0],
            half_extents: [1.0, 0.0, 1.0],
        };
        assert!(bad_box.validate().is_err());
        assert!(Sdf::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 1.0).is_err());
        assert!(Sdf::cylinder([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0, 1.0).is_err());
        assert!(Sdf::cylinder([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, -0.5).is_err());
        let bad_smooth = Sdf::SmoothUnion(
            Box::new(sphere([0.0, 0.0, 0.0], 1.0)),
            Box::new(sphere([1.0, 0.0, 0.0], 1.0)),
            0.0,
        );
        assert!(bad_smooth.validate().is_err());
        let good = sphere([0.0, 0.0, 0.0], 0.5);
        assert!(mesh_sdf(&good, [-0.75, -0.75, -0.75], [0.75, 0.75, 0.75], 0).is_err());
        assert!(mesh_sdf(&good, [0.75, -0.75, -0.75], [-0.75, 0.75, 0.75], 8).is_err());
        assert!(
            mesh_sdf(
                &sphere([0.0, 0.0, 0.0], 0.0),
                [-1.0, -1.0, -1.0],
                [1.0, 1.0, 1.0],
                8
            )
            .is_err()
        );
    }

    #[test]
    fn empty_surface_is_ok_and_empty() {
        let sdf = sphere([5.0, 0.0, 0.0], 0.5);
        let mesh = mesh_sdf(&sdf, [-0.75, -0.75, -0.75], [0.75, 0.75, 0.75], 8).unwrap();
        assert!(mesh.nodes.is_empty());
        assert!(mesh.tris.is_empty());
    }

    #[test]
    fn marching_sphere_volume_converges_and_is_positive() {
        let sdf = sphere([0.0, 0.0, 0.0], 0.5);
        let expected = 4.0 / 3.0 * std::f64::consts::PI * 0.5_f64.powi(3);
        let coarse = mesh_sdf(&sdf, [-0.75, -0.75, -0.75], [0.75, 0.75, 0.75], 12).unwrap();
        let fine = mesh_sdf(&sdf, [-0.75, -0.75, -0.75], [0.75, 0.75, 0.75], 24).unwrap();
        assert!(!coarse.tris.is_empty());
        assert!(!fine.tris.is_empty());
        let coarse_volume = coarse.signed_volume();
        let fine_volume = fine.signed_volume();
        println!("sphere r=0.5 res 12 signed volume {coarse_volume} expected {expected}");
        println!("sphere r=0.5 res 24 signed volume {fine_volume} expected {expected}");
        assert!(coarse_volume > 0.0);
        assert!(fine_volume > 0.0);
        let coarse_error = (coarse_volume - expected).abs() / expected;
        let fine_error = (fine_volume - expected).abs() / expected;
        println!("sphere relative errors res12 {coarse_error} res24 {fine_error}");
        assert!(
            coarse_error <= 0.08,
            "coarse relative error {coarse_error} exceeds 8 percent"
        );
        assert!(
            fine_error <= 0.04,
            "fine relative error {fine_error} exceeds 4 percent"
        );
        assert!(fine_error < coarse_error);
    }

    #[test]
    fn hollow_subtraction_volume_matches_difference() {
        let big = sphere([0.0, 0.0, 0.0], 0.6);
        let small = sphere([0.2, 0.0, 0.0], 0.3);
        let sdf = Sdf::Subtraction(Box::new(big), Box::new(small));
        let mesh = mesh_sdf(&sdf, [-0.75, -0.75, -0.75], [0.75, 0.75, 0.75], 20).unwrap();
        assert!(!mesh.tris.is_empty());
        let expected = 4.0 / 3.0 * std::f64::consts::PI * (0.6_f64.powi(3) - 0.3_f64.powi(3));
        let volume = mesh.signed_volume();
        println!("hollow subtraction res 20 signed volume {volume} expected {expected}");
        assert!(volume > 0.0);
        let relative_error = (volume - expected).abs() / expected;
        println!("hollow subtraction relative error {relative_error}");
        assert!(
            relative_error <= 0.10,
            "relative error {relative_error} exceeds 10 percent"
        );
    }
}
