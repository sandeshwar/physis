//! Shapes a piece can have, centred on their balance point.

use physis_sim::geometry::Mesh;

use crate::vector::{Vector, cross, norm, scale, sub};
use crate::{BlockError, invalid};

/// Flat faces that stand in for the round side of a cylinder in collisions.
const CYLINDER_FACES: usize = 64;

/// A solid shape in metres. Its balance point is the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A ball.
    Sphere {
        /// Distance from the centre to the surface.
        radius: f64,
    },
    /// A box with its edges along x, y and z.
    Box {
        /// Full edge lengths.
        size: [f64; 3],
    },
    /// A cylinder with its axis along z.
    Cylinder {
        /// Distance from the axis to the round side.
        radius: f64,
        /// Distance between the flat ends.
        height: f64,
    },
}

/// A flat side of a box or cylinder, named by the shape's own axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Towards +z.
    Top,
    /// Towards -z.
    Bottom,
    /// Towards +x. A cylinder has no such flat side.
    Right,
    /// Towards -x. A cylinder has no such flat side.
    Left,
    /// Towards +y. A cylinder has no such flat side.
    Back,
    /// Towards -y. A cylinder has no such flat side.
    Front,
}

/// Outline of a flat side around its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Outline {
    /// Half lengths along the two directions of [`Flat`].
    Rectangle([f64; 2]),
    Disc(f64),
}

/// A flat side in the shape's own coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Flat {
    pub middle: Vector,
    /// Unit vector out of the shape.
    pub normal: Vector,
    /// The shape's other two axes, in the order x, y, z.
    pub along: [Vector; 2],
    pub outline: Outline,
}

/// Corners and directions that decide whether two convex shapes overlap.
#[derive(Clone, Debug)]
pub(crate) struct Hull {
    pub corners: Vec<Vector>,
    pub normals: Vec<Vector>,
    pub edges: Vec<Vector>,
}

impl Shape {
    /// The flat side, or `None` if this shape is round there.
    pub(crate) fn flat(&self, side: Side) -> Option<Flat> {
        let (axis, sign) = match side {
            Side::Top => (2, 1.0),
            Side::Bottom => (2, -1.0),
            Side::Right => (0, 1.0),
            Side::Left => (0, -1.0),
            Side::Back => (1, 1.0),
            Side::Front => (1, -1.0),
        };
        let unit = |axis: usize| {
            let mut vector = [0.0; 3];
            vector[axis] = 1.0;
            vector
        };
        let others = match axis {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        let (half_depth, outline) = match *self {
            Self::Box { size } => (
                0.5 * size[axis],
                Outline::Rectangle(others.map(|other| 0.5 * size[other])),
            ),
            Self::Cylinder { radius, height } if axis == 2 => (0.5 * height, Outline::Disc(radius)),
            _ => return None,
        };
        let normal = scale(unit(axis), sign);
        Some(Flat {
            middle: scale(normal, half_depth),
            normal,
            along: others.map(unit),
            outline,
        })
    }

    /// Distance from a point to the shape, zero inside it.
    pub(crate) fn distance(&self, point: Vector) -> f64 {
        match *self {
            Self::Sphere { radius } => (norm(point) - radius).max(0.0),
            Self::Box { size } => norm(std::array::from_fn(|axis| {
                (point[axis].abs() - 0.5 * size[axis]).max(0.0)
            })),
            Self::Cylinder { radius, height } => {
                let out = (point[0].hypot(point[1]) - radius).max(0.0);
                out.hypot((point[2].abs() - 0.5 * height).max(0.0))
            }
        }
    }

    /// The flat-sided form used for collisions, or `None` for a sphere.
    pub(crate) fn hull(&self) -> Result<Option<Hull>, BlockError> {
        let Some(mesh) = self.collision_mesh()? else {
            return Ok(None);
        };
        let direction = |vector: Vector| scale(vector, 1.0 / norm(vector));
        let mut hull = Hull {
            corners: mesh.vertices().to_vec(),
            normals: Vec::new(),
            edges: Vec::new(),
        };
        let push = |list: &mut Vec<Vector>, vector: Vector| {
            if !list.iter().any(|&known| norm(cross(known, vector)) < 1e-9) {
                list.push(vector);
            }
        };
        for face in mesh.triangles() {
            let [a, b, c] = face.map(|index| mesh.vertices()[index]);
            push(&mut hull.normals, direction(cross(sub(b, a), sub(c, a))));
        }
        // The outline runs around the bottom, and the sides stand upright.
        let around = hull.corners.len() / 2;
        for k in 0..around {
            let edge = sub(hull.corners[(k + 1) % around], hull.corners[k]);
            push(&mut hull.edges, direction(edge));
        }
        push(&mut hull.edges, [0.0, 0.0, 1.0]);
        Ok(Some(hull))
    }

    /// Check that every length is finite and positive.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] naming the length.
    pub fn validate(&self) -> Result<(), BlockError> {
        let lengths = match *self {
            Self::Sphere { radius } => vec![("sphere radius", radius)],
            Self::Box { size } => size.map(|edge| ("box edge", edge)).to_vec(),
            Self::Cylinder { radius, height } => {
                vec![("cylinder radius", radius), ("cylinder height", height)]
            }
        };
        for (name, length) in lengths {
            if !length.is_finite() || length <= 0.0 {
                return Err(invalid(format!(
                    "{name} {length} must be finite and positive"
                )));
            }
        }
        Ok(())
    }

    /// Volume in m³.
    #[must_use]
    pub fn volume(&self) -> f64 {
        use std::f64::consts::PI;
        match *self {
            Self::Sphere { radius } => 4.0 / 3.0 * PI * radius.powi(3),
            Self::Box { size: [x, y, z] } => x * y * z,
            Self::Cylinder { radius, height } => PI * radius * radius * height,
        }
    }

    /// Surface area in m².
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        use std::f64::consts::PI;
        match *self {
            Self::Sphere { radius } => 4.0 * PI * radius * radius,
            Self::Box { size: [x, y, z] } => 2.0 * (x * y + y * z + z * x),
            Self::Cylinder { radius, height } => 2.0 * PI * radius * (radius + height),
        }
    }

    /// Moments of inertia about x, y and z through the balance point, divided
    /// by the mass, in m².
    #[must_use]
    pub fn inertia_per_mass(&self) -> [f64; 3] {
        match *self {
            Self::Sphere { radius } => [0.4 * radius * radius; 3],
            Self::Box { size } => {
                let [x, y, z] = size.map(|edge| edge * edge / 12.0);
                [y + z, x + z, x + y]
            }
            Self::Cylinder { radius, height } => {
                let across = radius * radius / 4.0 + height * height / 12.0;
                [across, across, radius * radius / 2.0]
            }
        }
    }

    /// Distance from the balance point to the farthest point of the surface.
    #[must_use]
    pub fn reach(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => radius,
            Self::Box { size: [x, y, z] } => 0.5 * x.hypot(y).hypot(z),
            Self::Cylinder { radius, height } => radius.hypot(0.5 * height),
        }
    }

    /// Whether a point, in the shape's own coordinates, is in or on it.
    #[must_use]
    pub fn contains(&self, point: [f64; 3]) -> bool {
        let slack = 1.0 + 1e-9;
        match *self {
            Self::Sphere { radius } => norm(point) <= radius * slack,
            Self::Box { size } => (0..3).all(|axis| point[axis].abs() <= 0.5 * size[axis] * slack),
            Self::Cylinder { radius, height } => {
                point[0].hypot(point[1]) <= radius * slack && point[2].abs() <= 0.5 * height * slack
            }
        }
    }

    /// Closed surface used for collisions, or `None` for a sphere, which the
    /// contact solver handles exactly.
    pub(crate) fn collision_mesh(&self) -> Result<Option<Mesh>, BlockError> {
        let (outline, half_height): (Vec<[f64; 2]>, f64) = match *self {
            Self::Sphere { .. } => return Ok(None),
            Self::Box { size: [x, y, z] } => {
                let (x, y) = (0.5 * x, 0.5 * y);
                (vec![[-x, -y], [x, -y], [x, y], [-x, y]], 0.5 * z)
            }
            Self::Cylinder { radius, height } => {
                let corner = |k: usize| {
                    let angle = std::f64::consts::TAU * k as f64 / CYLINDER_FACES as f64;
                    [radius * angle.cos(), radius * angle.sin()]
                };
                ((0..CYLINDER_FACES).map(corner).collect(), 0.5 * height)
            }
        };
        // A prism: the outline at the bottom, then the same outline at the top.
        let count = outline.len();
        let vertices: Vec<Vector> = [-half_height, half_height]
            .into_iter()
            .flat_map(|z| outline.iter().map(move |&[x, y]| [x, y, z]))
            .collect();
        let mut faces = Vec::with_capacity(4 * count - 4);
        for k in 1..count - 1 {
            faces.push([0, k + 1, k]);
            faces.push([count, count + k, count + k + 1]);
        }
        for k in 0..count {
            let next = (k + 1) % count;
            faces.push([k, next, count + next]);
            faces.push([k, count + next, count + k]);
        }
        Mesh::new(vertices, faces)
            .map(Some)
            .map_err(BlockError::Solver)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physis_sim::contact::Body;

    const SHAPES: [Shape; 2] = [
        Shape::Box {
            size: [0.3, 0.2, 0.1],
        },
        Shape::Cylinder {
            radius: 0.05,
            height: 0.3,
        },
    ];

    /// The contact library integrates mass properties over the surface, which
    /// checks the formulas, the winding and the centring at once.
    #[test]
    fn formulas_agree_with_integration_over_the_collision_surface() {
        for shape in SHAPES {
            let mesh = shape.collision_mesh().unwrap().unwrap();
            mesh.validate_solid().unwrap();
            let volume: f64 = mesh
                .triangles()
                .iter()
                .map(|face| {
                    let [a, b, c] = face.map(|i| mesh.vertices()[i]);
                    crate::vector::dot(a, crate::vector::cross(b, c)) / 6.0
                })
                .sum();
            // 64 faces leave out 0.16 % of a circle.
            let tolerance = if matches!(shape, Shape::Box { .. }) {
                1e-12
            } else {
                2e-3
            };
            assert!((volume / shape.volume() - 1.0).abs() < tolerance);
            let body = Body::uniform_mesh(mesh, 1.0).unwrap();
            assert!(body.position.iter().all(|x| x.abs() < 1e-15));
            let tensor = body.mesh_inertia_tensor.unwrap();
            for axis in 0..3 {
                let mut spin = [0.0; 3];
                spin[axis] = 1.0;
                let ratio = tensor.momentum(spin)[axis] / shape.inertia_per_mass()[axis];
                assert!((ratio - 1.0).abs() < 2.0 * tolerance, "{shape:?} {axis}");
            }
        }
    }

    #[test]
    fn a_cube_has_the_expected_measures() {
        let cube = Shape::Box { size: [2.0; 3] };
        assert_eq!(cube.volume(), 8.0);
        assert_eq!(cube.surface_area(), 24.0);
        assert!((cube.reach() - 3.0_f64.sqrt()).abs() < 1e-15);
        assert!(cube.contains([1.0, -1.0, 0.0]) && !cube.contains([1.1, 0.0, 0.0]));
    }

    #[test]
    fn flat_sides_lie_on_the_surface() {
        use Side::{Back, Bottom, Front, Left, Right, Top};
        for shape in SHAPES {
            for side in [Top, Bottom, Right, Left, Back, Front] {
                let Some(flat) = shape.flat(side) else {
                    assert!(
                        matches!(shape, Shape::Cylinder { .. }) && !matches!(side, Top | Bottom)
                    );
                    continue;
                };
                let step = scale(flat.normal, 1e-6);
                assert!(shape.contains(sub(flat.middle, step)));
                assert!(
                    (shape.distance(crate::vector::add(flat.middle, step)) - 1e-6).abs() < 1e-15
                );
                let normal = cross(flat.along[0], flat.along[1]);
                assert!((crate::vector::dot(normal, flat.normal).abs() - 1.0).abs() < 1e-15);
            }
        }
        assert!(Shape::Sphere { radius: 1.0 }.flat(Top).is_none());
    }

    #[test]
    fn a_hull_has_each_direction_once() {
        let hull = SHAPES[0].hull().unwrap().unwrap();
        assert_eq!(
            (hull.corners.len(), hull.normals.len(), hull.edges.len()),
            (8, 3, 3)
        );
        let hull = SHAPES[1].hull().unwrap().unwrap();
        assert_eq!(
            (hull.corners.len(), hull.normals.len(), hull.edges.len()),
            (128, 33, 33)
        );
    }

    #[test]
    fn impossible_lengths_are_named() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = Shape::Cylinder {
                radius: 1.0,
                height: bad,
            }
            .validate()
            .unwrap_err();
            assert!(error.to_string().contains("cylinder height"));
        }
    }
}
