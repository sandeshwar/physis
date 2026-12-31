//! Shapes a piece can have, centred on their balance point.

use physis_sim::geometry::Mesh;

use crate::vector::Vector;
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

impl Shape {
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
            Self::Sphere { radius } => crate::vector::norm(point) <= radius * slack,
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
