//! Shapes a piece can have, centred on their balance point.

use std::f64::consts::TAU;

use physis_sim::geometry::Mesh;

use crate::vector::{Vector, cross, norm, scale, sub};
use crate::{BlockError, invalid};

/// Flat faces that stand in for each round side of a cylinder or tube in
/// collisions.
const ROUND_FACES: usize = 64;
/// Width in m of the gap that a crack along a wall leaves between two shards.
/// Faces that lie exactly on each other would jam as soon as one of them turns.
pub(crate) const CRACK: f64 = 1e-5;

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
    /// A cylinder with a round hole from end to end, with its axis along z. Its
    /// balance point lies in the hole.
    Tube {
        /// Distance from the axis to the outer side.
        radius: f64,
        /// Distance between the flat ends.
        height: f64,
        /// Distance between the outer and the inner side.
        wall: f64,
    },
    /// The part of a tube between two cracks along it, or a whole tube with one
    /// crack. The tube's axis runs along z, and x points from there through the
    /// middle of the shard, on which the balance point lies. Nothing can be
    /// glued to a shard, but it keeps the glue that it had as part of a tube.
    Shard {
        /// Distance from the tube's axis to the outer side.
        radius: f64,
        /// Distance between the flat ends.
        height: f64,
        /// Distance between the outer and the inner side.
        wall: f64,
        /// Angle around the axis from one crack to the other, at most 2 π.
        arc: f64,
    },
}

/// A flat side of a box, cylinder or tube, named by the shape's own axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Towards +z.
    Top,
    /// Towards -z.
    Bottom,
    /// Towards +x. Cylinders and tubes have no such flat side.
    Right,
    /// Towards -x. Cylinders and tubes have no such flat side.
    Left,
    /// Towards +y. Cylinders and tubes have no such flat side.
    Back,
    /// Towards -y. Cylinders and tubes have no such flat side.
    Front,
}

/// Outline of a flat side around its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Outline {
    /// Half lengths along the two directions of [`Flat`].
    Rectangle([f64; 2]),
    Disc(f64),
    /// Between two circles.
    Ring {
        outer: f64,
        inner: f64,
    },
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

impl Hull {
    /// `mesh` is an upright prism; see [`prism`].
    fn around(mesh: &Mesh) -> Self {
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
        hull
    }
}

/// Corners of the many-sided outline that stands for a circle in collisions.
fn circle(radius: f64) -> Vec<[f64; 2]> {
    let corner = |k: usize| {
        let angle = TAU * k as f64 / ROUND_FACES as f64;
        [radius * angle.cos(), radius * angle.sin()]
    };
    (0..ROUND_FACES).map(corner).collect()
}

/// An upright prism: the outline at the bottom, then the same outline at the top.
fn prism(outline: &[[f64; 2]], half_height: f64) -> Result<Mesh, BlockError> {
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
    Mesh::new(vertices, faces).map_err(BlockError::Solver)
}

/// An upright prism with a hole along it: the outer and the inner outline at the
/// bottom, then both at the top.
fn hollow_prism(
    outer: &[[f64; 2]],
    inner: &[[f64; 2]],
    half_height: f64,
) -> Result<Mesh, BlockError> {
    let count = outer.len();
    let vertices: Vec<Vector> = [-half_height, half_height]
        .into_iter()
        .flat_map(|z| outer.iter().chain(inner).map(move |&[x, y]| [x, y, z]))
        .collect();
    let mut faces = Vec::with_capacity(8 * count);
    let mut quad = |[a, b, c, d]: [usize; 4]| faces.extend([[a, b, c], [a, c, d]]);
    for k in 0..count {
        let next = (k + 1) % count;
        let [low, low_in, high, high_in] = [0, 1, 2, 3].map(|ring| ring * count + k);
        let [low_2, low_in_2, high_2, high_in_2] = [0, 1, 2, 3].map(|ring| ring * count + next);
        quad([low, low_2, high_2, high]);
        quad([low_in_2, low_in, high_in, high_in_2]);
        quad([low, low_in, low_in_2, low_2]);
        quad([high, high_2, high_in_2, high_in]);
    }
    Mesh::new(vertices, faces).map_err(BlockError::Solver)
}

/// Angles at the corners of a shard in collisions, from one crack to the other.
fn bends(radius: f64, wall: f64, arc: f64) -> Vec<f64> {
    let faces = (ROUND_FACES as f64 * arc / TAU).ceil().max(2.0);
    let half = 0.5 * arc - 0.5 * CRACK / (radius - wall);
    (0..=faces as usize)
        .map(|k| half * (2.0 * k as f64 / faces - 1.0))
        .collect()
}

/// An upright prism around a part of a ring: the outer corners at the bottom,
/// the inner ones, then the same at the top.
fn open_prism(
    outer: &[[f64; 2]],
    inner: &[[f64; 2]],
    half_height: f64,
) -> Result<Mesh, BlockError> {
    let count = outer.len();
    let vertices: Vec<Vector> = [-half_height, half_height]
        .into_iter()
        .flat_map(|z| outer.iter().chain(inner).map(move |&[x, y]| [x, y, z]))
        .collect();
    let mut faces = Vec::with_capacity(8 * count);
    let mut quad = |[a, b, c, d]: [usize; 4]| faces.extend([[a, b, c], [a, c, d]]);
    let ring = |k: usize| [0, 1, 2, 3].map(|ring| ring * count + k);
    for k in 0..count - 1 {
        let [low, low_in, high, high_in] = ring(k);
        let [low_2, low_in_2, high_2, high_in_2] = ring(k + 1);
        quad([low, low_2, high_2, high]);
        quad([low_in_2, low_in, high_in, high_in_2]);
        quad([low, low_in, low_in_2, low_2]);
        quad([high, high_2, high_in_2, high_in]);
    }
    let [low, low_in, high, high_in] = ring(0);
    quad([low_in, low, high, high_in]);
    let [low, low_in, high, high_in] = ring(count - 1);
    quad([low, low_in, high_in, high]);
    Mesh::new(vertices, faces).map_err(BlockError::Solver)
}

impl Shape {
    /// Distance from the axis of a tube to the balance point of this shape,
    /// which only a shard does not have on that axis.
    pub(crate) fn aside(&self) -> f64 {
        let Self::Shard {
            radius, wall, arc, ..
        } = *self
        else {
            return 0.0;
        };
        let (inner, half) = (radius - wall, 0.5 * arc);
        // (R³ - r³) / (R² - r²) without the difference of close numbers.
        let mean = (radius * radius + radius * inner + inner * inner) / (radius + inner);
        2.0 / 3.0 * mean * half.sin().max(0.0) / half
    }

    /// Corners of a shard in collisions, on its outer and its inner side.
    fn corners(&self) -> Option<[Vec<[f64; 2]>; 2]> {
        let Self::Shard {
            radius, wall, arc, ..
        } = *self
        else {
            return None;
        };
        let aside = self.aside();
        let angles = bends(radius, wall, arc);
        Some([radius, radius - wall].map(|radius| {
            let corner = |angle: &f64| [radius * angle.cos() - aside, radius * angle.sin()];
            angles.iter().map(corner).collect()
        }))
    }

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
            Self::Tube {
                radius,
                height,
                wall,
            } if axis == 2 => (
                0.5 * height,
                Outline::Ring {
                    outer: radius,
                    inner: radius - wall,
                },
            ),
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

    /// How far the shape reaches from its middle in the direction of this unit
    /// vector.
    pub(crate) fn reach_along(&self, direction: Vector) -> f64 {
        let [x, y, z] = direction.map(f64::abs);
        match *self {
            Self::Sphere { radius } => radius,
            Self::Box { size: [a, b, c] } => 0.5 * (a * x + b * y + c * z),
            Self::Cylinder { radius, height } | Self::Tube { radius, height, .. } => {
                radius * x.hypot(y) + 0.5 * height * z
            }
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => {
                let across = direction[0].hypot(direction[1]);
                let ahead = direction[1].atan2(direction[0]).abs();
                // The nearer end of the arc if it does not reach that way.
                let off = (ahead - 0.5 * arc).max(0.0).cos();
                let far = if off > 0.0 { radius } else { radius - wall };
                far * off * across - self.aside() * direction[0] + 0.5 * height * z
            }
        }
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
            Self::Tube {
                radius,
                height,
                wall,
            } => {
                let from_axis = point[0].hypot(point[1]);
                let out = (from_axis - radius).max(radius - wall - from_axis).max(0.0);
                out.hypot((point[2].abs() - 0.5 * height).max(0.0))
            }
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => {
                let from_axis = [point[0] + self.aside(), point[1].abs()];
                let past = from_axis[1].atan2(from_axis[0]) - 0.5 * arc;
                let away = from_axis[0].hypot(from_axis[1]);
                // Past the arc, its end is nearest, which runs along the radius.
                let (along, aside) = if past > 0.0 {
                    (away * past.cos(), away * past.sin())
                } else {
                    (away, 0.0)
                };
                let out = (along - radius).max(radius - wall - along).max(0.0);
                let up = (point[2].abs() - 0.5 * height).max(0.0);
                out.hypot(aside).hypot(up)
            }
        }
    }

    /// The flat-sided form used for collisions, in convex parts, or `None` for a
    /// sphere. Only a tube and a shard have more than one part.
    pub(crate) fn hulls(&self) -> Result<Option<Vec<Hull>>, BlockError> {
        let (outer, inner, height, faces) = match (*self, self.corners()) {
            (
                Self::Tube {
                    radius,
                    height,
                    wall,
                },
                _,
            ) => (circle(radius), circle(radius - wall), height, ROUND_FACES),
            (Self::Shard { height, .. }, Some([outer, inner])) => {
                let faces = outer.len() - 1;
                (outer, inner, height, faces)
            }
            _ => {
                let mesh = self.collision_mesh()?;
                return Ok(mesh.map(|mesh| vec![Hull::around(&mesh)]));
            }
        };
        let parts = (0..faces).map(|k| {
            let next = (k + 1) % outer.len();
            let part = prism(
                &[inner[k], outer[k], outer[next], inner[next]],
                0.5 * height,
            )?;
            Ok(Hull::around(&part))
        });
        parts.collect::<Result<_, _>>().map(Some)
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
            Self::Tube {
                radius,
                height,
                wall,
            } => vec![
                ("tube radius", radius),
                ("tube height", height),
                ("tube wall", wall),
            ],
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => vec![
                ("shard radius", radius),
                ("shard height", height),
                ("shard wall", wall),
                ("shard arc", arc),
            ],
        };
        for (name, length) in lengths {
            if !length.is_finite() || length <= 0.0 {
                return Err(invalid(format!(
                    "{name} {length} must be finite and positive"
                )));
            }
        }
        match *self {
            Self::Tube { radius, wall, .. } if wall >= radius => Err(invalid(format!(
                "tube wall {wall} must be smaller than its radius {radius}; without a hole it is \
                 a cylinder"
            ))),
            Self::Shard { radius, wall, .. } if wall >= radius => Err(invalid(format!(
                "shard wall {wall} must be smaller than its radius {radius}"
            ))),
            Self::Shard { arc, .. } if arc > TAU => Err(invalid(format!(
                "shard arc {arc} must not be more than a full turn of {TAU}"
            ))),
            // Two gaps would leave nothing of it in collisions.
            Self::Shard {
                radius, wall, arc, ..
            } if arc * (radius - wall) <= 2.0 * CRACK => Err(invalid(format!(
                "shard arc {arc} is too narrow; it must be wider than {} m on its inner side",
                2.0 * CRACK
            ))),
            _ => Ok(()),
        }
    }

    /// Volume in m³.
    #[must_use]
    pub fn volume(&self) -> f64 {
        use std::f64::consts::PI;
        match *self {
            Self::Sphere { radius } => 4.0 / 3.0 * PI * radius.powi(3),
            Self::Box { size: [x, y, z] } => x * y * z,
            Self::Cylinder { radius, height } => PI * radius * radius * height,
            // The circle in the middle of the wall, times the wall.
            Self::Tube {
                radius,
                height,
                wall,
            } => PI * (2.0 * radius - wall) * wall * height,
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => 0.5 * arc * (2.0 * radius - wall) * wall * height,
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
            Self::Tube {
                radius,
                height,
                wall,
            } => 2.0 * PI * (2.0 * radius - wall) * (wall + height),
            // Those of the tube, and both cracks.
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => arc * (2.0 * radius - wall) * (wall + height) + 2.0 * wall * height,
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
            Self::Tube {
                radius,
                height,
                wall,
            } => {
                let squares = radius * radius + (radius - wall).powi(2);
                let across = squares / 4.0 + height * height / 12.0;
                [across, across, squares / 2.0]
            }
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => {
                let quarter = (radius * radius + (radius - wall).powi(2)) / 4.0;
                let uneven = arc.sin() / arc;
                // Mean squares of x and y about the balance point.
                let x = quarter * (1.0 + uneven) - self.aside().powi(2);
                let y = quarter * (1.0 - uneven);
                let z = height * height / 12.0;
                [y + z, x + z, x + y]
            }
        }
    }

    /// Distance from the balance point to the farthest point of the surface.
    #[must_use]
    pub fn reach(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => radius,
            Self::Box { size: [x, y, z] } => 0.5 * x.hypot(y).hypot(z),
            Self::Cylinder { radius, height } | Self::Tube { radius, height, .. } => {
                radius.hypot(0.5 * height)
            }
            Self::Shard {
                radius,
                height,
                wall,
                arc,
            } => {
                let aside = self.aside();
                // An outer corner, or an inner one of a narrow shard with a
                // thick wall.
                let corner = |radius: f64| {
                    let (sin, cos) = (0.5 * arc).sin_cos();
                    (radius * cos - aside).hypot(radius * sin)
                };
                let across = corner(radius)
                    .max(corner(radius - wall))
                    .max(radius - aside);
                across.hypot(0.5 * height)
            }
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
            Self::Tube {
                radius,
                height,
                wall,
            } => {
                let from_axis = point[0].hypot(point[1]);
                from_axis <= radius * slack
                    && from_axis * slack >= radius - wall
                    && point[2].abs() <= 0.5 * height * slack
            }
            Self::Shard { radius, .. } => self.distance(point) <= radius * (slack - 1.0),
        }
    }

    /// Closed surface used for collisions, or `None` for a sphere, which the
    /// contact solver handles exactly.
    pub(crate) fn collision_mesh(&self) -> Result<Option<Mesh>, BlockError> {
        match *self {
            Self::Sphere { .. } => return Ok(None),
            Self::Box { size: [x, y, z] } => {
                let (x, y) = (0.5 * x, 0.5 * y);
                prism(&[[-x, -y], [x, -y], [x, y], [-x, y]], 0.5 * z)
            }
            Self::Cylinder { radius, height } => prism(&circle(radius), 0.5 * height),
            Self::Tube {
                radius,
                height,
                wall,
            } => hollow_prism(&circle(radius), &circle(radius - wall), 0.5 * height),
            Self::Shard { height, .. } => {
                let [outer, inner] = self.corners().unwrap_or_default();
                open_prism(&outer, &inner, 0.5 * height)
            }
        }
        .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physis_sim::contact::Body;

    const SHAPES: [Shape; 6] = [
        Shape::Box {
            size: [0.3, 0.2, 0.1],
        },
        Shape::Cylinder {
            radius: 0.05,
            height: 0.3,
        },
        Shape::Tube {
            radius: 0.05,
            height: 0.3,
            wall: 0.01,
        },
        shard(0.7),
        shard(4.0),
        shard(TAU),
    ];

    const fn shard(arc: f64) -> Shape {
        Shape::Shard {
            radius: 0.05,
            height: 0.3,
            wall: 0.01,
            arc,
        }
    }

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
            // 64 faces leave out 0.16 % of a circle, and the cracks beside a shard
            // even less.
            let tolerance = if matches!(shape, Shape::Box { .. }) {
                1e-12
            } else {
                2e-3
            };
            assert!((volume / shape.volume() - 1.0).abs() < tolerance);
            let body = Body::uniform_mesh(mesh, 1.0).unwrap();
            // The faces of a shard lie a little closer to its axis.
            let off = if matches!(shape, Shape::Shard { .. }) {
                1e-4
            } else {
                1e-15
            };
            assert!(body.position.iter().all(|x| x.abs() < off));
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
                    let shard = matches!(shape, Shape::Shard { .. });
                    let whole = !matches!(shape, Shape::Box { .. });
                    assert!(shard || whole && !matches!(side, Top | Bottom));
                    continue;
                };
                let step = scale(flat.normal, 1e-6);
                // The middle of a ring lies in its hole.
                let away = match flat.outline {
                    Outline::Ring { outer, inner } => 0.5 * (outer + inner),
                    _ => 0.0,
                };
                let on_side = crate::vector::add(flat.middle, scale(flat.along[0], away));
                assert!(shape.contains(sub(on_side, step)));
                assert!((shape.distance(crate::vector::add(on_side, step)) - 1e-6).abs() < 1e-15);
                let normal = cross(flat.along[0], flat.along[1]);
                assert!((crate::vector::dot(normal, flat.normal).abs() - 1.0).abs() < 1e-15);
            }
        }
        assert!(Shape::Sphere { radius: 1.0 }.flat(Top).is_none());
    }

    #[test]
    fn a_hull_has_each_direction_once() {
        for (shape, parts, counts) in [
            (SHAPES[0], 1, (8, 3, 3)),
            (SHAPES[1], 1, (128, 33, 33)),
            (SHAPES[2], 64, (8, 4, 4)),
            (shard(TAU), 64, (8, 4, 4)),
            (shard(0.7), 8, (8, 4, 4)),
        ] {
            let hulls = shape.hulls().unwrap().unwrap();
            assert_eq!(hulls.len(), parts);
            for hull in hulls {
                let found = (hull.corners.len(), hull.normals.len(), hull.edges.len());
                assert_eq!(found, counts);
            }
        }
    }

    /// A tube is a cylinder without the smaller one in its middle.
    #[test]
    fn a_tube_is_the_difference_of_two_cylinders() {
        let (radius, height, wall) = (0.04, 0.09, 0.005);
        let tube = Shape::Tube {
            radius,
            height,
            wall,
        };
        let [whole, core] =
            [radius, radius - wall].map(|radius| Shape::Cylinder { radius, height });
        assert!((tube.volume() / (whole.volume() - core.volume()) - 1.0).abs() < 1e-13);
        for axis in 0..3 {
            let of = |shape: Shape| shape.volume() * shape.inertia_per_mass()[axis];
            assert!((of(tube) / (of(whole) - of(core)) - 1.0).abs() < 1e-13);
        }
        // Both round sides, and what is left of the ends.
        let side = |shape: Shape| 2.0 * shape.volume() / shape.reach_along([1.0, 0.0, 0.0]);
        let ends = 2.0 * tube.volume() / height;
        let area = side(whole) + side(core) + ends;
        assert!((tube.surface_area() / area - 1.0).abs() < 1e-13);
        assert_eq!(tube.reach(), whole.reach());

        assert!(!tube.contains([0.0; 3]) && tube.contains([0.0, 0.037, 0.045]));
        assert!((tube.distance([0.0, 0.03, 0.0]) - 0.005).abs() < 1e-15);
        assert!((tube.distance([0.032, 0.0, 0.049]) - 0.005).abs() < 1e-15);
        assert_eq!(tube.distance([0.0, -0.036, 0.0]), 0.0);
    }

    /// Shards that make up a tube have its volume, its balance point and its
    /// inertia, and their measures agree with points on their surface.
    #[test]
    fn shards_make_up_a_tube() {
        let tube = SHAPES[2];
        for arcs in [vec![TAU], vec![0.5, TAU - 0.5], vec![1.0, 2.0, TAU - 3.0]] {
            let (mut volume, mut moment, mut inertia) = (0.0, [0.0; 2], 0.0);
            let mut from = 0.3;
            for arc in arcs {
                let part = shard(arc);
                part.validate().unwrap();
                let (sin, cos) = (from + 0.5 * arc).sin_cos();
                from += arc;
                let (size, aside) = (part.volume(), part.aside());
                volume += size;
                moment = [
                    moment[0] + size * aside * cos,
                    moment[1] + size * aside * sin,
                ];
                inertia += size * (part.inertia_per_mass()[2] + aside * aside);
            }
            assert!((volume / tube.volume() - 1.0).abs() < 1e-13);
            assert!(moment.iter().all(|m| m.abs() < 1e-16));
            let whole = tube.volume() * tube.inertia_per_mass()[2];
            assert!((inertia / whole - 1.0).abs() < 1e-13);
        }
        for arc in [0.1, 0.7, 2.5, 4.0, TAU] {
            let part = shard(arc);
            let aside = part.aside();
            let mut points = Vec::new();
            for turn in 0..=400 {
                let angle = arc * (f64::from(turn) / 400.0 - 0.5);
                for radius in [0.04, 0.05] {
                    for z in [-0.15, 0.15] {
                        points.push([radius * angle.cos() - aside, radius * angle.sin(), z]);
                    }
                }
            }
            let farthest = points.iter().map(|&p| norm(p)).fold(0.0, f64::max);
            assert!((part.reach() / farthest - 1.0).abs() < 1e-9, "{arc}");
            for (x, y, z) in [
                (1.0, 0.0, 0.0),
                (-1.0, 0.3, 0.2),
                (0.2, -1.0, 0.5),
                (0.0, 0.0, 1.0),
            ] {
                let direction = scale([x, y, z], 1.0 / norm([x, y, z]));
                let along = points.iter().map(|&p| crate::vector::dot(p, direction));
                let farthest = along.fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    (part.reach_along(direction) - farthest).abs() < 1e-5,
                    "{arc}"
                );
            }
            for point in [
                [0.0_f64; 3],
                [0.02, 0.01, 0.0],
                [-0.09, 0.01, 0.2],
                [0.03, -0.06, -0.1],
            ] {
                let nearest = points
                    .iter()
                    .filter(|p| p[2] > 0.0)
                    .map(|p| {
                        // The nearest point on the upright edge there, or on a line
                        // through the wall.
                        let past = (point[2].abs() - 0.15).max(0.0);
                        let (px, py) = (p[0] + aside, p[1]);
                        let size = px.hypot(py);
                        (0..=100)
                            .map(|k| 0.04 + 1e-4 * f64::from(k))
                            .map(|r| {
                                let x = r * px / size - aside - point[0];
                                x.hypot(r * py / size - point[1]).hypot(past)
                            })
                            .fold(f64::INFINITY, f64::min)
                    })
                    .fold(f64::INFINITY, f64::min);
                let got = part.distance(point);
                assert!(
                    (got - nearest).abs() < 1e-4,
                    "{arc} {point:?}: {got} {nearest}"
                );
            }
        }
    }

    #[test]
    fn a_wall_leaves_a_hole() {
        for wall in [0.05, 0.06] {
            let error = Shape::Tube {
                radius: 0.05,
                height: 1.0,
                wall,
            }
            .validate()
            .unwrap_err();
            assert!(error.to_string().contains("without a hole"), "{error}");
        }
    }

    #[test]
    fn impossible_shards_are_refused() {
        for (arc, reason) in [(7.0, "full turn"), (1e-4, "too narrow"), (0.0, "shard arc")] {
            let error = shard(arc).validate().unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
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
