//! Three-dimensional rigid contacts in SI units.
//!
//! A sphere can spin and roll. A cuboid translates with its axes locked to
//! the world, so the constraint on its orientation can exert a torque.
//! Planes and imported triangle surfaces stay fixed. Triangle surfaces are
//! two-sided shells with one nearest contact per sphere and mesh. Split
//! sharp interior corners into separate surfaces when both walls need to
//! act simultaneously. A sphere starting deep inside a closed shell stays
//! inside. Use unambiguous, initially separate placements.
//!
//! Each substep uses ballistic motion and then sequential normal and Coulomb
//! friction impulses. Positional projection removes overlap independently
//! of velocity. Detected impacts are refined by bisection along the ballistic
//! trajectory. Detection is sampled at bounded increments, so very shallow
//! grazing impacts and dense stacks may need shorter user steps.
//!
//! ```
//! use physis_sim::contact::{Body, World};
//! let mut world = World::new([0., 0., -9.81]);
//! world.add(Body::plane([0., 0., 1.], 0.));
//! world.add(Body::sphere([0., 0., 1.], 0.2, 1.));
//! world.step(1.0).unwrap();
//! assert!((world.bodies()[1].position[2] - 0.2).abs() < 1e-9);
//! ```

use crate::geometry::Mesh;
use std::sync::Arc;

mod solver;

type V = [f64; 3];

/// Geometry relative to the body's position, in metres.
#[derive(Debug, Clone)]
pub enum Shape {
    Sphere {
        radius: f64,
    },
    Cuboid {
        half_extents: [f64; 3],
    },
    /// Free side satisfies `dot(normal, x - position) >= offset`.
    /// The normal must be a unit vector.
    Plane {
        normal: [f64; 3],
        offset: f64,
    },
    /// Fixed triangular shell for sphere contacts. The position translates it.
    Mesh(Arc<Mesh>),
}

/// A body and its surface properties, validated at each [World::step].
#[derive(Debug, Clone)]
pub struct Body {
    pub shape: Shape,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// Angular velocity in rad/s. Only moving spheres may spin.
    pub angular_velocity: [f64; 3],
    /// Kilograms. Zero indicates a fixed obstacle.
    pub mass: f64,
    /// Fraction of incident normal speed to restore, from zero to one.
    /// A pair uses the smaller value. Defaults to zero.
    pub restitution: f64,
    /// Nonnegative Coulomb coefficient. A pair uses the geometric mean.
    /// Defaults to 0.5.
    pub friction: f64,
}

impl Body {
    fn new(position: V, mass: f64, shape: Shape) -> Self {
        Self {
            position,
            mass,
            shape,
            velocity: [0.; 3],
            angular_velocity: [0.; 3],
            restitution: 0.,
            friction: 0.5,
        }
    }

    /// Uniform solid sphere with moment of inertia 2mr²/5.
    pub fn sphere(center: V, radius: f64, mass: f64) -> Self {
        Self::new(center, mass, Shape::Sphere { radius })
    }

    /// Axis-aligned box. `half_extents` gives half the side length per axis.
    pub fn cuboid(center: V, half_extents: V, mass: f64) -> Self {
        Self::new(center, mass, Shape::Cuboid { half_extents })
    }

    /// Fixed wall with normal pointing into free space.
    pub fn plane(normal: V, offset: f64) -> Self {
        Self::new([0.; 3], 0., Shape::Plane { normal, offset })
    }

    /// Fixed, two-sided mesh obstacle. Only spheres can interact with it.
    pub fn mesh(mesh: Mesh) -> Self {
        Self::new([0.; 3], 0., Shape::Mesh(Arc::new(mesh)))
    }

    fn inverse_mass(&self) -> f64 {
        if self.mass == 0. {
            0.
        } else {
            self.mass.recip()
        }
    }

    fn check(&self) -> Result<(), String> {
        if !self
            .position
            .iter()
            .chain(&self.velocity)
            .chain(&self.angular_velocity)
            .all(|v| v.is_finite())
            || !self.mass.is_finite()
            || self.mass < 0.
            || !(8. * self.inverse_mass()).is_finite()
            || !(0. ..=1.).contains(&self.restitution)
            || self.friction < 0.
            || !self.friction.is_finite()
        {
            return Err("invalid body state, mass or surface properties".into());
        }
        if self.mass == 0. && (self.velocity != [0.; 3] || self.angular_velocity != [0.; 3]) {
            return Err("fixed bodies must have zero velocity and spin".into());
        }
        if !matches!(self.shape, Shape::Sphere { .. }) && self.angular_velocity != [0.; 3] {
            return Err("only spheres may rotate".into());
        }
        let valid_length = |x: f64| x > 0. && x.is_finite() && x.recip().is_finite();
        match &self.shape {
            Shape::Sphere { radius } if !valid_length(*radius) => {
                Err("invalid sphere radius".into())
            }
            Shape::Cuboid { half_extents } if !half_extents.iter().copied().all(valid_length) => {
                Err("invalid box dimensions".into())
            }
            Shape::Plane { normal, offset }
                if !offset.is_finite() || !(1. - 1e-12..=1. + 1e-12).contains(&norm(*normal)) =>
            {
                Err("plane requires a unit normal and finite offset".into())
            }
            Shape::Plane { .. } | Shape::Mesh(_) if self.mass != 0. => {
                Err("planes and meshes must be fixed".into())
            }
            _ => Ok(()),
        }
    }
}

/// Number of internal steps and touching pairs processed. A pair in
/// persistent contact is counted at the start and at each internal step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Step {
    pub substeps: usize,
    pub contacts: usize,
}

/// A collection of rigid bodies. Insertion order fixes the body indices.
#[derive(Debug, Clone)]
pub struct World {
    pub gravity: [f64; 3],
    bodies: Vec<Body>,
    time: f64,
}

impl World {
    pub fn new(gravity: V) -> Self {
        Self {
            gravity,
            bodies: Vec::new(),
            time: 0.,
        }
    }

    pub fn add(&mut self, body: Body) -> usize {
        let index = self.bodies.len();
        self.bodies.push(body);
        index
    }
    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }
    pub fn body_mut(&mut self, index: usize) -> Option<&mut Body> {
        self.bodies.get_mut(index)
    }
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Advance by `dt` seconds. Returns an error without changing the
    /// world on invalid input, unsupported shape pairs, numerical failure,
    /// or if a step would require more than 65,536 internal steps.
    pub fn step(&mut self, dt: f64) -> Result<Step, String> {
        let time = self.time + dt;
        if !time.is_finite() || time <= self.time || !norm(self.gravity).is_finite() {
            return Err(
                "expected finite gravity and a positive representable time increment".into(),
            );
        }
        let mut size = f64::INFINITY;
        let mut has_mesh = false;
        let mut moving_box = false;
        for (index, b) in self.bodies.iter().enumerate() {
            b.check().map_err(|err| format!("body {index}: {err}"))?;
            match b.shape {
                Shape::Mesh(_) => has_mesh = true,
                Shape::Sphere { radius } if b.mass > 0. => size = size.min(radius),
                Shape::Cuboid { half_extents } if b.mass > 0. => {
                    moving_box = true;
                    size = half_extents.into_iter().fold(size, f64::min);
                }
                _ => {}
            }
        }
        if moving_box && has_mesh {
            return Err("mesh obstacles support moving spheres only".into());
        }
        if size.is_infinite() {
            self.time = time;
            return Ok(Step {
                substeps: 1,
                contacts: 0,
            });
        }

        let mut bodies = self.bodies.clone();
        let mut report = Step {
            contacts: solver::initial_contacts(&mut bodies)?,
            substeps: 0,
        };
        let mut predicted = bodies.clone();
        let mut remaining = dt;
        let g = norm(self.gravity);
        while remaining > 0. {
            let speed = bodies.iter().map(|b| norm(b.velocity)).fold(0., f64::max);
            // Bound travel by size/4 even as gravity accelerates the body.
            // The additional cap resolves gravity-driven bounce timing.
            let limit = speed + g.sqrt() * (size * 0.125).sqrt();
            let mut h = if limit == 0. {
                remaining
            } else {
                remaining.min((size * 0.25) / limit)
            };
            if g > 0. {
                h = h.min(1. / 240.);
            }
            if bodies.len() == 1 {
                h = remaining;
            }
            if remaining - h >= remaining || h <= 0. || report.substeps >= 65536 {
                return Err("contact time step too large, reduce dt".into());
            }
            let (elapsed, contacts) = solver::advance(&bodies, &mut predicted, self.gravity, h)?;
            if remaining - elapsed >= remaining {
                return Err("contact event time too small, reduce dt".into());
            }
            std::mem::swap(&mut bodies, &mut predicted);
            report.contacts += contacts;
            report.substeps += 1;
            remaining -= elapsed;
        }
        self.bodies = bodies;
        self.time = time;
        Ok(report)
    }
}

fn add(x: V, y: V) -> V {
    std::array::from_fn(|i| x[i] + y[i])
}
fn sub(x: V, y: V) -> V {
    std::array::from_fn(|i| x[i] - y[i])
}
fn scale(x: V, s: f64) -> V {
    x.map(|v| v * s)
}
fn dot(x: V, y: V) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}
fn norm(x: V) -> f64 {
    x[0].hypot(x[1]).hypot(x[2])
}
fn cross(x: V, y: V) -> V {
    [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]
}
