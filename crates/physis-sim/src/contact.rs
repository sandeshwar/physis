//! Three-dimensional rigid contacts in SI units.
//!
//! A sphere can spin and roll. A cuboid translates with its axes locked to
//! the world, so the constraint on its orientation can exert a torque.
//! Planes stay fixed. An imported mesh can translate and exchange impulses
//! with spheres, planes, boxes and meshes. Set [Body::mesh_inertia] to let the mesh rotate
//! with an isotropic moment of inertia or [Body::mesh_inertia_tensor] for
//! a general symmetric inertia tensor and torque-free precession. Position the
//! model's centre of mass at that origin before importing it, or use
//! [Body::uniform_mesh] to compute the centre and inertia from a solid.
//!
//! Spheres see a two-sided shell with one nearest contact. Split sharp
//! interior corners into separate surfaces when both walls need to act
//! simultaneously. A sphere starting deep inside a closed shell stays inside.
//! A plane uses the centre of the mesh's lowest support feature. Contacts
//! between meshes or a mesh and a box require non-self-intersecting,
//! closed, consistently wound shells. Initial positions should be separate.
//! Locked convex bodies use precomputed separating axes. Rotating or
//! concave pairs test the actual triangle surfaces and solve simultaneous
//! vertex/face and edge/edge constraints. This costs more for detailed
//! surfaces. Overlap recovery is local for these pairs and cannot reliably
//! untangle already interlocked objects.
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

mod broad;
mod convex;
mod fracture;
mod inertia;
mod link;
mod slider;
mod solver;
mod surface;

pub use inertia::InertiaTensor;
pub use link::DistanceLink;
pub use slider::Slider;
pub use solver::SolverStats;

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
    /// Triangles in body coordinates. The origin is the centre of mass.
    Mesh(Arc<Mesh>),
}

/// A body and its surface properties, validated at each [World::step].
#[derive(Debug, Clone)]
pub struct Body {
    pub shape: Shape,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// Angular velocity in rad/s, in world coordinates.
    pub angular_velocity: [f64; 3],
    /// Mesh rotation as a unit quaternion [w, x, y, z], local to world.
    pub orientation: [f64; 4],
    /// Isotropic moment of inertia in kg m² about a moving mesh's origin.
    /// Omit for locked rotation. Spheres derive inertia from mass and radius.
    pub mesh_inertia: Option<f64>,
    /// Body-frame tensor about the centre of mass, mutually exclusive
    /// with `mesh_inertia`. Requires a moving mesh.
    pub mesh_inertia_tensor: Option<InertiaTensor>,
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
            orientation: [1., 0., 0., 0.],
            mesh_inertia: None,
            mesh_inertia_tensor: None,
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

    /// Fixed, two-sided mesh obstacle.
    pub fn mesh(mesh: Mesh) -> Self {
        Self::new([0.; 3], 0., Shape::Mesh(Arc::new(mesh)))
    }

    /// A translating mesh with its file origin at its centre of mass.
    /// Set `mesh_inertia` or `mesh_inertia_tensor` to enable rotation and off-centre impulses.
    pub fn moving_mesh(mesh: Mesh, mass: f64) -> Self {
        Self::new([0.; 3], mass, Shape::Mesh(Arc::new(mesh)))
    }

    /// Convert a point in mesh coordinates to its world position.
    pub fn world_point(&self, point: [f64; 3]) -> [f64; 3] {
        add(self.position, rotate(self.orientation, point))
    }

    /// Whether mesh rotation is unlocked by either inertia model.
    pub fn mesh_rotation_enabled(&self) -> bool {
        self.mesh_inertia.is_some() || self.mesh_inertia_tensor.is_some()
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
        let is_mesh = matches!(self.shape, Shape::Mesh(_));
        if !self.orientation.iter().all(|q| q.is_finite())
            || (self.orientation.iter().map(|q| q * q).sum::<f64>() - 1.).abs() > 1e-12
            || (!is_mesh && self.orientation != [1., 0., 0., 0.])
        {
            return Err("expected a unit quaternion for a mesh, identity for other shapes".into());
        }
        if let Some(inertia) = self.mesh_inertia
            && (!is_mesh
                || self.mass == 0.
                || !inertia.is_finite()
                || inertia <= 0.
                || !inertia.recip().is_finite())
        {
            return Err("a positive finite mesh inertia requires a moving mesh".into());
        }
        if let Some(tensor) = &self.mesh_inertia_tensor
            && (!is_mesh
                || self.mass == 0.
                || self.mesh_inertia.is_some()
                || !InertiaTensor::rate(self).is_finite()
                || !norm(tensor.momentum(unrotate(self.orientation, self.angular_velocity)))
                    .is_finite())
        {
            return Err("a mesh inertia tensor requires a moving mesh with finite spin and no scalar inertia".into());
        }
        if !matches!(self.shape, Shape::Sphere { .. })
            && !self.mesh_rotation_enabled()
            && self.angular_velocity != [0.; 3]
        {
            return Err("only spheres and meshes with a specified inertia may spin".into());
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
            Shape::Plane { .. } if self.mass != 0. => Err("planes must be fixed".into()),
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
    links: Vec<DistanceLink>,
    sliders: Vec<Slider>,
    cache: solver::Cache,
    stats: SolverStats,
    pair_data: Option<(Arc<convex::Pairs>, f64)>,
    time: f64,
}

impl World {
    pub fn new(gravity: V) -> Self {
        Self {
            gravity,
            bodies: Vec::new(),
            links: Vec::new(),
            sliders: Vec::new(),
            cache: solver::Cache::default(),
            stats: SolverStats::default(),
            pair_data: None,
            time: 0.,
        }
    }

    pub fn add(&mut self, body: Body) -> usize {
        let index = self.bodies.len();
        self.bodies.push(body);
        self.pair_data = None;
        self.cache.clear();
        index
    }
    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }
    pub fn body_mut(&mut self, index: usize) -> Option<&mut Body> {
        let body = self.bodies.get_mut(index)?;
        self.pair_data = None;
        self.cache.clear();
        Some(body)
    }
    /// Work performed by the most recent successful [World::step].
    pub fn solver_stats(&self) -> SolverStats {
        self.stats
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
        let mut moving_mesh = false;
        let mut sphere_size = f64::INFINITY;
        for (index, b) in self.bodies.iter().enumerate() {
            b.check().map_err(|err| format!("body {index}: {err}"))?;
            match b.shape {
                Shape::Mesh(ref mesh) if b.mass > 0. => {
                    moving_mesh = true;
                    let (lo, hi) = mesh.bounds();
                    size = size.min(norm(sub(hi, lo)) * 0.5);
                }
                Shape::Sphere { radius } => {
                    sphere_size = sphere_size.min(radius);
                    if b.mass > 0. {
                        size = size.min(radius);
                    }
                }
                Shape::Cuboid { half_extents } if b.mass > 0. => {
                    size = half_extents.into_iter().fold(size, f64::min);
                }
                _ => {}
            }
        }
        if moving_mesh {
            // A moving triangle must not sweep through even a fixed sphere.
            size = size.min(sphere_size);
        }
        for link in &self.links {
            link.check(&self.bodies)?;
            if !link.broken {
                size = size.min(link.length * 0.25);
            }
        }
        for slider in &self.sliders {
            slider.check(&self.bodies)?;
        }
        // The fixed-orientation SAT slabs and rotating meshes' local geometry
        // are immutable until an explicit body edit or a new insertion.
        let (pairs, pair_feature) = if let Some(data) = &self.pair_data {
            data.clone()
        } else {
            let mut feature = f64::INFINITY;
            (
                Arc::new(convex::Pairs::new(&self.bodies, &mut feature)?),
                feature,
            )
        };
        size = size.min(pair_feature);
        if size.is_infinite() {
            self.stats = SolverStats::default();
            self.cache.clear();
            self.time = time;
            return Ok(Step {
                substeps: 1,
                contacts: 0,
            });
        }

        let mut bodies = self.bodies.clone();
        let mut links = self.links.clone();
        let mut state = solver::State::new(&mut links, &self.sliders, self.cache.clone());
        let mut report = Step {
            contacts: solver::initial_contacts(&mut bodies, &pairs, &mut state)?,
            substeps: 0,
        };
        let mut predicted = bodies.clone();
        let mut remaining = dt;
        let g = norm(self.gravity);
        while remaining > 0. {
            let mut max_spin = 0.0_f64;
            let speed = bodies
                .iter()
                .map(|b| {
                    let mut speed = norm(b.velocity);
                    if let Shape::Mesh(mesh) = &b.shape
                        && b.mesh_rotation_enabled()
                    {
                        let (lo, hi) = mesh.bounds();
                        let radius = norm(std::array::from_fn(|a| lo[a].abs().max(hi[a].abs())));
                        let spin = if b.mesh_inertia_tensor.is_some() {
                            let rate = InertiaTensor::rate(b);
                            max_spin = max_spin.max(rate);
                            rate
                        } else {
                            norm(b.angular_velocity)
                        };
                        speed += radius * spin;
                    }
                    speed
                })
                .fold(0., f64::max);
            // Bound travel by size/4 even as gravity accelerates the body.
            // The additional cap resolves gravity-driven bounce timing.
            let limit = speed + g.sqrt() * (size * 0.125).sqrt();
            let mut h = if limit == 0. {
                remaining
            } else {
                remaining.min((size * 0.25) / limit)
            };
            if g > 0. || state.linked() {
                h = h.min(1. / 240.);
            }
            if bodies.len() == 1 {
                h = remaining;
            }
            if max_spin > 0. {
                h = h.min(0.04 / max_spin);
            }
            if remaining - h >= remaining || h <= 0. || report.substeps >= 65536 {
                return Err("contact time step too large, reduce dt".into());
            }
            let (elapsed, contacts) =
                solver::advance(&bodies, &mut predicted, self.gravity, h, &pairs, &mut state)?;
            if remaining - elapsed >= remaining {
                return Err("contact event time too small, reduce dt".into());
            }
            std::mem::swap(&mut bodies, &mut predicted);
            report.contacts += contacts;
            report.substeps += 1;
            remaining -= elapsed;
        }
        self.pair_data = Some((pairs, pair_feature));
        self.stats = state.stats;
        self.cache = state.cache;
        self.bodies = bodies;
        self.links = links;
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

fn rotate([w, x, y, z]: [f64; 4], p: V) -> V {
    let axis = [x, y, z];
    let v = cross(axis, p);
    add(p, scale(add(scale(v, w), cross(axis, v)), 2.))
}

fn unrotate([w, x, y, z]: [f64; 4], p: V) -> V {
    rotate([w, -x, -y, -z], p)
}

// For isotropic inertia the world angular velocity stays constant in free
// flight. Left-multiply by the exact incremental rotation and renormalize.
fn advance_orientation(body: &Body, h: f64) -> [f64; 4] {
    let omega = norm(body.angular_velocity);
    if body.mesh_inertia.is_none() || omega == 0. {
        return body.orientation;
    }
    let (s, c) = (0.5 * omega * h).sin_cos();
    let r = scale(body.angular_velocity, s / omega);
    let [w, x, y, z] = body.orientation;
    let p = [x, y, z];
    let [x, y, z] = add(add(scale(p, c), scale(r, w)), cross(r, p));
    let q = [c * w - dot(r, p), x, y, z];
    let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / len)
}
