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
//! Rolling resistance and torsional friction are available as per-body or
//! per-pair coefficients and default to zero. Per-pair material overrides can
//! replace the combined friction and restitution of two bodies. Solver
//! diagnostics report convergence, residuals and whether an iteration cap was
//! reached; `World::solver_stats()` exposes them after each successful step.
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
use std::collections::HashMap;
use std::sync::Arc;

mod broad;
mod convex;
mod event;
mod fracture;
mod inertia;
mod link;
mod pin;
mod slider;
mod solver;
mod surface;

/// In less than this, in seconds, what holds rods and pins together on the way is left to
/// the end of a step. To close a gap it would divide by the time, and turn the rounding
/// error of a position into a speed.
const SHORTEST_FLIGHT: f64 = 1e-8;

pub use event::{ContactEvent, ContactPoint, SurfaceLaw};
pub use inertia::InertiaTensor;
pub use link::DistanceLink;
pub use pin::{Pin, PinPush};
pub use slider::Slider;
pub use solver::{RestitutionMode, SolverSettings, SolverStats};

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
    /// Nonnegative rolling-resistance coefficient. Resists relative rotation
    /// tangent to the contact plane; the angular impulse is bounded by this
    /// coefficient times the effective contact radius times the normal
    /// impulse. A pair uses the larger value. Defaults to zero, which
    /// preserves the frictionless rolling behavior.
    pub rolling_friction: f64,
    /// Nonnegative torsional-friction coefficient. Resists relative spin
    /// about the contact normal; the angular impulse is bounded by this
    /// coefficient times the effective contact radius times the normal
    /// impulse. A pair uses the larger value. Defaults to zero.
    pub torsional_friction: f64,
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
            rolling_friction: 0.,
            torsional_friction: 0.,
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
            || self.rolling_friction < 0.
            || !self.rolling_friction.is_finite()
            || self.torsional_friction < 0.
            || !self.torsional_friction.is_finite()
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

/// Per-pair surface overrides. Each `Some` value replaces the coefficient
/// that would otherwise be combined from the two [Body] properties: friction
/// uses the geometric mean, restitution the smaller value, and rolling and
/// torsional friction the larger value. Coefficients must be finite;
/// friction, rolling and torsional values nonnegative, restitution in `0..=1`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairMaterial {
    pub friction: Option<f64>,
    pub restitution: Option<f64>,
    pub rolling_friction: Option<f64>,
    pub torsional_friction: Option<f64>,
}

impl PairMaterial {
    fn check(&self) -> Result<(), String> {
        let nonnegative = |value: Option<f64>| value.is_none_or(|v| v.is_finite() && v >= 0.);
        if !nonnegative(self.friction)
            || !nonnegative(self.rolling_friction)
            || !nonnegative(self.torsional_friction)
            || self
                .restitution
                .is_some_and(|v| !v.is_finite() || !(0. ..=1.).contains(&v))
        {
            return Err(
                "pair material requires finite nonnegative friction, rolling and torsional values and restitution in [0, 1]"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Number of internal steps and touching pairs processed. A pair in
/// persistent contact is counted at the start and at each internal step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Step {
    pub substeps: usize,
    pub contacts: usize,
    /// Number of solver passes in this step that exhausted the position sweep
    /// budget. Nonzero means the position projection was truncated; inspect
    /// [World::solver_stats] for the residual and cap-hit count.
    pub position_cap_hits: usize,
    /// Number of solver passes in this step that exhausted the velocity sweep
    /// budget.
    pub velocity_cap_hits: usize,
}

/// A collection of rigid bodies. Insertion order fixes the body indices.
#[derive(Debug, Clone)]
pub struct World {
    pub gravity: [f64; 3],
    bodies: Vec<Body>,
    links: Vec<DistanceLink>,
    sliders: Vec<Slider>,
    pins: Vec<Pin>,
    pushes: Vec<PinPush>,
    cache: solver::Cache,
    stats: SolverStats,
    pair_data: Option<(Arc<convex::Pairs>, f64)>,
    pair_materials: HashMap<(usize, usize), PairMaterial>,
    settings: SolverSettings,
    restitution_mode: RestitutionMode,
    manifolds: bool,
    locate_impacts: bool,
    most_substeps: usize,
    mesh_corners: bool,
    direct: bool,
    recheck: bool,
    limit_bounce: bool,
    parted: Vec<[usize; 2]>,
    time: f64,
}

impl World {
    pub fn new(gravity: V) -> Self {
        Self {
            gravity,
            bodies: Vec::new(),
            links: Vec::new(),
            sliders: Vec::new(),
            pins: Vec::new(),
            pushes: Vec::new(),
            cache: solver::Cache::default(),
            stats: SolverStats::default(),
            pair_data: None,
            pair_materials: HashMap::new(),
            settings: SolverSettings::default(),
            restitution_mode: RestitutionMode::default(),
            manifolds: false,
            locate_impacts: true,
            most_substeps: 65_536,
            mesh_corners: false,
            direct: false,
            recheck: false,
            limit_bounce: false,
            parted: Vec::new(),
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

    /// Whether primitive cuboid-plane and cuboid-cuboid contacts emit
    /// multi-point manifolds. Off by default so existing single-point
    /// results are preserved. Mesh and box solid pairs always use the
    /// existing multi-point surface manifold solver.
    pub fn contact_manifolds(&self) -> bool {
        self.manifolds
    }

    /// Enable multi-point manifolds for primitive cuboid pairs. Each flat
    /// face contact then contributes up to four contact points. Changing this
    /// flag invalidates cached warm starts.
    pub fn set_contact_manifolds(&mut self, enabled: bool) {
        if self.manifolds != enabled {
            self.manifolds = enabled;
            self.cache.clear();
        }
    }

    /// Whether a turning mesh is held at several corners that touch a plane. Off
    /// by default.
    pub fn mesh_plane_corners(&self) -> bool {
        self.mesh_corners
    }

    /// Hold a turning mesh at up to four corners that touch a plane, spread as
    /// far apart as possible, instead of only at the middle of its lowest
    /// feature. A body that stands on several corners then stays still instead of
    /// rocking between them, which matters when others lie on it. A flat landing
    /// reports one contact per corner. Corners also count when gravity alone
    /// would bring them to the plane within one more internal step.
    pub fn set_mesh_plane_corners(&mut self, enabled: bool) {
        self.mesh_corners = enabled;
    }

    /// Whether contacts that sweeps do not settle are solved all at once. Off by
    /// default.
    pub fn direct_solve(&self) -> bool {
        self.direct
    }

    /// Solve the velocities of a group of contacts all at once when 1,024 sweeps
    /// over one after the other have not settled them. Wedged bodies need
    /// this: sweeps can go around in circles there. The result is kept only if
    /// less is left uncorrected than after the sweeps. It works with
    /// [`World::set_mesh_plane_corners`] and [`RestitutionMode::VelocityTarget`],
    /// for groups of up to 96 contact points without rolling or torsional
    /// friction, in worlds without links, sliders or pins.
    ///
    /// Overlapping bodies are also moved apart all at once when that takes more
    /// than 16 sweeps, as where a light body lies between a heavy one and the
    /// floor. In worlds with pins, a pinned body is instead pushed out where it
    /// overlaps, together with what hangs on it.
    pub fn set_direct_solve(&mut self, enabled: bool) {
        self.direct = enabled;
    }

    /// Whether the solver looks for new overlaps after it took bodies apart. Off
    /// by default.
    pub fn overlap_recheck(&self) -> bool {
        self.recheck
    }

    /// Look for new overlaps after overlapping bodies have been moved apart. The
    /// solver otherwise moves only pairs that touched before, so a heavy body can
    /// push a light one into the floor or a third body, where it is found only in
    /// the next step. This costs one more search for pairs in each internal step.
    ///
    /// Bodies less than 1 nm apart then count as touching, because those that were
    /// just moved apart are left with a gap of rounding errors. A heavy body that
    /// rests on a light one could otherwise miss the push that stops both.
    ///
    /// Worlds with pins also need [`World::set_direct_solve`] for this, since sweeps
    /// alone often cannot undo what it finds there. It has no effect in worlds with
    /// links or sliders.
    pub fn set_overlap_recheck(&mut self, enabled: bool) {
        self.recheck = enabled;
    }

    /// Whether a hit bounces less where it would otherwise create energy. Off by
    /// default.
    pub fn bounce_limit(&self) -> bool {
        self.limit_bounce
    }

    /// Never let a hit create energy. With [`RestitutionMode::VelocityTarget`] each
    /// contact aims for its own bounce speed. Where several contacts act at the same
    /// moment, with friction, these aims can ask for more energy than the hit brought
    /// in. The touching bodies then get the largest part of their bounce that creates
    /// none. All other hits stay the same.
    pub fn set_bounce_limit(&mut self, enabled: bool) {
        self.limit_bounce = enabled;
    }

    /// Pairs that were moved apart in the last step without pushing each other, if
    /// [`World::set_overlap_recheck`] is on. Either it found them only then, or they were
    /// contacts that were opening already. No contact event tells of them.
    pub fn parted_pairs(&self) -> &[[usize; 2]] {
        &self.parted
    }

    /// Whether a step stops at the moment of each new impact. On by default.
    pub fn impact_location(&self) -> bool {
        self.locate_impacts
    }

    /// Turn off the search for the moment of each impact. Bodies then move for
    /// the whole internal step and every contact found at its end is resolved
    /// together, so an impact can be late, and bodies overlap before projection,
    /// by up to one step of travel. Use it with short steps for dense debris,
    /// where locating thousands of small impacts one by one takes most of the
    /// time.
    pub fn set_impact_location(&mut self, enabled: bool) {
        self.locate_impacts = enabled;
    }

    /// Into how many internal steps one step may be divided, 65,536 by default. A
    /// step that needs more fails and leaves the world as it was. A lower limit
    /// finds out sooner that bodies hit each other too often to follow every hit.
    pub fn set_most_substeps(&mut self, count: usize) {
        self.most_substeps = count;
    }

    /// Restitution scheme used by subsequent steps. Defaults to
    /// [RestitutionMode::VelocityTarget], the existing behavior.
    pub fn restitution_mode(&self) -> RestitutionMode {
        self.restitution_mode
    }

    /// Select the restitution scheme for subsequent steps. Switching schemes
    /// invalidates cached warm starts so supports settle consistently.
    pub fn set_restitution_mode(&mut self, mode: RestitutionMode) {
        if self.restitution_mode != mode {
            self.restitution_mode = mode;
            self.cache.clear();
        }
    }

    /// Per-step solver budgets. Defaults to adaptive limits; in particular
    /// the position solve uses at most 128 sweeps for contact-only scenes and
    /// 256 with links, sliders or pins.
    pub fn solver_settings(&self) -> SolverSettings {
        self.settings
    }

    /// Override the adaptive solver iteration budgets. `None` fields keep the
    /// default budgets. A budget of zero is rejected. When a position solve
    /// exhausts its budget, the step still succeeds but reports the truncation
    /// in [SolverStats::position_converged], [SolverStats::position_cap_hits],
    /// [SolverStats::position_residual] and [Step::position_cap_hits].
    pub fn set_solver_settings(&mut self, settings: SolverSettings) -> Result<(), String> {
        settings.check()?;
        self.settings = settings;
        Ok(())
    }

    /// Set per-pair surface overrides for the unordered body pair `(i, j)`.
    /// The pair is validated before changing any state; an existing override
    /// for the same pair is replaced. Warm-start impulses are invalidated.
    pub fn set_pair_material(
        &mut self,
        i: usize,
        j: usize,
        material: PairMaterial,
    ) -> Result<(), String> {
        if i == j || i >= self.bodies.len() || j >= self.bodies.len() {
            return Err("pair material requires two distinct existing body indices".into());
        }
        material.check()?;
        self.pair_materials.insert((i.min(j), i.max(j)), material);
        self.cache.clear();
        Ok(())
    }

    /// Per-pair overrides for `(i, j)`, if any have been set.
    pub fn pair_material(&self, i: usize, j: usize) -> Option<PairMaterial> {
        self.pair_materials.get(&(i.min(j), i.max(j))).copied()
    }

    /// Remove any per-pair override for `(i, j)` and return it.
    pub fn clear_pair_material(&mut self, i: usize, j: usize) -> Option<PairMaterial> {
        let removed = self.pair_materials.remove(&(i.min(j), i.max(j)));
        if removed.is_some() {
            self.cache.clear();
        }
        removed
    }

    /// Advance by `dt` seconds. Returns an error without changing the
    /// world on invalid input, unsupported shape pairs, numerical failure,
    /// or if a step would require more than 65,536 internal steps. A solve
    /// that exhausts an iteration budget still succeeds; check
    /// [Step::position_cap_hits], [Step::velocity_cap_hits] and
    /// [World::solver_stats] for the reported truncation and residual.
    pub fn step(&mut self, dt: f64) -> Result<Step, String> {
        self.step_and_record(dt, None).map(|(step, _)| step)
    }

    /// Advance as [World::step] does, with the surface values of each contact
    /// chosen by `law` when the contact is found, and report what every contact
    /// did. This allows values that depend on where bodies touch or how fast
    /// they meet, and it accounts for the energy lost at each contact.
    ///
    /// `law` replaces the pair materials. A value it leaves out comes from the
    /// two bodies. It must depend only on its argument, because the search for
    /// the moment of an impact also calls it for positions that are not kept.
    ///
    /// ```
    /// use physis_sim::contact::{Body, PairMaterial, World};
    /// let mut world = World::new([0., 0., -9.81]);
    /// world.add(Body::plane([0., 0., 1.], 0.));
    /// world.add(Body::sphere([0., 0., 1.], 0.2, 2.));
    /// // Slow impacts bounce better than fast ones.
    /// let (_, events) = world.step_with(0.5, &|contact| PairMaterial {
    ///     restitution: Some(if contact.closing_speed() > 1. { 0.5 } else { 0.8 }),
    ///     ..PairMaterial::default()
    /// })?;
    /// let speed = events[0].point.closing_speed();
    /// assert!((speed - (2. * 9.81 * 0.8_f64).sqrt()).abs() < 1e-9);
    /// assert!((events[0].energy_lost - 0.5 * 2. * speed * speed * 0.75).abs() < 1e-9);
    /// # Ok::<(), String>(())
    /// ```
    pub fn step_with(
        &mut self,
        dt: f64,
        law: &SurfaceLaw<'_>,
    ) -> Result<(Step, Vec<ContactEvent>), String> {
        self.step_and_record(dt, Some(law))
    }

    fn step_and_record(
        &mut self,
        dt: f64,
        law: Option<&SurfaceLaw<'_>>,
    ) -> Result<(Step, Vec<ContactEvent>), String> {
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
            self.pushes.clear();
            self.parted.clear();
            self.time = time;
            let report = Step {
                substeps: 1,
                contacts: 0,
                position_cap_hits: 0,
                velocity_cap_hits: 0,
            };
            return Ok((report, Vec::new()));
        }

        let mut bodies = self.bodies.clone();
        let mut links = self.links.clone();
        let mut state = solver::State::new(
            &mut links,
            &self.sliders,
            &self.pair_materials,
            self.cache.clone(),
            self.settings,
            self.restitution_mode,
            self.manifolds,
        );
        state.pins = &self.pins;
        state.locate_impacts = self.locate_impacts;
        state.mesh_corners = self.mesh_corners;
        state.direct = self.direct;
        state.recheck = self.recheck;
        state.limit_bounce = self.limit_bounce;
        state.law = law;
        state.time = self.time;
        let mut report = Step {
            contacts: solver::initial_contacts(&mut bodies, &pairs, &mut state)?,
            substeps: 0,
            position_cap_hits: 0,
            velocity_cap_hits: 0,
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
            if remaining - h >= remaining || h <= 0. || report.substeps >= self.most_substeps {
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
            state.time += elapsed;
        }
        let stats = state.stats;
        let cache = std::mem::take(&mut state.cache);
        let events = std::mem::take(&mut state.events);
        let pushes = std::mem::take(&mut state.pushes);
        let parted = std::mem::take(&mut state.parted);
        drop(state);
        self.pair_data = Some((pairs, pair_feature));
        self.stats = stats;
        self.cache = cache;
        self.bodies = bodies;
        self.links = links;
        self.pushes = pushes;
        self.parted = parted;
        self.time = time;
        report.position_cap_hits = stats.position_cap_hits;
        report.velocity_cap_hits = stats.velocity_cap_hits;
        Ok((report, events))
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
