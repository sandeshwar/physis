//! Adaptive three-axis broad phase followed by exact primitive overlap tests and a
//! projected Gauss–Seidel solve for normal and tangential impulses.

use super::{
    Body, ContactEvent, ContactPoint, DistanceLink, PairMaterial, Pin, PinPush, Shape, Slider,
    SurfaceLaw, V, add, advance_orientation,
    convex::{Pair, Pairs},
    cross, dot, norm, pin, rotate, scale, sub, surface, unrotate,
};
use std::collections::HashMap;

mod bounce;
mod direct;

/// Position sweeps before the first attempt to move all bodies apart at once, and
/// between two attempts.
const SWEEPS_BEFORE_DIRECT: usize = 16;
const SWEEPS_BETWEEN_DIRECT: usize = 8;
/// Velocity sweeps before the first attempt to solve all contacts at once. The next
/// ones follow after twice as many each time, and when the budget is used up.
const SWEEPS_BEFORE_SETTLING: usize = 1_024;

/// Pairs that are moved apart by less than this, in metres, are not reported.
const UNNOTICED: f64 = 1e-9;

/// Bodies this close, in metres, touch if the solver looks for new overlaps. What was
/// just moved apart is left with a gap of rounding errors. Without this, a body that
/// rests on another one could miss the push that stops both, fall on while it is lifted
/// back, and so gain energy.
const GRAZE: f64 = 1e-9;

/// Restitution formulation used when resolving impacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestitutionMode {
    /// Drive each contact's relative normal velocity toward `e` times its
    /// closing speed at detection. This is the default and preserves existing
    /// trajectories.
    #[default]
    VelocityTarget,
    /// Solve inelastic compression first, then apply a restitution impulse
    /// `e` times the accumulated compression impulse and re-solve without
    /// allowing contacts to withdraw that impulse. Opt-in; simultaneous
    /// multi-contact impacts can differ from the default scheme.
    Impulse,
}

/// Optional iteration budgets overriding the solver's adaptive limits.
/// `None` keeps the default adaptive budget. Zero budgets are rejected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolverSettings {
    /// Hard upper bound on velocity sweeps per solve. `None` uses the default
    /// adaptive budget, including rotational scaling for mesh contacts.
    pub velocity_sweeps: Option<usize>,
    /// Hard upper bound on position sweeps per solve. `None` uses 128 sweeps
    /// for contact-only scenes and 256 with links, sliders or pins.
    pub position_sweeps: Option<usize>,
}

impl SolverSettings {
    pub(super) fn check(&self) -> Result<(), String> {
        if self.velocity_sweeps == Some(0) || self.position_sweeps == Some(0) {
            return Err("solver sweep budgets must be positive".into());
        }
        Ok(())
    }
}

/// Work counters for the most recent step, including the initial contact
/// pass and trial passes which were shortened to land on an impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverStats {
    /// Pairs whose intervals intersected on the sweep axis.
    pub sweep_pairs: usize,
    /// Unfixed pairs surviving the remaining two axes and tested exactly.
    pub candidate_pairs: usize,
    /// Cached support impulses reused to seed the velocity solver.
    pub warm_starts: usize,
    /// Total projected Gauss–Seidel sweeps on velocities.
    pub velocity_sweeps: usize,
    /// Total overlap and joint projection sweeps on positions.
    pub position_sweeps: usize,
    /// Contact constraints solved, including every point of a manifold.
    pub contact_points: usize,
    /// Whether every velocity solve finished within its sweep budget.
    pub velocity_converged: bool,
    /// Whether every position solve finished within its sweep budget.
    pub position_converged: bool,
    /// Number of velocity solves that exhausted their sweep budget.
    pub velocity_cap_hits: usize,
    /// Number of position solves that exhausted their sweep budget.
    pub position_cap_hits: usize,
    /// Largest remaining linear contact correction in the final velocity
    /// sweep (m/s). The solver stops when every contact correction is at most
    /// `1e-12`; a larger value after a full budget signals truncation.
    pub velocity_residual: f64,
    /// Largest remaining angular contact correction in the final velocity
    /// sweep (rad/s), from torsional and rolling friction.
    pub angular_residual: f64,
    /// Largest remaining contact position correction in the final position
    /// sweep (m). The solver stops when every correction is at most `1e-12`.
    pub position_residual: f64,
    /// Largest contact overlap depth observed during the final position sweep
    /// (m).
    pub max_penetration: f64,
}

impl Default for SolverStats {
    fn default() -> Self {
        Self {
            sweep_pairs: 0,
            candidate_pairs: 0,
            warm_starts: 0,
            velocity_sweeps: 0,
            position_sweeps: 0,
            contact_points: 0,
            velocity_converged: true,
            position_converged: true,
            velocity_cap_hits: 0,
            position_cap_hits: 0,
            velocity_residual: 0.,
            angular_residual: 0.,
            position_residual: 0.,
            max_penetration: 0.,
        }
    }
}

impl Eq for SolverStats {}

impl SolverStats {
    /// True when any solve pass in the step exhausted its sweep budget.
    pub fn truncated(&self) -> bool {
        self.position_cap_hits > 0 || self.velocity_cap_hits > 0
    }

    /// Human-readable descriptions of exhausted solve budgets. Empty when
    /// every velocity and position pass converged.
    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.position_cap_hits > 0 {
            warnings.push(format!(
                "position solver hit its sweep cap {} time(s); residual {:.3e} m, max penetration {:.3e} m",
                self.position_cap_hits, self.position_residual, self.max_penetration
            ));
        }
        if self.velocity_cap_hits > 0 {
            warnings.push(format!(
                "velocity solver hit its sweep cap {} time(s); residual {:.3e} m/s, angular {:.3e} rad/s",
                self.velocity_cap_hits, self.velocity_residual, self.angular_residual
            ));
        }
        warnings
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Support {
    normal: V,
    impulse: f64,
    tangent: V,
    rolling: V,
    torsion: f64,
    duration: f64,
}

pub(super) type Cache = std::collections::HashMap<(usize, usize), Support>;

pub(super) struct State<'a> {
    links: &'a mut [DistanceLink],
    sliders: &'a [Slider],
    pub pins: &'a [Pin],
    /// Impulse of each pin on the way to the predicted positions.
    flown: Vec<V>,
    /// What the pins did in the accepted internal steps.
    pub pushes: Vec<PinPush>,
    materials: &'a HashMap<(usize, usize), PairMaterial>,
    stops: Vec<f64>,
    bounds: Vec<super::broad::Bounds>,
    pub cache: Cache,
    pub stats: SolverStats,
    pub locate_impacts: bool,
    pub mesh_corners: bool,
    pub direct: bool,
    pub recheck: bool,
    pub limit_bounce: bool,
    /// Pairs taken apart without having pushed each other.
    pub parted: Vec<[usize; 2]>,
    /// Surface values chosen for each contact, and what the contacts did.
    pub law: Option<&'a SurfaceLaw<'a>>,
    pub events: Vec<ContactEvent>,
    /// Simulated time at the start of the current internal step.
    pub time: f64,
    settings: SolverSettings,
    restitution_mode: RestitutionMode,
    manifolds: bool,
}

impl<'a> State<'a> {
    pub fn new(
        links: &'a mut [DistanceLink],
        sliders: &'a [Slider],
        materials: &'a HashMap<(usize, usize), PairMaterial>,
        cache: Cache,
        settings: SolverSettings,
        restitution_mode: RestitutionMode,
        manifolds: bool,
    ) -> Self {
        Self {
            links,
            sliders,
            pins: &[],
            flown: Vec::new(),
            pushes: Vec::new(),
            materials,
            stops: vec![0.; sliders.len()],
            bounds: Vec::new(),
            cache,
            stats: SolverStats::default(),
            locate_impacts: true,
            mesh_corners: false,
            direct: false,
            recheck: false,
            limit_bounce: false,
            parted: Vec::new(),
            law: None,
            events: Vec::new(),
            time: 0.,
            settings,
            restitution_mode,
            manifolds,
        }
    }
    pub fn linked(&self) -> bool {
        !self.sliders.is_empty() || !self.pins.is_empty() || self.links.iter().any(|l| !l.broken)
    }
    fn material(&self, i: usize, j: usize, a: &Body, b: &Body) -> Material {
        let overrides = self.materials.get(&(i.min(j), i.max(j)));
        Material::for_pair(a, b, overrides)
    }
}

#[derive(Clone, Copy)]
struct Material {
    friction: f64,
    restitution: f64,
    rolling: f64,
    torsional: f64,
}

impl Material {
    // Keep the default geometric-mean arithmetic identical to earlier
    // releases so existing scenes produce bit-for-bit unchanged trajectories.
    fn for_pair(a: &Body, b: &Body, overrides: Option<&PairMaterial>) -> Self {
        let mut material = Self {
            friction: a.friction.sqrt() * b.friction.sqrt(),
            restitution: a.restitution.min(b.restitution),
            // New coefficients default to zero on every body. Using the
            // larger value lets a single configured body resist motion
            // against a default plane or partner without requiring both
            // sides to opt in.
            rolling: a.rolling_friction.max(b.rolling_friction),
            torsional: a.torsional_friction.max(b.torsional_friction),
        };
        if let Some(values) = overrides {
            if let Some(value) = values.friction {
                material.friction = value;
            }
            if let Some(value) = values.restitution {
                material.restitution = value;
            }
            if let Some(value) = values.rolling_friction {
                material.rolling = value;
            }
            if let Some(value) = values.torsional_friction {
                material.torsional = value;
            }
        }
        material
    }
}

#[derive(Clone, Copy)]
struct Overlap {
    /// Unit vector pointing from body B toward A.
    normal: V,
    depth: f64,
}

fn nearest_face(delta: V, half: V) -> Overlap {
    let depths: V = std::array::from_fn(|i| half[i] - delta[i].abs());
    let mut axis = 0;
    for i in 1..3 {
        if depths[i] < depths[axis] {
            axis = i;
        }
    }
    let mut normal = [0.; 3];
    normal[axis] = delta[axis].signum();
    Overlap {
        normal,
        depth: depths[axis],
    }
}

fn radial(delta: V, radius: f64, fallback: V) -> Overlap {
    let distance = norm(delta);
    let normal = if distance > 0. {
        delta.map(|v| v / distance)
    } else {
        fallback
    };
    Overlap {
        normal,
        depth: radius - distance,
    }
}

// The contact arm to the centre of the lowest supporting feature. Weight
// vertices equally and include each referenced vertex only once.
fn lowest(mesh: &crate::geometry::Mesh, body: &Body, n: V) -> V {
    let axis = unrotate(body.orientation, n);
    let points = mesh.vertices();
    // Triangles share their vertices, so work out each height only once.
    let mut heights: Vec<f64> = points.iter().map(|&point| dot(point, axis)).collect();
    let corners = || mesh.triangles().iter().flatten().copied();
    let minimum = corners().map(|i| heights[i]).fold(f64::INFINITY, f64::min);
    let (lo, hi) = mesh.bounds();
    let tolerance = 64. * f64::EPSILON * norm(sub(hi, lo));
    let mut sum = [0.; 3];
    let mut count = 0.;
    for i in corners() {
        if heights[i] - minimum <= tolerance {
            heights[i] = f64::INFINITY;
            count += 1.;
            sum = add(sum, points[i]);
        }
    }
    rotate(body.orientation, scale(sum, 1. / count))
}

fn overlap(a: &Body, b: &Body, pair: Option<&Pair>) -> Result<Overlap, String> {
    detect(a, b, pair, 0., &mut Vec::new())
}

// Where the bodies overlap most, in world coordinates, if at least one is a mesh.
fn touching(a: &Body, b: &Body, found: &Overlap, points: &[surface::Point]) -> Option<V> {
    let corner = |body: &Body, towards: V| match &body.shape {
        Shape::Mesh(mesh) => Some(add(body.position, lowest(mesh, body, towards))),
        _ => None,
    };
    match (&a.shape, &b.shape) {
        (_, Shape::Plane { .. }) => corner(a, found.normal),
        (Shape::Plane { .. }, _) => corner(b, scale(found.normal, -1.)),
        (Shape::Sphere { radius }, _) => Some(sub(a.position, scale(found.normal, *radius))),
        (_, Shape::Sphere { radius }) => Some(add(b.position, scale(found.normal, *radius))),
        _ => points
            .iter()
            .max_by(|p, q| p.depth.total_cmp(&q.depth))
            .map(|p| p.position),
    }
}

// Takes an overlap with a pinned body apart at the place where they touch. A shift alone
// would tear the body from its pins, which then turn it back into the other one, and so on.
// Returns whether it did.
fn part_pinned(
    bodies: &mut [Body],
    pins: &pin::System<'_>,
    [i, j]: [usize; 2],
    found: &Overlap,
    points: &[surface::Point],
) -> bool {
    found.depth > 0.
        && (pins.holds(i) || pins.holds(j))
        && touching(&bodies[i], &bodies[j], found, points)
            .is_some_and(|at| pins.part(bodies, [i, j], at, found.normal, found.depth))
}

fn detect(
    a: &Body,
    b: &Body,
    pair: Option<&Pair>,
    graze: f64,
    points: &mut Vec<surface::Point>,
) -> Result<Overlap, String> {
    use Shape::*;
    let delta = sub(a.position, b.position);
    let hit = match (&a.shape, &b.shape) {
        (Sphere { radius: ra }, Sphere { radius: rb }) => radial(delta, ra + rb, [1., 0., 0.]),
        (Cuboid { half_extents: ha }, Cuboid { half_extents: hb }) => {
            nearest_face(delta, add(*ha, *hb))
        }
        (Sphere { radius }, Cuboid { half_extents: h }) => {
            let face = nearest_face(delta, *h);
            if face.depth >= 0. {
                // Centre inside the box. Escape via the nearest face.
                Overlap {
                    depth: radius + face.depth,
                    ..face
                }
            } else {
                let q = std::array::from_fn(|i| delta[i].clamp(-h[i], h[i]));
                radial(sub(delta, q), *radius, face.normal)
            }
        }
        (Sphere { radius }, Mesh(mesh)) => {
            let nearest = mesh
                .closest_point(unrotate(b.orientation, delta))
                .ok_or("mesh contact query failed")?;
            let n = rotate(b.orientation, nearest.normal);
            let point = rotate(b.orientation, nearest.point);
            let relative = sub(
                a.velocity,
                add(b.velocity, cross(b.angular_velocity, point)),
            );
            let fallback = if dot(relative, n) > 0. {
                scale(n, -1.)
            } else {
                n
            };
            radial(sub(delta, point), *radius, fallback)
        }
        (_, Plane { normal: n, offset }) => {
            let extent = match a.shape {
                Sphere { radius } => radius,
                Cuboid { half_extents } => dot(n.map(f64::abs), half_extents),
                Mesh(ref mesh) => -dot(*n, lowest(mesh, a, *n)),
                _ => return Err("invalid wall contact".into()),
            };
            Overlap {
                normal: *n,
                depth: (offset - dot(*n, delta)) + extent,
            }
        }
        (Cuboid { .. }, Sphere { .. }) | (Mesh(_), Sphere { .. }) | (Plane { .. }, _) => {
            let opposite = overlap(b, a, None)?;
            Overlap {
                normal: scale(opposite.normal, -1.),
                depth: opposite.depth,
            }
        }
        _ => {
            let pair = pair.ok_or("unsupported contact pair")?;
            if pair.solids.is_some() {
                points.clear();
                let ((a0, a1), (b0, b1)) = (bounds_x(a)?, bounds_x(b)?);
                if a1 + graze >= b0 && b1 + graze >= a0 {
                    *points = pair.contacts(a, b, 0., graze)?;
                }
                match points.iter().max_by(|a, b| a.depth.total_cmp(&b.depth)) {
                    Some(p) => Overlap {
                        normal: p.normal,
                        depth: p.depth,
                    },
                    None => Overlap {
                        normal: [0.; 3],
                        depth: -1.,
                    },
                }
            } else {
                let (normal, depth) = pair.overlap(delta);
                Overlap { normal, depth }
            }
        }
    };
    if !hit.depth.is_finite() || !norm(hit.normal).is_finite() {
        return Err("non-finite contact geometry".into());
    }
    Ok(hit)
}

// Contact arm in world coordinates, and isotropic inverse moment of inertia.
// For locked rotation both are zero. The same contact point acts on the
// two bodies at impact, so opposing impulses conserve angular momentum.
#[derive(Clone, Copy)]
struct Lever {
    arm: V,
    // Exact for isotropic inertia. For a tensor, an upper bound used
    // only in the friction iteration and the convergence budget.
    inverse: f64,
    tensor: Option<super::inertia::Symmetric>,
}
impl Lever {
    fn new(body: &Body, other: &Body, normal: V, position: Option<V>) -> Self {
        if body.mass > 0. {
            if let Shape::Sphere { radius } = body.shape {
                return Self {
                    arm: scale(normal, -radius),
                    inverse: 2.5 * body.inverse_mass() / radius / radius,
                    tensor: None,
                };
            }
            if let Shape::Mesh(mesh) = &body.shape
                && body.mesh_rotation_enabled()
            {
                let arm = match other.shape {
                    Shape::Sphere { radius } => {
                        add(sub(other.position, body.position), scale(normal, radius))
                    }
                    Shape::Plane { .. } => position
                        .map_or_else(|| lowest(mesh, body, normal), |p| sub(p, body.position)),
                    _ => sub(position.unwrap_or_default(), body.position),
                };
                if let Some(tensor) = &body.mesh_inertia_tensor {
                    return Self {
                        arm,
                        inverse: tensor.inverse_bound(body.orientation, arm),
                        tensor: Some(tensor.world_inverse(body.orientation)),
                    };
                }
                return Self {
                    arm,
                    inverse: body.mesh_inertia.expect("rotation enabled").recip(),
                    tensor: None,
                };
            }
        }
        Self {
            arm: [0.; 3],
            inverse: 0.,
            tensor: None,
        }
    }

    fn velocity(self, b: &Body) -> V {
        add(b.velocity, cross(b.angular_velocity, self.arm))
    }

    fn inverse_along(self, n: V) -> f64 {
        let rotation = cross(self.arm, n);
        if let Some(tensor) = self.tensor {
            dot(rotation, tensor.apply(rotation))
        } else {
            self.inverse * dot(rotation, rotation)
        }
    }

    // Effective inverse inertia about a unit axis for angular impulses.
    fn angular_inverse_along(self, axis: V) -> f64 {
        if self.inverse == 0. {
            return 0.;
        }
        match self.tensor {
            Some(tensor) => dot(axis, tensor.apply(axis)),
            None => self.inverse * dot(axis, axis),
        }
    }

    fn impulse(self, b: &mut Body, j: V) {
        if b.mass > 0. {
            b.velocity = add(b.velocity, scale(j, b.inverse_mass()));
            if self.inverse > 0. {
                b.angular_velocity = add(b.angular_velocity, self.spin(cross(self.arm, j)));
            }
        }
    }

    fn angular_impulse(self, b: &mut Body, tau: V) {
        if b.mass == 0. || self.inverse == 0. {
            return;
        }
        b.angular_velocity = add(b.angular_velocity, self.spin(tau));
    }

    // Angular velocity that an angular impulse gives the body.
    fn spin(self, tau: V) -> V {
        match self.tensor {
            Some(tensor) => tensor.apply(tau),
            None => scale(tau, self.inverse),
        }
    }
}

struct Contact<'p> {
    i: usize,
    j: usize,
    leader: bool,
    support: bool,
    position_impulse: f64,
    normal: V,
    target: f64,
    // Restitution coefficient applied by the opt-in impulse scheme after the
    // compression solve; zero for contacts that do not restore velocity.
    restitution: f64,
    // Set once the impulse scheme has added its restitution kick so the
    // normal solve may only add impulse, never withdraw the kick.
    restitution_locked: bool,
    friction: f64,
    rolling_friction: f64,
    torsional_friction: f64,
    radius: f64,
    first: Lever,
    second: Lever,
    pair: Option<&'p Pair>,
    normal_impulse: f64,
    tangent_impulse: V,
    rolling_impulse: V,
    torsion_impulse: f64,
    // Set to solve friction in one go; see Contact::exact_friction.
    grip: Option<Grip>,
    // Only set when the caller chooses the surface values.
    point: Option<ContactPoint>,
}

// Two directions across the normal and each other.
fn tangents(n: V) -> (V, V) {
    let least = (0..3).fold(0, |k, i| if n[i].abs() < n[k].abs() { i } else { k });
    let mut axis = [0.; 3];
    axis[least] = 1.;
    let u = cross(n, axis);
    let u = scale(u, 1. / norm(u));
    (u, cross(n, u))
}

// How the sliding at a contact responds to impulses in two directions: the entries
// xx, xy and yy of a positive definite matrix, and the same after a turn to the two
// directions that do not influence each other.
#[derive(Clone, Copy)]
struct Grip {
    response: [f64; 3],
    apart: [f64; 2],
    sin: f64,
    cos: f64,
}

impl Grip {
    fn new(response: [f64; 3]) -> Self {
        let [a, b, d] = response;
        let (sin, cos) = (0.5 * (2. * b).atan2(a - d)).sin_cos();
        let mean = 0.5 * (a + d);
        let half = (0.5 * (a - d)).hypot(b);
        Self {
            response,
            apart: [mean + half, mean - half],
            sin,
            cos,
        }
    }

    // For contacts with these levers, along the two tangents to the normal.
    fn of(normal: V, levers: [&Lever; 2], inv: f64) -> Self {
        let (u, v) = tangents(normal);
        // Velocity along one direction caused by a unit impulse along another.
        let entry = |a: V, b: V| {
            let turning: f64 = levers
                .into_iter()
                .map(|lever| {
                    let (x, y) = (cross(lever.arm, a), cross(lever.arm, b));
                    match lever.tensor {
                        Some(tensor) => dot(x, tensor.apply(y)),
                        None => lever.inverse * dot(x, y),
                    }
                })
                .sum();
            inv * dot(a, b) + turning
        };
        Self::new([entry(u, u), entry(u, v), entry(v, v)])
    }

    // Friction impulse for a sliding velocity `free + response * impulse`. It
    // stops the sliding, or has the size `limit` and points against what is left.
    fn friction(&self, free: [f64; 2], limit: f64) -> [f64; 2] {
        if limit <= 0. {
            return [0.; 2];
        }
        let (response, sin, cos) = (self.apart, self.sin, self.cos);
        let free = [cos * free[0] + sin * free[1], cos * free[1] - sin * free[0]];
        // The impulse is -free / (response + extra). Zero `extra` stops the
        // sliding; otherwise it is the ratio of sliding to impulse.
        let size =
            |extra: f64| (free[0] / (response[0] + extra)).hypot(free[1] / (response[1] + extra));
        let mut extra = 0.;
        if size(0.) > limit {
            // Newton on 1/size, which is concave and nearly straight.
            for _ in 0..64 {
                let now = size(extra);
                let slope: f64 = (0..2)
                    .map(|k| free[k].powi(2) / (response[k] + extra).powi(3))
                    .sum();
                let next = extra + (now / limit - 1.) * now * now / slope;
                if next.is_nan() || next <= extra * (1. + 1e-15) {
                    break;
                }
                extra = next;
            }
        }
        let [x, y] = [0, 1].map(|k| -free[k] / (response[k] + extra));
        // Rounding must not carry the impulse past the limit.
        let excess = (x.hypot(y) / limit).max(1.);
        [(cos * x - sin * y) / excess, (sin * x + cos * y) / excess]
    }
}

impl Contact<'_> {
    // Work done against the contact: each impulse times the mean of the
    // relative velocities before and after it. Summed over all contacts and
    // joints this is exactly the kinetic energy that the solve removed.
    fn event(&self, bodies: &[Body], time: f64) -> Option<ContactEvent> {
        let point = self.point?;
        let (a, b) = (&bodies[self.i], &bodies[self.j]);
        let after = sub(self.first.velocity(a), self.second.velocity(b));
        let impulse = add(
            scale(self.normal, self.normal_impulse),
            self.tangent_impulse,
        );
        let turning = add(
            self.rolling_impulse,
            scale(self.normal, self.torsion_impulse),
        );
        let spin = sub(a.angular_velocity, b.angular_velocity);
        let twice = dot(impulse, add(point.velocity, after)) + dot(turning, add(point.spin, spin));
        Some(ContactEvent {
            point,
            time,
            impulse,
            velocity_after: after,
            energy_lost: -0.5 * twice,
        })
    }

    // Warm-start only persistent, single-feature primitive contacts.
    // Reproject tangential impulses onto the current Coulomb disk and scale
    // by substep duration, as gravity delivers an impulse proportional to h.
    fn warm_start(&mut self, old: Support, h: f64, bodies: &mut [Body]) -> bool {
        let ratio = h / old.duration;
        if !(0.5..=2.).contains(&ratio) || dot(old.normal, self.normal) < 1. - 1e-8 {
            return false;
        }
        let [a, b] = bodies
            .get_disjoint_mut([self.i, self.j])
            .expect("distinct contacts");
        let normal = old.impulse * ratio;
        let mut tangent = scale(
            sub(
                old.tangent,
                scale(self.normal, dot(old.tangent, self.normal)),
            ),
            ratio,
        );
        let limit = self.friction * normal;
        let mag = norm(tangent);
        if !normal.is_finite() || !mag.is_finite() || !limit.is_finite() {
            return false;
        }
        if mag > limit {
            tangent = scale(tangent, limit / mag);
        }
        let mut rolling = [0.; 3];
        let mut torsion = 0.;
        if self.rolling_friction > 0. {
            let mut value = scale(
                sub(
                    old.rolling,
                    scale(self.normal, dot(old.rolling, self.normal)),
                ),
                ratio,
            );
            let magnitude = norm(value);
            let rolling_limit = self.rolling_friction * self.radius * normal;
            if !magnitude.is_finite() || !rolling_limit.is_finite() {
                return false;
            }
            if magnitude > rolling_limit {
                value = scale(value, rolling_limit / magnitude);
            }
            rolling = value;
        }
        if self.torsional_friction > 0. {
            let value = old.torsion * ratio;
            let torsion_limit = self.torsional_friction * self.radius * normal;
            if !value.is_finite() || !torsion_limit.is_finite() {
                return false;
            }
            torsion = value.clamp(-torsion_limit, torsion_limit);
        }
        self.normal_impulse = normal;
        self.tangent_impulse = tangent;
        self.rolling_impulse = rolling;
        self.torsion_impulse = torsion;
        let j = add(scale(self.normal, normal), tangent);
        self.first.impulse(a, j);
        self.second.impulse(b, scale(j, -1.));
        if rolling != [0.; 3] {
            self.first.angular_impulse(a, rolling);
            self.second.angular_impulse(b, scale(rolling, -1.));
        }
        if torsion != 0. {
            let tau = scale(self.normal, torsion);
            self.first.angular_impulse(a, tau);
            self.second.angular_impulse(b, scale(tau, -1.));
        }
        true
    }

    // Friction impulse that is exact for this contact alone: either it stops
    // the sliding, or it has the size `limit` and points against the sliding
    // that is left. The bound used otherwise holds for the lightest direction,
    // so for a thin body, which is much heavier along its length than across
    // it, it needs thousands of sweeps.
    fn exact_friction(&self, grip: &Grip, sliding: V, limit: f64) -> Option<V> {
        let (u, v) = tangents(self.normal);
        let response = grip.response;
        let along = |vector: V| [dot(vector, u), dot(vector, v)];
        let [x, y] = along(self.tangent_impulse);
        let [p, q] = along(sliding);
        // Sliding that would be left without any friction here.
        let free = [
            p - response[0] * x - response[1] * y,
            q - response[1] * x - response[2] * y,
        ];
        let [x, y] = grip.friction(free, limit);
        let impulse = add(scale(u, x), scale(v, y));
        impulse
            .iter()
            .all(|part| part.is_finite())
            .then_some(impulse)
    }

    // Returns the remaining linear (m/s) and angular (rad/s) corrections made
    // in this sweep so the caller can test convergence and report residuals.
    fn solve(&mut self, a: &mut Body, b: &mut Body) -> Result<(f64, f64), String> {
        let n = self.normal;
        let (first, second) = (self.first, self.second);
        let inv = a.inverse_mass() + b.inverse_mass();
        let relative = sub(first.velocity(a), second.velocity(b));
        let normal_inv = inv + first.inverse_along(n) + second.inverse_along(n);
        let increment = (self.target - dot(relative, n)) / normal_inv;
        if !increment.is_finite() || !normal_inv.is_finite() {
            return Err("non-finite normal impulse".into());
        }
        let jn = if self.restitution_locked {
            (self.normal_impulse + increment).max(self.normal_impulse)
        } else {
            (self.normal_impulse + increment).max(0.)
        };
        let djn = jn - self.normal_impulse;
        self.normal_impulse = jn;
        first.impulse(a, scale(n, djn));
        second.impulse(b, scale(n, -djn));

        // Conservative inverse-mass bound in every tangent direction.
        // Re-evaluate slip after the normal impulse because an off-centre
        // mesh contact can couple normal and frictional motion.
        let bound = inv
            + first.inverse * dot(first.arm, first.arm)
            + second.inverse * dot(second.arm, second.arm);
        let v = sub(first.velocity(a), second.velocity(b));
        let vt = sub(v, scale(n, dot(v, n)));
        let mut jt = sub(self.tangent_impulse, scale(vt, 1. / bound));
        let magnitude = norm(jt);
        let limit = self.friction * jn;
        if !magnitude.is_finite() || !limit.is_finite() || !bound.is_finite() {
            return Err("non-finite friction impulse".into());
        }
        if magnitude > limit {
            jt = scale(jt, limit / magnitude);
        }
        if let Some(grip) = &self.grip
            && let Some(exact) = self.exact_friction(grip, vt, limit)
        {
            jt = exact;
        }
        let djt = sub(jt, self.tangent_impulse);
        self.tangent_impulse = jt;
        first.impulse(a, djt);
        second.impulse(b, scale(djt, -1.));

        let linear = (djn.abs() + norm(djt)) * bound;
        let mut angular: f64 = 0.;
        if self.torsional_friction > 0. || self.rolling_friction > 0. {
            if self.torsional_friction > 0. {
                let inverse = first.angular_inverse_along(n) + second.angular_inverse_along(n);
                if inverse > 0. {
                    let spin = dot(sub(a.angular_velocity, b.angular_velocity), n);
                    let limit = self.torsional_friction * self.radius * jn;
                    let next = (self.torsion_impulse - spin / inverse).clamp(-limit, limit);
                    let dt = next - self.torsion_impulse;
                    if !dt.is_finite() || !limit.is_finite() || !inverse.is_finite() {
                        return Err("non-finite torsional impulse".into());
                    }
                    self.torsion_impulse = next;
                    first.angular_impulse(a, scale(n, dt));
                    second.angular_impulse(b, scale(n, -dt));
                    angular = angular.max((dt * inverse).abs());
                }
            }
            if self.rolling_friction > 0. {
                let w = sub(a.angular_velocity, b.angular_velocity);
                let roll = sub(w, scale(n, dot(w, n)));
                let magnitude = norm(roll);
                let limit = self.rolling_friction * self.radius * jn;
                let mut next = self.rolling_impulse;
                if magnitude > 0. {
                    let direction = scale(roll, 1. / magnitude);
                    let inverse = first.angular_inverse_along(direction)
                        + second.angular_inverse_along(direction);
                    if inverse > 0. {
                        next = sub(next, scale(direction, magnitude / inverse));
                    }
                }
                next = sub(next, scale(n, dot(next, n)));
                let current = norm(next);
                if !limit.is_finite() || !current.is_finite() {
                    return Err("non-finite rolling impulse".into());
                }
                if current > limit {
                    next = scale(next, limit / current);
                }
                let droll = sub(next, self.rolling_impulse);
                self.rolling_impulse = next;
                first.angular_impulse(a, droll);
                second.angular_impulse(b, scale(droll, -1.));
                angular = angular.max(norm(droll) * (first.inverse + second.inverse));
            }
        }
        Ok((linear, angular))
    }
}

fn bounds_x(body: &Body) -> Result<(f64, f64), String> {
    let x = body.position[0];
    let bounds = match &body.shape {
        Shape::Sphere { radius } => (x - radius, x + radius),
        Shape::Cuboid { half_extents: h } => (x - h[0], x + h[0]),
        Shape::Plane { .. } => return Ok((f64::NEG_INFINITY, f64::INFINITY)),
        Shape::Mesh(mesh) => {
            let (min, max) = mesh.bounds();
            let direction = unrotate(body.orientation, [1., 0., 0.]);
            let mut low = x;
            let mut high = x;
            for i in 0..3 {
                let (a, b) = (direction[i] * min[i], direction[i] * max[i]);
                low += a.min(b);
                high += a.max(b);
            }
            (low, high)
        }
    };
    if !bounds.0.is_finite() || !bounds.1.is_finite() {
        return Err("non-finite body bounds".into());
    }
    Ok(bounds)
}

// Floating-point subtraction can leave a one-ulp gap between nominally
// touching layers. Restrict the allowance to slow primitive supports, and
// scale it to the smaller body so it cannot span a real gap on tiny objects.
fn support_slop(a: &Body, b: &Body) -> f64 {
    let size = |body: &Body| match body.shape {
        Shape::Sphere { radius } => radius,
        Shape::Cuboid {
            half_extents: [x, y, z],
        } => x.min(y).min(z),
        Shape::Plane { .. } => f64::INFINITY,
        Shape::Mesh(_) => 0.,
    };
    1e-10 * size(a).min(size(b))
}

// Effective radius used as the lever arm for rolling and torsional friction.
// A fixed plane has no rotational arm; two finite arms combine harmonically.
fn effective_radius(first: &Lever, second: &Lever) -> f64 {
    let a = norm(first.arm);
    let b = norm(second.arm);
    if a > 0. && b > 0. {
        a * b / (a + b)
    } else {
        a.max(b)
    }
}

// Multi-point contact patch for axis-aligned cuboid pairs. The solver locks
// cuboid orientation, so a flat support can share its load across the face
// corners. This is opt-in because distributing contacts changes single-point
// warm starts and trajectories; the existing default path stays untouched.
fn primitive_manifold(a: &Body, b: &Body, normal: V, depth: f64, out: &mut Vec<surface::Point>) {
    match (&a.shape, &b.shape) {
        (Shape::Cuboid { half_extents: ha }, Shape::Cuboid { half_extents: hb }) => {
            let mut axis = 0;
            for k in 1..3 {
                if normal[k].abs() > normal[axis].abs() {
                    axis = k;
                }
            }
            let (u, v) = match axis {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let interval = |ca: f64, ha: f64, cb: f64, hb: f64| {
                ((ca - ha).max(cb - hb), (ca + ha).min(cb + hb))
            };
            let (lo_u, hi_u) = interval(a.position[u], ha[u], b.position[u], hb[u]);
            let (lo_v, hi_v) = interval(a.position[v], ha[v], b.position[v], hb[v]);
            let coordinates = |lo: f64, hi: f64| -> ([f64; 2], usize) {
                let tolerance = 128. * f64::EPSILON * (1. + lo.abs().max(hi.abs()));
                if hi - lo <= tolerance {
                    ([0.5 * (lo + hi), 0.], 1)
                } else {
                    ([lo, hi], 2)
                }
            };
            let (us, nu) = coordinates(lo_u, hi_u);
            let (vs, nv) = coordinates(lo_v, hi_v);
            let sign = normal[axis];
            let face_a = a.position[axis] - sign * ha[axis];
            let face_b = b.position[axis] + sign * hb[axis];
            let middle = 0.5 * (face_a + face_b);
            for &u_value in &us[..nu] {
                for &v_value in &vs[..nv] {
                    let mut position = [0.; 3];
                    position[axis] = middle;
                    position[u] = u_value;
                    position[v] = v_value;
                    out.push(surface::Point {
                        normal,
                        position,
                        depth: depth.max(0.),
                    });
                }
            }
        }
        (Shape::Cuboid { half_extents: h }, Shape::Plane { normal: n, offset }) => {
            box_plane_manifold(a, b, *h, (*n, *offset), 1., normal, out);
        }
        (Shape::Plane { normal: n, offset }, Shape::Cuboid { half_extents: h }) => {
            box_plane_manifold(b, a, *h, (*n, *offset), -1., normal, out);
        }
        _ => {}
    }
}

fn box_plane_manifold(
    box_body: &Body,
    plane_body: &Body,
    half: V,
    (plane_normal, offset): (V, f64),
    sign: f64,
    contact_normal: V,
    out: &mut Vec<surface::Point>,
) {
    let tolerance = 64. * f64::EPSILON;
    let signs = |value: f64| -> ([f64; 2], usize) {
        if value.abs() <= tolerance {
            ([-1., 1.], 2)
        } else {
            ([-value.signum(), 0.], 1)
        }
    };
    let (sx, nx) = signs(plane_normal[0]);
    let (sy, ny) = signs(plane_normal[1]);
    let (sz, nz) = signs(plane_normal[2]);
    debug_assert_eq!(scale(plane_normal, sign), contact_normal);
    for &x in &sx[..nx] {
        for &y in &sy[..ny] {
            for &z in &sz[..nz] {
                let local = [x * half[0], y * half[1], z * half[2]];
                let world = add(box_body.position, local);
                let overlap = offset - dot(plane_normal, sub(world, plane_body.position));
                let position = add(world, scale(plane_normal, 0.5 * overlap));
                out.push(surface::Point {
                    normal: contact_normal,
                    position,
                    depth: overlap.max(0.),
                });
            }
        }
    }
}

// The corners of a mesh that touch a plane, or that gravity would bring there
// within one more step. Supporting only the lowest feature makes a body that
// stands on several corners rock from one to the next.
fn mesh_plane_corners(a: &Body, b: &Body, normal: V, reach: f64, out: &mut Vec<surface::Point>) {
    let (mesh, body, plane, fixed) = match (&a.shape, &b.shape) {
        (Shape::Mesh(mesh), Shape::Plane { normal, offset }) => (mesh, a, (*normal, *offset), b),
        (Shape::Plane { normal, offset }, Shape::Mesh(mesh)) => (mesh, b, (*normal, *offset), a),
        _ => return,
    };
    if !body.mesh_rotation_enabled() {
        return;
    }
    let mut used = vec![false; mesh.vertices().len()];
    for &i in mesh.triangles().iter().flatten() {
        if std::mem::replace(&mut used[i], true) {
            continue;
        }
        let position = body.world_point(mesh.vertices()[i]);
        let depth = plane.1 - dot(plane.0, sub(position, fixed.position));
        if depth >= -reach {
            out.push(surface::Point {
                normal,
                position,
                depth: depth.max(0.),
            });
        }
    }
    spread(out, normal);
}

// Keep at most four points that span the same patch: the deepest one, the one
// farthest from it, and the farthest on either side of the line between them.
// A rigid body needs no more, and many almost redundant points make the
// velocity solve very slow.
fn spread(points: &mut Vec<surface::Point>, normal: V) {
    if points.len() <= 2 {
        return;
    }
    let most = |of: &dyn Fn(&surface::Point) -> f64| {
        let start = (points[0], of(&points[0]));
        points[1..].iter().fold(start, |best, p| {
            let value = of(p);
            if value > best.1 { (*p, value) } else { best }
        })
    };
    let (first, _) = most(&|p| p.depth);
    let (second, length) = most(&|p| norm(sub(p.position, first.position)));
    let across = cross(normal, sub(second.position, first.position));
    let side = |p: &surface::Point| dot(across, sub(p.position, first.position));
    let (left, left_area) = most(&side);
    let (right, right_area) = most(&|p| -side(p));
    let mut kept = vec![first, second];
    for (point, area) in [(left, left_area), (right, right_area)] {
        if area > 1e-6 * length * length {
            kept.push(point);
        }
    }
    *points = kept;
}

fn candidates<'p>(
    bodies: &[Body],
    dv: V,
    h: f64,
    pairs: &'p Pairs,
    state: &mut State<'_>,
) -> Result<Vec<Contact<'p>>, String> {
    let axis = super::broad::sweep(bodies, &mut state.bounds)?;
    let graze = if state.recheck { GRAZE } else { 0. };
    for bounds in &mut state.bounds {
        bounds.widen(0.5 * graze);
    }
    let intervals = &state.bounds;
    let mut contacts = Vec::new();
    for (index, x) in intervals.iter().enumerate() {
        for y in &intervals[index + 1..] {
            if y.lo[axis] > x.hi[axis] {
                break;
            }
            state.stats.sweep_pairs += 1;
            let (i, j) = (x.index.min(y.index), x.index.max(y.index));
            let (a, b) = (&bodies[i], &bodies[j]);
            if (a.mass == 0. && b.mass == 0.) || !x.overlaps(y) {
                continue;
            }
            state.stats.candidate_pairs += 1;
            let pair = pairs.get(i, j);
            let material = state.material(i, j, a, b);
            let mut points = Vec::new();
            let Overlap { normal, depth } = detect(a, b, pair, graze, &mut points)?;
            if depth < -graze
                && (depth < -support_slop(a, b)
                    || dot(sub(a.velocity, b.velocity), normal).abs() > 1.5 * norm(dv))
            {
                continue;
            }
            if state.manifolds && points.is_empty() && pair.is_none_or(|p| p.solids.is_none()) {
                primitive_manifold(a, b, normal, depth, &mut points);
            }
            if state.mesh_corners {
                let reach = 0.5 * norm(dv) * h;
                mesh_plane_corners(a, b, normal, reach, &mut points);
                if let Some(pair) = pair.filter(|p| p.solids.is_some())
                    && !points.is_empty()
                {
                    points = pair.contacts(a, b, reach, graze)?;
                    spread(&mut points, normal);
                }
            }
            let num = points.len().max(1);
            for index in 0..num {
                let (normal, position) = points
                    .get(index)
                    .map_or((normal, None), |p| (p.normal, Some(p.position)));
                // Suppress spurious bounce caused by a single gravity kick at rest.
                let first = Lever::new(a, b, normal, position);
                let second = Lever::new(b, a, scale(normal, -1.), position);
                let relative = sub(first.velocity(a), second.velocity(b));
                let closing = -dot(relative, normal);
                // A shared gravitational acceleration cancels from the
                // relative velocity of two freely moving bodies.
                let resting_kick = if a.mass == 0. || b.mass == 0. {
                    dot(dv, normal).abs()
                } else {
                    0.
                };
                let active = closing > 1.5 * resting_kick;
                let mut material = material;
                let mut point = None;
                if let Some(law) = state.law {
                    // The levers meet at the contact; a body that cannot turn has none.
                    let position = if first.arm != [0.; 3] || (second.arm == [0.; 3] && a.mass > 0.)
                    {
                        add(a.position, first.arm)
                    } else {
                        add(b.position, second.arm)
                    };
                    let kick = match (a.mass == 0., b.mass == 0.) {
                        (false, true) => dv,
                        (true, false) => scale(dv, -1.),
                        _ => [0.; 3],
                    };
                    let known = ContactPoint {
                        bodies: [i, j],
                        position,
                        normal,
                        velocity: relative,
                        kick,
                        spin: sub(a.angular_velocity, b.angular_velocity),
                    };
                    let chosen = law(&known);
                    chosen.check()?;
                    material = Material::for_pair(a, b, Some(&chosen));
                    point = Some(known);
                }
                let (target, restitution) = match state.restitution_mode {
                    RestitutionMode::VelocityTarget => (
                        if active {
                            material.restitution * closing
                        } else {
                            0.
                        },
                        0.,
                    ),
                    RestitutionMode::Impulse => {
                        (0., if active { material.restitution } else { 0. })
                    }
                };
                let resting = target == 0. && restitution == 0.;
                let radius = effective_radius(&first, &second);
                let inv = a.inverse_mass() + b.inverse_mass();
                let grip = state
                    .mesh_corners
                    .then(|| Grip::of(normal, [&first, &second], inv));
                contacts.push(Contact {
                    i,
                    j,
                    leader: index == 0,
                    support: resting
                        && num == 1
                        && dv != [0.; 3]
                        && closing.abs() <= 1.5 * norm(dv)
                        && !matches!(a.shape, Shape::Mesh(_))
                        && !matches!(b.shape, Shape::Mesh(_)),
                    normal,
                    target,
                    restitution,
                    restitution_locked: false,
                    friction: material.friction,
                    rolling_friction: material.rolling,
                    torsional_friction: material.torsional,
                    radius,
                    first,
                    second,
                    pair,
                    position_impulse: 0.,
                    normal_impulse: 0.,
                    tangent_impulse: [0.; 3],
                    rolling_impulse: [0.; 3],
                    torsion_impulse: 0.,
                    grip,
                    point,
                });
            }
        }
    }
    Ok(contacts)
}

pub(super) fn initial_contacts(
    bodies: &mut [Body],
    pairs: &Pairs,
    state: &mut State<'_>,
) -> Result<usize, String> {
    let contacts = candidates(bodies, [0.; 3], 0., pairs, state)?;
    resolve(bodies, contacts, pairs, state, 0.)
}

fn predict(b: &Body, result: &mut Body, gravity: V, h: f64) -> Result<(), String> {
    let dv = if b.mass > 0. {
        scale(gravity, h)
    } else {
        [0.; 3]
    };
    result.position = add(b.position, scale(add(b.velocity, scale(dv, 0.5)), h));
    result.velocity = add(b.velocity, dv);
    if let Some(tensor) = &b.mesh_inertia_tensor
        && b.angular_velocity != [0.; 3]
    {
        (result.orientation, result.angular_velocity) = tensor.advance(b, h)?;
    } else {
        result.angular_velocity = b.angular_velocity;
        result.orientation = advance_orientation(b, h);
    }
    Ok(())
}

/// Locate the first newly closing contact within a bounded trial step.
/// Always keep the upper end of each bracket in contact. Initial overlaps
/// are handled by the constraint solve and do not split time repeatedly.
pub(super) fn advance(
    current: &[Body],
    predicted: &mut [Body],
    gravity: V,
    h: f64,
    pairs: &Pairs,
    state: &mut State<'_>,
) -> Result<(f64, usize), String> {
    let linked = state.linked();
    let pins = pin::System::new(state.pins, current);
    let predict_all = |out: &mut [Body], t: f64, state: &mut State<'_>| -> Result<(), String> {
        for (b, next) in current.iter().zip(out.iter_mut()) {
            predict(b, next, gravity, t)?;
        }
        if let Some(pins) = &pins {
            let free = |body: &Body, next: &mut Body| predict(body, next, gravity, t);
            state.flown = pins.flight(current, out, t, &free)?;
        } else if linked {
            super::link::flight(state.links, state.sliders, current, out, t)?;
        }
        Ok(())
    };
    predict_all(predicted, h, state)?;
    let dv = scale(gravity, h);
    let mut contacts = candidates(predicted, dv, h, pairs, state)?;
    let mut elapsed = h;
    let locate = state.locate_impacts;
    let graze = if state.recheck { GRAZE } else { 0. };
    let mut points = Vec::new();
    let mut meet = |a: &Body, b: &Body, pair| detect(a, b, pair, graze, &mut points);
    for pair in contacts.iter().filter(|p| p.leader && locate) {
        let (a, b) = (&current[pair.i], &current[pair.j]);
        let mut upper = h;
        let mut lower = 0.;
        // On a faceted slope, a sphere rolling under gravity can sit one
        // ulp above the triangle after projection. Bisecting that gap
        // repeatedly creates vanishing steps. Treat a slow, near-tangent
        // gap as sustained contact without warm-starting a changing normal.
        let initial = meet(a, b, pair.pair)?;
        // Those that are left with a gap of rounding errors touch already. Waiting for
        // them to close it would cut one step short after another.
        let close = if initial.depth >= -graze { -graze } else { 0. };
        let (mut x, mut y) = (a.clone(), b.clone());
        let mut probe = |t: f64| -> Result<bool, String> {
            if linked {
                predict_all(predicted, t, state)?;
                Ok(meet(&predicted[pair.i], &predicted[pair.j], pair.pair)?.depth >= close)
            } else {
                predict(a, &mut x, gravity, t)?;
                predict(b, &mut y, gravity, t)?;
                Ok(meet(&x, &y, pair.pair)?.depth >= close)
            }
        };
        // Use the initial normal. Rolling over an edge can rotate the end
        // normal enough to classify tangential travel as a new impact.
        let slow = dot(sub(a.velocity, b.velocity), initial.normal).abs() <= 1.5 * norm(dv);
        let slop = match (&a.shape, &b.shape) {
            (Shape::Sphere { radius }, Shape::Mesh(_)) if b.mass == 0. && slow => 1e-10 * radius,
            (Shape::Mesh(_), Shape::Sphere { radius }) if a.mass == 0. && slow => 1e-10 * radius,
            _ if pair.support || slow => support_slop(a, b),
            _ => 0.,
        };
        if initial.depth >= -slop.max(graze) {
            if pair.pair.is_none_or(|p| p.solids.is_none()) {
                continue;
            }
            // Two other features of the same rotating solids can collide
            // just after a rebound. Test for renewed separation so we can
            // bracket that second impact rather than project a deep overlap.
            lower = h * 1e-6;
            if probe(lower)? {
                continue;
            }
        }
        for _ in 0..40 {
            let mid = 0.5 * (upper - lower) + lower;
            if probe(mid)? {
                upper = mid;
            } else {
                lower = mid;
            }
        }
        // Ignore near-zero splits caused by the last few bits of a
        // projected resting position. The overlap solve still runs.
        if upper > h * 1e-9 {
            elapsed = elapsed.min(upper);
        }
    }
    if elapsed < h || (linked && !contacts.is_empty()) {
        predict_all(predicted, elapsed, state)?;
        contacts = candidates(predicted, scale(gravity, elapsed), elapsed, pairs, state)?;
    }
    Ok((
        elapsed,
        resolve(predicted, contacts, pairs, state, elapsed)?,
    ))
}

// How pairs of bodies last touched while positions are corrected, and how they lay
// then. Bodies that are clearly apart are reported without a normal. As they only
// shift and do not turn, this still tells how far apart they are.
#[derive(Default)]
struct Met(HashMap<(usize, usize), (Overlap, V)>);

impl Met {
    fn note(&mut self, (i, j): (usize, usize), found: &Overlap, bodies: &[Body]) {
        if found.normal != [0.; 3] {
            let between = sub(bodies[i].position, bodies[j].position);
            self.0.insert((i, j), (*found, between));
        }
    }

    fn now(&self, (i, j): (usize, usize), bodies: &[Body]) -> Option<Overlap> {
        let (then, between) = self.0.get(&(i, j))?;
        let moved = sub(sub(bodies[i].position, bodies[j].position), *between);
        Some(Overlap {
            depth: then.depth - dot(then.normal, moved),
            ..*then
        })
    }
}

// Adds the overlapping pairs that are not listed yet. Taking one pair apart can
// push a light body into a third one that it did not touch before.
fn overlaps(
    bodies: &[Body],
    pairs: &Pairs,
    bounds: &mut Vec<super::broad::Bounds>,
    listed: &[(usize, usize)],
    found: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let axis = super::broad::sweep(bodies, bounds)?;
    for (index, x) in bounds.iter().enumerate() {
        for y in &bounds[index + 1..] {
            if y.lo[axis] > x.hi[axis] {
                break;
            }
            let pair = (x.index.min(y.index), x.index.max(y.index));
            let (a, b) = (&bodies[pair.0], &bodies[pair.1]);
            if (a.mass > 0. || b.mass > 0.)
                && x.overlaps(y)
                && !listed.contains(&pair)
                && !found.contains(&pair)
                && overlap(a, b, pairs.get(pair.0, pair.1))?.depth > 1e-12
            {
                found.push(pair);
            }
        }
    }
    Ok(())
}

fn resolve(
    bodies: &mut [Body],
    mut contacts: Vec<Contact<'_>>,
    pairs: &Pairs,
    state: &mut State<'_>,
    duration: f64,
) -> Result<usize, String> {
    let linked = state.linked();
    let before = (state.limit_bounce && contacts.iter().any(|c| c.target > 0.))
        .then(|| bounce::Motion::of(bodies));
    if duration > 0. {
        for c in &mut contacts {
            if c.support
                && let Some(&prior) = state.cache.get(&(c.i, c.j))
                && c.warm_start(prior, duration, bodies)
            {
                state.stats.warm_starts += 1;
                if !linked {
                    // Gravity displaces a resting body by h² g/2 while its
                    // velocity changes by h g. Seed the matching normal
                    // displacement using the prior support impulse. Later
                    // projection sweeps can remove the entire prediction.
                    c.position_impulse = 0.5 * duration * c.normal_impulse;
                }
            }
        }
        state.cache.clear();
    }
    state.stops.fill(0.);
    state.stats.contact_points += contacts.len();
    if contacts.is_empty() && !linked {
        return Ok(0);
    }
    let sweeps = if linked {
        256
    } else {
        (contacts.len() * 12).clamp(16, 128)
    };
    // A light rotational mode can converge much more slowly than linear
    // momentum, especially at the two ends of a long supporting edge. Scale
    // the iteration budget by their effective inverse-mass ratio. Most
    // contacts exit early once the velocity corrections are negligible.
    let mut velocity_sweeps = state.settings.velocity_sweeps.unwrap_or(sweeps);
    if state.settings.velocity_sweeps.is_none() {
        for c in &contacts {
            if c.pair.is_some_and(|p| p.solids.is_some())
                || c.first.tensor.is_some()
                || c.second.tensor.is_some()
            {
                let inv = bodies[c.i].inverse_mass() + bodies[c.j].inverse_mass();
                let rotation = c.first.inverse * dot(c.first.arm, c.first.arm)
                    + c.second.inverse * dot(c.second.arm, c.second.arm);
                velocity_sweeps =
                    velocity_sweeps.max((64. * rotation / inv).clamp(512., 32768.) as usize);
            }
        }
    }
    let position_sweeps = state.settings.position_sweeps.unwrap_or(sweeps);
    let pins = pin::System::new(state.pins, bodies);
    let mut pulls = vec![[0.; 3]; state.pins.len()];
    let mut outcome = velocity_phase(
        bodies,
        &mut contacts,
        state,
        (pins.as_ref(), &mut pulls),
        velocity_sweeps,
        true,
    )?;
    if let Some(before) = before {
        outcome = bounce::limit(
            bodies,
            &mut contacts,
            state,
            (pins.as_ref(), &mut pulls),
            velocity_sweeps,
            &before,
            outcome,
        )?;
    }
    let (converged, linear, angular) = outcome;
    state.stats.velocity_converged &= converged;
    if !converged {
        state.stats.velocity_cap_hits += 1;
    }
    state.stats.velocity_residual = state.stats.velocity_residual.max(linear);
    state.stats.angular_residual = state.stats.angular_residual.max(angular);

    // Opt-in impulse-based restitution: after the inelastic compression
    // solve, add e times the compression impulse and re-solve without letting
    // contacts withdraw that kick. The default velocity-target path above is
    // untouched and bit-for-bit unchanged.
    if state.restitution_mode == RestitutionMode::Impulse
        && contacts
            .iter()
            .any(|c| c.restitution > 0. && c.normal_impulse > 0.)
    {
        for contact in contacts.iter_mut() {
            if contact.restitution > 0. && contact.normal_impulse > 0. {
                let kick = contact.restitution * contact.normal_impulse;
                if !kick.is_finite() {
                    return Err("non-finite restitution impulse".into());
                }
                if kick > 0. {
                    let [a, b] = bodies
                        .get_disjoint_mut([contact.i, contact.j])
                        .expect("distinct contacts");
                    let impulse = scale(contact.normal, kick);
                    contact.first.impulse(a, impulse);
                    contact.second.impulse(b, scale(impulse, -1.));
                    contact.normal_impulse += kick;
                    contact.restitution_locked = true;
                }
            }
        }
        let (converged, linear, angular) = velocity_phase(
            bodies,
            &mut contacts,
            state,
            (pins.as_ref(), &mut pulls),
            velocity_sweeps,
            false,
        )?;
        state.stats.velocity_converged &= converged;
        if !converged {
            state.stats.velocity_cap_hits += 1;
        }
        state.stats.velocity_residual = state.stats.velocity_residual.max(linear);
        state.stats.angular_residual = state.stats.angular_residual.max(angular);
    }
    for (number, pin) in state.pins.iter().enumerate() {
        // First what it did on the way, then at the end.
        let way = state.flown.get(number).map(|&way| (way, 0.5));
        for (impulse, part) in way.into_iter().chain([(pulls[number], 1.)]) {
            if impulse != [0.; 3] {
                state.pushes.push(PinPush {
                    pin: number,
                    bodies: pin.bodies,
                    position: pin.position(bodies),
                    impulse,
                    time: state.time + part * duration,
                });
            }
        }
    }
    state.flown.clear();
    if state.law.is_some() {
        let time = state.time + duration;
        let events = contacts
            .iter()
            .filter(|c| c.normal_impulse > 0.)
            .filter_map(|c| c.event(bodies, time));
        state.events.extend(events);
    }
    for c in &contacts {
        if c.support && c.normal_impulse > 0. {
            state.cache.insert(
                (c.i, c.j),
                Support {
                    normal: c.normal,
                    impulse: c.normal_impulse,
                    tangent: c.tangent_impulse,
                    rolling: c.rolling_impulse,
                    torsion: c.torsion_impulse,
                    duration,
                },
            );
        }
    }
    for link in state.links.iter_mut() {
        link.finish();
    }
    // Only positions change here. A bias added to the normal impulse would
    // create kinetic energy when bodies are initially placed in overlap.
    for c in contacts.iter().filter(|c| c.position_impulse > 0.) {
        let [a, b] = bodies
            .get_disjoint_mut([c.i, c.j])
            .expect("distinct contacts");
        let j = scale(c.normal, c.position_impulse);
        a.position = add(a.position, scale(j, a.inverse_mass()));
        b.position = sub(b.position, scale(j, b.inverse_mass()));
    }
    let mut position_converged = false;
    let mut last_position: f64 = 0.;
    let mut last_penetration: f64 = 0.;
    let mut pushed_into = Vec::new();
    let plain = state.links.is_empty() && state.sliders.is_empty() && pins.is_none();
    let direct = state.direct && plain;
    // Shifts alone often cannot undo what the second look finds at a pinned body.
    let recheck = state.recheck && (plain || (state.direct && pins.is_some()));
    let mut met = Met::default();
    // How far each pair of contacts was moved apart.
    let mut moved: HashMap<(usize, usize), f64> = HashMap::new();
    for sweep in 1..=position_sweeps {
        if direct && sweep >= SWEEPS_BEFORE_DIRECT && sweep % SWEEPS_BETWEEN_DIRECT == 0 {
            let leaders = contacts.iter().filter(|c| c.leader).map(|c| (c.i, c.j));
            let mut deep = Vec::new();
            for (i, j) in leaders.chain(pushed_into.iter().copied()) {
                let found = overlap(&bodies[i], &bodies[j], pairs.get(i, j))?;
                met.note((i, j), &found, bodies);
                // Also those that have just come apart, or they would be pushed
                // into each other again.
                if let Some(Overlap { normal, depth }) = met.now((i, j), bodies) {
                    deep.push(([i, j], normal, depth));
                }
            }
            direct::part(bodies, &deep);
        }
        state.stats.position_sweeps += 1;
        let mut changed = false;
        let mut sweep_correction: f64 = 0.;
        let mut penetration: f64 = 0.;
        for contact in contacts.iter_mut().filter(|p| p.leader) {
            let (i, j) = (contact.i, contact.j);
            let mut points = Vec::new();
            let found = detect(&bodies[i], &bodies[j], contact.pair, 0., &mut points)?;
            if state.direct
                && let Some(pins) = &pins
                && part_pinned(bodies, pins, [i, j], &found, &points)
            {
                if state.recheck {
                    *moved.entry((i, j)).or_default() += found.depth;
                }
                changed |= found.depth > 1e-12;
                sweep_correction = sweep_correction.max(found.depth);
                penetration = penetration.max(found.depth);
                continue;
            }
            if direct {
                met.note((i, j), &found, bodies);
            }
            let Overlap { normal, depth } = found;
            let [a, b] = bodies.get_disjoint_mut([i, j]).expect("distinct contacts");
            if depth > 0. || contact.position_impulse > 0. {
                let (wa, wb) = (a.inverse_mass(), b.inverse_mass());
                let mut change = depth;
                let mut direction = normal;
                if contact.position_impulse > 0. {
                    // The seed acts in the trial normal only. If a feature
                    // changed (e.g. the corner of a box), retract that seed
                    // and let subsequent sweeps use the new separation axis.
                    direction = contact.normal;
                    let limit = -contact.position_impulse * (wa + wb);
                    change = if dot(direction, normal) > 1. - 1e-8 {
                        depth.max(limit)
                    } else {
                        limit
                    };
                    contact.position_impulse = if change == limit {
                        0.
                    } else {
                        contact.position_impulse + change / (wa + wb)
                    };
                }
                let correction = scale(direction, change);
                a.position = add(a.position, scale(correction, wa / (wa + wb)));
                b.position = sub(b.position, scale(correction, wb / (wa + wb)));
                if state.recheck {
                    *moved.entry((i, j)).or_default() += change.max(0.);
                }
                changed |= change.abs() > 1e-12;
                sweep_correction = sweep_correction.max(change.abs());
                penetration = penetration.max(depth.max(0.));
            }
        }
        for &(i, j) in &pushed_into {
            let mut points = Vec::new();
            let found = detect(&bodies[i], &bodies[j], pairs.get(i, j), 0., &mut points)?;
            if state.direct
                && let Some(pins) = &pins
                && part_pinned(bodies, pins, [i, j], &found, &points)
            {
                changed |= found.depth > 1e-12;
                sweep_correction = sweep_correction.max(found.depth);
                penetration = penetration.max(found.depth);
                continue;
            }
            if direct {
                met.note((i, j), &found, bodies);
            }
            let Overlap { normal, depth } = found;
            let [a, b] = bodies.get_disjoint_mut([i, j]).expect("distinct bodies");
            if depth > 0. {
                let (wa, wb) = (a.inverse_mass(), b.inverse_mass());
                a.position = add(a.position, scale(normal, depth * wa / (wa + wb)));
                b.position = sub(b.position, scale(normal, depth * wb / (wa + wb)));
                changed |= depth > 1e-12;
                sweep_correction = sweep_correction.max(depth);
                penetration = penetration.max(depth);
            }
        }
        for link in state.links.iter() {
            changed |= link.project(bodies)?;
        }
        for slider in state.sliders {
            changed |= slider.project(bodies)?;
        }
        if let Some(pins) = &pins {
            changed |= pins.project(bodies)?;
        }
        last_position = sweep_correction;
        last_penetration = penetration;
        if !changed {
            let known = pushed_into.len();
            if recheck {
                let listed: Vec<_> = contacts.iter().map(|c| (c.i, c.j)).collect();
                overlaps(bodies, pairs, &mut state.bounds, &listed, &mut pushed_into)?;
            }
            if pushed_into.len() == known {
                position_converged = true;
                break;
            }
        }
    }
    state
        .parted
        .extend(pushed_into.iter().map(|&(i, j)| [i, j]));
    // A contact that is opening already pushes no more, so it reports nothing.
    for c in contacts.iter().filter(|c| c.normal_impulse > 0.) {
        moved.remove(&(c.i, c.j));
    }
    moved.retain(|_, by| *by > UNNOTICED);
    let mut moved: Vec<[usize; 2]> = moved.into_keys().map(|(i, j)| [i, j]).collect();
    moved.sort_unstable();
    state.parted.extend(moved);
    let unconverged = !position_converged;
    state.stats.position_converged &= position_converged;
    if !position_converged {
        state.stats.position_cap_hits += 1;
    }
    state.stats.position_residual = state.stats.position_residual.max(last_position);
    state.stats.max_penetration = state.stats.max_penetration.max(last_penetration);
    for link in state.links.iter() {
        link.check(bodies)?;
    }
    for slider in state.sliders {
        slider.check(bodies)?;
    }
    if let Some(pins) = &pins {
        pins.check(bodies)?;
    }
    // Alternating projections can keep returning a rod to its rest
    // length while forcing the endpoints through an obstacle. Reject
    // this incompatible configuration instead of silently accepting it.
    if linked && unconverged {
        for c in contacts.iter().filter(|p| p.leader) {
            if state
                .sliders
                .iter()
                .any(|s| s.bodies.contains(&c.i) || s.bodies.contains(&c.j))
                && overlap(&bodies[c.i], &bodies[c.j], c.pair)?.depth > 1e-9
            {
                return Err("slider and contact constraints did not converge".into());
            }
            let Some(link) = state
                .links
                .iter()
                .find(|l| !l.broken && (l.bodies.contains(&c.i) || l.bodies.contains(&c.j)))
            else {
                continue;
            };
            if overlap(&bodies[c.i], &bodies[c.j], c.pair)?.depth > 1e-8 * link.length {
                return Err("link and contact constraints did not converge; check geometry or reduce the time step".into());
            }
        }
    }
    for body in bodies {
        body.check()?;
    }
    Ok(contacts.iter().filter(|p| p.leader).count())
}

fn velocity_phase(
    bodies: &mut [Body],
    contacts: &mut [Contact<'_>],
    state: &mut State<'_>,
    (pins, pulls): (Option<&pin::System<'_>>, &mut [V]),
    budget: usize,
    clear_position: bool,
) -> Result<(bool, f64, f64), String> {
    let mut converged = false;
    let mut last_linear: f64 = 0.;
    let mut last_angular: f64 = 0.;
    let plain = state.links.is_empty() && state.sliders.is_empty() && pins.is_none();
    let direct = state.direct && plain && contacts.iter().all(direct::covers);
    for iteration in 0..budget {
        if direct && iteration >= SWEEPS_BEFORE_SETTLING && iteration.is_power_of_two() {
            state.stats.velocity_sweeps += 1;
            last_linear = settle(bodies, contacts, last_linear)?;
            if last_linear <= 1e-12 {
                return Ok((true, last_linear, last_angular));
            }
        }
        state.stats.velocity_sweeps += 1;
        let mut changed = false;
        let mut linear: f64 = 0.;
        let mut angular: f64 = 0.;
        for contact in contacts.iter_mut() {
            let [a, b] = bodies
                .get_disjoint_mut([contact.i, contact.j])
                .expect("distinct contacts");
            let (l, w) = contact.solve(a, b)?;
            changed |= l > 1e-12 || w > 1e-12;
            linear = linear.max(l);
            angular = angular.max(w);
        }
        for link in state.links.iter_mut() {
            changed |= link.velocity(bodies)?;
        }
        for (slider, stop) in state.sliders.iter().zip(&mut state.stops) {
            changed |= slider.velocity(bodies, stop)?;
        }
        if let Some(pins) = pins {
            let left = pins.velocity(bodies, pulls)?;
            changed |= left > 1e-12;
            linear = linear.max(left);
        }
        last_linear = linear;
        last_angular = angular;
        if !changed {
            converged = true;
            break;
        }
        // Only use the position predictor for unchanged support loads.
        // A fresh impact or the first iterations of a settling stack can
        // otherwise over-correct before the position solver converges.
        if clear_position && iteration == 0 {
            for c in contacts.iter_mut() {
                c.position_impulse = 0.;
            }
        }
    }
    if !converged && direct {
        state.stats.velocity_sweeps += 1;
        last_linear = settle(bodies, contacts, last_linear)?;
        converged = last_linear <= 1e-12;
    }
    Ok((converged, last_linear, last_angular))
}

// Solves all contacts at once and returns the speed that is left, or goes back to
// where the sweeps were, with `left` uncorrected, if that is no better.
fn settle(bodies: &mut [Body], contacts: &mut [Contact<'_>], left: f64) -> Result<f64, String> {
    let swept: Vec<(V, V)> = bodies
        .iter()
        .map(|b| (b.velocity, b.angular_velocity))
        .collect();
    let pushed: Vec<(f64, V)> = contacts
        .iter()
        .map(|c| (c.normal_impulse, c.tangent_impulse))
        .collect();
    direct::settle(bodies, contacts);
    // One more sweep shows how much is left.
    let mut now: f64 = 0.;
    for c in contacts.iter_mut() {
        let [a, b] = bodies
            .get_disjoint_mut([c.i, c.j])
            .expect("distinct contacts");
        now = now.max(c.solve(a, b)?.0);
    }
    if now < left {
        return Ok(now);
    }
    for (b, (velocity, spin)) in bodies.iter_mut().zip(swept) {
        (b.velocity, b.angular_velocity) = (velocity, spin);
    }
    for (c, (normal, tangent)) in contacts.iter_mut().zip(pushed) {
        (c.normal_impulse, c.tangent_impulse) = (normal, tangent);
    }
    Ok(left)
}

// Bodies that act on each other through these pairs, as the lowest index among them.
// Fixed bodies connect nothing.
fn leaders(bodies: &[Body], pairs: &[[usize; 2]]) -> Vec<usize> {
    let mut leader: Vec<usize> = (0..bodies.len()).collect();
    let find = |leader: &[usize], mut body: usize| {
        while leader[body] != body {
            body = leader[body];
        }
        body
    };
    let moves = |body: usize| bodies[body].mass > 0.;
    for &[i, j] in pairs.iter().filter(|[i, j]| moves(*i) && moves(*j)) {
        let (a, b) = (find(&leader, i), find(&leader, j));
        leader[a.max(b)] = a.min(b);
    }
    (0..bodies.len()).map(|body| find(&leader, body)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friction_in_a_plane_stops_or_opposes_the_sliding() {
        // Hardly moved along one slanted direction, easily along the other.
        let response = [2.3, 1.4, 1.1];
        for step in 0..12 {
            let (y, x) = (f64::from(step) * 0.5).sin_cos();
            let left = |impulse: [f64; 2]| {
                [
                    x + response[0] * impulse[0] + response[1] * impulse[1],
                    y + response[1] * impulse[0] + response[2] * impulse[1],
                ]
            };
            let grip = Grip::new(response).friction([x, y], 100.);
            assert!(left(grip)[0].hypot(left(grip)[1]) < 1e-12);

            let limit = 0.1;
            let slip = Grip::new(response).friction([x, y], limit);
            let [p, q] = left(slip);
            assert!((slip[0].hypot(slip[1]) - limit).abs() < 1e-14);
            let along = p * slip[0] + q * slip[1];
            assert!((along + p.hypot(q) * limit).abs() < 1e-13);
        }
        assert_eq!(Grip::new(response).friction([1., 0.], 0.), [0.; 2]);
    }
}
