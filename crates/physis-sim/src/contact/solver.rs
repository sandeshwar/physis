//! Adaptive three-axis broad phase followed by exact primitive overlap tests and a
//! projected Gauss–Seidel solve for normal and tangential impulses.

use super::{
    Body, DistanceLink, Shape, Slider, V, add, advance_orientation,
    convex::{Pair, Pairs},
    cross, dot, norm, rotate, scale, sub, surface, unrotate,
};

/// Work counters for the most recent step, including the initial contact
/// pass and trial passes which were shortened to land on an impact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Support {
    normal: V,
    impulse: f64,
    tangent: V,
    duration: f64,
}

pub(super) type Cache = std::collections::HashMap<(usize, usize), Support>;

pub(super) struct State<'a> {
    links: &'a mut [DistanceLink],
    sliders: &'a [Slider],
    stops: Vec<f64>,
    bounds: Vec<super::broad::Bounds>,
    pub cache: Cache,
    pub stats: SolverStats,
}

impl<'a> State<'a> {
    pub fn new(links: &'a mut [DistanceLink], sliders: &'a [Slider], cache: Cache) -> Self {
        Self {
            links,
            sliders,
            stops: vec![0.; sliders.len()],
            bounds: Vec::new(),
            cache,
            stats: SolverStats::default(),
        }
    }
    pub fn linked(&self) -> bool {
        !self.sliders.is_empty() || self.links.iter().any(|l| !l.broken)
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
    let minimum = mesh
        .triangles()
        .iter()
        .flatten()
        .map(|&i| dot(points[i], axis))
        .fold(f64::INFINITY, f64::min);
    let (lo, hi) = mesh.bounds();
    let tolerance = 64. * f64::EPSILON * norm(sub(hi, lo));
    let mut used = vec![false; points.len()];
    let mut sum = [0.; 3];
    let mut count = 0.;
    for &i in mesh.triangles().iter().flatten() {
        if !used[i] && dot(points[i], axis) - minimum <= tolerance {
            used[i] = true;
            count += 1.;
            sum = add(sum, points[i]);
        }
    }
    rotate(body.orientation, scale(sum, 1. / count))
}

fn overlap(a: &Body, b: &Body, pair: Option<&Pair>) -> Result<Overlap, String> {
    detect(a, b, pair, &mut Vec::new())
}

fn detect(
    a: &Body,
    b: &Body,
    pair: Option<&Pair>,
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
            if let Some(solids) = &pair.solids {
                let ((a0, a1), (b0, b1)) = (bounds_x(a)?, bounds_x(b)?);
                if a1 >= b0 && b1 >= a0 {
                    *points = surface::contacts(solids, a, b)?;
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
    fn new(body: &Body, other: &Body, normal: V, position: V) -> Self {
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
                    Shape::Plane { .. } => lowest(mesh, body, normal),
                    _ => sub(position, body.position),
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

    fn impulse(self, b: &mut Body, j: V) {
        if b.mass > 0. {
            b.velocity = add(b.velocity, scale(j, b.inverse_mass()));
            if self.inverse > 0. {
                let torque = cross(self.arm, j);
                let spin = match self.tensor {
                    Some(tensor) => tensor.apply(torque),
                    None => scale(torque, self.inverse),
                };
                b.angular_velocity = add(b.angular_velocity, spin);
            }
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
    first: Lever,
    second: Lever,
    pair: Option<&'p Pair>,
    normal_impulse: f64,
    tangent_impulse: V,
}

impl Contact<'_> {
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
        let limit = a.friction.sqrt() * b.friction.sqrt() * normal;
        let mag = norm(tangent);
        if !normal.is_finite() || !mag.is_finite() || !limit.is_finite() {
            return false;
        }
        if mag > limit {
            tangent = scale(tangent, limit / mag);
        }
        self.normal_impulse = normal;
        self.tangent_impulse = tangent;
        let j = add(scale(self.normal, normal), tangent);
        self.first.impulse(a, j);
        self.second.impulse(b, scale(j, -1.));
        true
    }

    fn solve(&mut self, a: &mut Body, b: &mut Body) -> Result<bool, String> {
        let n = self.normal;
        let (first, second) = (self.first, self.second);
        let inv = a.inverse_mass() + b.inverse_mass();
        let relative = sub(first.velocity(a), second.velocity(b));
        let normal_inv = inv + first.inverse_along(n) + second.inverse_along(n);
        let increment = (self.target - dot(relative, n)) / normal_inv;
        if !increment.is_finite() || !normal_inv.is_finite() {
            return Err("non-finite normal impulse".into());
        }
        let jn = (self.normal_impulse + increment).max(0.);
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
        let limit = a.friction.sqrt() * b.friction.sqrt() * jn;
        if !magnitude.is_finite() || !limit.is_finite() || !bound.is_finite() {
            return Err("non-finite friction impulse".into());
        }
        if magnitude > limit {
            jt = scale(jt, limit / magnitude);
        }
        let djt = sub(jt, self.tangent_impulse);
        self.tangent_impulse = jt;
        first.impulse(a, djt);
        second.impulse(b, scale(djt, -1.));
        Ok((djn.abs() + norm(djt)) * bound > 1e-12)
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

fn candidates<'p>(
    bodies: &[Body],
    dv: V,
    pairs: &'p Pairs,
    state: &mut State<'_>,
) -> Result<Vec<Contact<'p>>, String> {
    let axis = super::broad::sweep(bodies, &mut state.bounds)?;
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
            let mut points = Vec::new();
            let Overlap { normal, depth } = detect(a, b, pair, &mut points)?;
            if depth < 0.
                && (depth < -support_slop(a, b)
                    || dot(sub(a.velocity, b.velocity), normal).abs() > 1.5 * norm(dv))
            {
                continue;
            }
            let num = points.len().max(1);
            for index in 0..num {
                let (normal, position) = points
                    .get(index)
                    .map_or((normal, [0.; 3]), |p| (p.normal, p.position));
                // Suppress spurious bounce caused by a single gravity kick at rest.
                let first = Lever::new(a, b, normal, position);
                let second = Lever::new(b, a, scale(normal, -1.), position);
                let closing = -dot(sub(first.velocity(a), second.velocity(b)), normal);
                // A shared gravitational acceleration cancels from the
                // relative velocity of two freely moving bodies.
                let resting_kick = if a.mass == 0. || b.mass == 0. {
                    dot(dv, normal).abs()
                } else {
                    0.
                };
                let target = if closing > 1.5 * resting_kick {
                    a.restitution.min(b.restitution) * closing
                } else {
                    0.
                };
                contacts.push(Contact {
                    i,
                    j,
                    leader: index == 0,
                    support: target == 0.
                        && dv != [0.; 3]
                        && closing.abs() <= 1.5 * norm(dv)
                        && !matches!(a.shape, Shape::Mesh(_))
                        && !matches!(b.shape, Shape::Mesh(_)),
                    normal,
                    target,
                    first,
                    second,
                    pair,
                    position_impulse: 0.,
                    normal_impulse: 0.,
                    tangent_impulse: [0.; 3],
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
    let contacts = candidates(bodies, [0.; 3], pairs, state)?;
    resolve(bodies, contacts, state, 0.)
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
    let predict_all = |out: &mut [Body], t: f64, state: &mut State<'_>| -> Result<(), String> {
        for (b, next) in current.iter().zip(out.iter_mut()) {
            predict(b, next, gravity, t)?;
        }
        if linked {
            super::link::flight(state.links, state.sliders, current, out, t)?;
        }
        Ok(())
    };
    predict_all(predicted, h, state)?;
    let dv = scale(gravity, h);
    let mut contacts = candidates(predicted, dv, pairs, state)?;
    let mut elapsed = h;
    for pair in contacts.iter().filter(|p| p.leader) {
        let (a, b) = (&current[pair.i], &current[pair.j]);
        let mut upper = h;
        let mut lower = 0.;
        let (mut x, mut y) = (a.clone(), b.clone());
        let mut probe = |t: f64| -> Result<bool, String> {
            if linked {
                predict_all(predicted, t, state)?;
                Ok(overlap(&predicted[pair.i], &predicted[pair.j], pair.pair)?.depth >= 0.)
            } else {
                predict(a, &mut x, gravity, t)?;
                predict(b, &mut y, gravity, t)?;
                Ok(overlap(&x, &y, pair.pair)?.depth >= 0.)
            }
        };
        // On a faceted slope, a sphere rolling under gravity can sit one
        // ulp above the triangle after projection. Bisecting that gap
        // repeatedly creates vanishing steps. Treat a slow, near-tangent
        // gap as sustained contact without warm-starting a changing normal.
        let initial = overlap(a, b, pair.pair)?;
        // Use the initial normal. Rolling over an edge can rotate the end
        // normal enough to classify tangential travel as a new impact.
        let slow = dot(sub(a.velocity, b.velocity), initial.normal).abs() <= 1.5 * norm(dv);
        let slop = match (&a.shape, &b.shape) {
            (Shape::Sphere { radius }, Shape::Mesh(_)) if b.mass == 0. && slow => 1e-10 * radius,
            (Shape::Mesh(_), Shape::Sphere { radius }) if a.mass == 0. && slow => 1e-10 * radius,
            _ if pair.support || slow => support_slop(a, b),
            _ => 0.,
        };
        if initial.depth >= -slop {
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
        contacts = candidates(predicted, scale(gravity, elapsed), pairs, state)?;
    }
    Ok((elapsed, resolve(predicted, contacts, state, elapsed)?))
}

fn resolve(
    bodies: &mut [Body],
    mut contacts: Vec<Contact<'_>>,
    state: &mut State<'_>,
    duration: f64,
) -> Result<usize, String> {
    let linked = state.linked();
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
    let links = &mut *state.links;
    state.stops.fill(0.);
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
    let mut velocity_sweeps = sweeps;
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
    for iteration in 0..velocity_sweeps {
        state.stats.velocity_sweeps += 1;
        let mut changed = false;
        for contact in &mut contacts {
            let [a, b] = bodies
                .get_disjoint_mut([contact.i, contact.j])
                .expect("distinct contacts");
            changed |= contact.solve(a, b)?;
        }
        for link in links.iter_mut() {
            changed |= link.velocity(bodies)?;
        }
        for (slider, stop) in state.sliders.iter().zip(&mut state.stops) {
            changed |= slider.velocity(bodies, stop)?;
        }
        if !changed {
            break;
        }
        // Only use the position predictor for unchanged support loads.
        // A fresh impact or the first iterations of a settling stack can
        // otherwise over-correct before the position solver converges.
        if iteration == 0 {
            for c in &mut contacts {
                c.position_impulse = 0.;
            }
        }
    }
    for c in &contacts {
        if c.support && c.normal_impulse > 0. {
            state.cache.insert(
                (c.i, c.j),
                Support {
                    normal: c.normal,
                    impulse: c.normal_impulse,
                    tangent: c.tangent_impulse,
                    duration,
                },
            );
        }
    }
    for link in links.iter_mut() {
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
    let mut unconverged = false;
    for _ in 0..sweeps {
        state.stats.position_sweeps += 1;
        let mut changed = false;
        for contact in contacts.iter_mut().filter(|p| p.leader) {
            let [a, b] = bodies
                .get_disjoint_mut([contact.i, contact.j])
                .expect("distinct contacts");
            let Overlap { normal, depth } = overlap(a, b, contact.pair)?;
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
                changed |= change.abs() > 1e-12;
            }
        }
        for link in links.iter() {
            changed |= link.project(bodies)?;
        }
        for slider in state.sliders {
            changed |= slider.project(bodies)?;
        }
        unconverged = changed;
        if !changed {
            break;
        }
    }
    for link in links.iter() {
        link.check(bodies)?;
    }
    for slider in state.sliders {
        slider.check(bodies)?;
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
            let Some(link) = links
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
