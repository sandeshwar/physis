//! Moves objects with the rigid contact solver.
//!
//! The solver finds the contacts and asks for the friction and bounce of each
//! one. This module picks them from the two materials that touch there, the
//! speed at which they meet and whether they slide or grip. The solver then
//! reports what each contact did, which gives the list of hits and the energy
//! record.

use std::collections::{BTreeMap, BTreeSet};

use physis_materials::pairs::PairProperty;
use physis_sim::contact::{
    Body, ContactEvent, ContactPoint, InertiaTensor, PairMaterial, SolverSettings, World,
};

use crate::overlap::overlap;
use crate::report::{Hit, UsedValue};
use crate::surfaces::Surfaces;
use crate::vector::{
    Place, Vector, add, along_surface, cross, dot, norm, rotate, scale, sub, unrotate,
};
use crate::{BlockError, Floor, Object, State, invalid};

/// Longest step in seconds. The solver divides it further where needed.
const LONGEST_STEP: f64 = 1e-3;
/// Largest turn in one step, in radians.
const LARGEST_TURN: f64 = 0.05;
/// Steps in which the solver has to lift an object by more than this fraction
/// of the bounce tolerance are made shorter, to get closer to the moment of a
/// hit. A resting object needs less than that at the longest step.
const LIFT: f64 = 0.01;
/// Smallest part of a step that is worth trying.
const SHORTEST_PART: f64 = 1.0 / 1024.0;
/// Largest part of its energy of motion that an object gives back in one step
/// to make up for the energy that the solver's corrections added.
const PAYBACK: f64 = 0.01;
/// How long a group of objects must lie still before it rests, in s. An object
/// of 1 m that stands on its edge falls over with a time constant of 0.3 s.
const STILL: f64 = 0.5;
/// Sliding slower than this counts as not sliding, in m/s. The solver may leave
/// that much uncorrected; see [`SOLVED`].
const SLIP: f64 = 1e-5;
/// Speed in m/s that the solver may leave uncorrected. It aims for 1e-12, but
/// comes close to that only slowly where the friction at two points nearly
/// cancels, as under a thin bar. A fall of 5 pm gives this speed.
const SOLVED: f64 = 1e-5;
/// Objects that lie on each other and barely move can part and touch hundreds of
/// times in one step. When the solver had to divide a step more often than
/// `CROWDED`, the next `HURRIED` steps do not look for the moment of each hit.
const CROWDED: usize = 32;
const HURRIED: u32 = 20;
/// Largest number of solver sweeps in the first try of a step, and after that.
/// The solver stops as soon as it is done, so ordinary steps need only a few.
const FEW_SWEEPS: usize = 32_768;
const MANY_SWEEPS: usize = 262_144;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ledger {
    pub start: f64,
    pub lost_in_hits: f64,
    pub lost_in_contact: f64,
}

/// An object as the solver sees it.
#[derive(Clone, Debug)]
struct Mover {
    object: Object,
    /// Balance point in the object's coordinates.
    balance: Vector,
    mass: f64,
    /// `None` for a ball, whose moment of inertia is the same all around.
    tensor: Option<InertiaTensor>,
    ball_inertia: f64,
    reach: f64,
    /// Corners of the collision surface around the balance point; `None` for a
    /// ball.
    corners: Option<Vec<Vector>>,
    top_speed: f64,
    touched: bool,
    at_rest: bool,
    /// Energy in J that the solver's corrections gave this object and that has
    /// not been taken back yet; see [`Motion::settle_energy`].
    debt: f64,
    /// Where the object was when it last moved noticeably, and when.
    still: (Place, f64),
}

impl Mover {
    fn new(object: Object) -> Result<(Self, Body), BlockError> {
        let mass = object.mass();
        let inertia = object.inertia();
        let (tensor, corners, reach, body) = match object.collision_mesh()? {
            None => {
                let radius = object.parts()[0].piece.shape().reach();
                (None, None, radius, Body::sphere([0.0; 3], radius, mass))
            }
            Some(mesh) => {
                let corners = mesh.vertices().to_vec();
                let reach = corners.iter().map(|&c| norm(c)).fold(0.0, f64::max);
                let tensor = InertiaTensor::new(inertia).map_err(BlockError::Solver)?;
                let mut body = Body::moving_mesh(mesh, mass);
                body.mesh_inertia_tensor = Some(tensor.clone());
                (Some(tensor), Some(corners), reach, body)
            }
        };
        let mover = Self {
            balance: object.balance_point(),
            mass,
            tensor,
            ball_inertia: inertia[0],
            reach,
            corners,
            top_speed: 0.0,
            touched: false,
            at_rest: false,
            debt: 0.0,
            still: (Place::ORIGIN, 0.0),
            object,
        };
        Ok((mover, body))
    }

    fn kinetic(&self, body: &Body) -> f64 {
        let spin = body.angular_velocity;
        let turning = match &self.tensor {
            None => self.ball_inertia * dot(spin, spin),
            Some(tensor) => {
                let spin = unrotate(body.orientation, spin);
                dot(spin, tensor.momentum(spin))
            }
        };
        0.5 * (self.mass * dot(body.velocity, body.velocity) + turning)
    }

    /// Name and material of the piece at a point in world coordinates.
    fn piece_at(&self, body: &Body, point: Vector) -> (&str, &str) {
        let inside = unrotate(body.orientation, sub(point, body.position));
        let part = self.object.nearest(add(inside, self.balance));
        (&part.name, &part.piece.material().id)
    }
}

/// Friction and bounce of one contact, or why there is none.
struct Choice {
    friction: Result<UsedValue, BlockError>,
    grips: bool,
    /// `None` for a contact too slow to bounce.
    restitution: Option<Result<UsedValue, BlockError>>,
}

#[derive(Clone, Debug)]
pub(crate) struct Motion {
    world: World,
    floor: Option<Floor>,
    movers: Vec<Mover>,
    pub surfaces: Surfaces,
    /// Bounces that cannot rise higher than this are not computed.
    rebound_height: f64,
    /// Speed at which a perfect bounce would rise that high.
    rest_speed: f64,
    pub time: f64,
    pub ledger: Ledger,
    pub hits: Vec<Hit>,
    /// When two bodies last touched.
    touching: BTreeMap<[usize; 2], f64>,
    /// Steps left that do not look for the moment of each hit.
    hurried: u32,
}

impl Motion {
    pub fn new(
        gravity: Vector,
        floor: Option<Floor>,
        surfaces: Surfaces,
        rebound_height: f64,
    ) -> Self {
        let mut world = World::new(gravity);
        world.set_mesh_plane_corners(true);
        let pull = match &floor {
            Some(floor) => {
                world.add(Body::plane(floor.normal, floor.offset));
                (-dot(gravity, floor.normal)).max(0.0)
            }
            None => norm(gravity),
        };
        Self {
            world,
            floor,
            movers: Vec::new(),
            surfaces,
            rebound_height,
            rest_speed: (2.0 * pull * rebound_height).sqrt(),
            time: 0.0,
            ledger: Ledger::default(),
            hits: Vec::new(),
            touching: BTreeMap::new(),
            hurried: 0,
        }
    }

    /// Put an object at its starting state, whose position is that of its
    /// balance point.
    pub fn add(&mut self, object: &Object, state: &State) -> Result<(), BlockError> {
        let (mut mover, mut body) = Mover::new(object.clone())?;
        body.position = state.position;
        body.velocity = state.velocity;
        body.angular_velocity = state.spin;
        if mover.corners.is_some() {
            body.orientation = state.orientation;
        }
        mover.top_speed = norm(state.velocity);
        mover.still = (place_of(&body), 0.0);
        if let Some(floor) = &self.floor {
            let gaps = arms(&mover, &body, floor.normal);
            let gap = gaps
                .into_iter()
                .map(|arm| height(floor, add(body.position, arm)))
                .fold(f64::INFINITY, f64::min);
            if gap < -1e-9 * mover.reach {
                return Err(invalid(format!(
                    "{} starts {} m inside the floor",
                    object.name(),
                    -gap
                )));
            }
        }
        for (index, other) in self.movers.iter().enumerate() {
            let there = self.body(index);
            for a in other.object.parts() {
                for b in object.parts() {
                    let at_a = frame(there, other.balance).hold(&a.place);
                    let at_b = frame(&body, mover.balance).hold(&b.place);
                    if overlap((&a.piece.shape(), &at_a), (&b.piece.shape(), &at_b))? {
                        return Err(invalid(format!(
                            "{} starts inside {}",
                            object.name(),
                            other.object.name()
                        )));
                    }
                }
            }
        }
        self.world.add(body);
        self.movers.push(mover);
        self.ledger.start = self.energy();
        Ok(())
    }

    fn first_body(&self) -> usize {
        usize::from(self.floor.is_some())
    }

    pub fn body(&self, index: usize) -> &Body {
        &self.world.bodies()[self.first_body() + index]
    }

    /// The object of this body, or `None` for the floor.
    fn mover_of(&self, body: usize) -> Option<usize> {
        body.checked_sub(self.first_body())
    }

    pub fn top_speed(&self, index: usize) -> f64 {
        self.movers[index].top_speed
    }

    pub fn touched(&self, index: usize) -> bool {
        self.movers[index].touched
    }

    pub fn at_rest(&self, index: usize) -> bool {
        self.movers[index].at_rest
    }

    fn all_at_rest(&self) -> bool {
        self.movers.iter().all(|mover| mover.at_rest)
    }

    pub fn kinetic(&self) -> f64 {
        let movers = self.movers.iter().enumerate();
        movers.map(|(i, mover)| mover.kinetic(self.body(i))).sum()
    }

    /// Height energy, counted from the origin.
    pub fn potential(&self) -> f64 {
        let movers = self.movers.iter().enumerate();
        movers
            .map(|(i, mover)| -mover.mass * dot(self.world.gravity, self.body(i).position))
            .sum()
    }

    fn energy(&self) -> f64 {
        self.kinetic() + self.potential()
    }

    /// Move on by `seconds`. On an error everything stays where it was when the
    /// missing value was needed.
    pub fn advance(&mut self, seconds: f64) -> Result<(), BlockError> {
        let end = self.time + seconds;
        while self.time < end {
            if self.all_at_rest() {
                break;
            }
            let step = self.step(self.step_length().min(end - self.time))?;
            let next = self.time + step;
            // The last few steps of a long run may be too short to register.
            self.time = if next > self.time { next } else { end };
        }
        self.time = end;
        Ok(())
    }

    fn step_length(&self) -> f64 {
        let mut step = LONGEST_STEP;
        if self.rest_speed > 0.0 {
            // Otherwise the pull of one step would look like a hit.
            step = step.min(0.1 * self.rest_speed / norm(self.world.gravity));
        }
        for (index, mover) in self.movers.iter().enumerate() {
            let spin = norm(self.body(index).angular_velocity);
            if spin > 0.0 && mover.corners.is_some() {
                step = step.min(LARGEST_TURN / spin);
            }
        }
        step
    }

    /// Move on by at most `step`, and return the time that passed.
    fn step(&mut self, mut step: f64) -> Result<f64, BlockError> {
        let shortest = step * SHORTEST_PART;
        // Pairs that exceeded their grip in this step, and slide instead.
        let mut slides = BTreeSet::new();
        let mut effort = FEW_SWEEPS;
        let (mut world, events) = loop {
            let mut world = self.world.clone();
            world
                .set_solver_settings(SolverSettings {
                    velocity_sweeps: Some(effort),
                    position_sweeps: Some(4_096),
                })
                .expect("budgets are positive");
            world.set_impact_location(self.hurried == 0);
            let law = |point: &ContactPoint| {
                let choice = self.choose(point, &slides);
                PairMaterial {
                    // Missing values matter only if this contact is kept.
                    friction: Some(choice.friction.map_or(0.0, |used| used.value)),
                    restitution: Some(match choice.restitution {
                        Some(Ok(used)) => used.value,
                        _ => 0.0,
                    }),
                    ..PairMaterial::default()
                }
            };
            let events = match world.step_with(step, &law) {
                Ok((report, events)) => {
                    if report.substeps > CROWDED {
                        self.hurried = HURRIED + 1;
                    }
                    events
                }
                Err(message) if step <= shortest => return Err(BlockError::Solver(message)),
                // It may have found too many hits, or ask for a shorter step.
                Err(_) => {
                    self.hurried = HURRIED + 1;
                    step *= 0.5;
                    slides.clear();
                    continue;
                }
            };
            let stats = world.solver_stats();
            if !(stats.position_converged && stats.velocity_residual <= SOLVED) {
                // Thin or wedged objects take more work, and often less in a
                // shorter step. An unfinished step is never kept.
                if effort < MANY_SWEEPS {
                    effort = MANY_SWEEPS;
                    continue;
                }
                if step <= shortest {
                    return Err(BlockError::Solver(stats.warnings().join("; ")));
                }
                step *= 0.5;
                slides.clear();
                continue;
            }
            if let Some(sleeper) = self.woken(&events) {
                self.wake(sleeper);
                continue;
            }
            if step > shortest && self.lifted(&world, &events) > self.rebound_height * LIFT {
                step *= 0.5;
                slides.clear();
                continue;
            }
            let slipped: Vec<[usize; 2]> = events
                .iter()
                .filter(|event| self.lost_grip(event, &slides))
                .map(|event| event.point.bodies)
                .collect();
            slides.extend(&slipped);
            if slipped.is_empty() {
                break (world, events);
            }
        };

        self.hurried = self.hurried.saturating_sub(1);

        // Accept the step only if every value that mattered is known.
        let mut used = Vec::new();
        let mut hits = Vec::new();
        for (index, event) in events.iter().enumerate() {
            let choice = self.choose(&event.point, &slides);
            let bounce = choice.restitution.transpose()?;
            match choice.friction {
                Ok(friction) => {
                    let sideways = norm(event.friction_impulse());
                    if !choice.grips || sideways > 1e-9 * event.normal_impulse() {
                        used.push(friction);
                    }
                }
                // A straight hit needs no friction, so a missing value matters
                // only if the smooth contact lets the surfaces slide.
                Err(missing) if norm(event.sliding_after()) > SLIP => return Err(missing),
                Err(_) => {}
            }
            if let Some(bounce) = bounce {
                let hit = Hit {
                    time: event.time,
                    between: event
                        .point
                        .bodies
                        .map(|body| self.name_at(body, &event.point)),
                    position: event.point.position,
                    speed: event.point.closing_speed(),
                    restitution: bounce.value,
                    impulse: event.normal_impulse(),
                    energy_lost: event.energy_lost,
                };
                hits.push((index, hit));
                used.push(bounce);
            }
        }

        self.settle_energy(&mut world, &events, &mut hits);
        let pull = norm(self.world.gravity) * step;
        for index in 0..self.movers.len() {
            let falling = norm(self.body(index).velocity) + pull;
            let after = norm(world.bodies()[self.first_body() + index].velocity);
            let touches = touches(&events, self.first_body() + index);
            let mover = &mut self.movers[index];
            mover.touched |= touches;
            mover.top_speed = mover
                .top_speed
                .max(after)
                .max(if touches { falling } else { 0.0 });
        }
        self.world = world;
        if events.is_empty() {
            // Any energy change here is numerical and stays unexplained.
            return Ok(step);
        }
        self.hits.extend(hits.into_iter().map(|(_, hit)| hit));
        for value in used {
            self.surfaces.note(value);
        }
        for index in 0..self.movers.len() {
            if !self.movers[index].at_rest && self.can_rest(index, &events)? {
                self.come_to_rest(index);
            }
        }
        self.settle_groups(&events, step);
        Ok(step)
    }

    /// Bring objects to rest that lie on each other.
    ///
    /// The rule in [`Self::can_rest`] covers one object on the floor. For a
    /// group, how the weight is shared cannot be read from the corners. So it
    /// rests once none of its objects has moved by the bounce tolerance for
    /// [`STILL`], while something links each of them to the floor. An object
    /// that is about to tip over moves farther than that. Until then the solver
    /// keeps the group shivering, which can shift it by about that much.
    fn settle_groups(&mut self, events: &[ContactEvent], step: f64) {
        let now = self.time + step;
        for event in events {
            self.touching.insert(event.point.bodies, now);
        }
        let first = self.first_body();
        if first == 0 {
            return;
        }
        for index in 0..self.movers.len() {
            let place = place_of(self.body(index));
            let mover = &mut self.movers[index];
            if !mover.at_rest && moved(&mover.still.0, &place, mover.reach) > self.rebound_height {
                mover.still = (place, now);
            }
        }
        if self.movers.len() == 1 {
            return;
        }
        self.touching.retain(|_, last| now - *last < STILL);
        // Spread from the floor through objects that lie still.
        let lies_still =
            |body: usize| body < first || now - self.movers[body - first].still.1 >= STILL;
        let mut linked = BTreeSet::from([0]);
        loop {
            let next: Vec<usize> = self
                .touching
                .keys()
                .filter(|pair| pair.iter().any(|body| linked.contains(body)))
                .flatten()
                .copied()
                .filter(|body| !linked.contains(body) && lies_still(*body))
                .collect();
            if next.is_empty() {
                break;
            }
            linked.extend(next);
        }
        // Whatever still moves may push the objects it touches.
        let disturbed = self
            .touching
            .keys()
            .any(|pair| pair.iter().any(|&body| !lies_still(body)));
        if disturbed {
            return;
        }
        for body in linked.into_iter().filter(|&body| body >= first) {
            if !self.movers[body - first].at_rest {
                self.come_to_rest(body - first);
            }
        }
    }

    /// How far the solver lifted the touching objects to undo an overlap, on
    /// average, worked out from the energy that this added.
    ///
    /// The solver finds the moment of a hit, but not that of a second corner
    /// while the first one still touches. That corner sinks in until the end
    /// of the step.
    fn lifted(&self, world: &World, events: &[ContactEvent]) -> f64 {
        let first = self.first_body();
        let touching: Vec<usize> = (0..self.movers.len())
            .filter(|&index| touches(events, first + index))
            .collect();
        let mass: f64 = touching.iter().map(|&index| self.movers[index].mass).sum();
        let lost: f64 = events.iter().map(|event| event.energy_lost).sum();
        let weight = mass * norm(self.world.gravity);
        if weight > 0.0 {
            (self.gained(&touching, world) + lost) / weight
        } else {
            0.0
        }
    }

    /// Energy of motion and height in J that these objects gained in a step.
    fn gained(&self, objects: &[usize], world: &World) -> f64 {
        let first = self.first_body();
        let gain = |&index: &usize| {
            let mover = &self.movers[index];
            let (before, after) = (self.body(index), &world.bodies()[first + index]);
            let moved = sub(after.position, before.position);
            mover.kinetic(after)
                - mover.kinetic(before)
                - mover.mass * dot(self.world.gravity, moved)
        };
        objects.iter().map(gain).sum()
    }

    /// Record where the energy of a step went, and take back what the solver
    /// added by itself.
    ///
    /// Energy leaves through hits and through friction. The rest of the change
    /// is numerical: the solver holds a corner by letting it sink a few
    /// micrometres and lifting it back. In reality the support takes that work
    /// from the motion. So each object keeps a debt of what it was given, and
    /// pays it back from its motion, a little in each step, as long as something
    /// fixed holds it up. All objects that touch slow down by the same factor,
    /// so that none starts to slide or to sink in. What is never paid back
    /// shows up as unexplained energy.
    fn settle_energy(
        &mut self,
        world: &mut World,
        events: &[ContactEvent],
        hits: &mut [(usize, Hit)],
    ) {
        let first = self.first_body();
        for (group, held) in self.touching_groups(events) {
            let own = |index: usize| {
                let bodies = events[index].point.bodies;
                bodies
                    .iter()
                    .any(|&b| b >= first && group.contains(&(b - first)))
            };
            let in_hits = settle_hits(hits, events, &own);
            let hit_times: Vec<f64> = hits
                .iter()
                .filter(|(index, _)| own(*index))
                .map(|(_, hit)| hit.time)
                .collect();
            let friction: f64 = (0..events.len())
                .filter(|&index| own(index) && !hit_times.contains(&events[index].time))
                .map(|index| rubbed(&events[index]))
                .sum();
            self.ledger.lost_in_hits += in_hits;
            self.ledger.lost_in_contact += friction;

            let given = self.gained(&group, world) + in_hits + friction;
            let mut debt = given + group.iter().map(|&i| self.movers[i].debt).sum::<f64>();
            if debt < 0.0 {
                self.ledger.lost_in_contact -= debt;
                debt = 0.0;
            }
            if held && debt > 0.0 {
                let kinetic: f64 = group
                    .iter()
                    .map(|&index| self.movers[index].kinetic(&world.bodies()[first + index]))
                    .sum();
                let paid = debt.min(PAYBACK * kinetic);
                if paid > 0.0 {
                    let factor = (1.0 - paid / kinetic).sqrt();
                    for &index in &group {
                        if let Some(body) = world.body_mut(first + index) {
                            body.velocity = scale(body.velocity, factor);
                            body.angular_velocity = scale(body.angular_velocity, factor);
                        }
                    }
                    debt -= paid;
                }
            }
            let mass: f64 = group.iter().map(|&index| self.movers[index].mass).sum();
            for index in group {
                let mover = &mut self.movers[index];
                mover.debt = debt * mover.mass / mass;
            }
        }
    }

    /// The moving objects that touched in a step, grouped by contact, and
    /// whether the floor or a resting object holds each group.
    fn touching_groups(&self, events: &[ContactEvent]) -> Vec<(Vec<usize>, bool)> {
        let first = self.first_body();
        let fixed = |body: usize| body < first || self.movers[body - first].at_rest;
        let mut left: BTreeSet<usize> = events
            .iter()
            .flat_map(|event| event.point.bodies)
            .filter(|&body| !fixed(body))
            .collect();
        let mut groups = Vec::new();
        while let Some(body) = left.pop_first() {
            let mut group = vec![body];
            let mut held = false;
            let mut next = 0;
            while next < group.len() {
                for event in events {
                    let [a, b] = event.point.bodies;
                    let other = match group[next] {
                        body if body == a => b,
                        body if body == b => a,
                        _ => continue,
                    };
                    held |= fixed(other);
                    if left.remove(&other) {
                        group.push(other);
                    }
                }
                next += 1;
            }
            groups.push((group.iter().map(|body| body - first).collect(), held));
        }
        groups
    }

    /// Material at one end of a contact.
    fn material_at(&self, body: usize, point: &ContactPoint) -> &str {
        match (self.mover_of(body), &self.floor) {
            (Some(index), _) => {
                let mover = &self.movers[index];
                mover.piece_at(self.body(index), point.position).1
            }
            (None, Some(floor)) => &floor.material,
            (None, None) => unreachable!("body 0 is an object without a floor"),
        }
    }

    fn name_at(&self, body: usize, point: &ContactPoint) -> String {
        let Some(index) = self.mover_of(body) else {
            return "floor".to_string();
        };
        let mover = &self.movers[index];
        let object = mover.object.name();
        if mover.object.parts().len() == 1 {
            return object.to_string();
        }
        let (piece, _) = mover.piece_at(self.body(index), point.position);
        format!("{object}/{piece}")
    }

    /// Pick the values of a contact. Friction holds up to its limit while the
    /// surfaces do not slide, and is kinetic once they do.
    fn choose(&self, point: &ContactPoint, slides: &BTreeSet<[usize; 2]>) -> Choice {
        // The floor is body 0, so this names the object first.
        let [second, first] = point.bodies.map(|body| self.material_at(body, point));
        let grips = norm(point.sliding()) <= SLIP && !slides.contains(&point.bodies);
        let property = if grips {
            PairProperty::StaticFriction
        } else {
            PairProperty::KineticFriction
        };
        let speed = point.closing_speed();
        Choice {
            friction: self.surfaces.friction(first, second, property),
            grips,
            restitution: (speed > self.rest_speed)
                .then(|| self.surfaces.restitution(first, second, speed)),
        }
    }

    /// Whether friction held as hard as static friction can.
    fn lost_grip(&self, event: &ContactEvent, slides: &BTreeSet<[usize; 2]>) -> bool {
        let choice = self.choose(&event.point, slides);
        let press = event.normal_impulse();
        let sideways = norm(event.friction_impulse());
        choice.grips
            && sideways > 1e-9 * press
            && choice
                .friction
                .is_ok_and(|limit| sideways >= limit.value * press * (1.0 - 1e-9))
    }

    /// An object at rest that something else has touched.
    fn woken(&self, events: &[ContactEvent]) -> Option<usize> {
        events
            .iter()
            .flat_map(|event| event.point.bodies)
            .filter_map(|body| self.mover_of(body))
            .find(|&index| self.movers[index].at_rest)
    }

    fn wake(&mut self, index: usize) {
        self.movers[index].at_rest = false;
        self.movers[index].still.1 = self.time;
        self.hold(index, false);
    }

    fn come_to_rest(&mut self, index: usize) {
        let left = self.movers[index].kinetic(self.body(index));
        let mover = &mut self.movers[index];
        let repaid = left.min(mover.debt);
        mover.debt -= repaid;
        self.ledger.lost_in_contact += left - repaid;
        mover.at_rest = true;
        self.hold(index, true);
    }

    /// Fix a resting object in place, or let it move again. A fixed body has no
    /// mass in the solver, so whatever touches it must wake it first.
    fn hold(&mut self, index: usize, fixed: bool) {
        let first = self.first_body();
        let mover = &self.movers[index];
        if let Some(body) = self.world.body_mut(first + index) {
            if fixed {
                body.velocity = [0.0; 3];
                body.angular_velocity = [0.0; 3];
            }
            body.mass = if fixed { 0.0 } else { mover.mass };
            body.mesh_inertia_tensor = if fixed { None } else { mover.tensor.clone() };
        }
    }

    /// Whether an object has stopped for good: only the floor touches it, its
    /// energy could not lift it by an eighth of the bounce tolerance, corners
    /// no higher than that surround the line of its weight, and it has enough
    /// grip to stay there.
    ///
    /// Without this, a resting box would keep shivering, because the solver
    /// holds it at one point at a time.
    fn can_rest(&self, index: usize, events: &[ContactEvent]) -> Result<bool, BlockError> {
        let Some(floor) = &self.floor else {
            return Ok(false);
        };
        let (mover, body) = (&self.movers[index], self.body(index));
        let mut on_floor = false;
        for event in events {
            match event.point.bodies.map(|body| self.mover_of(body)) {
                [None, Some(other)] if other == index => on_floor = true,
                [Some(a), Some(b)] if a == index || b == index => return Ok(false),
                _ => {}
            }
        }
        let gravity = self.world.gravity;
        let pull = -dot(gravity, floor.normal);
        if !on_floor || pull <= 0.0 {
            return Ok(false);
        }
        let near = self.rebound_height / 8.0;
        let kinetic = mover.kinetic(body);
        if kinetic > mover.mass * pull * near {
            return Ok(false);
        }
        let sideways = norm(along_surface(gravity, floor.normal));
        if mover.corners.is_none() {
            // A ball stands on one point, so it stays only on a level floor.
            return Ok(sideways == 0.0 && kinetic == 0.0);
        }
        let low: Vec<Vector> = arms(mover, body, floor.normal)
            .into_iter()
            .filter(|&arm| height(floor, add(body.position, arm)) <= near)
            .collect();
        // Corners relative to where the line of the weight meets the floor.
        let foot = scale(gravity, height(floor, body.position) / pull);
        let supports: Vec<Vector> = low.iter().map(|&arm| sub(arm, foot)).collect();
        if !surround(&supports, floor.normal) {
            return Ok(false);
        }
        if sideways > 0.0 {
            // The weight may rest on any of the pieces that touch.
            for arm in low {
                let at = add(body.position, arm);
                let (_, material) = mover.piece_at(body, at);
                let property = PairProperty::StaticFriction;
                let grip = self
                    .surfaces
                    .friction(material, &floor.material, property)?;
                if sideways > grip.value * pull {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// Energy in J that friction took in one contact.
fn rubbed(event: &ContactEvent) -> f64 {
    let sliding = add(event.point.sliding(), event.sliding_after());
    -0.5 * dot(event.friction_impulse(), sliding)
}

/// Work out what the hits of one group of touching objects lost, in J.
///
/// A hit on an object that touches others passes on energy at the same moment,
/// so one contact can gain part of what another one loses. All contacts of that
/// moment belong together: what the slow ones did is added to the hardest hit.
/// A moment that gained energy as a whole is left out here, so it counts as
/// added by the solver.
fn settle_hits(
    hits: &mut [(usize, Hit)],
    events: &[ContactEvent],
    own: &dyn Fn(usize) -> bool,
) -> f64 {
    let mut lost = 0.0;
    let mut settled = f64::NEG_INFINITY;
    for k in 0..hits.len() {
        let time = hits[k].1.time;
        if !own(hits[k].0) || time <= settled {
            continue;
        }
        settled = time;
        let all: f64 = (0..events.len())
            .filter(|&index| own(index) && events[index].time == time)
            .map(|index| events[index].energy_lost)
            .sum();
        let mut at_once: Vec<&mut Hit> = hits
            .iter_mut()
            .filter(|(index, hit)| own(*index) && hit.time == time)
            .map(|(_, hit)| hit)
            .collect();
        let listed: f64 = at_once.iter().map(|hit| hit.energy_lost).sum();
        if let Some(hardest) = at_once
            .iter_mut()
            .max_by(|a, b| a.energy_lost.total_cmp(&b.energy_lost))
        {
            hardest.energy_lost += all - listed;
        }
        lost += all.max(0.0);
    }
    lost
}

/// Where an object's own coordinates are in the world.
fn frame(body: &Body, balance: Vector) -> Place {
    Place {
        position: sub(body.position, rotate(body.orientation, balance)),
        orientation: body.orientation,
    }
}

/// Where a body's balance point is, and how the body is turned.
fn place_of(body: &Body) -> Place {
    Place {
        position: body.position,
        orientation: body.orientation,
    }
}

/// Farthest that any point within `reach` of the balance point can have moved.
fn moved(from: &Place, to: &Place, reach: f64) -> f64 {
    let same: f64 = (0..4)
        .map(|k| from.orientation[k] * to.orientation[k])
        .sum();
    let turn = 2.0 * (1.0 - same.abs().min(1.0).powi(2)).max(0.0).sqrt();
    norm(sub(to.position, from.position)) + reach * turn
}

fn touches(events: &[ContactEvent], body: usize) -> bool {
    events
        .iter()
        .any(|event| event.point.bodies.contains(&body))
}

/// Corners relative to the balance point, turned to where they are now. A ball
/// has one, its lowest point.
fn arms(mover: &Mover, body: &Body, normal: Vector) -> Vec<Vector> {
    match &mover.corners {
        None => vec![scale(normal, -mover.reach)],
        Some(corners) => corners
            .iter()
            .map(|&corner| rotate(body.orientation, corner))
            .collect(),
    }
}

/// Height of a point above the floor.
fn height(floor: &Floor, point: Vector) -> f64 {
    dot(point, floor.normal) - floor.offset
}

/// Whether points in a plane leave no open half around the origin.
fn surround(points: &[Vector], normal: Vector) -> bool {
    let Some(&first) = points.first() else {
        return false;
    };
    let along = along_surface(first, normal);
    let length = norm(along);
    if length == 0.0 {
        return false;
    }
    let along = scale(along, 1.0 / length);
    let across = cross(normal, along);
    let mut angles: Vec<f64> = points
        .iter()
        .map(|&p| dot(p, across).atan2(dot(p, along)))
        .collect();
    angles.sort_by(f64::total_cmp);
    let wrap = angles[0] + std::f64::consts::TAU - angles[angles.len() - 1];
    let widest = angles
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(wrap, f64::max);
    widest < std::f64::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Library, Piece, Shape, State};

    fn touch(bodies: [usize; 2]) -> ContactEvent {
        ContactEvent {
            point: ContactPoint {
                bodies,
                position: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                velocity: [0.0; 3],
                kick: [0.0; 3],
                spin: [0.0; 3],
            },
            time: 0.0,
            impulse: [0.0; 3],
            velocity_after: [0.0; 3],
            energy_lost: 0.0,
        }
    }

    /// Only a support can take energy back. In free flight that would change
    /// the momentum of the objects that touch.
    #[test]
    fn energy_is_paid_back_only_to_a_support() {
        let library = Library::builtin().unwrap();
        let floor = Floor::level("structural_steel", 0.0);
        let surfaces = Surfaces::new(library.pairs.clone());
        let mut motion = Motion::new([0.0, 0.0, -9.81], Some(floor), surfaces, 1e-3);
        for k in 0..3 {
            let ball = Shape::Sphere { radius: 0.1 };
            let ball = Piece::new(ball, "structural_steel", &library).unwrap();
            let mut start = State::at([f64::from(k), 0.0, 1.0], 293.15);
            start.velocity = [1.0, 0.0, 0.0];
            motion.add(&Object::from(ball), &start).unwrap();
        }
        // Body 0 is the floor. The second ball leans on the first.
        let events = [touch([0, 1]), touch([1, 2])];
        assert_eq!(motion.touching_groups(&events), [(vec![0, 1], true)]);
        let free = [touch([2, 3])];
        assert_eq!(motion.touching_groups(&free), [(vec![1, 2], false)]);

        let speed = |world: &World, body: usize| world.bodies()[body].velocity[0];
        for mover in &mut motion.movers {
            mover.debt = 1e-3;
        }
        let mut world = motion.world.clone();
        motion.settle_energy(&mut world, &free, &mut []);
        assert!((1..=3).all(|body| speed(&world, body) == 1.0));
        motion.settle_energy(&mut world, &events, &mut []);
        assert!(speed(&world, 1) < 1.0 && speed(&world, 2) < 1.0);
        assert!(speed(&world, 3) == 1.0);
        assert!(motion.movers[0].debt == 0.0 && motion.movers[2].debt == 1e-3);
        let paid: f64 = (0..2)
            .map(|k| {
                motion.movers[k].kinetic(motion.body(k))
                    - motion.movers[k].kinetic(&world.bodies()[k + 1])
            })
            .sum();
        assert!((paid - 2e-3).abs() < 1e-12);
    }

    #[test]
    fn support_must_surround_the_weight() {
        let up = [0.0, 0.0, 1.0];
        let square = [
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
        ];
        assert!(surround(&square, up));
        assert!(!surround(&square.map(|p| add(p, [1.5, 0.0, 0.0])), up));
        // An edge under the weight can still tip over.
        assert!(!surround(&square.map(|p| [p[0], 0.0, 0.0]), up));
        assert!(!surround(&[], up));
    }
}
