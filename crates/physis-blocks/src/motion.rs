//! Moves objects with the rigid contact solver.
//!
//! The solver finds the contacts and asks for the friction and bounce of each
//! one. This module picks them from the two materials that touch there, the
//! speed at which they meet and whether they slide or grip. The solver then
//! reports what each contact did, which gives the list of hits and the energy
//! record.

mod bending;
mod breaking;
mod hinges;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use physis_materials::MaterialRecord;
use physis_materials::pairs::PairProperty;
use physis_sim::contact::{
    Body, ContactEvent, ContactPoint, InertiaTensor, PairMaterial, SolverSettings, World,
};

use self::bending::Verdict;
pub(crate) use self::breaking::Split;
use self::breaking::Window;
use crate::drag::{Drag, Flow};
use crate::overlap::overlap;
use crate::report::{Bend, Break, Hit, Load, UsedValue};
use crate::solids::{Solids, Strength};
use crate::surfaces::Surfaces;
use crate::vector::{
    Place, Vector, add, along_surface, cross, dot, norm, rotate, scale, sub, unrotate,
};
use crate::walls::Wall;
use crate::{BlockError, Floor, Object, State, invalid};

/// Longest step in seconds. The solver divides it further where needed.
const LONGEST_STEP: f64 = 1e-3;
/// Largest turn in one step, in radians.
const LARGEST_TURN: f64 = 0.05;
/// Steps in which the solver has to lift an object by more than this fraction
/// of the bounce tolerance are made shorter, to get closer to the moment of a
/// hit. A resting object needs less than that at the longest step.
const LIFT: f64 = 0.01;
/// Rounding can leave a last step of this length in s or less. Nothing moves in
/// it, so it does not matter if the solver cannot divide it any further.
const CRUMB: f64 = 1e-12;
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
/// The same as a part of the speed of the fastest hit in the step. Parts of a
/// broken object that jam during a hit would otherwise take very long.
const PRECISION: f64 = 1e-4;
/// Overlap in m that the solver may leave uncorrected. It aims for 1e-12, which
/// a heap of wedged parts reaches only slowly.
const OVERLAP: f64 = 1e-7;
/// The same where even the shortest step does not do better, as when many shards
/// of a wall lie in each other. It is a tenth of the gap that a crack leaves.
const WEDGED: f64 = 1e-6;
/// Objects that lie on each other and barely move can part and touch hundreds of
/// times in one step. When the solver had to divide a step more often than
/// `CROWDED`, the next `HURRIED` steps do not look for the moment of each hit. A
/// step that it would have to divide more often than `OVERCROWDED` does not either.
const CROWDED: usize = 32;
const OVERCROWDED: usize = 64;
const HURRIED: u32 = 20;
/// Largest number of solver sweeps in the first try of a step, and after that.
/// The solver stops as soon as it is done, so ordinary steps need only a few.
/// After each of them it tries to solve all contacts at once.
const FEW_SWEEPS: usize = 32_768;
const MANY_SWEEPS: usize = 262_144;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ledger {
    pub start: f64,
    pub lost_in_hits: f64,
    pub lost_in_contact: f64,
    pub lost_in_breaks: f64,
    pub lost_in_bends: f64,
    pub lost_to_air: f64,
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
    /// `None` if the drag of the air is not known.
    drag: Option<Drag>,
    top_speed: f64,
    touched: bool,
    at_rest: bool,
    /// Energy in J that the solver's corrections gave this object and that has
    /// not been taken back yet; see [`Motion::settle_energy`].
    debt: f64,
    /// Where the object was when it last moved noticeably, and when.
    still: (Place, f64),
    /// Temperature of each piece in K, and what they can take.
    kelvin: Vec<f64>,
    strength: Strength,
    /// Lasting contacts since the last check, and whether there was one since
    /// the last hit.
    window: Window,
    checked: bool,
    /// Why the force of a hit could not be worked out.
    no_force: Option<BlockError>,
}

impl Mover {
    fn new(object: Object, air: Option<Flow>) -> Result<(Self, Body), BlockError> {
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
            drag: air.and_then(|flow| Drag::new(&object, flow)),
            top_speed: 0.0,
            touched: false,
            at_rest: false,
            debt: 0.0,
            still: (Place::ORIGIN, 0.0),
            kelvin: Vec::new(),
            strength: Strength {
                pieces: Vec::new(),
                layers: Vec::new(),
                kinks: Vec::new(),
                moduli: Vec::new(),
                poissons: Vec::new(),
                glue_moduli: Vec::new(),
                cracks: Vec::new(),
                glue_cracks: Vec::new(),
            },
            window: Window::default(),
            checked: false,
            no_force: None,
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
        let part = &self.object.parts()[self.object.nearest(add(inside, self.balance))];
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
    /// Material of the floor.
    ground: Option<MaterialRecord>,
    movers: Vec<Mover>,
    pub surfaces: Surfaces,
    solids: Solids,
    /// Walls that were hit, with their vibrations. Many hits share them.
    walls: Vec<Arc<Wall>>,
    /// Bounces that cannot rise higher than this are not computed.
    rebound_height: f64,
    /// Speed at which a perfect bounce would rise that high.
    rest_speed: f64,
    pub time: f64,
    air: Option<Flow>,
    /// The time up to which the air has slowed the objects.
    slowed: f64,
    pub ledger: Ledger,
    pub hits: Vec<Hit>,
    pub breaks: Vec<Break>,
    pub bends: Vec<Bend>,
    pub loads: Vec<Load>,
    /// What broke or bent in the last step.
    broke: Vec<Split>,
    /// What hangs from what.
    hinges: Vec<hinges::Swivel>,
    /// When two bodies last touched.
    touching: BTreeMap<[usize; 2], f64>,
    /// Steps left that do not look for the moment of each hit.
    hurried: u32,
}

impl Motion {
    pub fn new(
        gravity: Vector,
        floor: Option<Floor>,
        ground: Option<MaterialRecord>,
        surfaces: Surfaces,
        rebound_height: f64,
        air: Option<Flow>,
    ) -> Self {
        let mut world = World::new(gravity);
        world.set_mesh_plane_corners(true);
        world.set_overlap_recheck(true);
        world.set_direct_solve(true);
        world.set_bounce_limit(true);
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
            ground,
            movers: Vec::new(),
            surfaces,
            solids: Solids::default(),
            walls: Vec::new(),
            rebound_height,
            rest_speed: (2.0 * pull * rebound_height).sqrt(),
            time: 0.0,
            air,
            slowed: 0.0,
            ledger: Ledger::default(),
            hits: Vec::new(),
            breaks: Vec::new(),
            bends: Vec::new(),
            loads: Vec::new(),
            broke: Vec::new(),
            hinges: Vec::new(),
            touching: BTreeMap::new(),
            hurried: 0,
        }
    }

    /// Put an object at its starting state, whose position is that of its
    /// balance point.
    pub fn add(&mut self, object: &Object, state: &State) -> Result<(), BlockError> {
        let (mut mover, mut body) = Mover::new(object.clone(), self.air)?;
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

    /// Where an object's own coordinates are now.
    pub fn place(&self, index: usize) -> Place {
        frame(self.body(index), self.movers[index].balance)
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

    /// Move on until `end`, or until something breaks or bends. On an error everything
    /// stays where it was when the missing value was needed.
    pub fn advance(&mut self, end: f64) -> Result<Option<Split>, BlockError> {
        if let Some(split) = self.broke.pop() {
            return Ok(Some(split));
        }
        while self.time < end {
            if self.all_at_rest() {
                break;
            }
            let left = end - self.time;
            let step = self.step_length().min(left);
            // Half before and half after a step makes the error of taking turns
            // with the solver shrink with the square of the step.
            self.slow_down(self.time + 0.5 * step);
            let step = match self.step(step, false) {
                Err(BlockError::Solver(_)) if left <= CRUMB => break,
                result => result?,
            };
            let next = self.time + step;
            // The last few steps of a long run may be too short to register.
            let stuck = step > 0.0 && next <= self.time;
            self.time = if stuck { end } else { next };
            self.slow_down(self.time);
            if let Some(split) = self.broke.pop() {
                return Ok(Some(split));
            }
        }
        self.time = end;
        Ok(None)
    }

    /// Whether the drag of the air on an object is worked out.
    pub fn drag(&self, index: usize) -> Option<&Drag> {
        let free = self.hinges_on(index) == 0;
        self.movers[index].drag.as_ref().filter(|_| free)
    }

    /// Let the air slow the objects until this time, if it has not already.
    fn slow_down(&mut self, until: f64) {
        let seconds = until - self.slowed;
        if seconds <= 0.0 {
            return;
        }
        self.slowed = until;
        for index in 0..self.movers.len() {
            let Some(drag) = self.drag(index).filter(|_| !self.movers[index].at_rest) else {
                continue;
            };
            let velocity = self.body(index).velocity;
            let left = drag.slowed(norm(velocity), seconds);
            let body = self.first_body() + index;
            if let Some(body) = self.world.body_mut(body) {
                body.velocity = scale(velocity, left);
            }
            self.ledger.lost_to_air +=
                0.5 * self.movers[index].mass * dot(velocity, velocity) * (1.0 - left * left);
        }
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

    /// Move on by at most `step`, and return the time that passed. `again` if this
    /// is a shorter try, because something would break.
    fn step(&mut self, mut step: f64, again: bool) -> Result<f64, BlockError> {
        let shortest = step * SHORTEST_PART;
        // Pairs that exceeded their grip in this step, and slide instead.
        let mut slides = BTreeSet::new();
        // Pairs that cannot bounce, because friction holds them where they hit.
        let mut wedged = BTreeSet::new();
        let mut tried = false;
        let mut effort = FEW_SWEEPS;
        // Real contacts come first, and then what the hinges did.
        let (mut world, events, touched) = loop {
            let mut world = self.world.clone();
            world
                .set_solver_settings(SolverSettings {
                    velocity_sweeps: Some(effort),
                    position_sweeps: Some(4_096),
                })
                .expect("budgets are positive");
            let exact = self.hurried == 0;
            world.set_impact_location(exact);
            if exact {
                world.set_most_substeps(OVERCROWDED);
            }
            let law = |point: &ContactPoint| {
                let choice = self.choose(point, &slides);
                PairMaterial {
                    // Missing values matter only if this contact is kept.
                    friction: Some(choice.friction.map_or(0.0, |used| used.value)),
                    restitution: Some(match choice.restitution {
                        Some(Ok(used)) if !wedged.contains(&point.bodies) => used.value,
                        _ => 0.0,
                    }),
                    ..PairMaterial::default()
                }
            };
            let mut events = match world.step_with(step, &law) {
                Ok((report, events)) => {
                    if report.substeps > CROWDED {
                        self.hurried = HURRIED + 1;
                    }
                    events
                }
                Err(message) if !exact && step <= shortest => {
                    return Err(BlockError::Solver(message));
                }
                // It may have found too many hits, or ask for a shorter step.
                Err(_) => {
                    self.hurried = HURRIED + 1;
                    if !exact {
                        step *= 0.5;
                    }
                    slides.clear();
                    continue;
                }
            };
            let touched = events.len();
            events.extend(world.pin_pushes().iter().filter_map(hinges::as_contact));
            let stats = world.solver_stats();
            let fastest = events
                .iter()
                .map(|event| event.point.closing_speed())
                .fold(0.0, f64::max);
            let solved = SOLVED.max(PRECISION * fastest);
            let allowed = if step <= shortest && effort == MANY_SWEEPS {
                WEDGED
            } else {
                OVERLAP
            };
            let apart = stats.position_converged || stats.max_penetration <= allowed;
            if !(apart && stats.velocity_residual <= solved) {
                // Thin or wedged objects take more work, and often less in a
                // shorter step. An unfinished step is never kept.
                if effort < MANY_SWEEPS {
                    effort = MANY_SWEEPS;
                    continue;
                }
                // A bar on a hinge can hit the floor so that friction keeps it from
                // ever coming back, and shards can wedge each other in the same way.
                // Then no motion has the measured bounce. Without a hinge that is
                // rare, so a shorter step comes first.
                let last = step <= shortest;
                if stats.velocity_residual > solved && (last || !tried) {
                    tried = true;
                    let pairs = self.may_wedge(&events[..touched], last);
                    if !pairs.is_subset(&wedged) {
                        wedged.extend(pairs);
                        continue;
                    }
                }
                if last {
                    return Err(BlockError::Solver(stats.warnings().join("; ")));
                }
                step *= 0.5;
                slides.clear();
                wedged.clear();
                continue;
            }
            if let Some(sleeper) = self.woken(&events, touched, step) {
                self.wake(sleeper);
                continue;
            }
            if step > shortest && self.lifted(&world, &events, touched) > self.rebound_height * LIFT
            {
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
                break (world, events, touched);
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
                let wedged = wedged.contains(&event.point.bodies);
                // Less than the measured bounce if that would have created energy.
                let speed = event.point.closing_speed();
                let leaving = dot(event.velocity_after, event.point.normal).max(0.0);
                let limited = leaving < 0.99 * bounce.value * speed;
                let hit = Hit {
                    time: event.time,
                    between: event
                        .point
                        .bodies
                        .map(|body| self.name_at(body, &event.point)),
                    position: event.point.position,
                    speed,
                    restitution: if wedged {
                        0.0
                    } else if limited {
                        leaving / speed
                    } else {
                        bounce.value
                    },
                    impulse: event.normal_impulse(),
                    force: None,
                    duration: None,
                    dented: false,
                    dent: None,
                    energy_lost: event.energy_lost,
                };
                hits.push((index, hit));
                if !wedged {
                    used.push(bounce);
                }
            }
        }

        if let Some(verdict) = self.judge_hits(&world, &events, touched, &mut hits, step) {
            if let Some(wait) = self.approach(verdict.time()) {
                // What touches already is hit at the end of every step, however
                // short. So each further try is at most half as long.
                let wait = if again { wait.min(0.5 * step) } else { wait };
                return self.step(wait, true);
            }
            match verdict {
                Verdict::Breaks(failed) => self.break_in_hit(&failed, &events, hits),
                Verdict::Bends(bends) => self.bend_in_hit(bends, &events, hits),
            }
            return Ok(0.0);
        }
        let places: Vec<Place> = (0..self.movers.len())
            .map(|index| frame(self.body(index), self.movers[index].balance))
            .collect();
        let hard: Vec<(usize, f64)> = hits.iter().map(|(n, hit)| (*n, hit.time)).collect();

        self.settle_energy(&mut world, &events, touched, &mut hits);
        let pull = norm(self.world.gravity) * step;
        for index in 0..self.movers.len() {
            let falling = norm(self.body(index).velocity) + pull;
            let after = norm(world.bodies()[self.first_body() + index].velocity);
            let touches = touches(&events[..touched], self.first_body() + index);
            let mover = &mut self.movers[index];
            mover.touched |= touches;
            mover.top_speed = mover
                .top_speed
                .max(after)
                .max(if touches { falling } else { 0.0 });
        }
        self.world = world;
        self.weigh_hinges(&events[..touched], &hard, step);
        let mut events = events;
        self.bear(&mut events, touched, step);
        let failed = self.judge_lasting(&places, &events, &hard, step);
        if events.is_empty() && failed.is_none() {
            // Any energy change here is numerical and stays unexplained.
            return Ok(step);
        }
        self.hits.extend(hits.into_iter().map(|(_, hit)| hit));
        for value in used {
            self.surfaces.note(value);
        }
        match failed {
            Some(Verdict::Breaks(failed)) => {
                self.split(&failed, None, 0.0);
                return Ok(step);
            }
            Some(Verdict::Bends(bends)) => {
                for bend in &bends {
                    self.bend(bend, None);
                }
                return Ok(step);
            }
            None => {}
        }
        for index in 0..self.movers.len() {
            if !self.movers[index].at_rest
                && self.movers[index].is_checked()
                && self.can_rest(index, &events, touched, step)?
            {
                self.come_to_rest(index)?;
            }
        }
        self.settle_groups(&events, step)?;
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
    fn settle_groups(&mut self, events: &[ContactEvent], step: f64) -> Result<(), BlockError> {
        let now = self.time + step;
        for event in events {
            self.touching.insert(event.point.bodies, now);
        }
        let first = self.first_body();
        if first == 0 {
            return Ok(());
        }
        for index in 0..self.movers.len() {
            let place = place_of(self.body(index));
            let mover = &mut self.movers[index];
            if !mover.at_rest && moved(&mover.still.0, &place, mover.reach) > self.rebound_height {
                mover.still = (place, now);
            }
        }
        if self.movers.len() == 1 && self.hinges.is_empty() {
            return Ok(());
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
        // Whatever still moves may push the objects it touches. What only swings on
        // a hinge disturbs nothing but the object that holds it.
        let swings = |pair: &[usize; 2]| {
            let bodies = |side: Option<usize>| side.map_or(0, |index| index + first);
            let holds = |hinge: &hinges::Swivel| hinge.sides.map(bodies) == *pair;
            self.hinges.iter().any(holds)
                && pair.iter().all(|&body| body < first || !lies_still(body))
        };
        let disturbed = self
            .touching
            .keys()
            .any(|pair| pair.iter().any(|&body| !lies_still(body)) && !swings(pair));
        if disturbed {
            return Ok(());
        }
        for body in linked.into_iter().filter(|&body| body >= first) {
            if !self.movers[body - first].at_rest && self.movers[body - first].is_checked() {
                self.come_to_rest(body - first)?;
            }
        }
        Ok(())
    }

    /// How far the solver lifted the touching objects to undo an overlap, on
    /// average, worked out from the energy that this added.
    ///
    /// The solver finds the moment of a hit, but not that of a second corner
    /// while the first one still touches. That corner sinks in until the end
    /// of the step.
    fn lifted(&self, world: &World, events: &[ContactEvent], touched: usize) -> f64 {
        let groups = self.touching_groups(events, touched, world.parted_pairs());
        let mut touching: Vec<usize> = groups.into_iter().flat_map(|group| group.0).collect();
        touching.sort_unstable();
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
        touched: usize,
        hits: &mut [(usize, Hit)],
    ) {
        let first = self.first_body();
        for (group, held) in self.touching_groups(events, touched, world.parted_pairs()) {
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
                // What only hangs from the others has nothing to do with it.
                let payers: Vec<usize> = (group.iter().copied())
                    .filter(|&index| touches(&events[..touched], first + index))
                    .collect();
                let kinetic: f64 = payers
                    .iter()
                    .map(|&index| self.movers[index].kinetic(&world.bodies()[first + index]))
                    .sum();
                let paid = debt.min(PAYBACK * kinetic);
                if paid > 0.0 {
                    let factor = (1.0 - paid / kinetic).sqrt();
                    for &index in &payers {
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
    /// whether the floor or a resting object holds each group. What a hinge holds
    /// together belongs together, but only the first `touched` events are contacts.
    /// The `parted` pairs were only moved apart.
    fn touching_groups(
        &self,
        events: &[ContactEvent],
        touched: usize,
        parted: &[[usize; 2]],
    ) -> Vec<(Vec<usize>, bool)> {
        let first = self.first_body();
        let fixed = |body: usize| body < first || self.movers[body - first].at_rest;
        let pairs: Vec<[usize; 2]> = (events.iter().map(|event| event.point.bodies))
            .chain(parted.iter().copied())
            .collect();
        let mut left: BTreeSet<usize> = (pairs[..touched].iter().chain(parted))
            .flatten()
            .copied()
            .filter(|&body| !fixed(body))
            .collect();
        let mut groups = Vec::new();
        while let Some(body) = left.pop_first() {
            let mut group = vec![body];
            let mut held = false;
            let mut next = 0;
            while next < group.len() {
                for &[a, b] in &pairs {
                    let other = match group[next] {
                        body if body == a => b,
                        body if body == b => a,
                        _ => continue,
                    };
                    held |= fixed(other);
                    left.remove(&other);
                    if !fixed(other) && !group.contains(&other) {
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

    /// Pairs that should bounce, but may be unable to: those with something on a
    /// hinge, or `all`.
    fn may_wedge(&self, events: &[ContactEvent], all: bool) -> BTreeSet<[usize; 2]> {
        let hangs = |body: usize| self.mover_of(body).is_some_and(|index| self.hangs(index));
        events
            .iter()
            .map(|event| &event.point)
            .filter(|point| point.closing_speed() > self.rest_speed)
            .map(|point| point.bodies)
            .filter(|bodies| all || bodies.iter().any(|&body| hangs(body)))
            .collect()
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

    /// An object at rest that something else has touched, or that a hinge pulls
    /// over or away.
    fn woken(&self, events: &[ContactEvent], touched: usize, step: f64) -> Option<usize> {
        let resting = |events: &[ContactEvent]| -> Vec<usize> {
            let bodies = events.iter().flat_map(|event| event.point.bodies);
            bodies
                .filter_map(|body| self.mover_of(body))
                .filter(|&index| self.movers[index].at_rest)
                .collect()
        };
        let (contacts, pulls) = events.split_at(touched);
        let pulled = || resting(pulls).into_iter();
        (resting(contacts).first().copied())
            .or_else(|| pulled().find(|&index| self.support(index, pulls, step).is_none()))
    }

    fn wake(&mut self, index: usize) {
        self.movers[index].at_rest = false;
        self.movers[index].still.1 = self.time;
        self.hold(index, false);
    }

    fn come_to_rest(&mut self, index: usize) -> Result<(), BlockError> {
        let mut left = self.movers[index].kinetic(self.body(index));
        self.hold(index, true);
        if self.hangs(index) {
            // It may have shivered in the last step, and what hangs on it with it.
            let before = self.kinetic();
            self.world.match_pins().map_err(BlockError::Solver)?;
            left += before - self.kinetic();
        }
        let mover = &mut self.movers[index];
        let repaid = left.min(mover.debt);
        mover.debt -= repaid;
        self.ledger.lost_in_contact += left - repaid;
        mover.at_rest = true;
        Ok(())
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
    ///
    /// A hinge adds its pull to the weight; see [`Self::support`]. `touched` is the
    /// number of contacts among the events.
    fn can_rest(
        &self,
        index: usize,
        events: &[ContactEvent],
        touched: usize,
        step: f64,
    ) -> Result<bool, BlockError> {
        let Some(floor) = &self.floor else {
            return Ok(false);
        };
        let (mover, body) = (&self.movers[index], self.body(index));
        let mut on_floor = false;
        for event in &events[..touched] {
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
        if self.hangs(index) {
            return Ok(self.support(index, &events[touched..], step).is_some());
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
        let ground = library.materials.get(&floor.material).unwrap().clone();
        let gravity = [0.0, 0.0, -9.81];
        let mut motion = Motion::new(gravity, Some(floor), Some(ground), surfaces, 1e-3, None);
        for k in 0..3 {
            let ball = Shape::Sphere { radius: 0.1 };
            let ball = Piece::new(ball, "structural_steel", &library).unwrap();
            let mut start = State::at([f64::from(k), 0.0, 1.0], 293.15);
            start.velocity = [1.0, 0.0, 0.0];
            motion.add(&Object::from(ball), &start).unwrap();
        }
        // Body 0 is the floor. The second ball leans on the first.
        let events = [touch([0, 1]), touch([1, 2])];
        assert_eq!(
            motion.touching_groups(&events, 2, &[]),
            [(vec![0, 1], true)]
        );
        // It still belongs to it if the solver only had to take the two apart.
        let groups = motion.touching_groups(&events[..1], 1, &[[1, 2]]);
        assert_eq!(groups, [(vec![0, 1], true)]);
        let free = [touch([2, 3])];
        assert_eq!(motion.touching_groups(&free, 1, &[]), [(vec![1, 2], false)]);

        let speed = |world: &World, body: usize| world.bodies()[body].velocity[0];
        for mover in &mut motion.movers {
            mover.debt = 1e-3;
        }
        let mut world = motion.world.clone();
        motion.settle_energy(&mut world, &free, 1, &mut []);
        assert!((1..=3).all(|body| speed(&world, body) == 1.0));
        motion.settle_energy(&mut world, &events, 2, &mut []);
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
