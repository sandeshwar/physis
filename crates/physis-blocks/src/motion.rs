//! Moves one piece with the rigid contact solver.
//!
//! The solver takes fixed friction and bounce values. This module picks them
//! for each short step from what is about to happen: how fast the piece will
//! hit the floor, and whether it slides or grips. It also keeps the energy
//! record.

use physis_materials::pairs::PairProperty;
use physis_sim::contact::{Body, InertiaTensor, PairMaterial, World};

use crate::report::Hit;
use crate::surfaces::Surfaces;
use crate::vector::{Vector, add, along_surface, cross, dot, norm, rotate, scale, sub, unrotate};
use crate::{BlockError, Piece, State, Surroundings};

/// Longest internal step in seconds.
const LONGEST_STEP: f64 = 1e-3;
/// Largest turn in one internal step, in radians.
const LARGEST_TURN: f64 = 0.05;
/// Sliding slower than this counts as not sliding, in m/s. It is far above the
/// solver's own convergence limit of 1e-12 m/s.
const SLIP: f64 = 1e-6;

const FLOOR: usize = 0;
const PIECE: usize = 1;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ledger {
    pub start: f64,
    pub lost_in_hits: f64,
    pub lost_in_contact: f64,
    /// Energy that contact steps added and later ones have not taken back.
    gained: f64,
}

impl Ledger {
    /// Record the energy lost in a step with contact.
    ///
    /// The solver holds a corner by letting it sink a few micrometres and
    /// lifting it back, often in different steps. Adding up only the losses
    /// would count that over and over, so a loss first repays earlier gains. A
    /// lasting gain is never repaid and shows up as unexplained energy.
    fn lose(&mut self, energy: f64, in_hit: bool) {
        let repaid = energy.min(self.gained);
        self.gained -= repaid;
        let net = energy - repaid;
        if in_hit {
            self.lost_in_hits += net;
        } else {
            self.lost_in_contact += net;
        }
    }
}

#[derive(Clone, Debug)]
struct Ground {
    normal: Vector,
    offset: f64,
    surfaces: Surfaces,
}

#[derive(Clone, Debug)]
pub(crate) struct Motion {
    world: World,
    piece: usize,
    ground: Option<Ground>,
    mass: f64,
    inertia: Vector,
    reach: f64,
    /// Corners of the collision surface; `None` for a sphere.
    corners: Option<Vec<Vector>>,
    /// Bounces that cannot rise higher than this are not computed.
    rebound_height: f64,
    /// Speed at which a perfect bounce would rise that high.
    rest_speed: f64,
    pub time: f64,
    pub ledger: Ledger,
    pub hits: Vec<Hit>,
    pub top_speed: f64,
    pub touched: bool,
    pub at_rest: bool,
}

/// What the floor will meet within the next step.
struct Approach {
    speed: f64,
    slip: f64,
    corner: Vector,
}

/// A step that has been computed but not accepted yet.
struct Trial {
    world: World,
    contacts: usize,
    /// Impulse from the floor in N s.
    impulse: Vector,
}

impl Motion {
    pub fn new(
        piece: &Piece,
        state: &State,
        surroundings: &Surroundings,
        surfaces: Option<Surfaces>,
        rebound_height: f64,
    ) -> Result<Self, BlockError> {
        let gravity = surroundings.gravity;
        let mut world = World::new(gravity);
        let mesh = piece.shape().collision_mesh()?;
        let mut corners = None;
        let mut body = match mesh {
            None => Body::sphere([0.0; 3], piece.shape().reach(), piece.mass()),
            Some(mesh) => {
                corners = Some(mesh.vertices().to_vec());
                let [x, y, z] = piece.inertia();
                let mut body = Body::moving_mesh(mesh, piece.mass());
                body.orientation = state.orientation;
                body.mesh_inertia_tensor =
                    Some(InertiaTensor::new([x, y, z, 0.0, 0.0, 0.0]).map_err(BlockError::Solver)?);
                body
            }
        };
        body.position = state.position;
        body.velocity = state.velocity;
        body.angular_velocity = state.spin;
        let ground = match (&surroundings.floor, surfaces) {
            (Some(floor), Some(surfaces)) => {
                world.add(Body::plane(floor.normal, floor.offset));
                Some(Ground {
                    normal: floor.normal,
                    offset: floor.offset,
                    surfaces,
                })
            }
            _ => None,
        };
        let piece_index = world.add(body);
        let pull = ground
            .as_ref()
            .map_or(0.0, |ground| (-dot(gravity, ground.normal)).max(0.0));
        let mut motion = Self {
            world,
            piece: piece_index,
            ground,
            mass: piece.mass(),
            inertia: piece.inertia(),
            reach: piece.shape().reach(),
            corners,
            rebound_height,
            rest_speed: (2.0 * pull * rebound_height).sqrt(),
            time: 0.0,
            ledger: Ledger::default(),
            hits: Vec::new(),
            top_speed: norm(state.velocity),
            touched: false,
            at_rest: false,
        };
        motion.ledger.start = motion.kinetic() + motion.potential();
        if let Some(gap) = motion.lowest_gap()
            && gap < -1e-9 * motion.reach
        {
            return Err(crate::invalid(format!(
                "the piece starts {} m inside the floor",
                -gap
            )));
        }
        Ok(motion)
    }

    pub fn body(&self) -> &Body {
        &self.world.bodies()[self.piece]
    }

    pub fn surfaces(&self) -> Option<&Surfaces> {
        self.ground.as_ref().map(|ground| &ground.surfaces)
    }

    pub fn surfaces_mut(&mut self) -> Option<&mut Surfaces> {
        self.ground.as_mut().map(|ground| &mut ground.surfaces)
    }

    pub fn kinetic(&self) -> f64 {
        let body = self.body();
        let spin = unrotate(body.orientation, body.angular_velocity);
        let turning: f64 = (0..3).map(|i| self.inertia[i] * spin[i] * spin[i]).sum();
        0.5 * (self.mass * dot(body.velocity, body.velocity) + turning)
    }

    /// Height energy, counted from the origin.
    pub fn potential(&self) -> f64 {
        -self.mass * dot(self.world.gravity, self.body().position)
    }

    /// Move on by `seconds`. On an error the piece stays where it was when the
    /// missing value was needed.
    pub fn advance(&mut self, seconds: f64) -> Result<(), BlockError> {
        let start = self.time;
        let end = start + seconds;
        while self.time < end {
            if self.at_rest {
                break;
            }
            let step = self.step_length().min(end - self.time);
            self.step(step)?;
            let next = self.time + step;
            // The last few steps of a long run may be too short to register.
            self.time = if next > self.time { next } else { end };
        }
        self.time = end;
        Ok(())
    }

    fn step_length(&self) -> f64 {
        let mut step = LONGEST_STEP;
        let pull = norm(self.world.gravity);
        if self.rest_speed > 0.0 {
            // Otherwise the pull of one step would look like a hit.
            step = step.min(0.1 * self.rest_speed / pull);
        }
        let spin = norm(self.body().angular_velocity);
        if spin > 0.0 && self.corners.is_some() {
            step = step.min(LARGEST_TURN / spin);
        }
        step
    }

    fn step(&mut self, step: f64) -> Result<(), BlockError> {
        let before = self.kinetic() + self.potential();
        let Some(approach) = self.approach(step) else {
            // Nothing within reach: a fall needs no friction or bounce. Any
            // energy change here is numerical and stays unexplained.
            self.world = self.attempt(step, 0.0, 0.0)?.world;
            self.top_speed = self.top_speed.max(norm(self.body().velocity));
            return Ok(());
        };
        let hard = approach.speed > self.rest_speed;
        let bounce = match &self.ground {
            Some(ground) if hard => Some(ground.surfaces.restitution(approach.speed)?),
            _ => None,
        };
        let (trial, friction) =
            self.with_friction(step, bounce.as_ref().map_or(0.0, |b| b.value), &approach)?;
        let falling = norm(self.body().velocity) + norm(self.world.gravity) * step;
        self.world = trial.world;
        self.top_speed = self
            .top_speed
            .max(norm(self.body().velocity))
            .max(if trial.contacts > 0 { falling } else { 0.0 });
        if trial.contacts == 0 {
            return Ok(());
        }
        self.touched = true;
        let lost = before - self.kinetic() - self.potential();
        // The corner was only predicted to hit. Check that it was turned back.
        let normal = self.normal();
        let still_closing = -dot(self.velocity_of(approach.corner), normal);
        if let Some(bounce) = bounce
            && still_closing < 0.5 * approach.speed
        {
            self.hits.push(Hit {
                time: self.time,
                speed: approach.speed,
                restitution: bounce.value,
                energy_lost: lost,
            });
            self.ledger.lose(lost, true);
            if let Some(ground) = &mut self.ground {
                ground.surfaces.note(bounce);
            }
        } else {
            self.ledger.lose(lost, false);
        }
        if let (Some(friction), Some(ground)) = (friction, &mut self.ground) {
            ground.surfaces.note(friction);
        }
        if !hard && self.can_rest()? {
            self.come_to_rest();
        }
        Ok(())
    }

    /// Grip or slide: static friction holds until the sideways impulse reaches
    /// its limit, and a surface that slides has kinetic friction.
    fn with_friction(
        &self,
        step: f64,
        bounce: f64,
        approach: &Approach,
    ) -> Result<(Trial, Option<crate::UsedValue>), BlockError> {
        let Some(ground) = &self.ground else {
            return Ok((self.attempt(step, bounce, 0.0)?, None));
        };
        let try_with = |property| -> Result<(Trial, Option<crate::UsedValue>), BlockError> {
            match ground.surfaces.friction(property) {
                Ok(value) => Ok((self.attempt(step, bounce, value.value)?, Some(value))),
                Err(missing) => {
                    // A straight hit on a level floor needs no friction, so a
                    // missing value matters only if a smooth floor would let
                    // the piece slide.
                    let smooth = self.attempt(step, bounce, 0.0)?;
                    let mut after = self.clone();
                    after.world = smooth.world.clone();
                    if after.lowest_slip() <= SLIP {
                        Ok((smooth, None))
                    } else {
                        Err(missing)
                    }
                }
            }
        };
        if approach.slip > SLIP {
            return try_with(PairProperty::KineticFriction);
        }
        let (trial, friction) = try_with(PairProperty::StaticFriction)?;
        let Some(grip) = &friction else {
            return Ok((trial, None));
        };
        let press = dot(trial.impulse, ground.normal);
        let sideways = norm(along_surface(trial.impulse, ground.normal));
        if sideways <= 1e-9 * press {
            // The floor pushed straight up, so friction played no part.
            return Ok((trial, None));
        }
        if sideways >= grip.value * press * (1.0 - 1e-9) {
            return try_with(PairProperty::KineticFriction);
        }
        Ok((trial, friction))
    }

    fn attempt(&self, step: f64, bounce: f64, friction: f64) -> Result<Trial, BlockError> {
        let mut world = self.world.clone();
        if self.ground.is_some() {
            let surface = PairMaterial {
                friction: Some(friction),
                restitution: Some(bounce),
                ..PairMaterial::default()
            };
            // Setting a value clears what the solver remembers of a support.
            if world.pair_material(FLOOR, PIECE) != Some(surface) {
                world
                    .set_pair_material(FLOOR, PIECE, surface)
                    .map_err(BlockError::Solver)?;
            }
        }
        let contacts = world.step(step).map_err(BlockError::Solver)?.contacts;
        let warnings = world.solver_stats().warnings();
        if !warnings.is_empty() {
            return Err(BlockError::Solver(warnings.join("; ")));
        }
        let change = sub(world.bodies()[self.piece].velocity, self.body().velocity);
        let from_floor = sub(change, scale(world.gravity, step));
        Ok(Trial {
            world,
            contacts,
            impulse: scale(from_floor, self.mass),
        })
    }

    fn normal(&self) -> Vector {
        self.ground.as_ref().map_or([0.0; 3], |g| g.normal)
    }

    /// Corners relative to the balance point, turned to where they are now.
    fn arms(&self) -> Vec<Vector> {
        match &self.corners {
            None => vec![scale(self.normal(), -self.reach)],
            Some(corners) => {
                let orientation = self.body().orientation;
                corners.iter().map(|&c| rotate(orientation, c)).collect()
            }
        }
    }

    /// Velocity of a corner given in the coordinates of [`Approach::corner`].
    fn velocity_of(&self, corner: Vector) -> Vector {
        let body = self.body();
        let arm = if self.corners.is_some() {
            rotate(body.orientation, corner)
        } else {
            corner
        };
        add(body.velocity, cross(body.angular_velocity, arm))
    }

    fn gap(&self, ground: &Ground, arm: Vector) -> f64 {
        dot(add(self.body().position, arm), ground.normal) - ground.offset
    }

    fn lowest(&self) -> Option<(f64, Vector)> {
        let ground = self.ground.as_ref()?;
        self.arms()
            .into_iter()
            .map(|arm| (self.gap(ground, arm), arm))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn lowest_gap(&self) -> Option<f64> {
        self.lowest().map(|(gap, _)| gap)
    }

    /// Sliding speed at the lowest corner.
    fn lowest_slip(&self) -> f64 {
        let Some((_, arm)) = self.lowest() else {
            return 0.0;
        };
        let body = self.body();
        let velocity = add(body.velocity, cross(body.angular_velocity, arm));
        norm(along_surface(velocity, self.normal()))
    }

    /// The fastest corner that can reach the floor within the step.
    fn approach(&self, step: f64) -> Option<Approach> {
        let ground = self.ground.as_ref()?;
        let body = self.body();
        let spin = norm(body.angular_velocity);
        let pull = (-dot(self.world.gravity, ground.normal)).max(0.0);
        // Turning bends a corner's path. Twice the inward acceleration bounds
        // that and the change of the spin itself.
        let bend = if self.corners.is_some() {
            2.0 * spin * spin * self.reach
        } else {
            0.0
        };
        let mut fastest: Option<Approach> = None;
        for (index, arm) in self.arms().into_iter().enumerate() {
            let gap = self.gap(ground, arm);
            let velocity = add(body.velocity, cross(body.angular_velocity, arm));
            let rising = dot(velocity, ground.normal);
            let lowest = gap + rising.min(0.0) * step - 0.5 * (pull + bend) * step * step;
            if lowest > 0.0 {
                continue;
            }
            let speed = rising.min(0.0).hypot((2.0 * pull * gap.max(0.0)).sqrt());
            if fastest.as_ref().is_none_or(|f| speed > f.speed) {
                fastest = Some(Approach {
                    speed,
                    slip: norm(along_surface(velocity, ground.normal)),
                    corner: self.corners.as_ref().map_or(arm, |corners| corners[index]),
                });
            }
        }
        fastest
    }

    /// Whether the piece has stopped for good: its energy could not lift it by
    /// an eighth of the bounce tolerance, corners no higher than that surround
    /// the line of its weight, and it has enough grip to stay there.
    ///
    /// Without this, a resting box would keep shivering, because the solver
    /// holds it at one point at a time.
    fn can_rest(&self) -> Result<bool, BlockError> {
        let Some(ground) = &self.ground else {
            return Ok(false);
        };
        let gravity = self.world.gravity;
        let pull = -dot(gravity, ground.normal);
        if pull <= 0.0 {
            return Ok(false);
        }
        let near = self.rebound_height / 8.0;
        if self.kinetic() > self.mass * pull * near {
            return Ok(false);
        }
        let sideways = norm(along_surface(gravity, ground.normal));
        if self.corners.is_none() {
            // A ball stands on one point, so it stays only on a level floor.
            return Ok(sideways == 0.0 && self.kinetic() == 0.0);
        }
        // Corners relative to where the line of the weight meets the floor.
        let foot = scale(gravity, self.gap(ground, [0.0; 3]) / pull);
        let supports: Vec<Vector> = self
            .arms()
            .into_iter()
            .filter(|&arm| self.gap(ground, arm) <= near)
            .map(|arm| sub(arm, foot))
            .collect();
        if !surround(&supports, ground.normal) {
            return Ok(false);
        }
        if sideways > 0.0 {
            let grip = ground.surfaces.friction(PairProperty::StaticFriction)?;
            return Ok(sideways <= grip.value * pull);
        }
        Ok(true)
    }

    fn come_to_rest(&mut self) {
        self.ledger.lose(self.kinetic(), false);
        if let Some(body) = self.world.body_mut(self.piece) {
            body.velocity = [0.0; 3];
            body.angular_velocity = [0.0; 3];
        }
        self.at_rest = true;
    }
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

    #[test]
    fn only_a_lasting_gain_is_left_unexplained() {
        let mut ledger = Ledger::default();
        for _ in 0..1000 {
            ledger.lose(-1.0, false);
            ledger.lose(1.0, false);
        }
        assert_eq!((ledger.lost_in_contact, ledger.gained), (0.0, 0.0));
        ledger.lose(-3.0, true);
        ledger.lose(1.0, false);
        assert_eq!((ledger.lost_in_hits, ledger.lost_in_contact), (0.0, 0.0));
        assert_eq!(ledger.gained, 2.0);
        ledger.lose(5.0, true);
        assert_eq!((ledger.lost_in_hits, ledger.gained), (3.0, 0.0));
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
