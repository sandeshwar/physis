//! Metal bars that bend for good.
//!
//! [`crate::swing::flow`] works out where a bar yields, how far it bends there and
//! what energy that takes. Here the object gets its new shape at once, as it
//! gives way at once in a break: a bend takes far less time than the motion
//! between two hits. The object stays one rigid object with the same mass and
//! momentum.

use physis_sim::contact::ContactEvent;

use super::breaking::{Blow, Failed, Split};
use super::{Motion, Mover, arms, frame, height, rubbed, settle_hits};
use crate::inside::{Force, Site, Strain};
use crate::object::Fragment;
use crate::report::{Bend, Failure, Hit};
use crate::swing::{self, Drive, Flow, Press};
use crate::vector::{Place, Vector, add, cross, dot, multiply, norm, rotate, scale, solve, sub};
use crate::vector::{turn_of, turned, unrotate};

/// Something that seems this many times as heavy as what it hits does not give
/// way.
const HEAVY: f64 = 1e6;

/// How far a steady load sinks before the object gets its new shape, as a part of
/// the object's reach and, for small ones, of the bounce tolerance. The load then
/// falls after it and stops there, so it sinks in steps and not ever faster as in
/// reality. Where it comes to rest is the same.
const SINKS: f64 = 0.05;
const SINKS_AT_LEAST: f64 = 4.0;

/// Steady forces on an object as presses. What pushes with gravity rests on the
/// object, and sinks with the mass that weighs as much. What pushes against it
/// holds the object up. Forces that do neither are left out. The list has the forces
/// of many steps, so those within `near` metres of each other count as one.
fn resting(forces: &[Force], gravity: Vector, near: f64) -> Vec<Press> {
    let mut places: Vec<Force> = Vec::new();
    for force in forces {
        let same = places.iter_mut().find(|known| {
            known.part == force.part
                && norm(sub(known.at, force.at)) < near
                && dot(known.force, force.force) > 0.0
        });
        if let Some(known) = same {
            let (old, new) = (norm(known.force), norm(force.force));
            let shift = scale(sub(force.at, known.at), new / (old + new));
            known.at = add(known.at, shift);
            known.force = add(known.force, force.force);
        } else {
            places.push(*force);
        }
    }
    let press = |force: &Force| {
        let size = norm(force.force);
        let along = scale(force.force, 1.0 / size);
        let down = dot(along, gravity);
        (size > 0.0 && down != 0.0).then_some(Press {
            part: force.part,
            at: force.at,
            along,
            mass: if down > 0.0 {
                size / down
            } else {
                f64::INFINITY
            },
            speed: 0.0,
            stiffness: f64::INFINITY,
            force: size,
            gain: (-down).max(0.0),
        })
    };
    places.iter().filter_map(press).collect()
}

/// What gives way first.
pub(super) enum Verdict {
    Breaks(Failed),
    Bends(Vec<Bending>),
}

/// An object that bends for good.
pub(super) struct Bending {
    pub index: usize,
    /// Its highest load if it stayed elastic.
    pub strain: Strain,
    pub flow: Flow,
    pub time: f64,
    /// Number of the hit, or `None` for a lasting load.
    pub hit: Option<usize>,
}

impl Verdict {
    pub fn time(&self) -> f64 {
        match self {
            Self::Breaks(failed) => failed.time,
            Self::Bends(bends) => bends[0].time,
        }
    }
}

impl Motion {
    /// How an object bends under these forces, if a whole section of it yields.
    /// Turns that move nothing by more than the bounce tolerance are left out.
    pub(super) fn flow(&self, index: usize, push: Drive<'_>) -> Option<Flow> {
        let mover = &self.movers[index];
        // Two hinges fix the distance between two places of the object.
        if self.hinges_on(index) > 1 {
            return None;
        }
        let object = &mover.object;
        let mut flow = swing::flow(object, &mover.strength, push)?;
        (flow.turns).retain(|turn| norm(turn.by) * object.lever(turn.site) > self.rebound_height);
        Some(flow)
    }

    /// How an object bends under steady forces, which are given along its own axes.
    pub(super) fn sag(&self, index: usize, forces: &[Force]) -> Option<Flow> {
        let body = self.body(index);
        let gravity = unrotate(body.orientation, self.world.gravity);
        let presses = resting(forces, gravity, self.rebound_height);
        let least = SINKS_AT_LEAST * self.rebound_height;
        let sinks = least.max(SINKS * self.movers[index].reach);
        let flow = self.flow(index, Drive::Steady(&presses, sinks))?;
        // The weight gives that energy by sinking.
        (!flow.turns.is_empty()).then_some(Flow {
            energy: 0.0,
            ..flow
        })
    }

    /// What pushes on an object at the moment of a hit. `stiff` is the stiffness of
    /// each contact that bounces, by the number of its event; the others count as
    /// stiff as the stiffest.
    pub(super) fn presses(
        &self,
        index: usize,
        events: &[ContactEvent],
        blow: &Blow,
        place: &Place,
    ) -> Vec<Press> {
        let own = self.first_body() + index;
        let after = self.pushed(events, blow.time, 1.0);
        let before = self.pushed(events, blow.time, 0.0);
        let stiffest = blow.stiff.iter().map(|known| known.1).fold(0.0, f64::max);
        let press = |&(number, _): &(usize, Vector)| {
            let event = &events[number];
            let [a, b] = event.point.bodies;
            let (sign, other) = match own {
                own if own == a => (1.0, b),
                own if own == b => (-1.0, a),
                _ => return None,
            };
            let size = norm(event.impulse);
            if size <= 0.0 {
                return None;
            }
            let along = scale(event.impulse, sign / size);
            let at = event.point.position;
            // How much the other one gives way tells its mass.
            let gives = self.mover_of(other).map_or(0.0, |index| {
                let now = self.body(index);
                let motion = [now.velocity, now.angular_velocity];
                let speed = |motions: &[Option<[Vector; 2]>]| {
                    let [velocity, spin] = motions[index].unwrap_or(motion);
                    dot(add(velocity, cross(spin, sub(at, now.position))), along)
                };
                speed(&before) - speed(&after)
            });
            let mass = if gives > 0.0 {
                size / gives
            } else {
                f64::INFINITY
            };
            let inside = place.inward(at);
            let object = &self.movers[index].object;
            let known = blow.stiff.iter().find(|known| known.0 == number);
            Some(Press {
                part: object.nearest(inside),
                at: inside,
                along: unrotate(place.orientation, along),
                mass: if mass > HEAVY * self.movers[index].mass {
                    f64::INFINITY
                } else {
                    mass
                },
                speed: -sign * dot(event.point.velocity, along),
                stiffness: known.map_or(stiffest, |known| known.1),
                force: 0.0,
                gain: 0.0,
            })
        };
        blow.forces.iter().filter_map(press).collect()
    }

    /// Let a hit happen that bends something. It takes the energy for that from
    /// the motion: first what the hit loses anyway, and then from its bounce.
    pub(super) fn bend_in_hit(
        &mut self,
        mut bends: Vec<Bending>,
        events: &[ContactEvent],
        hits: Vec<(usize, Hit)>,
    ) {
        let time = bends[0].time;
        let before = self.kinetic();
        let cost = self.cost(events, time, bends[0].index);
        let wanted: f64 = bends.iter().map(|bend| bend.flow.energy).sum();
        // The force is an estimate that errs on the large side, so it can ask for
        // more than the hit has.
        let share = (cost.most().0 / wanted).clamp(0.0, 1.0);
        let passed = cost.paying(1.0, share * wanted);
        let pushed = self.pushed(events, time, passed);
        for (index, motion) in pushed.into_iter().enumerate() {
            self.set_motion(index, motion);
        }

        let (mut now, mut earlier): (Vec<_>, Vec<_>) = (hits.into_iter())
            .filter(|(_, hit)| hit.time <= time)
            .partition(|(_, hit)| hit.time == time);
        let mut lost = before - self.kinetic();
        for event in events.iter().filter(|event| event.time < time) {
            lost -= event.energy_lost;
            if earlier.iter().all(|(_, hit)| hit.time != event.time) {
                self.ledger.lost_in_contact += rubbed(event);
            }
        }
        self.ledger.lost_in_hits += settle_hits(&mut earlier, events, &|_| true);
        let bent = (share * wanted).min(lost.max(0.0));
        let rest = (lost - bent).max(0.0);
        self.ledger.lost_in_bends += bent;
        self.ledger.lost_in_hits += rest;
        let names: Vec<[String; 2]> = now.iter().map(|(_, hit)| hit.between.clone()).collect();
        let impulse: f64 = now.iter().map(|(_, hit)| hit.impulse).sum();
        for (_, hit) in &mut now {
            hit.energy_lost = rest * hit.impulse / impulse;
            hit.impulse *= passed;
            hit.restitution = (passed * (1.0 + hit.restitution) - 1.0).max(0.0);
        }
        // The list of hits is in order of time, so the numbers still fit.
        let count = earlier.len();
        self.hits
            .extend(earlier.into_iter().chain(now).map(|(_, hit)| hit));
        for bend in &mut bends {
            let hit = bend.hit.and_then(|number| number.checked_sub(count));
            let hit = hit.and_then(|number| names.get(number)).cloned();
            for turn in &mut bend.flow.turns {
                turn.by = scale(turn.by, share);
            }
            bend.flow.energy *= if wanted > 0.0 { bent / wanted } else { 0.0 };
            self.bend(bend, hit);
        }
    }

    /// Give an object its bent shape.
    pub(super) fn bend(&mut self, bend: &Bending, hit: Option<[String; 2]>) {
        let index = bend.index;
        let all: f64 = bend.flow.turns.iter().map(|turn| norm(turn.by)).sum();
        for turn in &bend.flow.turns {
            let strain = Strain {
                site: turn.site,
                ..bend.strain
            };
            self.note_strength(index, &strain, false);
            let angle = norm(turn.by);
            self.bends.push(Bend {
                load: self.load(index, &strain, bend.time),
                at: match turn.site {
                    Site::Cut { axis, at, .. } => {
                        let mut point = [0.0; 3];
                        point[axis] = at;
                        Some(point)
                    }
                    _ => None,
                },
                angle,
                hit: hit.clone(),
                energy: bend.flow.energy * angle / all,
            });
        }
        let fragment = self.movers[index].object.bent(&bend.flow.turns);
        let before = self.kinetic() + self.potential();
        self.reshape(index, &fragment);
        // A new shape stores the same momentum with another energy, and it can
        // stand higher or lower.
        self.ledger.lost_in_bends += before - self.kinetic() - self.potential();
        for other in 0..self.movers.len() {
            if self.movers[other].at_rest {
                self.wake(other);
            }
        }
        self.broke.push(Split {
            index,
            fragments: vec![fragment],
        });
    }

    /// Swap an object for the same one in another shape, with the same momentum.
    /// What a hinge holds stays where it is, and otherwise the balance point and,
    /// on average, the direction do.
    fn reshape(&mut self, index: usize, fragment: &Fragment) {
        let old = self.movers[index].clone();
        let body = self.body(index).clone();
        let place = frame(&body, old.balance);
        let hinges = self.hinge_places();
        let (mut mover, mut new) =
            Mover::new(fragment.object.clone(), self.air).expect("a bent object is a sound object");
        // Where each part is in the old and in the new shape.
        let parts = fragment.object.parts().iter().zip(&fragment.from);
        let moves: Vec<(Place, Place, usize)> = parts
            .map(|(part, (from, inner))| {
                let was = old.object.parts()[*from].place.hold(inner);
                (was, part.place, *from)
            })
            .collect();
        let hinge = (self.hinges.iter().zip(&hinges))
            .find(|(hinge, _)| hinge.sides.contains(&Some(index)))
            .map(|(_, (at, _))| place.inward(*at));
        // How the new coordinates lie in the old ones.
        let inside = if let Some(at) = hinge {
            let parts = fragment.object.parts().iter().zip(&moves);
            let near = parts.min_by(|(a, (was, ..)), (b, (other, ..))| {
                let gap = |shape: crate::Shape, place: &Place| shape.distance(place.inward(at));
                gap(a.piece.shape(), was).total_cmp(&gap(b.piece.shape(), other))
            });
            let (_, (was, now, _)) = near.expect("an object has a piece");
            let back = unrotate(now.orientation, scale(now.position, -1.0));
            let [w, x, y, z] = now.orientation;
            was.hold(&Place {
                position: back,
                orientation: [w, -x, -y, -z],
            })
        } else {
            let mut twist = [0.0; 3];
            for ((was, now, _), part) in moves.iter().zip(fragment.object.parts()) {
                let arm = sub(was.position, old.balance);
                let shift = sub(
                    sub(now.position, mover.balance),
                    sub(was.position, old.balance),
                );
                let [w, x, y, z] = was.orientation;
                let turn = turn_of(multiply(now.orientation, [w, -x, -y, -z]));
                let own = unrotate(was.orientation, turn);
                let inertia = part.piece.inertia();
                let own = [0, 1, 2].map(|k| inertia[k] * own[k]);
                let shifted = cross(arm, scale(shift, part.piece.mass()));
                twist = add(twist, add(shifted, rotate(was.orientation, own)));
            }
            let back = scale(solve(fragment.object.inertia(), twist), -1.0);
            let orientation = turned(back);
            Place {
                position: sub(old.balance, rotate(orientation, mover.balance)),
                orientation,
            }
        };
        let lies = place.hold(&inside);
        new.position = lies.outward(mover.balance);
        new.orientation = lies.orientation;
        let spin = unrotate(body.orientation, body.angular_velocity);
        let momentum = match &old.tensor {
            Some(tensor) => rotate(body.orientation, tensor.momentum(spin)),
            None => scale(body.angular_velocity, old.ball_inertia),
        };
        let own = unrotate(new.orientation, momentum);
        new.angular_velocity = rotate(new.orientation, solve(fragment.object.inertia(), own));
        new.velocity = body.velocity;
        if let Some(floor) = &self.floor {
            // The floor keeps what bends from sinking in.
            let lowest = |mover: &Mover, body| -> f64 {
                arms(mover, body, floor.normal)
                    .into_iter()
                    .map(|arm| height(floor, add(body.position, arm)))
                    .fold(f64::INFINITY, f64::min)
            };
            let deep = lowest(&old, &body).min(0.0) - lowest(&mover, &new);
            if deep > 0.0 && hinge.is_none() {
                new.position = add(new.position, scale(floor.normal, deep));
            }
        }
        mover.top_speed = old.top_speed;
        mover.touched = old.touched;
        mover.debt = old.debt;
        mover.still = (super::place_of(&new), self.time);
        mover.no_force.clone_from(&old.no_force);
        self.movers[index] = mover;
        if let Some(slot) = self.world.body_mut(self.first_body() + index) {
            *slot = new;
        }
        if !hinges.is_empty() {
            self.rehang(
                index,
                &lies,
                std::slice::from_ref(fragment),
                [index; 2],
                &hinges,
            );
            if hinge.is_some() {
                // The same momentum moves the place of the hinge differently now.
                let _ = self.world.match_pins();
            }
        }
    }

    /// The highest load at which a metal would bend, if it reaches its strength.
    pub(super) fn yielding(strains: impl Iterator<Item = Strain>) -> Option<Strain> {
        strains
            .filter(|strain| strain.failure == Failure::Bends && strain.share >= 1.0)
            .max_by(|a, b| a.share.total_cmp(&b.share))
    }

    fn set_motion(&mut self, index: usize, motion: Option<[Vector; 2]>) {
        let Some([velocity, spin]) = motion else {
            return;
        };
        let number = self.first_body() + index;
        if let Some(body) = self.world.body_mut(number) {
            body.velocity = velocity;
            body.angular_velocity = spin;
        }
        self.movers[index].touched = true;
    }
}
