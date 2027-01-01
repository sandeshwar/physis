//! Hinges between objects, and what they carry.
//!
//! The solver holds both ends of the pin. Its pushes join the contacts of a step
//! as if something touched there, so they count in the loads of each object, and
//! in a hit the hinge passes its part on.

use physis_sim::contact::{ContactEvent, ContactPoint, PinPush};

use super::{Motion, arms, frame, height, surround};
use crate::object::{Fragment, Object};
use crate::report::Hanging;
use crate::scene::Hinge;
use crate::vector::{
    Place, Vector, add, along_surface, cross, dot, norm, rotate, scale, sub, unrotate,
};
use crate::{BlockError, PairProperty, invalid};

/// Speed in m/s at which the two sides of a hinge may move apart at the start.
const FITS: f64 = 1e-9;
/// Time in s over which the force of a hinge is averaged.
const WINDOW: f64 = 0.05;

#[derive(Clone, Debug)]
pub(super) struct Swivel {
    /// Numbers of the objects, or `None` for the ground, which comes first.
    pub sides: [Option<usize>; 2],
    /// Middle and direction in the coordinates of the second side.
    at: Vector,
    axis: Vector,
    length: f64,
    /// Impulse on the second side and time since the last check.
    pull: (Vector, f64),
    /// Highest force so far in N, and when.
    most: (f64, f64),
}

/// What a pin did, written as a contact that neither slides nor bounces. `None` for
/// a push so weak that its square vanishes: it has no direction, and does nothing.
pub(super) fn as_contact(push: &PinPush) -> Option<ContactEvent> {
    let size = norm(push.impulse);
    (size > f64::MIN_POSITIVE.sqrt()).then(|| ContactEvent {
        point: ContactPoint {
            bodies: push.bodies,
            position: push.position,
            normal: scale(push.impulse, 1.0 / size),
            velocity: [0.0; 3],
            kick: [0.0; 3],
            spin: [0.0; 3],
        },
        time: push.time,
        impulse: push.impulse,
        velocity_after: [0.0; 3],
        energy_lost: 0.0,
    })
}

/// Distance from a point in an object's coordinates to its nearest piece.
fn away(object: &Object, point: Vector) -> f64 {
    let parts = object.parts().iter();
    parts
        .map(|part| part.piece.shape().distance(part.place.inward(point)))
        .fold(f64::INFINITY, f64::min)
}

impl Motion {
    /// Hang an object from another one or from the ground.
    pub fn hinge(
        &mut self,
        index: usize,
        base: Option<usize>,
        hinge: &Hinge,
    ) -> Result<(), BlockError> {
        let size = norm(hinge.axis);
        let fine = hinge.at.iter().all(|x| x.is_finite())
            && hinge.length.is_finite()
            && hinge.length > 0.0
            && size.is_finite()
            && size > 0.0;
        if !fine {
            return Err(invalid(
                "a hinge needs a finite place, a direction, and a length above zero",
            ));
        }
        if base.is_none() && self.floor.is_none() {
            return Err(invalid(
                "a hinge needs another object or a floor to hold it",
            ));
        }
        for side in [Some(index), base].into_iter().flatten() {
            let mover = &self.movers[side];
            let name = mover.object.name();
            if mover.corners.is_none() {
                return Err(invalid(format!(
                    "{name} is a ball, whose turning is not followed, so it cannot have a hinge"
                )));
            }
            let gap = away(
                &mover.object,
                frame(self.body(side), mover.balance).inward(hinge.at),
            );
            if gap > hinge.length {
                return Err(invalid(format!(
                    "the hinge is {gap} m away from {name}, farther than its own length of {} m",
                    hinge.length
                )));
            }
        }
        let mut sides = [base, Some(index)];
        sides.sort_unstable();
        let holder = self.holder(sides);
        self.hinges.push(Swivel {
            sides,
            at: holder.inward(hinge.at),
            axis: unrotate(holder.orientation, scale(hinge.axis, 1.0 / size)),
            length: hinge.length,
            pull: ([0.0; 3], 0.0),
            most: (0.0, 0.0),
        });
        let before = self.world.clone();
        let result = self.hang();
        let apart = self.world.pin_mismatch();
        let result = match result {
            Ok(()) if apart > FITS => Err(invalid(format!(
                "the two sides of the hinge move apart at {apart:.3e} m/s at the start"
            ))),
            result => result,
        };
        if result.is_err() {
            self.hinges.pop();
            self.world = before;
        }
        result
    }

    /// Whether a hinge holds this object.
    pub fn hangs(&self, index: usize) -> bool {
        self.hinges_on(index) > 0
    }

    /// How many hinges hold this object.
    pub fn hinges_on(&self, index: usize) -> usize {
        let own = |hinge: &&Swivel| hinge.sides.contains(&Some(index));
        self.hinges.iter().filter(own).count()
    }

    /// Where the second side of a hinge is, which is always an object.
    fn holder(&self, sides: [Option<usize>; 2]) -> Place {
        let index = sides[1].expect("the ground comes first");
        self.place(index)
    }

    /// Give the solver all hinges anew.
    fn hang(&mut self) -> Result<(), BlockError> {
        self.world.clear_pins();
        for number in 0..self.hinges.len() {
            let hinge = &self.hinges[number];
            let holder = self.holder(hinge.sides);
            let bodies = hinge
                .sides
                .map(|side| side.map_or(0, |index| index + self.first_body()));
            self.world
                .add_hinge(
                    bodies[0],
                    bodies[1],
                    holder.outward(hinge.at),
                    rotate(holder.orientation, hinge.axis),
                    hinge.length,
                )
                .map_err(BlockError::Solver)?;
        }
        Ok(())
    }

    /// Hand the hinges of a broken object to the part that is nearest. `numbers`
    /// are those of its parts, and `places` where each hinge was before.
    pub(super) fn rehang(
        &mut self,
        index: usize,
        whole: &Place,
        fragments: &[Fragment],
        numbers: [usize; 2],
        places: &[(Vector, Vector)],
    ) {
        if self.hinges.is_empty() {
            return;
        }
        for (number, &(at, axis)) in places.iter().enumerate() {
            // The parts keep the coordinates of the whole.
            let local = whole.inward(at);
            let far = |k: usize| away(&fragments[k].object, local);
            let nearest = usize::from(fragments.len() > 1 && far(1) < far(0));
            let mut sides = self.hinges[number].sides;
            for side in sides.iter_mut().filter(|side| **side == Some(index)) {
                *side = Some(numbers[nearest]);
            }
            sides.sort_unstable();
            let holder = self.holder(sides);
            let hinge = &mut self.hinges[number];
            hinge.sides = sides;
            hinge.at = holder.inward(at);
            hinge.axis = unrotate(holder.orientation, axis);
            hinge.pull = ([0.0; 3], 0.0);
        }
        self.hang().expect("a part of an object can have its hinge");
    }

    /// Middle and direction of each hinge in the world.
    pub(super) fn hinge_places(&self) -> Vec<(Vector, Vector)> {
        let place = |hinge: &Swivel| {
            let holder = self.holder(hinge.sides);
            (
                holder.outward(hinge.at),
                rotate(holder.orientation, hinge.axis),
            )
        };
        self.hinges.iter().map(place).collect()
    }

    /// Where and how the floor holds an object that stands still while hinges pull
    /// on it, or `None` if it cannot. The force of the floor then acts at one point
    /// between the corners that touch, and friction bears the part along the floor.
    /// `pulls` are what the hinges did in a step of this length.
    pub(super) fn support(
        &self,
        index: usize,
        pulls: &[ContactEvent],
        step: f64,
    ) -> Option<(Vector, Vector)> {
        let floor = self.floor.as_ref()?;
        let (mover, body) = (&self.movers[index], self.body(index));
        let number = self.first_body() + index;
        let mut force = scale(self.world.gravity, mover.mass);
        let mut twist = [0.0; 3];
        for event in pulls {
            let sign = match event.point.bodies {
                [a, _] if a == number => 1.0,
                [_, b] if b == number => -1.0,
                _ => continue,
            };
            let pull = scale(event.impulse, sign / step);
            force = add(force, pull);
            let arm = sub(event.point.position, body.position);
            twist = add(twist, cross(arm, pull));
        }
        let press = -dot(force, floor.normal);
        if press <= 0.0 {
            return None;
        }
        // Around this point, seen from the balance point, nothing tips it over.
        let high = height(floor, body.position);
        let foot = scale(
            sub(scale(force, high), cross(floor.normal, twist)),
            1.0 / press,
        );
        let near = self.rebound_height / 8.0;
        let low: Vec<Vector> = arms(mover, body, floor.normal)
            .into_iter()
            .filter(|&arm| height(floor, add(body.position, arm)) <= near)
            .collect();
        let corners: Vec<Vector> = low.iter().map(|&arm| sub(arm, foot)).collect();
        if !surround(&corners, floor.normal) {
            return None;
        }
        let sideways = norm(along_surface(force, floor.normal));
        let grips = |&arm: &Vector| {
            let (_, material) = mover.piece_at(body, add(body.position, arm));
            let property = PairProperty::StaticFriction;
            let grip = self.surfaces.friction(material, &floor.material, property);
            grip.is_ok_and(|grip| sideways <= grip.value * press)
        };
        low.iter()
            .all(grips)
            .then(|| (add(body.position, foot), scale(force, -1.0)))
    }

    /// Add what the floor does to objects at rest that a hinge pulls on. The
    /// solver keeps them fixed, so it has no contacts for them.
    pub(super) fn bear(&self, events: &mut Vec<ContactEvent>, touched: usize, step: f64) {
        let pulls = events[touched..].to_vec();
        for index in (0..self.movers.len()).filter(|&index| self.movers[index].at_rest) {
            let number = self.first_body() + index;
            if !pulls.iter().any(|pull| pull.point.bodies.contains(&number)) {
                continue;
            }
            if let Some((position, force)) = self.support(index, &pulls, step) {
                events.extend(as_contact(&PinPush {
                    pin: 0,
                    bodies: [0, number],
                    position,
                    impulse: scale(force, -step),
                    time: self.time + step,
                }));
            }
        }
    }

    /// Note what the hinges carried in an accepted step, apart from hits.
    /// `contacts` are the real ones, and `hits` the numbers of those that bounced.
    pub(super) fn weigh_hinges(
        &mut self,
        contacts: &[ContactEvent],
        hits: &[(usize, f64)],
        step: f64,
    ) {
        let first = self.first_body();
        let pushes = self.world.pin_pushes();
        let now = self.time + step;
        for (number, hinge) in self.hinges.iter_mut().enumerate() {
            let body = |side: Option<usize>| side.map(|index| index + first);
            let hit = hits.iter().any(|&(event, _)| {
                let hit = contacts[event].point.bodies;
                hinge
                    .sides
                    .iter()
                    .filter_map(|&side| body(side))
                    .any(|b| hit.contains(&b))
            });
            if hit {
                hinge.pull = ([0.0; 3], 0.0);
                continue;
            }
            // Each hinge has two pins.
            for push in pushes.iter().filter(|push| push.pin / 2 == number) {
                hinge.pull.0 = add(hinge.pull.0, push.impulse);
            }
            hinge.pull.1 += step;
            if hinge.pull.1 >= WINDOW {
                let force = norm(hinge.pull.0) / hinge.pull.1;
                if force > hinge.most.0 {
                    hinge.most = (force, now);
                }
                hinge.pull = ([0.0; 3], 0.0);
            }
        }
    }

    /// The hinges with the highest force on each.
    pub fn hanging(&self) -> Vec<Hanging> {
        let name = |side: Option<usize>| match side {
            Some(index) => self.movers[index].object.name().to_string(),
            None => "floor".to_string(),
        };
        let places = self.hinge_places();
        let hinges = self.hinges.iter().zip(places);
        hinges
            .map(|(hinge, (position, axis))| Hanging {
                between: hinge.sides.map(name),
                position,
                axis,
                force: hinge.most.0,
                time: hinge.most.1,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_push_that_has_died_out_is_no_contact() {
        let push = |impulse: Vector| {
            as_contact(&PinPush {
                pin: 0,
                bodies: [0, 1],
                position: [0.0; 3],
                impulse,
                time: 0.0,
            })
        };
        let contact = push([0.0, 3e-9, 4e-9]).unwrap();
        assert!((contact.point.normal[1] - 0.6).abs() < 1e-15);
        assert!(push([5e-324, 0.0, 1e-323]).is_none());
        let weak = push([1e-153, 0.0, 0.0]).unwrap();
        assert!((weak.point.normal[0] - 1.0).abs() < 1e-9);
    }
}
