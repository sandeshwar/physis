//! Forces during the motion, and what they break.
//!
//! The solver treats a hit as instant. Here its impulse is turned into a force
//! that lasts for a short time, which gives the loads inside each object. If a
//! load passes the strength, the hit is done again: up to the moment the
//! strength is reached the object is whole, and from then on its two parts move
//! on their own. If the energy of the crack is known, the hit must also give that
//! much. Contacts that last are averaged over a short time, because the
//! solver holds an object with many small pushes.
//!
//! Walls of tubes and shards bend where they are hit, which takes force off the
//! hit; see [`crate::walls`].

use std::sync::Arc;

use physis_materials::MaterialRecord;
use physis_sim::contact::{Body, ContactEvent, World};

use super::bending::{Bending, Verdict};
use super::{Motion, Mover, frame, rubbed, settle_hits};
use crate::inside::{self, Force, Site, Strain};
use crate::object::{Fragment, Object};
use crate::press::{self, Law, Partner};
use crate::report::{Break, Failure, Hit, Load, UsedValue};
use crate::shape::CRACK;
use crate::solids::{Solids, Strength};
use crate::swing::{self, Broken, Drive};
use crate::vector::turned;
use crate::vector::{Place, Vector, add, cross, dot, multiply, norm, rotate, scale, sub, unrotate};
use crate::walls::{self, Bounds, Course, Fitted, Push, Spots, Stuff, Wall};
use crate::{BlockError, Shape};

/// Time in s over which lasting contacts are averaged.
const WINDOW: f64 = 0.05;
/// How close in s a step has to come to a hit that breaks something.
const CLOSE: f64 = 1e-7;

/// What has pushed an object lately.
#[derive(Clone, Debug, Default)]
pub(super) struct Window {
    seconds: f64,
    /// Impulses in N s in place of forces.
    pushes: Vec<Force>,
}

/// One object that became two, or that has a crack now.
#[derive(Clone, Debug)]
pub(crate) struct Split {
    /// Number of the object that broke. Its first part keeps the number, and
    /// the second one gets the next free number.
    pub index: usize,
    pub fragments: Vec<Fragment>,
}

/// Forces of all contacts at one moment.
pub(super) struct Blow {
    pub time: f64,
    /// For each event of that moment, its number and force.
    pub forces: Vec<(usize, Vector)>,
    /// The stiffness in N/m of each contact that bounces, by its event.
    pub stiff: Vec<(usize, f64)>,
    /// Duration of the hardest hit on each object, by body.
    hardest: Vec<(usize, f64, f64)>,
    /// What walls feel of the forces.
    bent: Vec<Bent>,
}

/// Forces on a wall that gives way.
struct Bent {
    /// Numbers of the events that are taken together.
    numbers: Vec<usize>,
    body: usize,
    course: Arc<Course>,
    /// Radius of the area that touches at each place, in m.
    patch: f64,
    /// Where the solver sees them, and where they really act.
    corners: Vec<Vector>,
    spots: Spots,
}

/// Cosine of the largest angle between the directions of a flat contact.
const FLAT: f64 = 0.9999;

/// Two bodies, the piece of each that touches, and the numbers of the events.
type Group = ([usize; 2], [Option<usize>; 2], Vec<usize>);

/// Something that reached its strength.
pub(super) struct Failed {
    index: usize,
    strain: Strain,
    /// Part of the push of the hit that has passed by then, and how long after
    /// the start of the hit that is.
    passed: f64,
    after: f64,
    pub time: f64,
    /// Number of the hit, or `None` for a lasting load.
    hit: Option<usize>,
    /// Energy in J that the crack takes from the hit, if it is known.
    energy: Option<f64>,
}

/// Energy of motion in J that is lost when a part `p` of a push has passed:
/// `slope p - bend p²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Cost {
    slope: f64,
    bend: f64,
}

impl Cost {
    fn at(self, part: f64) -> f64 {
        (self.slope - self.bend * part) * part
    }

    /// The most that can be lost, and the part of the push at which it is.
    pub fn most(self) -> (f64, f64) {
        let part = if self.slope <= 0.0 {
            0.0
        } else if self.slope < 2.0 * self.bend {
            0.5 * self.slope / self.bend
        } else {
            1.0
        };
        (self.at(part), part)
    }

    /// The part of the push nearest to `part` at which this much is lost.
    pub fn paying(self, part: f64, energy: f64) -> f64 {
        if energy <= 0.0 || self.at(part) >= energy {
            return part;
        }
        // Between here and the highest loss, which may be earlier, it only grows.
        let (mut short, mut enough) = (part, self.most().1);
        for _ in 0..60 {
            let middle = 0.5 * (short + enough);
            if self.at(middle) >= energy {
                enough = middle;
            } else {
                short = middle;
            }
        }
        enough
    }
}

/// Whether anything in the object can be compared with a strength under a
/// steady load.
fn can_fail(object: &Object) -> bool {
    let bar = |shape: Shape| !inside::bar_axes(shape).is_empty();
    !object.layers().is_empty() || object.pieces().any(|(_, piece)| bar(piece.shape()))
}

impl Mover {
    /// Whether the lasting load has been looked at since the last hit.
    pub(super) fn is_checked(&self) -> bool {
        self.checked || !can_fail(&self.object)
    }
}

/// A contact force along the axes of an object, at its place in the world.
fn push(object: &Object, place: &Place, at: Vector, force: Vector) -> Force {
    let at = place.inward(at);
    Force {
        part: object.nearest(at),
        at,
        force: unrotate(place.orientation, force),
    }
}

/// Where an object is `seconds` later, or earlier if negative.
fn later(body: &Body, balance: Vector, seconds: f64) -> Place {
    let turn = turned(scale(body.angular_velocity, seconds));
    let orientation = multiply(turn, body.orientation);
    let middle = add(body.position, scale(body.velocity, seconds));
    Place {
        position: sub(middle, rotate(orientation, balance)),
        orientation,
    }
}

/// Radius of the area in which surfaces touch at a force, and whether that
/// leaves a dent. An elastic contact touches on half of the area that the shapes
/// would share, as Hertz found for round ones.
fn touching(law: &Law, force: f64) -> (f64, bool) {
    let (area, dented) = law.touching(force);
    let part = if dented { 1.0 } else { 0.5 };
    ((part * area / std::f64::consts::PI).sqrt(), dented)
}

impl Motion {
    /// Tell how warm the pieces of an object are, which decides its strength.
    pub fn set_warmth(&mut self, index: usize, kelvin: Vec<f64>) {
        let object = &self.movers[index].object;
        let strength = Strength {
            pieces: object
                .parts()
                .iter()
                .zip(&kelvin)
                .map(|(part, &kelvin)| self.solids.limits(part.piece.material(), kelvin))
                .collect(),
            layers: object
                .layers()
                .iter()
                .map(|layer| {
                    // The strength must be known on both sides.
                    let [a, b] = layer.pieces.map(|part| kelvin[part]);
                    let glue = |kelvin| self.solids.layer(layer, kelvin);
                    let (first, second) = (glue(a)?, glue(b)?);
                    Ok(if second.value < first.value {
                        second
                    } else {
                        first
                    })
                })
                .collect(),
            kinks: object.layers().iter().map(|layer| layer.kink).collect(),
            moduli: object
                .parts()
                .iter()
                .zip(&kelvin)
                .map(|(part, &kelvin)| {
                    let material = part.piece.material();
                    let modulus = self.solids.value(material, "youngs_modulus", Some(kelvin));
                    modulus.ok().map(|used| used.value)
                })
                .collect(),
            glue_moduli: object
                .layers()
                .iter()
                .map(|layer| {
                    let kelvin = Some(kelvin[layer.pieces[0]]);
                    let material = layer.piece.material();
                    let modulus = self.solids.value(material, "youngs_modulus", kelvin);
                    modulus.ok().map(|used| used.value)
                })
                .collect(),
            poissons: object
                .parts()
                .iter()
                .zip(&kelvin)
                .map(|(part, &kelvin)| {
                    let material = part.piece.material();
                    let ratio = self.solids.value(material, "poisson_ratio", Some(kelvin));
                    ratio.ok().map(|used| used.value)
                })
                .collect(),
            cracks: object
                .parts()
                .iter()
                .zip(&kelvin)
                .map(|(part, &kelvin)| self.solids.cracking(part.piece.material(), kelvin))
                .collect(),
            glue_cracks: object
                .layers()
                .iter()
                .map(|layer| {
                    let [a, b] = layer.pieces.map(|part| kelvin[part]);
                    let crack = |kelvin| self.solids.cracking(layer.piece.material(), kelvin);
                    let (first, second) = (crack(a)?, crack(b)?);
                    Ok(if second.energy < first.energy {
                        second
                    } else {
                        first
                    })
                })
                .collect(),
        };
        let mover = &mut self.movers[index];
        mover.kelvin = kelvin;
        mover.strength = strength;
    }

    pub fn strength(&self, index: usize) -> &Strength {
        &self.movers[index].strength
    }

    pub fn solids_mut(&mut self) -> &mut Solids {
        &mut self.solids
    }

    /// Why the force of a hit on this object could not be worked out.
    pub fn no_force(&self, index: usize) -> Option<&BlockError> {
        self.movers[index].no_force.as_ref()
    }

    /// Where an object was at a moment within a step.
    fn place_at(&self, index: usize, world: &World, time: f64, first: bool, step: f64) -> Place {
        let balance = self.movers[index].balance;
        // Nothing has changed its motion before the first hit or after the last.
        if first {
            later(self.body(index), balance, time - self.time)
        } else {
            let after = &world.bodies()[self.first_body() + index];
            later(after, balance, time - self.time - step)
        }
    }

    /// Work out the force of each hit and look for the first one that breaks
    /// something.
    pub(super) fn judge_hits(
        &mut self,
        world: &World,
        events: &[ContactEvent],
        touched: usize,
        hits: &mut [(usize, Hit)],
        step: f64,
    ) -> Option<Verdict> {
        let mut times: Vec<f64> = hits.iter().map(|(_, hit)| hit.time).collect();
        times.dedup();
        for (k, &time) in times.iter().enumerate() {
            let places: Vec<Place> = (0..self.movers.len())
                .map(|index| self.place_at(index, world, time, k == 0, step))
                .collect();
            let blow = self.blow(events, touched, hits, time, &places);
            let failed = self.judge_blow(events, hits, &blow, &places);
            if failed.is_some() {
                return failed;
            }
        }
        None
    }

    /// Peak forces at one moment. Contacts between the same two pieces press
    /// together, so they share one force. A contact that only passes a hit on
    /// pushes for as long as the hardest hit, and so does a hinge. Only the first
    /// `touched` events are contacts.
    fn blow(
        &mut self,
        events: &[ContactEvent],
        touched: usize,
        hits: &mut [(usize, Hit)],
        time: f64,
        places: &[Place],
    ) -> Blow {
        let first = self.first_body();
        let part_at = |body: usize, at: Vector| {
            body.checked_sub(first)
                .map(|index| self.movers[index].object.nearest(places[index].inward(at)))
        };
        let mut groups: Vec<Group> = Vec::new();
        let mut passed_on = Vec::new();
        for (number, event) in events.iter().enumerate() {
            if event.time != time || event.normal_impulse() <= 0.0 {
                continue;
            }
            if number >= touched {
                passed_on.push(number);
                continue;
            }
            let bodies = event.point.bodies;
            let parts = bodies.map(|body| part_at(body, event.point.position));
            match groups
                .iter_mut()
                .find(|group| group.0 == bodies && group.1 == parts)
            {
                Some(group) => group.2.push(number),
                None => groups.push((bodies, parts, vec![number])),
            }
        }
        let mut blow = Blow {
            time,
            forces: Vec::new(),
            stiff: Vec::new(),
            hardest: Vec::new(),
            bent: Vec::new(),
        };
        let mut per_impulse = 0.0_f64;
        let mut values: Vec<UsedValue> = Vec::new();
        let mut unknown: Vec<(usize, BlockError)> = Vec::new();
        for (bodies, parts, _) in &groups {
            for (body, part) in bodies.iter().zip(parts) {
                if let (Some(index), Some(part)) = (body.checked_sub(first), part) {
                    self.prepare(index, *part);
                }
            }
        }
        for (bodies, parts, numbers) in groups {
            if !hits.iter().any(|(number, _)| numbers.contains(number)) {
                passed_on.extend(numbers);
                continue;
            }
            let sides = [0, 1].map(|k| {
                let index = bodies[k].checked_sub(first)?;
                let part = &self.movers[index].object.parts()[parts[k]?];
                Some((part.piece.shape(), places[index].hold(&part.place)))
            });
            let materials = [0, 1].map(|k| self.material_of(bodies[k], parts[k]));
            let (resistance, used) = match self.solids.resistance(materials) {
                Ok(found) => found,
                Err(error) => {
                    let moving = bodies.iter().filter_map(|body| body.checked_sub(first));
                    unknown.extend(moving.map(|index| (index, error.clone())));
                    continue;
                }
            };
            let impulse: f64 = numbers.iter().map(|&n| events[n].normal_impulse()).sum();
            // Averages over the points, weighted by how hard each one pushes.
            let mean = |of: &dyn Fn(&ContactEvent) -> Vector| {
                let sum = numbers.iter().fold([0.0; 3], |sum, &n| {
                    add(sum, scale(of(&events[n]), events[n].normal_impulse()))
                });
                scale(sum, 1.0 / impulse)
            };
            let normal = mean(&|event| event.point.normal);
            let normal = scale(normal, 1.0 / norm(normal));
            let before = -dot(mean(&|event| event.point.velocity), normal);
            let after = dot(mean(&|event| event.velocity_after), normal);
            if before <= 0.0 || before + after <= 0.0 {
                passed_on.extend(numbers);
                continue;
            }
            // The mass that seems to press at this contact.
            let mass = impulse / (before + after);
            let partner = |k: usize| -> Partner<'_> {
                sides[k].as_ref().map(|(shape, place)| (*shape, place))
            };
            let law = press::law(
                partner(0),
                partner(1),
                mean(&|event| event.point.position),
                normal,
                resistance,
            );
            let mut peak = law.peak(0.5 * mass * before * before);
            let mut course = None;
            // Walls on both sides, with the places where this contact pushes. A
            // round contact touches where the shapes overlap by half its depth.
            let depth = 0.5 * law.depth(peak.force);
            // How the points of a flat contact share the force, and friction that
            // cancels between them, cannot be known: any way does the same to
            // something rigid. So they are taken together.
            let pushes = |n: usize| events[n].normal_impulse() / impulse;
            let flat = numbers
                .iter()
                .all(|&n| dot(events[n].point.normal, normal) > FLAT);
            let together: Vec<Vec<usize>> = if flat {
                vec![(0..numbers.len()).collect()]
            } else {
                (0..numbers.len()).map(|number| vec![number]).collect()
            };
            let mut felt: Vec<(usize, Vec<usize>, Vec<Vector>, Spots)> = Vec::new();
            for k in [0, 1] {
                let (Some(index), Some(part)) = (bodies[k].checked_sub(first), parts[k]) else {
                    continue;
                };
                let (Some((_, fitted, _)), Some((_, place))) =
                    (self.wall(index, part), sides[k].as_ref())
                else {
                    continue;
                };
                let corners: Vec<Vector> = numbers
                    .iter()
                    .map(|&n| place.inward(events[n].point.position))
                    .collect();
                for group in &together {
                    let mut spots = Spots::new();
                    let (mut centre, mut sum) = ([0.0; 3], 0.0);
                    for &number in group {
                        let gap = |point: Vector| {
                            let there = place.outward(point);
                            match &sides[1 - k] {
                                Some((shape, other)) => shape.distance(other.inward(there)),
                                None => {
                                    dot(sub(there, place.outward(corners[number])), normal).abs()
                                }
                            }
                        };
                        spots.extend(fitted.spread(&corners, number, depth, &gap));
                        let part = pushes(numbers[number]);
                        centre = add(centre, scale(corners[number], part));
                        sum += part;
                    }
                    if sum <= 0.0 {
                        continue;
                    }
                    // A single point only tells where they began to touch.
                    let centre = (group.len() > 1).then(|| scale(centre, 1.0 / sum));
                    walls::balance(&mut spots, centre);
                    let events = group.iter().map(|&number| numbers[number]).collect();
                    let corners = group.iter().map(|&number| corners[number]).collect();
                    felt.push((k, events, corners, spots));
                }
            }
            let bending = [0, 1].into_iter().filter_map(|k| {
                let (index, part) = (bodies[k].checked_sub(first)?, parts[k]?);
                let (wall, fitted, stuff) = self.wall(index, part)?;
                let (_, place) = sides[k].as_ref()?;
                let sign = if k == 0 { 1.0 } else { -1.0 };
                let inwards = unrotate(place.orientation, scale(normal, sign));
                let mut all = Vec::new();
                for (_, events, _, spots) in felt.iter().filter(|felt| felt.0 == k) {
                    let share: f64 = events.iter().map(|&n| pushes(n)).sum();
                    let seen =
                        |&(at, part): &(Vector, f64)| fitted.seen(at, scale(inwards, share * part));
                    all.extend(spots.iter().map(seen));
                }
                Some((wall, stuff, all))
            });
            let bending: Vec<walls::Side<'_>> = bending.collect();
            if !bending.is_empty()
                && let Some((force, found)) = walls::meet(&bending, &law, mass, before, impulse)
            {
                let (patch, dented) = touching(&law, force);
                peak = press::Peak { force, dented };
                let count = bending.iter().map(|side| side.2.len()).max().unwrap_or(1);
                course = Some((Arc::new(found), patch / (count as f64).sqrt()));
            }
            if peak.force <= 0.0 {
                passed_on.extend(numbers);
                continue;
            }
            values.extend(used);
            let whole = course.as_ref().map_or(1.0, |(course, _)| course.whole());
            let duration = press::duration(peak.force, whole * impulse);
            per_impulse = per_impulse.max(peak.force / impulse);
            blow.hardest
                .extend(bodies.map(|body| (body, peak.force, duration)));
            if let Some((course, patch)) = &course {
                for (k, numbers, corners, spots) in felt {
                    blow.bent.push(Bent {
                        numbers,
                        body: bodies[k],
                        course: Arc::clone(course),
                        patch: *patch,
                        corners,
                        spots,
                    });
                }
            }
            let stiffness = peak.force / law.depth(peak.force);
            for n in numbers {
                let part = events[n].normal_impulse() / impulse;
                blow.stiff.push((n, stiffness * part));
                blow.forces
                    .push((n, scale(events[n].impulse, peak.force / impulse)));
                for (_, hit) in hits.iter_mut().filter(|(number, _)| *number == n) {
                    hit.force = Some(peak.force * events[n].normal_impulse() / impulse);
                    hit.duration = Some(duration);
                    hit.dented = peak.dented;
                    hit.dent = law.dent(peak.force).filter(|_| peak.dented);
                }
            }
        }
        for n in passed_on {
            let force = scale(events[n].impulse, per_impulse);
            blow.forces.push((n, force));
            if per_impulse > 0.0 {
                let duration = press::duration(per_impulse, 1.0);
                let bodies = events[n].point.bodies;
                blow.hardest
                    .extend(bodies.map(|body| (body, norm(force), duration)));
            }
        }
        for value in values {
            self.surfaces.note(value);
        }
        for (index, error) in unknown {
            self.movers[index].no_force = Some(error);
        }
        blow
    }

    /// Work out the vibrations of a wall before it is hit, unless they are known.
    fn prepare(&mut self, index: usize, part: usize) {
        if let Some(fitted) = self.fitted(index, part)
            && !self.walls.iter().any(|wall| wall.form == fitted.form)
            && let Some(wall) = Wall::new(fitted.form)
        {
            self.walls.push(Arc::new(wall));
        }
    }

    /// The wall of a piece, if its cracks can be worked out.
    fn fitted(&self, index: usize, part: usize) -> Option<Fitted> {
        let mover = &self.movers[index];
        mover.strength.moduli[part]?;
        walls::fit(&mover.object, part, mover.strength.poissons[part]?).ok()
    }

    /// The same with its vibrations and material.
    fn wall(&self, index: usize, part: usize) -> Option<(&Wall, Fitted, Stuff)> {
        let fitted = self.fitted(index, part)?;
        let wall = self.walls.iter().find(|wall| wall.form == fitted.form)?;
        let mover = &self.movers[index];
        let piece = &mover.object.parts()[part].piece;
        let stuff = Stuff {
            modulus: mover.strength.moduli[part]?,
            density: piece.mass() / piece.shape().volume(),
        };
        Some((wall, fitted, stuff))
    }

    /// Hardest load of each wall of an object during a hit. `forces` are those on
    /// the object with the numbers of their events.
    fn judge_walls(
        &self,
        index: usize,
        blow: &Blow,
        forces: &[(usize, Force)],
        duration: f64,
        budget: f64,
    ) -> Vec<(Strain, walls::Verdict)> {
        let mover = &self.movers[index];
        let mut found = Vec::new();
        for (part, own) in mover.object.parts().iter().enumerate() {
            let on_it = || forces.iter().filter(|(_, force)| force.part == part);
            if !walls::is_wall(own.piece.shape()) || on_it().next().is_none() {
                continue;
            }
            let (Some((wall, fitted, stuff)), Ok(limits)) =
                (self.wall(index, part), &mover.strength.pieces[part])
            else {
                continue;
            };
            let body = self.first_body() + index;
            let local = |force: Vector| unrotate(own.place.orientation, force);
            let mut pushes: Vec<Push> = Vec::new();
            let bent = || blow.bent.iter().filter(|bent| bent.body == body);
            for bent in bent() {
                let sum = on_it()
                    .filter(|(number, _)| bent.numbers.contains(number))
                    .fold([0.0; 3], |sum, (_, force)| add(sum, force.force));
                if sum == [0.0; 3] {
                    continue;
                }
                let along = local(sum);
                let seen = |&(at, part): &(Vector, f64)| fitted.seen(at, scale(along, part));
                let corners = bent.corners.iter();
                pushes.push(Push {
                    at: corners.map(|&at| fitted.seen(at, along).0).collect(),
                    spots: bent.spots.iter().map(seen).collect(),
                    patch: bent.patch,
                    course: bent.course.as_ref().clone(),
                });
            }
            for (number, force) in on_it() {
                if bent().any(|bent| bent.numbers.contains(number)) {
                    continue;
                }
                let spot = fitted.seen(own.place.inward(force.at), local(force.force));
                pushes.push(Push {
                    at: vec![spot.0],
                    spots: vec![spot],
                    patch: 0.0,
                    course: Course::wave(duration),
                });
            }
            let bounds = Bounds {
                tension: limits.tension.value,
                bending: limits.bending.value,
                ductile: limits.ductile,
                crack: mover.strength.cracks[part].as_ref().ok().map(|c| c.energy),
                budget,
                ways: fitted.ways,
            };
            // Most hits are soft ones of parts that settle, and tell nothing new.
            let name = self.name_of(index, Site::Slit { part, angle: 0.0 });
            let known = self.loads.iter().filter(|load| load.of == name);
            let known = known.map(|load| load.share).fold(0.0, f64::max);
            if wall.at_most(&bounds, &pushes) < known.min(1.0) {
                continue;
            }
            let Some(verdict) = wall.judge(stuff, &bounds, &pushes) else {
                continue;
            };
            let spread = [&limits.tension, &limits.bending].map(|v| v.spread.unwrap_or(0.0));
            let range = [1.0, -1.0].map(|sign| {
                let spread = spread.map(|spread| sign * spread);
                verdict.with(&bounds, fitted.form.thickness, spread)
            });
            let strain = Strain {
                site: fitted.site(part, verdict.place, verdict.lengthwise),
                failure: if limits.ductile {
                    Failure::Bends
                } else {
                    Failure::Breaks
                },
                share: verdict.share,
                range,
            };
            found.push((strain, verdict));
        }
        found
    }

    /// Material and temperature of the piece that touches. The floor's
    /// temperature is not known.
    fn material_of(&self, body: usize, part: Option<usize>) -> (&MaterialRecord, Option<f64>) {
        match (body.checked_sub(self.first_body()), part, &self.ground) {
            (Some(index), Some(part), _) => {
                let mover = &self.movers[index];
                let material = mover.object.parts()[part].piece.material();
                (material, mover.kelvin.get(part).copied())
            }
            (_, _, Some(ground)) => (ground, None),
            _ => unreachable!("body 0 is an object without a floor"),
        }
    }

    fn judge_blow(
        &mut self,
        events: &[ContactEvent],
        hits: &[(usize, Hit)],
        blow: &Blow,
        places: &[Place],
    ) -> Option<Verdict> {
        let first = self.first_body();
        let mut worst: Option<Failed> = None;
        let mut bends: Vec<Bending> = Vec::new();
        let mut loads: Vec<(usize, Strain, f64)> = Vec::new();
        for (index, place) in places.iter().enumerate() {
            let hardest = blow
                .hardest
                .iter()
                .filter(|(body, _, _)| *body == first + index)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let mover = &self.movers[index];
            let bars = can_fail(&mover.object);
            let walls = mover
                .object
                .pieces()
                .any(|(_, piece)| walls::is_wall(piece.shape()));
            let Some(&(_, _, duration)) = hardest.filter(|_| bars || walls) else {
                continue;
            };
            let mut forces = Vec::new();
            let mut hit: Option<(f64, usize)> = None;
            for &(number, force) in &blow.forces {
                let event = &events[number];
                let sign = match event.point.bodies {
                    [a, _] if a == first + index => 1.0,
                    [_, b] if b == first + index => -1.0,
                    _ => continue,
                };
                let force_on_it = scale(force, sign);
                let push = push(&mover.object, place, event.point.position, force_on_it);
                forces.push((number, push));
                let own = hits.iter().position(|(n, _)| *n == number);
                if let Some(own) = own
                    && hit.is_none_or(|(known, _)| norm(force) > known)
                {
                    hit = Some((norm(force), own));
                }
            }
            // A hit elsewhere can break an object that it reaches only through
            // others.
            let hit = hit.map(|(_, own)| own).or_else(|| {
                hits.iter()
                    .position(|(number, _)| events[*number].time == blow.time)
            });
            let cost = self.cost(events, blow.time, index);
            let mover = &self.movers[index];
            let (object, strength) = (&mover.object, &mover.strength);
            let mut broken = None;
            if bars {
                let own: Vec<Force> = forces.iter().map(|(_, force)| *force).collect();
                let result = swing::peaks(object, strength, &own, duration, cost.most().0);
                broken = result.broken;
                let peaks = || result.peaks.iter().map(|peak| peak.strain);
                let bent = Self::yielding(peaks()).and_then(|strain| {
                    let presses = self.presses(index, events, blow, place);
                    Some((strain, self.flow(index, Drive::Hit(&presses))?))
                });
                // Metal that yields can keep the load of something else below its
                // strength.
                let spares = bent.as_ref().is_some_and(|(_, flow)| flow.holds);
                if spares {
                    broken = None;
                }
                if broken.is_none() {
                    let peaks = result.peaks.iter().filter(|peak| {
                        let breaks = peak.strain.failure == Failure::Breaks;
                        !(spares && breaks && peak.strain.share >= 1.0)
                    });
                    loads.extend(peaks.map(|peak| (index, peak.strain, peak.cracked)));
                    bends.extend(bent.filter(|(_, flow)| !flow.turns.is_empty()).map(
                        |(strain, flow)| Bending {
                            index,
                            strain,
                            flow,
                            time: blow.time,
                            hit,
                        },
                    ));
                }
            }
            if walls {
                let budget = cost.most().0;
                for (strain, verdict) in self.judge_walls(index, blow, &forces, duration, budget) {
                    let Some(crack) = verdict.crack else {
                        loads.push((index, strain, verdict.cracked));
                        continue;
                    };
                    if broken.is_none_or(|known| crack.after < known.after) {
                        let fitted = self.fitted(index, strain.site.part().unwrap_or(0));
                        let site =
                            strain.site.part().zip(fitted).map(|(part, fitted)| {
                                fitted.site(part, crack.place, crack.lengthwise)
                            });
                        broken = Some(Broken {
                            strain: Strain {
                                site: site.unwrap_or(strain.site),
                                ..strain
                            },
                            passed: crack.passed,
                            after: crack.after,
                            energy: crack.energy,
                            spent: crack.energy.unwrap_or(0.0),
                        });
                    }
                }
            }
            if let Some(broken) = broken
                && worst
                    .as_ref()
                    .is_none_or(|known| broken.after < known.after)
            {
                worst = Some(Failed {
                    index,
                    strain: broken.strain,
                    // Vibration can carry the energy to the crack late, but the
                    // motion has to give it up all the same.
                    passed: cost.paying(broken.passed, broken.spent),
                    after: broken.after,
                    time: blow.time,
                    hit,
                    energy: broken.energy,
                });
            }
        }
        if worst.is_none() {
            for (index, strain, cracked) in loads {
                self.remember(index, &strain, blow.time, cracked);
            }
        }
        // After a break the rest of the hit is done again, with what bends then.
        let bends = (!bends.is_empty()).then_some(Verdict::Bends(bends));
        worst.map(Verdict::Breaks).or(bends)
    }

    /// Steady loads of one object. Returns the one that breaks it first, if any, and
    /// remembers the others.
    fn judge(
        &mut self,
        index: usize,
        forces: &[Force],
        spin: Vector,
        time: f64,
    ) -> Result<Strain, Option<Strain>> {
        let mover = &self.movers[index];
        let strains = inside::strains(&mover.object, &mover.strength, forces, spin);
        let worst = strains
            .iter()
            .filter(|strain| strain.failure == Failure::Breaks && strain.share >= 1.0)
            .max_by(|a, b| a.share.total_cmp(&b.share))
            .copied();
        if let Some(worst) = worst {
            return Ok(worst);
        }
        let bends = Self::yielding(strains.iter().copied());
        for strain in strains {
            self.remember(index, &strain, time, 0.0);
        }
        Err(bends)
    }

    /// What a load is called in reports.
    fn name_of(&self, index: usize, site: Site) -> String {
        let object = &self.movers[index].object;
        let name = |part: usize| &object.parts()[part].name;
        match site {
            Site::Layer(layer) => {
                let [a, b] = object.layers()[layer].pieces;
                let what = if object.layers()[layer].kink {
                    "bend"
                } else {
                    "glue"
                };
                format!(
                    "{}: {what} between {} and {}",
                    object.name(),
                    name(a),
                    name(b)
                )
            }
            _ if object.parts().len() == 1 => object.name().to_string(),
            Site::Cut { part, .. } | Site::Slit { part, .. } => {
                format!("{}/{}", object.name(), name(part))
            }
        }
    }

    pub(super) fn load(&self, index: usize, strain: &Strain, time: f64) -> Load {
        Load {
            of: self.name_of(index, strain.site),
            failure: strain.failure,
            share: strain.share,
            range: strain.range,
            time,
            cracked: 0.0,
        }
    }

    fn remember(&mut self, index: usize, strain: &Strain, time: f64, cracked: f64) {
        if strain.share <= 0.0 {
            return;
        }
        let load = Load {
            cracked,
            ..self.load(index, strain, time)
        };
        self.note_strength(index, strain, cracked > 0.0);
        match self
            .loads
            .iter_mut()
            .find(|known| known.of == load.of && known.failure == load.failure)
        {
            Some(known) if load.share > known.share => *known = load,
            Some(_) => {}
            None => self.loads.push(load),
        }
    }

    /// List the strength that a load was compared with, and what a crack needs if
    /// that counted.
    pub(super) fn note_strength(&mut self, index: usize, strain: &Strain, cracks: bool) {
        let strength = &self.movers[index].strength;
        let mut used: Vec<UsedValue> = Vec::new();
        if cracks {
            let crack = match strain.site {
                Site::Layer(layer) => &strength.glue_cracks[layer],
                Site::Cut { part, .. } | Site::Slit { part, .. } => &strength.cracks[part],
            };
            used.extend(crack.iter().flat_map(|crack| crack.used.iter().cloned()));
        }
        match strain.site {
            Site::Layer(layer) => used.extend(strength.layers[layer].iter().cloned()),
            Site::Cut { part, .. } | Site::Slit { part, .. } => {
                if let Ok(limits) = &strength.pieces[part] {
                    if strain.failure == Failure::Crushes {
                        used.extend(limits.compression.clone());
                    } else {
                        used.extend([limits.tension.clone(), limits.bending.clone()]);
                    }
                }
            }
        }
        for value in used {
            self.surfaces.note(value);
        }
    }

    /// Whether to stop just before the hit that breaks something, and how long
    /// to go on until then. That step is judged in the same way, so it can stop
    /// at an earlier hit. In a hurry the solver puts all hits at the end of a
    /// step, however short, so there is nothing to come closer to.
    pub(super) fn approach(&self, time: f64) -> Option<f64> {
        let wait = time - self.time - CLOSE;
        (self.hurried == 0 && wait > CLOSE).then_some(wait)
    }

    /// Velocity and spin of each object that is touched, once a part of the push
    /// at a moment has passed. Earlier contacts of the step count in full.
    pub(super) fn pushed(
        &self,
        events: &[ContactEvent],
        time: f64,
        part: f64,
    ) -> Vec<Option<[Vector; 2]>> {
        let first = self.first_body();
        let mut motions = vec![None; self.movers.len()];
        for event in events.iter().filter(|event| event.time <= time) {
            let part = if event.time < time { 1.0 } else { part };
            for (body, sign) in event.point.bodies.into_iter().zip([part, -part]) {
                let Some(index) = body.checked_sub(first) else {
                    continue;
                };
                let impulse = scale(event.impulse, sign);
                let mover = &self.movers[index];
                let now = self.body(index);
                let twist = cross(sub(event.point.position, now.position), impulse);
                let turned = match &mover.tensor {
                    None => scale(twist, 1.0 / mover.ball_inertia),
                    Some(_) => rotate(
                        now.orientation,
                        crate::vector::solve(
                            mover.object.inertia(),
                            unrotate(now.orientation, twist),
                        ),
                    ),
                };
                let [velocity, spin] =
                    motions[index].get_or_insert([now.velocity, now.angular_velocity]);
                *velocity = add(*velocity, scale(impulse, 1.0 / mover.mass));
                *spin = add(*spin, turned);
            }
        }
        motions
    }

    /// Energy that a hit can take from the motion of an object and of all that
    /// push each other along with it at that moment.
    pub(super) fn cost(&self, events: &[ContactEvent], time: f64, index: usize) -> Cost {
        let first = self.first_body();
        let mut group = vec![false; self.movers.len()];
        group[index] = true;
        loop {
            let before = group.iter().filter(|&&own| own).count();
            for event in events.iter().filter(|event| event.time == time) {
                let own = event.point.bodies.map(|body| body.checked_sub(first));
                if own.iter().flatten().any(|&index| group[index]) {
                    for &index in own.iter().flatten() {
                        group[index] = true;
                    }
                }
            }
            if group.iter().filter(|&&own| own).count() == before {
                break;
            }
        }
        let kinetic = |part: f64| -> f64 {
            let motions = self.pushed(events, time, part).into_iter().enumerate();
            motions
                .filter(|(index, _)| group[*index])
                .map(|(index, motion)| {
                    let mut body = self.body(index).clone();
                    if let Some([velocity, spin]) = motion {
                        body.velocity = velocity;
                        body.angular_velocity = spin;
                    }
                    self.movers[index].kinetic(&body)
                })
                .sum()
        };
        let [start, half, whole] = [0.0, 0.5, 1.0].map(kinetic);
        // The energy is a parabola in the part of the push.
        Cost {
            slope: 3.0 * start - 4.0 * half + whole,
            bend: 2.0 * (start - 2.0 * half + whole),
        }
    }

    /// Let the contacts push until the object gives way, and split it. What the
    /// step did before that moment has happened in full.
    pub(super) fn break_in_hit(
        &mut self,
        failed: &Failed,
        events: &[ContactEvent],
        mut hits: Vec<(usize, Hit)>,
    ) {
        let first = self.first_body();
        let before = self.kinetic();
        let pushed = self.pushed(events, failed.time, failed.passed);
        for (index, motion) in pushed.into_iter().enumerate() {
            let Some([velocity, spin]) = motion else {
                continue;
            };
            if let Some(body) = self.world.body_mut(first + index) {
                body.velocity = velocity;
                body.angular_velocity = spin;
            }
            self.movers[index].touched = true;
        }
        let hit = failed.hit.map(|number| hits[number].1.between.clone());
        // What came before is booked as in any other step, and a break that gains
        // energy counts as added by the solver, like a hit.
        hits.retain(|(_, hit)| hit.time < failed.time);
        self.ledger.lost_in_hits += settle_hits(&mut hits, events, &|_| true);
        let mut earlier = 0.0;
        for event in events.iter().filter(|event| event.time < failed.time) {
            earlier += event.energy_lost;
            if hits.iter().all(|(_, hit)| hit.time != event.time) {
                self.ledger.lost_in_contact += rubbed(event);
            }
        }
        self.hits.extend(hits.into_iter().map(|(_, hit)| hit));
        let lost = (before - self.kinetic() - earlier).max(0.0);
        self.ledger.lost_in_breaks += lost;
        self.split(failed, hit, lost);
    }

    /// Add the lasting contacts of an accepted step, and check them once enough
    /// time has passed.
    pub(super) fn judge_lasting(
        &mut self,
        places: &[Place],
        events: &[ContactEvent],
        hits: &[(usize, f64)],
        step: f64,
    ) -> Option<Verdict> {
        let first = self.first_body();
        let mut worst: Option<Failed> = None;
        let mut bends = Vec::new();
        for (index, place) in places.iter().enumerate() {
            let own = |event: &&ContactEvent| event.point.bodies.contains(&(first + index));
            // At rest only a hinge still pulls.
            let still = self.movers[index].at_rest && !events.iter().any(|event| own(&event));
            if still || !can_fail(&self.movers[index].object) {
                continue;
            }
            let hit = hits.iter().any(|(number, _)| own(&&events[*number]));
            let mover = &mut self.movers[index];
            if hit {
                mover.window = Window::default();
                mover.checked = false;
                continue;
            }
            for event in events.iter().filter(own) {
                let sign = if event.point.bodies[0] == first + index {
                    1.0
                } else {
                    -1.0
                };
                mover.window.pushes.push(push(
                    &mover.object,
                    place,
                    event.point.position,
                    scale(event.impulse, sign),
                ));
            }
            mover.window.seconds += step;
            if mover.window.seconds < WINDOW {
                continue;
            }
            let window = std::mem::take(&mut mover.window);
            mover.checked = true;
            let forces: Vec<Force> = window
                .pushes
                .into_iter()
                .map(|push| Force {
                    force: scale(push.force, 1.0 / window.seconds),
                    ..push
                })
                .collect();
            let spin = unrotate(place.orientation, self.body(index).angular_velocity);
            let time = self.time + step;
            let strain = match self.judge(index, &forces, spin, time) {
                Ok(strain) => strain,
                Err(None) => continue,
                Err(Some(strain)) => {
                    bends.extend(self.sag(index, &forces).map(|flow| Bending {
                        index,
                        strain,
                        flow,
                        time,
                        hit: None,
                    }));
                    continue;
                }
            };
            if worst
                .as_ref()
                .is_none_or(|known| strain.share > known.strain.share)
            {
                worst = Some(Failed {
                    index,
                    strain,
                    passed: 0.0,
                    after: 0.0,
                    time,
                    hit: None,
                    // The weight gives that energy by sinking, which a rigid
                    // object cannot show.
                    energy: None,
                });
            }
        }
        let bends = (!bends.is_empty()).then_some(Verdict::Bends(bends));
        worst.map(Verdict::Breaks).or(bends)
    }

    /// Replace an object by its parts. They move on exactly as they did inside
    /// the whole, so this changes neither momentum nor energy.
    pub(super) fn split(&mut self, failed: &Failed, hit: Option<[String; 2]>, lost: f64) {
        let index = failed.index;
        let strain = &Strain {
            site: failed.strain.site.sound(&self.movers[index].object),
            ..failed.strain
        };
        let load = self.load(index, strain, failed.time);
        self.note_strength(index, strain, failed.energy.is_some());
        let old = self.movers[index].clone();
        let body = self.body(index).clone();
        let place = frame(&body, old.balance);
        let fragments = old.object.broken(strain.site);
        let hinges = self.hinge_places();
        let numbers = [index, self.movers.len()];
        self.breaks.push(Break {
            load,
            at: match strain.site {
                Site::Layer(_) => None,
                Site::Cut { axis, at, .. } => {
                    let mut point = [0.0; 3];
                    point[axis] = at;
                    Some(point)
                }
                Site::Slit { part, angle } => {
                    let shape = old.object.parts()[part].piece.shape();
                    walls::middle(shape).map(|radius| {
                        let (sin, cos) = angle.sin_cos();
                        [radius * cos - shape.aside(), radius * sin, 0.0]
                    })
                }
            },
            hit,
            into: fragments
                .iter()
                .map(|fragment| fragment.object.name().to_string())
                .collect(),
            energy_lost: lost,
            crack_energy: failed.energy,
        });
        // Both parts give way in such a way that their common balance point stays.
        let apart = match strain.site {
            // Shards are made a little narrower instead.
            Site::Layer(_) | Site::Slit { .. } => [[0.0; 3]; 2],
            Site::Cut { part, axis, .. } => {
                let mut along = [0.0; 3];
                along[axis] = CRACK;
                let along = rotate(old.object.parts()[part].place.orientation, along);
                let along = rotate(place.orientation, along);
                // The lower half of a cut piece keeps its number.
                let low = usize::from(
                    !fragments[0]
                        .object
                        .parts()
                        .iter()
                        .zip(&fragments[0].from)
                        .any(|(half, (from, _))| *from == part && half.name.ends_with("-a")),
                );
                [0, 1].map(|k| {
                    let other = fragments[1 - k].object.mass() / old.mass;
                    scale(along, if k == low { -other } else { other })
                })
            }
        };
        for ((fragment, number), apart) in fragments.iter().zip(numbers).zip(apart) {
            let (mut mover, mut part) = Mover::new(fragment.object.clone(), self.air)
                .expect("part of a sound object is a sound object");
            part.position = place.outward(mover.balance);
            let arm = sub(part.position, body.position);
            part.velocity = add(body.velocity, cross(body.angular_velocity, arm));
            part.position = add(part.position, apart);
            part.angular_velocity = body.angular_velocity;
            part.orientation = body.orientation;
            mover.top_speed = old.top_speed;
            mover.touched = true;
            mover.debt = old.debt * mover.mass / old.mass;
            mover.still = (super::place_of(&part), self.time);
            mover.no_force.clone_from(&old.no_force);
            if number == index {
                self.movers[index] = mover;
                if let Some(slot) = self.world.body_mut(self.first_body() + index) {
                    *slot = part;
                }
            } else {
                self.movers.push(mover);
                self.world.add(part);
            }
        }
        self.rehang(index, &place, &fragments, numbers, &hinges);
        // Neighbours may have lost their support.
        for other in 0..self.movers.len() {
            if self.movers[other].at_rest {
                self.wake(other);
            }
        }
        self.broke.push(Split { index, fragments });
    }
}
