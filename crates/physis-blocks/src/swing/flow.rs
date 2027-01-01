//! Metal that bends for good during a hit or under a steady load.
//!
//! Once a whole cross-section yields, it bends on without carrying more: an
//! ideal plastic material, which neither hardens nor yields later when it is
//! loaded fast. Pull and twist take their part of what the section can carry. Each
//! spring of the chain gives way by as much as its load would pass that limit, so
//! the vibration loses that energy, and what the springs have given way in the
//! end is the lasting bend.
//!
//! During a hit, what pushes on the object is a mass behind a stiff contact, so
//! the force follows from how the bar gives way.

use std::f64::consts::PI;

use super::{Course, PERIODS, Run, Solver, judge};
use crate::inside::{Force, Section, Site};
use crate::object::{Object, Turn};
use crate::report::Failure;
use crate::solids::Strength;
use crate::vector::{Vector, add, cross, dot, norm, rotate, scale, sub, unrotate};

/// Shortest time in s in which a steady load comes on, and steps in one period
/// meanwhile.
const COMES_ON: f64 = 0.025;
const SLOW_STEPS: f64 = 400.0;
/// Steps in one period of the slowest vibration during a hit, and how far a
/// contact may swing in one of them, in rad.
const STEPS: f64 = 1000.0;
const STABLE: f64 = 0.3;
/// Largest number of guesses at which places push at the same time.
const ROUNDS: usize = 100;
/// Go on for up to this many times half a period while it still bends.
const LONGER: usize = 200;
/// Smallest growth that counts, as a part of all bending so far.
const GROWS: f64 = 1e-3;
/// A bend this close to one that is there already, compared with the thickness,
/// makes that one sharper.
const NEAR: f64 = 1.5;

/// What bending for good does to an object.
#[derive(Clone, Debug)]
pub(crate) struct Flow {
    pub turns: Vec<Turn>,
    /// Energy in J that it takes.
    pub energy: f64,
    /// Whether the load of anything else stays below its strength, now that the
    /// metal limits it.
    pub holds: bool,
}

/// How a bar yields: what it carries in each direction.
struct Yield {
    moments: [f64; 2],
    twist: f64,
    pull: f64,
}

impl Yield {
    fn of(object: &Object, strength: &Strength, site: Site) -> Option<Self> {
        let (section, stress) = match site {
            Site::Layer(index) if strength.kinks[index] => {
                let shape = object.layers()[index].piece.shape();
                (
                    Section::of(shape, 2),
                    strength.layers[index].as_ref().ok()?.value,
                )
            }
            Site::Cut { part, axis, .. } => {
                let limits = strength.pieces[part].as_ref().ok()?;
                let shape = object.parts()[part].piece.shape();
                let section = Section::of(shape, axis);
                (section, limits.ductile.then_some(limits.bending.value)?)
            }
            _ => return None,
        };
        let (moments, twist) = section.yielding()?;
        Some(Self {
            moments: moments.map(|moment| stress * moment),
            twist: stress * twist,
            pull: stress * section.area,
        })
    }

    /// The part of its bending moment that a section keeps, or 1 if it does not
    /// yield.
    fn keeps(&self, load: &[f64; 6]) -> f64 {
        let [_, _, pull, a, b, twist] = *load;
        let used = (pull / self.pull).powi(2) + (twist / self.twist).powi(2);
        let bent = (a / self.moments[0]).hypot(b / self.moments[1]);
        let limit = (1.0 - used).max(0.0);
        if bent > limit { limit / bent } else { 1.0 }
    }
}

/// Something that pushes on the object during a hit. Its force is not given,
/// because a bar that gives way takes most of it off.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Press {
    /// The piece that it touches, and where, in the object's coordinates.
    pub part: usize,
    pub at: Vector,
    /// Direction in which it pushes, with a length of 1.
    pub along: Vector,
    /// How much mass it seems to have in that direction, in kg, and its speed
    /// against the object there. A support has an infinite mass.
    pub mass: f64,
    pub speed: f64,
    /// Of both surfaces, in N/m.
    pub stiffness: f64,
    /// For a steady load its force in N, and how fast it speeds up in m/s², seen from
    /// something that falls freely. Only what holds the object up does.
    pub force: f64,
    pub gain: f64,
}

/// What an object is loaded with.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Drive<'a> {
    Hit(&'a [Press]),
    /// Steady loads, which are followed until they have sunk by this far in m.
    Steady(&'a [Press], f64),
}

/// A press on its way, with the segment that it pushes.
struct Pressing {
    press: Press,
    number: usize,
    /// Row that gives the motion of the place along the push from that of the
    /// segment.
    row: [f64; 6],
    stiffness: f64,
    speed: f64,
    /// How far it has come from where it first touched.
    moved: f64,
    force: f64,
    /// Whether it pushed since the last check.
    pushed: bool,
}

impl Pressing {
    fn new(run: &Run, object: &Object, press: Press, choice: usize, quickest: f64) -> Self {
        let axis = super::Plan::axis(object.parts()[press.part].piece.shape(), choice);
        let number = run.chain.nearest(object, press.part, press.at, axis);
        let segment = &run.chain.segments[number];
        let turned = cross(sub(press.at, segment.at), press.along);
        let row = [press.along, turned].concat();
        // A contact that is softer than in reality but far stiffer than the bar
        // does the same and allows longer steps.
        let limit = segment.mass[0][0] * quickest * quickest;
        Self {
            press,
            number,
            row: std::array::from_fn(|k| row[k]),
            stiffness: press.stiffness.min(limit),
            speed: press.speed,
            moved: 0.0,
            force: 0.0,
            pushed: false,
        }
    }

    /// Go on from a state in which it pushes with its part of the steady force.
    fn take_over(&mut self, run: &Run) {
        let force: f64 = self.press.force * run.strongest(run.time);
        self.moved = self.along(&run.moved) + force / self.stiffness;
        self.speed = self.along(&run.speed);
        self.force = force;
    }

    /// Motion of its place along the push, from that of all segments.
    fn along(&self, motion: &[[f64; 6]]) -> f64 {
        let own = &motion[self.number];
        (0..6).map(|k| self.row[k] * own[k]).sum()
    }

    /// Whether it still has speed to lose: it pushed lately or is about to. A
    /// support never stops.
    fn pushes(&mut self, run: &Run) -> bool {
        let pushed = std::mem::take(&mut self.pushed);
        self.press.mass.is_finite()
            && self.speed > 0.0
            && (pushed || self.speed > self.along(&run.speed))
    }
}

/// How a metal object bends, or `None` if it does not.
pub(crate) fn flow(object: &Object, strength: &Strength, drive: Drive<'_>) -> Option<Flow> {
    let (Drive::Hit(presses) | Drive::Steady(presses, _)) = drive;
    // For the period and the segments of a hit, only where the forces act counts.
    let steady = matches!(drive, Drive::Steady(..));
    let forces: Vec<Force> = (presses.iter())
        .map(|press| Force {
            part: press.part,
            at: press.at,
            force: scale(press.along, if steady { press.force } else { 1.0 }),
        })
        .collect();
    // A piece that is a bar along two axes gives way most easily along one of them.
    // Along the other it would seem rigid, and its bends would take too much.
    let (choice, mut run) = (0..super::choices(object))
        .map(|choice| {
            let run = Run::new(object, strength, &forces, f64::INFINITY, choice, None);
            (choice, run)
        })
        .max_by(|(_, a), (_, b)| a.period.total_cmp(&b.period))?;
    if run.period <= 0.0 {
        return None;
    }
    let yields = Yields::new(object, strength, &run);
    let quickest = STEPS / run.period * STABLE;
    let mut pressing: Vec<Pressing> = (presses.iter())
        .map(|press| Pressing::new(&run, object, *press, choice, quickest))
        .collect();
    // So much energy bends it far enough.
    let mut enough = f64::INFINITY;
    if let Drive::Steady(_, sinks) = drive {
        // Up to the first place that yields, the load only has to come on slowly.
        let ramp = (PERIODS * run.period).max(COMES_ON);
        run.course = Course::Ramp(ramp);
        let calm = run.until(
            ramp + PERIODS * run.period,
            run.period / SLOW_STEPS,
            &mut |run| !yields.reached(run),
        );
        if calm {
            return None;
        }
        // From there on what rides on it sinks with its own inertia.
        for side in &mut pressing {
            side.take_over(&run);
        }
        let rides = presses.iter().filter(|press| press.mass.is_finite());
        enough = sinks * rides.map(|press| press.force).sum::<f64>();
    }
    run.course = Course::Even;
    let mut bends = false;
    let mut holds = true;
    let coupled = Coupled::new(&run, &pressing);
    let mut before = 0.0;
    'all: for _ in 0..LONGER {
        for _ in 0..(0.5 * STEPS) as usize {
            coupled.step(&mut run, &mut pressing);
            bends |= yields.give_way(&mut run);
            holds &= yields.others_hold(object, strength, &run);
            if run.lost >= enough {
                break 'all;
            }
        }
        let grows = run.lost - before > GROWS * run.lost;
        let pushes = pressing
            .iter_mut()
            .filter_map(|side| side.pushes(&run).then_some(()));
        if !grows && (steady || pushes.count() == 0) {
            break;
        }
        before = run.lost;
    }
    if !bends {
        return None;
    }
    let mut turns = turns(object, strength, &run);
    let all: f64 = turns.iter().map(|turn| norm(turn.by)).sum();
    for turn in &mut turns {
        let size = norm(turn.by);
        if size > FOLDED {
            turn.by = scale(turn.by, FOLDED / size);
        }
    }
    let kept: f64 = turns.iter().map(|turn| norm(turn.by)).sum();
    Some(Flow {
        turns,
        energy: run.lost * if all > 0.0 { kept / all } else { 1.0 },
        holds,
    })
}

/// How each spring of a chain yields, or `None` for what can only break.
struct Yields(Vec<Option<Yield>>);

impl Yields {
    fn new(object: &Object, strength: &Strength, run: &Run) -> Self {
        let yields = run.chain.segments.iter().map(|segment| {
            let (_, spring) = segment.root.as_ref()?;
            // Bar theory says nothing about the free ends.
            judge(object, strength, spring, &[0.0; 6])
                .iter()
                .any(|strain| strain.failure == Failure::Bends)
                .then(|| Yield::of(object, strength, spring.site))?
        });
        Self(yields.collect())
    }

    /// The springs that yield now, and the part of its moment that each keeps.
    fn past(&self, run: &Run) -> impl Iterator<Item = (usize, f64)> {
        let keeps = |(index, limit): (usize, &Option<Yield>)| {
            let keeps = limit.as_ref()?.keeps(&run.tension[index]);
            (keeps < 1.0).then_some((index, keeps))
        };
        self.0.iter().enumerate().filter_map(keeps)
    }

    fn reached(&self, run: &Run) -> bool {
        self.past(run).next().is_some()
    }

    /// Let everything that yields bend. Returns whether anything did.
    fn give_way(&self, run: &mut Run) -> bool {
        let past: Vec<(usize, f64)> = self.past(run).collect();
        for &(index, keeps) in &past {
            run.bend(index, keeps);
        }
        !past.is_empty()
    }

    /// Whether what cannot yield is still below its strength.
    fn others_hold(&self, object: &Object, strength: &Strength, run: &Run) -> bool {
        (self.0.iter().enumerate())
            .filter(|(_, limit)| limit.is_none())
            .filter_map(|(index, _)| Some((index, &run.chain.segments[index].root.as_ref()?.1)))
            .all(|(index, spring)| {
                judge(object, strength, spring, &run.tension[index])
                    .iter()
                    .all(|strain| strain.failure != Failure::Breaks || strain.share < 1.0)
            })
    }
}

/// What each press does to the chain and to the places of the others in one step.
struct Coupled {
    step: f64,
    solver: Solver,
    /// By how much a force of 1 N at one place lessens the mean overlap at another.
    gives: Vec<Vec<f64>>,
}

impl Coupled {
    fn new(run: &Run, pressing: &[Pressing]) -> Self {
        let step = run.period / STEPS;
        let solver = Solver::new(&run.chain, 0.25 * step * step);
        let columns: Vec<Vec<[f64; 6]>> = (pressing.iter())
            .map(|side| {
                let mut push = vec![[0.0; 6]; run.chain.segments.len()];
                push[side.number] = side.row.map(|x| 0.5 * step * x);
                solver.solve(&run.chain, push)
            })
            .collect();
        let gives = (pressing.iter().enumerate())
            .map(|(i, side)| {
                let own = 1.0 / side.stiffness + 0.25 * step * step / side.press.mass;
                let shift = |(j, mean): (usize, &Vec<[f64; 6]>)| {
                    0.5 * step * side.along(mean) + if i == j { own } else { 0.0 }
                };
                columns.iter().enumerate().map(shift).collect()
            })
            .collect();
        Self {
            step,
            solver,
            gives,
        }
    }

    /// Forces that push at the same time, from the overlaps that there would be
    /// without them. They only push and never pull. `pushes` is a first guess of the
    /// ones that do.
    fn forces(&self, overlaps: &[f64], mut pushes: Vec<bool>) -> Vec<f64> {
        let count = overlaps.len();
        let mut forces = vec![0.0; count];
        let largest = overlaps.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
        for round in 0..ROUNDS {
            let active: Vec<usize> = (0..count).filter(|&i| pushes[i]).collect();
            let rows = active.iter().map(|&i| {
                let row = active.iter().map(|&j| self.gives[i][j]);
                row.chain([overlaps[i]]).collect()
            });
            forces.fill(0.0);
            for (&i, force) in active.iter().zip(eliminate(rows.collect())) {
                forces[i] = force;
            }
            // How wrong each guess was: a pull, or an overlap without a push.
            let wrong = |i: usize| {
                if pushes[i] {
                    -forces[i] * self.gives[i][i]
                } else {
                    let taken: f64 = (0..count).map(|j| self.gives[i][j] * forces[j]).sum();
                    overlaps[i] - taken
                }
            };
            let wrong: Vec<f64> = (0..count).map(wrong).collect();
            let worst = wrong.iter().fold(0.0_f64, |most, &x| most.max(x));
            if worst <= 1e-12 * largest {
                break;
            }
            // Changing one at a time always comes to an end, but takes longer.
            let limit = if round < count { 0.0 } else { 0.999 * worst };
            for (pushes, wrong) in pushes.iter_mut().zip(wrong) {
                *pushes ^= wrong > limit;
            }
        }
        for force in &mut forces {
            *force = force.max(0.0);
        }
        forces
    }

    /// One step in which everything that touches pushes on the chain. Each force
    /// is that of the mean overlap in the step, so no energy comes or goes.
    fn step(&self, run: &mut Run, pressing: &mut [Pressing]) {
        let step = self.step;
        let free = run.coast(&self.solver, step);
        // Overlap in the middle of the step if nothing pushed in it.
        let middle: Vec<f64> = (pressing.iter())
            .map(|side| {
                let now = side.moved - side.along(&run.moved);
                let speed = side.speed + 0.5 * step * side.press.gain;
                now + 0.5 * step * (speed - side.along(&free))
            })
            .collect();
        let before: Vec<bool> = pressing.iter().map(|side| side.force > 0.0).collect();
        let forces = self.forces(&middle, before);
        for (side, force) in pressing.iter_mut().zip(forces) {
            side.force = force;
        }
        for push in &mut run.push {
            *push = [0.0; 6];
        }
        for side in pressing {
            for k in 0..6 {
                run.push[side.number][k] += side.force * side.row[k];
            }
            side.pushed |= side.force > 0.0;
            let slower = step * (side.force / side.press.mass - side.press.gain);
            side.moved += step * (side.speed - 0.5 * slower);
            side.speed -= slower;
        }
        run.step(&self.solver, step);
    }
}

/// Solve a small symmetric system, given by its rows with the right side at the end.
fn eliminate(mut rows: Vec<Vec<f64>>) -> Vec<f64> {
    let count = rows.len();
    for k in 0..count {
        let (upper, lower) = rows.split_at_mut(k + 1);
        let pivot = &upper[k];
        for row in lower {
            let part = row[k] / pivot[k];
            for (x, &p) in row[k..].iter_mut().zip(&pivot[k..]) {
                *x -= part * p;
            }
        }
    }
    let mut found = vec![0.0; count];
    for k in (0..count).rev() {
        let known: f64 = (k + 1..count).map(|j| rows[k][j] * found[j]).sum();
        found[k] = (rows[k][count] - known) / rows[k][k];
    }
    found
}

/// A stretch of a bar that bends one way.
struct Stretch {
    site: Site,
    /// Sum of the turns, and that of their sizes times the distance along the bar.
    by: Vector,
    size: f64,
    moment: f64,
    last: f64,
}

/// What the springs have given way, gathered into one bend for each stretch of a
/// bar that bends one way.
fn turns(object: &Object, strength: &Strength, run: &Run) -> Vec<Turn> {
    let mut all: Vec<Turn> = Vec::new();
    let mut bars: Vec<(usize, usize, f64, f64, Vector)> = Vec::new();
    for (segment, slack) in run.chain.segments.iter().zip(&run.slack) {
        let Some((_, spring)) = &segment.root else {
            continue;
        };
        let [.., a, b, _] = *slack;
        if a == 0.0 && b == 0.0 {
            continue;
        }
        match spring.site {
            Site::Layer(_) => all.push(Turn {
                site: spring.site,
                by: [a, b, 0.0],
            }),
            Site::Cut { part, axis, at } => {
                let mut by = [0.0; 3];
                by[(axis + 1) % 3] = a;
                by[(axis + 2) % 3] = b;
                bars.push((part, axis, at, spring.length, by));
            }
            Site::Slit { .. } => {}
        }
    }
    bars.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.total_cmp(&b.2)));
    let mut stretches: Vec<Stretch> = Vec::new();
    for (part, axis, at, long, by) in bars {
        let size = norm(by);
        match stretches.last_mut() {
            Some(known)
                if known.site.part() == Some(part)
                    && at - known.last < 1.5 * long
                    && dot(known.by, by) > 0.0 =>
            {
                known.by = add(known.by, by);
                known.size += size;
                known.moment += size * at;
                known.last = at;
            }
            _ => stretches.push(Stretch {
                site: Site::Cut { part, axis, at },
                by,
                size,
                moment: size * at,
                last: at,
            }),
        }
    }
    for stretch in stretches {
        let Site::Cut { part, axis, .. } = stretch.site else {
            continue;
        };
        let at = stretch.moment / stretch.size;
        if let Some(kink) = neighbour(object, strength, part, axis, at) {
            let to = object.layers()[kink].place.orientation;
            let world = rotate(object.parts()[part].place.orientation, stretch.by);
            let by = unrotate(to, world);
            let site = Site::Layer(kink);
            match all.iter_mut().find(|turn| turn.site == site) {
                Some(turn) => turn.by = add(turn.by, by),
                None => all.push(Turn { site, by }),
            }
        } else {
            let site = Site::Cut { part, axis, at }.sound(object);
            all.push(Turn {
                site,
                by: stretch.by,
            });
        }
    }
    all
}

/// Largest bend in rad. A bar cannot fold farther than onto itself.
const FOLDED: f64 = 0.9 * PI;

/// A kink at the end of a piece that is close to this place.
fn neighbour(
    object: &Object,
    strength: &Strength,
    part: usize,
    axis: usize,
    at: f64,
) -> Option<usize> {
    let own = &object.parts()[part];
    let [w, h] = Section::of(own.piece.shape(), axis).widths;
    let layers = object.layers().iter().enumerate();
    layers
        .filter(|(index, layer)| strength.kinks[*index] && layer.pieces.contains(&part))
        .find(|(_, layer)| {
            (own.place.inward(layer.place.position)[axis] - at).abs() < NEAR * w.min(h)
        })
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inside::tests::strength;
    use crate::{Library, Piece, Shape};

    const LENGTH: f64 = 0.6;
    const WIDTH: f64 = 0.02;
    const THICK: f64 = 0.01;

    fn bar() -> Object {
        let size = [LENGTH, WIDTH, THICK];
        let library = Library::builtin().unwrap();
        Object::from(Piece::new(Shape::Box { size }, "structural_steel", &library).unwrap())
    }

    fn press(x: f64, down: bool, mass: f64, speed: f64) -> Press {
        let sign = if down { -1.0 } else { 1.0 };
        Press {
            part: 0,
            at: [x, 0.0, -0.5 * sign * THICK],
            along: [0.0, 0.0, sign],
            mass,
            speed,
            stiffness: 1e9,
            force: 0.0,
            gain: 0.0,
        }
    }

    /// Energy, whole turn and number of bends of the bar on two supports 50 cm apart
    /// when this mass hits its middle.
    fn fall(mass: f64, speed: f64) -> Option<(f64, f64, usize)> {
        let bar = bar();
        let presses = [
            press(0.0, true, mass, speed),
            press(-0.25, false, f64::INFINITY, 0.0),
            press(0.25, false, f64::INFINITY, 0.0),
        ];
        let flow = flow(&bar, &strength(&bar), Drive::Hit(&presses))?;
        let angle = flow.turns.iter().map(|turn| norm(turn.by)).sum();
        Some((flow.energy, angle, flow.turns.len()))
    }

    #[test]
    fn a_heavy_slow_weight_bends_a_bar_as_in_the_textbook() {
        // The bar takes the energy that bends it to its limit back out again, and the
        // middle bends with the plastic moment for the rest.
        let bar = bar();
        let limits = strength(&bar);
        let yields = limits.pieces[0].as_ref().unwrap().bending.value;
        let moment = yields * WIDTH * THICK * THICK / 4.0;
        let young = limits.moduli[0].unwrap();
        let inertia = WIDTH * THICK.powi(3) / 12.0;
        let stiffness = 48.0 * young * inertia / 0.5_f64.powi(3);
        let elastic = (4.0 * moment / 0.5).powi(2) / (2.0 * stiffness);

        let (mass, speed) = (40.0, 1.58);
        let expected = 0.5 * mass * speed * speed - elastic;
        let (energy, angle, bends) = fall(mass, speed).unwrap();
        assert!(
            (energy / expected - 1.0).abs() < 0.03,
            "{energy} {expected}"
        );
        assert!((angle * moment / energy - 1.0).abs() < 0.01, "{angle}");
        assert_eq!(bends, 1);

        // A hit with half of the elastic energy leaves no bend.
        assert!(fall(mass, (elastic / mass).sqrt()).is_none());
    }

    /// The same bar with a steady load in N in the middle.
    fn carry(load: f64) -> Option<(f64, f64)> {
        let bar = bar();
        let g = 9.806_65;
        let steady = |x: f64, part: f64| Press {
            stiffness: f64::INFINITY,
            mass: if part == 1.0 { load / g } else { f64::INFINITY },
            force: part * load,
            gain: if part == 1.0 { 0.0 } else { g },
            ..press(x, part == 1.0, 1.0, 0.0)
        };
        let presses = [steady(0.0, 1.0), steady(-0.25, 0.5), steady(0.25, 0.5)];
        let flow = flow(&bar, &strength(&bar), Drive::Steady(&presses, 0.004))?;
        let angle = flow.turns.iter().map(|turn| norm(turn.by)).sum();
        Some((flow.energy, angle))
    }

    #[test]
    fn a_steady_load_sinks_a_little_at_a_time() {
        // Four times the plastic moment of 177.5 N m over the span of 50 cm.
        let limit = 1420.0;
        for part in [0.5, 0.95] {
            assert!(carry(part * limit).is_none(), "{part}");
        }
        for part in [1.05, 1.3, 4.0] {
            let (energy, angle) = carry(part * limit).unwrap();
            // The load sinks by 4 mm, and the bar takes as much energy as its bend
            // needs.
            assert!(
                (energy / (0.004 * part * limit) - 1.0).abs() < 0.03,
                "{energy}"
            );
            assert!(
                (177.5 * angle / energy - 1.0).abs() < 0.01,
                "{angle} {energy}"
            );
        }
    }

    #[test]
    fn a_bend_never_takes_more_than_the_hit_has() {
        for (mass, speed) in [(0.4_f64, 15.8_f64), (4.0, 5.0), (4.0, 10.0)] {
            let (energy, ..) = fall(mass, speed).unwrap();
            let all = 0.5 * mass * speed * speed;
            assert!(energy > 0.5 * all && energy < all, "{energy} of {all}");
        }
        // Once it is folded, the rest stays in the motion.
        let (energy, angle, _) = fall(4.0, 20.0).unwrap();
        assert!(angle <= 1.05 * FOLDED, "{angle}");
        assert!(energy < 0.8 * 0.5 * 4.0 * 400.0, "{energy}");
    }
}
