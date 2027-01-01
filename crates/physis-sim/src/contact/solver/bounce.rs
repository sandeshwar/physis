//! Lets bodies bounce less where a hit would otherwise create energy.
//!
//! Each contact aims for its own bounce speed. Where several contacts act at the same
//! moment, with friction, these aims can ask for more energy than the hit brought in.
//! Without any bounce a hit always takes energy: every impulse then ends at rest or
//! points against what still slides. So between no bounce and the full one there is a
//! largest part that creates none.

use super::{Body, Contact, DistanceLink, Shape, State, V, add, dot, leaders, rotate, scale, sub};
use super::{unrotate, velocity_phase};
use crate::contact::pin;

/// Gain that counts as rounding, as a part of the energy of motion.
const ROUNDING: f64 = 1e-10;
/// Stop once the part of the bounce is known this well.
const CLOSE: f64 = 1e-3;
const TRIES: usize = 16;

/// Velocity and spin of every body.
pub(super) struct Motion(Vec<(V, V)>);

impl Motion {
    pub fn of(bodies: &[Body]) -> Self {
        Self(
            bodies
                .iter()
                .map(|b| (b.velocity, b.angular_velocity))
                .collect(),
        )
    }

    pub fn restore(&self, bodies: &mut [Body]) {
        for (b, motion) in bodies.iter_mut().zip(&self.0) {
            (b.velocity, b.angular_velocity) = *motion;
        }
    }
}

/// Angular momentum of a body that spins like this.
fn momentum(body: &Body, spin: V) -> V {
    if let Shape::Sphere { radius } = body.shape {
        return scale(spin, 0.4 * body.mass * radius * radius);
    }
    match &body.mesh_inertia_tensor {
        Some(tensor) => {
            let local = unrotate(body.orientation, spin);
            rotate(body.orientation, tensor.momentum(local))
        }
        None => scale(spin, body.mesh_inertia.unwrap_or(0.)),
    }
}

/// Energy of motion that a group of bodies gained, and how much they had.
fn gained(bodies: &[Body], before: &Motion, leaders: &[usize], group: usize) -> (f64, f64) {
    let members = (0..bodies.len()).filter(|&k| leaders[k] == group && bodies[k].mass > 0.);
    members.fold((0., 0.), |(gain, had), k| {
        let (body, (velocity, spin)) = (&bodies[k], before.0[k]);
        // As a product, so that a small change of a large energy is not rounded away.
        let energy = |a: V, b: V, turned: V, turning: V| {
            0.5 * (body.mass * dot(a, b) + dot(momentum(body, turned), turning))
        };
        let (v, w) = (body.velocity, body.angular_velocity);
        let change = energy(
            sub(v, velocity),
            add(v, velocity),
            sub(w, spin),
            add(w, spin),
        );
        (gain + change, had + energy(velocity, velocity, spin, spin))
    })
}

/// Whether the solve settled, and the linear and angular speeds that were left.
type Outcome = (bool, f64, f64);

/// Everything that a solve changes, to come back to it.
struct Solved {
    motion: Motion,
    impulses: Vec<(f64, V, V, f64)>,
    links: Vec<DistanceLink>,
    stops: Vec<f64>,
    pulls: Vec<V>,
    outcome: Outcome,
}

impl Solved {
    fn of(
        bodies: &[Body],
        contacts: &[Contact<'_>],
        state: &State<'_>,
        pulls: &[V],
        outcome: Outcome,
    ) -> Self {
        let impulses = |c: &Contact<'_>| {
            let turning = (c.rolling_impulse, c.torsion_impulse);
            (c.normal_impulse, c.tangent_impulse, turning.0, turning.1)
        };
        Self {
            motion: Motion::of(bodies),
            impulses: contacts.iter().map(impulses).collect(),
            links: state.links.to_vec(),
            stops: state.stops.clone(),
            pulls: pulls.to_vec(),
            outcome,
        }
    }

    fn restore(
        self,
        bodies: &mut [Body],
        contacts: &mut [Contact<'_>],
        state: &mut State<'_>,
        pulls: &mut [V],
    ) -> Outcome {
        self.motion.restore(bodies);
        for (c, impulses) in contacts.iter_mut().zip(self.impulses) {
            (
                c.normal_impulse,
                c.tangent_impulse,
                c.rolling_impulse,
                c.torsion_impulse,
            ) = impulses;
        }
        state.links.clone_from_slice(&self.links);
        state.stops = self.stops;
        pulls.copy_from_slice(&self.pulls);
        self.outcome
    }
}

/// Where each group of contacts that gained energy since `before` gets the largest
/// part of its bounce that creates none. Takes solved contacts, and returns how well
/// the last solve settled.
pub(super) fn limit(
    bodies: &mut [Body],
    contacts: &mut [Contact<'_>],
    state: &mut State<'_>,
    (pins, pulls): (Option<&pin::System<'_>>, &mut [V]),
    budget: usize,
    before: &Motion,
    mut outcome: Outcome,
) -> Result<Outcome, String> {
    let links = state.links.iter().filter(|l| !l.broken).map(|l| l.bodies);
    let pairs: Vec<[usize; 2]> = contacts
        .iter()
        .map(|c| [c.i, c.j])
        .chain(links)
        .chain(state.sliders.iter().map(|s| s.bodies))
        .chain(state.pins.iter().map(|p| p.bodies))
        .collect();
    let leaders = leaders(bodies, &pairs);
    let group_of =
        |c: &Contact<'_>, bodies: &[Body]| leaders[if bodies[c.i].mass > 0. { c.i } else { c.j }];
    let mut groups: Vec<usize> = contacts
        .iter()
        .filter(|c| c.target > 0.)
        .map(|c| group_of(c, bodies))
        .collect();
    groups.sort_unstable();
    groups.dedup();
    for group in groups {
        let gain = |bodies: &[Body]| {
            let (gain, had) = gained(bodies, before, &leaders, group);
            gain - ROUNDING * had
        };
        let full = gain(bodies);
        if full <= 0. {
            continue;
        }
        let aims: Vec<(usize, f64)> = contacts
            .iter()
            .enumerate()
            .filter(|(_, c)| c.target > 0. && group_of(c, bodies) == group)
            .map(|(index, c)| (index, c.target))
            .collect();
        let mut kept = Solved::of(bodies, contacts, state, pulls, outcome);
        // The part of the bounce and the gain: too little and too much bounce.
        let mut low: Option<(f64, f64)> = None;
        let mut high = (1., full);
        for _ in 0..TRIES {
            let part = low.map_or(0., |(low, lost)| {
                // The gain grows with the square of the part, so a straight line is a
                // good guess, as long as it does not creep up from one side.
                let line = low + (high.0 - low) * lost / (lost - high.1);
                let margin = 0.1 * (high.0 - low);
                line.clamp(low + margin, high.0 - margin)
            });
            for &(index, aim) in &aims {
                contacts[index].target = part * aim;
            }
            outcome = velocity_phase(bodies, contacts, state, (pins, &mut *pulls), budget, false)?;
            let now = gain(bodies);
            if now > 0. {
                high = (part, now);
                if low.is_none() {
                    // Not even a dead stop helps, so the bounce is not the reason.
                    break;
                }
            } else {
                low = Some((part, now));
                kept = Solved::of(bodies, contacts, state, pulls, outcome);
            }
            if low.is_some_and(|(low, _)| high.0 - low < CLOSE) {
                break;
            }
        }
        outcome = kept.restore(bodies, contacts, state, pulls);
        // The solves for the next groups must leave this one as it is.
        let part = low.map_or(1., |(low, _)| low);
        for (index, aim) in aims {
            contacts[index].target = part * aim;
        }
    }
    Ok(outcome)
}
