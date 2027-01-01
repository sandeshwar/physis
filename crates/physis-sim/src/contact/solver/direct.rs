//! Solves all contacts of a group together, for when sweeps over one contact
//! after the other do not settle.
//!
//! Sweeps can go around in circles where parts are wedged, and creep where an
//! impulse can run around a loop of contacts without moving anything. Here the
//! contacts are first a little soft, which gives every problem a solution that
//! Newton's method finds. They are then made harder step by step. The error
//! that is left is the softness times the impulse, so it vanishes with the
//! softness if the hard contacts have a solution at all.

use std::collections::HashMap;
use std::ops::Range;

use super::{Body, Contact, Grip, V, add, cross, dot, leaders, scale, sub, tangents};

/// Largest group of contacts worth solving at once. The work grows with the
/// third power of their number.
const LARGEST_GROUP: usize = 96;
/// Softness of the contacts as a part of how easily they move: the first, and
/// the one at which to stop.
const SOFTEST: f64 = 1e-1;
const HARDEST: f64 = 1e-10;
/// The first one when it starts from the impulses of the sweeps.
const FROM_SWEEPS: f64 = 1e-4;
/// Newton steps with a line search before giving up.
const NEWTON: usize = 40;
/// Newton steps without one. The first few are whole, which is all that most groups need.
const WHOLE: usize = 8;
const HALVES: Strides = Strides {
    count: 60,
    part: 0.5,
};
const HALVES_LONGER: Strides = Strides {
    count: 100,
    part: 0.5,
};
const THIRDS: Strides = Strides {
    count: 100,
    part: 0.3,
};
/// Speed in m/s that counts as solved.
const DONE: f64 = 1e-9;

/// Softness while taking away the error that it leaves, how often to do that, and the
/// speed in m/s at which there is nothing left to take.
const POLISHING: f64 = 1e-7;
const POLISH: usize = 6;
const POLISHED: f64 = 1e-13;

/// Speed in m/s from which polishing gets there.
const CLOSE: f64 = 1e-6;

/// How many Newton steps to take, and how much of each.
#[derive(Clone, Copy)]
struct Strides {
    count: usize,
    part: f64,
}

/// Contacts as numbers. Each has three entries: along its normal and along two
/// directions in its plane.
struct Group {
    /// Velocity per impulse, one row after the other.
    response: Vec<f64>,
    /// For each contact, the entries that can move it. The response to others is zero.
    /// With neighbours next to each other, as [`line_up`] puts them, these are few.
    reach: Vec<Range<usize>>,
    /// Velocity without any impulse.
    free: Vec<f64>,
    /// Least normal velocity of each contact.
    target: Vec<f64>,
    friction: Vec<f64>,
    /// How hard each contact is to move: impulse per velocity.
    weight: Vec<f64>,
}

impl Group {
    fn size(&self) -> usize {
        self.free.len()
    }

    fn row(&self, index: usize) -> &[f64] {
        &self.response[index * self.size()..][..self.size()]
    }

    /// The part of a row that is not zero, and where it starts.
    fn near(&self, index: usize) -> (usize, &[f64]) {
        let reach = self.reach[index / 3].clone();
        (reach.start, &self.row(index)[reach])
    }

    /// Velocity per impulse of an entry on itself, in contacts this soft.
    fn own(&self, entry: usize, softness: f64) -> f64 {
        self.row(entry)[entry] + softness / self.weight[entry / 3]
    }

    fn velocity(&self, impulse: &[f64], softness: f64) -> Vec<f64> {
        (0..self.size())
            .map(|k| {
                let (start, row) = self.near(k);
                let moved: f64 = row.iter().zip(&impulse[start..]).map(|(w, j)| w * j).sum();
                self.free[k] + moved + softness / self.weight[k / 3] * impulse[k]
            })
            .collect()
    }

    /// One sweep. Returns the largest change, as a speed.
    fn sweep(&self, impulse: &mut [f64], softness: f64) -> f64 {
        let mut velocity = self.velocity(impulse, softness);
        let mut largest: f64 = 0.;
        let change = |velocity: &mut [f64], entry: usize, by: f64| {
            // The response is symmetric, so a row is also a column.
            let (start, row) = self.near(entry);
            for (v, w) in velocity[start..].iter_mut().zip(row) {
                *v += w * by;
            }
            velocity[entry] += softness / self.weight[entry / 3] * by;
        };
        for (contact, &target) in self.target.iter().enumerate() {
            let [n, u, v] = entries(contact);
            let press = (impulse[n] + (target - velocity[n]) / self.own(n, softness)).max(0.);
            let by = press - impulse[n];
            impulse[n] = press;
            change(&mut velocity, n, by);
            let own = [self.own(u, softness), self.row(u)[v], self.own(v, softness)];
            let (x, y) = (impulse[u], impulse[v]);
            let free = [
                velocity[u] - own[0] * x - own[1] * y,
                velocity[v] - own[1] * x - own[2] * y,
            ];
            let [p, q] = Grip::new(own).friction(free, self.friction[contact] * press);
            impulse[u] = p;
            impulse[v] = q;
            change(&mut velocity, u, p - x);
            change(&mut velocity, v, q - y);
            let moved = by.abs() + (p - x).hypot(q - y);
            largest = largest.max(moved / self.weight[contact]);
        }
        largest
    }

    /// How far the impulses are from obeying the laws of contact and friction, as
    /// speeds. Impulses that obey them do not change when the velocity they leave
    /// pushes them and the laws then limit them.
    fn error(&self, impulse: &[f64], softness: f64) -> Vec<f64> {
        let velocity = self.velocity(impulse, softness);
        let mut error = vec![0.; self.size()];
        for contact in 0..self.target.len() {
            let [n, u, v] = entries(contact);
            let weight = self.weight[contact];
            let Push { press, pull, part } = self.push(contact, impulse, &velocity);
            error[n] = (impulse[n] - press.max(0.)) / weight;
            error[u] = (impulse[u] - part * pull[0]) / weight;
            error[v] = (impulse[v] - part * pull[1]) / weight;
        }
        error
    }

    /// Derivative of the error by the impulses times their weights.
    fn slope(&self, impulse: &[f64], softness: f64) -> Vec<f64> {
        let size = self.size();
        let velocity = self.velocity(impulse, softness);
        let mut slope = vec![0.; size * size];
        for contact in 0..self.target.len() {
            let [n, u, v] = entries(contact);
            let weight = self.weight[contact];
            let Push { press, pull, part } = self.push(contact, impulse, &velocity);
            let size_of_pull = pull[0].hypot(pull[1]);
            for k in self.reach[contact].clone() {
                let scale = self.weight[k / 3];
                let by = |entry: usize| {
                    let same = f64::from(u8::from(entry == k));
                    let soft = same * softness / weight;
                    (same - weight * (self.row(entry)[k] + soft)) * scale
                };
                let (dn, du, dv) = (by(n), by(u), by(v));
                let pn = if press > 0. { dn } else { 0. };
                let (pu, pv) = if part == 1. {
                    (du, dv)
                } else if press > 0. {
                    let (cos, sin) = (pull[0] / size_of_pull, pull[1] / size_of_pull);
                    let along = cos * du + sin * dv;
                    let more = self.friction[contact] * dn - part * along;
                    (part * du + cos * more, part * dv + sin * more)
                } else {
                    (0., 0.)
                };
                for (entry, kept) in [(n, pn), (u, pu), (v, pv)] {
                    let same = f64::from(u8::from(entry == k)) * scale;
                    slope[entry * size + k] = (same - kept) / weight;
                }
            }
        }
        slope
    }

    /// The impulse of a contact after its velocity has pushed it.
    fn push(&self, contact: usize, impulse: &[f64], velocity: &[f64]) -> Push {
        let [n, u, v] = entries(contact);
        let weight = self.weight[contact];
        let press = impulse[n] - weight * (velocity[n] - self.target[contact]);
        let pull = [u, v].map(|k| impulse[k] - weight * velocity[k]);
        let limit = self.friction[contact] * press.max(0.);
        let size = pull[0].hypot(pull[1]);
        let part = if size <= limit { 1. } else { limit / size };
        Push { press, pull, part }
    }

    /// Newton's method with a line search. Whether it got there.
    fn newton(&self, impulse: &mut Vec<f64>, softness: f64) -> bool {
        for _ in 0..NEWTON {
            let error = self.error(impulse, softness);
            if largest(&error) < DONE {
                return true;
            }
            let Some(better) = self.downhill(impulse, &error, softness) else {
                return false;
            };
            *impulse = better;
        }
        largest(&self.error(impulse, softness)) < DONE
    }

    /// One step of it, or nothing if no way leads down.
    fn downhill(&self, impulse: &[f64], error: &[f64], softness: f64) -> Option<Vec<f64>> {
        let size = self.size();
        let slope = self.slope(impulse, softness);
        let before: f64 = error.iter().map(|e| e * e).sum();
        let walk = |step: &[f64]| {
            let mut part = 1.;
            while part > 1e-3 {
                let next: Vec<f64> = (0..size)
                    .map(|k| impulse[k] - part * self.weight[k / 3] * step[k])
                    .collect();
                let after: f64 = self.error(&next, softness).iter().map(|e| e * e).sum();
                if after < before * (1. - 1e-4 * part) {
                    return Some(next);
                }
                part *= 0.5;
            }
            None
        };
        if let Some(next) = solve(slope.clone(), error.to_vec()).and_then(|step| walk(&step)) {
            return Some(next);
        }
        // The plain step leads nowhere at a kink. Turn towards the steepest way.
        let mut square = vec![0.; size * size];
        let mut right = vec![0.; size];
        for (row, miss) in slope.chunks_exact(size).zip(error) {
            for (i, a) in row.iter().enumerate().filter(|(_, a)| **a != 0.) {
                right[i] += a * miss;
                for (to, b) in square[i * size..][..size].iter_mut().zip(row) {
                    *to += a * b;
                }
            }
        }
        let mean = (0..size).map(|k| square[k * size + k]).sum::<f64>() / size as f64;
        [1e-10, 1e-7, 1e-4, 1e-2].into_iter().find_map(|turn| {
            let mut square = square.clone();
            for k in 0..size {
                square[k * size + k] += turn * mean;
            }
            walk(&solve(square, right.clone())?)
        })
    }

    /// The best impulses that were found. Those of the sweeps are one place to start.
    /// Stops trying once the speed that is left is `enough`.
    fn solve(self, swept: Option<Vec<f64>>, enough: f64) -> Vec<f64> {
        let nothing = vec![0.; self.size()];
        let mut best = self.harden(nothing.clone(), SOFTEST, HALVES, false);
        for (start, softness, strides) in [
            (Some(nothing), SOFTEST, THIRDS),
            (swept, FROM_SWEEPS, HALVES_LONGER),
        ] {
            if let Some(start) = start.filter(|_| best.0 > enough) {
                let other = self.harden(start, softness, strides, true);
                if other.0 < best.0 {
                    best = other;
                }
            }
        }
        self.polish(best).1
    }

    /// Takes away the error that soft contacts leave. Here they give way to the change of
    /// the impulses only, which vanishes when this is repeated.
    fn polish(mut self, mut best: (f64, Vec<f64>)) -> (f64, Vec<f64>) {
        let free = self.free.clone();
        for _ in 0..POLISH {
            if best.0 < POLISHED {
                break;
            }
            for (k, free) in free.iter().enumerate() {
                self.free[k] = free - POLISHING / self.weight[k / 3] * best.1[k];
            }
            let mut impulse = best.1.clone();
            let mut error = self.error(&impulse, POLISHING);
            for _ in 0..WHOLE {
                let left = largest(&error);
                let Some(step) = solve(self.slope(&impulse, POLISHING), error) else {
                    break;
                };
                let next: Vec<f64> = (0..self.size())
                    .map(|k| impulse[k] - self.weight[k / 3] * step[k])
                    .collect();
                error = self.error(&next, POLISHING);
                if largest(&error) >= left {
                    break;
                }
                impulse = next;
            }
            self.free.clone_from(&free);
            let left = self.sweep(&mut impulse.clone(), 0.);
            if left >= best.0 {
                break;
            }
            best = (left, impulse);
        }
        best
    }

    /// Makes the contacts harder step by step. Newton's method can miss one step and
    /// still find the next one. What the strides miss, a line search may find if it
    /// `searches` too. Returns the speed that is left and the impulses.
    fn harden(
        &self,
        mut impulse: Vec<f64>,
        mut softness: f64,
        strides: Strides,
        searches: bool,
    ) -> (f64, Vec<f64>) {
        let mut best = (f64::INFINITY, impulse.clone());
        while softness > 0.5 * HARDEST {
            let (mut next, done) = self.stride(impulse.clone(), softness, strides);
            if !done && searches && self.newton(&mut impulse, softness) {
                next = impulse;
            }
            impulse = next;
            let left = self.sweep(&mut impulse.clone(), 0.);
            if left < best.0 {
                best = (left, impulse.clone());
            }
            if left < DONE {
                break;
            }
            softness *= 0.1;
        }
        best
    }

    /// Newton's method without asking each step to come closer. At the kinks of friction
    /// that gets further than a line search, which gets stuck there, and shorter steps
    /// keep it from jumping back and forth. Returns the best it met and whether that is
    /// the solution.
    fn stride(&self, mut impulse: Vec<f64>, softness: f64, strides: Strides) -> (Vec<f64>, bool) {
        let mut best = (f64::INFINITY, impulse.clone());
        for count in 0..strides.count {
            let error = self.error(&impulse, softness);
            let left = largest(&error);
            if left < best.0 {
                best = (left, impulse.clone());
            }
            if left < DONE {
                break;
            }
            let Some(step) = solve(self.slope(&impulse, softness), error) else {
                break;
            };
            let part = if count < WHOLE { 1. } else { strides.part };
            for (k, by) in step.iter().enumerate() {
                impulse[k] -= part * self.weight[k / 3] * by;
            }
        }
        (best.1, best.0 < DONE)
    }
}

/// An impulse that the laws have not limited yet: along the normal, across it, and
/// the part of the latter that friction allows.
struct Push {
    press: f64,
    pull: [f64; 2],
    part: f64,
}

/// Where a contact has its three entries.
fn entries(contact: usize) -> [usize; 3] {
    [0, 1, 2].map(|k| 3 * contact + k)
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0., |most, v| {
        if v.is_nan() {
            f64::INFINITY
        } else {
            most.max(v.abs())
        }
    })
}

/// Solves linear equations by elimination, taking the largest pivot. Fast if the numbers
/// that are not zero lie near the diagonal.
fn solve(mut rows: Vec<f64>, mut right: Vec<f64>) -> Option<Vec<f64>> {
    let size = right.len();
    // Behind this, each row has only zeros.
    let mut ends: Vec<usize> = rows
        .chunks_exact(size)
        .map(|row| {
            row.iter()
                .rposition(|&v| v != 0.)
                .map_or(0, |last| last + 1)
        })
        .collect();
    // No row above this one starts later than it does.
    let mut lowest = vec![0; size];
    for (index, row) in rows.chunks_exact(size).enumerate() {
        if let Some(first) = row.iter().position(|&v| v != 0.) {
            lowest[first] = lowest[first].max(index + 1);
        }
    }
    let mut last = 0;
    for k in 0..size {
        last = lowest[k].max(last).max(k + 1);
        let pivot = (k..last).max_by(|&a, &b| {
            let value = |row: usize| rows[row * size + k].abs();
            value(a).total_cmp(&value(b))
        })?;
        if pivot != k {
            let (upper, lower) = rows.split_at_mut(pivot * size);
            upper[k * size..][..size].swap_with_slice(&mut lower[..size]);
            right.swap(k, pivot);
            ends.swap(k, pivot);
        }
        let (upper, lower) = rows.split_at_mut((k + 1) * size);
        let end = ends[k];
        let top = &upper[k * size..][..end.max(k + 1)];
        if top[k] == 0. || !top[k].is_finite() {
            return None;
        }
        for (offset, row) in lower.chunks_exact_mut(size).take(last - k - 1).enumerate() {
            let factor = row[k] / top[k];
            if factor != 0. {
                for (to, from) in row[k..].iter_mut().zip(&top[k..]) {
                    *to -= factor * from;
                }
                let index = k + 1 + offset;
                right[index] -= factor * right[k];
                ends[index] = ends[index].max(end);
            }
        }
    }
    for k in (0..size).rev() {
        let known: f64 = (k + 1..ends[k])
            .map(|i| rows[k * size + i] * right[i])
            .sum();
        right[k] = (right[k] - known) / rows[k * size + k];
    }
    right.iter().all(|v| v.is_finite()).then_some(right)
}

/// Whether the direct solve covers everything that acts at this contact.
pub(super) fn covers(contact: &Contact<'_>) -> bool {
    contact.grip.is_some()
        && contact.restitution == 0.
        && contact.rolling_friction == 0.
        && contact.torsional_friction == 0.
}

/// Pairs that act on each other through the bodies they move.
fn groups(bodies: &[Body], pairs: &[[usize; 2]]) -> Vec<Vec<usize>> {
    let leaders = leaders(bodies, pairs);
    let mut groups = vec![Vec::new(); bodies.len()];
    for (index, &[i, j]) in pairs.iter().enumerate() {
        groups[leaders[if bodies[i].mass > 0. { i } else { j }]].push(index);
    }
    groups.retain(|group| !group.is_empty() && group.len() <= LARGEST_GROUP);
    groups
        .into_iter()
        .map(|group| line_up(bodies, pairs, group))
        .collect()
}

/// The same pairs, so that those with a body in common come soon after each other. It
/// goes from neighbour to neighbour, starting at one end.
fn line_up(bodies: &[Body], pairs: &[[usize; 2]], group: Vec<usize>) -> Vec<usize> {
    let mut of_body: HashMap<usize, Vec<usize>> = HashMap::new();
    for (place, &index) in group.iter().enumerate() {
        for body in pairs[index].into_iter().filter(|&b| bodies[b].mass > 0.) {
            of_body.entry(body).or_default().push(place);
        }
    }
    let walk = |start: usize| {
        let mut seen = vec![false; group.len()];
        let mut order = vec![start];
        seen[start] = true;
        let mut next = 0;
        while next < order.len() {
            for body in pairs[group[order[next]]] {
                for &place in of_body.get(&body).into_iter().flatten() {
                    if !seen[place] {
                        seen[place] = true;
                        order.push(place);
                    }
                }
            }
            next += 1;
        }
        order
    };
    // What a walk reaches last lies at one end.
    let end = *walk(0).last().expect("a group is not empty");
    walk(end).into_iter().map(|place| group[place]).collect()
}

/// For each contact, the entries from the first to the last one that can move it.
fn reaches(response: &[f64], size: usize) -> Vec<Range<usize>> {
    (0..size)
        .step_by(3)
        .map(|contact| {
            let rows = (contact..contact + 3).map(|k| &response[k * size..][..size]);
            let ends = rows.filter_map(|row| {
                let first = row.iter().position(|&w| w != 0.)?;
                Some((first, row.iter().rposition(|&w| w != 0.)? + 1))
            });
            let (from, to) = ends.fold((contact, contact + 3), |(from, to), (first, end)| {
                (from.min(first), to.max(end))
            });
            from..to
        })
        .collect()
}

/// An impulse along one direction at a contact, and how it turns both bodies.
struct Entry {
    bodies: [usize; 2],
    along: V,
    turn: [V; 2],
    spin: [V; 2],
}

/// Relative velocity per impulse for each pair of entries, row after row.
fn responses(bodies: &[Body], entries: &[Entry]) -> Vec<f64> {
    let between = |a: &Entry, b: &Entry| {
        let mut sum = 0.;
        for (side, &body) in a.bodies.iter().enumerate() {
            for (end, _) in b.bodies.iter().enumerate().filter(|(_, b)| **b == body) {
                let push = bodies[body].inverse_mass() * dot(a.along, b.along);
                let moved = push + dot(a.spin[side], b.turn[end]);
                sum += if side == end { moved } else { -moved };
            }
        }
        sum
    };
    let rows = entries.iter();
    rows.flat_map(|a| entries.iter().map(move |b| between(a, b)))
        .collect()
}

fn weights(response: &[f64], size: usize) -> Vec<f64> {
    (0..size)
        .step_by(3)
        .map(|k| (k..k + 3).map(|k| response[k * size + k]).sum::<f64>())
        .map(f64::recip)
        .collect()
}

/// Replaces the impulses of the contacts by ones that solve each group at once.
pub(super) fn settle(bodies: &mut [Body], contacts: &mut [Contact<'_>]) {
    let pairs: Vec<_> = contacts.iter().map(|c| [c.i, c.j]).collect();
    for group in groups(bodies, &pairs) {
        let entries: Vec<Entry> = group
            .iter()
            .flat_map(|&index| {
                let c = &contacts[index];
                let (u, v) = tangents(c.normal);
                [c.normal, u, v].map(|along| {
                    let turn = [cross(c.first.arm, along), cross(c.second.arm, along)];
                    Entry {
                        bodies: [c.i, c.j],
                        along,
                        turn,
                        spin: [c.first.spin(turn[0]), c.second.spin(turn[1])],
                    }
                })
            })
            .collect();
        let size = entries.len();
        let response = responses(bodies, &entries);
        let current: Vec<f64> = entries
            .iter()
            .enumerate()
            .map(|(k, entry)| {
                let c = &contacts[group[k / 3]];
                let impulse = add(scale(c.normal, c.normal_impulse), c.tangent_impulse);
                dot(entry.along, impulse)
            })
            .collect();
        let free = entries
            .iter()
            .enumerate()
            .map(|(k, entry)| {
                let c = &contacts[group[k / 3]];
                let relative = sub(
                    c.first.velocity(&bodies[c.i]),
                    c.second.velocity(&bodies[c.j]),
                );
                let row = &response[k * size..][..size];
                let given: f64 = row.iter().zip(&current).map(|(w, j)| w * j).sum();
                dot(relative, entry.along) - given
            })
            .collect();
        let found = Group {
            free,
            target: group.iter().map(|&index| contacts[index].target).collect(),
            friction: group
                .iter()
                .map(|&index| contacts[index].friction)
                .collect(),
            weight: weights(&response, size),
            reach: reaches(&response, size),
            response,
        }
        .solve(Some(current), CLOSE);
        for (&index, [press, x, y]) in group.iter().zip(found.as_chunks().0) {
            let c = &mut contacts[index];
            let (u, v) = tangents(c.normal);
            let tangent = add(scale(u, *x), scale(v, *y));
            let by = add(
                scale(c.normal, press - c.normal_impulse),
                sub(tangent, c.tangent_impulse),
            );
            c.normal_impulse = *press;
            c.tangent_impulse = tangent;
            c.first.impulse(&mut bodies[c.i], by);
            c.second.impulse(&mut bodies[c.j], scale(by, -1.));
        }
    }
}

/// Moves overlapping bodies apart together, each as little as possible for its
/// mass. Takes pairs with the normal and the depth of their overlap, where a
/// negative depth is a gap that may be used up. This is the same problem as for
/// velocities, without turning and friction.
pub(super) fn part(bodies: &mut [Body], overlaps: &[([usize; 2], V, f64)]) {
    let pairs: Vec<_> = overlaps.iter().map(|(pair, ..)| *pair).collect();
    for group in groups(bodies, &pairs) {
        // Lengths as parts of the deepest overlap.
        let unit = group.iter().map(|&k| overlaps[k].2).fold(0., f64::max);
        if unit <= 0. {
            continue;
        }
        let entries: Vec<Entry> = group
            .iter()
            .flat_map(|&index| {
                let (bodies, normal, _) = overlaps[index];
                let (u, v) = tangents(normal);
                [normal, u, v].map(|along| Entry {
                    bodies,
                    along,
                    turn: [[0.; 3]; 2],
                    spin: [[0.; 3]; 2],
                })
            })
            .collect();
        let response = responses(bodies, &entries);
        let found = Group {
            free: vec![0.; entries.len()],
            target: group.iter().map(|&k| overlaps[k].2 / unit).collect(),
            friction: vec![0.; group.len()],
            weight: weights(&response, entries.len()),
            reach: reaches(&response, entries.len()),
            response,
        }
        .solve(None, DONE);
        for (&index, [press, ..]) in group.iter().zip(found.as_chunks::<3>().0) {
            let ([i, j], normal, _) = overlaps[index];
            let push = scale(normal, press * unit);
            for (body, push) in [(i, push), (j, scale(push, -1.))] {
                let b = &mut bodies[body];
                b.position = add(b.position, scale(push, b.inverse_mass()));
            }
        }
    }
}
