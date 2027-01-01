//! Solves all contacts of a group together, for when sweeps over one contact
//! after the other do not settle.
//!
//! Sweeps can go around in circles where parts are wedged, and creep where an
//! impulse can run around a loop of contacts without moving anything. Here the
//! contacts are first a little soft, which gives every problem a solution that
//! Newton's method finds. They are then made harder step by step. The error
//! that is left is the softness times the impulse, so it vanishes with the
//! softness if the hard contacts have a solution at all.

use super::{Body, Contact, V, add, cross, dot, friction_in_plane, scale, sub, tangents};

/// Largest group of contacts worth solving at once. The work grows with the
/// third power of their number.
const LARGEST_GROUP: usize = 96;
/// Softness of the contacts as a part of how easily they move: the first, and
/// the one at which to stop.
const SOFTEST: f64 = 1e-1;
const HARDEST: f64 = 1e-10;
/// Newton steps before some more sweeps have to bring it closer.
const NEWTON: usize = 40;
/// Speed in m/s that counts as solved.
const DONE: f64 = 1e-9;

/// Contacts as numbers. Each has three entries: along its normal and along two
/// directions in its plane.
struct Group {
    /// Velocity per impulse, one row after the other.
    response: Vec<f64>,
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

    /// Velocity per impulse of an entry on itself, in contacts this soft.
    fn own(&self, entry: usize, softness: f64) -> f64 {
        self.row(entry)[entry] + softness / self.weight[entry / 3]
    }

    fn velocity(&self, impulse: &[f64], softness: f64) -> Vec<f64> {
        (0..self.size())
            .map(|k| {
                let moved: f64 = self.row(k).iter().zip(impulse).map(|(w, j)| w * j).sum();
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
            for (v, w) in velocity.iter_mut().zip(self.row(entry)) {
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
            let [p, q] = friction_in_plane(own, free, self.friction[contact] * press);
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
            for k in 0..size {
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

    /// The best impulses that were found.
    fn solve(&self) -> Vec<f64> {
        let mut impulse = vec![0.; self.size()];
        let mut best = (f64::INFINITY, impulse.clone());
        let mut softness = SOFTEST;
        while softness > 0.5 * HARDEST {
            let mut swept = impulse.clone();
            for sweeps in [0, 20, 40, 80, 160, 320, 640] {
                for _ in 0..sweeps {
                    self.sweep(&mut swept, softness);
                }
                let mut found = swept.clone();
                let done = self.newton(&mut found, softness);
                impulse = found;
                if done {
                    break;
                }
            }
            let left = self.sweep(&mut impulse.clone(), 0.);
            if left < best.0 {
                best = (left, impulse.clone());
            }
            if left < DONE {
                break;
            }
            softness *= 0.1;
        }
        best.1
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

/// Solves linear equations by elimination, taking the largest pivot.
fn solve(mut rows: Vec<f64>, mut right: Vec<f64>) -> Option<Vec<f64>> {
    let size = right.len();
    for k in 0..size {
        let pivot = (k..size).max_by(|&a, &b| {
            let value = |row: usize| rows[row * size + k].abs();
            value(a).total_cmp(&value(b))
        })?;
        if pivot != k {
            let (upper, lower) = rows.split_at_mut(pivot * size);
            upper[k * size..][..size].swap_with_slice(&mut lower[..size]);
            right.swap(k, pivot);
        }
        let (upper, lower) = rows.split_at_mut((k + 1) * size);
        let top = &upper[k * size..];
        if top[k] == 0. || !top[k].is_finite() {
            return None;
        }
        for (offset, row) in lower.chunks_exact_mut(size).enumerate() {
            let factor = row[k] / top[k];
            if factor != 0. {
                for (to, from) in row[k..].iter_mut().zip(&top[k..]) {
                    *to -= factor * from;
                }
                right[k + 1 + offset] -= factor * right[k];
            }
        }
    }
    for k in (0..size).rev() {
        let known: f64 = (k + 1..size).map(|i| rows[k * size + i] * right[i]).sum();
        right[k] = (right[k] - known) / rows[k * size + k];
    }
    right.iter().all(|v| v.is_finite()).then_some(right)
}

/// Whether the direct solve covers everything that acts at this contact.
pub(super) fn covers(contact: &Contact<'_>) -> bool {
    contact.exact_friction
        && contact.restitution == 0.
        && contact.rolling_friction == 0.
        && contact.torsional_friction == 0.
}

/// Pairs that act on each other through the bodies they move.
fn groups(bodies: &[Body], pairs: &[[usize; 2]]) -> Vec<Vec<usize>> {
    let mut leader: Vec<usize> = (0..bodies.len()).collect();
    let find = |leader: &[usize], mut body: usize| {
        while leader[body] != body {
            body = leader[body];
        }
        body
    };
    let moves = |body: usize| bodies[body].mass > 0.;
    for &[i, j] in pairs.iter().filter(|[i, j]| moves(*i) && moves(*j)) {
        let (a, b) = (find(&leader, i), find(&leader, j));
        leader[a.max(b)] = a.min(b);
    }
    let mut groups = vec![Vec::new(); bodies.len()];
    for (index, &[i, j]) in pairs.iter().enumerate() {
        groups[find(&leader, if moves(i) { i } else { j })].push(index);
    }
    groups.retain(|group| !group.is_empty() && group.len() <= LARGEST_GROUP);
    groups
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
            response,
        }
        .solve();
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
            response,
        }
        .solve();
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
