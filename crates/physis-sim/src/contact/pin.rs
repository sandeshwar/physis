//! Points of two bodies that stay together, for ball joints and hinges.
//!
//! All pins are solved at once. As for a rod, a first impulse at the old
//! position makes the points meet at the end of the step, and a second one at
//! the new position makes them move alike (RATTLE). Without contacts this
//! neither gains nor loses energy in the long run.
use super::{Body, Shape, V, World, add, cross, dot, norm, rotate, scale, sub, unrotate};

/// Gap in m that still counts as closed, per metre of the lengths involved.
const GAP: f64 = 1e-9;
/// Part of its own stiffness that is added to each condition, so that several
/// pins can hold the same thing. Repeating the solve removes the effect.
const SOFT: f64 = 1e-9;
/// Largest turn in radians by which an overlap is removed in one go.
const LARGEST_TURN: f64 = 0.05;

/// Two points that stay together. Each body can turn around them.
#[derive(Clone, Debug)]
pub struct Pin {
    /// Indices in [World::bodies].
    pub bodies: [usize; 2],
    /// The point in the coordinates of each body.
    points: [V; 2],
    /// Directions in the coordinates of the first body in which the points
    /// cannot move apart.
    held: Vec<V>,
}

/// What a pin did in a part of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinPush {
    /// Number of the pin.
    pub pin: usize,
    /// Indices in [World::bodies].
    pub bodies: [usize; 2],
    /// Where it is, in world coordinates.
    pub position: V,
    /// Impulse on the first body in N s. The second got the opposite.
    pub impulse: V,
    /// Simulated time in seconds. What a pin does on the way from one moment to
    /// the next is counted in the middle.
    pub time: f64,
}

impl World {
    /// Hold two bodies together at a point in world coordinates. They can turn
    /// around it in all directions, and still touch each other elsewhere.
    ///
    /// With `free`, a direction in world coordinates, the points can move apart
    /// along it. The direction turns with the first body.
    ///
    /// A body that cannot turn, or whose turning is not followed, can be held
    /// only at its centre, and a plane anywhere.
    ///
    /// ```
    /// use physis_sim::contact::{Body, World};
    /// use physis_sim::geometry::Mesh;
    /// // A stick of 1 m hangs from a fixed ball.
    /// let stick = Mesh::from_obj("v -0.5 0 0\nv 0.5 0 0\nv 0 0.1 0\nv 0 0 0.1\n\
    ///                             f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4")?;
    /// let mut world = World::new([0., 0., -9.81]);
    /// let hook = world.add(Body::sphere([-1., 0., 0.], 0.01, 0.));
    /// let mut stick = Body::uniform_mesh(stick, 1.)?;
    /// stick.position = [0.; 3];
    /// let stick = world.add(stick);
    /// world.add_pin(hook, stick, [-1., 0., 0.], None)?;
    /// world.step(0.5)?;
    /// let end = world.bodies()[stick].world_point([-1., 0., 0.]);
    /// assert!((end[0] + 1.).abs() < 1e-9 && end[2].abs() < 1e-9);
    /// assert!(world.bodies()[stick].position[2] < -0.5);
    /// # Ok::<(), String>(())
    /// ```
    pub fn add_pin(
        &mut self,
        i: usize,
        j: usize,
        point: V,
        free: Option<V>,
    ) -> Result<usize, String> {
        if i == j || i >= self.bodies.len() || j >= self.bodies.len() {
            return Err("a pin requires two distinct existing body indices".into());
        }
        if !self.links.is_empty() || !self.sliders.is_empty() {
            return Err("pins cannot share a world with links or sliders".into());
        }
        if !point.iter().all(|x| x.is_finite()) {
            return Err("a pin needs a finite place".into());
        }
        let first = &self.bodies[i];
        let across = match free {
            None => vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            Some(free) => {
                let length = norm(free);
                if !length.is_normal() || !length.recip().is_finite() {
                    return Err("the free direction of a pin must be finite and not zero".into());
                }
                let free = scale(free, length.recip());
                let least =
                    (0..3).fold(0, |k, i| if free[i].abs() < free[k].abs() { i } else { k });
                let mut other = [0.; 3];
                other[least] = 1.;
                let u = cross(free, other);
                let u = scale(u, norm(u).recip());
                vec![u, cross(free, u)]
            }
        };
        let pin = Pin {
            bodies: [i, j],
            points: [i, j].map(|k| {
                let body = &self.bodies[k];
                unrotate(body.orientation, sub(point, body.position))
            }),
            held: across
                .into_iter()
                .map(|v| unrotate(first.orientation, v))
                .collect(),
        };
        for (k, at) in pin.bodies.into_iter().zip(pin.points) {
            let body = &self.bodies[k];
            let turns = body.mesh_rotation_enabled();
            let fixed = body.mass == 0. || matches!(body.shape, Shape::Plane { .. });
            if !turns && !fixed && norm(at) > GAP * body.position.map(f64::abs).iter().sum::<f64>()
            {
                return Err(format!(
                    "body {k} does not turn, so a pin can hold it only at its centre"
                ));
            }
        }
        self.pins.push(pin);
        self.cache.clear();
        Ok(self.pins.len() - 1)
    }

    /// Hinge two bodies together: they can only turn around a pin with this
    /// middle, direction and length, which is held at both ends. Returns the
    /// numbers of the two [pins](Self::add_pin) at its ends.
    pub fn add_hinge(
        &mut self,
        i: usize,
        j: usize,
        middle: V,
        axis: V,
        length: f64,
    ) -> Result<[usize; 2], String> {
        let size = norm(axis);
        if !(length.is_normal() && length > 0. && size.is_normal() && size.recip().is_finite()) {
            return Err("a hinge needs a direction and a length above zero".into());
        }
        let half = scale(axis, 0.5 * length / size);
        // Only one end stops it from sliding along itself.
        let low = self.add_pin(i, j, sub(middle, half), None)?;
        let high = self.add_pin(i, j, add(middle, half), Some(axis))?;
        Ok([low, high])
    }

    /// Pins in insertion order.
    pub fn pins(&self) -> &[Pin] {
        &self.pins
    }

    /// Remove all pins.
    pub fn clear_pins(&mut self) {
        self.pins.clear();
        self.pushes.clear();
        self.cache.clear();
    }

    /// What the pins did in the last [step](Self::step).
    pub fn pin_pushes(&self) -> &[PinPush] {
        &self.pushes
    }

    /// Change the speeds so that pinned points move alike again, with the impulses
    /// that the pins would give. For use after the speed of a body was set.
    pub fn match_pins(&mut self) -> Result<(), String> {
        let mut pulls = vec![[0.; 3]; self.pins.len()];
        // Redundant pins are a little soft, so once is not always enough.
        for _ in 0..4 {
            let Some(system) = System::new(&self.pins, &self.bodies) else {
                return Ok(());
            };
            system.velocity(&mut self.bodies, &mut pulls)?;
        }
        Ok(())
    }

    /// Largest speed in m/s at which the points of a pin move apart. It is zero
    /// up to rounding after a step, but the speeds that bodies start with may not
    /// fit together.
    pub fn pin_mismatch(&self) -> f64 {
        System::new(&self.pins, &self.bodies).map_or(0., |system| {
            system
                .speeds(&self.bodies)
                .iter()
                .fold(0., |most, speed| speed.abs().max(most))
        })
    }
}

impl Pin {
    /// Where the pin is, in world coordinates.
    pub fn position(&self, bodies: &[Body]) -> V {
        place(&bodies[self.bodies[0]], self.points[0])
    }
}

/// A point of a body in world coordinates, also for shapes that do not turn.
fn place(body: &Body, point: V) -> V {
    add(body.position, rotate(body.orientation, point))
}

/// How an impulse changes the motion of a body.
struct Response {
    mass: f64,
    /// Columns of the inverse inertia in world coordinates.
    turning: [V; 3],
}

impl Response {
    fn new(body: &Body) -> Self {
        const AXES: [V; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut turning = [[0.; 3]; 3];
        if body.mass > 0. && body.mesh_rotation_enabled() {
            turning = match (&body.mesh_inertia_tensor, body.mesh_inertia) {
                (Some(tensor), _) => {
                    let inverse = tensor.world_inverse(body.orientation);
                    AXES.map(|axis| inverse.apply(axis))
                }
                (None, Some(inertia)) => AXES.map(|axis| scale(axis, inertia.recip())),
                (None, None) => turning,
            };
        }
        Self {
            mass: body.inverse_mass(),
            turning,
        }
    }

    fn turn(&self, [x, y, z]: V) -> V {
        let [a, b, c] = self.turning;
        add(scale(a, x), add(scale(b, y), scale(c, z)))
    }
}

/// One direction in which two points must not move apart.
struct Row {
    pin: usize,
    /// Number of the direction in [`Pin::held`].
    held: usize,
    direction: V,
    bodies: [usize; 2],
    /// Torque of a unit impulse on each body, with the sign of the body.
    twists: [V; 2],
}

/// The conditions of all pins for one placement of the bodies.
pub(super) struct System<'a> {
    pins: &'a [Pin],
    rows: Vec<Row>,
    responses: Vec<Option<Response>>,
    /// Lower triangle of the Cholesky factor, row by row.
    factor: Vec<Vec<f64>>,
}

impl<'a> System<'a> {
    /// `None` if nothing that can move is pinned.
    pub fn new(pins: &'a [Pin], bodies: &[Body]) -> Option<Self> {
        let mut rows = Vec::new();
        let mut responses: Vec<Option<Response>> = Vec::new();
        responses.resize_with(bodies.len(), || None);
        for (number, pin) in pins.iter().enumerate() {
            let pair = pin.bodies.map(|k| &bodies[k]);
            if pair.iter().all(|body| body.mass == 0.) {
                continue;
            }
            for (k, body) in pin.bodies.into_iter().zip(pair) {
                responses[k].get_or_insert_with(|| Response::new(body));
            }
            let arms = [0, 1].map(|k| rotate(pair[k].orientation, pin.points[k]));
            for (held, &direction) in pin.held.iter().enumerate() {
                let direction = rotate(pair[0].orientation, direction);
                rows.push(Row {
                    pin: number,
                    held,
                    direction,
                    bodies: pin.bodies,
                    twists: [
                        cross(arms[0], direction),
                        scale(cross(arms[1], direction), -1.),
                    ],
                });
            }
        }
        if rows.is_empty() {
            return None;
        }
        let mut system = Self {
            pins,
            rows,
            responses,
            factor: Vec::new(),
        };
        system.factorize();
        Some(system)
    }

    /// How fast the points of row `a` move apart after a unit impulse in row `b`.
    fn coupling(&self, a: &Row, b: &Row) -> f64 {
        let mut sum = 0.;
        for x in 0..2 {
            for y in 0..2 {
                if a.bodies[x] != b.bodies[y] {
                    continue;
                }
                if let Some(response) = &self.responses[a.bodies[x]] {
                    let sign = if x == y { 1. } else { -1. };
                    sum += sign * response.mass * dot(a.direction, b.direction)
                        + dot(a.twists[x], response.turn(b.twists[y]));
                }
            }
        }
        sum
    }

    fn factorize(&mut self) {
        let count = self.rows.len();
        let mut factor: Vec<Vec<f64>> = Vec::with_capacity(count);
        for i in 0..count {
            let mut row: Vec<f64> = Vec::with_capacity(i + 1);
            for (j, above) in factor.iter().enumerate() {
                let known: f64 = row.iter().zip(above).map(|(x, y)| x * y).sum();
                row.push((self.coupling(&self.rows[i], &self.rows[j]) - known) / above[j]);
            }
            let own = self.coupling(&self.rows[i], &self.rows[i]);
            let known: f64 = row.iter().map(|x| x * x).sum();
            // What other pins already hold leaves nothing but rounding here.
            row.push((own * (1. + SOFT) - known).max(own * SOFT).sqrt());
            factor.push(row);
        }
        self.factor = factor;
    }

    fn solve(&self, mut x: Vec<f64>) -> Vec<f64> {
        for i in 0..x.len() {
            let known: f64 = (0..i).map(|k| self.factor[i][k] * x[k]).sum();
            x[i] = (x[i] - known) / self.factor[i][i];
        }
        for i in (0..x.len()).rev() {
            let known: f64 = (i + 1..x.len()).map(|k| self.factor[k][i] * x[k]).sum();
            x[i] = (x[i] - known) / self.factor[i][i];
        }
        x
    }

    /// Speed at which each pair of points moves apart along each direction.
    fn speeds(&self, bodies: &[Body]) -> Vec<f64> {
        let speed = |row: &Row| {
            let [a, b] = row.bodies.map(|k| &bodies[k]);
            dot(sub(a.velocity, b.velocity), row.direction)
                + dot(a.angular_velocity, row.twists[0])
                + dot(b.angular_velocity, row.twists[1])
        };
        self.rows.iter().map(speed).collect()
    }

    /// Gap between each pair of points along each direction, and the length that
    /// its rounding error grows with.
    fn gaps(&self, bodies: &[Body]) -> (Vec<f64>, f64) {
        let mut size: f64 = 0.;
        let gap = |row: &Row| {
            let pin = &self.pins[row.pin];
            let [a, b] = [0, 1].map(|k| {
                let body = &bodies[pin.bodies[k]];
                size = size.max(norm(body.position) + norm(pin.points[k]));
                place(body, pin.points[k])
            });
            let direction = rotate(bodies[row.bodies[0]].orientation, pin.held[row.held]);
            dot(sub(a, b), direction)
        };
        let gaps = self.rows.iter().map(gap).collect();
        (gaps, size)
    }

    /// Change of velocity and spin of each body through these impulses.
    fn changes(&self, impulses: &[f64]) -> Vec<(usize, V, V)> {
        let mut sums: Vec<Option<(V, V)>> = vec![None; self.responses.len()];
        for (row, &impulse) in self.rows.iter().zip(impulses) {
            for (k, sign) in [(0, 1.), (1, -1.)] {
                let (push, twist) = sums[row.bodies[k]].get_or_insert(([0.; 3], [0.; 3]));
                *push = add(*push, scale(row.direction, sign * impulse));
                *twist = add(*twist, scale(row.twists[k], impulse));
            }
        }
        let change = |(k, sum): (usize, Option<(V, V)>)| {
            let (push, twist) = sum?;
            let response = self.responses[k].as_ref()?;
            Some((k, scale(push, response.mass), response.turn(twist)))
        };
        sums.into_iter().enumerate().filter_map(change).collect()
    }

    fn kick(&self, bodies: &mut [Body], impulses: &[f64]) {
        for (k, velocity, spin) in self.changes(impulses) {
            let body = &mut bodies[k];
            if body.mass > 0. {
                body.velocity = add(body.velocity, velocity);
                body.angular_velocity = add(body.angular_velocity, spin);
            }
        }
    }

    /// Add impulses to those of each pin.
    fn sum_up(&self, impulses: &[f64], totals: &mut [V]) {
        for (row, &impulse) in self.rows.iter().zip(impulses) {
            totals[row.pin] = add(totals[row.pin], scale(row.direction, impulse));
        }
    }

    /// Make all points move alike. Returns the largest speed that was left.
    pub fn velocity(&self, bodies: &mut [Body], totals: &mut [V]) -> Result<f64, String> {
        let speeds = self.speeds(bodies);
        let most = speeds.iter().fold(0., |most: f64, v| most.max(v.abs()));
        if !most.is_finite() {
            return Err("non-finite pin impulse".into());
        }
        let impulses = self.solve(speeds.iter().map(|speed| -speed).collect());
        self.kick(bodies, &impulses);
        self.sum_up(&impulses, totals);
        Ok(most)
    }

    /// Move the points together without changing any speed. Returns whether that
    /// was needed.
    pub fn project(&self, bodies: &mut [Body]) -> Result<bool, String> {
        let (gaps, size) = self.gaps(bodies);
        let most = gaps.iter().fold(0., |most: f64, gap| most.max(gap.abs()));
        if !most.is_finite() {
            return Err("non-finite pin position".into());
        }
        if most <= 16. * f64::EPSILON * size {
            return Ok(false);
        }
        let pushes = self.solve(gaps.iter().map(|gap| -gap).collect());
        for (k, shift, turn) in self.changes(&pushes) {
            let body = &mut bodies[k];
            if body.mass > 0. {
                body.position = add(body.position, shift);
                body.orientation = turned(body.orientation, turn);
            }
        }
        Ok(most > 1e-12_f64.max(64. * f64::EPSILON * size))
    }

    /// Whether a pin holds this body.
    pub fn holds(&self, body: usize) -> bool {
        self.responses[body].is_some()
    }

    /// Move two bodies apart by `depth` at the point `at`, along `normal`, which points
    /// to the first one. What is pinned to them moves and turns with them, and all of
    /// it as little as possible for its mass. Returns whether the pins let them.
    pub fn part(
        &self,
        bodies: &mut [Body],
        pair: [usize; 2],
        at: V,
        normal: V,
        depth: f64,
    ) -> bool {
        // The motion after a unit impulse there, and then after what the pins do.
        let mut motions = vec![([0.; 3], [0.; 3]); bodies.len()];
        for (k, push) in pair.into_iter().zip([normal, scale(normal, -1.)]) {
            let response = Response::new(&bodies[k]);
            let twist = cross(sub(at, bodies[k].position), push);
            motions[k] = (scale(push, response.mass), response.turn(twist));
        }
        let rate = |motions: &[(V, V)]| {
            let [a, b] = pair.map(|k| {
                let (shift, turn) = motions[k];
                add(shift, cross(turn, sub(at, bodies[k].position)))
            });
            dot(sub(a, b), normal)
        };
        let free = rate(&motions);
        let speeds = self.rows.iter().map(|row| {
            let [a, b] = row.bodies.map(|k| motions[k]);
            dot(b.0, row.direction)
                - dot(a.0, row.direction)
                - dot(a.1, row.twists[0])
                - dot(b.1, row.twists[1])
        });
        let pushes = self.solve(speeds.collect());
        for (k, shift, turn) in self.changes(&pushes) {
            motions[k] = (add(motions[k].0, shift), add(motions[k].1, turn));
        }
        let held = rate(&motions);
        let by = depth / held;
        let most = motions
            .iter()
            .fold(0., |most: f64, m| most.max(norm(m.1) * by));
        if !(held > 1e-6 * free && most < LARGEST_TURN) {
            return false;
        }
        for (body, (shift, turn)) in bodies.iter_mut().zip(motions) {
            if body.mass > 0. {
                body.position = add(body.position, scale(shift, by));
                body.orientation = turned(body.orientation, scale(turn, by));
            }
        }
        true
    }

    /// Let the bodies move for `h` seconds so that the points meet at the end.
    /// `predict` moves one body freely, as `next` already is. Returns the impulse of
    /// each pin at the start of that time.
    pub fn flight(
        &self,
        current: &[Body],
        next: &mut [Body],
        h: f64,
        predict: &dyn Fn(&Body, &mut Body) -> Result<(), String>,
    ) -> Result<Vec<V>, String> {
        let mut totals = vec![[0.; 3]; self.pins.len()];
        if h < super::SHORTEST_FLIGHT {
            return Ok(totals);
        }
        let mut kicked = current.to_vec();
        let mut best = f64::INFINITY;
        for _ in 0..64 {
            for (k, response) in self.responses.iter().enumerate() {
                if response.is_some() {
                    predict(&kicked[k], &mut next[k])?;
                }
            }
            let (gaps, size) = self.gaps(next);
            let most = gaps.iter().fold(0., |most: f64, gap| most.max(gap.abs()));
            if !most.is_finite() {
                return Err("non-finite pin position".into());
            }
            // Stop at rounding level, or when another round no longer helps.
            if most <= 8. * f64::EPSILON * size || (most <= 1e-12 * size && most >= 0.5 * best) {
                return Ok(totals);
            }
            if most > 2. * best && most > GAP * size {
                break;
            }
            best = best.min(most);
            let impulses = self.solve(gaps.iter().map(|gap| -gap / h).collect());
            self.kick(&mut kicked, &impulses);
            self.sum_up(&impulses, &mut totals);
        }
        Err("pins did not meet; reduce the contact time step".into())
    }

    /// Whether all points are together.
    pub fn check(&self, bodies: &[Body]) -> Result<(), String> {
        let (gaps, size) = self.gaps(bodies);
        if gaps.iter().all(|gap| gap.abs() <= GAP * size) {
            Ok(())
        } else {
            Err("pinned points moved apart; check geometry or reduce the time step".into())
        }
    }
}

/// An orientation turned by a small rotation vector.
fn turned([w, x, y, z]: [f64; 4], turn: V) -> [f64; 4] {
    let angle = norm(turn);
    if angle == 0. {
        return [w, x, y, z];
    }
    let (sin, cos) = (0.5 * angle).sin_cos();
    let r = scale(turn, sin / angle);
    let p = [x, y, z];
    let [x, y, z] = add(add(scale(p, cos), scale(r, w)), cross(r, p));
    let q = [cos * w - dot(r, p), x, y, z];
    let length = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / length)
}
