//! How hard two shapes press on each other during a hit.
//!
//! A rigid hit has an impulse but no force. The force follows from how the two
//! surfaces give way: both shapes are pushed into each other in thought, and the
//! area they share grows with the approach. From that area comes the force.
//!
//! - Elastic: the shared area is treated as a round one that grows in the same
//!   way, for which the pressure under a stiff punch of any round profile is
//!   known (Galin and Sneddon). This is exact for a ball, where it gives Hertz's
//!   law, and for a round flat end. For edges and corners it is an estimate.
//! - Dented: no surface carries more than a limiting pressure on the shared
//!   area, so the force is the smaller of the two.
//!
//! The approach stops when the force has used up the energy of motion. Nothing
//! else may give way, so the force errs on the large side for thin things that
//! bend. Walls of tubes are the exception: [`crate::walls`] lets them bend under
//! the force that [`Law`] gives for each approach.

use std::f64::consts::PI;

use crate::Shape;
use crate::vector::{Place, Vector, cross, dot, norm, rotate, scale, sub};

/// Flat faces of a cylinder here. A dent can be much narrower than one of the
/// 64 faces that are used to find contacts.
const FACES: usize = 512;
/// Corners that stand for a whole circle, with the same area. A dent that covers
/// a whole end is wide, so it needs fewer.
const CORNERS: usize = 64;
/// The approach is followed in steps that grow by this factor, from `SMALLEST`
/// of the size of the shapes up to that size.
const RATIO: f64 = 1.12;
const SMALLEST: f64 = 1e-9;
/// A surface point counts as the outermost one of its shape if it is that close
/// to it, compared with the size. The solver lets shapes sink in a little.
const SNAP: f64 = 1e-3;
/// A shard is pressed on its end if its axis is this close to the direction, as
/// a cosine.
const ENDWAYS: f64 = 0.99;

/// How a pair of materials resists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Resistance {
    /// Contact modulus in Pa: `1 / ((1 - ν₁²) / E₁ + (1 - ν₂²) / E₂)`.
    pub modulus: f64,
    /// Highest pressure in Pa that the softer surface carries, if known.
    pub pressure: Option<f64>,
}

/// One side of a contact: a placed shape, or `None` for the endless floor.
pub(crate) type Partner<'a> = Option<(Shape, &'a Place)>;

/// The hardest moment of a hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Peak {
    /// In N.
    pub force: f64,
    /// Whether the pressure reached its limit, which leaves a dent.
    pub dented: bool,
}

/// Force of a contact against its approach.
#[derive(Clone, Debug)]
pub(crate) struct Law {
    /// Approach in m, force in N and shared area in m². Between two of them the
    /// force grows evenly.
    points: Vec<[f64; 3]>,
    /// Whether the pressure is at its limit at each point.
    full: Vec<bool>,
    /// Contact modulus in Pa.
    modulus: f64,
}

/// How the force grows as two shapes approach. The normal points from the second
/// shape to the first, and `point` is where they touch.
pub(crate) fn law(
    first: Partner<'_>,
    second: Partner<'_>,
    point: Vector,
    normal: Vector,
    resistance: Resistance,
) -> Law {
    let sides = [
        Slicer::new(first, point, scale(normal, -1.0)),
        Slicer::new(second, point, normal),
    ];
    let size = sides
        .iter()
        .flatten()
        .map(|side| side.size)
        .fold(f64::INFINITY, f64::min);
    let steps = ((1.0 / SMALLEST).ln() / RATIO.ln()).ceil() as i32;
    let table: Vec<(f64, f64)> = (0..=steps)
        .map(|k| size * SMALLEST * RATIO.powi(k))
        .scan(0.0_f64, |widest, depth| {
            // Past the middle of a thin shape the cut shrinks, but the dent
            // does not.
            *widest = widest.max(shared(&sides, depth));
            Some((depth, *widest))
        })
        .collect();
    Law::new(&table, resistance)
}

impl Law {
    /// The table holds the depth and the shared area.
    fn new(table: &[(f64, f64)], resistance: Resistance) -> Self {
        // Where the shapes only seem to touch, the approach starts later.
        let start = table
            .iter()
            .rev()
            .take_while(|(_, area)| *area > 0.0)
            .count();
        let late = table.len() - start;
        let gap = if late == 0 { 0.0 } else { table[late - 1].0 };
        let table: Vec<(f64, f64)> = table[late..]
            .iter()
            .map(|&(depth, area)| (depth - gap, area))
            .collect();
        let elastic = elastic(&table, resistance.modulus);

        let mut law = Self {
            points: Vec::with_capacity(table.len()),
            full: Vec::with_capacity(table.len()),
            modulus: resistance.modulus,
        };
        for &(next, area) in &table {
            let limit = resistance.pressure.map_or(f64::INFINITY, |p| p * area);
            let free = interpolate(&elastic, next);
            law.points.push([next, free.min(limit), area]);
            law.full.push(free > limit);
        }
        law
    }

    /// Hardest moment if `energy` has to be used up.
    pub fn peak(&self, energy: f64) -> Peak {
        let (mut depth, mut force, mut used, mut dented) = (0.0, 0.0, 0.0, false);
        for (index, (&[next, reached, _], &full)) in self.points.iter().zip(&self.full).enumerate()
        {
            let work = 0.5 * (force + reached) * (next - depth);
            if used + work >= energy {
                // Within a step the force grows evenly.
                let slope = (reached - force) / (next - depth);
                let rest = 2.0 * (energy - used);
                let peak = (force * force + slope * rest).max(0.0).sqrt();
                return Peak {
                    force: peak,
                    dented: dented || (full && index > 0),
                };
            }
            dented |= full;
            (depth, force, used) = (next, reached, used + work);
        }
        Peak { force, dented }
    }

    /// Force when the surfaces have come closer by `approach`, less `give` for
    /// each newton of it.
    pub fn force(&self, approach: f64, give: f64) -> f64 {
        if approach <= 0.0 {
            return 0.0;
        }
        let next = self
            .points
            .partition_point(|&[depth, force, _]| depth + give * force < approach);
        let [from, low] = match next.checked_sub(1) {
            Some(last) => [self.points[last][0], self.points[last][1]],
            None => [0.0; 2],
        };
        let Some(&[to, high, _]) = self.points.get(next) else {
            return low;
        };
        let (start, end) = (from + give * low, to + give * high);
        low + (high - low) * (approach - start) / (end - start)
    }

    /// Approach at which the force first reaches this.
    pub fn depth(&self, force: f64) -> f64 {
        let next = self.points.partition_point(|point| point[1] < force);
        let last = next.min(self.points.len().saturating_sub(1));
        self.points.get(last).map_or(0.0, |point| point[0])
    }

    /// How deep a dent in m stays after this force, or `None` without one. The
    /// limiting pressure is the same everywhere in the dent, so its middle springs
    /// back as under an even load on a circle: by `2 F / (π E a)`.
    pub fn dent(&self, force: f64) -> Option<f64> {
        let (area, dented) = self.touching(force);
        let next = self.points.partition_point(|point| point[1] < force);
        let &[to, high, _] = self.points.get(next)?;
        let [from, low] = next.checked_sub(1).map_or([0.0; 2], |last| {
            [self.points[last][0], self.points[last][1]]
        });
        let deep = from + (to - from) * (force - low) / (high - low);
        let back = 2.0 * force / (PI * self.modulus * (area / PI).sqrt());
        dented.then(|| (deep - back).max(0.0))
    }

    /// Area in m² that the surfaces share when the force first reaches this, and
    /// whether that leaves a dent.
    pub fn touching(&self, force: f64) -> (f64, bool) {
        let next = self.points.partition_point(|point| point[1] < force);
        let last = next.min(self.points.len().saturating_sub(1));
        let dented = self.full.iter().take(next + 1).skip(1).any(|&full| full);
        (self.points.get(last).map_or(0.0, |point| point[2]), dented)
    }
}

/// Elastic force against approach, for the round punch whose profile has the
/// same area at each depth.
///
/// With `f(r)` the height of the profile, a contact of radius `a` needs the
/// approach `d(a) = a ∫ f'(r) / √(a² - r²) dr` from 0 to `a`, and the force
/// grows as `dF = 2 E a dd`.
fn elastic(table: &[(f64, f64)], modulus: f64) -> Vec<(f64, f64)> {
    let profile: Vec<(f64, f64)> = table
        .iter()
        .map(|&(depth, area)| ((area / PI).sqrt(), depth))
        .collect();
    let mut curve = vec![(0.0, 0.0)];
    let (mut last_radius, mut last_depth, mut force) = (0.0, 0.0, 0.0);
    for (index, &(radius, _)) in profile.iter().enumerate() {
        if radius <= last_radius {
            continue;
        }
        // The profile in straight pieces, the first of them from the middle.
        // Below the first area it is flat.
        let mut approach = 0.0;
        for pair in profile[..=index].windows(2) {
            let [(from, low), (to, high)] = [pair[0], pair[1]];
            if to > from {
                let angle = (to / radius).min(1.0).asin() - (from / radius).min(1.0).asin();
                approach += radius * (high - low) / (to - from) * angle;
            }
        }
        if approach > last_depth {
            force += modulus * (last_radius + radius) * (approach - last_depth);
            curve.push((approach, force));
            last_depth = approach;
        }
        last_radius = radius;
    }
    // Once the whole side touches, the force grows evenly.
    let far = last_depth + table.last().map_or(0.0, |&(depth, _)| depth);
    curve.push((
        far,
        force + 2.0 * modulus * last_radius * (far - last_depth),
    ));
    curve
}

fn interpolate(curve: &[(f64, f64)], at: f64) -> f64 {
    let next = curve
        .partition_point(|&(x, _)| x < at)
        .clamp(1, curve.len() - 1);
    let [(x0, y0), (x1, y1)] = [curve[next - 1], curve[next]];
    y0 + (y1 - y0) * (at - x0) / (x1 - x0)
}

/// Largest area that both shapes cover, in planes along the surface, after an
/// approach by `depth`.
fn shared(sides: &[Option<Slicer>; 2], depth: f64) -> f64 {
    const PLANES: usize = 4;
    match sides {
        [Some(first), Some(second)] => (0..=PLANES)
            .map(|k| depth * k as f64 / PLANES as f64)
            .map(|part| common(&first.slice(part), &second.slice(depth - part)))
            .fold(0.0, f64::max),
        [Some(only), None] | [None, Some(only)] => only.slice(depth).area(),
        [None, None] => 0.0,
    }
}

/// Area that two cuts share. The hole of a cut lies within its outline.
fn common(a: &Cut, b: &Cut) -> f64 {
    let both = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        if a.is_empty() || b.is_empty() {
            0.0
        } else {
            area(&clip(a, b))
        }
    };
    let holes = both(&a.hole, &b.outline) + both(&a.outline, &b.hole) - both(&a.hole, &b.hole);
    (both(&a.outline, &b.outline) - holes).max(0.0)
}

/// Corners of a cut through a shape and of the hole in it, in order.
struct Cut {
    outline: Vec<[f64; 2]>,
    /// Empty without a hole.
    hole: Vec<[f64; 2]>,
}

impl Cut {
    fn area(&self) -> f64 {
        (area(&self.outline) - area(&self.hole)).max(0.0)
    }
}

/// Cuts a shape across the direction in which it presses.
struct Slicer {
    /// Distance along that direction and place across it, for the ends of each
    /// edge. Both sides of a contact use the same axes across.
    edges: Vec<[End; 2]>,
    /// The same for the hole of a tube.
    hole: Vec<[End; 2]>,
    /// Distance of the surface that touches.
    front: f64,
    ball: Option<(f64, [f64; 2])>,
    size: f64,
}

impl Slicer {
    /// `ahead` points out of the shape into the other one.
    fn new(partner: Partner<'_>, point: Vector, ahead: Vector) -> Option<Self> {
        let (shape, place) = partner?;
        // The axes must not depend on the sign of `ahead`.
        let least = (0..3).fold(0, |best, k| {
            if ahead[k].abs() < ahead[best].abs() {
                k
            } else {
                best
            }
        });
        let mut unit = [0.0; 3];
        unit[least] = 1.0;
        let sign = if (0..3).any(|k| ahead[k] > 0.0 && (0..k).all(|j| ahead[j] == 0.0)) {
            1.0
        } else {
            -1.0
        };
        let across = cross(scale(ahead, sign), unit);
        let across = scale(across, 1.0 / norm(across));
        let other = cross(scale(ahead, sign), across);
        let project = |local: Vector| {
            let from_point = sub(place.outward(local), point);
            (
                dot(from_point, ahead),
                [dot(from_point, across), dot(from_point, other)],
            )
        };
        // Corners a little outside, so that the area is that of a circle.
        let step = 2.0 * PI / FACES as f64;
        let circle = |radius: f64| -> Vec<[f64; 2]> {
            let radius = radius * (step / step.sin()).sqrt();
            (0..FACES)
                .map(|k| step * k as f64)
                .map(|angle| [radius * angle.cos(), radius * angle.sin()])
                .collect()
        };
        let mut hole = Vec::new();
        let (edges, ball, outermost) = match shape {
            Shape::Sphere { radius } => {
                let (distance, middle) = project([0.0; 3]);
                (Vec::new(), Some((radius, middle)), distance + radius)
            }
            Shape::Box { size: [x, y, z] } => {
                let outline = [[-x, -y], [x, -y], [x, y], [-x, y]].map(|c| c.map(|v| 0.5 * v));
                let edges = prism(&outline, 0.5 * z, project);
                let far = farthest(&edges);
                (edges, None, far)
            }
            Shape::Cylinder { radius, height } => {
                let edges = prism(&circle(radius), 0.5 * height, project);
                let far = farthest(&edges);
                (edges, None, far)
            }
            Shape::Tube {
                radius,
                height,
                wall,
            } => {
                hole = prism(&circle(radius - wall), 0.5 * height, project);
                let edges = prism(&circle(radius), 0.5 * height, project);
                let far = farthest(&edges);
                (edges, None, far)
            }
            // What the corners enclose, without the part inside the wall. The
            // gap between the cracks counts as filled if it is narrower than a
            // half turn.
            Shape::Shard {
                radius,
                height,
                wall,
                arc,
            } => {
                let along = dot(rotate(place.orientation, [0.0, 0.0, 1.0]), ahead).abs();
                // Pressed on its end, all of it touches at once.
                let faces = if along > ENDWAYS { CORNERS } else { FACES };
                let count = (faces as f64 * arc / (2.0 * PI)).ceil().max(2.0);
                let ring = |radius: f64| -> Vec<[f64; 2]> {
                    (0..=count as usize)
                        .map(|k| arc * (k as f64 / count - 0.5))
                        .map(|angle| [radius * angle.cos() - shape.aside(), radius * angle.sin()])
                        .collect()
                };
                let inner = ring(radius - wall);
                let mut outer = ring(radius);
                outer.extend([inner[inner.len() - 1], inner[0]]);
                hole = prism(&inner, 0.5 * height, project);
                let edges = prism(&outer, 0.5 * height, project);
                let far = farthest(&edges);
                (edges, None, far)
            }
        };
        let size = shape.reach();
        let front = if outermost.abs() < SNAP * size {
            outermost
        } else {
            0.0
        };
        Some(Self {
            edges,
            hole,
            front,
            ball,
            size,
        })
    }

    /// The cut at this depth below the front.
    fn slice(&self, depth: f64) -> Cut {
        let level = self.front - depth;
        if let Some((radius, middle)) = self.ball {
            // A polygon with the area of the circle.
            let step = 2.0 * PI / CORNERS as f64;
            let cut = (radius * radius - (radius - depth).powi(2)).max(0.0);
            let around = (cut * step / step.sin()).sqrt();
            let outline = (0..CORNERS)
                .map(|k| step * k as f64)
                .map(|angle| {
                    [
                        middle[0] + around * angle.cos(),
                        middle[1] + around * angle.sin(),
                    ]
                })
                .collect();
            return Cut {
                outline,
                hole: Vec::new(),
            };
        }
        Cut {
            outline: across(&self.edges, level),
            hole: across(&self.hole, level),
        }
    }
}

/// Outline of the cut through a prism at this distance along the direction.
fn across(edges: &[[End; 2]], level: f64) -> Vec<[f64; 2]> {
    let mut points = Vec::new();
    for [(from, a), (to, b)] in edges {
        if (from - level) * (to - level) <= 0.0 && from != to {
            let part = (level - from) / (to - from);
            points.push([a[0] + part * (b[0] - a[0]), a[1] + part * (b[1] - a[1])]);
        }
    }
    thinned(outline(points))
}

/// A whole circle or ellipse with fewer corners and the same area. Anything
/// with a straight side stays as it is.
fn thinned(outline: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if outline.len() < FACES {
        return outline;
    }
    let few: Vec<[f64; 2]> = outline.iter().copied().step_by(FACES / CORNERS).collect();
    let middle = [0, 1].map(|k| few.iter().map(|p| p[k]).sum::<f64>() / few.len() as f64);
    let grow = (area(&outline) / area(&few)).sqrt();
    few.into_iter()
        .map(|p| [0, 1].map(|k| middle[k] + grow * (p[k] - middle[k])))
        .collect()
}

/// Distance along the direction of the contact, and place across it.
type End = (f64, [f64; 2]);

/// Edges of an upright prism.
fn prism(outline: &[[f64; 2]], half_height: f64, project: impl Fn(Vector) -> End) -> Vec<[End; 2]> {
    let ring = |z: f64| -> Vec<End> { outline.iter().map(|&[x, y]| project([x, y, z])).collect() };
    let (low, high) = (ring(-half_height), ring(half_height));
    let count = outline.len();
    (0..count)
        .flat_map(|k| {
            let next = (k + 1) % count;
            [
                [low[k], high[k]],
                [low[k], low[next]],
                [high[k], high[next]],
            ]
        })
        .collect()
}

fn farthest(edges: &[[End; 2]]) -> f64 {
    edges
        .iter()
        .flatten()
        .map(|end| end.0)
        .fold(f64::NEG_INFINITY, f64::max)
}

fn turn(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Corners of the smallest convex outline around the points, anticlockwise.
fn outline(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    let half = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut chain: Vec<[f64; 2]> = Vec::new();
        for point in points {
            while chain.len() > 1
                && turn(chain[chain.len() - 2], chain[chain.len() - 1], point) <= 0.0
            {
                chain.pop();
            }
            chain.push(point);
        }
        chain.pop();
        chain
    };
    let mut lower = half(&mut points.iter().copied());
    lower.extend(half(&mut points.iter().rev().copied()));
    lower
}

/// The part of one convex outline that lies inside another one.
fn clip(subject: &[[f64; 2]], window: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if area(window) <= 0.0 {
        // A point or a line would not cut anything off.
        return Vec::new();
    }
    let mut kept = subject.to_vec();
    for k in 0..window.len() {
        let (from, to) = (window[k], window[(k + 1) % window.len()]);
        let mut next = Vec::with_capacity(kept.len() + 1);
        for i in 0..kept.len() {
            let (here, there) = (kept[i], kept[(i + 1) % kept.len()]);
            let (now, then) = (turn(from, to, here), turn(from, to, there));
            if now >= 0.0 {
                next.push(here);
            }
            if (now > 0.0 && then < 0.0) || (now < 0.0 && then > 0.0) {
                let part = now / (now - then);
                next.push([0, 1].map(|axis| here[axis] + part * (there[axis] - here[axis])));
            }
        }
        kept = next;
    }
    kept
}

fn area(outline: &[[f64; 2]]) -> f64 {
    if outline.len() < 3 {
        return 0.0;
    }
    let fan = outline[1..].windows(2);
    0.5 * fan
        .map(|pair| turn(outline[0], pair[0], pair[1]))
        .sum::<f64>()
}

/// How long a hit lasts, in s, if its force rises and falls like half a sine
/// wave with this peak and impulse.
pub(crate) fn duration(force: f64, impulse: f64) -> f64 {
    0.5 * PI * impulse / force
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(
        first: Partner<'_>,
        second: Partner<'_>,
        point: Vector,
        normal: Vector,
        resistance: Resistance,
        energy: f64,
    ) -> Peak {
        law(first, second, point, normal, resistance).peak(energy)
    }

    const UP: Vector = [0.0, 0.0, 1.0];
    const ELASTIC: Resistance = Resistance {
        modulus: 1e11,
        pressure: None,
    };

    fn on_floor(shape: Shape, place: &Place, resistance: Resistance, energy: f64) -> Peak {
        peak(Some((shape, place)), None, [0.0; 3], UP, resistance, energy)
    }

    fn at(z: f64) -> Place {
        Place::ORIGIN.shifted([0.0, 0.0, z])
    }

    fn assert_close(got: f64, expected: f64, tolerance: f64) {
        assert!((got / expected - 1.0).abs() < tolerance, "{got} {expected}");
    }

    /// Hertz: F = k d^1.5 with k = 4/3 E √R, so the energy 2/5 k d^2.5 gives
    /// F = k^(2/5) (5/2 W)^(3/5).
    fn hertz(radius: f64, energy: f64) -> f64 {
        let stiffness = 4.0 / 3.0 * ELASTIC.modulus * radius.sqrt();
        stiffness.powf(0.4) * (2.5 * energy).powf(0.6)
    }

    #[test]
    fn a_ball_follows_hertz() {
        for (radius, energy) in [(0.01, 1e-3), (0.05, 1.0), (0.3, 1e-6)] {
            let ball = Shape::Sphere { radius };
            let expected = hertz(radius, energy);
            let floor = on_floor(ball, &at(radius), ELASTIC, energy);
            assert_close(floor.force, expected, 5e-3);
            // A ball on a wide block, and a second one of the same size, for
            // which half the radius counts.
            let block = Shape::Box { size: [1.0; 3] };
            let (ball_at, block_at) = (at(radius), at(-0.5));
            let pair = |other, place| {
                let first = Some((ball, &ball_at));
                peak(first, Some((other, place)), [0.0; 3], UP, ELASTIC, energy).force
            };
            assert_close(pair(block, &block_at), expected, 5e-3);
            assert_close(pair(ball, &at(-radius)), hertz(0.5 * radius, energy), 2e-2);
        }
    }

    #[test]
    fn flat_ends_and_cones_follow_sneddon() {
        // A flat end of radius a is a spring of stiffness 2 E a.
        let (radius, energy) = (0.02, 0.5);
        let rod = Shape::Cylinder {
            radius,
            height: 0.1,
        };
        let expected = (2.0 * energy * 2.0 * ELASTIC.modulus * radius).sqrt();
        let found = on_floor(rod, &at(0.05), ELASTIC, energy);
        assert_close(found.force, expected, 5e-3);
        // A cone of slope s presses with F = 2 E d² / (π s), from its area
        // π (h / s)².
        let slope = 0.3;
        let table: Vec<(f64, f64)> = (0..200)
            .map(|k| 1e-9 * 1.12_f64.powi(k))
            .map(|depth| (depth, PI * (depth / slope).powi(2)))
            .collect();
        let stiffness = 2.0 * ELASTIC.modulus / (PI * slope);
        let depth = (3.0 * energy / stiffness).cbrt();
        let found = Law::new(&table, ELASTIC).peak(energy);
        assert_close(found.force, stiffness * depth * depth, 1e-2);
    }

    /// The corner of a cube that points down dents over the area
    /// `(3 √3 / 2) d²`, and an edge at 45 degrees over `2 d` times its length.
    #[test]
    fn a_soft_corner_and_edge_press_with_their_limit() {
        let soft = Resistance {
            modulus: 1e13,
            pressure: Some(1e9),
        };
        let cube = Shape::Box { size: [0.1; 3] };
        let energy = 2.0;
        // One corner straight down: a turn that takes the diagonal to -z.
        let part = 1.0 / 3.0_f64.sqrt();
        let axis = [0.5_f64.sqrt(), -(0.5_f64.sqrt()), 0.0];
        let half = 0.5 * (-part).acos();
        let corner = Place {
            position: [0.0, 0.0, 0.05 * 3.0_f64.sqrt()],
            orientation: [
                half.cos(),
                axis[0] * half.sin(),
                axis[1] * half.sin(),
                axis[2] * half.sin(),
            ],
        };
        let per_depth = 1e9 * 1.5 * 3.0_f64.sqrt();
        let depth = (3.0 * energy / per_depth).cbrt();
        let found = on_floor(cube, &corner, soft, energy);
        assert!(found.dented);
        assert_close(found.force, per_depth * depth * depth, 1e-2);

        let eighth = PI / 8.0;
        let edge = Place {
            position: [0.0, 0.0, 0.05 * 2.0_f64.sqrt()],
            orientation: [eighth.cos(), eighth.sin(), 0.0, 0.0],
        };
        let per_depth = 1e9 * 2.0 * 0.1;
        let found = on_floor(cube, &edge, soft, energy);
        assert_close(found.force, (2.0 * energy * per_depth).sqrt(), 1e-2);
        // Half of the edge hangs over the side of a block.
        let block = at(-0.5);
        let half_block = Shape::Box {
            size: [0.1, 1.0, 1.0],
        };
        let block = block.shifted([0.05, 0.0, 0.0]);
        let found = peak(
            Some((cube, &edge)),
            Some((half_block, &block)),
            [0.0; 3],
            UP,
            soft,
            energy,
        );
        assert_close(found.force, (energy * per_depth).sqrt(), 1e-2);
    }

    /// A long rod on its side is much thinner than its size. A soft one that
    /// sinks in by `d` presses on a strip of width `2 √(2 r d)`.
    /// Under its limiting pressure `p`, a ball of radius `R` leaves an area of
    /// `2 π R d`, so the force tells the depth.
    #[test]
    fn a_ball_leaves_a_dent_as_deep_as_its_force() {
        let (radius, modulus, pressure) = (0.05, 1.1e11, 1.0e9);
        let shape = Shape::Sphere { radius };
        let place = at(radius);
        let side = Some((shape, &place));
        let hard = Resistance {
            modulus,
            pressure: Some(pressure),
        };
        let law = law(side, None, [0.0; 3], [0.0, 0.0, 1.0], hard);
        let depth = 1e-3_f64;
        let area = PI * depth * (2.0 * radius - depth);
        let force = pressure * area;
        let back = 2.0 * force / (PI * modulus * (area / PI).sqrt());
        assert_close(law.dent(force).unwrap(), depth - back, 0.07);
        // A light touch leaves none.
        assert!(law.dent(1e-4 * force).is_none());
    }

    #[test]
    fn a_lying_rod_presses_along_its_side() {
        let (radius, height) = (0.01, 0.4);
        let quarter = 0.5_f64.sqrt();
        let lying = Place {
            position: [0.0, 0.0, radius],
            orientation: [quarter, quarter, 0.0, 0.0],
        };
        let soft = Resistance {
            modulus: 1e14,
            pressure: Some(1e8),
        };
        let energy = 1.0;
        let per_root = 1e8 * height * 2.0 * (2.0 * radius).sqrt();
        let depth = (1.5 * energy / per_root).powf(2.0 / 3.0);
        let found = on_floor(Shape::Cylinder { radius, height }, &lying, soft, energy);
        assert_close(found.force, per_root * depth.sqrt(), 1e-2);
    }

    /// A small tilt hardly matters, and neither does a surface that sank in.
    #[test]
    fn a_nearly_flat_landing_is_almost_flat() {
        let cube = Shape::Box { size: [0.1; 3] };
        let energy = 5.0;
        let flat = on_floor(cube, &at(0.05), ELASTIC, energy).force;
        let sunk = on_floor(cube, &at(0.05 - 3e-6), ELASTIC, energy).force;
        assert_close(sunk, flat, 1e-9);
        let tilted = Place {
            position: [0.0, 0.0, 0.05 + 0.05 * 1e-5],
            orientation: [1.0, 0.5e-5, 0.0, 0.0],
        };
        let tilted = on_floor(cube, &tilted, ELASTIC, energy).force;
        assert!(tilted < flat && tilted > 0.9 * flat, "{tilted} {flat}");
    }

    /// Only the ring touches when a soft tube lands on its end. On its side it
    /// presses like a rod until the dent is as deep as the wall.
    #[test]
    fn a_tube_presses_with_its_ring_and_like_a_rod_on_its_side() {
        let soft = Resistance {
            modulus: 1e15,
            pressure: Some(1e8),
        };
        let (radius, height, wall) = (0.04, 0.1, 0.005);
        let tube = Shape::Tube {
            radius,
            height,
            wall,
        };
        let ring = PI * (radius * radius - (radius - wall) * (radius - wall));
        let found = on_floor(tube, &at(0.05), soft, 1.0);
        assert!(found.dented);
        assert_close(found.force, 1e8 * ring, 1e-3);
        // Half of it stands on a block.
        let block = Shape::Box { size: [1.0; 3] };
        let block_at = at(-0.5).shifted([0.5, 0.0, 0.0]);
        let found = peak(
            Some((tube, &at(0.05))),
            Some((block, &block_at)),
            [0.0; 3],
            UP,
            soft,
            1.0,
        );
        assert_close(found.force, 0.5e8 * ring, 1e-3);
        // One on another of the same size, and one on a wider one around it.
        let stacked = |below: Shape| {
            let sides = (Some((tube, &at(0.05))), Some((below, &at(-0.05))));
            peak(sides.0, sides.1, [0.0; 3], UP, soft, 1.0).force
        };
        assert_close(stacked(tube), 1e8 * ring, 1e-3);
        let wider = Shape::Tube {
            radius: 0.06,
            height,
            wall: 0.022,
        };
        assert_close(
            stacked(wider),
            1e8 * PI * (0.04_f64.powi(2) - 0.038_f64.powi(2)),
            1e-3,
        );

        let quarter = 0.5_f64.sqrt();
        let lying = Place {
            position: [0.0, 0.0, radius],
            orientation: [quarter, quarter, 0.0, 0.0],
        };
        let rod = Shape::Cylinder { radius, height };
        let [hollow, solid] = [tube, rod].map(|shape| on_floor(shape, &lying, soft, 1.0).force);
        assert_close(hollow, solid, 1e-9);
    }

    /// A shard pressed on its round side or on its end resists like the tube it
    /// was part of, or like its part of the end.
    #[test]
    fn a_shard_presses_like_its_tube() {
        let (radius, height, wall, arc) = (0.04, 0.05, 0.005, 2.0);
        let tube = Shape::Tube {
            radius,
            height,
            wall,
        };
        let shard = Shape::Shard {
            radius,
            height,
            wall,
            arc,
        };
        let half = std::f64::consts::FRAC_1_SQRT_2;
        // The x axis points down.
        let lying = |shape: Shape| Place {
            position: [0.0, 0.0, radius - shape.aside()],
            orientation: [half, 0.0, half, 0.0],
        };
        let soft = Resistance {
            pressure: Some(1e8),
            ..ELASTIC
        };
        for resistance in [ELASTIC, soft] {
            let side = |shape: Shape| on_floor(shape, &lying(shape), resistance, 0.1).force;
            // Both outlines are polygons, with corners in different places.
            assert_close(side(shard), side(tube), 0.02);
        }
        // Dented all over, the area counts.
        let end = |shape: Shape| on_floor(shape, &at(0.5 * height), soft, 50.0).force;
        assert_close(end(shard) / end(tube), arc / (2.0 * PI), 0.01);
    }

    /// The force at an approach, with something that gives way in line with it.
    #[test]
    fn a_soft_partner_takes_part_of_the_approach() {
        let ball = Shape::Sphere { radius: 0.02 };
        let law = law(Some((ball, &at(0.02))), None, [0.0; 3], UP, ELASTIC);
        assert_eq!((law.force(0.0, 0.0), law.force(-1e-6, 1e-9)), (0.0, 0.0));
        let force = law.force(1e-5, 0.0);
        let give = 3e-9;
        assert_close(law.force(1e-5 + give * force, give), force, 1e-2);
        // Hertz: the contact is half as wide in area as the shared cut.
        let (area, dented) = law.touching(force);
        assert_close(area, 2.0 * PI * 0.02 * 1e-5, 0.15);
        assert!(!dented);
    }
}
