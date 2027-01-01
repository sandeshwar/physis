//! How an object vibrates during a hit, and the loads that this causes.
//!
//! A hit is often shorter than the time a bar needs to bend, so the load of a
//! rigid bar can be wrong by a factor of ten in either direction. Here each bar
//! is divided into short rigid segments, joined by springs that have the
//! stiffness of the bar between the middles of two segments: for stretching,
//! shearing, twisting and bending (Timoshenko). A stocky piece is one segment,
//! and a layer of glue is one spring.
//!
//! Glue never closes a ring, so the segments form a tree. The equations of each
//! time step can then be solved exactly from the leaves to the root, without
//! large matrices. Nothing damps the vibration, so the loads err on the large
//! side. What happens once the strength is reached is in [`cracks`].

mod cracks;
mod flow;

use std::f64::consts::PI;

use crate::Shape;
use crate::inside::{Force, Lump, Section, Site, Strain, bar_axes, length, slice};
use crate::object::Object;
use crate::report::Failure;
use crate::solids::Strength;
use crate::vector::{Place, Vector, add, cross, rotate, scale, sub};
pub(crate) use cracks::Broken;
pub(crate) use flow::{Drive, Flow, Press, flow};

/// Segments of a bar, besides those at forces and joints.
const SEGMENTS: usize = 48;
/// Poisson's ratio for the shear stiffness, which hardly matters for a bar.
const POISSON: f64 = 0.3;
/// Steps during the hit, and in one period of the slowest vibration.
const PER_HIT: f64 = 32.0;
const PER_PERIOD: f64 = 400.0;
/// How long to follow the vibration, in periods of the slowest one.
const PERIODS: f64 = 1.25;

type Six = [f64; 6];
type Matrix = [Six; 6];

const ZERO: Matrix = [[0.0; 6]; 6];

fn times(a: &Matrix, v: &Six) -> Six {
    std::array::from_fn(|i| (0..6).map(|k| a[i][k] * v[k]).sum())
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transposed(a: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn combined(a: &Matrix, b: &Matrix, factor: f64) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + factor * b[i][j]))
}

/// Inverse of a symmetric positive matrix.
fn inverse(mut a: Matrix) -> Matrix {
    let mut result = ZERO;
    for (k, row) in result.iter_mut().enumerate() {
        row[k] = 1.0;
    }
    for k in 0..6 {
        let pivot = 1.0 / a[k][k];
        for j in 0..6 {
            a[k][j] *= pivot;
            result[k][j] *= pivot;
        }
        for i in (0..6).filter(|&i| i != k) {
            let factor = a[i][k];
            for j in 0..6 {
                a[i][j] -= factor * a[k][j];
                result[i][j] -= factor * result[k][j];
            }
        }
    }
    result
}

/// What a spring stands for.
#[derive(Clone, Copy, Debug)]
struct Spring {
    site: Site,
    /// Distance between its ends.
    length: f64,
    /// How the shift and turn between its ends depend on the motion of the
    /// segment towards the root and of this one, along its own axes with the
    /// last one along the bar.
    near: Matrix,
    far: Matrix,
    stiffness: Six,
}

#[derive(Clone, Debug)]
struct Segment {
    at: Vector,
    mass: Matrix,
    /// The segment towards the root, which comes earlier in the list.
    root: Option<(usize, Spring)>,
}

/// An object divided into segments.
struct Chain {
    segments: Vec<Segment>,
    /// For each piece, its segments with their distance along its axis.
    pieces: Vec<Vec<(f64, usize)>>,
}

/// Mass matrix of a lump for a point that moves with it.
fn mass_about(lump: &Lump, at: Vector) -> Matrix {
    let mut matrix = ZERO;
    let arm = sub(lump.place.position, at);
    for k in 0..6 {
        let mut unit = [0.0; 6];
        unit[k] = 1.0;
        let (shift, turn) = ([unit[0], unit[1], unit[2]], [unit[3], unit[4], unit[5]]);
        let force = scale(add(shift, cross(turn, arm)), lump.mass);
        let moment = add(cross(arm, force), lump.momentum(turn));
        let column = [force, moment].concat();
        for (row, value) in matrix.iter_mut().zip(column) {
            row[k] = value;
        }
    }
    matrix
}

/// Rows that give the motion of `point`, along the axes, from that of a segment
/// at `at`.
fn follow(at: Vector, point: Vector, axes: &[Vector; 3]) -> Matrix {
    let arm = sub(point, at);
    let mut matrix = ZERO;
    for (i, &axis) in axes.iter().enumerate() {
        let turned = cross(arm, axis);
        matrix[i][..3].copy_from_slice(&axis);
        matrix[i][3..].copy_from_slice(&turned);
        matrix[i + 3][3..].copy_from_slice(&axis);
    }
    matrix
}

/// Part of a round section that carries shear, for a hole of this diameter
/// compared with that of the section: 9/10 without one, and otherwise after
/// Cowper (1966), which leaves about half for a thin wall.
fn sheared(hole: f64) -> f64 {
    if hole == 0.0 {
        return 0.9;
    }
    let square = hole * hole;
    let sum = (1.0 + square).powi(2);
    6.0 * (1.0 + POISSON) * sum / ((7.0 + 6.0 * POISSON) * sum + (20.0 + 12.0 * POISSON) * square)
}

/// Stiffness of a bar of this section and length towards shifts and turns of
/// one end against the other, seen from its middle: shear along both axes
/// across, stretch, bending about both, twist.
fn stiffness(section: &Section, modulus: f64, length: f64) -> Six {
    let shear = modulus / (2.0 * (1.0 + POISSON));
    let [w, h] = section.widths;
    let (carries, twist) = if let Some(twist) = section.unwarped() {
        (5.0 / 6.0, twist)
    } else if section.round {
        (
            sheared(section.hole),
            PI * w.powi(4) * section.kept() / 32.0,
        )
    } else {
        let (long, short) = (w.max(h), w.min(h));
        let part = short / long;
        let twist = long * short.powi(3) * (1.0 / 3.0 - 0.21 * part * (1.0 - part.powi(4) / 12.0));
        (5.0 / 6.0, twist)
    };
    // About the first axis across, the thickness is along the second one.
    let about = section.bends();
    let across = |bends: f64| {
        1.0 / (length.powi(3) / (12.0 * modulus * bends)
            + length / (carries * shear * section.area))
    };
    [
        across(about[1]),
        across(about[0]),
        modulus * section.area / length,
        modulus * about[0] / length,
        modulus * about[1] / length,
        shear * twist / length,
    ]
}

/// Plans where the segments of one piece go.
struct Plan {
    axis: Option<usize>,
    /// Range covered by each segment that must stay whole, and where it sits.
    held: Vec<([f64; 2], f64)>,
}

impl Chain {
    /// `choice` picks the direction of pieces that are bars along two of them.
    fn new(object: &Object, strength: &Strength, forces: &[Force], choice: usize) -> Self {
        let mut chain = Self {
            segments: Vec::new(),
            pieces: vec![Vec::new(); object.parts().len()],
        };
        let stuck = crate::inside::stuck(object);
        // Pieces in the order in which glue reaches them from the first one.
        let mut queue = vec![(0, None)];
        let mut next = 0;
        while next < queue.len() {
            let (part, from) = queue[next];
            next += 1;
            chain.divide(object, strength, forces, choice, part, from, &stuck[part]);
            for (index, layer) in object.layers().iter().enumerate() {
                let [a, b] = layer.pieces;
                let other = match part {
                    here if here == a => b,
                    here if here == b => a,
                    _ => continue,
                };
                if from != Some(index) {
                    queue.push((other, Some(index)));
                }
            }
        }
        chain
    }

    /// Segment of a piece that is nearest to a point.
    fn nearest(&self, object: &Object, part: usize, point: Vector, axis: Option<usize>) -> usize {
        let along = axis.map_or(0.0, |axis| object.parts()[part].place.inward(point)[axis]);
        self.pieces[part]
            .iter()
            .min_by(|a, b| (a.0 - along).abs().total_cmp(&(b.0 - along).abs()))
            .map_or(0, |found| found.1)
    }

    #[allow(clippy::too_many_arguments)]
    fn divide(
        &mut self,
        object: &Object,
        strength: &Strength,
        forces: &[Force],
        choice: usize,
        part: usize,
        from: Option<usize>,
        stuck: &[Lump],
    ) {
        let placed = &object.parts()[part];
        let shape = placed.piece.shape();
        let plan = Plan::new(object, forces, choice, part);
        let (Some(axis), Some(modulus)) = (plan.axis, strength.moduli[part]) else {
            // One rigid segment.
            let at = placed.place.position;
            let mut mass = mass_about(&Lump::new(&placed.piece, placed.place), at);
            for lump in stuck {
                mass = combined(&mass, &mass_about(lump, at), 1.0);
            }
            let number = self.segments.len();
            self.pieces[part].push((0.0, number));
            self.segments.push(Segment {
                at,
                mass,
                root: None,
            });
            self.attach(object, strength, from, part, number, choice);
            return;
        };
        let spots = plan.segments(length(shape, axis));
        let point = |along: f64| {
            let mut local = [0.0; 3];
            local[axis] = along;
            placed.place.outward(local)
        };
        let half = 0.5 * length(shape, axis);
        // Each segment reaches halfway to the next, and a held one no less far
        // than it must.
        let ends: Vec<f64> = spots
            .windows(2)
            .map(|pair| 0.5 * (pair[0].0[1] + pair[1].0[0]))
            .collect();
        let masses: Vec<Matrix> = spots
            .iter()
            .enumerate()
            .map(|(k, &(_, along))| {
                let low = if k == 0 { -half } else { ends[k - 1] };
                let high = ends.get(k).copied().unwrap_or(half);
                let slice = slice(shape, axis, low, high);
                let mut offset = [0.0; 3];
                offset[axis] = 0.5 * (low + high);
                let place = placed.place.hold(&Place::ORIGIN.shifted(offset));
                let lump = Lump::new(&placed.piece.reshaped(slice), place);
                let mut mass = mass_about(&lump, point(along));
                for lump in stuck {
                    let at = placed.place.inward(lump.place.position)[axis];
                    if (k == 0 || at > low) && (k + 1 == spots.len() || at <= high) {
                        mass = combined(&mass, &mass_about(lump, point(along)), 1.0);
                    }
                }
                mass
            })
            .collect();
        // Start where the glue towards the root is, and go both ways from there.
        let start = from.map_or(0, |layer| {
            let at = placed.place.inward(object.layers()[layer].place.position)[axis];
            (0..spots.len())
                .min_by(|&a, &b| {
                    let away = |k: usize| (spots[k].1 - at).abs();
                    away(a).total_cmp(&away(b))
                })
                .unwrap_or(0)
        });
        let first = self.segments.len();
        let mut numbers = vec![0; spots.len()];
        let order = (start..spots.len()).chain((0..start).rev());
        for (count, k) in order.enumerate() {
            numbers[k] = first + count;
            self.segments.push(Segment {
                at: point(spots[k].1),
                mass: masses[k],
                root: None,
            });
        }
        for (k, &number) in numbers.iter().enumerate() {
            self.pieces[part].push((spots[k].1, number));
        }
        let section = Section::of(shape, axis);
        let axes = section.axes().map(|k| {
            let mut unit = [0.0; 3];
            unit[k] = 1.0;
            rotate(placed.place.orientation, unit)
        });
        for k in 1..spots.len() {
            let (low, high) = (spots[k - 1].0[1], spots[k].0[0]);
            let middle = 0.5 * (low + high);
            let (near, far) = if k > start { (k - 1, k) } else { (k, k - 1) };
            // The far side counts as the upper one, so turn the sign if needed.
            let sign = if k > start { 1.0 } else { -1.0 };
            let site = Site::Cut {
                part,
                axis,
                at: middle,
            };
            let long = high - low;
            self.join(
                numbers[near],
                numbers[far],
                Spring {
                    site,
                    length: long,
                    near: ZERO,
                    far: ZERO,
                    stiffness: stiffness(&section, modulus, long),
                },
                point(middle),
                &axes,
                sign,
            );
        }
        self.attach(object, strength, from, part, numbers[start], choice);
    }

    /// Glue a piece to the one that is already there.
    fn attach(
        &mut self,
        object: &Object,
        strength: &Strength,
        from: Option<usize>,
        part: usize,
        number: usize,
        choice: usize,
    ) {
        let Some(index) = from else {
            return;
        };
        let layer = &object.layers()[index];
        let [below, above] = layer.pieces;
        let (other, sign) = if part == above {
            (below, 1.0)
        } else {
            (above, -1.0)
        };
        let axis = Plan::axis(object.parts()[other].piece.shape(), choice);
        let near = self.nearest(object, other, layer.place.position, axis);
        let section = Section::of(layer.piece.shape(), 2);
        let axes = section.axes().map(|k| {
            let mut unit = [0.0; 3];
            unit[k] = 1.0;
            rotate(layer.place.orientation, unit)
        });
        let modulus = strength.glue_moduli[index]
            .or(strength.moduli[part])
            .or(strength.moduli[other])
            .unwrap_or(1e10);
        self.join(
            near,
            number,
            Spring {
                site: Site::Layer(index),
                length: layer.thickness,
                near: ZERO,
                far: ZERO,
                stiffness: stiffness(&section, modulus, layer.thickness),
            },
            layer.place.position,
            &axes,
            sign,
        );
    }

    fn join(
        &mut self,
        near: usize,
        far: usize,
        spring: Spring,
        middle: Vector,
        axes: &[Vector; 3],
        sign: f64,
    ) {
        let turned = |matrix: Matrix, factor: f64| matrix.map(|row| row.map(|x| factor * x));
        let spring = Spring {
            near: turned(follow(self.segments[near].at, middle, axes), -sign),
            far: turned(follow(self.segments[far].at, middle, axes), sign),
            ..spring
        };
        self.segments[far].root = Some((near, spring));
    }
}

/// Stretches that overlap or touch stay whole together, like those of two table
/// legs side by side.
fn joined(mut held: Vec<([f64; 2], f64)>) -> Vec<([f64; 2], f64)> {
    held.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let mut all: Vec<([f64; 2], f64)> = Vec::new();
    for ([low, high], at) in held {
        match all.last_mut() {
            Some((last, middle)) if low <= last[1] => {
                last[1] = last[1].max(high);
                *middle = 0.5 * (last[0] + last[1]);
            }
            _ => all.push(([low, high], at)),
        }
    }
    all
}

impl Plan {
    fn axis(shape: Shape, choice: usize) -> Option<usize> {
        let mut axes = bar_axes(shape);
        // The longest first.
        axes.sort_by(|a, b| length(shape, b.0).total_cmp(&length(shape, a.0)));
        axes.get(choice).or(axes.first()).map(|&(axis, _)| axis)
    }

    fn new(object: &Object, forces: &[Force], choice: usize, part: usize) -> Self {
        let placed = &object.parts()[part];
        let axis = Self::axis(placed.piece.shape(), choice);
        let mut held: Vec<([f64; 2], f64)> = Vec::new();
        if let Some(axis) = axis {
            let half = 0.5 * length(placed.piece.shape(), axis);
            for [low, high] in crate::inside::patches(object, part, axis) {
                let (low, high) = (low.max(-half), high.min(half));
                held.push(([low, high], 0.5 * (low + high)));
            }
            for layer in object.layers() {
                // Glue on an end.
                if layer.pieces.contains(&part) {
                    let at = placed.place.inward(layer.place.position)[axis];
                    if at.abs() > half {
                        let end = half.copysign(at);
                        held.push(([end, end], end));
                    }
                }
            }
            for force in forces.iter().filter(|force| force.part == part) {
                let at = placed.place.inward(force.at)[axis].clamp(-half, half);
                let slack = 1e-3 * half;
                let taken =
                    |([low, high], _): &([f64; 2], f64)| at > low - slack && at < high + slack;
                if !held.iter().any(taken) {
                    held.push(([at, at], at));
                }
            }
            held = joined(held);
        }
        Self { axis, held }
    }

    /// The held segments, and others between them at even distances.
    fn segments(&self, length: f64) -> Vec<([f64; 2], f64)> {
        let half = 0.5 * length;
        let even = length / SEGMENTS as f64;
        let mut fixed = self.held.clone();
        for end in [-half, half] {
            if !fixed
                .iter()
                .any(|([low, high], _)| end >= low - 0.1 * even && end <= high + 0.1 * even)
            {
                fixed.push(([end, end], end));
            }
        }
        fixed.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut all = vec![fixed[0]];
        for pair in fixed.windows(2) {
            let (from, to) = (pair[0].0[1], pair[1].0[0]);
            let parts = ((to - from) / even).round().max(1.0);
            for k in 1..parts as usize {
                let at = from + (to - from) * k as f64 / parts;
                all.push(([at, at], at));
            }
            all.push(pair[1]);
        }
        all
    }
}

/// `M + factor K` of a chain, ready to be solved.
struct Solver {
    /// Inverse of what is left of each block once its leaves are gone, and the
    /// link to the root multiplied by it.
    pivots: Vec<Matrix>,
    links: Vec<Matrix>,
}

impl Solver {
    fn new(chain: &Chain, factor: f64) -> Self {
        let count = chain.segments.len();
        let mut blocks: Vec<Matrix> = chain.segments.iter().map(|segment| segment.mass).collect();
        let mut across = vec![ZERO; count];
        for (index, segment) in chain.segments.iter().enumerate() {
            let Some((root, spring)) = &segment.root else {
                continue;
            };
            let weighted = |side: &Matrix| -> Matrix {
                std::array::from_fn(|i| side[i].map(|x| factor * spring.stiffness[i] * x))
            };
            let (near, far) = (weighted(&spring.near), weighted(&spring.far));
            blocks[*root] = combined(
                &blocks[*root],
                &product(&transposed(&spring.near), &near),
                1.0,
            );
            blocks[index] = combined(
                &blocks[index],
                &product(&transposed(&spring.far), &far),
                1.0,
            );
            across[index] = product(&transposed(&spring.near), &far);
        }
        let mut pivots = vec![ZERO; count];
        let mut links = vec![ZERO; count];
        for index in (0..count).rev() {
            pivots[index] = inverse(blocks[index]);
            if let Some((root, _)) = chain.segments[index].root {
                links[index] = product(&across[index], &pivots[index]);
                let less = product(&links[index], &transposed(&across[index]));
                blocks[root] = combined(&blocks[root], &less, -1.0);
            }
        }
        Self { pivots, links }
    }

    fn solve(&self, chain: &Chain, mut right: Vec<Six>) -> Vec<Six> {
        for index in (0..right.len()).rev() {
            if let Some((root, _)) = chain.segments[index].root {
                let part = times(&self.links[index], &right[index]);
                for k in 0..6 {
                    right[root][k] -= part[k];
                }
            }
        }
        for index in 0..right.len() {
            let mut value = times(&self.pivots[index], &right[index]);
            if let Some((root, _)) = chain.segments[index].root {
                let back = transposed(&self.links[index]);
                let part = times(&back, &right[root]);
                for k in 0..6 {
                    value[k] -= part[k];
                }
            }
            right[index] = value;
        }
        right
    }
}

impl Chain {
    /// Force and moment in each spring, in the order of the segments.
    fn tension(&self, moved: &[Six], slack: &[Six]) -> Vec<Six> {
        let load = |(index, segment): (usize, &Segment)| {
            let Some((root, spring)) = &segment.root else {
                return [0.0; 6];
            };
            let (near, far) = (
                times(&spring.near, &moved[*root]),
                times(&spring.far, &moved[index]),
            );
            std::array::from_fn(|k| spring.stiffness[k] * (near[k] + far[k] - slack[index][k]))
        };
        self.segments.iter().enumerate().map(load).collect()
    }

    /// Forces of the springs on the segments.
    fn pull(&self, tension: &[Six]) -> Vec<Six> {
        let mut forces = vec![[0.0; 6]; tension.len()];
        for (index, segment) in self.segments.iter().enumerate() {
            if let Some((root, spring)) = &segment.root {
                let on_root = times(&transposed(&spring.near), &tension[index]);
                let on_this = times(&transposed(&spring.far), &tension[index]);
                for k in 0..6 {
                    forces[*root][k] -= on_root[k];
                    forces[index][k] -= on_this[k];
                }
            }
        }
        forces
    }

    fn momentum(&self, speed: &[Six]) -> Vec<Six> {
        self.segments
            .iter()
            .zip(speed)
            .map(|(segment, speed)| times(&segment.mass, speed))
            .collect()
    }

    /// Period of the slowest vibration in s that these forces excite.
    fn period(&self, push: &[Six]) -> f64 {
        let sum = |a: &[Six], b: &[Six]| -> f64 {
            a.iter()
                .flatten()
                .zip(b.iter().flatten())
                .map(|(x, y)| x * y)
                .sum()
        };
        // Motions of the whole without any vibration.
        let middle = self.segments[0].at;
        let rigid: Vec<Vec<Six>> = (0..6)
            .map(|k| {
                let mut unit = [0.0; 6];
                unit[k] = 1.0;
                let (shift, turn) = ([unit[0], unit[1], unit[2]], [unit[3], unit[4], unit[5]]);
                self.segments
                    .iter()
                    .map(|segment| {
                        let [x, y, z] = add(shift, cross(turn, sub(segment.at, middle)));
                        [x, y, z, turn[0], turn[1], turn[2]]
                    })
                    .collect()
            })
            .collect();
        let weighted: Vec<Vec<Six>> = rigid.iter().map(|motion| self.momentum(motion)).collect();
        let whole: Matrix =
            std::array::from_fn(|i| std::array::from_fn(|j| sum(&rigid[i], &weighted[j])));
        let whole = inverse(whole);
        let settle = |motion: &mut Vec<Six>| {
            let parts: Six = std::array::from_fn(|k| sum(&weighted[k], motion));
            let parts = times(&whole, &parts);
            for (k, rigid) in rigid.iter().enumerate() {
                for (value, unit) in motion.iter_mut().zip(rigid) {
                    for i in 0..6 {
                        value[i] -= parts[k] * unit[i];
                    }
                }
            }
        };
        // Repeated solving brings out the slowest one. The factor makes the
        // springs count far more than the masses.
        let mass: f64 = self.segments.iter().map(|segment| segment.mass[0][0]).sum();
        let softest = self
            .segments
            .iter()
            .filter_map(|segment| segment.root.as_ref())
            .map(|(_, spring)| spring.stiffness[0].min(spring.stiffness[1]))
            .fold(f64::INFINITY, f64::min);
        if !softest.is_finite() {
            return 0.0;
        }
        let factor = 1e6 * mass / softest * self.segments.len() as f64;
        let solver = Solver::new(self, factor);
        let mut motion = solver.solve(self, push.to_vec());
        settle(&mut motion);
        let slack = vec![[0.0; 6]; motion.len()];
        let mut period = 0.0;
        for _ in 0..4 {
            let size = sum(&motion, &self.momentum(&motion)).sqrt();
            if size.is_nan() || size <= 0.0 {
                return 0.0;
            }
            for value in &mut motion {
                *value = value.map(|x| x / size);
            }
            let tension = self.tension(&motion, &slack);
            let stored = -sum(&motion, &self.pull(&tension));
            period = 2.0 * PI / stored.sqrt();
            motion = solver.solve(self, self.momentum(&motion));
            settle(&mut motion);
        }
        period
    }
}

/// Load of one site over the course of a hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Peak {
    /// The highest load if nothing gives way, from the moment the strength is
    /// reached at the place where that happens first.
    pub strain: Strain,
    /// Part of the push that had passed when the load first reached the
    /// strength, if it did.
    pub broke_at: Option<f64>,
    /// When that was, in s after the start of the hit.
    pub after: f64,
    /// How far a crack got, as a part of the energy that a whole one needs.
    pub cracked: f64,
}

/// What a hit does to an object.
#[derive(Clone, Debug)]
pub(crate) struct Outcome {
    pub peaks: Vec<Peak>,
    /// What breaks first, if anything does.
    pub broken: Option<Broken>,
}

/// Highest loads while the forces rise and fall like half a sine wave that
/// lasts for `duration` seconds, and what they break. `budget` is the energy in
/// J that the hit can give to cracks.
pub(crate) fn peaks(
    object: &Object,
    strength: &Strength,
    forces: &[Force],
    duration: f64,
    budget: f64,
) -> Outcome {
    let choices = choices(object);
    let mut peaks: Vec<Peak> = Vec::new();
    for choice in 0..choices {
        follow_hit(object, strength, forces, duration, choice, &mut peaks);
    }
    let first = peaks
        .iter()
        .filter(|peak| peak.strain.failure == Failure::Breaks)
        .filter_map(|peak| {
            Some(Broken {
                strain: peak.strain,
                passed: peak.broke_at?,
                after: peak.after,
                energy: None,
                spent: 0.0,
            })
        })
        .min_by(|a, b| a.after.total_cmp(&b.after));
    let cracks = || strength.cracks.iter().chain(&strength.glue_cracks);
    if first.is_none() || cracks().all(Result::is_err) {
        return Outcome {
            peaks,
            broken: first,
        };
    }
    // Something reaches its strength, so follow the hit again with cracks.
    let mut broken: Option<Broken> = None;
    for choice in 0..choices {
        let (first, cracked) = cracks::follow(object, strength, forces, duration, choice, budget);
        if let Some(first) = first
            && broken.is_none_or(|known| first.after < known.after)
        {
            broken = Some(first);
        }
        for (site, part) in cracked {
            let own = |peak: &&mut Peak| {
                peak.strain.failure == Failure::Breaks && same(peak.strain.site, site)
            };
            if let Some(peak) = peaks.iter_mut().find(own) {
                peak.cracked = peak.cracked.max(part);
            }
        }
    }
    // Report the load that would have been reached without a crack.
    if let Some(broken) = &mut broken {
        let own = |peak: &&Peak| {
            peak.strain.failure == Failure::Breaks && same(peak.strain.site, broken.strain.site)
        };
        if let Some(peak) = peaks.iter().find(own)
            && peak.strain.share > broken.strain.share
        {
            let site = broken.strain.site;
            broken.strain = Strain {
                site,
                ..peak.strain
            };
        }
    }
    Outcome { peaks, broken }
}

/// In how many ways the pieces can be seen as bars.
fn choices(object: &Object) -> usize {
    let parts = object.parts().iter();
    let axes = parts.map(|part| bar_axes(part.piece.shape()).len());
    axes.max().unwrap_or(0).max(1)
}

/// How strong the forces are over time.
#[derive(Clone, Copy, Debug)]
enum Course {
    /// Half a sine wave.
    Hit,
    /// Slowly coming on in this time in s, and then steady.
    Ramp(f64),
    /// Always the same.
    Even,
}

/// A chain on its way through a hit.
struct Run {
    chain: Chain,
    push: Vec<Six>,
    duration: f64,
    course: Course,
    /// Of the slowest vibration, in s.
    period: f64,
    time: f64,
    moved: Vec<Six>,
    speed: Vec<Six>,
    /// Shift and turn that an open crack leaves in each spring.
    slack: Vec<Six>,
    /// Force and moment in each spring.
    tension: Vec<Six>,
    /// Energy in J that has gone into cracks or bends.
    lost: f64,
    /// How many times shorter than usual the steps are, if cracks or bends are
    /// followed.
    finer: Option<f64>,
}

impl Run {
    fn new(
        object: &Object,
        strength: &Strength,
        forces: &[Force],
        duration: f64,
        choice: usize,
        finer: Option<f64>,
    ) -> Self {
        let chain = Chain::new(object, strength, forces, choice);
        let zero = vec![[0.0; 6]; chain.segments.len()];
        let mut push = zero.clone();
        for force in forces {
            let axis = Plan::axis(object.parts()[force.part].piece.shape(), choice);
            let number = chain.nearest(object, force.part, force.at, axis);
            let moment = cross(sub(force.at, chain.segments[number].at), force.force);
            for k in 0..3 {
                push[number][k] += force.force[k];
                push[number][k + 3] += moment[k];
            }
        }
        Self {
            period: chain.period(&push),
            chain,
            push,
            duration,
            course: Course::Hit,
            time: 0.0,
            moved: zero.clone(),
            speed: zero.clone(),
            slack: zero.clone(),
            tension: zero,
            lost: 0.0,
            finer,
        }
    }

    /// Part of the push that has passed.
    fn passed(&self) -> f64 {
        if self.time < self.duration {
            0.5 * (1.0 - (PI * self.time / self.duration).cos())
        } else {
            1.0
        }
    }

    /// Length of the steps during the hit and after it.
    fn steps(&self) -> [f64; 2] {
        let (duration, period) = (self.duration, self.period);
        let quick = (duration / PER_HIT).min((period / PER_HIT).max(duration / PER_PERIOD));
        let slow = quick.max(period / PER_PERIOD);
        match self.finer {
            None => [quick, slow],
            // A crack opens as fast as the bar swings, even in a slow hit.
            Some(finer) => [quick.min(period / PER_PERIOD), slow].map(|step| step / finer),
        }
    }

    /// Go through the hit and the vibration after it, for as long as `each`
    /// wants to go on after a step.
    fn hit(&mut self, each: &mut impl FnMut(&mut Self) -> bool) -> bool {
        let [quick, _] = self.steps();
        self.until(self.duration, quick, each) && self.after(PERIODS * self.period, each)
    }

    /// Go on for some time after the hit.
    fn after(&mut self, seconds: f64, each: &mut impl FnMut(&mut Self) -> bool) -> bool {
        let [_, slow] = self.steps();
        self.until(self.time + seconds, slow, each)
    }

    fn until(&mut self, end: f64, step: f64, each: &mut impl FnMut(&mut Self) -> bool) -> bool {
        let count = ((end - self.time) / step).ceil().max(1.0);
        let step = (end - self.time) / count;
        let solver = Solver::new(&self.chain, 0.25 * step * step);
        for _ in 0..count as usize {
            self.step(&solver, step);
            if !each(self) {
                return false;
            }
        }
        true
    }

    /// Mean speed in a step without any push.
    fn coast(&self, solver: &Solver, step: f64) -> Vec<Six> {
        let pull = self.chain.pull(&self.tension);
        let mut right = self.chain.momentum(&self.speed);
        for (right, pull) in right.iter_mut().zip(pull) {
            for k in 0..6 {
                right[k] += 0.5 * step * pull[k];
            }
        }
        solver.solve(&self.chain, right)
    }

    /// The part of its highest strength that the force has at this time.
    fn strongest(&self, time: f64) -> f64 {
        if time >= self.duration {
            return 0.0;
        }
        match self.course {
            Course::Hit => (PI * time / self.duration).sin(),
            Course::Ramp(ramp) if time < ramp => 0.5 * (1.0 - (PI * time / ramp).cos()),
            Course::Ramp(_) | Course::Even => 1.0,
        }
    }

    /// An average-acceleration step, which neither adds nor removes energy.
    fn step(&mut self, solver: &Solver, step: f64) {
        // Solve for the mean speed of the step.
        let level = 0.5 * (self.strongest(self.time) + self.strongest(self.time + step));
        let pull = self.chain.pull(&self.tension);
        let mut right = self.chain.momentum(&self.speed);
        for (index, right) in right.iter_mut().enumerate() {
            for k in 0..6 {
                right[k] += 0.5 * step * (pull[index][k] + level * self.push[index][k]);
            }
        }
        let mean = solver.solve(&self.chain, right);
        let motions = self.moved.iter_mut().zip(&mut self.speed);
        for ((moved, speed), mean) in motions.zip(&mean) {
            for k in 0..6 {
                moved[k] += step * mean[k];
                speed[k] = 2.0 * mean[k] - speed[k];
            }
        }
        self.time += step;
        self.tension = self.chain.tension(&self.moved, &self.slack);
    }

    /// Stiffness of the spring between a segment and the one towards the root.
    fn stiffness(&self, index: usize) -> Six {
        let spring = self.chain.segments[index].root.as_ref();
        spring.map_or([1.0; 6], |(_, spring)| spring.stiffness)
    }

    /// Let a spring give way until it only carries this part of its load.
    fn give(&mut self, index: usize, keeps: f64) {
        let stiffness = self.stiffness(index);
        for (k, stiffness) in stiffness.into_iter().enumerate() {
            let tension = self.tension[index][k];
            self.slack[index][k] += (1.0 - keeps) * tension / stiffness;
            self.lost += 0.5 * (1.0 - keeps * keeps) * tension * tension / stiffness;
            self.tension[index][k] = keeps * tension;
        }
    }
}

impl Run {
    /// Let a spring bend until it only carries this part of its moment.
    fn bend(&mut self, index: usize, keeps: f64) {
        let stiffness = self.stiffness(index);
        for k in [3, 4] {
            let tension = self.tension[index][k];
            self.slack[index][k] += (1.0 - keeps) * tension / stiffness[k];
            self.lost += 0.5 * (1.0 - keeps * keeps) * tension * tension / stiffness[k];
            self.tension[index][k] = keeps * tension;
        }
    }
}

fn follow_hit(
    object: &Object,
    strength: &Strength,
    forces: &[Force],
    duration: f64,
    choice: usize,
    highest: &mut Vec<Peak>,
) {
    let mut run = Run::new(object, strength, forces, duration, choice, None);
    run.hit(&mut |run| {
        let springs = run.chain.segments.iter().zip(&run.tension);
        for (segment, tension) in springs {
            let Some((_, spring)) = &segment.root else {
                continue;
            };
            for strain in judge(object, strength, spring, tension) {
                keep(highest, strain, run.passed(), run.time);
            }
        }
        true
    });
}

/// Compare the load of a spring with the strength at both of its ends.
fn judge(object: &Object, strength: &Strength, spring: &Spring, load: &Six) -> Vec<Strain> {
    let [x, y, stretch, a, b, twist] = *load;
    let shear = x.hypot(y);
    match spring.site {
        Site::Layer(index) => {
            let section = Section::of(object.layers()[index].piece.shape(), 2);
            let bend = [a.abs(), b.abs()];
            crate::inside::judge_glue(strength, index, &section, stretch, bend, shear, twist)
                .into_iter()
                .collect()
        }
        // A chain has no such springs.
        Site::Slit { .. } => Vec::new(),
        Site::Cut { part, axis, at } => {
            let shape = object.parts()[part].piece.shape();
            let section = Section::of(shape, axis);
            let reach = 0.5 * spring.length;
            let thin = section.widths[0].min(section.widths[1]);
            let [low, high] = crate::inside::valid(object, part, axis, thin);
            let (from, to) = ((at - reach).max(low), (at + reach).min(high));
            if from > to + 1e-9 * thin {
                return Vec::new();
            }
            [from, to]
                .into_iter()
                .flat_map(|place| {
                    // The shear force changes the moment along the bar.
                    let away = place - at;
                    let bend = [(a - away * y).abs(), (b + away * x).abs()];
                    let at = place;
                    let site = Site::Cut { part, axis, at };
                    crate::inside::judge_piece(strength, site, &section, stretch, bend, twist)
                })
                .collect()
        }
    }
}

/// Whether two sites are in the same layer or piece.
fn same(a: Site, b: Site) -> bool {
    match (a, b) {
        (Site::Layer(a), Site::Layer(b)) => a == b,
        (Site::Cut { part: a, .. }, Site::Cut { part: b, .. }) => a == b,
        _ => false,
    }
}

fn keep(highest: &mut Vec<Peak>, strain: Strain, passed: f64, time: f64) {
    let broke_at = (strain.share >= 1.0).then_some(passed);
    match highest.iter_mut().find(|known| {
        known.strain.failure == strain.failure && same(known.strain.site, strain.site)
    }) {
        Some(known) => {
            if known.broke_at.is_none() && broke_at.is_some() {
                // It breaks here, whatever would happen later.
                *known = Peak {
                    strain,
                    broke_at,
                    after: time,
                    cracked: 0.0,
                };
            } else if strain.share > known.strain.share {
                let site = if known.broke_at.is_some() {
                    known.strain.site
                } else {
                    strain.site
                };
                known.strain = Strain { site, ..strain };
            }
        }
        None => highest.push(Peak {
            strain,
            broke_at,
            after: time,
            cracked: 0.0,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inside::strains;
    use crate::inside::tests::strength;
    use crate::{Glue, Joint, Library, Piece, Side, Spot};

    fn oak(shape: Shape) -> Piece {
        Piece::new(shape, "oak_along_grain", &Library::builtin().unwrap()).unwrap()
    }

    /// Highest breaking load during a hit, and under the same force when it is
    /// steady and the object rigid.
    fn compare(object: &Object, forces: &[Force], duration: f64) -> (f64, f64) {
        let known = strength(object);
        let quick = peaks(object, &known, forces, duration, f64::INFINITY)
            .peaks
            .into_iter()
            .map(|peak| peak.strain)
            .collect::<Vec<_>>();
        let slow = strains(object, &known, forces, [0.0; 3]);
        let highest = |strains: &[Strain]| {
            strains
                .iter()
                .filter(|strain| strain.failure == Failure::Breaks)
                .map(|strain| strain.share)
                .fold(0.0, f64::max)
        };
        (highest(&quick), highest(&slow))
    }

    const LENGTH: f64 = 1.0;
    const THICK: f64 = 0.01;

    fn slender() -> Object {
        let size = [LENGTH, THICK, THICK];
        Object::from(oak(Shape::Box { size }))
    }

    /// Period of the slowest vibration of a free bar, `2 pi L^2 / (22.373 c r)`
    /// with the speed of sound `c` and the radius of gyration `r`.
    fn slowest() -> f64 {
        let sound = (11e9_f64 / 720.0).sqrt();
        2.0 * PI * LENGTH * LENGTH / (22.373 * sound * THICK / 12.0_f64.sqrt())
    }

    fn at(x: f64, force: Vector) -> Force {
        Force {
            part: 0,
            at: [x, 0.0, 0.0],
            force,
        }
    }

    #[test]
    fn the_slowest_vibration_is_that_of_a_free_bar() {
        let bar = slender();
        let forces = [at(0.0, [0.0, 0.0, 1.0])];
        let known = strength(&bar);
        let chain = Chain::new(&bar, &known, &forces, 0);
        let mut push = vec![[0.0; 6]; chain.segments.len()];
        push[chain.nearest(&bar, 0, [0.0; 3], Some(0))][2] = 1.0;
        let ratio = chain.period(&push) / slowest();
        assert!((ratio - 1.0).abs() < 5e-3, "{ratio}");
    }

    /// Peak bending moment of a free bar hit by half a sine wave, compared with
    /// a rigid one. The numbers come from a separate finite-element program with
    /// 60 cubic bending elements and the exact answer of its 38 slowest
    /// vibrations.
    #[test]
    fn short_hits_bend_a_bar_as_a_modal_solution_says() {
        for (x, across_periods, expected) in [
            (0.0, 0.1, 0.51),
            (0.0, 0.3, 0.82),
            (0.0, 1.0, 1.48),
            (0.0, 3.0, 1.11),
            (-0.5, 0.03, 0.44),
            (-0.5, 0.1, 0.79),
            (-0.5, 0.7, 1.68),
            (-0.25, 0.2, 1.08),
        ] {
            for push in [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]] {
                let forces = [at(x * LENGTH, push)];
                let duration = across_periods * slowest();
                let (quick, slow) = compare(&slender(), &forces, duration);
                let ratio = quick / slow;
                assert!(
                    (ratio / expected - 1.0).abs() < 0.06,
                    "at {x}, {across_periods} periods: {ratio} should be {expected}"
                );
            }
        }
    }

    /// A slow push loads each part as if the object were rigid, whatever its
    /// shape.
    #[test]
    fn a_slow_push_is_a_steady_one() {
        let library = Library::builtin().unwrap();
        let handle = Shape::Cylinder {
            radius: 0.01,
            height: 0.3,
        };
        let head = Shape::Box {
            size: [0.1, 0.03, 0.03],
        };
        let mut hammer = Object::new("hammer", "handle", oak(handle));
        let glue = Glue {
            material: "pmma".to_string(),
            thickness: 2e-4,
        };
        let joint = Joint::new(
            Spot::on(Side::Top),
            Spot::on(Side::Bottom).shifted([0.01, 0.0]),
            glue,
        );
        hammer
            .glue("head", oak(head), &joint.turned(0.3), &library)
            .unwrap();
        let known = strength(&hammer);
        for (part, place, force) in [
            (0, [0.0, 0.01, -0.12], [3.0, -5.0, 1.0]),
            (1, [0.03, 0.01, 0.18], [-1.0, 4.0, -6.0]),
        ] {
            let forces = [Force {
                part,
                at: place,
                force,
            }];
            let steady = strains(&hammer, &known, &forces, [0.0; 3]);
            let slow = peaks(&hammer, &known, &forces, 1.0, f64::INFINITY).peaks;
            // The segments blur the small loads of a part that only carries
            // itself, so all are compared with the highest load.
            let breaks = |s: &&Strain| s.failure == Failure::Breaks;
            let highest = steady.iter().filter(breaks).map(|s| s.share);
            let highest = highest.fold(0.0, f64::max);
            for strain in steady.iter().filter(breaks) {
                let same = slow
                    .iter()
                    .map(|peak| peak.strain)
                    .find(|other| {
                        other.failure == strain.failure
                            && match (other.site, strain.site) {
                                (Site::Layer(a), Site::Layer(b)) => a == b,
                                (Site::Cut { part: a, .. }, Site::Cut { part: b, .. }) => a == b,
                                _ => false,
                            }
                    })
                    .unwrap();
                let off = (same.share - strain.share) / highest;
                assert!(off.abs() < 0.03, "{same:?} {strain:?}");
            }
        }
    }

    /// Two legs side by side are glued to the same stretch of the top.
    #[test]
    fn parts_side_by_side_do_not_make_a_spring_of_negative_length() {
        let mut table = Object::new(
            "table",
            "top",
            oak(Shape::Box {
                size: [0.8, 0.5, 0.03],
            }),
        );
        for (name, x, y) in [
            ("a", 0.3, 0.2),
            ("b", 0.3, -0.2),
            ("c", -0.3, 0.2),
            ("d", -0.31, -0.2),
        ] {
            let joint = Joint::new(
                Spot::of("top", Side::Bottom).shifted([x, y]),
                Spot::on(Side::Top),
                Glue {
                    material: "pmma".to_string(),
                    thickness: 2e-4,
                },
            );
            let leg = oak(Shape::Box {
                size: [0.05, 0.05, 0.5],
            });
            table
                .glue(name, leg, &joint, &Library::builtin().unwrap())
                .unwrap();
        }
        let forces = [at(0.1, [30.0, 20.0, -100.0])];
        let known = strength(&table);
        for choice in 0..2 {
            let chain = Chain::new(&table, &known, &forces, choice);
            for (_, spring) in chain.segments.iter().filter_map(|s| s.root.as_ref()) {
                assert!(spring.length > 0.0, "{spring:?}");
            }
        }
        for peak in peaks(&table, &known, &forces, 1e-3, f64::INFINITY).peaks {
            assert!(peak.strain.share < 1.0, "{peak:?}");
        }
    }

    /// A bar in two halves with glue of its own material swings like the whole.
    #[test]
    fn a_glued_bar_swings_like_the_whole_one() {
        let library = Library::builtin().unwrap();
        let glue = 1e-4;
        let half = Shape::Box {
            size: [0.5 * (LENGTH - glue), THICK, THICK],
        };
        let mut bar = Object::new("bar", "left", oak(half));
        let joint = Joint::new(
            Spot::on(Side::Right),
            Spot::on(Side::Left),
            Glue {
                material: "oak_along_grain".to_string(),
                thickness: glue,
            },
        );
        bar.glue("right", oak(half), &joint, &library).unwrap();
        let duration = 0.2 * slowest();
        let (whole, _) = compare(&slender(), &[at(-0.3, [0.0, 0.0, 1.0])], duration);
        let (glued, _) = compare(&bar, &[at(-0.05, [0.0, 0.0, 1.0])], duration);
        assert!((glued / whole - 1.0).abs() < 0.02, "{glued} {whole}");
    }

    /// The stress in a bar whose end stops suddenly depends on its speed: it is
    /// `2 rho c v` for a round one, times what the bending waves add on their
    /// way along the bar. That factor comes from the same separate program, for
    /// a bar that is clamped at the end that stops and does not shear. A steady force on a rigid
    /// object would be far off.
    #[test]
    fn a_handle_behind_a_stopping_head_is_limited_by_its_speed() {
        let library = Library::builtin().unwrap();
        let (radius, height) = (0.01, 0.5);
        let handle = oak(Shape::Cylinder { radius, height });
        let head = Shape::Box { size: [0.3; 3] };
        let head = Piece::new(head, "structural_steel", &library).unwrap();
        let mut hammer = Object::new("hammer", "handle", handle);
        let glue = Glue {
            material: "structural_steel".to_string(),
            thickness: 1e-3,
        };
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
        hammer.glue("head", head, &joint, &library).unwrap();
        // Pushed at its balance point, so that it hardly turns.
        let speed = 1.0;
        for (duration, factor) in [(3e-4, 3.07), (1e-3, 2.45)] {
            let force = 0.5 * PI * hammer.mass() * speed / duration;
            let forces = [Force {
                part: 1,
                at: hammer.balance_point(),
                force: [force, 0.0, 0.0],
            }];
            let (quick, slow) = compare(&hammer, &forces, duration);
            let expected = factor * 2.0 * (11e9_f64 * 720.0).sqrt() * speed / 99e6;
            assert!((quick / expected - 1.0).abs() < 0.08, "{quick} {expected}");
            assert!(slow > 3.0 * quick, "{slow} {quick}");
        }
    }

    /// A tube stretches and twists like a bar without its core. Its shear factors
    /// are the published ones for a thin wall, `2 (1 + ν) / (4 + 3 ν)`, and for no
    /// hole, `6 (1 + ν) / (7 + 6 ν)`.
    #[test]
    fn a_tube_is_as_stiff_as_a_bar_without_its_core() {
        let (radius, wall, height) = (0.02, 0.003, 1.0);
        // So long that shear hardly counts.
        let of = |shape: Shape| stiffness(&Section::of(shape, 2), 7e10, 50.0);
        let tube = of(Shape::Tube {
            radius,
            height,
            wall,
        });
        let [whole, core] =
            [radius, radius - wall].map(|radius| of(Shape::Cylinder { radius, height }));
        for k in 0..6 {
            let expected = whole[k] - core[k];
            let tolerance = if k < 2 { 1e-5 } else { 1e-12 };
            assert!((tube[k] / expected - 1.0).abs() < tolerance, "{k}");
        }
        let thin = 2.0 * (1.0 + POISSON) / (4.0 + 3.0 * POISSON);
        assert!((sheared(1.0 - 1e-9) - thin).abs() < 1e-8);
        let solid = 6.0 * (1.0 + POISSON) / (7.0 + 6.0 * POISSON);
        assert!((sheared(1e-9) - solid).abs() < 1e-12 && (sheared(0.0) - solid).abs() < 0.02);
    }
}
