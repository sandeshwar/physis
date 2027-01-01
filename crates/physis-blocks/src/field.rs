//! Temperature inside an object of several glued pieces.
//!
//! Each piece is divided into cells: a box along x, y and z, and a cylinder or tube
//! along its radius, around its axis and along its height. A shard is divided like
//! the tube it was part of. Heat flows between
//! neighbouring cells, from the outer ones to the air, and through each layer
//! of glue between the cells that face each other there. A layer is thin, so it
//! has no cells of its own: it is a resistance between the two sides, and each
//! side carries half of the heat that the layer holds. Its narrow edge does not
//! touch the air.

pub(crate) mod touching;

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use crate::object::{Layer, Object, Remains};
use crate::vector::{Vector, rotate, unrotate};
use crate::{BlockError, Piece, Shape};

/// Cells across the thinnest direction of a piece, and the most along any.
const FEWEST: f64 = 16.0;
const MOST: f64 = 32.0;
/// Cells around a cylinder or tube.
const AROUND: usize = 24;
/// Each cell of the smaller glued side is split into this many parts along both
/// directions, to find the cells of the larger side that lie opposite.
const SPLIT: usize = 6;
/// The heat of a broken layer is spread over this many cells along both
/// directions.
const SPREAD: usize = 24;
/// Longest step, as a part of the time since the start. Heat flow slows down
/// steadily, so the steps can grow.
const GROWTH: f64 = 0.05;
/// Remaining error of the linear solver, relative to the heat that moves.
const SOLVED: f64 = 1e-11;

/// Material values of one piece or layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Values {
    pub conductivity: f64,
    /// Density times specific heat.
    pub capacity: f64,
}

/// Spreads the numbers from -1 to 1 so that they lie closer at both ends, where
/// their distance is 0.3 times the even one.
fn finer_outside(even: f64) -> f64 {
    const PART: f64 = 0.7;
    (1.0 - PART) * even + PART * (0.5 * PI * even).sin()
}

/// Cells of one piece. The first axis is the radius for a cylinder or tube, and
/// the second the angle around it.
#[derive(Clone, Debug)]
struct Grid {
    round: bool,
    /// Whether the cells do not close around the axis.
    open: bool,
    /// Distance from the axis to the balance point, along x.
    aside: f64,
    edges: [Vec<f64>; 3],
    /// Number of the first cell in the whole object.
    first: usize,
}

impl Grid {
    fn new(shape: Shape, first: usize) -> Self {
        // Heat leaves through the surface, so cells are smaller there.
        let across = |length: f64, parts: usize| -> Vec<f64> {
            (0..=parts)
                .map(|i| 0.5 * length * finer_outside(2.0 * i as f64 / parts as f64 - 1.0))
                .collect()
        };
        let (round, lengths) = match shape {
            Shape::Box { size } => (false, size),
            Shape::Cylinder { radius, height } => (true, [2.0 * radius, 0.0, height]),
            Shape::Tube { height, wall, .. } | Shape::Shard { height, wall, .. } => {
                (true, [wall, 0.0, height])
            }
            // A ball has no flat side, so it is never glued.
            Shape::Sphere { .. } => unreachable!("a ball cannot be glued"),
        };
        let thinnest = lengths
            .into_iter()
            .filter(|&length| length > 0.0)
            .fold(f64::INFINITY, f64::min);
        let cells = |length: f64| (length / thinnest * FEWEST).round().min(MOST) as usize;
        let [x, y, z] = lengths;
        let along = across(z, cells(z));
        let edges = if round {
            let radii = if let Shape::Tube { radius, wall, .. }
            | Shape::Shard { radius, wall, .. } = shape
            {
                let from_middle = across(wall, cells(wall)).into_iter();
                from_middle.map(|x| radius - 0.5 * wall + x).collect()
            } else {
                across(x, 2 * cells(x).div_ceil(2)).split_off(cells(x).div_ceil(2))
            };
            let angles = if let Shape::Shard { arc, .. } = shape {
                let parts = (AROUND as f64 * arc / TAU).ceil();
                (0..=parts as usize)
                    .map(|i| arc * (i as f64 / parts - 0.5))
                    .collect()
            } else {
                (0..=AROUND)
                    .map(|i| TAU * i as f64 / AROUND as f64)
                    .collect()
            };
            [radii, angles, along]
        } else {
            [across(x, cells(x)), across(y, cells(y)), along]
        };
        Self {
            round,
            open: matches!(shape, Shape::Shard { .. }),
            aside: shape.aside(),
            edges,
            first,
        }
    }

    /// Whether it has an inner side.
    fn hollow(&self) -> bool {
        self.round && self.edges[0][0] > 0.0
    }

    fn count(&self, axis: usize) -> usize {
        self.edges[axis].len() - 1
    }

    fn len(&self) -> usize {
        (0..3).map(|axis| self.count(axis)).product()
    }

    fn number(&self, cell: [usize; 3]) -> usize {
        self.first + (cell[0] * self.count(1) + cell[1]) * self.count(2) + cell[2]
    }

    fn cells(&self) -> impl Iterator<Item = [usize; 3]> {
        let [a, b, c] = [0, 1, 2].map(|axis| self.count(axis));
        (0..a).flat_map(move |i| (0..b).flat_map(move |j| (0..c).map(move |k| [i, j, k])))
    }

    fn width(&self, cell: [usize; 3], axis: usize) -> f64 {
        self.edges[axis][cell[axis] + 1] - self.edges[axis][cell[axis]]
    }

    fn middle(&self, axis: usize, index: usize) -> f64 {
        0.5 * (self.edges[axis][index] + self.edges[axis][index + 1])
    }

    /// Mean length of an arc of one radian, or 1 for a box.
    fn arc(&self, cell: [usize; 3]) -> f64 {
        if self.round {
            self.middle(0, cell[0])
        } else {
            1.0
        }
    }

    fn volume(&self, cell: [usize; 3]) -> f64 {
        let widths = [0, 1, 2].map(|axis| self.width(cell, axis));
        self.arc(cell) * widths.iter().product::<f64>()
    }

    /// Distance between the two faces of a cell across an axis.
    fn depth(&self, cell: [usize; 3], axis: usize) -> f64 {
        let around = if axis == 1 { self.arc(cell) } else { 1.0 };
        around * self.width(cell, axis)
    }

    /// Area of a face of a cell across an axis, on the upper or lower side.
    fn area(&self, cell: [usize; 3], axis: usize, upper: bool) -> f64 {
        let across = |other| self.width(cell, other);
        match (self.round, axis) {
            (true, 0) => self.edges[0][cell[0] + usize::from(upper)] * across(1) * across(2),
            (true, 2) => self.arc(cell) * across(0) * across(1),
            _ => (0..3).filter(|&k| k != axis).map(across).product(),
        }
    }

    /// Whether the cells close around an axis.
    fn closed(&self, axis: usize) -> bool {
        self.round && axis == 1 && !self.open
    }

    /// The next cell up an axis.
    fn next(&self, cell: [usize; 3], axis: usize) -> Option<[usize; 3]> {
        let mut next = cell;
        next[axis] += 1;
        if next[axis] == self.count(axis) {
            if !self.closed(axis) {
                return None;
            }
            next[axis] = 0;
        }
        Some(next)
    }

    /// Faces of a cell that lie on the surface of the piece.
    fn outside(&self, cell: [usize; 3]) -> Vec<(usize, bool)> {
        let axes: &[(usize, bool)] = if self.hollow() && !self.open {
            &[(0, false), (0, true), (2, false), (2, true)]
        } else if self.round && !self.open {
            &[(0, true), (2, false), (2, true)]
        } else {
            &[
                (0, false),
                (0, true),
                (1, false),
                (1, true),
                (2, false),
                (2, true),
            ]
        };
        let on_edge = |&(axis, upper): &(usize, bool)| {
            cell[axis] == if upper { self.count(axis) - 1 } else { 0 }
        };
        axes.iter().copied().filter(on_edge).collect()
    }

    /// Split a face of a cell into spots of equal area: that area, and the middle
    /// of each in the coordinates of the piece.
    fn spots(
        &self,
        cell: [usize; 3],
        axis: usize,
        upper: bool,
    ) -> (f64, impl Iterator<Item = Vector>) {
        let area = self.area(cell, axis, upper) / (SPLIT * SPLIT) as f64;
        let spots = (0..SPLIT * SPLIT).map(move |part| {
            let mut at = [0.0; 3];
            at[axis] = self.edges[axis][cell[axis] + usize::from(upper)];
            let others = (0..3).filter(|&other| other != axis);
            for (other, index) in others.zip([part / SPLIT, part % SPLIT]) {
                let share = (index as f64 + 0.5) / SPLIT as f64;
                let [low, high] = [0, 1].map(|end| self.edges[other][cell[other] + end]);
                at[other] = if self.round && other == 0 {
                    // Rings of equal area.
                    (low * low + share * (high * high - low * low)).sqrt()
                } else {
                    low + share * (high - low)
                };
            }
            self.point(at)
        });
        (area, spots)
    }

    /// From the piece's own coordinates to those of the grid.
    fn coordinates(&self, point: Vector) -> Vector {
        if self.round {
            let x = point[0] + self.aside;
            let angle = point[1].atan2(x);
            let angle = if self.open {
                angle
            } else {
                angle.rem_euclid(TAU)
            };
            [x.hypot(point[1]), angle, point[2]]
        } else {
            point
        }
    }

    fn point(&self, coordinates: Vector) -> Vector {
        let [a, b, c] = coordinates;
        if self.round {
            [a * b.cos() - self.aside, a * b.sin(), c]
        } else {
            coordinates
        }
    }

    /// The cell at a point, or the nearest one.
    fn locate(&self, point: Vector) -> [usize; 3] {
        let coordinates = self.coordinates(point);
        std::array::from_fn(|axis| {
            let edges = &self.edges[axis];
            edges[1..edges.len() - 1].partition_point(|&edge| edge <= coordinates[axis])
        })
    }

    /// Neighbouring cell middles along each axis with their weights.
    fn around(&self, point: Vector) -> [[(usize, f64); 2]; 3] {
        let coordinates = self.coordinates(point);
        let cell = self.locate(point);
        std::array::from_fn(|axis| {
            let count = self.count(axis);
            let at = coordinates[axis];
            let here = cell[axis];
            let offset = at - self.middle(axis, here);
            let other = if offset < 0.0 {
                here.checked_sub(1)
            } else {
                Some(here + 1).filter(|&next| next < count)
            };
            let width = self.edges[axis][here + 1] - self.edges[axis][here];
            let (other, distance) = match other {
                Some(other) => (
                    other,
                    (self.middle(axis, other) - self.middle(axis, here)).abs(),
                ),
                None if self.closed(axis) => (if here == 0 { count - 1 } else { 0 }, width),
                None => return [(here, 1.0), (here, 0.0)],
            };
            let part = offset.abs() / distance;
            [(here, 1.0 - part), (other, part)]
        })
    }
}

/// Temperatures in all cells of an object.
#[derive(Clone, Debug)]
pub(crate) struct Field {
    grids: Vec<Grid>,
    /// Temperature above the reference, which is that of the air if any, in K.
    cells: Vec<f64>,
    start: Vec<f64>,
    reference_k: f64,
    /// Heat per kelvin of each cell.
    capacities: Vec<f64>,
    /// Conductivity of each piece, and the heat transfer to the air.
    conductivities: Vec<f64>,
    transfer: Option<f64>,
    /// Pairs of cells and the heat flow between them per kelvin.
    links: Vec<(usize, usize, f64)>,
    /// Heat flow per kelvin from each cell to the air.
    exposed: Vec<f64>,
    time: f64,
    shortest: f64,
    to_air: f64,
}

/// What an object is made of and how warm its pieces are.
pub(crate) struct Setup<'a> {
    pub object: &'a Object,
    pub pieces: &'a [Values],
    pub layers: &'a [Values],
    pub remains: &'a [Values],
    /// Starting temperature of each piece in K.
    pub start_k: &'a [f64],
    /// Air temperature in K and heat transfer.
    pub air: Option<(f64, f64)>,
}

/// The cells of each piece.
fn grids(object: &Object) -> Vec<Grid> {
    let mut count = 0;
    let parts = object.parts().iter();
    parts
        .map(|part| {
            let grid = Grid::new(part.piece.shape(), count);
            count += grid.len();
            grid
        })
        .collect()
}

impl Field {
    pub fn new(setup: &Setup<'_>) -> Self {
        let grids = grids(setup.object);
        let count = grids.iter().map(Grid::len).sum();
        let reference_k = setup.air.map_or(setup.start_k[0], |(kelvin, _)| kelvin);
        let mut field = Self {
            cells: Vec::with_capacity(count),
            start: Vec::new(),
            reference_k,
            capacities: Vec::with_capacity(count),
            conductivities: setup
                .pieces
                .iter()
                .map(|values| values.conductivity)
                .collect(),
            transfer: setup.air.map(|(_, transfer)| transfer),
            links: Vec::new(),
            exposed: vec![0.0; count],
            time: 0.0,
            shortest: f64::INFINITY,
            to_air: 0.0,
            grids,
        };
        for ((grid, values), start) in field.grids.iter().zip(setup.pieces).zip(setup.start_k) {
            for cell in grid.cells() {
                field.cells.push(start - reference_k);
                field.capacities.push(values.capacity * grid.volume(cell));
                for axis in 0..3 {
                    let depth = grid.depth(cell, axis);
                    let quick = depth * depth * values.capacity / values.conductivity;
                    // Cells near the axis of a cylinder are very narrow.
                    if axis != 1 {
                        field.shortest = field.shortest.min(quick);
                    }
                    if let Some(next) = grid.next(cell, axis) {
                        let distance = 0.5 * (depth + grid.depth(next, axis));
                        let flow = values.conductivity * grid.area(cell, axis, true) / distance;
                        field
                            .links
                            .push((grid.number(cell), grid.number(next), flow));
                    }
                }
            }
        }
        field.start = field.cells.clone();
        // Area of outer faces that glue covers.
        let mut covered = BTreeMap::new();
        for (layer, values) in setup.object.layers().iter().zip(setup.layers) {
            field.join(setup, layer, *values, &mut covered);
        }
        for (left, values) in setup.object.remains().iter().zip(setup.remains) {
            field.hold(setup, left, *values);
        }
        if let Some((_, transfer)) = setup.air {
            for (grid, values) in field.grids.iter().zip(setup.pieces) {
                for cell in grid.cells() {
                    let number = grid.number(cell);
                    for (axis, upper) in grid.outside(cell) {
                        let hidden = covered.get(&(number, axis, upper)).copied();
                        let area = grid.area(cell, axis, upper) - hidden.unwrap_or(0.0);
                        let inside = 0.5 * grid.depth(cell, axis) / values.conductivity;
                        field.exposed[number] += area.max(0.0) / (1.0 / transfer + inside);
                    }
                }
            }
        }
        field
    }

    /// Let the cells below the remains of a layer carry their heat.
    fn hold(&mut self, setup: &Setup<'_>, left: &Remains, glue: Values) {
        // Where the spots with numbers from -1 to 1 along both directions lie.
        let spot = |x: f64, y: f64| match left.piece.shape() {
            Shape::Box { size } => [x * (0.5 * size[0]), y * (0.5 * size[1]), 0.0],
            Shape::Cylinder { radius, .. } | Shape::Sphere { radius } => {
                let half = radius * 0.5_f64.sqrt();
                [x * half, y * half, 0.0]
            }
            Shape::Tube { radius, wall, .. } => {
                // Rings of equal area.
                let (low, high) = ((radius - wall).powi(2), radius * radius);
                let away = (0.5 * (low + high) + 0.5 * x * (high - low)).sqrt();
                [away * (PI * y).cos(), away * (PI * y).sin(), 0.0]
            }
            Shape::Shard {
                radius, wall, arc, ..
            } => {
                let (low, high) = ((radius - wall).powi(2), radius * radius);
                let away = (0.5 * (low + high) + 0.5 * x * (high - low)).sqrt();
                let (sin, cos) = (0.5 * arc * y).sin_cos();
                [away * cos - left.piece.shape().aside(), away * sin, 0.0]
            }
        };
        let place = setup.object.parts()[left.part].place;
        let share = glue.capacity * left.piece.shape().volume() / (SPREAD * SPREAD) as f64;
        for part in 0..SPREAD * SPREAD {
            let [x, y] = [part / SPREAD, part % SPREAD]
                .map(|index| (2 * index + 1) as f64 / SPREAD as f64 - 1.0);
            let point = left.place.outward(spot(x, y));
            let grid = &self.grids[left.part];
            let cell = grid.number(grid.locate(place.inward(point)));
            self.capacities[cell] += share;
        }
    }

    /// Let heat through a layer of glue.
    fn join(
        &mut self,
        setup: &Setup<'_>,
        layer: &Layer,
        glue: Values,
        covered: &mut BTreeMap<(usize, usize, bool), f64>,
    ) {
        let parts = setup.object.parts();
        let [below, above] = layer.pieces;
        // The smaller side is covered completely, so its cells tile the glue.
        let (inner, outer) = if layer.covers_base {
            (below, above)
        } else {
            (above, below)
        };
        // Direction out of a piece into the glue, as an axis and a sign.
        let out = |piece: usize| {
            let sign = if piece == below { 1.0 } else { -1.0 };
            let ahead = rotate(layer.place.orientation, [0.0, 0.0, sign]);
            let inside = unrotate(parts[piece].place.orientation, ahead);
            let axis = (0..3).fold(0, |best, k| {
                if inside[k].abs() > inside[best].abs() {
                    k
                } else {
                    best
                }
            });
            (axis, inside[axis] > 0.0)
        };
        let (inner_axis, inner_upper) = out(inner);
        let (outer_axis, outer_upper) = out(outer);
        let opposite = |point: Vector| -> [usize; 3] {
            let there = parts[outer].place.inward(parts[inner].place.outward(point));
            let mut cell = self.grids[outer].locate(there);
            cell[outer_axis] = if outer_upper {
                self.grids[outer].count(outer_axis) - 1
            } else {
                0
            };
            cell
        };
        let resistance = |piece: usize, cell: [usize; 3], axis: usize| {
            0.5 * self.grids[piece].depth(cell, axis) / setup.pieces[piece].conductivity
        };
        let grid = &self.grids[inner];
        let mut flows: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut held: Vec<(usize, f64)> = Vec::new();
        for cell in grid.cells() {
            if !grid.outside(cell).contains(&(inner_axis, inner_upper)) {
                continue;
            }
            let near = grid.number(cell);
            let whole = grid.area(cell, inner_axis, inner_upper);
            *covered
                .entry((near, inner_axis, inner_upper))
                .or_insert(0.0) += whole;
            let (area, spots) = grid.spots(cell, inner_axis, inner_upper);
            for spot in spots {
                let there = opposite(spot);
                let far = self.grids[outer].number(there);
                let total = resistance(inner, cell, inner_axis)
                    + layer.thickness / glue.conductivity
                    + resistance(outer, there, outer_axis);
                *flows.entry((near, far)).or_insert(0.0) += area / total;
                *covered.entry((far, outer_axis, outer_upper)).or_insert(0.0) += area;
                let half = 0.5 * area * layer.thickness * glue.capacity;
                held.extend([(near, half), (far, half)]);
            }
        }
        self.links
            .extend(flows.into_iter().map(|((a, b), flow)| (a, b, flow)));
        for (cell, heat) in held {
            self.capacities[cell] += heat;
        }
    }

    pub fn advance(&mut self, seconds: f64) {
        let end = self.time + seconds;
        while self.time < end {
            let longest = (GROWTH * self.time).max(self.shortest);
            let parts = ((end - self.time) / longest).ceil().max(1.0);
            let step = (end - self.time) / parts;
            self.step(step);
            self.time = if parts > 1.0 && self.time + step > self.time {
                self.time + step
            } else {
                end
            };
        }
    }

    /// One step of the TR-BDF2 method, which is accurate to second order and
    /// damps fast changes: a trapezoid step to 59 % of the time, then a step
    /// that uses both earlier temperatures.
    fn step(&mut self, seconds: f64) {
        let root = std::f64::consts::SQRT_2;
        let split = 2.0 - root;
        let weight = (1.0 - 0.5 * root) * seconds;
        let old = self.cells.clone();
        let flow = self.inflow(&old);
        let known: Vec<f64> = (0..old.len())
            .map(|i| self.capacities[i] * old[i] + weight * flow[i])
            .collect();
        let middle = self.solve(weight, &known, old.clone());
        let (new, before) = (
            1.0 / (split * (2.0 - split)),
            (1.0 - split).powi(2) / (split * (2.0 - split)),
        );
        let known: Vec<f64> = (0..old.len())
            .map(|i| self.capacities[i] * (new * middle[i] - before * old[i]))
            .collect();
        self.cells = self.solve(weight, &known, middle.clone());
        // The same weights turn the flows of the three times into heat.
        let early = 0.25 * root * seconds;
        self.to_air += early * (self.outflow(&old) + self.outflow(&middle))
            + weight * self.outflow(&self.cells);
    }

    /// Heat flowing into each cell, in W. The air is at the reference.
    fn inflow(&self, cells: &[f64]) -> Vec<f64> {
        let mut flow: Vec<f64> = cells
            .iter()
            .zip(&self.exposed)
            .map(|(cell, exposed)| -exposed * cell)
            .collect();
        for &(a, b, per_kelvin) in &self.links {
            let heat = per_kelvin * (cells[b] - cells[a]);
            flow[a] += heat;
            flow[b] -= heat;
        }
        flow
    }

    fn outflow(&self, cells: &[f64]) -> f64 {
        cells
            .iter()
            .zip(&self.exposed)
            .map(|(cell, exposed)| exposed * cell)
            .sum()
    }

    /// Solve `capacity T - weight inflow(T) = known` with conjugate gradients.
    fn solve(&self, weight: f64, known: &[f64], mut guess: Vec<f64>) -> Vec<f64> {
        let mut diagonal: Vec<f64> = self
            .capacities
            .iter()
            .zip(&self.exposed)
            .map(|(capacity, exposed)| capacity + weight * exposed)
            .collect();
        for &(a, b, per_kelvin) in &self.links {
            diagonal[a] += weight * per_kelvin;
            diagonal[b] += weight * per_kelvin;
        }
        let apply = |cells: &[f64]| -> Vec<f64> {
            let flow = self.inflow(cells);
            (0..cells.len())
                .map(|i| self.capacities[i] * cells[i] - weight * flow[i])
                .collect()
        };
        let sum = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let scaled = |residual: &[f64]| -> Vec<f64> {
            residual.iter().zip(&diagonal).map(|(r, d)| r / d).collect()
        };
        let mut residual: Vec<f64> = known
            .iter()
            .zip(apply(&guess))
            .map(|(known, now)| known - now)
            .collect();
        let limit = SOLVED * SOLVED * sum(known, &scaled(known));
        let mut better = scaled(&residual);
        let mut size = sum(&residual, &better);
        let mut direction = better;
        // Without rounding it would end after one round per cell.
        for _ in 0..guess.len() {
            if size <= limit {
                break;
            }
            let image = apply(&direction);
            let length = size / sum(&direction, &image);
            for i in 0..guess.len() {
                guess[i] += length * direction[i];
                residual[i] -= length * image[i];
            }
            better = scaled(&residual);
            let next = sum(&residual, &better);
            for i in 0..guess.len() {
                direction[i] = better[i] + next / size * direction[i];
            }
            size = next;
        }
        guess
    }

    /// Take over the temperatures of the whole that this was a part of, given by
    /// `at` for a piece and a point in it.
    pub fn take_over(&mut self, at: impl Fn(usize, Vector) -> f64) {
        for (piece, grid) in self.grids.iter().enumerate() {
            for cell in grid.cells() {
                let middle = [0, 1, 2].map(|axis| grid.middle(axis, cell[axis]));
                self.cells[grid.number(cell)] = at(piece, grid.point(middle)) - self.reference_k;
            }
        }
        self.start.clone_from(&self.cells);
    }

    /// Change all temperatures by the same amount, as if it had started so.
    pub fn shift(&mut self, kelvin: f64) {
        for cell in &mut self.cells {
            *cell += kelvin;
        }
        self.start.clone_from(&self.cells);
    }

    /// Heat per kelvin of the whole object in J/K.
    pub fn capacity(&self) -> f64 {
        self.capacities.iter().sum()
    }

    /// Average over one piece.
    pub fn mean_of(&self, piece: usize) -> f64 {
        let cells = self.grids[piece].first..self.grids[piece].first + self.grids[piece].len();
        let capacity: f64 = self.capacities[cells.clone()].iter().sum();
        let heat: f64 = cells.map(|i| self.capacities[i] * self.cells[i]).sum();
        self.reference_k + heat / capacity
    }

    /// Average over the object, weighted by how much heat each part holds.
    pub fn mean(&self) -> f64 {
        let total: f64 = self.capacities.iter().sum();
        let heat: f64 = self
            .cells
            .iter()
            .zip(&self.capacities)
            .map(|(cell, capacity)| cell * capacity)
            .sum();
        self.reference_k + heat / total
    }

    /// Temperature at a point in the coordinates of a piece.
    pub fn at(&self, piece: usize, point: Vector) -> f64 {
        let grid = &self.grids[piece];
        let [a, b, c] = grid.around(point);
        let mut sum = 0.0;
        for (i, x) in a {
            for (j, y) in b {
                for (k, z) in c {
                    sum += x * y * z * self.cells[grid.number([i, j, k])];
                }
            }
        }
        self.reference_k + sum
    }

    /// Heat content now minus heat content at the start, in J.
    pub fn stored(&self) -> f64 {
        (0..self.cells.len())
            .map(|i| self.capacities[i] * (self.cells[i] - self.start[i]))
            .sum()
    }

    /// Heat given to the air so far, in J, added up from the flow through the
    /// surface.
    pub fn to_air(&self) -> f64 {
        self.to_air
    }
}

/// Values of a solid at a temperature.
pub(crate) fn values(piece: &Piece, kelvin: f64) -> Result<Values, BlockError> {
    let material = piece.material();
    Ok(Values {
        conductivity: material.require_at("thermal_conductivity", kelvin)?,
        capacity: piece.mass() / piece.shape().volume()
            * material.require_at("specific_heat", kelvin)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heat;
    use crate::{Glue, Joint, Library, Side, Spot};

    fn block(shape: Shape) -> Object {
        let library = Library::builtin().unwrap();
        Object::from(Piece::new(shape, "structural_steel", &library).unwrap())
    }

    fn glued(base: Shape, top: Shape, joint: &Joint) -> Object {
        let library = Library::builtin().unwrap();
        let mut object = block(base);
        object.glue("top", block(top), joint, &library).unwrap();
        object
    }

    fn glue(thickness: f64) -> Glue {
        Glue {
            material: "oak_along_grain".to_string(),
            thickness,
        }
    }

    const PLAIN: Values = Values {
        conductivity: 1.0,
        capacity: 1.0,
    };

    /// Total heat per kelvin, without the glue's share, is the volume.
    #[test]
    fn cells_fill_each_shape() {
        for shape in [
            Shape::Box {
                size: [1.0, 0.3, 0.7],
            },
            Shape::Cylinder {
                radius: 0.4,
                height: 2.0,
            },
            Shape::Tube {
                radius: 0.5,
                height: 0.7,
                wall: 0.1,
            },
            Shape::Shard {
                radius: 0.5,
                height: 0.7,
                wall: 0.1,
                arc: 1.5,
            },
            Shape::Shard {
                radius: 0.5,
                height: 0.7,
                wall: 0.1,
                arc: TAU,
            },
        ] {
            let field = Field::new(&Setup {
                object: &block(shape),
                pieces: &[PLAIN],
                layers: &[],
                remains: &[],
                start_k: &[400.0],
                air: Some((300.0, 1e-9)),
            });
            let volume: f64 = field.capacities.iter().sum();
            assert!((volume / shape.volume() - 1.0).abs() < 1e-12);
            // The resistance inside the outer cells hardly matters here.
            let area = field.exposed.iter().sum::<f64>() / 1e-9;
            assert!((area / shape.surface_area() - 1.0).abs() < 1e-6);
        }
    }

    /// The solution for one piece uses other equations, which are checked
    /// against published series.
    #[test]
    fn one_piece_cools_as_in_the_solution_for_one_piece() {
        for shape in [
            Shape::Box {
                size: [2.0, 3.0, 1.0],
            },
            Shape::Cylinder {
                radius: 0.5,
                height: 2.0,
            },
            Shape::Tube {
                radius: 0.5,
                height: 3.0,
                wall: 0.4,
            },
        ] {
            // Below 0.5 the other solution gives the cylinder one temperature.
            for transfer in [0.6, 5.0] {
                let mut field = Field::new(&Setup {
                    object: &block(shape),
                    pieces: &[PLAIN],
                    layers: &[],
                    remains: &[],
                    start_k: &[400.0],
                    air: Some((300.0, transfer)),
                });
                let mut cooling = heat::Cooling::new(heat::Setup {
                    shape,
                    mass: shape.volume(),
                    conductivity: 1.0,
                    specific_heat: 1.0,
                    heat_transfer: transfer,
                    start_k: 400.0,
                    air_k: 300.0,
                });
                for _ in 0..4 {
                    field.advance(0.03);
                    cooling.advance(0.03);
                    let (got, expected) = (field.mean(), cooling.mean());
                    assert!((got - expected).abs() < 0.2, "{got} not {expected}");
                    let (got, expected) = (field.at(0, [0.2; 3]), cooling.at([0.2; 3]));
                    assert!((got - expected).abs() < 0.5, "{got} not {expected}");
                    let whole = field.stored().abs();
                    assert!((field.to_air() + field.stored()).abs() < 1e-7 * whole);
                }
            }
        }
    }

    /// Two halves of a bar at different temperatures even out as in the series
    /// for an insulated bar with a step in the middle.
    #[test]
    fn heat_crosses_a_layer_of_the_same_material_unhindered() {
        let half = Shape::Box {
            size: [0.2, 0.3, 0.495],
        };
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue(0.01));
        let object = glued(half, half, &joint);
        let mut field = Field::new(&Setup {
            object: &object,
            pieces: &[PLAIN; 2],
            layers: &[PLAIN],
            remains: &[],
            start_k: &[400.0, 300.0],
            air: None,
        });
        for time in [0.01, 0.05, 0.2] {
            field.advance(time - field.time);
            // The bar has length 1; `x` counts from its lower end.
            for z in [-0.2, 0.0, 0.2] {
                let x = z + 0.2475;
                let wave = |n: i32| {
                    let k = f64::from(n) * std::f64::consts::PI;
                    (0.5 * k).sin() / k * (k * x).cos() * (-k * k * time).exp()
                };
                let expected = 350.0 + 200.0 * (1..200).map(wave).sum::<f64>();
                let got = field.at(0, [0.0, 0.0, z]);
                assert!((got - expected).abs() < 0.3, "{got} not {expected}");
            }
            assert!(field.stored().abs() < 1e-9);
        }
    }

    /// Two blocks that conduct very well, with glue that conducts badly, each
    /// have one temperature. Their difference decays exponentially, at a rate
    /// that only the area and thickness of the glue decide.
    fn check_pace(base: Shape, top: Shape, joint: &Joint, area: f64) {
        let quick = Values {
            conductivity: 1e4,
            capacity: 1.0,
        };
        let slow = Values {
            conductivity: 1.0,
            capacity: 1e-9,
        };
        let mut field = Field::new(&Setup {
            object: &glued(base, top, joint),
            pieces: &[quick; 2],
            layers: &[slow],
            remains: &[],
            start_k: &[400.0, 300.0],
            air: None,
        });
        let (below, above) = (base.volume(), top.volume());
        let rate = area / joint.glue.thickness * (1.0 / below + 1.0 / above);
        field.advance(0.5 / rate);
        let difference = field.at(0, [0.0; 3]) - field.at(1, [0.0; 3]);
        let expected = 100.0 * (-0.5_f64).exp();
        assert!(
            (difference - expected).abs() < 0.2,
            "{difference} not {expected}"
        );
        let mean = (400.0 * below + 300.0 * above) / (below + above);
        assert!((field.mean() - mean).abs() < 1e-6);
    }

    const PLATE: Shape = Shape::Box {
        size: [0.5, 0.45, 0.4],
    };
    const ROD: Shape = Shape::Cylinder {
        radius: 0.15,
        height: 0.4,
    };

    #[test]
    fn glue_off_the_middle_of_a_larger_side_sets_the_pace() {
        let spot = Spot::on(Side::Top).shifted([0.1, -0.07]);
        let joint = Joint::new(spot, Spot::on(Side::Bottom), glue(0.01));
        check_pace(PLATE, ROD, &joint, ROD.volume() / 0.4);
    }

    #[test]
    fn glue_below_a_larger_side_sets_the_pace() {
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue(0.01));
        check_pace(ROD, PLATE, &joint, ROD.volume() / 0.4);
    }

    #[test]
    fn glue_between_turned_sides_sets_the_pace() {
        let bar = Shape::Box {
            size: [0.35, 0.3, 0.25],
        };
        let joint =
            Joint::new(Spot::on(Side::Right), Spot::on(Side::Bottom), glue(0.01)).turned(0.7);
        check_pace(bar, PLATE, &joint, 0.3 * 0.25);
    }

    /// Glue hides its area from the air on both sides.
    #[test]
    fn glued_sides_do_not_touch_the_air() {
        let plate = Shape::Box {
            size: [1.0, 0.8, 0.2],
        };
        let rod = Shape::Cylinder {
            radius: 0.15,
            height: 0.4,
        };
        let joint = Joint::new(
            Spot::on(Side::Top).shifted([0.31, -0.17]),
            Spot::on(Side::Bottom),
            glue(0.01),
        );
        let field = Field::new(&Setup {
            object: &glued(plate, rod, &joint),
            pieces: &[PLAIN; 2],
            layers: &[PLAIN],
            remains: &[],
            start_k: &[400.0, 400.0],
            air: Some((300.0, 1e-9)),
        });
        let area = field.exposed.iter().sum::<f64>() / 1e-9;
        let glued = rod.volume() / 0.4;
        let expected = plate.surface_area() + rod.surface_area() - 2.0 * glued;
        assert!(
            (area / expected - 1.0).abs() < 2e-3,
            "{area} not {expected}"
        );
    }

    /// A tube on a plate: the ring of glue sets the pace, hides its area on both
    /// sides, and leaves its heat behind when it breaks.
    #[test]
    fn a_ring_of_glue_passes_and_holds_heat() {
        let tube = Shape::Tube {
            radius: 0.2,
            height: 0.3,
            wall: 0.05,
        };
        let ring = tube.volume() / 0.3;
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue(0.01));
        check_pace(PLATE, tube, &joint, ring);
        let object = glued(PLATE, tube, &joint);
        let field = |object: &Object, layers: &[Values], remains: &[Values]| {
            let pieces = object.parts().len();
            Field::new(&Setup {
                object,
                pieces: &[PLAIN; 2][..pieces],
                layers,
                remains,
                start_k: &[400.0; 2][..pieces],
                air: Some((300.0, 1e-9)),
            })
        };
        let whole = field(&object, &[PLAIN], &[]);
        let area = whole.exposed.iter().sum::<f64>() / 1e-9;
        let expected = PLATE.surface_area() + tube.surface_area() - 2.0 * ring;
        assert!((area / expected - 1.0).abs() < 2e-3, "{area} {expected}");

        let parts = object.broken(crate::inside::Site::Layer(0));
        for (part, shape) in parts.iter().zip([PLATE, tube]) {
            let half = field(&part.object, &[], &[PLAIN]);
            let expected = shape.volume() + 0.5 * ring * 0.01;
            assert!((half.capacity() / expected - 1.0).abs() < 1e-12);
        }
    }
}
