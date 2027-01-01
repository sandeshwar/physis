//! Loads inside an object, and how close they come to breaking it.
//!
//! Glue never closes a ring, so a cut through a layer or a piece always leaves
//! two separate sides. Whatever one side needs to move along with the object,
//! beyond the outside forces on it, must pass through the cut. This gives the
//! force and moment there exactly for a rigid object.
//!
//! Pieces count as bars: the stress in a cut is `N / A + M / Z`, as in any
//! textbook. A piece less than [`BAR`] times as long as thick is too stocky for
//! that. The section of a tube counts as rigid: a wall that gives way only where
//! something presses on it is judged only during a hit; see [`crate::walls`].
//! This holds for steady loads. During a hit the object vibrates; see
//! [`crate::swing`].

use std::f64::consts::PI;

use crate::object::Object;
use crate::report::Failure;
use crate::solids::Strength;
use crate::vector::{Place, Vector, add, cross, rotate, scale, solve, sub, unrotate};
use crate::{Piece, Shape, UsedValue};

/// Shortest bar, as length over thickness.
pub(crate) const BAR: f64 = 2.0;
/// Places along a bar where its load is worked out, besides those where
/// something touches it or is glued to it.
const PLACES: usize = 41;

/// A force from outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Force {
    /// The piece on which it acts.
    pub part: usize,
    /// Where, in the object's coordinates.
    pub at: Vector,
    /// In N, along the object's axes.
    pub force: Vector,
}

/// Where an object can fail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Site {
    /// In this layer of glue.
    Layer(usize),
    /// Across this piece, at a distance from its middle along one of its axes.
    Cut { part: usize, axis: usize, at: f64 },
    /// Along the wall of this tube or shard, at an angle around the tube's axis
    /// from the piece's x axis.
    Slit { part: usize, angle: f64 },
}

impl Site {
    /// The piece that gives way, or `None` for glue.
    pub fn part(self) -> Option<usize> {
        match self {
            Self::Layer(_) => None,
            Self::Cut { part, .. } | Self::Slit { part, .. } => Some(part),
        }
    }
}

/// The highest load of one layer or piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Strain {
    pub site: Site,
    pub failure: Failure,
    /// Load as a fraction of what it can take.
    pub share: f64,
    /// The same for the strongest and the weakest material within the published
    /// spread.
    pub range: [f64; 2],
}

/// A mass with its place and its inertia about its own middle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lump {
    pub mass: f64,
    pub place: Place,
    /// Along its own axes.
    inertia: Vector,
}

impl Lump {
    pub fn new(piece: &Piece, place: Place) -> Self {
        Self {
            mass: piece.mass(),
            place,
            inertia: piece.inertia(),
        }
    }

    /// Inertia times a vector.
    pub fn momentum(&self, spin: Vector) -> Vector {
        let own = unrotate(self.place.orientation, spin);
        let turned = std::array::from_fn(|k| self.inertia[k] * own[k]);
        rotate(self.place.orientation, turned)
    }
}

/// How a rigid object speeds up.
#[derive(Clone, Copy, Debug)]
struct Pace {
    balance: Vector,
    /// Of the balance point, without gravity, which pulls all parts alike.
    acceleration: Vector,
    turning: Vector,
    spin: Vector,
}

/// Force and moment that hold one side of a cut to the other.
#[derive(Clone, Copy, Debug, Default)]
struct Through {
    force: Vector,
    moment: Vector,
}

impl Through {
    /// Ask for the motion of a mass.
    fn carry(&mut self, lump: &Lump, pace: &Pace, about: Vector) {
        let arm = sub(lump.place.position, pace.balance);
        let acceleration = add(
            add(pace.acceleration, cross(pace.turning, arm)),
            cross(pace.spin, cross(pace.spin, arm)),
        );
        let force = scale(acceleration, lump.mass);
        self.force = add(self.force, force);
        let own = add(
            lump.momentum(pace.turning),
            cross(pace.spin, lump.momentum(pace.spin)),
        );
        let moment = cross(sub(lump.place.position, about), force);
        self.moment = add(self.moment, add(moment, own));
    }

    /// An outside force does part of the work.
    fn help(&mut self, force: &Force, about: Vector) {
        self.force = sub(self.force, force.force);
        self.moment = sub(self.moment, cross(sub(force.at, about), force.force));
    }
}

/// Everything about an object that its loads depend on.
struct Frame<'a> {
    object: &'a Object,
    strength: &'a Strength,
    /// What is stuck to each piece: halves of layers and remains of glue.
    stuck: Vec<Vec<Lump>>,
}

/// Highest load in each layer and in each piece under steady forces. The spin is
/// along the object's axes.
pub(crate) fn strains(
    object: &Object,
    strength: &Strength,
    forces: &[Force],
    spin: Vector,
) -> Vec<Strain> {
    let frame = Frame::new(object, strength);
    let balance = object.balance_point();
    let zero = [0.0; 3];
    let (mut total, mut torque) = (zero, zero);
    for force in forces {
        total = add(total, force.force);
        torque = add(torque, cross(sub(force.at, balance), force.force));
    }
    let inertia = object.inertia();
    let twist = cross(spin, times(inertia, spin));
    let pace = Pace {
        balance,
        acceleration: scale(total, 1.0 / object.mass()),
        turning: solve(inertia, sub(torque, twist)),
        spin,
    };
    let loads = Loads {
        frame: &frame,
        forces,
        pace,
    };
    let mut strains: Vec<Strain> = (0..object.layers().len())
        .filter_map(|layer| loads.on_layer(layer))
        .collect();
    for part in 0..object.parts().len() {
        strains.extend(loads.on_part(part));
    }
    strains
}

fn times([xx, yy, zz, xy, xz, yz]: [f64; 6], v: Vector) -> Vector {
    [
        xx * v[0] + xy * v[1] + xz * v[2],
        xy * v[0] + yy * v[1] + yz * v[2],
        xz * v[0] + yz * v[1] + zz * v[2],
    ]
}

/// Directions along which a shape is a bar, with its thinnest width across. A
/// shard is none, because it bends in all directions at once.
pub(crate) fn bar_axes(shape: Shape) -> Vec<(usize, f64)> {
    match shape {
        Shape::Sphere { .. } | Shape::Shard { .. } => Vec::new(),
        Shape::Box { size } => (0..3)
            .map(|axis| (axis, size[(axis + 1) % 3].min(size[(axis + 2) % 3])))
            .filter(|&(axis, thin)| size[axis] >= BAR * thin)
            .collect(),
        Shape::Cylinder { radius, height } | Shape::Tube { radius, height, .. } => {
            let bar = height >= BAR * 2.0 * radius;
            if bar { vec![(2, 2.0 * radius)] } else { vec![] }
        }
    }
}

/// The part of a bar for which bar theory holds. Within a thickness of a free
/// end the load has not yet spread over the section, so that part is left out.
/// An end with glue on it is where a lever is loaded most, so it counts.
pub(crate) fn valid(object: &Object, index: usize, axis: usize, thin: f64) -> [f64; 2] {
    let part = &object.parts()[index];
    let half = 0.5 * length(part.piece.shape(), axis);
    let glued = |side: f64| {
        object
            .layers()
            .iter()
            .filter(|layer| layer.pieces.contains(&index))
            .any(|layer| side * part.place.inward(layer.place.position)[axis] > half)
    };
    let far = |side: f64| if glued(side) { half } else { half - thin };
    [-far(-1.0), far(1.0)]
}

/// What is stuck to each piece: halves of layers and remains of glue.
pub(crate) fn stuck(object: &Object) -> Vec<Vec<Lump>> {
    let mut stuck = vec![Vec::new(); object.parts().len()];
    for layer in object.layers() {
        for (half, part) in layer.halves().into_iter().zip(layer.pieces) {
            stuck[part].push(Lump::new(&half.0, half.1));
        }
    }
    for remains in object.remains() {
        stuck[remains.part].push(Lump::new(&remains.piece, remains.place));
    }
    stuck
}

/// Where glued patches lie on the long sides of a piece, along one of its axes.
pub(crate) fn patches(object: &Object, index: usize, axis: usize) -> Vec<[f64; 2]> {
    let part = &object.parts()[index];
    let mut patches = Vec::new();
    for layer in object.layers() {
        if !layer.pieces.contains(&index) {
            continue;
        }
        let normal = rotate(layer.place.orientation, [0.0, 0.0, 1.0]);
        if unrotate(part.place.orientation, normal)[axis].abs() > 0.5 {
            continue;
        }
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let along = unrotate(
            layer.place.orientation,
            rotate(part.place.orientation, unit),
        );
        let middle = part.place.inward(layer.place.position)[axis];
        let half = extent(layer.piece.shape(), along);
        patches.push([middle - half, middle + half]);
    }
    patches
}

/// Load of a layer of glue. It fails when its equivalent stress after von Mises
/// reaches the tensile strength. Where a metal is bent already, it can bend more.
pub(crate) fn judge_glue(
    strength: &Strength,
    index: usize,
    section: &Section,
    stretch: f64,
    bend: [f64; 2],
    shear: f64,
    twist: f64,
) -> Option<Strain> {
    let limit = strength.layers[index].as_ref().ok()?;
    let kink = strength.kinks[index];
    let (bent, twisted) = (section.bending(bend), section.twisting(twist.abs()));
    let stress = if kink {
        // The same as in the metal on both sides of it.
        ((stretch / section.area).abs() + bent).hypot(3.0_f64.sqrt() * twisted)
    } else {
        let pull = stretch / section.area + bent;
        let shear = shear / section.area + twisted;
        pull.max(0.0).hypot(3.0_f64.sqrt() * shear)
    };
    let spread = limit.spread.unwrap_or(0.0);
    Some(Strain {
        site: Site::Layer(index),
        failure: if kink {
            Failure::Bends
        } else {
            Failure::Breaks
        },
        share: stress / limit.value,
        range: [
            stress / (limit.value + spread),
            stress / (limit.value - spread).max(0.0),
        ],
    })
}

/// Load of a cut through a piece, for each way it can fail.
pub(crate) fn judge_piece(
    strength: &Strength,
    site: Site,
    section: &Section,
    stretch: f64,
    bend: [f64; 2],
    twist: f64,
) -> Vec<Strain> {
    let Site::Cut { part, .. } = site else {
        return Vec::new();
    };
    let Ok(limits) = &strength.pieces[part] else {
        return Vec::new();
    };
    let pull = stretch / section.area;
    let (bent, twisted) = (section.bending(bend), section.twisting(twist.abs()));
    // The strength at the middle of its spread, or at one end of it.
    let limit =
        |value: &UsedValue, sign: f64| (value.value + sign * value.spread.unwrap_or(0.0)).max(0.0);
    let strain = |failure, of: &dyn Fn(f64) -> f64| Strain {
        site,
        failure,
        share: of(0.0),
        range: [of(1.0), of(-1.0)],
    };
    if limits.ductile {
        // It yields on whichever side the load is higher.
        let stress = (pull.abs() + bent).hypot(3.0_f64.sqrt() * twisted);
        return vec![strain(Failure::Bends, &|sign| {
            stress / limit(&limits.tension, sign)
        })];
    }
    let mut strains = vec![strain(Failure::Breaks, &|sign| {
        let straight = pull / limit(&limits.tension, sign) + bent / limit(&limits.bending, sign);
        let shear = twisted / limit(&limits.tension, sign);
        0.5 * straight.max(0.0) + (0.5 * straight.max(0.0)).hypot(shear)
    })];
    if let Some(press) = &limits.compression {
        strains.push(strain(Failure::Crushes, &|sign| {
            (-pull).max(0.0) / limit(press, sign)
        }));
    }
    strains
}

impl<'a> Frame<'a> {
    fn new(object: &'a Object, strength: &'a Strength) -> Self {
        Self {
            object,
            strength,
            stuck: stuck(object),
        }
    }

    /// Pieces that stay with `part` when one layer is cut.
    fn side(&self, part: usize, without: usize) -> Vec<usize> {
        let mut side = vec![part];
        let mut next = 0;
        while next < side.len() {
            for (index, layer) in self.object.layers().iter().enumerate() {
                let [a, b] = layer.pieces;
                let other = match side[next] {
                    here if here == a => b,
                    here if here == b => a,
                    _ => continue,
                };
                if index != without && !side.contains(&other) {
                    side.push(other);
                }
            }
            next += 1;
        }
        side
    }
}

/// Half the width of a shape in a direction given along its own axes.
pub(crate) fn extent(shape: Shape, direction: Vector) -> f64 {
    match shape {
        Shape::Sphere { radius } => radius,
        Shape::Box { size } => (0..3).map(|k| 0.5 * size[k] * direction[k].abs()).sum(),
        Shape::Cylinder { radius, height } | Shape::Tube { radius, height, .. } => {
            radius * direction[0].hypot(direction[1]) + 0.5 * height * direction[2].abs()
        }
        // Its balance point is not in the middle of its width.
        Shape::Shard { .. } => shape
            .reach_along(direction)
            .max(shape.reach_along(scale(direction, -1.0))),
    }
}

struct Loads<'a> {
    frame: &'a Frame<'a>,
    forces: &'a [Force],
    pace: Pace,
}

impl Loads<'_> {
    /// Force and moment on one side of a cut. The side is made of whole pieces
    /// with all that is stuck to them, and some more masses. `mine` picks the
    /// forces on the last ones.
    fn through(
        &self,
        parts: &[usize],
        lumps: &[Lump],
        mine: impl Fn(&Force) -> bool,
        about: Vector,
    ) -> Through {
        let mut through = Through::default();
        for &index in parts {
            let part = &self.frame.object.parts()[index];
            through.carry(&Lump::new(&part.piece, part.place), &self.pace, about);
            for lump in &self.frame.stuck[index] {
                through.carry(lump, &self.pace, about);
            }
        }
        for lump in lumps {
            through.carry(lump, &self.pace, about);
        }
        for force in self.forces {
            if parts.contains(&force.part) || mine(force) {
                through.help(force, about);
            }
        }
        through
    }

    fn on_layer(&self, index: usize) -> Option<Strain> {
        let layer = &self.frame.object.layers()[index];
        let above = self.frame.side(layer.pieces[1], index);
        let load = self.through(&above, &[], |_| false, layer.place.position);
        let [x, y, z] = unrotate(layer.place.orientation, load.force);
        let [a, b, twist] = unrotate(layer.place.orientation, load.moment);
        let section = Section::of(layer.piece.shape(), 2);
        let bend = [a.abs(), b.abs()];
        judge_glue(
            self.frame.strength,
            index,
            &section,
            -z,
            bend,
            x.hypot(y),
            twist,
        )
    }

    /// Highest loads of a piece, one for each way it can fail.
    fn on_part(&self, index: usize) -> Vec<Strain> {
        let shape = self.frame.object.parts()[index].piece.shape();
        let mut highest: Vec<Strain> = Vec::new();
        for (axis, thin) in bar_axes(shape) {
            let section = Section::of(shape, axis);
            for at in self.places(index, axis, thin) {
                let load = self.on_cut(index, axis, at);
                let [a, b, twist] = section.axes().map(|k| load.moment[k]);
                let site = Site::Cut {
                    part: index,
                    axis,
                    at,
                };
                let bend = [a.abs(), b.abs()];
                let stretch = -load.force[axis];
                for strain in judge_piece(self.frame.strength, site, &section, stretch, bend, twist)
                {
                    match highest.iter_mut().find(|k| k.failure == strain.failure) {
                        Some(known) if strain.share > known.share * (1.0 + 1e-9) => *known = strain,
                        Some(_) => {}
                        None => highest.push(strain),
                    }
                }
            }
        }
        highest
    }

    /// Where to look at a bar, starting from its middle: at even distances, at
    /// the forces, and beside glued patches on its long sides. A patch itself is
    /// left out, because the piece glued on makes it stronger there, and so are
    /// free ends; see [`valid`].
    fn places(&self, index: usize, axis: usize, thin: f64) -> Vec<f64> {
        let part = &self.frame.object.parts()[index];
        let [low, high] = valid(self.frame.object, index, axis, thin);
        let patches = patches(self.frame.object, index, axis);
        let even = (0..PLACES).map(|k| low + (high - low) * k as f64 / (PLACES - 1) as f64);
        let forces = self
            .forces
            .iter()
            .filter(|force| force.part == index)
            .map(|force| part.place.inward(force.at)[axis]);
        let mut places: Vec<f64> = even
            .chain(forces)
            .chain(patches.iter().flatten().copied())
            .filter(|&at| at >= low - 1e-9 * thin && at <= high + 1e-9 * thin)
            .filter(|at| {
                let slack = 1e-9 * thin;
                !patches
                    .iter()
                    .any(|[low, high]| *at > low + slack && *at < high - slack)
            })
            .collect();
        places.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        places
    }

    /// Force and moment through a cut across a piece, on its upper side and
    /// along the piece's own axes.
    fn on_cut(&self, index: usize, axis: usize, at: f64) -> Through {
        let part = &self.frame.object.parts()[index];
        let height = |point: Vector| part.place.inward(point)[axis];
        let mut parts = Vec::new();
        for (number, layer) in self.frame.object.layers().iter().enumerate() {
            let [a, b] = layer.pieces;
            if (a == index || b == index) && height(layer.place.position) > at {
                let other = if a == index { b } else { a };
                parts.extend(self.frame.side(other, number));
            }
        }
        let [_, (shape, middle)] = cut(part.piece.shape(), axis, at);
        let mut offset = [0.0; 3];
        offset[axis] = middle;
        let mut lumps = vec![Lump::new(
            &part.piece.reshaped(shape),
            part.place.hold(&Place::ORIGIN.shifted(offset)),
        )];
        lumps.extend(
            self.frame.stuck[index]
                .iter()
                .filter(|lump| height(lump.place.position) > at),
        );
        offset[axis] = at;
        let about = part.place.outward(offset);
        let mine = |force: &Force| force.part == index && height(force.at) > at;
        let load = self.through(&parts, &lumps, mine, about);
        Through {
            force: unrotate(part.place.orientation, load.force),
            moment: unrotate(part.place.orientation, load.moment),
        }
    }
}

pub(crate) fn length(shape: Shape, axis: usize) -> f64 {
    let mut unit = [0.0; 3];
    unit[axis] = 1.0;
    2.0 * extent(shape, unit)
}

/// The part of a shape between two distances from its middle along `axis`.
pub(crate) fn slice(shape: Shape, axis: usize, from: f64, to: f64) -> Shape {
    match shape {
        Shape::Box { mut size } => {
            size[axis] = to - from;
            Shape::Box { size }
        }
        Shape::Cylinder { radius, .. } => Shape::Cylinder {
            radius,
            height: to - from,
        },
        Shape::Tube { radius, wall, .. } => Shape::Tube {
            radius,
            height: to - from,
            wall,
        },
        Shape::Shard {
            radius, wall, arc, ..
        } => Shape::Shard {
            radius,
            height: to - from,
            wall,
            arc,
        },
        ball @ Shape::Sphere { .. } => ball,
    }
}

impl Site {
    /// The nearest place where a break leaves two sound parts: a cut stays a
    /// whole thickness away from both ends of a piece. No part can get shorter
    /// than the thickness of the bar, so an object cannot break without end. For
    /// a wall that is no bar, [`crate::walls`] says how close.
    pub fn sound(self, object: &Object) -> Self {
        let (part, axis, at) = match self {
            Self::Layer(_) => return self,
            Self::Slit { part, angle } => {
                let angle = crate::walls::clear(object, part, angle);
                return Self::Slit { part, angle };
            }
            Self::Cut { part, axis, at } => (part, axis, at),
        };
        let shape = object.parts()[part].piece.shape();
        let thin = bar_axes(shape)
            .into_iter()
            .find(|&(known, _)| known == axis)
            .map_or_else(
                || match shape {
                    Shape::Tube { wall, .. } | Shape::Shard { wall, .. } => {
                        crate::walls::LEAST * wall
                    }
                    _ => 0.0,
                },
                |(_, thin)| thin,
            );
        let far = 0.5 * length(shape, axis) - thin;
        Self::Cut {
            part,
            axis,
            at: at.clamp(-far, far),
        }
    }
}

/// The two shapes left by a cut across `axis`, each with its middle along it.
pub(crate) fn cut(shape: Shape, axis: usize, at: f64) -> [(Shape, f64); 2] {
    let half = 0.5 * length(shape, axis);
    [(-half, at), (at, half)].map(|(from, to)| (slice(shape, axis, from, to), 0.5 * (from + to)))
}

/// A cross-section and what bends it.
pub(crate) struct Section {
    axis: usize,
    pub area: f64,
    /// Along the next two axes; the diameter twice for a round one.
    pub widths: [f64; 2],
    pub round: bool,
    /// Diameter of the round hole as a part of that of the section; 0 without
    /// one.
    pub hole: f64,
    /// For the glue on a shard.
    arc: Option<Arc>,
}

/// A part of a ring as a section. Only glue has such a one, between two pieces
/// that do not let it warp.
#[derive(Clone, Copy)]
struct Arc {
    bends: [f64; 2],
    /// Largest distance from the balance point along the two axes across, and in
    /// any direction.
    far: [f64; 2],
    corner: f64,
}

impl Arc {
    /// Area across the axis of a shard, and what bends it there.
    fn of(shape: Shape) -> Option<(f64, Self)> {
        let Shape::Shard { height, .. } = shape else {
            return None;
        };
        let area = shape.volume() / height;
        let [x, y, _] = shape.inertia_per_mass();
        let along = height * height / 12.0;
        let far = |k: usize| 0.5 * length(shape, k);
        let reach = shape.reach();
        let arc = Self {
            bends: [x, y].map(|square| area * (square - along)),
            far: [far(0), far(1)],
            corner: (reach * reach - 0.25 * height * height).sqrt(),
        };
        Some((area, arc))
    }
}

impl Section {
    pub fn of(shape: Shape, axis: usize) -> Self {
        let (round, widths) = match shape {
            Shape::Box { size } => (false, [size[(axis + 1) % 3], size[(axis + 2) % 3]]),
            Shape::Shard { .. } => (false, [1, 2].map(|k| length(shape, (axis + k) % 3))),
            Shape::Cylinder { radius, .. }
            | Shape::Tube { radius, .. }
            | Shape::Sphere { radius } => (true, [2.0 * radius; 2]),
        };
        let hole = match shape {
            Shape::Tube { radius, wall, .. } => 1.0 - wall / radius,
            _ => 0.0,
        };
        let fill = if round { PI / 4.0 } else { 1.0 };
        let arc = Arc::of(shape);
        Self {
            axis,
            area: match arc {
                Some((area, _)) => area,
                None => fill * widths[0] * widths[1] * (1.0 - hole * hole),
            },
            widths,
            round,
            hole,
            arc: arc.map(|(_, arc)| arc),
        }
    }

    /// Stiffness of the section towards a twist, if it cannot warp.
    pub fn unwarped(&self) -> Option<f64> {
        self.arc.map(|arc| arc.bends[0] + arc.bends[1])
    }

    /// How much of its stiffness a round section keeps with its hole.
    pub fn kept(&self) -> f64 {
        1.0 - self.hole.powi(4)
    }

    /// The two axes across, and the one along the bar.
    pub fn axes(&self) -> [usize; 3] {
        [1, 2, 0].map(|k| (self.axis + k) % 3)
    }

    /// Second moments of area about the two axes across.
    pub fn bends(&self) -> [f64; 2] {
        let [w, h] = self.widths;
        if let Some(arc) = self.arc {
            arc.bends
        } else if self.round {
            [PI * w.powi(4) * self.kept() / 64.0; 2]
        } else {
            [w * h.powi(3) / 12.0, h * w.powi(3) / 12.0]
        }
    }

    /// Highest stress from moments about the two axes across.
    fn bending(&self, [a, b]: [f64; 2]) -> f64 {
        let [w, h] = self.widths;
        if let Some(arc) = self.arc {
            a * arc.far[1] / arc.bends[0] + b * arc.far[0] / arc.bends[1]
        } else if self.round {
            a.hypot(b) * 32.0 / (PI * w.powi(3) * self.kept())
        } else {
            6.0 * a / (w * h * h) + 6.0 * b / (h * w * w)
        }
    }

    /// Moments about the two axes across, and the twist, under which the whole
    /// section yields at a stress of 1, or `None` for the glue on a shard. That is
    /// 1.5 times what makes a rectangle start to yield, and 1.7 times for a round
    /// bar.
    pub fn yielding(&self) -> Option<([f64; 2], f64)> {
        let [w, h] = self.widths;
        let shear = 1.0 / 3.0_f64.sqrt();
        if self.arc.is_some() {
            None
        } else if self.round {
            let solid = w.powi(3) * (1.0 - self.hole.powi(3));
            Some(([solid / 6.0; 2], shear * PI * solid / 12.0))
        } else {
            let (long, short) = (w.max(h), w.min(h));
            let twist = 0.5 * short * short * (long - short / 3.0);
            Some(([0.25 * w * h * h, 0.25 * h * w * w], shear * twist))
        }
    }

    /// Highest shear stress from a twist. For a rectangle this is the usual
    /// approximation, good to 1 %.
    fn twisting(&self, twist: f64) -> f64 {
        let [w, h] = self.widths;
        if let Some(arc) = self.arc {
            twist * arc.corner / (arc.bends[0] + arc.bends[1])
        } else if self.round {
            16.0 * twist / (PI * w.powi(3) * self.kept())
        } else {
            let (long, short) = (w.max(h), w.min(h));
            twist * (3.0 + 1.8 * short / long) / (long * short * short)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::solids::Solids;
    use crate::{Glue, Joint, Library, Side, Spot};

    const ROOM: f64 = 293.15;

    pub fn strength(object: &Object) -> Strength {
        let solids = Solids::default();
        let pieces = || object.parts().iter().map(|part| part.piece.material());
        Strength {
            pieces: pieces().map(|m| solids.limits(m, ROOM)).collect(),
            layers: object
                .layers()
                .iter()
                .map(|layer| solids.layer(layer, ROOM))
                .collect(),
            kinks: object.layers().iter().map(|layer| layer.kink).collect(),
            glue_moduli: vec![Some(3e9); object.layers().len()],
            cracks: pieces().map(|m| solids.cracking(m, ROOM)).collect(),
            glue_cracks: object
                .layers()
                .iter()
                .map(|layer| solids.cracking(layer.piece.material(), ROOM))
                .collect(),
            poissons: vec![Some(0.25); object.parts().len()],
            moduli: pieces()
                .map(|m| Some(m.require("youngs_modulus").unwrap().value))
                .collect(),
        }
    }

    fn piece(shape: Shape, material: &str) -> Piece {
        Piece::new(shape, material, &Library::builtin().unwrap()).unwrap()
    }

    fn highest(strains: &[Strain], failure: Failure) -> Strain {
        *strains
            .iter()
            .filter(|strain| strain.failure == failure)
            .max_by(|a, b| a.share.total_cmp(&b.share))
            .unwrap()
    }

    fn assert_close(got: f64, expected: f64, tolerance: f64) {
        assert!((got / expected - 1.0).abs() < tolerance, "{got} {expected}");
    }

    const BENDING: f64 = 99.0e6;
    const TENSION: f64 = 95.0e6;

    fn force(at: Vector, force: Vector) -> Force {
        Force { part: 0, at, force }
    }

    /// Three-point bending of a rectangular, a round and a hollow bar: `F L / 4`
    /// against the bending strength times `w h² / 6`, `π r³ / 4` or
    /// `π (R⁴ - r⁴) / (4 R)`.
    #[test]
    fn a_bar_on_two_supports_follows_the_textbook() {
        let (span, load) = (0.5, 700.0);
        let moment = load * span / 4.0;
        let plank = Shape::Box {
            size: [0.6, 0.03, 0.02],
        };
        let rod = Shape::Cylinder {
            radius: 0.012,
            height: 0.6,
        };
        let tube = Shape::Tube {
            radius: 0.012,
            height: 0.6,
            wall: 0.002,
        };
        let hollow = PI * (0.012_f64.powi(4) - 0.01_f64.powi(4)) / (4.0 * 0.012);
        for (shape, axis, resistance) in [
            (plank, 0, 0.03 * 0.02_f64.powi(2) / 6.0),
            (rod, 2, PI * 0.012_f64.powi(3) / 4.0),
            (tube, 2, hollow),
        ] {
            let bar = Object::from(piece(shape, "oak_along_grain"));
            let along = |x: f64| {
                let mut at = [0.0; 3];
                at[axis] = x;
                at
            };
            // Down is z for the plank and x for the rod.
            let push = |size: f64| {
                let mut push = [0.0; 3];
                push[2 - axis] = size;
                push
            };
            let forces = [
                force(along(-0.5 * span), push(0.5 * load)),
                force(along(0.5 * span), push(0.5 * load)),
                force(along(0.0), push(-load)),
            ];
            let found = strains(&bar, &strength(&bar), &forces, [0.0; 3]);
            let worst = highest(&found, Failure::Breaks);
            assert_close(worst.share, moment / resistance / BENDING, 1e-9);
            assert_close(
                worst.range[1],
                moment / resistance / (BENDING - 15.8e6),
                1e-9,
            );
            let Site::Cut { at, .. } = worst.site else {
                panic!("{worst:?}")
            };
            assert!(at.abs() < 1e-12);
        }
    }

    /// A free bar pushed at one end bends most a third of the way in, by
    /// `4 / 27 F L`. A spinning one is pulled most in its middle, by
    /// `ρ ω² L² / 8`.
    #[test]
    fn free_bars_follow_their_own_inertia() {
        let (length, load) = (0.9, 50.0);
        let size = [length, 0.02, 0.02];
        let bar = Object::from(piece(Shape::Box { size }, "oak_along_grain"));
        let known = strength(&bar);
        let end = [force([-0.5 * length, 0.0, 0.0], [0.0, 0.0, load])];
        let pushed = highest(&strains(&bar, &known, &end, [0.0; 3]), Failure::Breaks);
        let resistance = 0.02_f64.powi(3) / 6.0;
        // The places along the bar are 2 cm apart, near a flat maximum.
        let expected = 4.0 / 27.0 * load * length / resistance / BENDING;
        assert_close(pushed.share, expected, 2e-3);

        let turned = strains(&bar, &known, &[], [0.0, 0.0, 200.0]);
        let spun = highest(&turned, Failure::Breaks);
        let expected = 720.0 * (200.0 * length).powi(2) / 8.0 / TENSION;
        assert_close(spun.share, expected, 1e-9);

        // Pressed on one end: the load falls evenly towards the other one, and
        // is first looked at one thickness from the end.
        let press = [force([-0.5 * length, 0.0, 0.0], [load, 0.0, 0.0])];
        let pressed = strains(&bar, &known, &press, [0.0; 3]);
        let crushed = highest(&pressed, Failure::Crushes);
        let share = (length - 0.02) / length;
        assert_close(crushed.share, share * load / 4e-4 / 46.6e6, 1e-9);
    }

    /// A bar in two glued halves: at the joint, glue and wood see the same
    /// moment, so the weaker one leads.
    #[test]
    fn a_joint_carries_what_the_whole_bar_would() {
        let library = Library::builtin().unwrap();
        let half = Shape::Box {
            size: [0.25, 0.03, 0.02],
        };
        let mut bar = Object::new("bar", "left", piece(half, "oak_along_grain"));
        let glue = Glue {
            material: "pmma".to_string(),
            thickness: 1e-6,
        };
        let joint = Joint::new(Spot::on(Side::Right), Spot::on(Side::Left), glue);
        bar.glue("right", piece(half, "oak_along_grain"), &joint, &library)
            .unwrap();
        let load = 100.0;
        let forces = [
            force([-0.125, 0.0, 0.0], [0.0, 0.0, 0.5 * load]),
            force([0.125, 0.0, 0.0], [0.0, 0.0, -load]),
            Force {
                part: 1,
                at: [0.375, 0.0, 0.0],
                force: [0.0, 0.0, 0.5 * load],
            },
        ];
        let known = strength(&bar);
        let found = strains(&bar, &known, &forces, [0.0; 3]);
        assert_eq!(found[0].site, Site::Layer(0));
        let bent = load * 0.5 / 4.0 / 2e-6;
        // Beside the bending there is a little shear, half the load over the
        // area at most.
        assert_close(found[0].share, bent / 75e6, 1e-3);
    }

    /// Side view of a T: a post with a bar on top. Beside the post the bar is a
    /// cantilever; under the glue it is not looked at.
    #[test]
    fn a_glued_patch_makes_its_part_of_a_bar_stronger() {
        let library = Library::builtin().unwrap();
        let post = Shape::Box {
            size: [0.04, 0.04, 0.2],
        };
        let bar = Shape::Box {
            size: [0.8, 0.04, 0.02],
        };
        let mut sign = Object::new("sign", "post", piece(post, "oak_along_grain"));
        let glue = Glue {
            material: "pmma".to_string(),
            thickness: 1e-4,
        };
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
        sign.glue("bar", piece(bar, "oak_along_grain"), &joint, &library)
            .unwrap();
        // Held up from below against its weight.
        let weight = sign.mass() * 9.81;
        let forces = [force([0.0, 0.0, -0.1], [0.0, 0.0, weight])];
        let found = strains(&sign, &strength(&sign), &forces, [0.0; 3]);
        let bar = found
            .iter()
            .find(|strain| {
                matches!(strain.site, Site::Cut { part: 1, .. })
                    && strain.failure == Failure::Breaks
            })
            .unwrap();
        let arm: f64 = 0.4 - 0.02;
        let moment = 720.0 * 9.81 * 0.04 * 0.02 * arm * arm / 2.0;
        assert_close(bar.share, moment / (0.04 * 0.0004 / 6.0) / BENDING, 1e-9);
    }

    /// The hole takes away its own share of the area and of what resists bending
    /// and twisting.
    #[test]
    fn a_hollow_section_is_the_difference_of_two_round_ones() {
        let (radius, wall, height) = (0.05, 0.004, 1.0);
        let tube = Shape::Tube {
            radius,
            height,
            wall,
        };
        let tube = Section::of(tube, 2);
        let [whole, core] = [radius, radius - wall]
            .map(|radius| Section::of(Shape::Cylinder { radius, height }, 2));
        assert_close(tube.area, whole.area - core.area, 1e-12);
        assert_close(tube.bends()[0], whole.bends()[0] - core.bends()[0], 1e-12);
        // Highest stress: moment times radius over the second moment of area,
        // which is twice as large for a twist.
        let expected = 3.0 * radius / tube.bends()[1];
        assert_close(tube.bending([0.0, 3.0]), expected, 1e-12);
        assert_close(tube.twisting(3.0), 0.5 * expected, 1e-12);
    }
}
