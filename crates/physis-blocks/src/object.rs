//! Objects: pieces held together by glue, and parts that turn on hinges. An
//! object is a block too, so it can be built into a larger one.

use std::f64::consts::{PI, TAU};

use physis_materials::MaterialRecord;
use physis_sim::geometry::Mesh;

use crate::inside::{Section, Site, cut, length, slice};
use crate::overlap::overlap;
use crate::shape::{Flat, Outline};
use crate::vector::{
    Place, Vector, add, cross, dot, multiply, norm, rotate, scale, sub, turn_between, turned,
    unrotate,
};
use crate::{BlockError, Hinge, Library, Piece, Shape, Side, invalid};

/// Sizes that differ by less than this fraction count as equal.
const SLACK: f64 = 1e-9;
/// A ring of glue lies around the axis of a wall if it is off by less than this
/// part of the wall's size.
const ALIGNED: f64 = 1e-6;

/// A layer of glue. It gives way inside when the load reaches the tensile
/// strength of its material; its grip on the pieces counts as stronger.
#[derive(Clone, Debug, PartialEq)]
pub struct Glue {
    /// Material id. The layer has the mass and carries the heat of this
    /// material.
    pub material: String,
    /// Thickness of the layer in m. It keeps the two sides this far apart.
    pub thickness: f64,
}

/// A place on a flat side of one piece, where something is glued or hinged.
#[derive(Clone, Debug, PartialEq)]
pub struct Spot {
    piece: Option<String>,
    side: Side,
    shift: [f64; 2],
}

impl Spot {
    /// The middle of a side of a block that is a single piece.
    #[must_use]
    pub fn on(side: Side) -> Self {
        Self {
            piece: None,
            side,
            shift: [0.0; 2],
        }
    }

    /// The middle of a side of the piece with this name.
    #[must_use]
    pub fn of(piece: &str, side: Side) -> Self {
        Self {
            piece: Some(piece.to_string()),
            side,
            shift: [0.0; 2],
        }
    }

    /// Move the spot over its side, in m along the piece's other two axes in
    /// the order x, y, z. On [`Side::Top`] these are x and y.
    #[must_use]
    pub fn shifted(mut self, by: [f64; 2]) -> Self {
        self.shift = by;
        self
    }
}

/// How a new part is attached to an object.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Where on the object.
    pub base: Spot,
    /// Where on the new part. This side faces the other one.
    pub part: Spot,
    /// Turn of the part in rad, counted around the direction out of the base.
    /// At zero, the first of the two axes that lie in each side point the same
    /// way.
    pub turn: f64,
    /// What holds them together.
    pub glue: Glue,
}

impl Joint {
    /// Glue two spots together without a turn.
    #[must_use]
    pub fn new(base: Spot, part: Spot, glue: Glue) -> Self {
        Self {
            base,
            part,
            turn: 0.0,
            glue,
        }
    }

    /// Turn the part by this angle in rad.
    #[must_use]
    pub fn turned(mut self, angle: f64) -> Self {
        self.turn = angle;
        self
    }
}

/// How a part that turns is attached to an object.
///
/// The two spots face each other across a gap, in which the pin lies.
#[derive(Clone, Debug, PartialEq)]
pub struct Swivel {
    /// Where on the object. The pin is in front of this spot.
    pub base: Spot,
    /// Where on the new part. This side faces the other one.
    pub part: Spot,
    /// Distance between the two sides in m, so that the part can move.
    pub gap: f64,
    /// Turn of the part around the direction out of the base, as in a
    /// [`Joint`], in rad.
    pub turn: f64,
    /// Direction of the pin in the object's coordinates, of any length.
    pub axis: [f64; 3],
    /// Length of the pin in m.
    pub length: f64,
    /// How far the part is turned around the pin at the start, in rad, by the
    /// right-hand rule. At zero the two sides lie along each other.
    pub open: f64,
}

/// A piece at its place in an object.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Part {
    pub name: String,
    pub piece: Piece,
    pub place: Place,
}

/// The glue between two pieces. The layer's z axis is the direction of the
/// joint, from the first piece to the second.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layer {
    pub pieces: [usize; 2],
    /// Whether the glue covers the whole side of the first piece; otherwise it
    /// covers that of the second one.
    pub covers_base: bool,
    pub piece: Piece,
    pub thickness: f64,
    pub place: Place,
    /// Not glue, but a thin slice of a metal bar where it is bent for good. The
    /// pieces are the two parts of the bar.
    pub kink: bool,
}

/// How far a bar bends for good at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Turn {
    /// Across a piece, or a kink that is there already.
    pub site: Site,
    /// Turn of the upper side against the lower one in rad, around an axis given
    /// along those of the piece or of the kink.
    pub by: Vector,
}

/// Length of the slice that stands for a bent place, as a part of the thickness
/// of the bar.
const KINK: f64 = 0.01;

impl Layer {
    /// The two halves of the layer, on its first and on its second piece.
    pub fn halves(&self) -> [(Piece, Place); 2] {
        let [low, high] = cut(self.piece.shape(), 2, 0.0);
        [low, high].map(|(shape, middle)| {
            let offset = Place::ORIGIN.shifted([0.0, 0.0, middle]);
            (self.piece.reshaped(shape), self.place.hold(&offset))
        })
    }
}

/// Glue that is left on a piece after its layer broke. It has mass and holds
/// heat, but nothing touches it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Remains {
    pub part: usize,
    pub piece: Piece,
    pub place: Place,
}

/// A part that turns on a pin. All of it is in the coordinates of the whole.
#[derive(Clone, Debug, PartialEq)]
struct Hung {
    /// It has no hinged parts of its own: those hang in the same list.
    body: Object,
    /// What holds it: 0 for the part with the first piece, and otherwise one
    /// more than the place in the list.
    base: usize,
    pin: Hinge,
}

/// One part of a broken object, in the coordinates of the whole.
#[derive(Clone, Debug)]
pub(crate) struct Fragment {
    pub object: Object,
    /// For each piece, the piece it was in before, and its place in that one's
    /// coordinates.
    pub from: Vec<(usize, Place)>,
}

/// The two sides of a crack along a wall, or the only one of a tube that had no
/// crack yet, each with its place in the wall's own coordinates. The angle is
/// counted around the tube's axis from the x axis.
fn slit(shape: Shape, angle: f64) -> Vec<(Shape, Place)> {
    let (radius, height, wall, arcs) = match shape {
        Shape::Tube {
            radius,
            height,
            wall,
        } => (radius, height, wall, vec![[angle, angle + TAU]]),
        Shape::Shard {
            radius,
            height,
            wall,
            arc,
        } => {
            let half = 0.5 * arc;
            (radius, height, wall, vec![[-half, angle], [angle, half]])
        }
        whole => return vec![(whole, Place::ORIGIN)],
    };
    let axis = [-shape.aside(), 0.0, 0.0];
    let parts = arcs.into_iter().map(|[from, to]| {
        let part = Shape::Shard {
            radius,
            height,
            wall,
            arc: to - from,
        };
        let (sin, cos) = (0.25 * (from + to)).sin_cos();
        let place = Place {
            position: axis,
            orientation: [cos, 0.0, 0.0, sin],
        };
        let offset = Place::ORIGIN.shifted([part.aside(), 0.0, 0.0]);
        (part, place.hold(&offset))
    });
    parts.collect()
}

/// Whether a point in the coordinates of a wall lies past this angle.
fn past(shape: Shape, point: Vector, angle: f64) -> bool {
    point[1].atan2(point[0] + shape.aside()) > angle
}

/// How a layer of glue lies around the axis of a wall, if it covers a whole end
/// of it: the angle of the layer's x axis from that of the wall, and whether both
/// count in the same direction.
fn around(wall: &Part, layer: &Piece, place: &Place) -> Option<(f64, bool)> {
    let (shape, film) = (wall.piece.shape(), layer.shape());
    if !matches!(film, Shape::Tube { .. } | Shape::Shard { .. }) {
        return None;
    }
    let local = wall.place.inward(place.outward([-film.aside(), 0.0, 0.0]));
    let off = (local[0] + shape.aside()).hypot(local[1]);
    if off > ALIGNED * shape.reach() {
        return None;
    }
    let turned = |axis: Vector| {
        let world = rotate(place.orientation, axis);
        unrotate(wall.place.orientation, world)
    };
    let ahead = turned([1.0, 0.0, 0.0]);
    let same = turned([0.0, 0.0, 1.0])[2] > 0.0;
    Some((ahead[1].atan2(ahead[0]), same))
}

/// The part of a layer of glue, or of what is left of it, below each side of a
/// crack along the wall it is on.
fn film(wall: &Part, piece: &Piece, place: &Place, angle: f64) -> Vec<(Piece, Place, bool)> {
    let whole = |upper| vec![(piece.clone(), *place, upper)];
    let Some((ahead, same)) = around(wall, piece, place) else {
        let upper = past(wall.piece.shape(), wall.place.inward(place.position), angle);
        return whole(upper);
    };
    let there = if same { angle - ahead } else { ahead - angle };
    let there = (there + PI).rem_euclid(TAU) - PI;
    let halves = slit(piece.shape(), there);
    let single = halves.len() == 1;
    halves
        .into_iter()
        .enumerate()
        .map(|(k, (shape, inner))| {
            let upper = !single && (k == 1) == same;
            (piece.reshaped(shape), place.hold(&inner), upper)
        })
        .collect()
}

/// Pieces that are glued together, and parts that turn on hinges.
///
/// Its coordinates are those of its first piece, which start at the balance
/// point of that piece. Its mass, balance point and inertia are the sums over
/// all pieces and layers of glue, with hinged parts as they are at the start. The
/// two parts of a broken object keep its coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    name: String,
    parts: Vec<Part>,
    layers: Vec<Layer>,
    remains: Vec<Remains>,
    hung: Vec<Hung>,
}

impl From<Piece> for Object {
    /// An object of one piece, both called `piece`.
    fn from(piece: Piece) -> Self {
        Self {
            name: "piece".to_string(),
            parts: vec![Part {
                name: "piece".to_string(),
                piece,
                place: Place::ORIGIN,
            }],
            layers: Vec::new(),
            remains: Vec::new(),
            hung: Vec::new(),
        }
    }
}

impl Object {
    /// Start an object with its first piece, or with another object. A single
    /// piece gets the name `first`, and the pieces of an object become
    /// `first/…`.
    #[must_use]
    pub fn new(name: &str, first: &str, block: impl Into<Self>) -> Self {
        let mut object = block.into().renamed(first);
        object.name = name.to_string();
        object
    }

    /// The same with the names that it has inside a larger object.
    fn renamed(mut self, name: &str) -> Self {
        let single = self.pieces().count() == 1;
        for part in &mut self.parts {
            part.name = inner_name(name, &part.name, single);
        }
        for hung in &mut self.hung {
            hung.body.name = inner_name(name, &hung.body.name, false);
            for part in &mut hung.body.parts {
                part.name = inner_name(name, &part.name, false);
            }
        }
        self
    }

    /// The same at another place.
    fn moved(mut self, place: &Place) -> Self {
        for part in &mut self.parts {
            part.place = place.hold(&part.place);
        }
        for layer in &mut self.layers {
            layer.place = place.hold(&layer.place);
        }
        for left in &mut self.remains {
            left.place = place.hold(&left.place);
        }
        for hung in &mut self.hung {
            hung.pin.at = place.outward(hung.pin.at);
            hung.pin.axis = rotate(place.orientation, hung.pin.axis);
            let body = std::mem::replace(&mut hung.body, Self::empty());
            hung.body = body.moved(place);
        }
        self
    }

    fn empty() -> Self {
        Self {
            name: String::new(),
            parts: Vec::new(),
            layers: Vec::new(),
            remains: Vec::new(),
            hung: Vec::new(),
        }
    }

    /// Glue a piece or another object on. A single piece gets the name `name`,
    /// and the pieces of an object become `name/…`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`], and leaves the object as it was, for a
    /// name that is taken, a spot that does not exist or is not flat, sides
    /// where neither covers the other, a layer without thickness, or a part
    /// that would take up the same space as another one. Returns
    /// [`BlockError::Material`] for an unknown glue.
    pub fn glue(
        &mut self,
        name: &str,
        part: impl Into<Self>,
        joint: &Joint,
        library: &Library,
    ) -> Result<(), BlockError> {
        let part = part.into();
        let thickness = joint.glue.thickness;
        if !(thickness.is_finite() && thickness > 0.0 && joint.turn.is_finite()) {
            return Err(invalid(format!(
                "a glue layer needs a finite thickness above zero and a finite turn, not {thickness} m and {}",
                joint.turn
            )));
        }
        let base = self.find(&joint.base)?;
        let top = part.find(&joint.part)?;
        let place = facing(&base, &top, thickness, joint.turn);
        let normal = base.side.normal;

        let (shape, middle, sideways, covers_base) = patch(
            &base.side,
            &Flat {
                middle: sub(place.outward(top.side.middle), scale(normal, thickness)),
                normal: scale(normal, -1.0),
                along: top.side.along.map(|axis| rotate(place.orientation, axis)),
                outline: top.side.outline,
            },
            thickness,
        )
        .ok_or_else(|| {
            invalid(format!(
                "{name} must be glued where one of the two sides covers the other completely"
            ))
        })?;
        let holder = self.body(base.body);
        let first = holder.parts.len();
        let layer = Layer {
            pieces: [base.index, top.index],
            covers_base,
            piece: Piece::new(shape, &joint.glue.material, library)?,
            thickness,
            place: Place {
                position: add(middle, scale(normal, 0.5 * thickness)),
                orientation: turn_between(
                    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    [normal, sideways, cross(normal, sideways)],
                ),
            },
            kink: false,
        };
        if top.body != 0 {
            return Err(invalid(format!(
                "{name} must be glued by a piece that is not on a hinge"
            )));
        }
        let mut part = part.renamed(name).moved(&place);
        self.make_room(&part)?;
        self.take_hung(std::mem::take(&mut part.hung), base.body);

        let holder = match base.body {
            0 => self,
            k => &mut self.hung[k - 1].body,
        };
        holder.layers.push(Layer {
            pieces: [layer.pieces[0], first + layer.pieces[1]],
            ..layer
        });
        holder
            .layers
            .extend(part.layers.into_iter().map(|inner| Layer {
                pieces: inner.pieces.map(|index| first + index),
                ..inner
            }));
        holder
            .remains
            .extend(part.remains.into_iter().map(|left| Remains {
                part: first + left.part,
                ..left
            }));
        holder.parts.append(&mut part.parts);
        Ok(())
    }

    /// Let a piece or another object turn on a pin. It gets its name as in
    /// [`Object::glue`]. In a [`Scene`](crate::Scene) it becomes an object of its
    /// own, called `object/name`, that can hit the one that holds it.
    ///
    /// ```
    /// use physis_blocks::*;
    ///
    /// // A flap of 20 cm that hangs over the edge of a plate.
    /// let library = Library::builtin()?;
    /// let plate = |size| Piece::new(Shape::Box { size }, "structural_steel", &library);
    /// let mut object = Object::new("trap", "plate", plate([0.4, 0.2, 0.02])?);
    /// object.hang("flap", plate([0.2, 0.2, 0.01])?, &Swivel {
    ///     base: Spot::of("plate", Side::Right),
    ///     part: Spot::on(Side::Left),
    ///     gap: 0.003,
    ///     turn: 0.0,
    ///     axis: [0.0, 1.0, 0.0],
    ///     length: 0.2,
    ///     open: 0.5,
    /// })?;
    /// assert_eq!(object.pieces().count(), 2);
    /// # Ok::<(), BlockError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`], and leaves the object as it was, for a
    /// name that is taken, a spot that does not exist or is not flat, a gap or
    /// pin without length, and a part that would take up the same space as
    /// another one.
    pub fn hang(
        &mut self,
        name: &str,
        part: impl Into<Self>,
        swivel: &Swivel,
    ) -> Result<(), BlockError> {
        let part = part.into();
        let size = norm(swivel.axis);
        let fine = [swivel.gap, swivel.length, size]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0)
            && swivel.turn.is_finite()
            && swivel.open.is_finite();
        if !fine {
            return Err(invalid(
                "a hinge needs a gap and a length above zero, a direction and finite angles",
            ));
        }
        let base = self.find(&swivel.base)?;
        let top = part.find(&swivel.part)?;
        if top.body != 0 {
            return Err(invalid(format!(
                "{name} must be held by a piece that is not on another hinge of it"
            )));
        }
        let closed = facing(&base, &top, swivel.gap, swivel.turn);
        let pin = Hinge {
            at: add(base.point, scale(base.side.normal, 0.5 * swivel.gap)),
            axis: scale(swivel.axis, 1.0 / size),
            length: swivel.length,
        };
        let (sin, cos) = (0.5 * swivel.open).sin_cos();
        let [x, y, z] = scale(pin.axis, sin);
        let around = Place {
            position: pin.at,
            orientation: [cos, x, y, z],
        };
        let place = around.hold(&Place {
            position: sub(closed.position, pin.at),
            ..closed
        });
        let mut body = part.renamed(name).moved(&place);
        self.make_room(&body)?;
        let inner = std::mem::take(&mut body.hung);
        body.name = name.to_string();
        self.hung.push(Hung {
            body,
            base: base.body,
            pin,
        });
        self.take_hung(inner, self.hung.len());
        Ok(())
    }

    /// Hang the hinged parts of a block that is now part of this one's body.
    fn take_hung(&mut self, inner: Vec<Hung>, body: usize) {
        let before = self.hung.len();
        self.hung.extend(inner.into_iter().map(|hung| Hung {
            base: match hung.base {
                0 => body,
                k => before + k,
            },
            ..hung
        }));
    }

    /// Check that a part fits in: its names are free, and so is its space.
    fn make_room(&self, added: &Self) -> Result<(), BlockError> {
        for new in added.all_parts() {
            if self.all_parts().any(|known| known.name == new.name) {
                return Err(invalid(format!("{} already has a {}", self.name, new.name)));
            }
            for other in self.all_parts() {
                if overlap(
                    (&other.piece.shape(), &other.place),
                    (&new.piece.shape(), &new.place),
                )? {
                    return Err(invalid(format!(
                        "{} and {} would take up the same space",
                        other.name, new.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// The part with the first piece, or a hinged one.
    fn body(&self, number: usize) -> &Self {
        match number {
            0 => self,
            k => &self.hung[k - 1].body,
        }
    }

    /// Pieces of the object and of its hinged parts.
    fn all_parts(&self) -> impl Iterator<Item = &Part> {
        let hung = self.hung.iter().flat_map(|hung| &hung.body.parts);
        self.parts.iter().chain(hung)
    }

    /// Everything that moves on its own, without hinges, and for each hinge its
    /// pin, what hangs on it and what holds it.
    pub(crate) fn taken_apart(mut self) -> (Vec<Self>, Vec<(Hinge, usize, usize)>) {
        let hung = std::mem::take(&mut self.hung);
        let mut bodies = vec![self];
        let mut pins = Vec::new();
        for (k, mut part) in hung.into_iter().enumerate() {
            part.body.name = format!("{}/{}", bodies[0].name, part.body.name);
            bodies.push(part.body);
            pins.push((part.pin, k + 1, part.base));
        }
        (bodies, pins)
    }

    /// Whether parts of it turn on hinges.
    #[must_use]
    pub fn has_hinges(&self) -> bool {
        !self.hung.is_empty()
    }

    /// The parts left when the object breaks there: two, or one that a crack
    /// along a wall leaves in one piece or held together by glue. The first one
    /// has the object's first piece and keeps its name. No mass is lost: a broken
    /// layer leaves half of its glue on each side.
    pub(crate) fn broken(&self, site: Site) -> Vec<Fragment> {
        let mut whole = self.clone();
        let mut from: Vec<(usize, Place)> =
            (0..self.parts.len()).map(|k| (k, Place::ORIGIN)).collect();
        match site {
            Site::Layer(index) => {
                let layer = whole.layers.remove(index);
                let halves = layer.halves().into_iter().zip(layer.pieces);
                whole
                    .remains
                    .extend(halves.map(|((piece, place), part)| Remains { part, piece, place }));
            }
            Site::Cut { part, axis, at } => {
                let old = &self.parts[part];
                let upper = self.parts.len();
                let above = |place: &Place| old.place.inward(place.position)[axis] > at;
                let halves = cut(old.piece.shape(), axis, at);
                for ((shape, middle), end) in halves.into_iter().zip(["a", "b"]) {
                    let mut offset = [0.0; 3];
                    offset[axis] = middle;
                    let half = Part {
                        name: format!("{}-{end}", old.name),
                        piece: old.piece.reshaped(shape),
                        place: old.place.hold(&Place::ORIGIN.shifted(offset)),
                    };
                    let middle = Place::ORIGIN.shifted(offset);
                    if end == "a" {
                        whole.parts[part] = half;
                        from[part] = (part, middle);
                    } else {
                        whole.parts.push(half);
                        from.push((part, middle));
                    }
                }
                for layer in &mut whole.layers {
                    if above(&layer.place) {
                        layer.pieces = layer.pieces.map(|k| if k == part { upper } else { k });
                    }
                }
                for left in &mut whole.remains {
                    if left.part == part && above(&left.place) {
                        left.part = upper;
                    }
                }
            }
            Site::Slit { part, angle } => {
                let old = &self.parts[part];
                let halves = slit(old.piece.shape(), angle);
                let numbers = [part, self.parts.len()];
                let single = halves.len() == 1;
                for (k, (shape, place)) in halves.into_iter().enumerate() {
                    let side = Part {
                        name: if single {
                            old.name.clone()
                        } else {
                            format!("{}-{}", old.name, ["a", "b"][k])
                        },
                        piece: old.piece.reshaped(shape),
                        place: old.place.hold(&place),
                    };
                    if k == 0 {
                        whole.parts[part] = side;
                        from[part] = (part, place);
                    } else {
                        whole.parts.push(side);
                        from.push((part, place));
                    }
                }
                let number = |upper: bool| numbers[usize::from(upper && !single)];
                let layers = std::mem::take(&mut whole.layers).into_iter();
                whole.layers = layers
                    .flat_map(|layer| {
                        if !layer.pieces.contains(&part) {
                            return vec![layer];
                        }
                        film(old, &layer.piece, &layer.place, angle)
                            .into_iter()
                            .map(|(piece, place, upper)| Layer {
                                pieces: layer
                                    .pieces
                                    .map(|k| if k == part { number(upper) } else { k }),
                                piece,
                                place,
                                ..layer
                            })
                            .collect()
                    })
                    .collect();
                let remains = std::mem::take(&mut whole.remains).into_iter();
                whole.remains = remains
                    .flat_map(|left| {
                        if left.part != part {
                            return vec![left];
                        }
                        film(old, &left.piece, &left.place, angle)
                            .into_iter()
                            .map(|(piece, place, upper)| Remains {
                                part: number(upper),
                                piece,
                                place,
                            })
                            .collect()
                    })
                    .collect();
            }
        }
        // Everything that still hangs together with the first piece.
        let mut kept = vec![false; whole.parts.len()];
        kept[0] = true;
        while let Some(layer) = whole
            .layers
            .iter()
            .find(|layer| kept[layer.pieces[0]] != kept[layer.pieces[1]])
        {
            kept[layer.pieces[0]] = true;
            kept[layer.pieces[1]] = true;
        }
        let sides = [true, false].into_iter().filter(|side| kept.contains(side));
        sides
            .map(|side| {
                let mine: Vec<usize> = (0..kept.len()).filter(|&k| kept[k] == side).collect();
                let number = |part: usize| mine.iter().position(|&k| k == part);
                let parts: Vec<Part> = mine.iter().map(|&k| whole.parts[k].clone()).collect();
                let name = if side {
                    self.name.clone()
                } else {
                    format!("{}/{}", self.name, parts[0].name)
                };
                let layers = whole.layers.iter().filter_map(|layer| {
                    Some(Layer {
                        pieces: [number(layer.pieces[0])?, number(layer.pieces[1])?],
                        ..layer.clone()
                    })
                });
                let remains = whole.remains.iter().filter_map(|left| {
                    Some(Remains {
                        part: number(left.part)?,
                        ..left.clone()
                    })
                });
                Fragment {
                    object: Self {
                        name,
                        parts,
                        layers: layers.collect(),
                        remains: remains.collect(),
                        hung: Vec::new(),
                    },
                    from: mine.iter().map(|&k| from[k]).collect(),
                }
            })
            .collect()
    }

    /// The object after some of its bars were bent for good. Its first piece keeps
    /// its place, and so does everything on the same side of each bend. No mass is
    /// lost.
    pub(crate) fn bent(&self, turns: &[Turn]) -> Fragment {
        let mut whole = self.clone();
        let mut from: Vec<(usize, Place)> =
            (0..self.parts.len()).map(|k| (k, Place::ORIGIN)).collect();
        // From the upper end of each bar to the lower one, whose part keeps the
        // number of the piece.
        let mut turns = turns.to_vec();
        let height = |turn: &Turn| match turn.site {
            Site::Cut { at, .. } => at,
            _ => 0.0,
        };
        turns.sort_by(|a, b| height(b).total_cmp(&height(a)));
        let mut left: Vec<usize> = (0..self.parts.len())
            .map(|k| {
                let own = |turn: &&Turn| turn.site.part() == Some(k);
                turns.iter().filter(own).count()
            })
            .collect();
        for turn in turns {
            let (layer, by) = match turn.site {
                Site::Layer(index) => (index, turn.by),
                Site::Cut { part, axis, at } => {
                    // Its middle moved when a higher part was taken off.
                    let at = at - from[part].1.position[axis];
                    whole.part_at(part, axis, at, &mut from);
                    // `bar` becomes `bar-a`, `bar-b` and so on along its length.
                    let name = &self.parts[part].name;
                    let upper = whole.parts.len() - 1;
                    whole.parts[upper].name = format!("{name}-{}", letter(left[part]));
                    left[part] -= 1;
                    whole.parts[part].name = format!("{name}-{}", letter(left[part]));
                    // Along its own axes, the slice is thin along z.
                    let by = [
                        turn.by[(axis + 1) % 3],
                        turn.by[(axis + 2) % 3],
                        turn.by[axis],
                    ];
                    (whole.layers.len() - 1, by)
                }
                Site::Slit { .. } => continue,
            };
            whole.turn(layer, by);
        }
        Fragment {
            object: whole,
            from,
        }
    }

    /// Divide a bar by a thin slice of itself, which holds the two parts together.
    fn part_at(&mut self, part: usize, axis: usize, at: f64, from: &mut Vec<(usize, Place)>) {
        let old = self.parts[part].clone();
        let shape = old.piece.shape();
        let half = 0.5 * length(shape, axis);
        let [w, h] = Section::of(shape, axis).widths;
        let thin = KINK * w.min(h);
        let (low, high) = (at - 0.5 * thin, at + 0.5 * thin);
        let unit = |k: usize| {
            let mut unit = [0.0; 3];
            unit[k % 3] = 1.0;
            unit
        };
        let upper = self.parts.len();
        let origin = from[part];
        let [lower, higher] = [(-half, low), (high, half)].map(|(start, end)| {
            let middle = Place::ORIGIN.shifted(scale(unit(axis), 0.5 * (start + end)));
            let side = Part {
                name: old.name.clone(),
                piece: old.piece.reshaped(slice(shape, axis, start, end)),
                place: old.place.hold(&middle),
            };
            (side, (origin.0, origin.1.hold(&middle)))
        });
        self.parts[part] = lower.0;
        from[part] = lower.1;
        self.parts.push(higher.0);
        from.push(higher.1);

        let above = |place: &Place| old.place.inward(place.position)[axis] > at;
        for layer in &mut self.layers {
            if above(&layer.place) {
                layer.pieces = layer.pieces.map(|k| if k == part { upper } else { k });
            }
        }
        for left in &mut self.remains {
            if left.part == part && above(&left.place) {
                left.part = upper;
            }
        }
        let film = match slice(shape, axis, low, high) {
            // Along its own axes, the slice is thin along z.
            Shape::Box { .. } => Shape::Box { size: [w, h, thin] },
            round => round,
        };
        let flat = Place {
            position: scale(unit(axis), at),
            orientation: turn_between(
                [unit(2), unit(0), unit(1)],
                [unit(axis), unit(axis + 1), unit(axis + 2)],
            ),
        };
        self.layers.push(Layer {
            pieces: [part, upper],
            covers_base: true,
            piece: old.piece.reshaped(film),
            thickness: thin,
            place: old.place.hold(&flat),
            kink: true,
        });
    }

    /// Which pieces are on the upper side of a layer.
    fn above(&self, layer: usize) -> Vec<bool> {
        let mut upper = vec![false; self.parts.len()];
        upper[self.layers[layer].pieces[1]] = true;
        while let Some((_, next)) = self.layers.iter().enumerate().find(|(index, other)| {
            *index != layer && upper[other.pieces[0]] != upper[other.pieces[1]]
        }) {
            for piece in next.pieces {
                upper[piece] = true;
            }
        }
        upper
    }

    /// Turn everything on one side of a layer, around the middle of it. The side
    /// with the first piece stays.
    fn turn(&mut self, layer: usize, by: Vector) {
        let upper = self.above(layer);
        // Seen from the first piece, the lower side turns the other way.
        let moves = !upper[0];
        let middle = self.layers[layer].place;
        let axis = rotate(middle.orientation, by);
        let axis = if moves { axis } else { scale(axis, -1.0) };
        let around = |part: f64| {
            let orientation = turned(scale(axis, part));
            move |place: &Place| Place {
                position: add(
                    middle.position,
                    rotate(orientation, sub(place.position, middle.position)),
                ),
                orientation: multiply(orientation, place.orientation),
            }
        };
        let (whole, half) = (around(1.0), around(0.5));
        for (part, _) in (self.parts.iter_mut().zip(&upper)).filter(|(_, up)| **up == moves) {
            part.place = whole(&part.place);
        }
        for left in self
            .remains
            .iter_mut()
            .filter(|left| upper[left.part] == moves)
        {
            left.place = whole(&left.place);
        }
        for (index, other) in self.layers.iter_mut().enumerate() {
            if index == layer {
                other.place = half(&other.place);
            } else if upper[other.pieces[0]] == moves {
                other.place = whole(&other.place);
            }
        }
    }

    /// How far the shorter side of a bend reaches from it, in m.
    pub(crate) fn lever(&self, site: Site) -> f64 {
        let by = [0.0; 3];
        let object = self.bent(&[Turn { site, by }]).object;
        let layer = match site {
            Site::Layer(index) => index,
            _ => object.layers.len() - 1,
        };
        let middle = object.layers[layer].place.position;
        let mut reach = [0.0_f64; 2];
        for (part, upper) in object.parts.iter().zip(object.above(layer)) {
            let far = norm(sub(part.place.position, middle)) + part.piece.shape().reach();
            let side = &mut reach[usize::from(upper)];
            *side = side.max(far);
        }
        reach[0].min(reach[1])
    }

    /// Where a spot is, in the object's own coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] if there is no such piece, or if that side is
    /// not flat.
    pub fn spot(&self, spot: &Spot) -> Result<[f64; 3], BlockError> {
        self.find(spot).map(|found| found.point)
    }

    /// The piece, its side and the spot, in the object's coordinates.
    fn find(&self, spot: &Spot) -> Result<Found, BlockError> {
        if !spot.shift.iter().all(|shift| shift.is_finite()) {
            return Err(invalid("a spot needs a finite shift"));
        }
        let (body, index) = match &spot.piece {
            Some(name) => (0..=self.hung.len())
                .find_map(|body| {
                    let mut parts = self.body(body).parts.iter();
                    Some((body, parts.position(|part| part.name == *name)?))
                })
                .ok_or_else(|| invalid(format!("{} has no piece {name}", self.name)))?,
            None if self.pieces().count() == 1 => (0, 0),
            None => {
                return Err(invalid(format!(
                    "{} has several pieces, so name one of them",
                    self.name
                )));
            }
        };
        let part = &self.body(body).parts[index];
        let flat = part.piece.shape().flat(spot.side).ok_or_else(|| {
            invalid(format!(
                "{} of {} has no flat side {:?}",
                part.name, self.name, spot.side
            ))
        })?;
        let shift = add(
            scale(flat.along[0], spot.shift[0]),
            scale(flat.along[1], spot.shift[1]),
        );
        let turn = |vector| rotate(part.place.orientation, vector);
        let side = Flat {
            middle: part.place.outward(flat.middle),
            normal: turn(flat.normal),
            along: flat.along.map(turn),
            outline: flat.outline,
        };
        Ok(Found {
            body,
            index,
            side,
            point: part.place.outward(add(flat.middle, shift)),
        })
    }

    /// What the object is called in reports.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Names and pieces, in the order they were added, and then those of hinged
    /// parts.
    pub fn pieces(&self) -> impl Iterator<Item = (&str, &Piece)> {
        self.all_parts()
            .map(|part| (part.name.as_str(), &part.piece))
    }

    /// The piece with this name.
    #[must_use]
    pub fn piece(&self, name: &str) -> Option<&Piece> {
        self.pieces()
            .find(|(known, _)| *known == name)
            .map(|(_, piece)| piece)
    }

    /// Where the balance point of a piece is, and how the piece is turned, as a
    /// unit quaternion `[w, x, y, z]`, in the object's coordinates.
    #[must_use]
    pub fn place_of(&self, name: &str) -> Option<([f64; 3], [f64; 4])> {
        let part = self.all_parts().find(|part| part.name == name)?;
        Some((part.place.position, part.place.orientation))
    }

    /// Mass in kg, glue included.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.solids().map(|(piece, _)| piece.mass()).sum()
    }

    /// Balance point in the object's coordinates, in m.
    #[must_use]
    pub fn balance_point(&self) -> [f64; 3] {
        let moment = self.solids().fold([0.0; 3], |sum, (piece, place)| {
            add(sum, scale(place.position, piece.mass()))
        });
        scale(moment, 1.0 / self.mass())
    }

    /// Inertia about the balance point along the object's axes, in kg m². The
    /// entries are xx, yy, zz, xy, xz and yz of the symmetric matrix.
    #[must_use]
    pub fn inertia(&self) -> [f64; 6] {
        let balance = self.balance_point();
        let mut sum = [0.0; 6];
        for (piece, place) in self.solids() {
            let own = piece.inertia();
            let arm = sub(place.position, balance);
            let square = dot(arm, arm);
            for (entry, (i, j)) in
                sum.iter_mut()
                    .zip([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)])
            {
                let axis = |k: usize| {
                    let mut unit = [0.0; 3];
                    unit[k] = 1.0;
                    unrotate(place.orientation, unit)
                };
                let (row, column) = (axis(i), axis(j));
                let turned: f64 = (0..3).map(|k| row[k] * own[k] * column[k]).sum();
                let across = if i == j { square } else { 0.0 };
                *entry += turned + piece.mass() * (across - arm[i] * arm[j]);
            }
        }
        sum
    }

    /// How high the lowest point is above the balance point, in m along the
    /// world's z axis, when the object is turned like this. It is negative.
    #[must_use]
    pub fn lowest(&self, orientation: [f64; 4]) -> f64 {
        let balance = self.balance_point();
        let up = unrotate(orientation, [0.0, 0.0, 1.0]);
        self.all_parts()
            .map(|part| {
                let middle = dot(up, sub(part.place.position, balance));
                let shape = part.piece.shape();
                middle - shape.reach_along(unrotate(part.place.orientation, up))
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Materials of the pieces and of the glue.
    pub(crate) fn materials(&self) -> impl Iterator<Item = &MaterialRecord> {
        self.solids().map(|(piece, _)| piece.material())
    }

    /// Pieces, layers of glue and remains of broken ones.
    fn solids(&self) -> impl Iterator<Item = (&Piece, &Place)> {
        (0..=self.hung.len()).flat_map(|number| {
            let body = self.body(number);
            let parts = body.parts.iter().map(|part| (&part.piece, &part.place));
            let layers = body.layers.iter().map(|layer| (&layer.piece, &layer.place));
            let remains = body.remains.iter().map(|left| (&left.piece, &left.place));
            parts.chain(layers).chain(remains)
        })
    }

    pub(crate) fn parts(&self) -> &[Part] {
        &self.parts
    }

    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub(crate) fn remains(&self) -> &[Remains] {
        &self.remains
    }

    /// Closed surface used for collisions, around the balance point, or `None`
    /// for a ball. Glue keeps the pieces apart, so their surfaces never touch.
    pub(crate) fn collision_mesh(&self) -> Result<Option<Mesh>, BlockError> {
        let back = scale(self.balance_point(), -1.0);
        let (mut vertices, mut faces) = (Vec::new(), Vec::new());
        for part in &self.parts {
            // Only a flat side can be glued, so a ball is always alone.
            let Some(mesh) = part.piece.shape().collision_mesh()? else {
                return Ok(None);
            };
            let first = vertices.len();
            let place = part.place.shifted(back);
            vertices.extend(mesh.vertices().iter().map(|&vertex| place.outward(vertex)));
            faces.extend(
                mesh.triangles()
                    .iter()
                    .map(|face| face.map(|index| first + index)),
            );
        }
        Mesh::new(vertices, faces)
            .map(Some)
            .map_err(BlockError::Solver)
    }

    /// Number of the piece whose surface is nearest to a point in the object's
    /// coordinates.
    pub(crate) fn nearest(&self, point: Vector) -> usize {
        let distance = |part: &Part| part.piece.shape().distance(part.place.inward(point));
        let mut nearest = 0;
        for index in 1..self.parts.len() {
            if distance(&self.parts[index]) < distance(&self.parts[nearest]) {
                nearest = index;
            }
        }
        nearest
    }
}

/// A spot that was found on an object.
struct Found {
    /// Which part of it, as in [`Hung::base`], and the number of the piece there.
    body: usize,
    index: usize,
    side: Flat,
    point: Vector,
}

/// Place of a part whose spot faces that of a base across a gap.
fn facing(base: &Found, top: &Found, gap: f64, turn: f64) -> Place {
    let normal = base.side.normal;
    let (sin, cos) = turn.sin_cos();
    let ahead = base.side.along[0];
    let turned = add(scale(ahead, cos), scale(cross(normal, ahead), sin));
    let back = scale(normal, -1.0);
    let (out, along) = (top.side.normal, top.side.along[0]);
    let orientation = turn_between(
        [out, along, cross(out, along)],
        [back, turned, cross(back, turned)],
    );
    Place {
        position: sub(
            add(base.point, scale(normal, gap)),
            rotate(orientation, top.point),
        ),
        orientation,
    }
}

/// A short name for a number: a to z, then 26 and so on.
fn letter(number: usize) -> String {
    match u8::try_from(number) {
        Ok(small) if small < 26 => char::from(b'a' + small).to_string(),
        _ => number.to_string(),
    }
}

/// Name of a piece once its block is part of a larger one.
fn inner_name(block: &str, piece: &str, single: bool) -> String {
    if single {
        block.to_string()
    } else {
        format!("{block}/{piece}")
    }
}

/// Shape of the glue between two facing sides, its middle, one direction along
/// it, and whether it is the shape of the base: it is that of the side that the
/// other one covers completely.
fn patch(base: &Flat, top: &Flat, thickness: f64) -> Option<(Shape, Vector, Vector, bool)> {
    let (inner, covers_base) = if covers(base, top) {
        (top, false)
    } else if covers(top, base) {
        (base, true)
    } else {
        return None;
    };
    let shape = match inner.outline {
        Outline::Rectangle([a, b]) => Shape::Box {
            size: [2.0 * a, 2.0 * b, thickness],
        },
        Outline::Disc(radius) => Shape::Cylinder {
            radius,
            height: thickness,
        },
        Outline::Ring { outer, inner } => Shape::Tube {
            radius: outer,
            height: thickness,
            wall: outer - inner,
        },
    };
    Some((shape, inner.middle, inner.along[0], covers_base))
}

/// Whether one side covers the other, both lying in the same plane.
fn covers(outer: &Flat, inner: &Flat) -> bool {
    // Points that must lie inside, and how far they may be from the edge.
    let (points, margin) = match inner.outline {
        Outline::Disc(radius) | Outline::Ring { outer: radius, .. } => (vec![inner.middle], radius),
        Outline::Rectangle([a, b]) => {
            let corner = |x: f64, y: f64| {
                let along = add(scale(inner.along[0], x * a), scale(inner.along[1], y * b));
                add(inner.middle, along)
            };
            let corners = vec![
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
            ];
            (corners, 0.0)
        }
    };
    let inside = points.into_iter().all(|point| {
        let from_middle = sub(point, outer.middle);
        let [x, y] = outer.along.map(|axis| dot(from_middle, axis).abs());
        match outer.outline {
            Outline::Rectangle([a, b]) => {
                x + margin <= a * (1.0 + SLACK) && y + margin <= b * (1.0 + SLACK)
            }
            Outline::Disc(radius) | Outline::Ring { outer: radius, .. } => {
                x.hypot(y) + margin <= radius * (1.0 + SLACK)
            }
        }
    });
    match outer.outline {
        Outline::Ring { inner: hole, .. } => inside && beside(outer.middle, hole, inner),
        _ => inside,
    }
}

/// Whether a side leaves out a round hole in its plane: it lies next to the
/// hole, or the hole lies within its own.
fn beside(middle: Vector, hole: f64, side: &Flat) -> bool {
    let from_middle = sub(middle, side.middle);
    let [x, y] = side.along.map(|axis| dot(from_middle, axis).abs());
    let away = x.hypot(y);
    let (gap, room) = match side.outline {
        Outline::Rectangle([a, b]) => ((x - a).max(0.0).hypot((y - b).max(0.0)), 0.0),
        Outline::Disc(radius) => (away - radius, 0.0),
        Outline::Ring { outer, inner } => (away - outer, inner - away),
    };
    gap.max(room) >= hole * (1.0 - SLACK)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Library;
    use crate::field::{Field, Setup, values};

    fn bar(size: Vector) -> Object {
        let library = Library::builtin().unwrap();
        Object::from(Piece::new(Shape::Box { size }, "structural_steel", &library).unwrap())
    }

    fn turn(axis: usize, at: f64, by: Vector) -> Turn {
        let site = Site::Cut { part: 0, axis, at };
        Turn { site, by }
    }

    /// Where a point of the straight bar is in the bent one.
    fn moved(bent: &Fragment, point: Vector) -> Vector {
        let parts = bent.object.parts().iter().zip(&bent.from);
        let (part, (_, from)) = parts
            .min_by(|(a, (_, x)), (b, (_, y))| {
                let gap = |part: &Part, from: &Place| {
                    part.piece.shape().distance(from.inward(point)).max(0.0)
                };
                gap(a, x).total_cmp(&gap(b, y))
            })
            .unwrap();
        part.place.outward(from.inward(point))
    }

    /// The same bar along each axis, bent around each axis across it.
    #[test]
    fn a_bend_turns_one_side_around_the_given_axis() {
        for axis in 0..3 {
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut size = [0.02; 3];
            size[axis] = 0.6;
            for around in [next, last] {
                let mut by = [0.0; 3];
                by[around] = 0.5;
                let whole = bar(size);
                let bent = whole.bent(&[turn(axis, 0.1, by)]);
                assert!((bent.object.mass() / whole.mass() - 1.0).abs() < 1e-14);

                let (mut upper, mut lower, mut middle) = ([0.0; 3], [0.0; 3], [0.0; 3]);
                (upper[axis], lower[axis], middle[axis]) = (0.3, -0.3, 0.1);
                // The first piece of an object never moves in its coordinates.
                assert!(norm(sub(moved(&bent, lower), lower)) < 1e-15);
                let arm = rotate(turned(by), sub(upper, middle));
                let expected = add(middle, arm);
                assert!(norm(sub(moved(&bent, upper), expected)) < 1e-15);
            }
        }
    }

    #[test]
    fn many_bends_keep_their_places_and_names() {
        let whole = bar([0.6, 0.02, 0.01]);
        let bends = [(0.1, 0.3), (-0.2, 0.4), (0.25, -0.2)];
        let turns = bends.map(|(at, by)| turn(0, at, [0.0, by, 0.0]));
        let bent = whole.bent(&turns);
        let names: Vec<&str> = bent.object.pieces().map(|(name, _)| name).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        let letters = ["a", "b", "c", "d"].map(|k| format!("{}-{k}", whole.parts[0].name));
        assert_eq!(sorted, letters);
        // From one end to the other, each bend adds its turn.
        let mut point = [-0.3, 0.0, 0.0];
        let (mut from, mut angle) = (-0.3, 0.0);
        for (at, by) in [(-0.2, 0.4), (0.1, 0.3), (0.25, -0.2), (0.3, 0.0)] {
            let step = rotate(turned([0.0, angle, 0.0]), [at - from, 0.0, 0.0]);
            point = add(point, step);
            (from, angle) = (at, angle + by);
        }
        assert!(norm(sub(moved(&bent, [0.3, 0.0, 0.0]), point)) < 1e-14);

        // Bending it back at the same places makes it straight again.
        let back: Vec<Turn> = (0..3)
            .map(|layer| {
                let at = whole.bent(&turns).object.layers[layer].place;
                let place = moves_back(&bent, at, &bends);
                Turn {
                    site: Site::Layer(layer),
                    by: [-place, 0.0, 0.0],
                }
            })
            .collect();
        let straight = bent.object.bent(&back).object;
        for (part, (_, from)) in straight.parts().iter().zip(&bent.from) {
            assert!(norm(sub(part.place.position, from.position)) < 1e-14);
        }
    }

    /// How far the bend with this slice was turned.
    fn moves_back(bent: &Fragment, slice: Place, bends: &[(f64, f64)]) -> f64 {
        let near = |at: f64| norm(sub(moved(bent, [at, 0.0, 0.0]), slice.position));
        let found = bends.iter().min_by(|a, b| near(a.0).total_cmp(&near(b.0)));
        found.unwrap().1
    }

    /// Two halves of a bar at different temperatures exchange as much heat through
    /// the bend as through solid steel.
    #[test]
    fn heat_crosses_a_bend_as_if_it_were_solid() {
        let whole = bar([0.4, 0.02, 0.02]);
        let object = whole.bent(&[turn(0, 0.0, [0.0, 1.0, 0.0])]).object;
        let pieces = object.parts().iter().map(|part| &part.piece);
        let pieces: Vec<_> = pieces.map(|piece| values(piece, 300.0).unwrap()).collect();
        let mut field = Field::new(&Setup {
            object: &object,
            pieces: &pieces,
            layers: &pieces[..1],
            remains: &[],
            start_k: &[400.0, 300.0],
            air: None,
        });
        let seconds = 60.0;
        field.advance(seconds);
        // Each half still seems endless, so the heat grows with the square root of
        // time.
        let steel = pieces[0];
        let passed = (steel.conductivity * steel.capacity * seconds / std::f64::consts::PI).sqrt();
        let volume = 0.2 * 0.02 * 0.02;
        let expected = 100.0 * passed * 0.02 * 0.02 / (steel.capacity * volume);
        let warmer = field.mean_of(1) - 300.0;
        assert!(
            (warmer / expected - 1.0).abs() < 0.03,
            "{warmer} {expected}"
        );
    }
}
