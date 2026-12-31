//! Objects: pieces held together by glue. An object is a block too, so it can
//! be glued into a larger one.

use physis_materials::MaterialRecord;
use physis_sim::geometry::Mesh;

use crate::overlap::overlap;
use crate::shape::{Flat, Outline};
use crate::vector::{Place, Vector, add, cross, dot, rotate, scale, sub, turn_between, unrotate};
use crate::{BlockError, Library, Piece, Shape, Side, invalid};

/// Sizes that differ by less than this fraction count as equal.
const SLACK: f64 = 1e-9;

/// A layer of glue. It cannot break yet.
#[derive(Clone, Debug, PartialEq)]
pub struct Glue {
    /// Material id. The layer has the mass and carries the heat of this
    /// material.
    pub material: String,
    /// Thickness of the layer in m. It keeps the two sides this far apart.
    pub thickness: f64,
}

/// A place on a flat side of one piece, where something is glued.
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
}

/// Pieces held together so that they move as one.
///
/// Its coordinates are those of its first piece, which start at the balance
/// point of that piece. Its mass, balance point and inertia are the sums over
/// all pieces and layers of glue.
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    name: String,
    parts: Vec<Part>,
    layers: Vec<Layer>,
}

impl From<Piece> for Object {
    /// An object of one piece, both called `piece`.
    fn from(piece: Piece) -> Self {
        Self::new("piece", "piece", piece)
    }
}

impl Object {
    /// Start an object with its first piece.
    #[must_use]
    pub fn new(name: &str, first: &str, piece: Piece) -> Self {
        Self {
            name: name.to_string(),
            parts: vec![Part {
                name: first.to_string(),
                piece,
                place: Place::ORIGIN,
            }],
            layers: Vec::new(),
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
        let (below, base, base_spot) = self.find(&joint.base)?;
        let (above, top, top_spot) = part.find(&joint.part)?;

        // Put the part's side opposite the base, one layer away.
        let normal = base.normal;
        let (sin, cos) = joint.turn.sin_cos();
        let ahead = base.along[0];
        let turned = add(scale(ahead, cos), scale(cross(normal, ahead), sin));
        let facing = scale(normal, -1.0);
        let orientation = turn_between(
            [top.normal, top.along[0], cross(top.normal, top.along[0])],
            [facing, turned, cross(facing, turned)],
        );
        let place = Place {
            position: sub(
                add(base_spot, scale(normal, thickness)),
                rotate(orientation, top_spot),
            ),
            orientation,
        };

        let (shape, middle, sideways, covers_base) = patch(
            &base,
            &Flat {
                middle: sub(place.outward(top.middle), scale(normal, thickness)),
                normal: facing,
                along: top.along.map(|axis| rotate(orientation, axis)),
                outline: top.outline,
            },
            thickness,
        )
        .ok_or_else(|| {
            invalid(format!(
                "{name} must be glued where one of the two sides covers the other completely"
            ))
        })?;
        let layer = Layer {
            pieces: [below, self.parts.len() + above],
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
        };

        let single = part.parts.len() == 1;
        let mut added = Vec::with_capacity(part.parts.len());
        for inner in part.parts {
            let full = if single {
                name.to_string()
            } else {
                format!("{name}/{}", inner.name)
            };
            if self.parts.iter().any(|known| known.name == full) {
                return Err(invalid(format!("{} already has a {full}", self.name)));
            }
            let placed = Part {
                name: full,
                place: place.hold(&inner.place),
                piece: inner.piece,
            };
            for other in &self.parts {
                if overlap(
                    (&other.piece.shape(), &other.place),
                    (&placed.piece.shape(), &placed.place),
                )? {
                    return Err(invalid(format!(
                        "{} and {} would take up the same space",
                        other.name, placed.name
                    )));
                }
            }
            added.push(placed);
        }
        let first = self.parts.len();
        self.layers.push(layer);
        self.layers
            .extend(part.layers.into_iter().map(|inner| Layer {
                pieces: inner.pieces.map(|index| first + index),
                place: place.hold(&inner.place),
                ..inner
            }));
        self.parts.append(&mut added);
        Ok(())
    }

    /// Index of the piece, its side and the spot, in the object's coordinates.
    fn find(&self, spot: &Spot) -> Result<(usize, Flat, Vector), BlockError> {
        if !spot.shift.iter().all(|shift| shift.is_finite()) {
            return Err(invalid("a spot needs a finite shift"));
        }
        let index = match &spot.piece {
            Some(name) => self.index_of(name)?,
            None if self.parts.len() == 1 => 0,
            None => {
                return Err(invalid(format!(
                    "{} has several pieces, so name the one to glue",
                    self.name
                )));
            }
        };
        let part = &self.parts[index];
        let flat = part.piece.shape().flat(spot.side).ok_or_else(|| {
            invalid(format!(
                "{} of {} has no flat side {:?} to glue",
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
        Ok((index, side, part.place.outward(add(flat.middle, shift))))
    }

    fn index_of(&self, name: &str) -> Result<usize, BlockError> {
        self.parts
            .iter()
            .position(|part| part.name == name)
            .ok_or_else(|| invalid(format!("{} has no piece {name}", self.name)))
    }

    /// What the object is called in reports.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Names and pieces, in the order they were added.
    pub fn pieces(&self) -> impl Iterator<Item = (&str, &Piece)> {
        self.parts
            .iter()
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
        let part = self.parts.iter().find(|part| part.name == name)?;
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

    /// Materials of the pieces and of the glue.
    pub(crate) fn materials(&self) -> impl Iterator<Item = &MaterialRecord> {
        self.solids().map(|(piece, _)| piece.material())
    }

    /// Pieces and layers of glue.
    fn solids(&self) -> impl Iterator<Item = (&Piece, &Place)> {
        let parts = self.parts.iter().map(|part| (&part.piece, &part.place));
        let layers = self.layers.iter().map(|layer| (&layer.piece, &layer.place));
        parts.chain(layers)
    }

    pub(crate) fn parts(&self) -> &[Part] {
        &self.parts
    }

    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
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

    /// The piece whose surface is nearest to a point in the object's
    /// coordinates.
    pub(crate) fn nearest(&self, point: Vector) -> &Part {
        let distance = |part: &Part| part.piece.shape().distance(part.place.inward(point));
        let mut nearest = &self.parts[0];
        for part in &self.parts[1..] {
            if distance(part) < distance(nearest) {
                nearest = part;
            }
        }
        nearest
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
    };
    Some((shape, inner.middle, inner.along[0], covers_base))
}

/// Whether one side covers the other, both lying in the same plane.
fn covers(outer: &Flat, inner: &Flat) -> bool {
    // Points that must lie inside, and how far they may be from the edge.
    let (points, margin) = match inner.outline {
        Outline::Disc(radius) => (vec![inner.middle], radius),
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
    points.into_iter().all(|point| {
        let from_middle = sub(point, outer.middle);
        let [x, y] = outer.along.map(|axis| dot(from_middle, axis).abs());
        match outer.outline {
            Outline::Rectangle([a, b]) => {
                x + margin <= a * (1.0 + SLACK) && y + margin <= b * (1.0 + SLACK)
            }
            Outline::Disc(radius) => x.hypot(y) + margin <= radius * (1.0 + SLACK),
        }
    })
}
