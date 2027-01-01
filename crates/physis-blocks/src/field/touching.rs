//! Heat between objects whose flat sides lie on each other.
//!
//! Each outer cell of the smaller side is split into small spots. Where a spot
//! lies on the other side, heat flows through half of each of the two cells and
//! through the thin gap that rough surfaces leave. All objects that touch are
//! then solved together, like the pieces of one object.

use std::collections::BTreeMap;

use super::{Field, Grid, grids};
use crate::vector::{Place, dot, norm, rotate, sub};
use crate::{Object, Shape};

/// Sides closer than this, in m, lie on each other. Moving objects that the solver
/// holds on top of each other are never exactly in place.
const CLOSE: f64 = 1e-5;
/// Largest angle between two such sides, in rad.
const ALIGNED: f64 = 1e-3;

/// Part of a side that touches another object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Patch {
    pub pieces: [usize; 2],
    cells: [usize; 2],
    /// From the middle of each cell to its face, in m.
    depths: [f64; 2],
    area: f64,
}

/// A patch between two objects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bridge {
    pub objects: [usize; 2],
    pub patch: Patch,
    /// Contact conductance in W/(m² K).
    pub conductance: f64,
}

/// Flat sides of a piece, as the axis and whether it is the upper end.
fn flat_sides(shape: Shape) -> &'static [(usize, bool)] {
    match shape {
        Shape::Sphere { .. } => &[],
        Shape::Box { .. } => &[
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ],
        _ => &[(2, false), (2, true)],
    }
}

impl Grid {
    fn end(&self, axis: usize, upper: bool) -> f64 {
        self.edges[axis][if upper { self.count(axis) } else { 0 }]
    }

    /// Whether a point next to a side lies on it.
    fn bears(&self, point: [f64; 3], axis: usize, upper: bool) -> bool {
        let at = self.coordinates(point);
        (at[axis] - self.end(axis, upper)).abs() <= CLOSE
            && (0..3)
                .filter(|&other| other != axis && !self.closed(other))
                .all(|k| (self.end(k, false)..=self.end(k, true)).contains(&at[k]))
    }

    fn side_area(&self, axis: usize, upper: bool) -> f64 {
        let cells = self.cells();
        cells
            .filter(|cell| self.outside(*cell).contains(&(axis, upper)))
            .map(|cell| self.area(cell, axis, upper))
            .sum()
    }
}

/// Where two objects lie on each other. The places are those of their own
/// coordinates.
pub(crate) fn patches(objects: [&Object; 2], places: [&Place; 2]) -> Vec<Patch> {
    let parts = [0, 1].map(|k| {
        let parts = objects[k].parts().iter();
        let held = parts.map(|part| (part.piece.shape(), places[k].hold(&part.place)));
        held.collect::<Vec<_>>()
    });
    let mut cells = [None, None];
    let mut patches = Vec::new();
    for (a, (one, here)) in parts[0].iter().enumerate() {
        for (b, (two, there)) in parts[1].iter().enumerate() {
            let apart = norm(sub(here.position, there.position));
            if apart > one.reach() + two.reach() + CLOSE {
                continue;
            }
            for &side in flat_sides(*one) {
                for &other in flat_sides(*two) {
                    let out = |place: &Place, (axis, upper): (usize, bool)| {
                        let mut normal = [0.0; 3];
                        normal[axis] = if upper { 1.0 } else { -1.0 };
                        rotate(place.orientation, normal)
                    };
                    let against = -dot(out(here, side), out(there, other));
                    if against < 1.0 - 0.5 * ALIGNED * ALIGNED {
                        continue;
                    }
                    for k in 0..2 {
                        cells[k].get_or_insert_with(|| grids(objects[k]));
                    }
                    let [Some(first), Some(second)] = &cells else {
                        continue;
                    };
                    let (first, second) = (&first[a], &second[b]);
                    // The smaller side has the finer cells.
                    if first.side_area(side.0, side.1) <= second.side_area(other.0, other.1) {
                        meet([first, second], [here, there], [side, other], |patch| {
                            patches.push(Patch {
                                pieces: [a, b],
                                ..patch
                            });
                        });
                    } else {
                        meet([second, first], [there, here], [other, side], |patch| {
                            let Patch { cells, depths, .. } = patch;
                            patches.push(Patch {
                                pieces: [a, b],
                                cells: [cells[1], cells[0]],
                                depths: [depths[1], depths[0]],
                                ..patch
                            });
                        });
                    }
                }
            }
        }
    }
    patches
}

/// Find what the spots of the first side lie on.
fn meet(
    grids: [&Grid; 2],
    places: [&Place; 2],
    sides: [(usize, bool); 2],
    mut add: impl FnMut(Patch),
) {
    let [(axis, upper), (far_axis, far_upper)] = sides;
    for cell in grids[0].cells() {
        if !grids[0].outside(cell).contains(&sides[0]) {
            continue;
        }
        let mut found: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
        let (area, spots) = grids[0].spots(cell, axis, upper);
        for spot in spots {
            let there = places[1].inward(places[0].outward(spot));
            if !grids[1].bears(there, far_axis, far_upper) {
                continue;
            }
            let mut below = grids[1].locate(there);
            below[far_axis] = if far_upper {
                grids[1].count(far_axis) - 1
            } else {
                0
            };
            let depth = 0.5 * grids[1].depth(below, far_axis);
            found
                .entry(grids[1].number(below))
                .or_insert((0.0, depth))
                .0 += area;
        }
        for (far, (area, depth)) in found {
            add(Patch {
                pieces: [0; 2],
                cells: [grids[0].number(cell), far],
                depths: [0.5 * grids[0].depth(cell, axis), depth],
                area,
            });
        }
    }
}

/// Move the heat in several objects forward together. `since` is how long they
/// have touched like this, in s.
pub(crate) fn advance(fields: &mut [&mut Field], bridges: &[Bridge], since: f64, seconds: f64) {
    let Some(reference_k) = fields.first().map(|field| field.reference_k) else {
        return;
    };
    let mut whole = Field {
        grids: Vec::new(),
        cells: Vec::new(),
        start: Vec::new(),
        reference_k,
        capacities: Vec::new(),
        conductivities: Vec::new(),
        transfer: None,
        links: Vec::new(),
        exposed: Vec::new(),
        time: since,
        shortest: f64::INFINITY,
        to_air: 0.0,
    };
    let mut firsts = Vec::new();
    for field in fields.iter() {
        let first = whole.cells.len();
        firsts.push(first);
        let above = field.reference_k - reference_k;
        whole.cells.extend(field.cells.iter().map(|t| t + above));
        whole.capacities.extend(&field.capacities);
        whole.exposed.extend(&field.exposed);
        let links = field.links.iter();
        whole
            .links
            .extend(links.map(|&(a, b, flow)| (first + a, first + b, flow)));
        whole.shortest = whole.shortest.min(field.shortest);
    }
    for bridge in bridges {
        let Patch {
            pieces,
            cells,
            depths,
            area,
        } = bridge.patch;
        let inside = [0, 1].map(|k| {
            let field = &fields[bridge.objects[k]];
            depths[k] / field.conductivities[pieces[k]]
        });
        let [a, b] = [0, 1].map(|k| firsts[bridge.objects[k]] + cells[k]);
        let flow = area / (1.0 / bridge.conductance + inside[0] + inside[1]);
        whole.links.push((a, b, flow));
        // The air does not get there.
        for (k, cell) in [a, b].into_iter().enumerate() {
            if let Some(transfer) = fields[bridge.objects[k]].transfer {
                let hidden = area / (1.0 / transfer + inside[k]);
                whole.exposed[cell] = (whole.exposed[cell] - hidden).max(0.0);
            }
        }
    }
    whole.advance(seconds);
    for (field, first) in fields.iter_mut().zip(firsts) {
        let above = field.reference_k - reference_k;
        let count = field.cells.len();
        for (cell, now) in field
            .cells
            .iter_mut()
            .zip(&whole.cells[first..first + count])
        {
            *cell = now - above;
        }
        // Alone again, it starts anew with short steps.
        field.time = 0.0;
    }
    // Only the sum over all objects is ever used.
    fields[0].to_air += whole.to_air;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{Setup, Values};
    use crate::{Library, Piece};

    fn block(shape: Shape) -> Object {
        let library = Library::builtin().unwrap();
        Object::from(Piece::new(shape, "structural_steel", &library).unwrap())
    }

    fn at(position: [f64; 3]) -> Place {
        Place {
            position,
            ..Place::ORIGIN
        }
    }

    const PLATE: Shape = Shape::Box {
        size: [0.5, 0.4, 0.2],
    };
    const ROD: Shape = Shape::Cylinder {
        radius: 0.1,
        height: 0.3,
    };

    fn area(shapes: [Shape; 2], places: [Place; 2]) -> f64 {
        let [one, two] = shapes.map(block);
        let found = patches([&one, &two], places.each_ref());
        found.iter().map(|patch| patch.area).sum()
    }

    #[test]
    fn the_touching_area_is_found_in_any_order_and_place() {
        let full = std::f64::consts::PI * 0.01;
        let lying = |shift: [f64; 3]| [at([0.0; 3]), at(shift)];
        let close = |got: f64, expected: f64| (got / expected - 1.0).abs() < 0.02;
        assert!(close(area([PLATE, ROD], lying([0.1, -0.1, 0.25])), full));
        assert!(close(area([ROD, PLATE], lying([0.1, -0.1, -0.25])), full));
        // Half of it sticks out.
        assert!(close(
            area([PLATE, ROD], lying([0.25, 0.0, 0.25])),
            0.5 * full
        ));
        // A plate on a plate, moved along both sides.
        let moved = area([PLATE, PLATE], lying([0.2, 0.1, 0.2]));
        assert!(close(moved, 0.3 * 0.3), "{moved}");
        // Side by side, above with a gap, tilted, and far away.
        assert!(close(area([PLATE, PLATE], lying([0.5, 0.0, 0.0])), 0.08));
        let tilted = Place {
            orientation: [0.01_f64.cos(), 0.01_f64.sin(), 0.0, 0.0],
            ..at([0.0, 0.0, 0.25])
        };
        for places in [
            lying([0.0, 0.0, 0.2501]),
            [at([0.0; 3]), tilted],
            lying([3.0, 0.0, 0.25]),
        ] {
            assert!(area([PLATE, ROD], places).abs() < f64::MIN_POSITIVE);
        }
    }

    /// Blocks that conduct very well each have one temperature. Only the gap sets
    /// the pace at which the difference fades.
    #[test]
    fn the_gap_sets_the_pace() {
        let objects = [PLATE, ROD].map(block);
        let quick = Values {
            conductivity: 100.0,
            capacity: 1.0,
        };
        let mut fields = [(0, 400.0), (1, 300.0)].map(|(k, start_k): (usize, f64)| {
            Field::new(&Setup {
                object: &objects[k],
                pieces: &[quick],
                layers: &[],
                remains: &[],
                start_k: &[start_k],
                air: None,
            })
        });
        let places = [at([0.0; 3]), at([0.0, 0.0, 0.25])];
        let bridges: Vec<Bridge> = patches(objects.each_ref(), places.each_ref())
            .into_iter()
            .map(|patch| Bridge {
                objects: [0, 1],
                patch,
                conductance: 1.0,
            })
            .collect();
        let area = std::f64::consts::PI * 0.01;
        let rate = area * (1.0 / PLATE.volume() + 1.0 / ROD.volume());
        let [one, two] = &mut fields;
        advance(&mut [one, two], &bridges, 0.0, 0.5 / rate);
        let difference = one.mean() - two.mean();
        let expected = 100.0 * (-0.5_f64).exp();
        assert!((difference - expected).abs() < 0.5, "{difference}");
        // What one loses, the other gains.
        let sum = one.stored() + two.stored();
        assert!(sum.abs() < 1e-9 * one.stored().abs(), "{sum}");
    }

    /// Sides that touch do not lose heat to the air.
    #[test]
    fn the_air_does_not_get_between() {
        let objects = [PLATE, PLATE].map(block);
        let good = Values {
            conductivity: 100.0,
            capacity: 1.0,
        };
        let mut fields = objects.each_ref().map(|object| {
            Field::new(&Setup {
                object,
                pieces: &[good],
                layers: &[],
                remains: &[],
                start_k: &[400.0],
                air: Some((300.0, 1.0)),
            })
        });
        let places = [at([0.0; 3]), at([0.0, 0.0, 0.2])];
        let bridges: Vec<Bridge> = patches(objects.each_ref(), places.each_ref())
            .into_iter()
            .map(|patch| Bridge {
                objects: [0, 1],
                patch,
                conductance: 10.0,
            })
            .collect();
        let surface = 2.0 * (PLATE.surface_area() - 0.2);
        let volume = 2.0 * PLATE.volume();
        let [one, two] = &mut fields;
        let time = 0.3 * volume / surface;
        advance(&mut [one, two], &bridges, 0.0, time);
        let expected = 300.0 + 100.0 * (-0.3_f64).exp();
        assert!((one.mean() - expected).abs() < 0.1, "{}", one.mean());
        let given = one.to_air() + two.to_air();
        let lost = one.stored() + two.stored();
        assert!((given + lost).abs() < 1e-7 * given);
    }
}
