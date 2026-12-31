//! Whether two placed shapes take up the same space.

use crate::BlockError;
use crate::shape::{Hull, Shape};
use crate::vector::{Place, Vector, cross, dot, norm, scale, sub};

/// Overlaps up to this fraction of the smaller reach are rounding.
const SLACK: f64 = 1e-9;

/// Whether the insides of two shapes overlap. Shapes that only touch do not.
/// A cylinder counts as the 64-sided form that is used for collisions.
pub(crate) fn overlap(a: (&Shape, &Place), b: (&Shape, &Place)) -> Result<bool, BlockError> {
    let slack = SLACK * a.0.reach().min(b.0.reach());
    if norm(sub(a.1.position, b.1.position)) >= a.0.reach() + b.0.reach() - slack {
        return Ok(false);
    }
    Ok(match (a.0.hull()?, b.0.hull()?) {
        (Some(first), Some(second)) => hulls_overlap(&first, a.1, &second, b.1, slack),
        // At least one is a sphere: compare its centre with the other shape.
        (None, _) => b.0.distance(b.1.inward(a.1.position)) < a.0.reach() - slack,
        (_, None) => a.0.distance(a.1.inward(b.1.position)) < b.0.reach() - slack,
    })
}

/// Two convex shapes are apart exactly when their shadows on some face normal,
/// or on a direction perpendicular to an edge of each, are apart.
fn hulls_overlap(a: &Hull, at_a: &Place, b: &Hull, at_b: &Place, slack: f64) -> bool {
    let turned = |list: &[Vector], place: &Place| -> Vec<Vector> {
        let turn = Place {
            position: [0.0; 3],
            ..*place
        };
        list.iter().map(|&vector| turn.outward(vector)).collect()
    };
    let placed = |list: &[Vector], place: &Place| -> Vec<Vector> {
        list.iter().map(|&corner| place.outward(corner)).collect()
    };
    let (corners_a, corners_b) = (placed(&a.corners, at_a), placed(&b.corners, at_b));
    let apart = |axis: Vector| {
        let shadow = |corners: &[Vector]| {
            corners
                .iter()
                .map(|&corner| dot(corner, axis))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
                    (low.min(x), high.max(x))
                })
        };
        let (low_a, high_a) = shadow(&corners_a);
        let (low_b, high_b) = shadow(&corners_b);
        high_a - low_b <= slack || high_b - low_a <= slack
    };
    let (edges_a, edges_b) = (turned(&a.edges, at_a), turned(&b.edges, at_b));
    let crossed = edges_a.iter().flat_map(|&u| {
        edges_b.iter().filter_map(move |&v| {
            let axis = cross(u, v);
            let length = norm(axis);
            (length > 1e-9).then(|| scale(axis, 1.0 / length))
        })
    });
    !turned(&a.normals, at_a)
        .into_iter()
        .chain(turned(&b.normals, at_b))
        .chain(crossed)
        .any(apart)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(position: Vector, orientation: [f64; 4]) -> Place {
        Place {
            position,
            orientation,
        }
    }

    const STRAIGHT: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

    fn check(a: Shape, b: Shape, place: Place, expected: bool) {
        assert_eq!(
            overlap((&a, &Place::ORIGIN), (&b, &place)).unwrap(),
            expected
        );
        assert_eq!(
            overlap((&b, &place), (&a, &Place::ORIGIN)).unwrap(),
            expected
        );
    }

    #[test]
    fn touching_is_not_overlapping() {
        let cube = Shape::Box { size: [1.0; 3] };
        let ball = Shape::Sphere { radius: 0.5 };
        let rod = Shape::Cylinder {
            radius: 0.5,
            height: 1.0,
        };
        for other in [cube, ball, rod] {
            check(cube, other, at([0.0, 0.0, 1.0], STRAIGHT), false);
            check(cube, other, at([0.0, 0.0, 0.999], STRAIGHT), true);
            check(cube, other, at([0.0, 0.0, 0.0], STRAIGHT), true);
        }
        check(ball, ball, at([0.6, 0.6, 0.6], STRAIGHT), false);
        check(ball, ball, at([0.5, 0.5, 0.5], STRAIGHT), true);
    }

    /// Two long rods that cross edge to edge are told apart only by a direction
    /// perpendicular to both edges.
    #[test]
    fn crossed_edges_are_told_apart() {
        let rod = Shape::Box {
            size: [4.0, 0.2, 0.2],
        };
        let eighth = (std::f64::consts::PI / 8.0).sin_cos();
        // Turned about its length by 45 degrees, so that an edge points up.
        let edge_up = [eighth.1, eighth.0, 0.0, 0.0];
        let quarter = std::f64::consts::FRAC_1_SQRT_2;
        let across = at([0.0; 3], [quarter, 0.0, 0.0, quarter]).hold(&at([0.0; 3], edge_up));
        let half_diagonal = 0.1 * 2.0_f64.sqrt();
        for (gap, expected) in [(1e-3, false), (-1e-3, true)] {
            let low = at([0.0; 3], edge_up);
            let high = across.shifted([0.0, 0.0, 2.0 * half_diagonal + gap]);
            assert_eq!(overlap((&rod, &low), (&rod, &high)).unwrap(), expected);
        }
    }
}
