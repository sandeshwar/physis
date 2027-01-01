//! Three-component vectors, unit quaternions `[w, x, y, z]` and placements.

pub(crate) type Vector = [f64; 3];

pub(crate) fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
}

pub(crate) fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}

pub(crate) fn scale(a: Vector, factor: f64) -> Vector {
    a.map(|component| component * factor)
}

pub(crate) fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn norm(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

/// The part of `a` that is perpendicular to the unit vector `normal`.
pub(crate) fn along_surface(a: Vector, normal: Vector) -> Vector {
    sub(a, scale(normal, dot(a, normal)))
}

pub(crate) fn rotate([w, x, y, z]: [f64; 4], point: Vector) -> Vector {
    let axis = [x, y, z];
    let turned = cross(axis, point);
    add(
        point,
        scale(add(scale(turned, w), cross(axis, turned)), 2.0),
    )
}

pub(crate) fn unrotate([w, x, y, z]: [f64; 4], point: Vector) -> Vector {
    rotate([w, -x, -y, -z], point)
}

/// Solve `matrix x = right` for a symmetric matrix with the entries xx, yy, zz,
/// xy, xz and yz.
pub(crate) fn solve([xx, yy, zz, xy, xz, yz]: [f64; 6], right: Vector) -> Vector {
    let rows = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    let across = [
        cross(rows[1], rows[2]),
        cross(rows[2], rows[0]),
        cross(rows[0], rows[1]),
    ];
    let size = dot(rows[0], across[0]);
    std::array::from_fn(|k| (0..3).map(|row| across[row][k] * right[row]).sum::<f64>() / size)
}

/// Where something is and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Place {
    pub position: Vector,
    pub orientation: [f64; 4],
}

impl Place {
    pub const ORIGIN: Self = Self {
        position: [0.0; 3],
        orientation: [1.0, 0.0, 0.0, 0.0],
    };

    /// From the placed thing's own coordinates to those around it.
    pub fn outward(&self, point: Vector) -> Vector {
        add(self.position, rotate(self.orientation, point))
    }

    /// From the coordinates around the placed thing to its own.
    pub fn inward(&self, point: Vector) -> Vector {
        unrotate(self.orientation, sub(point, self.position))
    }

    /// The place of `inner`, which is given in this thing's own coordinates.
    pub fn hold(&self, inner: &Self) -> Self {
        Self {
            position: self.outward(inner.position),
            orientation: multiply(self.orientation, inner.orientation),
        }
    }

    pub fn shifted(&self, by: Vector) -> Self {
        Self {
            position: add(self.position, by),
            ..*self
        }
    }
}

/// The turn `b` followed by the turn `a`.
pub(crate) fn multiply(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (p, q) = ([a[1], a[2], a[3]], [b[1], b[2], b[3]]);
    let [x, y, z] = add(add(scale(q, a[0]), scale(p, b[0])), cross(p, q));
    unit([a[0] * b[0] - dot(p, q), x, y, z])
}

/// The turn around the direction of a vector by its length in rad.
pub(crate) fn turned(by: Vector) -> [f64; 4] {
    let half = 0.5 * norm(by);
    let part = if half > 0.0 { half.sin() / half } else { 1.0 };
    let [x, y, z] = scale(by, 0.5 * part);
    [half.cos(), x, y, z]
}

/// The vector that [`turned`] makes into this turn.
pub(crate) fn turn_of([w, x, y, z]: [f64; 4]) -> Vector {
    let sign = if w < 0.0 { -1.0 } else { 1.0 };
    let axis = [sign * x, sign * y, sign * z];
    let sin = norm(axis);
    let angle = 2.0 * sin.atan2(sign * w);
    scale(axis, if sin > 0.0 { angle / sin } else { 2.0 })
}

fn unit(q: [f64; 4]) -> [f64; 4] {
    let length = q.iter().map(|part| part * part).sum::<f64>().sqrt();
    q.map(|part| part / length)
}

/// The turn that takes one right-handed set of perpendicular unit vectors to
/// another.
pub(crate) fn turn_between(from: [Vector; 3], to: [Vector; 3]) -> [f64; 4] {
    // Rows of the rotation matrix, R = sum of to_k from_k^T.
    let r: [Vector; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| to[k][i] * from[k][j]).sum())
    });
    // Start from the largest part of the quaternion, which is at least 1/2.
    let squares = [
        1.0 + r[0][0] + r[1][1] + r[2][2],
        1.0 + r[0][0] - r[1][1] - r[2][2],
        1.0 - r[0][0] + r[1][1] - r[2][2],
        1.0 - r[0][0] - r[1][1] + r[2][2],
    ];
    let largest = (0..4)
        .max_by(|&a, &b| squares[a].total_cmp(&squares[b]))
        .unwrap_or(0);
    let (a, b, c) = (r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]);
    let (d, e, f) = (r[1][0] + r[0][1], r[0][2] + r[2][0], r[2][1] + r[1][2]);
    unit(match largest {
        0 => [squares[0], a, b, c],
        1 => [a, squares[1], d, e],
        2 => [b, d, squares[2], f],
        _ => [c, e, f, squares[3]],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_takes_one_set_of_axes_to_the_other() {
        let start = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // Every largest quaternion part occurs among these.
        for turn in [
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.9, 0.2, -0.3],
            [0.1, 0.2, -0.9, 0.3],
            [-0.1, 0.2, 0.3, 0.9],
            [0.9, -0.2, 0.3, 0.1],
        ]
        .map(unit)
        {
            let from = start.map(|axis| rotate(unit([0.5, 0.1, -0.7, 0.2]), axis));
            let to = from.map(|axis| rotate(turn, axis));
            let found = turn_between(from, to);
            for (axis, expected) in from.into_iter().zip(to) {
                assert!(norm(sub(rotate(found, axis), expected)) < 1e-14);
            }
        }
    }

    #[test]
    fn a_solved_system_gives_the_right_side_back() {
        let [xx, yy, zz, xy, xz, yz] = [3.0, 2.0, 5.0, 0.4, -0.7, 0.9];
        let x = solve([xx, yy, zz, xy, xz, yz], [1.0, -2.0, 0.5]);
        let back = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]].map(|row| dot(row, x));
        assert!(norm(sub(back, [1.0, -2.0, 0.5])) < 1e-14);
    }

    #[test]
    fn a_turn_vector_comes_back() {
        for by in [
            [0.0; 3],
            [1e-9, 0.0, 0.0],
            [0.3, -0.4, 1.2],
            [0.0, 3.1, 0.0],
        ] {
            assert!(norm(sub(turn_of(turned(by)), by)) < 1e-14);
        }
        // A quarter turn around z takes x to y.
        let quarter = turned([0.0, 0.0, 0.5 * std::f64::consts::PI]);
        assert!(norm(sub(rotate(quarter, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])) < 1e-15);
    }

    #[test]
    fn places_nest() {
        let outer = Place {
            position: [1.0, 2.0, 3.0],
            orientation: unit([0.9, 0.1, 0.2, 0.3]),
        };
        let inner = Place {
            position: [-0.5, 0.1, 0.0],
            orientation: unit([0.1, 0.8, 0.0, 0.3]),
        };
        let point = [0.3, -0.2, 0.7];
        let direct = outer.hold(&inner).outward(point);
        assert!(norm(sub(direct, outer.outward(inner.outward(point)))) < 1e-14);
        assert!(norm(sub(outer.inward(outer.outward(point)), point)) < 1e-14);
    }
}
