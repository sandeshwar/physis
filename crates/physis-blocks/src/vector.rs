//! Three-component vectors and unit quaternions `[w, x, y, z]`.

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
