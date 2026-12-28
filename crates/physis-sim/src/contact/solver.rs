//! Broad phase along x followed by exact primitive overlap tests and a
//! projected Gauss–Seidel solve for normal and tangential impulses.

use super::{Body, Shape, V, add, cross, dot, norm, scale, sub};

#[derive(Clone, Copy)]
struct Overlap {
    /// Unit vector pointing from body B toward A.
    normal: V,
    depth: f64,
}

fn nearest_face(delta: V, half: V) -> Overlap {
    let depths: V = std::array::from_fn(|i| half[i] - delta[i].abs());
    let mut axis = 0;
    for i in 1..3 {
        if depths[i] < depths[axis] {
            axis = i;
        }
    }
    let mut normal = [0.; 3];
    normal[axis] = delta[axis].signum();
    Overlap {
        normal,
        depth: depths[axis],
    }
}

fn radial(delta: V, radius: f64, fallback: V) -> Overlap {
    let distance = norm(delta);
    let normal = if distance > 0. {
        delta.map(|v| v / distance)
    } else {
        fallback
    };
    Overlap {
        normal,
        depth: radius - distance,
    }
}

fn overlap(a: &Body, b: &Body) -> Result<Overlap, String> {
    use Shape::*;
    let delta = sub(a.position, b.position);
    let hit = match (&a.shape, &b.shape) {
        (Sphere { radius: ra }, Sphere { radius: rb }) => radial(delta, ra + rb, [1., 0., 0.]),
        (Cuboid { half_extents: ha }, Cuboid { half_extents: hb }) => {
            nearest_face(delta, add(*ha, *hb))
        }
        (Sphere { radius }, Cuboid { half_extents: h }) => {
            let face = nearest_face(delta, *h);
            if face.depth >= 0. {
                // Centre inside the box. Escape via the nearest face.
                Overlap {
                    depth: radius + face.depth,
                    ..face
                }
            } else {
                let q = std::array::from_fn(|i| delta[i].clamp(-h[i], h[i]));
                radial(sub(delta, q), *radius, face.normal)
            }
        }
        (Sphere { radius }, Mesh(mesh)) => {
            let nearest = mesh
                .closest_point(delta)
                .ok_or("mesh contact query failed")?;
            let n = nearest.normal;
            let fallback = if dot(a.velocity, n) > 0. {
                scale(n, -1.)
            } else {
                n
            };
            radial(sub(delta, nearest.point), *radius, fallback)
        }
        (_, Plane { normal: n, offset }) => {
            let extent = match a.shape {
                Sphere { radius } => radius,
                Cuboid { half_extents } => dot(n.map(f64::abs), half_extents),
                _ => return Err("invalid wall contact".into()),
            };
            Overlap {
                normal: *n,
                depth: (offset - dot(*n, delta)) + extent,
            }
        }
        (Cuboid { .. }, Sphere { .. }) | (Mesh(_), Sphere { .. }) | (Plane { .. }, _) => {
            let opposite = overlap(b, a)?;
            Overlap {
                normal: scale(opposite.normal, -1.),
                depth: opposite.depth,
            }
        }
        _ => return Err("unsupported contact pair".into()),
    };
    if !hit.depth.is_finite() || !norm(hit.normal).is_finite() {
        return Err("non-finite contact geometry".into());
    }
    Ok(hit)
}

// Return the surface velocity relative to the centre and change in surface
// speed per unit tangential impulse. For a sphere this is r²/I = 5/(2m).
fn spin(b: &Body, n: V) -> (V, f64) {
    if let Shape::Sphere { radius } = b.shape {
        (
            cross(b.angular_velocity, scale(n, radius)),
            2.5 * b.inverse_mass(),
        )
    } else {
        ([0.; 3], 0.)
    }
}

fn impulse(b: &mut Body, normal: V, j: V, jt: V) {
    if b.mass == 0. {
        return;
    }
    b.velocity = add(b.velocity, scale(j, b.inverse_mass()));
    if let Shape::Sphere { radius } = b.shape {
        let dw = scale(cross(normal, jt), 2.5 * b.inverse_mass()).map(|x| x / radius);
        b.angular_velocity = add(b.angular_velocity, dw);
    }
}

struct Contact {
    i: usize,
    j: usize,
    normal: V,
    target: f64,
    normal_impulse: f64,
    tangent_impulse: V,
}

impl Contact {
    fn solve(&mut self, a: &mut Body, b: &mut Body) -> Result<bool, String> {
        let n = self.normal;
        let relative = sub(a.velocity, b.velocity);
        let vn = dot(relative, n);
        let inv = a.inverse_mass() + b.inverse_mass();
        let increment = (self.target - vn) / inv;
        if !increment.is_finite() {
            return Err("non-finite normal impulse".into());
        }
        let jn = (self.normal_impulse + increment).max(0.);
        let djn = jn - self.normal_impulse;
        self.normal_impulse = jn;

        let (spin_a, ia) = spin(a, scale(n, -1.));
        let (spin_b, ib) = spin(b, n);
        let v = add(relative, sub(spin_a, spin_b));
        let vt = sub(v, scale(n, dot(v, n)));
        let mut jt = sub(self.tangent_impulse, scale(vt, 1. / (inv + ia + ib)));
        let magnitude = norm(jt);
        let limit = a.friction.sqrt() * b.friction.sqrt() * jn;
        if !magnitude.is_finite() || !limit.is_finite() {
            return Err("non-finite friction impulse".into());
        }
        if magnitude > limit {
            jt = scale(jt, limit / magnitude);
        }
        let djt = sub(jt, self.tangent_impulse);
        self.tangent_impulse = jt;
        let j = add(scale(n, djn), djt);
        impulse(a, scale(n, -1.), j, djt);
        impulse(b, n, scale(j, -1.), scale(djt, -1.));
        Ok(norm(j) * inv > 1e-12)
    }
}

fn bounds_x(body: &Body) -> Result<(f64, f64), String> {
    let x = body.position[0];
    let bounds = match &body.shape {
        Shape::Sphere { radius } => (x - radius, x + radius),
        Shape::Cuboid { half_extents: h } => (x - h[0], x + h[0]),
        Shape::Plane { .. } => return Ok((f64::NEG_INFINITY, f64::INFINITY)),
        Shape::Mesh(mesh) => {
            let (min, max) = mesh.bounds();
            (x + min[0], x + max[0])
        }
    };
    if !bounds.0.is_finite() || !bounds.1.is_finite() {
        return Err("non-finite body bounds".into());
    }
    Ok(bounds)
}

fn candidates(bodies: &[Body], dv: V) -> Result<Vec<Contact>, String> {
    let mut intervals = Vec::with_capacity(bodies.len());
    for (i, body) in bodies.iter().enumerate() {
        body.check()?;
        let (min, max) = bounds_x(body)?;
        intervals.push((min, max, i));
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut contacts = Vec::new();
    for (index, &(_, end, i)) in intervals.iter().enumerate() {
        let a = &bodies[i];
        for &(start, _, j) in &intervals[index + 1..] {
            if start > end {
                break;
            }
            let b = &bodies[j];
            if a.mass == 0. && b.mass == 0. {
                continue;
            }
            let Overlap { normal, depth } = overlap(a, b)?;
            if depth < 0. {
                continue;
            }
            // Suppress spurious bounce caused by a single gravity kick at rest.
            let closing = -dot(sub(a.velocity, b.velocity), normal);
            let target = if closing > 1.5 * dot(dv, normal).abs() {
                a.restitution.min(b.restitution) * closing
            } else {
                0.
            };
            contacts.push(Contact {
                i,
                j,
                normal,
                target,
                normal_impulse: 0.,
                tangent_impulse: [0.; 3],
            });
        }
    }
    Ok(contacts)
}

pub(super) fn initial_contacts(bodies: &mut [Body]) -> Result<usize, String> {
    let contacts = candidates(bodies, [0.; 3])?;
    resolve(bodies, contacts)
}

fn predict(b: &Body, result: &mut Body, gravity: V, h: f64) {
    let dv = if b.mass > 0. {
        scale(gravity, h)
    } else {
        [0.; 3]
    };
    result.position = add(b.position, scale(add(b.velocity, scale(dv, 0.5)), h));
    result.velocity = add(b.velocity, dv);
    result.angular_velocity = b.angular_velocity;
}

/// Locate the first newly closing contact within a bounded trial step.
/// Always keep the upper end of each bracket in contact. Initial overlaps
/// are handled by the constraint solve and do not split time repeatedly.
pub(super) fn advance(
    current: &[Body],
    predicted: &mut [Body],
    gravity: V,
    h: f64,
) -> Result<(f64, usize), String> {
    let predict_all = |out: &mut [Body], t: f64| {
        for (b, next) in current.iter().zip(out) {
            predict(b, next, gravity, t);
        }
    };
    predict_all(predicted, h);
    let dv = scale(gravity, h);
    let mut contacts = candidates(predicted, dv)?;
    let mut elapsed = h;
    for pair in &contacts {
        let (a, b) = (&current[pair.i], &current[pair.j]);
        if overlap(a, b)?.depth >= 0. {
            continue;
        }
        let mut upper = h;
        let mut lower = 0.;
        let (mut x, mut y) = (a.clone(), b.clone());
        for _ in 0..40 {
            let mid = 0.5 * (upper - lower) + lower;
            predict(a, &mut x, gravity, mid);
            predict(b, &mut y, gravity, mid);
            if overlap(&x, &y)?.depth >= 0. {
                upper = mid;
            } else {
                lower = mid;
            }
        }
        // Ignore near-zero splits caused by the last few bits of a
        // projected resting position. The overlap solve still runs.
        if upper > h * 1e-9 {
            elapsed = elapsed.min(upper);
        }
    }
    if elapsed < h {
        predict_all(predicted, elapsed);
        contacts = candidates(predicted, dv)?;
    }
    Ok((elapsed, resolve(predicted, contacts)?))
}

fn resolve(bodies: &mut [Body], mut contacts: Vec<Contact>) -> Result<usize, String> {
    if contacts.is_empty() {
        return Ok(0);
    }
    let sweeps = (contacts.len() * 12).clamp(16, 128);
    for _ in 0..sweeps {
        let mut changed = false;
        for contact in &mut contacts {
            let [a, b] = bodies
                .get_disjoint_mut([contact.i, contact.j])
                .expect("distinct contacts");
            changed |= contact.solve(a, b)?;
        }
        if !changed {
            break;
        }
    }
    // Only positions change here. A bias added to the normal impulse would
    // create kinetic energy when bodies are initially placed in overlap.
    for _ in 0..sweeps {
        let mut changed = false;
        for contact in &contacts {
            let [a, b] = bodies
                .get_disjoint_mut([contact.i, contact.j])
                .expect("distinct contacts");
            let Overlap { normal, depth } = overlap(a, b)?;
            if depth > 0. {
                let (wa, wb) = (a.inverse_mass(), b.inverse_mass());
                let correction = scale(normal, depth);
                a.position = add(a.position, scale(correction, wa / (wa + wb)));
                b.position = sub(b.position, scale(correction, wb / (wa + wb)));
                changed |= depth > 1e-12;
            }
        }
        if !changed {
            break;
        }
    }
    for body in bodies {
        body.check()?;
    }
    Ok(contacts.len())
}
