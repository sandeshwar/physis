//! Constant body-frame inertia and free rotation of a rigid mesh.
use super::{Body, V, add, cross, dot, norm, rotate, scale, sub, unrotate};
use crate::geometry::Mesh;
use std::sync::Arc;

impl Body {
    /// Construct a freely rotating mesh from a homogeneous solid of a
    /// given total mass in kilograms. Integrates the centroid and full
    /// inertia tensor over the enclosed volume. Coordinates are in metres.
    ///
    /// The input must be one closed, consistently wound, non-self-intersecting
    /// surface. Concavity and either winding direction are supported.
    /// As with [Mesh::validate_solid], self-intersection is not checked.
    /// Open surfaces and multiple shells require explicit mass properties
    /// via [Body::moving_mesh].
    ///
    /// The centroid becomes the body's position. Local vertices shift by
    /// the opposite offset, preserving the original world-space geometry.
    /// Set `position` after construction to place the centroid elsewhere.
    ///
    /// ```
    /// use physis_sim::{contact::Body, geometry::Mesh};
    /// let mesh = Mesh::from_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n\
    ///                            f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4")?;
    /// let body = Body::uniform_mesh(mesh, 2.)?;
    /// assert_eq!(body.position, [0.25; 3]);
    /// assert!(body.mesh_rotation_enabled());
    /// # Ok::<(), String>(())
    /// ```
    pub fn uniform_mesh(mesh: Mesh, mass: f64) -> Result<Self, String> {
        if !mass.is_finite() || mass <= 0. || !(8. / mass).is_finite() {
            return Err("uniform mesh requires a positive finite mass".into());
        }
        if mesh.shell_count()? != 1 {
            return Err("automatic inertia requires a single closed shell".into());
        }
        // Centre and nondimensionalize before integrating, to avoid
        // subtracting large moments about a distant file origin.
        let (lo, hi) = mesh.bounds();
        let extent = sub(hi, lo);
        let origin = add(lo, scale(extent, 0.5));
        let length = extent.into_iter().fold(0., f64::max);
        let mut total = [0.; 10];
        let mut correction = [0.; 10];
        const ENTRIES: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        for face in mesh.triangles() {
            // Signed tetrahedron with vertices 0,a,b,c. Its mean is
            // s/4, s=a+b+c. Its second raw moment is
            // (s sᵀ + a aᵀ + b bᵀ + c cᵀ) / 20.
            let [a, b, c] = face.map(|i| scale(sub(mesh.vertices()[i], origin), 1. / length));
            let volume6 = dot(a, cross(b, c));
            let s = add(a, add(b, c));
            let second =
                ENTRIES.map(|(i, j)| s[i] * s[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j]);
            let terms = std::iter::once(1.).chain(s).chain(second);
            for (k, term) in terms.enumerate() {
                // Compensated sums keep tiny triangles in the integral.
                let y = volume6 * term - correction[k];
                let t = total[k] + y;
                correction[k] = (t - total[k]) - y;
                total[k] = t;
            }
        }
        let volume6 = total[0];
        if !volume6.is_normal() {
            return Err("mesh volume is unresolved".into());
        }
        let mean = std::array::from_fn(|i| total[1 + i] / (4. * volume6));
        let centre = add(origin, scale(mean, length));
        let [x, y, z, xy, xz, yz] = std::array::from_fn(|k| {
            let (i, j) = ENTRIES[k];
            let covariance = total[4 + k] / (20. * volume6) - mean[i] * mean[j];
            covariance * length * length * mass
        });
        let tensor = InertiaTensor::new([y + z, x + z, x + y, -xy, -xz, -yz])?;
        let local = if centre == [0.; 3] {
            mesh
        } else {
            mesh.transformed(
                [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                scale(centre, -1.),
            )?
        };
        let mut body = Body::moving_mesh(local, mass);
        body.position = centre;
        body.mesh_inertia_tensor = Some(tensor);
        body.check()?;
        Ok(body)
    }
}

// Store just the upper triangle. Contact levers cache this in world space
// for the duration of a velocity solve.
#[derive(Debug, Clone, Copy)]
pub(super) struct Symmetric([f64; 6]);

impl Symmetric {
    pub(super) fn apply(self, [x, y, z]: V) -> V {
        let [a, b, c, d, e, f] = self.0;
        [
            a * x + d * y + e * z,
            d * x + b * y + f * z,
            e * x + f * y + c * z,
        ]
    }

    fn adjugate(self) -> Self {
        let [a, b, c, d, e, f] = self.0;
        Self([
            b * c - f * f,
            a * c - e * e,
            a * b - d * d,
            e * f - c * d,
            d * f - b * e,
            d * e - a * f,
        ])
    }

    fn determinant(self) -> f64 {
        let [a, _, _, d, e, _] = self.0;
        let [x, _, _, y, z, _] = self.adjugate().0;
        a * x + d * y + e * z
    }

    fn norm_bound(self) -> f64 {
        let [a, b, c, d, e, f] = self.0.map(f64::abs);
        (a + d + e).max(b + d + f).max(c + e + f)
    }
}

#[derive(Debug)]
struct Properties {
    inertia: Symmetric,
    inverse: Symmetric,
    bound: f64,
    euler: [V; 6],
}

/// Symmetric inertia in mesh coordinates about the centre of mass.
/// Construct once and reuse across identical bodies. The validated inverse
/// is shared between solver snapshots.
#[derive(Clone, Debug)]
pub struct InertiaTensor(Arc<Properties>);

impl InertiaTensor {
    /// Supply the six matrix entries [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] in kg m².
    /// The last three are signed off-diagonal entries of the matrix.
    /// Requires a numerically invertible positive definite tensor whose
    /// principal moments satisfy the triangle inequalities.
    pub fn new(entries: [f64; 6]) -> Result<Self, String> {
        let [x, y, z, ..] = entries;
        let size = x.max(y).max(z);
        if !(x > 0. && y > 0. && z > 0. && entries.iter().all(|v| v.is_finite())) {
            return Err("expected finite inertia entries with positive diagonal".into());
        }
        // Check definiteness and invert after scaling to avoid cubing
        // dimensional values in the determinant.
        let m = Symmetric(entries.map(|v| v / size));
        let [a, b, c, d, e, f] = m.0;
        let det = m.determinant();
        let tol = 64. * f64::EPSILON;
        if !(a * b > d * d && det > tol) {
            return Err("mesh inertia must be positive definite and well conditioned".into());
        }
        // C = trace(I)/2 Id - I is the mass-weighted second moment of
        // position. All its principal minors must be nonnegative, with
        // zero allowed for a planar lamina.
        let half = (a + b + c) * 0.5;
        let covariance = Symmetric([half - a, half - b, half - c, -d, -e, -f]);
        if covariance.0[..3]
            .iter()
            .chain(&covariance.adjugate().0[..3])
            .any(|v| *v < -tol)
            || covariance.determinant() < -tol
        {
            return Err("principal mesh inertias must satisfy the triangle inequalities".into());
        }
        let inverse = Symmetric(m.adjugate().0.map(|v| v / det / size));
        let bound = inverse.norm_bound();
        let inertia = Symmetric(entries);
        if !bound.is_finite() || !inertia.norm_bound().is_finite() {
            return Err("mesh inertia outside numerical range".into());
        }
        // Cache the quadratic coefficients of I⁻¹((I ω) × ω) once.
        // Combine like terms *before* multiplying by the inverse. This
        // avoids amplifying roundoff every substep for slender bodies
        // whose two large principal moments are very close.
        let axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let entry = |i: usize, j: usize| cross(inertia.apply(axes[i]), axes[j]);
        let euler = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].map(|(i, j)| {
            let v = entry(i, j);
            inverse.apply(if i == j { v } else { add(v, entry(j, i)) })
        });
        if !euler.iter().flatten().all(|v| v.is_finite()) {
            return Err("mesh inertia outside numerical range".into());
        }
        Ok(Self(Arc::new(Properties {
            inertia,
            inverse,
            bound,
            euler,
        })))
    }

    /// Body-frame angular momentum in kg m²/s for a body-frame spin in rad/s.
    pub fn momentum(&self, spin: V) -> V {
        self.0.inertia.apply(spin)
    }

    /// Torque can only be perpendicular to the contact arm. Bound the
    /// inverse restricted to that plane by its two-dimensional trace, so
    /// impacts on a rod's end are not slowed by its tiny axial inertia.
    pub(super) fn inverse_bound(&self, orientation: [f64; 4], arm: V) -> f64 {
        let len = norm(arm);
        if len == 0. {
            return self.0.bound;
        }
        let [x, y, z] = unrotate(orientation, arm.map(|v| v / len));
        let trace = [[0., z, -y], [-z, 0., x], [y, -x, 0.]]
            .into_iter()
            .map(|v| dot(v, self.0.inverse.apply(v)))
            .sum::<f64>();
        if trace > 0. {
            self.0.bound.min(trace)
        } else {
            self.0.bound
        }
    }

    pub(super) fn world_inverse(&self, q: [f64; 4]) -> Symmetric {
        let column = |axis| rotate(q, self.0.inverse.apply(unrotate(q, axis)));
        let [a, d, e] = column([1., 0., 0.]);
        let [_, b, f] = column([0., 1., 0.]);
        let [_, _, c] = column([0., 0., 1.]);
        Symmetric([a, b, c, d, e, f])
    }

    /// In principal coordinates each Euler coefficient satisfies
    /// |I₂-I₃|/I₁ ≤ 1 by the triangle inequalities, so |ω'| ≤ |ω|².
    /// Over h |ω| ≤ 0.04 the speed can grow by at most 1/(1-0.04).
    /// This bound stays useful even for very slender rotating rods.
    pub(super) fn rate(b: &Body) -> f64 {
        1.05 * norm(b.angular_velocity)
    }

    // In body coordinates Euler's equation is Iω' = (Iω) × ω. Its implicit
    // midpoint update conserves both |Iω|² and ω·Iω. The matching Cayley
    // rotation carries the new Iω back to the same world-space vector.
    fn midpoint(&self, q: &mut [f64; 4], spin: V, dt: f64) -> Result<V, String> {
        let threshold = 8. * f64::EPSILON * norm(spin);
        let mut mid = spin;
        for _ in 0..20 {
            let turn = scale(mid, 0.5 * dt);
            let [x, y, z] = mid;
            let [u, v, w] = turn;
            let [a, b, c, d, e, f] = &self.0.euler;
            let half_delta = std::array::from_fn(|i| {
                a[i] * (x * u)
                    + b[i] * (y * v)
                    + c[i] * (z * w)
                    + d[i] * (x * v)
                    + e[i] * (x * w)
                    + f[i] * (y * w)
            });
            let next = add(spin, half_delta);
            if norm(sub(next, mid)) <= threshold {
                // Right multiplication by the unit quaternion (1, turn)/|...|.
                let [w, x, y, z] = *q;
                let v = [x, y, z];
                let [x, y, z] = add(v, add(scale(turn, w), cross(v, turn)));
                let updated = [w - dot(v, turn), x, y, z];
                let len = updated.iter().map(|a| a * a).sum::<f64>().sqrt();
                *q = updated.map(|a| a / len);
                return Ok(add(spin, scale(half_delta, 2.)));
            }
            mid = next;
        }
        Err("free rotation midpoint failed to converge".into())
    }

    pub(super) fn advance(&self, b: &Body, h: f64) -> Result<([f64; 4], V), String> {
        let mut q = b.orientation;
        let mut spin = unrotate(q, b.angular_velocity);
        // Symmetric fourth-order composition of three midpoint maps.
        const W: f64 = 1.3512071919596578;
        for weight in [W, 1. - 2. * W, W] {
            spin = self.midpoint(&mut q, spin, h * weight)?;
        }
        Ok((q, rotate(q, spin)))
    }
}
