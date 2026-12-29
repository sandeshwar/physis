//! Instantaneous separation of a homogeneous solid along a prescribed plane.
use super::{Body, Mesh, Shape, V, World, add, cross, dot, norm, rotate, scale, sub};
use physis_discir::KahanSum;

// Common scale and origin for both sides, so the ratio of these sums is
// the volume ratio without an explicit cubic length factor.
fn volume_weight(mesh: &Mesh, length: f64) -> f64 {
    KahanSum::sum_of(mesh.triangles().iter().map(|t| {
        let [a, b, c] = t.map(|i| scale(mesh.vertices()[i], length.recip()));
        dot(a, cross(b, c))
    }))
    .abs()
}

impl Body {
    /// Cut a [Body::uniform_mesh] into two closed, freely rotating bodies.
    /// The plane uses **body coordinates** relative to the current centre of
    /// mass, with the conventions and limitations of [Mesh::split_by_plane].
    ///
    /// Each fragment retains the parent's rigid velocity field, material
    /// properties and orientation. The cut supplies no impulse or energy.
    /// Prescribe the failure criterion separately, for example by testing
    /// the change in momentum immediately after an impact.
    pub fn fracture(&self, normal: V, offset: f64) -> Result<[Self; 2], String> {
        self.check()?;
        let (Shape::Mesh(mesh), Some(tensor)) = (&self.shape, &self.mesh_inertia_tensor) else {
            return Err("fracture requires a moving mesh with uniform-solid inertia".into());
        };
        let (lo, hi) = mesh.bounds();
        let size = norm(sub(hi, lo));
        let [a, b] = mesh.split_by_plane(normal, offset)?;
        let wa = volume_weight(&a, size);
        let wb = volume_weight(&b, size);
        let total = wa + wb;
        let mut pieces = [
            Self::uniform_mesh(a, self.mass * (wa / total))?,
            Self::uniform_mesh(b, self.mass * (wb / total))?,
        ];
        // Body's public fields can be edited after construction. Ensure
        // the new parts reproduce its mass distribution before breakup.
        let [a, b] = &pieces;
        let centre = add(
            scale(a.position, a.mass / self.mass),
            scale(b.position, b.mass / self.mass),
        );
        if norm(centre) > 1e-10 * size {
            return Err("mesh origin does not coincide with the uniform centre of mass".into());
        }
        for axis in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
            let mut reconstructed = [0.; 3];
            for piece in &pieces {
                let local = piece.mesh_inertia_tensor.as_ref().unwrap().momentum(axis);
                let r = piece.position;
                let shift = scale(cross(r, cross(axis, r)), piece.mass);
                reconstructed = add(reconstructed, add(local, shift));
            }
            let expected = tensor.momentum(axis);
            let difference = norm(sub(expected, reconstructed));
            if !difference.is_finite() || difference > 1e-9 * norm(expected) {
                return Err("parent inertia disagrees with the uniform solid".into());
            }
        }
        for piece in &mut pieces {
            let arm = rotate(self.orientation, piece.position);
            piece.position = add(self.position, arm);
            piece.orientation = self.orientation;
            piece.velocity = add(self.velocity, cross(self.angular_velocity, arm));
            piece.angular_velocity = self.angular_velocity;
            piece.restitution = self.restitution;
            piece.friction = self.friction;
            piece.rolling_friction = self.rolling_friction;
            piece.torsional_friction = self.torsional_friction;
            piece.check()?;
        }
        Ok(pieces)
    }
}

impl World {
    /// Split one body between steps, keeping the negative half at its old
    /// index and appending the positive half. See [Body::fracture] for
    /// conventions. An active rod connected to the parent must first break.
    /// On error, body indices, geometry and time are unchanged.
    pub fn fracture(&mut self, index: usize, normal: V, offset: f64) -> Result<[usize; 2], String> {
        let parent = self.bodies.get(index).ok_or("unknown fracture body")?;
        if self
            .links
            .iter()
            .any(|l| !l.broken && l.bodies.contains(&index))
        {
            return Err("cannot cut a body with an active distance link".into());
        }
        if self.sliders.iter().any(|s| s.bodies.contains(&index)) {
            return Err("cannot cut a body connected to a slider".into());
        }
        let [a, b] = parent.fracture(normal, offset)?;
        self.bodies[index] = a;
        Ok([index, self.add(b)])
    }
}
