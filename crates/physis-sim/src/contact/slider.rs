//! World-aligned guides for translating bodies. The two centres can move
//! together freely. Motion relative to the initial offset is one-dimensional.
use super::{Body, Shape, V, World, add, dot, norm, scale, sub};

/// A massless guide between two centres. It constrains translation, never
/// spin. Positive travel is motion of the second body along the axis relative
/// to the first. The guide is fixed in the world frame and can exert torque
/// on the pair. End stops are perfectly inelastic.
#[derive(Clone, Debug)]
pub struct Slider {
    pub bodies: [usize; 2],
    /// Unit vector in world coordinates.
    pub axis: V,
    /// Inclusive signed travel limits [minimum, maximum] in metres.
    pub limits: Option<[f64; 2]>,
    offset: V,
}

impl World {
    /// Constrain relative translation to a line through the initial offset.
    /// The optional travel interval must contain zero. At least one endpoint
    /// must be movable. The bodies remain eligible for mutual collision.
    ///
    /// ```
    /// use physis_sim::contact::{Body, World};
    /// let mut w = World::new([0., 0., -9.81]);
    /// let a = w.add(Body::sphere([0.; 3], 0.1, 0.));
    /// let b = w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    /// w.add_slider(a, b, [0., 0., 1.], Some([-0.5, 0.5])).unwrap();
    /// w.step(0.6).unwrap();
    /// assert_eq!(w.bodies()[b].position[2], -0.5);
    /// ```
    pub fn add_slider(
        &mut self,
        i: usize,
        j: usize,
        axis: V,
        limits: Option<[f64; 2]>,
    ) -> Result<usize, String> {
        let length = norm(axis);
        if !length.is_normal() || !length.recip().is_finite() {
            return Err("slider needs a finite nonzero axis".into());
        }
        if limits.is_some_and(|[lo, hi]| {
            !lo.is_finite() || !hi.is_finite() || lo > 0. || hi < 0. || lo >= hi
        }) {
            return Err(
                "slider travel interval must be finite, increasing and contain zero".into(),
            );
        }
        if !self.pins.is_empty() {
            return Err("pins cannot share a world with links or sliders".into());
        }
        if i == j || i >= self.bodies.len() || j >= self.bodies.len() {
            return Err("slider requires two distinct existing body indices".into());
        }
        if self
            .sliders
            .iter()
            .any(|s| s.bodies == [i, j] || s.bodies == [j, i])
        {
            return Err("duplicate slider".into());
        }
        let slider = Slider {
            bodies: [i, j],
            axis: scale(axis, length.recip()),
            limits,
            offset: sub(self.bodies[j].position, self.bodies[i].position),
        };
        slider.check(&self.bodies)?;
        let index = self.sliders.len();
        self.sliders.push(slider);
        self.cache.clear();
        Ok(index)
    }

    /// Slider joints in insertion order.
    pub fn sliders(&self) -> &[Slider] {
        &self.sliders
    }
}

impl Slider {
    fn displacement(&self, a: &Body, b: &Body) -> V {
        sub(sub(b.position, a.position), self.offset)
    }

    fn error(&self, a: &Body, b: &Body) -> V {
        let v = self.displacement(a, b);
        let d = dot(v, self.axis);
        let travel = self.limits.map_or(d, |[lo, hi]| d.clamp(lo, hi));
        sub(v, scale(self.axis, travel))
    }

    pub(super) fn check(&self, bodies: &[Body]) -> Result<(), String> {
        let [i, j] = self.bodies;
        let (a, b) = (&bodies[i], &bodies[j]);
        if matches!(a.shape, Shape::Plane { .. })
            || matches!(b.shape, Shape::Plane { .. })
            || (a.mass == 0. && b.mass == 0.)
        {
            return Err("slider requires finite bodies with at least one movable endpoint".into());
        }
        let e = norm(self.error(a, b));
        if !e.is_finite() || e > 1e-9 {
            return Err(
                "slider offset or end stop violated; check geometry or reduce the time step".into(),
            );
        }
        Ok(())
    }

    pub(super) fn project(&self, bodies: &mut [Body]) -> Result<bool, String> {
        let [a, b] = bodies
            .get_disjoint_mut(self.bodies)
            .expect("distinct slider endpoints");
        let e = self.error(a, b);
        let magnitude = norm(e);
        if !magnitude.is_finite() {
            return Err("non-finite slider displacement".into());
        }
        if magnitude == 0. {
            return Ok(false);
        }
        let (wa, wb) = (a.inverse_mass(), b.inverse_mass());
        a.position = add(a.position, scale(e, wa / (wa + wb)));
        b.position = sub(b.position, scale(e, wb / (wa + wb)));
        Ok(magnitude > 1e-13)
    }

    // Project the accumulated stop impulse onto the one-sided admissible
    // half-line. A later sweep can withdraw an earlier provisional impulse.
    pub(super) fn velocity(&self, bodies: &mut [Body], stop: &mut f64) -> Result<bool, String> {
        let [a, b] = bodies
            .get_disjoint_mut(self.bodies)
            .expect("distinct slider endpoints");
        let (wa, wb) = (a.inverse_mass(), b.inverse_mass());
        let relative = sub(b.velocity, a.velocity);
        let speed = dot(relative, self.axis);
        let lateral = sub(relative, scale(self.axis, speed));
        let previous = *stop;
        if let Some([lo, hi]) = self.limits {
            let d = dot(self.displacement(a, b), self.axis);
            let tolerance =
                (64. * f64::EPSILON * (1. + d.abs() + norm(self.offset))).min(0.25 * (hi - lo));
            let next = previous - speed / (wa + wb);
            *stop = if d <= lo + tolerance {
                next.max(0.)
            } else if d >= hi - tolerance {
                next.min(0.)
            } else {
                0.
            };
        }
        let impulse = sub(
            scale(self.axis, *stop - previous),
            scale(lateral, 1. / (wa + wb)),
        );
        let magnitude = norm(impulse);
        if !magnitude.is_finite() {
            return Err("non-finite slider impulse".into());
        }
        a.velocity = sub(a.velocity, scale(impulse, wa));
        b.velocity = add(b.velocity, scale(impulse, wb));
        Ok(magnitude * (wa + wb) > 1e-12)
    }
}
