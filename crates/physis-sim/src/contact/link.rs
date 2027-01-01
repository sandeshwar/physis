//! Massless centre-to-centre rods. The first half impulse enforces position
//! using the old rod direction, and a second impulse enforces tangency at
//! the new position (RATTLE). This avoids damping a freely orbiting pair.
use super::{Body, Shape, V, World, add, dot, norm, scale, sub};

/// A fixed-distance joint. It has no collision geometry. A broken rod
/// transmits no further impulses and remains in the array for inspection.
#[derive(Debug, Clone)]
pub struct DistanceLink {
    /// Indices in [World::bodies].
    pub bodies: [usize; 2],
    /// Centre-to-centre distance in metres.
    pub length: f64,
    /// Largest axial impulse in N s in one internal substep. None is unbreakable.
    pub break_impulse: Option<f64>,
    pub broken: bool,
    impulse: f64,
}

impl World {
    /// Connect two centres at their current separation. At least one
    /// endpoint must be mobile. Planes have no centre and are excluded.
    /// A finite positive impulse limit models an impact fuse. The limit
    /// depends on substep duration under sustained loads and is not a force.
    pub fn add_link(
        &mut self,
        i: usize,
        j: usize,
        length: f64,
        break_impulse: Option<f64>,
    ) -> Result<usize, String> {
        if !self.pins.is_empty() {
            return Err("pins cannot share a world with links or sliders".into());
        }
        if i == j || i >= self.bodies.len() || j >= self.bodies.len() {
            return Err("link requires two distinct existing body indices".into());
        }
        if !length.is_normal()
            || length <= 0.
            || break_impulse.is_some_and(|v| !v.is_finite() || v <= 0.)
        {
            return Err(
                "link length and optional break impulse must be positive and finite".into(),
            );
        }
        if self
            .links
            .iter()
            .any(|l| !l.broken && (l.bodies == [i, j] || l.bodies == [j, i]))
        {
            return Err("duplicate link between the same bodies".into());
        }
        let link = DistanceLink {
            bodies: [i, j],
            length,
            break_impulse,
            broken: false,
            impulse: 0.,
        };
        link.check(&self.bodies)?;
        let index = self.links.len();
        self.links.push(link);
        self.cache.clear();
        Ok(index)
    }

    /// Joints in insertion order, including broken ones.
    pub fn links(&self) -> &[DistanceLink] {
        &self.links
    }
}

fn geometry(a: &Body, b: &Body) -> Result<(V, f64), String> {
    let delta = sub(a.position, b.position);
    let d = norm(delta);
    if !d.is_normal() || !d.recip().is_finite() {
        return Err("link endpoints must remain distinct and finite".into());
    }
    Ok((scale(delta, d.recip()), d))
}

impl DistanceLink {
    pub(super) fn check(&self, bodies: &[Body]) -> Result<(), String> {
        if self.broken {
            return Ok(());
        }
        let [i, j] = self.bodies;
        let (a, b) = (&bodies[i], &bodies[j]);
        if matches!(a.shape, Shape::Plane { .. })
            || matches!(b.shape, Shape::Plane { .. })
            || (a.mass == 0. && b.mass == 0.)
        {
            return Err("link needs two finite bodies, at least one movable".into());
        }
        if (geometry(a, b)?.1 - self.length).abs() > 1e-8 * self.length {
            return Err("link length must match centre separation; check the initial geometry and constraints".into());
        }
        // If the endpoints' inscribed spheres overlap, the two bodies
        // cannot possibly separate while the rod holds them at this length.
        let radius = |body: &Body| match body.shape {
            Shape::Sphere { radius } => Some(radius),
            Shape::Cuboid {
                half_extents: [x, y, z],
            } => Some(x.min(y).min(z)),
            _ => None,
        };
        if let (Some(x), Some(y)) = (radius(a), radius(b))
            && x + y > self.length * (1. + 1e-8)
        {
            return Err("link length forces its endpoints to overlap".into());
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.impulse = 0.;
    }

    // Limit the cumulative rather than per-iteration impulse. Provisional
    // saturation during a sweep must not itself cause irreversible failure.
    fn apply(&mut self, increment: f64) -> Result<f64, String> {
        let old = self.impulse;
        let desired = old + increment;
        if !desired.is_finite() {
            return Err("non-finite link impulse".into());
        }
        self.impulse = if let Some(limit) = self.break_impulse {
            desired.clamp(-limit, limit)
        } else {
            desired
        };
        Ok(self.impulse - old)
    }

    fn saturated(&self) -> bool {
        self.break_impulse == Some(self.impulse.abs())
    }

    pub(super) fn finish(&mut self) {
        self.broken |= self.saturated();
        self.reset();
    }

    pub(super) fn velocity(&mut self, bodies: &mut [Body]) -> Result<bool, String> {
        if self.broken {
            return Ok(false);
        }
        let [a, b] = bodies
            .get_disjoint_mut(self.bodies)
            .expect("checked link endpoints");
        let (axis, _) = geometry(a, b)?;
        let inv = a.inverse_mass() + b.inverse_mass();
        let delta = self.apply(-dot(sub(a.velocity, b.velocity), axis) / inv)?;
        a.velocity = add(a.velocity, scale(axis, delta * a.inverse_mass()));
        b.velocity = sub(b.velocity, scale(axis, delta * b.inverse_mass()));
        Ok(delta.abs() * inv > 1e-12)
    }

    // After collision overlap removal, restore the rod length without
    // feeding overlap correction energy into velocity.
    pub(super) fn project(&self, bodies: &mut [Body]) -> Result<bool, String> {
        if self.broken {
            return Ok(false);
        }
        let [a, b] = bodies
            .get_disjoint_mut(self.bodies)
            .expect("checked link endpoints");
        let (axis, d) = geometry(a, b)?;
        let length_error = self.length - d;
        if length_error.abs() <= 1e-13 * self.length {
            return Ok(false);
        }
        let change = length_error / (a.inverse_mass() + b.inverse_mass());
        a.position = add(a.position, scale(axis, change * a.inverse_mass()));
        b.position = sub(b.position, scale(axis, change * b.inverse_mass()));
        Ok(true)
    }
}

/// The predicted state is scratch space. Discard trial impulses on each new
/// bisection probe, keeping permanent breakage for the accepted step only.
pub(super) fn flight(
    links: &mut [DistanceLink],
    sliders: &[super::Slider],
    current: &[Body],
    next: &mut [Body],
    h: f64,
) -> Result<(), String> {
    for link in links.iter_mut() {
        link.reset();
    }
    if h < super::SHORTEST_FLIGHT {
        return Ok(());
    }
    for _ in 0..256 {
        let mut changed = false;
        for link in links.iter_mut().filter(|l| !l.broken) {
            let [i, j] = link.bodies;
            let [a, b] = next
                .get_disjoint_mut([i, j])
                .expect("checked link endpoints");
            let (axis, d) = geometry(a, b)?;
            let error = link.length - d;
            if error.abs() <= 128. * f64::EPSILON * link.length {
                continue;
            }
            let (old, _) = geometry(&current[i], &current[j])?;
            let alignment = dot(old, axis);
            if alignment < 0.5 {
                return Err("large link rotation; reduce the contact time step".into());
            }
            let inv = a.inverse_mass() + b.inverse_mass();
            let wanted = error / (alignment * inv * h);
            let delta = link.apply(wanted)?;
            if delta == 0. {
                continue;
            }
            let da = scale(old, delta * a.inverse_mass());
            let db = scale(old, delta * b.inverse_mass());
            a.position = add(a.position, scale(da, h));
            b.position = sub(b.position, scale(db, h));
            a.velocity = add(a.velocity, da);
            b.velocity = sub(b.velocity, db);
            changed = true;
        }
        for slider in sliders {
            changed |= slider.project(next)?;
        }
        if !changed {
            break;
        }
    }
    for slider in sliders {
        slider.check(next)?;
    }
    for link in links {
        if !link.saturated() {
            link.check(next)?;
        }
    }
    Ok(())
}
