//! What a contact knows before it is solved, and what it did.

use super::{PairMaterial, V, dot, scale, sub};

/// Chooses the surface values of one contact; see [super::World::step_with].
pub type SurfaceLaw<'a> = dyn Fn(&ContactPoint) -> PairMaterial + 'a;

/// One contact point that is about to be solved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// The two body indices, the lower one first.
    pub bodies: [usize; 2],
    /// Where they touch in world coordinates. A plane under an edge or a face
    /// acts at its middle. Without a body that can turn, it is a body's centre.
    pub position: V,
    /// Unit vector from the second body towards the first.
    pub normal: V,
    /// Velocity of the first body relative to the second at this point,
    /// including `kick`.
    pub velocity: V,
    /// The part of `velocity` that gravity added in this internal step while
    /// the contact did not hold it yet. Zero between two moving bodies.
    pub kick: V,
    /// Angular velocity of the first body relative to the second in rad/s.
    pub spin: V,
}

impl ContactPoint {
    /// Speed at which the surfaces approach, negative when they separate.
    pub fn closing_speed(&self) -> f64 {
        -dot(self.velocity, self.normal)
    }

    /// Velocity along the surface before gravity acted on it. It is zero for a
    /// contact that grips, even on a slope.
    pub fn sliding(&self) -> V {
        self.along(sub(self.velocity, self.kick))
    }

    fn along(&self, v: V) -> V {
        sub(v, scale(self.normal, dot(v, self.normal)))
    }
}

/// What one contact did in one internal step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEvent {
    /// The contact before it was solved.
    pub point: ContactPoint,
    /// Simulated time in seconds.
    pub time: f64,
    /// Impulse on the first body in N s, friction included. The second body
    /// received the opposite.
    pub impulse: V,
    /// Relative velocity at the point afterwards, as in
    /// [ContactPoint::velocity].
    pub velocity_after: V,
    /// Kinetic energy that this contact removed, in J.
    pub energy_lost: f64,
}

impl ContactEvent {
    /// Impulse that pushed the surfaces apart in N s.
    pub fn normal_impulse(&self) -> f64 {
        dot(self.impulse, self.point.normal)
    }

    /// Impulse along the surface in N s.
    pub fn friction_impulse(&self) -> V {
        self.point.along(self.impulse)
    }

    /// Velocity along the surface afterwards.
    pub fn sliding_after(&self) -> V {
        self.point.along(self.velocity_after)
    }
}
