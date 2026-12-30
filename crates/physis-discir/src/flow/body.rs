//! Rigid-body translation and rotation in the coupled flow.
//!
//! The immersed body is an ellipse with semi-axes `a` and `b` (a disk of radius
//! `a` when `b = a`), density `ρ_s` and mass `m = ρ_s π a b` (a unit-thick
//! two-dimensional domain). Its translation is driven by the reaction to the
//! Brinkman penalization plus the pressure force the projection delivers to the
//! body volume,
//!
//! ```text
//! m dv/dt = -∫_body ρ (v_s - v)/η dV - F_pressure + (ρ_s - ρ_f) π a b g,
//! ```
//!
//! plus any declared external force [`RigidBody2D::external_force`]. A uniform
//! interface traction `t` on the body's surface enters as that force,
//! `F = t ∮ ds`, and has zero moment about the centre, so it adds no torque.
//!
//! where the volume integral is the discrete momentum sink the penalization
//! already books as [`FlowImpulse::drag`](super::FlowImpulse). Every face that
//! touches the body contributes its own control volume, so the sum is a
//! flux-weighted integral over the immersed interface rather than a centroid
//! average. The penalization captures the viscous and added-mass traction; the
//! pressure projection leaves the body faces at their penalized value, so the
//! pressure force on the body is the separate `F_pressure` impulse reported as
//! [`FlowStep::body_pressure_impulse`](super::FlowStep::body_pressure_impulse)
//! (with the force on the body equal to its negative). Together the two terms
//! are the total hydrodynamic force the fluid exerts on the body; the weight
//! term adds the body's weight against the displaced fluid (Archimedes). At
//! rest in still fluid both terms vanish, which is what makes a neutrally
//! buoyant body stay put. Passing the pressure term is opt-in through
//! [`RigidBody2D::advance_with_pressure`]; [`RigidBody2D::advance`] keeps the
//! older penalty-only coupling for callers that already add pressure
//! explicitly.
//!
//! Rotation about the centre is integrated from the same flux-weighted
//! interface integral: the angular momentum the penalization transferred to the
//! fluid, `ρ (after - before)` about the centre, is the torque impulse the
//! fluid delivered to the solid. The body is penalized toward the rigid-body
//! velocity field `v_s(x) = v + ω × (x - x_c)`, so the tangential traction that
//! spins an asymmetric body is resolved. The moment of inertia of the ellipse
//! is `I = ¼ m (a² + b²)`, which reduces to `½ m a²` for a disk.
//!
//! The velocity, position and orientation are advanced with the flow's own step,
//! `x ← x + ½ (v_old + v) dt`, `θ ← θ + ½ (ω_old + ω) dt`, and the body's
//! [`Region`] is re-rasterised from the rotated geometry each step. The
//! velocity change solves
//!
//! ```text
//! (m - ρ_f V + M) Δv = F dt + M Δv_last,
//! ```
//!
//! where `F` is the force above. `ρ_f V` is the fluid inside the body, whose
//! acceleration the penalty impulse already contains. `M` (`added_mass`, four
//! times the displaced fluid's mass) stabilises the explicit partitioned
//! coupling and cancels against `M Δv_last` as the motion becomes smooth, so it
//! does not change the dynamics. Rotation uses `added_inertia` the same way. A
//! released body must start with the fluid inside it moving with it
//! ([`IncompressibleFlow::impose_body_velocity`](super::IncompressibleFlow::impose_body_velocity)).
//!
//! For a circular body rotation leaves the rasterised mask unchanged by
//! geometry, so the CLI's disk does not move its cells as it turns; the angle
//! and angular velocity are still integrated and reported. An elliptical body
//! (or any body with parts at different radii) does change its mask.
//!
//! The spatial angular-momentum ledger is reported by the flow step: the
//! angular impulses of the advective, viscous, pressure, body-force and buoyancy
//! terms plus the boundary flux balance the angular momentum of fluid plus body.

use std::f64::consts::PI;

use crate::field::Scalar2D;
use crate::grid::{Grid2D, Region};

/// Why a rigid body could not be built or advanced.
#[derive(Clone, Debug, PartialEq)]
pub enum BodyError {
    /// The radius must be positive and finite.
    InvalidRadius,
    /// The density must be positive and finite.
    InvalidDensity,
    /// The step was not positive and finite.
    InvalidStep,
    /// The body's centre has left the domain box.
    OutsideDomain {
        /// Centre in metres.
        centre: [f64; 2],
    },
    /// The body no longer covers a cell of the grid.
    EmptyRegion {
        /// Centre in metres.
        centre: [f64; 2],
        /// Radius in metres.
        radius: f64,
    },
    /// The force or velocity became non-finite.
    NonFiniteState,
}

impl std::fmt::Display for BodyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BodyError::InvalidRadius => write!(f, "the body radius must be positive and finite"),
            BodyError::InvalidDensity => {
                write!(f, "the body density must be positive and finite")
            }
            BodyError::InvalidStep => write!(f, "the body step must be positive and finite"),
            BodyError::OutsideDomain { centre } => write!(
                f,
                "the body centre ({:.4}, {:.4}) m has left the flow domain; stop the run instead \
                 of simulating an empty tank",
                centre[0], centre[1]
            ),
            BodyError::EmptyRegion { centre, radius } => write!(
                f,
                "the body (radius {radius:.4} m at ({:.4}, {:.4}) m) covers no grid cell",
                centre[0], centre[1]
            ),
            BodyError::NonFiniteState => {
                write!(f, "the body force or velocity is not finite")
            }
        }
    }
}

impl std::error::Error for BodyError {}

/// A rigid elliptical body translating and rotating through the flow grid.
///
/// A disk is the special case `semi_axes = [a, a]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody2D {
    /// Centre in metres.
    pub centre: [f64; 2],
    /// Centre velocity in m/s.
    pub velocity: [f64; 2],
    /// Angular velocity in rad/s.
    pub angular_velocity: f64,
    /// Orientation of the body's local `x` axis in radians.
    pub angle: f64,
    /// Semi-axes along the body's local `x` and `y` axes, in metres.
    pub semi_axes: [f64; 2],
    /// Solid density in kg/m³.
    pub density: f64,
    /// Density of the surrounding fluid in kg/m³.
    pub fluid_density: f64,
    /// Gravitational acceleration in m/s²; zero leaves only the fluid traction.
    pub gravity: [f64; 2],
    /// Declared external force in N (per metre of depth), such as a uniform
    /// interface traction integrated over the body surface; zero when none is
    /// declared.
    pub external_force: [f64; 2],
    /// Net force on the body in N (per metre of depth).
    pub force: [f64; 2],
    /// Net torque about the centre in N·m.
    pub torque: f64,
    /// Path length travelled since the start, in metres.
    pub travelled: f64,
    /// Velocity change over the last step, m/s; zero on an axis held by a
    /// wall. It carries the added-mass term of the next step.
    pub last_velocity_change: [f64; 2],
    /// Angular velocity change over the last step, rad/s.
    pub last_angular_velocity_change: f64,
}

/// Diagnostics from one [`RigidBody2D::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyStep {
    /// Net force on the body, N.
    pub force: [f64; 2],
    /// Net torque about the centre, N·m.
    pub torque: f64,
    /// Distance moved over the step, m.
    pub displacement: f64,
    /// Accumulated path length, m.
    pub travelled: f64,
    /// Velocity after the step, m/s.
    pub velocity: [f64; 2],
    /// Centre after the step, m.
    pub centre: [f64; 2],
    /// Angular velocity after the step, rad/s.
    pub angular_velocity: f64,
    /// Orientation after the step, rad.
    pub angle: f64,
    /// Impulse the tank wall delivered to the body over the step, kg·m/s.
    pub wall_impulse: [f64; 2],
    /// Lagged added-mass impulse `added_mass * last_velocity_change` the
    /// step applied, kg·m/s. A momentum audit counts it with the impulses.
    pub lagged_impulse: [f64; 2],
    /// Its rotational counterpart, kg·m²/s.
    pub lagged_angular_impulse: f64,
}

impl RigidBody2D {
    /// Builds a disk from its declared state.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive radius or density.
    pub fn new(
        centre: [f64; 2],
        velocity: [f64; 2],
        angular_velocity: f64,
        radius: f64,
        density: f64,
        fluid_density: f64,
        gravity: [f64; 2],
    ) -> Result<Self, BodyError> {
        Self::new_ellipse(
            centre,
            velocity,
            angular_velocity,
            0.0,
            [radius, radius],
            density,
            fluid_density,
            gravity,
        )
    }

    /// Builds an elliptical body from its declared state.
    ///
    /// `semi_axes` are the half-lengths along the body's local `x` and `y`
    /// axes, and `angle` rotates the local frame counter-clockwise from the
    /// grid's `x` axis.
    ///
    /// # Errors
    ///
    /// Rejects non-positive or non-finite semi-axes or density.
    #[allow(clippy::too_many_arguments)]
    pub fn new_ellipse(
        centre: [f64; 2],
        velocity: [f64; 2],
        angular_velocity: f64,
        angle: f64,
        semi_axes: [f64; 2],
        density: f64,
        fluid_density: f64,
        gravity: [f64; 2],
    ) -> Result<Self, BodyError> {
        if !(semi_axes[0].is_finite()
            && semi_axes[0] > 0.0
            && semi_axes[1].is_finite()
            && semi_axes[1] > 0.0)
        {
            return Err(BodyError::InvalidRadius);
        }
        if !(density.is_finite() && density > 0.0) {
            return Err(BodyError::InvalidDensity);
        }
        Ok(Self {
            centre,
            velocity,
            angular_velocity,
            angle,
            semi_axes,
            density,
            fluid_density,
            gravity,
            external_force: [0.0; 2],
            force: [0.0; 2],
            torque: 0.0,
            travelled: 0.0,
            last_velocity_change: [0.0; 2],
            last_angular_velocity_change: 0.0,
        })
    }

    /// Bounding radius in metres (the semi-major axis).
    pub fn radius(&self) -> f64 {
        self.semi_axes[0].max(self.semi_axes[1])
    }

    /// Cross-sectional area in m² (the volume per metre of depth).
    pub fn area(&self) -> f64 {
        PI * self.semi_axes[0] * self.semi_axes[1]
    }

    /// Mass in kg per metre of depth.
    pub fn mass(&self) -> f64 {
        self.density * self.area()
    }

    /// Moment of inertia `¼ m (a² + b²)` about the centre, kg·m².
    ///
    /// For a disk `a = b` this is the familiar `½ m a²`.
    pub fn moment_of_inertia(&self) -> f64 {
        let [a, b] = self.semi_axes;
        0.25 * self.mass() * (a * a + b * b)
    }

    /// Rotational added inertia about the centre, kg·m²: four times the
    /// discrete moment of inertia of the displaced fluid, mirroring the
    /// translational `4 ρ_f V` added mass.
    ///
    /// The explicit partitioned coupling is only stable when the body carries
    /// the inertia the penalty has to swing in one step; the factor of four
    /// gives the same margin as the translational term.
    pub fn rotational_added_inertia(
        &self,
        fluid_density: f64,
        region: &Region,
        grid: &Grid2D,
    ) -> f64 {
        let mut inertia = 0.0;
        for (i, j) in region.cells() {
            let [x, y] = grid.cell_center(i, j);
            let dx = x - self.centre[0];
            let dy = y - self.centre[1];
            inertia += (dx * dx + dy * dy) * grid.volume();
        }
        4.0 * fluid_density * inertia
    }

    /// The cells the body currently covers on `grid`, rasterised from the
    /// rotated geometry.
    ///
    /// For a circular body the mask is rotation-invariant, so the disk is
    /// returned directly (keeping cell membership exactly independent of the
    /// angle rather than subject to round-off in `sin`/`cos`).
    pub fn region(&self, grid: &Grid2D) -> Region {
        let [a, b] = self.semi_axes;
        if a == b {
            return Region::disk(grid, self.centre, a);
        }
        let (sin, cos) = self.angle.sin_cos();
        let [cx, cy] = self.centre;
        Region::from_fn(grid, |x, y| {
            let dx = x - cx;
            let dy = y - cy;
            let local_x = cos * dx + sin * dy;
            let local_y = -sin * dx + cos * dy;
            (local_x / a).powi(2) + (local_y / b).powi(2) <= 1.0
        })
    }

    /// Whether the centre still lies inside the domain box.
    pub fn within(&self, grid: &Grid2D) -> bool {
        let [x0, y0] = grid.origin();
        let x1 = x0 + grid.dx() * grid.nx() as f64;
        let y1 = y0 + grid.dy() * grid.ny() as f64;
        let [x, y] = self.centre;
        x >= x0 && x <= x1 && y >= y0 && y <= y1
    }

    /// Whether gravity acts on the body at all.
    pub fn gravity_active(&self) -> bool {
        self.gravity != [0.0, 0.0]
    }

    /// Whether the body is released rather than held: a declared gravity, an
    /// external force or an initial velocity/angular velocity integrates its
    /// motion.
    pub fn released(&self) -> bool {
        self.gravity_active()
            || self.external_force != [0.0, 0.0]
            || self.velocity != [0.0, 0.0]
            || self.angular_velocity != 0.0
    }

    /// The mass the body equation steps: `m - ρ_f V + added_mass`.
    ///
    /// The penalty impulse already includes accelerating the fluid cells
    /// inside the body, so their inertia `ρ_f V` comes off the solid's, and
    /// the stabilising `added_mass` is cancelled by the lagged term. With no
    /// added mass there is no coupled fluid and this is just `m`.
    pub fn carried_mass(&self, added_mass: f64) -> f64 {
        let added = added_mass.max(0.0);
        self.mass() - (self.fluid_density * self.area()).min(added) + added
    }

    /// Rotational counterpart of [`Self::carried_mass`].
    pub fn carried_inertia(&self, added_inertia: f64) -> f64 {
        let added = added_inertia.max(0.0);
        let inside = self.moment_of_inertia() * self.fluid_density / self.density;
        self.moment_of_inertia() - inside.min(added) + added
    }

    /// Advances the body by `dt`, given the fluid impulse the penalization
    /// removed over the step and its first moment about the centre.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse::drag`]); the reaction on the body is its negative.
    /// `fluid_moment` is the same quantity's angular momentum about the centre.
    /// `domain` confines the body to the tank: when the centre reaches a wall it
    /// is held there and the outward velocity component is removed (inelastic
    /// contact), so a body resting on the floor is simulated rather than lost.
    /// `added_mass` is the stabilising mass of the explicit partitioned
    /// coupling and `added_inertia` its rotational counterpart
    /// ([`Self::rotational_added_inertia`]). Each is added on the new step and
    /// taken off again with the last one, so neither changes the dynamics; see
    /// [`Self::carried_mass`].
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, a state that becomes non-finite, or a body
    /// larger than the domain.
    pub fn advance(
        &mut self,
        dt: f64,
        fluid_impulse: [f64; 2],
        fluid_moment: f64,
        added_mass: f64,
        added_inertia: f64,
        domain: Option<&Grid2D>,
    ) -> Result<BodyStep, BodyError> {
        self.advance_with_pressure(
            dt,
            fluid_impulse,
            [0.0; 2],
            fluid_moment,
            0.0,
            added_mass,
            added_inertia,
            domain,
        )
    }

    /// Advances the body by `dt` with both the Brinkman reaction and the
    /// pressure impulse the projection delivered to the body volume.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse::drag`]); the reaction on the body is its negative.
    /// `pressure_impulse` is the momentum the pressure force delivered to the
    /// body, i.e. the negative of
    /// [`super::FlowStep::body_pressure_impulse`]; likewise
    /// `pressure_moment` is the negative of
    /// [`super::IncompressibleFlow::body_pressure_moment`]. `fluid_moment` is
    /// the angular impulse the penalty delivered to the fluid, whose reaction
    /// is the torque on the body. The remaining arguments are as in
    /// [`Self::advance`].
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, a state that becomes non-finite, or a body
    /// larger than the domain.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_pressure(
        &mut self,
        dt: f64,
        fluid_impulse: [f64; 2],
        pressure_impulse: [f64; 2],
        fluid_moment: f64,
        pressure_moment: f64,
        added_mass: f64,
        added_inertia: f64,
        domain: Option<&Grid2D>,
    ) -> Result<BodyStep, BodyError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(BodyError::InvalidStep);
        }
        let effective_mass = self.carried_mass(added_mass);
        let effective_inertia = self.carried_inertia(added_inertia);
        let lagged_impulse = [
            added_mass.max(0.0) * self.last_velocity_change[0],
            added_mass.max(0.0) * self.last_velocity_change[1],
        ];
        let lagged_angular_impulse = added_inertia.max(0.0) * self.last_angular_velocity_change;
        let net_weight = (self.density - self.fluid_density) * self.area();
        let force = [
            (-fluid_impulse[0] + pressure_impulse[0]) / dt
                + net_weight * self.gravity[0]
                + self.external_force[0],
            (-fluid_impulse[1] + pressure_impulse[1]) / dt
                + net_weight * self.gravity[1]
                + self.external_force[1],
        ];
        let torque = (-fluid_moment + pressure_moment) / dt;
        let previous = self.velocity;
        let mut velocity = [
            previous[0] + (force[0] * dt + lagged_impulse[0]) / effective_mass,
            previous[1] + (force[1] * dt + lagged_impulse[1]) / effective_mass,
        ];
        let previous_omega = self.angular_velocity;
        let raw_angular_velocity =
            previous_omega + (torque * dt + lagged_angular_impulse) / effective_inertia;
        // A symmetric body's torque is round-off (`~1e-19 N·m`); do not seed
        // that noise back into the flow as a spinning no-slip boundary.
        let angular_velocity = if raw_angular_velocity.abs() < 1.0e-16 {
            0.0
        } else {
            raw_angular_velocity
        };
        let angle = self.angle + 0.5 * (previous_omega + angular_velocity) * dt;
        let free_velocity = velocity;
        let mut centre = [
            self.centre[0] + 0.5 * (previous[0] + velocity[0]) * dt,
            self.centre[1] + 0.5 * (previous[1] + velocity[1]) * dt,
        ];
        let mut contact = [false; 2];
        if let Some(grid) = domain {
            let radius = self.radius();
            let [x0, y0] = grid.origin();
            let x1 = x0 + grid.dx() * grid.nx() as f64;
            let y1 = y0 + grid.dy() * grid.ny() as f64;
            let (lo_x, hi_x) = (x0 + radius, x1 - radius);
            let (lo_y, hi_y) = (y0 + radius, y1 - radius);
            if lo_x > hi_x || lo_y > hi_y {
                return Err(BodyError::OutsideDomain { centre });
            }
            contact = [
                centre[0] < lo_x || centre[0] > hi_x,
                centre[1] < lo_y || centre[1] > hi_y,
            ];
            if centre[0] < lo_x {
                centre[0] = lo_x;
                velocity[0] = velocity[0].max(0.0);
            } else if centre[0] > hi_x {
                centre[0] = hi_x;
                velocity[0] = velocity[0].min(0.0);
            }
            if centre[1] < lo_y {
                centre[1] = lo_y;
                velocity[1] = velocity[1].max(0.0);
            } else if centre[1] > hi_y {
                centre[1] = hi_y;
                velocity[1] = velocity[1].min(0.0);
            }
        }
        if !(velocity[0].is_finite()
            && velocity[1].is_finite()
            && centre[0].is_finite()
            && centre[1].is_finite()
            && force[0].is_finite()
            && force[1].is_finite()
            && torque.is_finite()
            && angular_velocity.is_finite()
            && angle.is_finite())
        {
            return Err(BodyError::NonFiniteState);
        }
        let dx = centre[0] - self.centre[0];
        let dy = centre[1] - self.centre[1];
        let displacement = dx.hypot(dy);
        let wall_impulse = [
            effective_mass * (velocity[0] - free_velocity[0]),
            effective_mass * (velocity[1] - free_velocity[1]),
        ];
        // A wall stops the body and the fluid it drags; carrying that change
        // forward would bounce it off.
        self.last_velocity_change = std::array::from_fn(|axis| {
            if contact[axis] {
                0.0
            } else {
                velocity[axis] - previous[axis]
            }
        });
        self.last_angular_velocity_change = angular_velocity - previous_omega;
        self.velocity = velocity;
        self.centre = centre;
        self.angular_velocity = angular_velocity;
        self.angle = angle;
        self.force = force;
        self.torque = torque;
        self.travelled += displacement;
        Ok(BodyStep {
            force,
            torque,
            displacement,
            travelled: self.travelled,
            velocity,
            centre,
            angular_velocity,
            angle,
            wall_impulse,
            lagged_impulse,
            lagged_angular_impulse,
        })
    }
}

/// Face-weighted angular momentum of the velocity field about `pivot`:
/// `Σ w (r_x v_y - r_y v_x)`, with `w` the face control volume and half a
/// volume on the domain boundary faces. The penalty's change in this sum is the
/// torque impulse it applied to the body.
pub(crate) fn weighted_moment(u: &Scalar2D, v: &Scalar2D, grid: &Grid2D, pivot: [f64; 2]) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let volume = grid.volume();
    let [x0, y0] = grid.origin();
    let mut sum = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
            let y = y0 + (j as f64 + 0.5) * grid.dy();
            sum += weight * volume * (-(y - pivot[1])) * u.value(i as isize, j as isize);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            sum += weight * volume * (x - pivot[0]) * v.value(i as isize, j as isize);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::{RigidBody2D, weighted_moment};
    use crate::field::FaceVector2D;
    use crate::grid::Grid2D;

    fn body() -> RigidBody2D {
        RigidBody2D::new(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.05,
            7850.0,
            998.0,
            [0.0, -9.81],
        )
        .unwrap()
    }

    #[test]
    fn contact_cancels_incoming_momentum_and_the_full_force_impulse() {
        let grid = Grid2D::square(1.0, 40).unwrap();
        let dt = 0.01;
        for initial in [0.0, -0.25] {
            let mut ball = body();
            ball.centre[1] = ball.radius();
            ball.velocity[1] = initial;
            let added =
                4.0 * ball.fluid_density * ball.region(&grid).count() as f64 * grid.volume();
            let incoming = ball.carried_mass(added) * initial;
            let weight = (ball.density - ball.fluid_density) * ball.area() * ball.gravity[1];
            let step = ball
                .advance(dt, [0.; 2], 0., added, 0., Some(&grid))
                .unwrap();
            assert_eq!(ball.velocity[1], 0.);
            assert!((step.wall_impulse[1] + incoming + weight * dt).abs() < 1e-12);
        }
    }

    #[test]
    fn neutral_body_does_not_accelerate() {
        let mut ball = RigidBody2D::new(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.05,
            998.0,
            998.0,
            [0.0, -9.81],
        )
        .unwrap();
        let step = ball
            .advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, 0.0, None)
            .unwrap();
        assert_eq!(step.velocity, [0.0, 0.0]);
        assert_eq!(step.centre, [0.5, 0.5]);
        assert_eq!(step.travelled, 0.0);
    }

    #[test]
    fn dense_body_falls_and_light_body_rises() {
        let mut heavy = body();
        let step = heavy
            .advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, 0.0, None)
            .unwrap();
        assert!(step.velocity[1] < 0.0, "{step:?}");

        let mut light = RigidBody2D::new(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.05,
            500.0,
            998.0,
            [0.0, -9.81],
        )
        .unwrap();
        let step = light
            .advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, 0.0, None)
            .unwrap();
        assert!(step.velocity[1] > 0.0, "{step:?}");
    }

    #[test]
    fn the_penalty_reaction_opposes_the_fluid_impulse() {
        let mut ball = body();
        // The fluid gained 20 kg·m/s downward (negative y); the reaction pushes
        // the body up by 2000 N, beating its 528 N net weight.
        let step = ball
            .advance(1.0e-2, [0.0, -20.0], 0.0, 0.0, 0.0, None)
            .unwrap();
        assert!(step.velocity[1] > 0.0, "{step:?}");
    }

    #[test]
    fn the_moment_integrates_the_face_field_about_the_pivot() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let velocity = FaceVector2D::uniform(&grid, [1.0, 0.0]);
        // Σ w (x - x_p) u_y vanishes for a uniform y velocity, and the x term of
        // a uniform x velocity gives -Σ w (y - y_p) u_x = (y_p - 0.5) * Σ w.
        let moment = weighted_moment(&velocity.x, &velocity.y, &grid, [0.5, 0.4]);
        let total_weight = (grid.nx() * grid.ny()) as f64 * grid.volume();
        assert!(
            (moment - (0.4 - 0.5) * total_weight).abs() < 1.0e-12,
            "{moment}"
        );
    }

    #[test]
    fn the_disk_moment_of_inertia_is_half_m_a_squared() {
        let ball = body();
        let radius = ball.semi_axes[0];
        assert!((ball.moment_of_inertia() - 0.5 * ball.mass() * radius * radius).abs() < 1e-18);
        // An ellipse uses the mean of the squared semi-axes.
        let ellipse = RigidBody2D::new_ellipse(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.0,
            [0.08, 0.04],
            7850.0,
            998.0,
            [0.0, 0.0],
        )
        .unwrap();
        let expected = 0.25 * ellipse.mass() * (0.08f64.powi(2) + 0.04f64.powi(2));
        assert!((ellipse.moment_of_inertia() - expected).abs() < 1e-18);
        // The added inertia is four times the displaced fluid's discrete
        // moment of inertia, so it is positive for a disk too.
        let grid = Grid2D::square(1.0, 32).unwrap();
        let region = ball.region(&grid);
        assert!(ball.rotational_added_inertia(998.0, &region, &grid) > 0.0);
        let region = ellipse.region(&grid);
        assert!(ellipse.rotational_added_inertia(998.0, &region, &grid) > 0.0);
    }

    #[test]
    fn torque_free_body_does_not_spin_up() {
        let mut ball = body();
        for _ in 0..1000 {
            ball.advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, 0.0, None)
                .unwrap();
        }
        assert!(
            ball.angular_velocity.abs() < 1.0e-14,
            "drift {} rad/s",
            ball.angular_velocity
        );
    }

    #[test]
    fn a_rotated_ellipse_changes_its_mask_while_a_disk_does_not() {
        let grid = Grid2D::square(1.0, 32).unwrap();
        let ellipse = RigidBody2D::new_ellipse(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.0,
            [0.12, 0.05],
            7850.0,
            998.0,
            [0.0, 0.0],
        )
        .unwrap();
        let horizontal = ellipse.region(&grid);
        let mut turned = ellipse;
        turned.angle = std::f64::consts::FRAC_PI_2;
        let vertical = turned.region(&grid);
        assert_ne!(
            horizontal, vertical,
            "the rotated ellipse must repaint cells"
        );
        assert_eq!(horizontal.count(), vertical.count());

        let mut disk = body();
        let before = disk.region(&grid);
        disk.angle = 1.2345;
        assert_eq!(before, disk.region(&grid), "a disk is rotation-invariant");
    }

    #[test]
    fn the_angular_update_uses_the_interfacial_torque_and_added_inertia() {
        let mut ellipse = RigidBody2D::new_ellipse(
            [0.5, 0.5],
            [0.0, 0.0],
            0.0,
            0.0,
            [0.08, 0.04],
            7850.0,
            998.0,
            [0.0, 0.0],
        )
        .unwrap();
        let inertia = ellipse.moment_of_inertia();
        let grid = Grid2D::square(1.0, 32).unwrap();
        let region = ellipse.region(&grid);
        let added = ellipse.rotational_added_inertia(998.0, &region, &grid);
        let dt = 1.0e-4;
        // Positive fluid angular momentum means the fluid pushed the body the
        // other way.
        let step = ellipse
            .advance(dt, [0.0, 0.0], 1.0e-6, 0.0, added, None)
            .unwrap();
        let expected_torque = -1.0e-6 / dt;
        let expected_omega = expected_torque * dt / ellipse.carried_inertia(added);
        assert!(ellipse.carried_inertia(added) > inertia);
        assert!((step.torque - expected_torque).abs() < 1e-12);
        assert!((step.angular_velocity - expected_omega).abs() < 1e-18);
        assert!(step.angle.abs() > 0.0);
    }

    #[test]
    fn a_declared_external_force_accelerates_the_body_and_is_reported() {
        let mut ball =
            RigidBody2D::new([0.5, 0.5], [0.0, 0.0], 0.0, 0.05, 998.0, 998.0, [0.0, 0.0]).unwrap();
        assert!(!ball.released(), "a body with no force is held");
        ball.external_force = [0.3, -0.4];
        assert!(
            ball.released(),
            "a declared external force releases the body"
        );
        let dt = 1.0e-3;
        let step = ball.advance(dt, [0.0, 0.0], 0.0, 0.0, 0.0, None).unwrap();
        assert_eq!(step.force, [0.3, -0.4]);
        assert_eq!(ball.force, [0.3, -0.4]);
        let expected = [0.3 / ball.mass() * dt, -0.4 / ball.mass() * dt];
        assert!((step.velocity[0] - expected[0]).abs() < 1e-15);
        assert!((step.velocity[1] - expected[1]).abs() < 1e-15);
        assert!(step.centre[0] > 0.5 && step.centre[1] < 0.5);
        assert_eq!(step.torque, 0.0);
    }

    #[test]
    fn pressure_impulse_and_moment_reach_the_body_force_and_torque() {
        let mut ball =
            RigidBody2D::new([0.5, 0.5], [0.0, 0.0], 0.0, 0.05, 998.0, 998.0, [0.0, 0.0]).unwrap();
        let dt = 1.0e-3;
        // Fluid impulse: 20 kg m/s upward (reaction on the body downward).
        // Pressure impulse: 0.3 N·s upward; moments: fluid +1e-6, pressure
        // +2e-6 kg m²/s, so the net torque is +1e-3 N·m.
        let step = ball
            .advance_with_pressure(dt, [0.0, 20.0], [0.0, 0.3], 1.0e-6, 2.0e-6, 0.0, 0.0, None)
            .unwrap();
        assert!((step.force[0]).abs() < 1e-15);
        assert!(
            (step.force[1] - (0.3 - 20.0) / dt).abs() < 1e-9,
            "{:?}",
            step.force
        );
        assert!((step.torque - 1.0e-3).abs() < 1e-12, "{}", step.torque);
        assert!(step.velocity[1] < 0.0);
        let no_pressure =
            RigidBody2D::new([0.5, 0.5], [0.0, 0.0], 0.0, 0.05, 998.0, 998.0, [0.0, 0.0])
                .unwrap()
                .advance(dt, [0.0, 20.0], 1.0e-6, 0.0, 0.0, None)
                .unwrap();
        assert!(
            step.velocity[1] > no_pressure.velocity[1],
            "an upward pressure impulse must reduce the downward acceleration"
        );
    }
}
