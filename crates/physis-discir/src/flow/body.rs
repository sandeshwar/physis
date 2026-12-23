//! Rigid-body translation in the coupled flow.
//!
//! The immersed body is a disk of radius `a`, density `ρ_s` and mass
//! `m = ρ_s π a²` (a unit-thick two-dimensional domain). Its motion is driven by
//! the reaction to the Brinkman penalization,
//!
//! ```text
//! m dv/dt = -∫_body ρ (v_s - v)/η dV + (ρ_s - ρ_f) π a² g,
//! ```
//!
//! where the volume integral is the discrete momentum sink the penalization
//! already books as [`FlowImpulse::drag`](super::FlowImpulse). Every face that
//! touches the body contributes its own control volume, so the sum is a
//! flux-weighted integral over the immersed interface rather than a centroid
//! average. By the momentum balance of the penalized region that integral is the
//! total hydrodynamic force (pressure plus viscous) the fluid exerts on the
//! body; the second term adds the body's weight against the displaced fluid
//! (Archimedes). At rest in still fluid both terms vanish, which is what makes a
//! neutrally buoyant body stay put.
//!
//! The velocity and the position are advanced with the flow's own step,
//! `v ← v + a dt`, `x ← x + ½ (v_old + v) dt`, and the body's [`Region`] is
//! re-rasterised each step. Rotation is *not* integrated: the torque is measured
//! and reported, but `ω` stays at its declared value.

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

/// A circular rigid body translating through the flow grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody2D {
    /// Centre in metres.
    pub centre: [f64; 2],
    /// Centre velocity in m/s.
    pub velocity: [f64; 2],
    /// Angular velocity in rad/s. Measured but not integrated.
    pub angular_velocity: f64,
    /// Radius in metres.
    pub radius: f64,
    /// Solid density in kg/m³.
    pub density: f64,
    /// Density of the surrounding fluid in kg/m³.
    pub fluid_density: f64,
    /// Gravitational acceleration in m/s²; zero leaves only the fluid traction.
    pub gravity: [f64; 2],
    /// Net force on the body in N (per metre of depth).
    pub force: [f64; 2],
    /// Net torque about the centre in N·m.
    pub torque: f64,
    /// Path length travelled since the start, in metres.
    pub travelled: f64,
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
    /// Impulse the tank wall delivered to the body over the step, kg·m/s.
    pub wall_impulse: [f64; 2],
}

impl RigidBody2D {
    /// Builds a body from its declared state.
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
        if !(radius.is_finite() && radius > 0.0) {
            return Err(BodyError::InvalidRadius);
        }
        if !(density.is_finite() && density > 0.0) {
            return Err(BodyError::InvalidDensity);
        }
        Ok(Self {
            centre,
            velocity,
            angular_velocity,
            radius,
            density,
            fluid_density,
            gravity,
            force: [0.0; 2],
            torque: 0.0,
            travelled: 0.0,
        })
    }

    /// Cross-sectional area in m² (the volume per metre of depth).
    pub fn area(&self) -> f64 {
        PI * self.radius * self.radius
    }

    /// Mass in kg per metre of depth.
    pub fn mass(&self) -> f64 {
        self.density * self.area()
    }

    /// Moment of inertia `½ m a²` about the centre, kg·m².
    pub fn moment_of_inertia(&self) -> f64 {
        0.5 * self.mass() * self.radius * self.radius
    }

    /// The cells the body currently covers on `grid`.
    pub fn region(&self, grid: &Grid2D) -> Region {
        Region::disk(grid, self.centre, self.radius)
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

    /// Advances the body by `dt`, given the fluid impulse the penalization
    /// removed over the step and its first moment about the centre.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse::drag`]); the reaction on the body is its negative.
    /// `fluid_moment` is the same quantity's angular momentum about the centre.
    /// `domain` confines the body to the tank: when the centre reaches a wall it
    /// is held there and the outward velocity component is removed (inelastic
    /// contact), so a body resting on the floor is simulated rather than lost.
    /// `added_mass` is the displaced-fluid mass the penalty must accelerate with
    /// the body; the partitioned explicit coupling is only stable when the body
    /// carries it.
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
        domain: Option<&Grid2D>,
    ) -> Result<BodyStep, BodyError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(BodyError::InvalidStep);
        }
        let mass = self.mass();
        let effective_mass = mass + added_mass.max(0.0);
        let net_weight = (self.density - self.fluid_density) * self.area();
        let force = [
            -fluid_impulse[0] / dt + net_weight * self.gravity[0],
            -fluid_impulse[1] / dt + net_weight * self.gravity[1],
        ];
        let torque = -fluid_moment / dt;
        let acceleration = [force[0] / effective_mass, force[1] / effective_mass];
        let previous = self.velocity;
        let mut velocity = [
            previous[0] + acceleration[0] * dt,
            previous[1] + acceleration[1] * dt,
        ];
        let free_velocity = velocity;
        let mut centre = [
            self.centre[0] + 0.5 * (previous[0] + velocity[0]) * dt,
            self.centre[1] + 0.5 * (previous[1] + velocity[1]) * dt,
        ];
        if let Some(grid) = domain {
            let [x0, y0] = grid.origin();
            let x1 = x0 + grid.dx() * grid.nx() as f64;
            let y1 = y0 + grid.dy() * grid.ny() as f64;
            let (lo_x, hi_x) = (x0 + self.radius, x1 - self.radius);
            let (lo_y, hi_y) = (y0 + self.radius, y1 - self.radius);
            if lo_x > hi_x || lo_y > hi_y {
                return Err(BodyError::OutsideDomain { centre });
            }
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
            && force[1].is_finite())
        {
            return Err(BodyError::NonFiniteState);
        }
        let dx = centre[0] - self.centre[0];
        let dy = centre[1] - self.centre[1];
        let displacement = dx.hypot(dy);
        let wall_impulse = [
            mass * (velocity[0] - free_velocity[0]),
            mass * (velocity[1] - free_velocity[1]),
        ];
        self.velocity = velocity;
        self.centre = centre;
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
            wall_impulse,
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
        let step = ball.advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, None).unwrap();
        assert_eq!(step.velocity, [0.0, 0.0]);
        assert_eq!(step.centre, [0.5, 0.5]);
        assert_eq!(step.travelled, 0.0);
    }

    #[test]
    fn dense_body_falls_and_light_body_rises() {
        let mut heavy = body();
        let step = heavy.advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, None).unwrap();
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
        let step = light.advance(1.0e-3, [0.0, 0.0], 0.0, 0.0, None).unwrap();
        assert!(step.velocity[1] > 0.0, "{step:?}");
    }

    #[test]
    fn the_penalty_reaction_opposes_the_fluid_impulse() {
        let mut ball = body();
        // The fluid gained 20 kg·m/s downward (negative y); the reaction pushes
        // the body up by 2000 N, beating its 528 N net weight.
        let step = ball.advance(1.0e-2, [0.0, -20.0], 0.0, 0.0, None).unwrap();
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
}
