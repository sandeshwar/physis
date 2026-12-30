//! Rigid-sphere translation in the coupled three-dimensional flow.
//!
//! The immersed body is a sphere of radius `a`, density `ρ_s` and mass
//! `m = ρ_s · 4/3 π a³`. Its translation is driven by the reaction to the
//! Brinkman penalization plus the pressure force the projection delivers to the
//! body volume,
//!
//! ```text
//! m dv/dt = -∫_body ρ (v_s - v)/η dV - F_pressure + (ρ_s - ρ_f) · 4/3 π a³ · g,
//! ```
//!
//! where the volume integral is the face-weighted momentum sink the flow step
//! books as [`FlowImpulse3D::drag`](super::FlowImpulse3D). Every face that
//! touches a body cell contributes its own control volume, so the sum is the
//! discrete Brinkman traction; the pressure projection leaves the body faces at
//! their penalized value, so the pressure force on the sphere is the separate
//! impulse reported as [`FlowStep3D::body_pressure_impulse`](super::FlowStep3D)
//! (with the force on the body equal to its negative). Together they are the
//! hydrodynamic force the fluid exerts on the sphere, plus any declared
//! external force [`RigidBody3D::external_force`]. A uniform interface traction
//! `t` on the sphere's surface enters as that force, `F = t ∮ dA = t · 4πa²` for
//! a sphere, and has zero moment about the centre, so it adds no torque. At
//! rest in still fluid both terms vanish, which is what makes a neutrally
//! buoyant sphere stay put. Passing the pressure term is opt-in through
//! [`RigidBody3D::advance_with_pressure`]; [`RigidBody3D::advance`] keeps the
//! older penalty-only coupling for callers that already add pressure
//! explicitly.
//!
//! The sphere's velocity, centre and [`Region3D`] are advanced with the flow's
//! own step, `x ← x + ½ (v_old + v) dt`, and the mask is re-rasterised from the
//! new centre each step. The velocity change solves
//! `(m - ρ_f V + M) Δv = F dt + M Δv_last` exactly as in two dimensions: the
//! fluid inside the sphere comes off its own inertia, and the stabilising
//! `added_mass` `M` cancels against its lagged value.
//!
//! Rotation about the centre is integrated from the same face-weighted
//! interface integral: the angular momentum the penalization transferred to the
//! fluid, `ρ (after - before)` about the centre, is the torque impulse the
//! fluid delivered to the solid. The body is penalized toward the rigid-body
//! velocity field `v_s(x) = v + ω × (x - x_c)`, and the angular update uses the
//! sphere's inertia `I = 2/5 m a²` plus the rotational added inertia, mirroring
//! the 2D coupling. A rotating sphere's mask is unchanged by rotation, so the
//! region still depends only on the centre.
//!
//! [`Flow3DBody`] bundles the flow, the sphere and the re-rasterised region so
//! a caller (the CLI, later) can advance the coupled state with one call and
//! audit the body + fluid momentum every step.

use std::f64::consts::PI;

use crate::advection3d::CflControl3D;
use crate::field3d::Scalar3D;
use crate::grid3d::{Grid3D, Region3D};

use super::{FlowError3D, FlowStep3D, IncompressibleFlow3D, MomentumPrediction3D};

/// Why a rigid 3D body could not be built or advanced.
#[derive(Clone, Debug, PartialEq)]
pub enum BodyError3D {
    /// The radius must be positive and finite.
    InvalidRadius,
    /// The density must be positive and finite.
    InvalidDensity,
    /// The step was not positive and finite.
    InvalidStep,
    /// The sphere's centre has left the domain box.
    OutsideDomain {
        /// Centre in metres.
        centre: [f64; 3],
    },
    /// The sphere no longer covers a cell of the grid.
    EmptyRegion {
        /// Centre in metres.
        centre: [f64; 3],
        /// Radius in metres.
        radius: f64,
    },
    /// The force or velocity became non-finite.
    NonFiniteState,
}

impl std::fmt::Display for BodyError3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BodyError3D::InvalidRadius => write!(f, "the body radius must be positive and finite"),
            BodyError3D::InvalidDensity => {
                write!(f, "the body density must be positive and finite")
            }
            BodyError3D::InvalidStep => write!(f, "the body step must be positive and finite"),
            BodyError3D::OutsideDomain { centre } => write!(
                f,
                "the body centre ({:.4}, {:.4}, {:.4}) m has left the flow domain; stop the run \
                 instead of simulating an empty tank",
                centre[0], centre[1], centre[2]
            ),
            BodyError3D::EmptyRegion { centre, radius } => write!(
                f,
                "the body (radius {radius:.4} m at ({:.4}, {:.4}, {:.4}) m) covers no grid cell",
                centre[0], centre[1], centre[2]
            ),
            BodyError3D::NonFiniteState => {
                write!(f, "the body force or velocity is not finite")
            }
        }
    }
}

impl std::error::Error for BodyError3D {}

/// A rigid sphere translating through the 3D flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody3D {
    /// Centre in metres.
    pub centre: [f64; 3],
    /// Centre velocity in m/s.
    pub velocity: [f64; 3],
    /// Angular velocity about the centre in rad/s.
    pub angular_velocity: [f64; 3],
    /// Sphere radius in metres.
    pub radius: f64,
    /// Solid density in kg/m³.
    pub density: f64,
    /// Density of the surrounding fluid in kg/m³.
    pub fluid_density: f64,
    /// Gravitational acceleration in m/s²; zero leaves only the fluid traction.
    pub gravity: [f64; 3],
    /// Declared external force in N, such as a uniform interface traction
    /// integrated over the sphere surface; zero when none is declared.
    pub external_force: [f64; 3],
    /// Net force on the sphere in N.
    pub force: [f64; 3],
    /// Net torque about the centre in N·m.
    pub torque: [f64; 3],
    /// Path length travelled since the start, in metres.
    pub travelled: f64,
    /// Velocity change over the last step, m/s; zero on an axis held by a
    /// wall. It carries the added-mass term of the next step.
    pub last_velocity_change: [f64; 3],
    /// Angular velocity change over the last step, rad/s.
    pub last_angular_velocity_change: [f64; 3],
}

/// Diagnostics from one [`RigidBody3D::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyStep3D {
    /// Net force on the slice, N.
    pub force: [f64; 3],
    /// Measured torque about the centre, N·m.
    pub torque: [f64; 3],
    /// Distance moved over the step, m.
    pub displacement: f64,
    /// Accumulated path length, m.
    pub travelled: f64,
    /// Velocity after the step, m/s.
    pub velocity: [f64; 3],
    /// Angular velocity after the step, rad/s.
    pub angular_velocity: [f64; 3],
    /// Centre after the step, m.
    pub centre: [f64; 3],
    /// Impulse the tank wall delivered to the body over the step, kg·m/s.
    pub wall_impulse: [f64; 3],
    /// Lagged added-mass impulse `added_mass * last_velocity_change` the
    /// step applied, kg·m/s. A momentum audit counts it with the impulses.
    pub lagged_impulse: [f64; 3],
    /// Its rotational counterpart, kg·m²/s.
    pub lagged_angular_impulse: [f64; 3],
}

impl RigidBody3D {
    /// Builds a sphere from its declared state.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive radius or density.
    pub fn new(
        centre: [f64; 3],
        velocity: [f64; 3],
        radius: f64,
        density: f64,
        fluid_density: f64,
        gravity: [f64; 3],
    ) -> Result<Self, BodyError3D> {
        if !(radius.is_finite() && radius > 0.0) {
            return Err(BodyError3D::InvalidRadius);
        }
        if !(density.is_finite() && density > 0.0) {
            return Err(BodyError3D::InvalidDensity);
        }
        Ok(Self {
            centre,
            velocity,
            angular_velocity: [0.0; 3],
            radius,
            density,
            fluid_density,
            gravity,
            external_force: [0.0; 3],
            force: [0.0; 3],
            torque: [0.0; 3],
            travelled: 0.0,
            last_velocity_change: [0.0; 3],
            last_angular_velocity_change: [0.0; 3],
        })
    }

    /// Volume of the sphere in m³.
    pub fn volume(&self) -> f64 {
        4.0 * PI * self.radius.powi(3) / 3.0
    }

    /// Mass of the sphere in kg.
    pub fn mass(&self) -> f64 {
        self.density * self.volume()
    }

    /// Mass moment of inertia `2/5 m a²` about the centre, kg·m².
    pub fn moment_of_inertia(&self) -> f64 {
        0.4 * self.mass() * self.radius * self.radius
    }

    /// Rotational added inertia about the centre, kg·m²: four times the
    /// discrete moment of inertia of the displaced fluid, mirroring the
    /// translational `4 ρ_f V` added mass and the 2D coupling.
    ///
    /// The explicit partitioned coupling is only stable when the body carries
    /// the inertia the penalty has to swing in one step; the factor of four
    /// gives the same margin as the translational term.
    pub fn rotational_added_inertia(
        &self,
        fluid_density: f64,
        region: &Region3D,
        grid: &Grid3D,
    ) -> f64 {
        let mut inertia = 0.0;
        for (i, j, k) in region.cells() {
            let [x, y, z] = grid.cell_center(i, j, k);
            let dx = x - self.centre[0];
            let dy = y - self.centre[1];
            let dz = z - self.centre[2];
            inertia += (dx * dx + dy * dy + dz * dz) * grid.volume();
        }
        4.0 * fluid_density * inertia
    }

    /// The cells the sphere currently covers on `grid`.
    pub fn region(&self, grid: &Grid3D) -> Region3D {
        Region3D::sphere(grid, self.centre, self.radius)
    }

    /// Whether the centre still lies inside the domain box.
    pub fn within(&self, grid: &Grid3D) -> bool {
        let [x0, y0, z0] = grid.origin();
        let x1 = x0 + grid.dx() * grid.nx() as f64;
        let y1 = y0 + grid.dy() * grid.ny() as f64;
        let z1 = z0 + grid.dz() * grid.nz() as f64;
        let [x, y, z] = self.centre;
        x >= x0 && x <= x1 && y >= y0 && y <= y1 && z >= z0 && z <= z1
    }

    /// Whether gravity acts on the body at all.
    pub fn gravity_active(&self) -> bool {
        self.gravity != [0.0; 3]
    }

    /// Whether the body is released rather than held: a declared gravity, a
    /// declared external force or initial velocity/angular velocity integrates
    /// its motion.
    pub fn released(&self) -> bool {
        self.gravity_active()
            || self.external_force != [0.0; 3]
            || self.velocity != [0.0; 3]
            || self.angular_velocity != [0.0; 3]
    }

    /// Translational added mass, kg: four times the displaced fluid's discrete
    /// mass, mirroring the 2D coupling.
    pub fn added_mass(&self, fluid_density: f64, region: &Region3D, grid: &Grid3D) -> f64 {
        4.0 * fluid_density * region.volume(grid)
    }

    /// The mass the body equation steps: `m - ρ_f V + added_mass`.
    ///
    /// The penalty impulse already includes accelerating the fluid cells
    /// inside the body, so their inertia `ρ_f V` comes off the solid's, and
    /// the stabilising `added_mass` is cancelled by the lagged term. With no
    /// added mass there is no coupled fluid and this is just `m`.
    pub fn carried_mass(&self, added_mass: f64) -> f64 {
        let added = added_mass.max(0.0);
        self.mass() - (self.fluid_density * self.volume()).min(added) + added
    }

    /// Rotational counterpart of [`Self::carried_mass`].
    pub fn carried_inertia(&self, added_inertia: f64) -> f64 {
        let added = added_inertia.max(0.0);
        let inside = self.moment_of_inertia() * self.fluid_density / self.density;
        self.moment_of_inertia() - inside.min(added) + added
    }

    /// Advances the body by `dt`, given the fluid impulse the penalization
    /// removed over the step and its angular impulse about the centre.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse3D::drag`]); the reaction on the body is its
    /// negative. `fluid_torque` is the angular impulse transferred to the
    /// fluid; the reaction torque drives the angular velocity. `domain`
    /// confines the body to the tank: when the centre reaches a wall it is held
    /// there and the outward velocity component is removed (inelastic contact).
    /// `added_mass` is the stabilising mass of the explicit partitioned
    /// coupling and `added_inertia` its rotational counterpart
    /// ([`Self::rotational_added_inertia`]). Each is added on the new step and
    /// taken off again with the last one; see [`Self::carried_mass`].
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, a state that becomes non-finite, or a body
    /// larger than the domain.
    pub fn advance(
        &mut self,
        dt: f64,
        fluid_impulse: [f64; 3],
        fluid_torque: [f64; 3],
        added_mass: f64,
        added_inertia: f64,
        domain: Option<&Grid3D>,
    ) -> Result<BodyStep3D, BodyError3D> {
        self.advance_with_pressure(
            dt,
            fluid_impulse,
            [0.0; 3],
            fluid_torque,
            [0.0; 3],
            added_mass,
            added_inertia,
            domain,
        )
    }

    /// Advances the body by `dt` with both the Brinkman reaction and the
    /// pressure impulse the projection delivered to the body volume.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse3D::drag`]); the reaction on the body is its
    /// negative. `pressure_impulse` is the momentum the pressure force
    /// delivered to the body, i.e. the negative of
    /// [`super::FlowStep3D::body_pressure_impulse`]; likewise
    /// `pressure_torque` is the negative of
    /// [`super::FlowStep3D::body_pressure_torque`]. `fluid_torque` is the
    /// angular impulse the penalty delivered to the fluid. The remaining
    /// arguments are as in [`Self::advance`].
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, a state that becomes non-finite, or a body
    /// larger than the domain.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_pressure(
        &mut self,
        dt: f64,
        fluid_impulse: [f64; 3],
        pressure_impulse: [f64; 3],
        fluid_torque: [f64; 3],
        pressure_torque: [f64; 3],
        added_mass: f64,
        added_inertia: f64,
        domain: Option<&Grid3D>,
    ) -> Result<BodyStep3D, BodyError3D> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(BodyError3D::InvalidStep);
        }
        let effective_mass = self.carried_mass(added_mass);
        let effective_inertia = self.carried_inertia(added_inertia);
        let lagged_impulse = scale3(self.last_velocity_change, added_mass.max(0.0));
        let lagged_angular_impulse =
            scale3(self.last_angular_velocity_change, added_inertia.max(0.0));
        let net_weight = (self.density - self.fluid_density) * self.volume();
        let mut force = [0.0; 3];
        let mut torque = [0.0; 3];
        for k in 0..3 {
            force[k] = (-fluid_impulse[k] + pressure_impulse[k]) / dt
                + net_weight * self.gravity[k]
                + self.external_force[k];
            torque[k] = (-fluid_torque[k] + pressure_torque[k]) / dt;
        }
        let previous = self.velocity;
        let mut velocity = [0.0; 3];
        for k in 0..3 {
            velocity[k] = previous[k] + (force[k] * dt + lagged_impulse[k]) / effective_mass;
        }
        let previous_omega = self.angular_velocity;
        let mut angular_velocity = [0.0; 3];
        for k in 0..3 {
            let raw = previous_omega[k]
                + (torque[k] * dt + lagged_angular_impulse[k]) / effective_inertia;
            // A symmetric body's torque is round-off (`~1e-19 N·m`); do not
            // seed that noise back into the flow as a spinning boundary.
            angular_velocity[k] = if raw.abs() < 1.0e-16 { 0.0 } else { raw };
        }
        let free_velocity = velocity;
        let mut centre = [0.0; 3];
        for k in 0..3 {
            centre[k] = self.centre[k] + 0.5 * (previous[k] + velocity[k]) * dt;
        }
        let mut contact = [false; 3];
        if let Some(grid) = domain {
            let [x0, y0, z0] = grid.origin();
            let x1 = x0 + grid.dx() * grid.nx() as f64;
            let y1 = y0 + grid.dy() * grid.ny() as f64;
            let z1 = z0 + grid.dz() * grid.nz() as f64;
            let limits = [
                (x0 + self.radius, x1 - self.radius),
                (y0 + self.radius, y1 - self.radius),
                (z0 + self.radius, z1 - self.radius),
            ];
            for (axis, (lo, hi)) in limits.into_iter().enumerate() {
                if lo > hi {
                    return Err(BodyError3D::OutsideDomain { centre });
                }
                contact[axis] = centre[axis] < lo || centre[axis] > hi;
                if centre[axis] < lo {
                    centre[axis] = lo;
                    velocity[axis] = velocity[axis].max(0.0);
                } else if centre[axis] > hi {
                    centre[axis] = hi;
                    velocity[axis] = velocity[axis].min(0.0);
                }
            }
        }
        if !(velocity.iter().all(|v| v.is_finite())
            && centre.iter().all(|c| c.is_finite())
            && force.iter().all(|f| f.is_finite())
            && torque.iter().all(|t| t.is_finite())
            && angular_velocity.iter().all(|w| w.is_finite()))
        {
            return Err(BodyError3D::NonFiniteState);
        }
        let displacement_squared: f64 = centre
            .iter()
            .zip(self.centre)
            .map(|(new, old)| (new - old).powi(2))
            .sum();
        let displacement = displacement_squared.sqrt();
        let mut wall_impulse = [0.0; 3];
        for (k, impulse) in wall_impulse.iter_mut().enumerate() {
            *impulse = effective_mass * (velocity[k] - free_velocity[k]);
        }
        // A wall stops the body and the fluid it drags; carrying that change
        // forward would bounce it off.
        self.last_velocity_change = std::array::from_fn(|axis| {
            if contact[axis] {
                0.0
            } else {
                velocity[axis] - previous[axis]
            }
        });
        self.last_angular_velocity_change =
            std::array::from_fn(|axis| angular_velocity[axis] - previous_omega[axis]);
        self.velocity = velocity;
        self.angular_velocity = angular_velocity;
        self.centre = centre;
        self.force = force;
        self.torque = torque;
        self.travelled += displacement;
        Ok(BodyStep3D {
            force,
            torque,
            displacement,
            travelled: self.travelled,
            velocity,
            angular_velocity,
            centre,
            wall_impulse,
            lagged_impulse,
            lagged_angular_impulse,
        })
    }
}

/// Diagnostics from one [`Flow3DBody::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flow3DBodyStep {
    /// The flow step that was taken.
    pub flow: FlowStep3D,
    /// The rigid-body update that followed it.
    pub body: BodyStep3D,
    /// Whether the re-rasterised mask differs from the previous step's.
    pub region_changed: bool,
    /// Unexplained change of body + fluid momentum over the step, kg·m/s.
    pub momentum_residual: [f64; 3],
    /// Momentum scale used for the relative residual, kg·m/s.
    pub momentum_scale: f64,
    /// Unexplained change of body + fluid angular momentum over the step,
    /// kg·m²/s.
    pub angular_residual: [f64; 3],
    /// Angular-momentum scale used for the relative residual, kg·m²/s.
    pub angular_scale: f64,
}

impl Flow3DBodyStep {
    /// Momentum residual magnitude relative to the largest momentum or impulse
    /// involved in the step.
    pub fn momentum_residual_relative(&self) -> f64 {
        let residual = self.momentum_residual[0]
            .hypot(self.momentum_residual[1])
            .hypot(self.momentum_residual[2]);
        residual / self.momentum_scale.max(f64::MIN_POSITIVE)
    }

    /// Angular-momentum residual magnitude relative to the largest angular
    /// momentum or impulse involved in the step.
    pub fn angular_residual_relative(&self) -> f64 {
        let residual = self.angular_residual[0]
            .hypot(self.angular_residual[1])
            .hypot(self.angular_residual[2]);
        residual / self.angular_scale.max(f64::MIN_POSITIVE)
    }
}

/// Summary of [`Flow3DBody::run`].
#[derive(Clone, Debug)]
pub struct Flow3DBodyRun {
    /// Number of steps taken.
    pub steps: usize,
    /// Simulated time in seconds.
    pub time: f64,
    /// Final rigid-body state.
    pub body: RigidBody3D,
    /// Largest relative body + fluid momentum residual over the run.
    pub worst_momentum_residual: f64,
    /// Largest measured torque magnitude over the run, N·m.
    pub worst_torque: f64,
}

impl std::fmt::Display for Flow3DBodyRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "body: {} steps, {:.4} s, centre ({:.6}, {:.6}, {:.6}) m, velocity ({:.6e}, {:.6e}, {:.6e}) m/s, \
             angular velocity ({:.6e}, {:.6e}, {:.6e}) rad/s, \
             force ({:.6e}, {:.6e}, {:.6e}) N, travelled {:.6e} m, \
             worst momentum residual {:.2e}, worst torque {:.2e} N·m",
            self.steps,
            self.time,
            self.body.centre[0],
            self.body.centre[1],
            self.body.centre[2],
            self.body.velocity[0],
            self.body.velocity[1],
            self.body.velocity[2],
            self.body.angular_velocity[0],
            self.body.angular_velocity[1],
            self.body.angular_velocity[2],
            self.body.force[0],
            self.body.force[1],
            self.body.force[2],
            self.body.travelled,
            self.worst_momentum_residual,
            self.worst_torque,
        )
    }
}

/// Why a coupled 3D body run could not be advanced.
#[derive(Clone, Debug, PartialEq)]
pub enum Flow3DBodyError {
    /// The underlying flow solver refused the step.
    Flow(FlowError3D),
    /// The rigid body refused the update.
    Body(BodyError3D),
}

impl std::fmt::Display for Flow3DBodyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Flow3DBodyError::Flow(error) => write!(f, "{error}"),
            Flow3DBodyError::Body(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for Flow3DBodyError {}

impl From<FlowError3D> for Flow3DBodyError {
    fn from(error: FlowError3D) -> Self {
        Flow3DBodyError::Flow(error)
    }
}

impl From<BodyError3D> for Flow3DBodyError {
    fn from(error: BodyError3D) -> Self {
        Flow3DBodyError::Body(error)
    }
}

/// Saved pre-projection state for a device-projected coupled 3D body step.
///
/// Produced by [`Flow3DBody::stage_for_device_projection_flow`] and consumed
/// by [`Flow3DBody::finish_device_projection`]. The staged [`FlowStep3D`] holds
/// the pre-projection diagnostics; the caller runs the device projector on the
/// flow, updates the staged step's projection diagnostics, reconstructs the
/// pressure response with
/// [`IncompressibleFlow3D::body_pressure_response_from_potential`], and passes
/// both to the finish method.
#[derive(Clone, Debug)]
pub struct Flow3DBodyStage {
    /// Staged flow step before the external pressure projection.
    pub flow: FlowStep3D,
    region_before: Region3D,
    added_mass: f64,
    added_inertia: f64,
    carried_mass: f64,
    carried_inertia: f64,
    total_before: [f64; 3],
    total_angular_before: [f64; 3],
}

/// A rigid sphere coupled to an [`IncompressibleFlow3D`].
///
/// The flow configuration must carry a [`Brinkman3D`](super::Brinkman3D)
/// penalty; the driver sets the penalty velocity and pivot from the body each
/// step, advances the flow, translates the sphere from the penalty reaction,
/// and re-rasterises the [`Region3D`] mask.
#[derive(Clone, Debug)]
pub struct Flow3DBody {
    grid: Grid3D,
    flow: IncompressibleFlow3D,
    body: RigidBody3D,
    region: Region3D,
}

impl Flow3DBody {
    /// Builds the coupled state from a grid, a flow configuration and a body.
    ///
    /// # Errors
    ///
    /// Rejects an invalid flow configuration or a sphere that covers no cell.
    pub fn new(
        grid: Grid3D,
        config: super::FlowConfig3D,
        body: RigidBody3D,
    ) -> Result<Self, Flow3DBodyError> {
        let region = body.region(&grid);
        if region.is_empty() {
            return Err(BodyError3D::EmptyRegion {
                centre: body.centre,
                radius: body.radius,
            }
            .into());
        }
        let mut flow = IncompressibleFlow3D::new(grid.clone(), config)?;
        flow.set_body_velocity(body.velocity);
        flow.set_body_angular_velocity(body.angular_velocity);
        flow.set_body_pivot(body.centre);
        let mut coupled = Self {
            grid,
            flow,
            body,
            region,
        };
        coupled.impose_body_velocity();
        Ok(coupled)
    }

    /// Makes the fluid cells inside a released body move with it. Call this
    /// again after overwriting the velocity field; a held body is left alone.
    pub fn impose_body_velocity(&mut self) {
        if self.body.released() {
            self.flow.impose_body_velocity(&self.region);
        }
    }

    /// The grid the flow and body live on.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// The underlying flow solver.
    pub fn flow(&self) -> &IncompressibleFlow3D {
        &self.flow
    }

    /// The underlying flow solver, mutably.
    pub fn flow_mut(&mut self) -> &mut IncompressibleFlow3D {
        &mut self.flow
    }

    /// The rigid sphere.
    pub fn body(&self) -> &RigidBody3D {
        &self.body
    }

    /// The sphere's current rasterised region.
    pub fn region(&self) -> &Region3D {
        &self.region
    }

    /// Simulated time in seconds.
    pub fn time(&self) -> f64 {
        self.flow.time()
    }

    /// Pushes the body's current velocity, rotation and pivot into the flow
    /// configuration.
    ///
    /// Call this before computing an off-device momentum prediction so the
    /// Brinkman penalty targets the body's current rigid-body motion.
    ///
    /// # Errors
    ///
    /// Rejects a body whose centre has left the domain.
    pub fn stage_body(&mut self) -> Result<(), Flow3DBodyError> {
        if !self.body.within(&self.grid) {
            return Err(BodyError3D::OutsideDomain {
                centre: self.body.centre,
            }
            .into());
        }
        self.flow.set_body_velocity(self.body.velocity);
        self.flow
            .set_body_angular_velocity(self.body.angular_velocity);
        self.flow.set_body_pivot(self.body.centre);
        Ok(())
    }

    /// Advances the coupled flow and sphere by one step.
    ///
    /// `temperature` is required when buoyancy is configured. The step length
    /// is clamped by the flow's CFL control; the sphere's own motion is kept
    /// stable by the translational and rotational added inertia.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step, a missing temperature, or a body that leaves
    /// the domain.
    pub fn step(
        &mut self,
        cfl: &CflControl3D,
        dt_requested: f64,
        temperature: Option<&Scalar3D>,
    ) -> Result<Flow3DBodyStep, Flow3DBodyError> {
        self.stage_body()?;
        let prediction =
            self.flow
                .predict_velocity(cfl, dt_requested, temperature, Some(&self.region))?;
        self.step_with_prediction(cfl, dt_requested, temperature, prediction)
    }

    /// Advances the coupled flow and sphere from an off-device momentum
    /// prediction.
    ///
    /// The body reaction, re-rasterisation and momentum audits are identical to
    /// [`Self::step`]; only the flow's predictor is supplied by the caller.
    /// Stage the body with [`Self::stage_body`] before computing the
    /// prediction so the penalty targets the current rigid-body motion.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step, a missing temperature, or a body that leaves
    /// the domain.
    pub fn step_with_prediction(
        &mut self,
        cfl: &CflControl3D,
        dt_requested: f64,
        temperature: Option<&Scalar3D>,
        prediction: MomentumPrediction3D,
    ) -> Result<Flow3DBodyStep, Flow3DBodyError> {
        self.advance_with_flow_step(|flow, region| {
            flow.step_from_prediction(cfl, dt_requested, prediction, temperature, Some(region))
        })
    }

    /// Stage the momentum and sphere update for an external projector.
    /// Project the predicted flow against the pre-step body region before
    /// using its velocity or recording final pressure and momentum metrics.
    pub fn stage_for_device_projection(
        &mut self,
        cfl: &CflControl3D,
        prediction: MomentumPrediction3D,
    ) -> Result<Flow3DBodyStep, Flow3DBodyError> {
        self.advance_with_flow_step(|flow, _| flow.stage_for_device_projection(cfl, prediction))
    }

    fn advance_with_flow_step(
        &mut self,
        advance: impl FnOnce(&mut IncompressibleFlow3D, &Region3D) -> Result<FlowStep3D, FlowError3D>,
    ) -> Result<Flow3DBodyStep, Flow3DBodyError> {
        let stage = self.begin_stage(advance)?;
        let pressure_impulse = stage.flow.body_pressure_impulse;
        let pressure_torque = stage.flow.body_pressure_torque;
        self.finish_device_projection(stage, pressure_impulse, pressure_torque)
    }

    /// Stages the flow half of a device-projected coupled step without
    /// advancing the body.
    ///
    /// The caller computes the momentum prediction (typically on the device),
    /// runs the pressure projection, updates the staged step's projection
    /// diagnostics, reconstructs the pressure response with
    /// [`IncompressibleFlow3D::body_pressure_response_from_potential`], and then
    /// calls [`Self::finish_device_projection`]. Keeping the body advance in
    /// the finish step lets the reconstructed pressure impulse and torque drive
    /// the body exactly as on the host.
    ///
    /// # Errors
    ///
    /// Rejects a body that has left the domain or an invalid staged prediction.
    pub fn stage_for_device_projection_flow(
        &mut self,
        cfl: &CflControl3D,
        prediction: MomentumPrediction3D,
    ) -> Result<Flow3DBodyStage, Flow3DBodyError> {
        self.begin_stage(|flow, _| flow.stage_for_device_projection(cfl, prediction))
    }

    /// Advances the body and closes the coupled audits after an external
    /// projector has updated the flow staged by
    /// [`Self::stage_for_device_projection_flow`].
    ///
    /// `body_pressure_impulse` and `body_pressure_torque` use the field
    /// convention of [`FlowStep3D::body_pressure_impulse`] and
    /// [`FlowStep3D::body_pressure_torque`]: the momentum delivered to the body
    /// is their negative. They are recorded on the returned flow step and
    /// included in the body force, body torque and both coupled audits.
    ///
    /// # Errors
    ///
    /// Rejects a body that leaves the domain or a non-finite body update.
    pub fn finish_device_projection(
        &mut self,
        mut stage: Flow3DBodyStage,
        body_pressure_impulse: [f64; 3],
        body_pressure_torque: [f64; 3],
    ) -> Result<Flow3DBodyStep, Flow3DBodyError> {
        stage.flow.body_pressure_impulse = body_pressure_impulse;
        stage.flow.body_pressure_torque = body_pressure_torque;
        let flow_step = stage.flow;
        let pressure_impulse = scale3(flow_step.body_pressure_impulse, -1.0);
        let pressure_torque = scale3(flow_step.body_pressure_torque, -1.0);
        let body_step = self.body.advance_with_pressure(
            flow_step.dt,
            flow_step.impulse.drag,
            pressure_impulse,
            flow_step.penalty_torque,
            pressure_torque,
            stage.added_mass,
            stage.added_inertia,
            Some(&self.grid),
        )?;

        let next_region = self.body.region(&self.grid);
        if next_region.is_empty() {
            return Err(BodyError3D::EmptyRegion {
                centre: self.body.centre,
                radius: self.body.radius,
            }
            .into());
        }
        let region_changed = next_region != stage.region_before;
        self.region = next_region;

        let fluid_after = self.flow.momentum();
        let body_after = scale3(self.body.velocity, stage.carried_mass);
        let total_after = add3(fluid_after, body_after);

        let net_weight = (self.body.density - self.body.fluid_density) * self.body.volume();
        let mut expected = [0.0; 3];
        for term in [
            flow_step.impulse.advective,
            flow_step.impulse.viscous,
            flow_step.impulse.pressure,
            flow_step.impulse.body,
            flow_step.impulse.buoyancy,
            scale3(self.body.gravity, net_weight * flow_step.dt),
            scale3(self.body.external_force, flow_step.dt),
            pressure_impulse,
            body_step.wall_impulse,
            body_step.lagged_impulse,
            scale3(
                [
                    flow_step.inflow[0] - flow_step.outflow[0],
                    flow_step.inflow[1] - flow_step.outflow[1],
                    flow_step.inflow[2] - flow_step.outflow[2],
                ],
                1.0,
            ),
        ] {
            for k in 0..3 {
                expected[k] += term[k];
            }
        }
        let mut momentum_residual = [0.0; 3];
        for k in 0..3 {
            momentum_residual[k] = total_after[k] - stage.total_before[k] - expected[k];
        }
        let momentum_scale = magnitude3(stage.total_before)
            .max(magnitude3(total_after))
            .max(magnitude3(expected))
            .max(magnitude3(body_step.wall_impulse));

        let fluid_angular_after = self.flow.angular_momentum();
        let body_angular_after = scale3(self.body.angular_velocity, stage.carried_inertia);
        let total_angular_after = add3(fluid_angular_after, body_angular_after);
        let angular = flow_step.angular_impulse;
        let boundary_angular = add3(angular.inflow, scale3(angular.outflow, -1.0));
        let mut expected_angular = [0.0; 3];
        for term in [
            angular.advective,
            angular.viscous,
            angular.pressure,
            angular.body,
            angular.buoyancy,
            boundary_angular,
            angular.enforcement,
            pressure_torque,
            body_step.lagged_angular_impulse,
        ] {
            for k in 0..3 {
                expected_angular[k] += term[k];
            }
        }
        let mut angular_residual = [0.0; 3];
        for k in 0..3 {
            angular_residual[k] =
                total_angular_after[k] - stage.total_angular_before[k] - expected_angular[k];
        }
        let angular_scale = magnitude3(stage.total_angular_before)
            .max(magnitude3(total_angular_after))
            .max(magnitude3(expected_angular));

        Ok(Flow3DBodyStep {
            flow: flow_step,
            body: body_step,
            region_changed,
            momentum_residual,
            momentum_scale,
            angular_residual,
            angular_scale,
        })
    }

    fn begin_stage(
        &mut self,
        advance: impl FnOnce(&mut IncompressibleFlow3D, &Region3D) -> Result<FlowStep3D, FlowError3D>,
    ) -> Result<Flow3DBodyStage, Flow3DBodyError> {
        self.stage_body()?;
        let density = self.flow.config().density;
        let added_mass = self.body.added_mass(density, &self.region, &self.grid);
        let added_inertia = self
            .body
            .rotational_added_inertia(density, &self.region, &self.grid);
        let carried_mass = self.body.carried_mass(added_mass);
        let carried_inertia = self.body.carried_inertia(added_inertia);
        let region_before = self.region.clone();
        let fluid_before = self.flow.momentum();
        let total_before = add3(fluid_before, scale3(self.body.velocity, carried_mass));
        let fluid_angular_before = self.flow.angular_momentum();
        let total_angular_before = add3(
            fluid_angular_before,
            scale3(self.body.angular_velocity, carried_inertia),
        );
        let flow = advance(&mut self.flow, &region_before)?;
        Ok(Flow3DBodyStage {
            flow,
            region_before,
            added_mass,
            added_inertia,
            carried_mass,
            carried_inertia,
            total_before,
            total_angular_before,
        })
    }

    /// Runs the coupled solve for `duration` with a constant time-step request.
    ///
    /// Buoyancy must be switched off, matching [`IncompressibleFlow3D::run`].
    ///
    /// # Errors
    ///
    /// Returns [`FlowError3D::MissingTemperature`] when buoyancy is enabled,
    /// or any error from [`Self::step`].
    pub fn run(
        &mut self,
        cfl: &CflControl3D,
        duration: f64,
        dt_requested: f64,
    ) -> Result<Flow3DBodyRun, Flow3DBodyError> {
        if self.flow.config().buoyancy.is_some() {
            return Err(FlowError3D::MissingTemperature.into());
        }
        let mut steps = 0usize;
        let mut worst_momentum_residual: f64 = 0.0;
        let mut worst_torque: f64 = 0.0;
        while self.flow.time() < duration - 1e-12 * duration.max(1.0) {
            let remaining = duration - self.flow.time();
            let step = self.step(cfl, dt_requested.min(remaining), None)?;
            worst_momentum_residual =
                worst_momentum_residual.max(step.momentum_residual_relative());
            worst_torque = worst_torque.max(magnitude3(step.body.torque));
            steps += 1;
        }
        Ok(Flow3DBodyRun {
            steps,
            time: self.flow.time(),
            body: self.body,
            worst_momentum_residual,
            worst_torque,
        })
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(v: [f64; 3], factor: f64) -> [f64; 3] {
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

fn magnitude3(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_external_force_accelerates_the_body_and_is_reported() {
        let mut ball =
            RigidBody3D::new([0.5, 0.5, 0.5], [0.0; 3], 0.05, 998.0, 998.0, [0.0; 3]).unwrap();
        assert!(!ball.released(), "a body with no force is held");
        ball.external_force = [0.3, -0.4, 0.5];
        assert!(
            ball.released(),
            "a declared external force releases the body"
        );
        let dt = 1.0e-3;
        let step = ball
            .advance(dt, [0.0; 3], [0.0; 3], 0.0, 0.0, None)
            .unwrap();
        assert_eq!(step.force, [0.3, -0.4, 0.5]);
        assert_eq!(ball.force, [0.3, -0.4, 0.5]);
        let mass = ball.mass();
        let expected = [0.3 / mass * dt, -0.4 / mass * dt, 0.5 / mass * dt];
        assert!((step.velocity[0] - expected[0]).abs() < 1e-15);
        assert!((step.velocity[1] - expected[1]).abs() < 1e-15);
        assert!((step.velocity[2] - expected[2]).abs() < 1e-15);
        assert!(step.centre[0] > 0.5 && step.centre[1] < 0.5 && step.centre[2] > 0.5);
        assert_eq!(step.torque, [0.0; 3]);
    }

    #[test]
    fn pressure_impulse_and_torque_reach_the_3d_body() {
        let mut ball =
            RigidBody3D::new([0.5, 0.5, 0.5], [0.0; 3], 0.05, 998.0, 998.0, [0.0; 3]).unwrap();
        let dt = 1.0e-3;
        let step = ball
            .advance_with_pressure(
                dt,
                [0.0, 20.0, 0.0],
                [0.0, 0.3, 0.0],
                [0.0, 0.0, 1.0e-6],
                [0.0, 0.0, 2.0e-6],
                0.0,
                0.0,
                None,
            )
            .unwrap();
        assert!(
            (step.force[1] - (0.3 - 20.0) / dt).abs() < 1e-9,
            "{:?}",
            step.force
        );
        assert!((step.torque[2] - 1.0e-3).abs() < 1e-12, "{:?}", step.torque);
        assert!(step.velocity[1] < 0.0);
        let drag_only = RigidBody3D::new([0.5, 0.5, 0.5], [0.0; 3], 0.05, 998.0, 998.0, [0.0; 3])
            .unwrap()
            .advance(dt, [0.0, 20.0, 0.0], [0.0, 0.0, 1.0e-6], 0.0, 0.0, None)
            .unwrap();
        assert!(
            step.velocity[1] > drag_only.velocity[1],
            "an upward pressure impulse must reduce the downward acceleration"
        );
    }
}
