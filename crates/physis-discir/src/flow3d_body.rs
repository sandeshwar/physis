//! Rigid-sphere translation in the coupled three-dimensional flow.
//!
//! The immersed body is a sphere of radius `a`, density `ρ_s` and mass
//! `m = ρ_s · 4/3 π a³`. Its translation is driven by the reaction to the
//! Brinkman penalization,
//!
//! ```text
//! m dv/dt = -∫_body ρ (v_s - v)/η dV + (ρ_s - ρ_f) · 4/3 π a³ · g,
//! ```
//!
//! where the volume integral is the face-weighted momentum sink the flow step
//! books as [`FlowImpulse3D::drag`](super::FlowImpulse3D). Every face that
//! touches a body cell contributes its own control volume, so the sum is the
//! discrete force of the fluid on the sphere. At rest in still fluid both terms
//! vanish, which is what makes a neutrally buoyant sphere stay put.
//!
//! The sphere's velocity, centre and [`Region3D`] are advanced with the flow's
//! own step, `v ← v + a dt`, `x ← x + ½ (v_old + v) dt`, and the mask is
//! re-rasterised from the new centre each step. The explicit partitioned
//! coupling carries the displaced fluid's inertia through `added_mass`, four
//! times the fluid volume the penalty has to accelerate in one step, exactly as
//! in two dimensions.
//!
//! Rotation about the centre is **not** integrated in 3D. The penalty torque
//! about the sphere centre is measured and reported on [`BodyStep3D::torque`]
//! and [`FlowStep3D::penalty_torque`](super::FlowStep3D::penalty_torque), and
//! the momentum ledger is translation-only.
//!
//! [`Flow3DBody`] bundles the flow, the sphere and the re-rasterised region so
//! a caller (the CLI, later) can advance the coupled state with one call and
//! audit the body + fluid momentum every step.

use std::f64::consts::PI;

use crate::advection3d::CflControl3D;
use crate::field3d::Scalar3D;
use crate::grid3d::{Grid3D, Region3D};

use super::{FlowError3D, FlowStep3D, IncompressibleFlow3D};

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
    /// Sphere radius in metres.
    pub radius: f64,
    /// Solid density in kg/m³.
    pub density: f64,
    /// Density of the surrounding fluid in kg/m³.
    pub fluid_density: f64,
    /// Gravitational acceleration in m/s²; zero leaves only the fluid traction.
    pub gravity: [f64; 3],
    /// Net force on the sphere in N.
    pub force: [f64; 3],
    /// Measured torque about the centre in N·m. Rotation is not integrated.
    pub torque: [f64; 3],
    /// Path length travelled since the start, in metres.
    pub travelled: f64,
}

/// Diagnostics from one [`RigidBody3D::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyStep3D {
    /// Net force on the slice, N.
    pub force: [f64; 3],
    /// Measured torque about the centre, N·m (rotation is not integrated).
    pub torque: [f64; 3],
    /// Distance moved over the step, m.
    pub displacement: f64,
    /// Accumulated path length, m.
    pub travelled: f64,
    /// Velocity after the step, m/s.
    pub velocity: [f64; 3],
    /// Centre after the step, m.
    pub centre: [f64; 3],
    /// Impulse the tank wall delivered to the body over the step, kg·m/s.
    pub wall_impulse: [f64; 3],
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
            radius,
            density,
            fluid_density,
            gravity,
            force: [0.0; 3],
            torque: [0.0; 3],
            travelled: 0.0,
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
    ///
    /// Reported for audit only: rotation is not integrated in 3D.
    pub fn moment_of_inertia(&self) -> f64 {
        0.4 * self.mass() * self.radius * self.radius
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

    /// Translational added mass, kg: four times the displaced fluid's discrete
    /// mass, mirroring the 2D coupling.
    pub fn added_mass(&self, fluid_density: f64, region: &Region3D, grid: &Grid3D) -> f64 {
        4.0 * fluid_density * region.volume(grid)
    }

    /// Advances the body by `dt`, given the fluid impulse the penalization
    /// removed over the step and its angular impulse about the centre.
    ///
    /// `fluid_impulse` is the momentum the penalty added to the fluid
    /// ([`super::FlowImpulse3D::drag`]); the reaction on the body is its
    /// negative. `fluid_torque` is the angular impulse transferred to the
    /// fluid; the reaction torque is measured and stored but **not** integrated
    /// (rotation is out of scope in 3D). `domain` confines the body to the
    /// tank: when the centre reaches a wall it is held there and the outward
    /// velocity component is removed (inelastic contact). `added_mass` is the
    /// displaced fluid mass the penalty must accelerate with the body.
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
        domain: Option<&Grid3D>,
    ) -> Result<BodyStep3D, BodyError3D> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(BodyError3D::InvalidStep);
        }
        let mass = self.mass();
        let effective_mass = mass + added_mass.max(0.0);
        let net_weight = (self.density - self.fluid_density) * self.volume();
        let mut force = [0.0; 3];
        let mut torque = [0.0; 3];
        for k in 0..3 {
            force[k] = -fluid_impulse[k] / dt + net_weight * self.gravity[k];
            torque[k] = -fluid_torque[k] / dt;
        }
        let previous = self.velocity;
        let mut velocity = [0.0; 3];
        for k in 0..3 {
            velocity[k] = previous[k] + force[k] / effective_mass * dt;
        }
        let free_velocity = velocity;
        let mut centre = [0.0; 3];
        for k in 0..3 {
            centre[k] = self.centre[k] + 0.5 * (previous[k] + velocity[k]) * dt;
        }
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
            && torque.iter().all(|t| t.is_finite()))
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
        self.velocity = velocity;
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
            centre,
            wall_impulse,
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
             force ({:.6e}, {:.6e}, {:.6e}) N, travelled {:.6e} m, worst momentum residual {:.2e}, \
             worst torque {:.2e} N·m (rotation not integrated)",
            self.steps,
            self.time,
            self.body.centre[0],
            self.body.centre[1],
            self.body.centre[2],
            self.body.velocity[0],
            self.body.velocity[1],
            self.body.velocity[2],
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
        flow.set_body_pivot(body.centre);
        Ok(Self {
            grid,
            flow,
            body,
            region,
        })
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

    /// Advances the coupled flow and sphere by one step.
    ///
    /// `temperature` is required when buoyancy is configured. The step length
    /// is clamped by the flow's CFL control; the sphere's own motion is kept
    /// stable by the translational added mass.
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
        if !self.body.within(&self.grid) {
            return Err(BodyError3D::OutsideDomain {
                centre: self.body.centre,
            }
            .into());
        }
        let added_mass = self
            .body
            .added_mass(self.flow.config().density, &self.region, &self.grid);
        let carried_mass = self.body.mass() + added_mass;
        self.flow.set_body_velocity(self.body.velocity);
        self.flow.set_body_pivot(self.body.centre);

        let fluid_before = self.flow.momentum();
        let body_before = scale3(self.body.velocity, carried_mass);
        let total_before = add3(fluid_before, body_before);

        let flow_step = self
            .flow
            .step(cfl, dt_requested, temperature, Some(&self.region))?;
        let body_step = self.body.advance(
            flow_step.dt,
            flow_step.impulse.drag,
            flow_step.penalty_torque,
            added_mass,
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
        let region_changed = next_region != self.region;
        self.region = next_region;

        let fluid_after = self.flow.momentum();
        let body_after = scale3(self.body.velocity, carried_mass);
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
            body_step.wall_impulse,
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
            momentum_residual[k] = total_after[k] - total_before[k] - expected[k];
        }
        let momentum_scale = magnitude3(total_before)
            .max(magnitude3(total_after))
            .max(magnitude3(expected));

        Ok(Flow3DBodyStep {
            flow: flow_step,
            body: body_step,
            region_changed,
            momentum_residual,
            momentum_scale,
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
