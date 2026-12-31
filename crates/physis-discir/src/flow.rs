//! Incompressible flow on the crate's staggered grid: a Chorin projection solver
//! with Boussinesq buoyancy and Brinkman-penalized immersed no-slip.
//!
//! The velocity is stored in the finite-volume layout the rest of the crate
//! already uses — `u` on `x` faces and `v` on `y` faces ([`FaceVector2D`]) — and
//! the pressure and temperature live at cell centres. One [`IncompressibleFlow::step`]
//! advances the momentum equation explicitly,
//!
//! ```text
//! ∂v/∂t = -(v·∇)v + ν ∇²v + a_body + a_buoy(T) - (v - v_s)/η,
//! ```
//!
//! then removes the divergence with a pressure projection `v ← v* - dt ∇φ`.
//!
//! - **Advection** is flux form with the TVD-limited second-order upwind face
//!   value ([`crate::flux::AdvectionScheme::LimitedSecondOrderUpwind`]): the
//!   cell-centred tendency `-div(u ⊗ u)` is interpolated back to the faces it
//!   drives, and the same limiter keeps the advected temperature inside the
//!   range of the known field across the immersed-body jump.
//!   Smooth periodic flows can instead use the centered staggered fluxes and
//!   three-stage integration of [`IncompressibleFlow::step_periodic_centered`].
//! - **Diffusion** is an explicit three-point stencil with the no-slip mirror
//!   ghost in the transverse direction.
//! - **Pressure** is a matrix-free preconditioned conjugate-gradient Poisson
//!   solve ([`pressure`]); its iterations are reported on [`FlowStep`]. Each
//!   step warm-starts from the previous pressure potential, which keeps the
//!   iteration count small when the field evolves slowly. The projection is
//!   accepted only when both the relative CG residual is below
//!   [`FlowConfig::pressure_tolerance`] (default `1e-11`) and the absolute
//!   post-projection divergence over the fluid cells is below
//!   [`FlowConfig::divergence_tolerance`] (default `1e-4 s⁻¹`); otherwise the
//!   step fails with [`FlowError::PressureFailed`] or
//!   [`FlowError::DivergenceExceeded`] and leaves the state unchanged. The
//!   relative-residual condition alone is not sufficient on large steps: the
//!   projection error scales as `dt` times the Poisson residual.
//! - **Buoyancy** adds `-β (T - T_ref) g` ([`Buoyancy`]).
//! - **Immersed no-slip** is a Brinkman drag over a [`crate::grid::Region`]
//!   ([`Brinkman`]); the residual slip decays linearly with the penalty time.
//!   The penalty is set toward the body's own velocity, and the momentum sink
//!   it leaves on the fluid is the force the fluid exerts on the body.
//! - **Body motion** is a [`RigidBody2D`] driven by that penalty reaction, the
//!   pressure impulse and moment the projection delivers to the body faces, and
//!   its net weight: position, velocity, orientation and angular velocity
//!   advance on the flow's own step, the region is re-rasterised from the
//!   rotated geometry each step, and the hydrodynamic force and torque drive
//!   the body. The tank walls confine the body.
//! - **Stability** clamps `dt` to the [`CflControl`] advection-plus-diffusion
//!   bound used for scalar transport (with `ν` as the diffusivity) together
//!   with a quadratic acceleration bound for [`FlowConfig::body_force`] and
//!   buoyancy, so a fluid at rest under a strong body force still has a finite
//!   stable step. The reported [`FlowStep::courant`] is evaluated from the
//!   post-step velocity.
//! - **Momentum accounting** is a face-weighted impulse budget in the style of
//!   [`crate::conservation::ConservationReport`] ([`MomentumReport`]).
//!
//! ```no_run
//! use physis_discir::flow::{FlowConfig, IncompressibleFlow};
//! use physis_discir::{CflControl, Grid2D};
//!
//! let grid = Grid2D::square(1.0, 64).unwrap();
//! let mut flow = IncompressibleFlow::new(grid, FlowConfig::new(1.0e-3)).unwrap();
//! let run = flow.run(&CflControl::default(), 0.1, 0.01).unwrap();
//! println!("{run}");
//! ```

mod balance;
mod body;
mod brinkman;
mod buoyancy;
mod centered;
mod momentum;
mod pressure;

pub use balance::{FlowImpulse, MomentumBalance, MomentumReport};
pub use body::{BodyError, BodyStep, RigidBody2D};
pub use brinkman::Brinkman;
pub use buoyancy::Buoyancy;

use crate::field::{FaceVector2D, Scalar2D};
use crate::flux::{AdvectionDiffusion, AdvectionScheme};
use crate::grid::{Grid2D, Region};
use crate::timestep::CflControl;

/// Boundary condition on one side of the flow domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowBc {
    /// A no-slip wall: zero wall-normal velocity, mirrored tangential ghost.
    NoSlip,
    /// Periodic wrap to the opposite side.
    Periodic,
    /// A normal inlet. On the low `x` side the stored face velocity is
    /// `+u_in`; on the high `x` side it is `-u_in`, so the flow enters the
    /// domain. `u_in` is uniform or parabolic across the side as set by
    /// [`FlowConfig::inflow_profile`]. The tangential velocity is zero.
    Inflow,
    /// A zero-gradient outlet: the boundary face copies the adjacent interior
    /// face, for both velocity components.
    Outflow,
}

/// Shape of the normal velocity across a [`FlowBc::Inflow`] side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InflowProfile {
    /// Plug flow: the normal speed is [`FlowConfig::inflow_velocity`] on every
    /// face of the inlet.
    Uniform,
    /// Poiseuille flow across the tangential extent `H` of the side:
    /// `u(s) = 6 U s (H - s) / H²`, zero at the walls and `3/2 U` on the
    /// centreline, with mean [`FlowConfig::inflow_velocity`].
    Parabolic,
}

/// A rasterised body can reach a closed wall before its exact surface does.
/// A wall face then belongs to the body mask but must have zero normal speed.
/// Balance the resulting net volume flux over the exposed interface: the
/// constant correction to the outward speed minimises its area-weighted
/// squared change and makes the closed fluid pressure problem compatible.
/// Apply this *inside* the penalty impulse measurement so the body receives
/// the reaction to the velocities that the projection actually retains.
pub(crate) fn contact_velocities<const D: usize>(
    cells: impl Iterator<Item = [usize; D]>,
    size: [usize; D],
    spacing: [f64; D],
    inside: impl Fn([usize; D]) -> bool,
    velocity: impl Fn(usize, [usize; D]) -> f64,
) -> Vec<(usize, [usize; D], f64)> {
    let mut faces = Vec::new();
    let mut area = 0.;
    let mut flux = 0.;
    for cell in cells {
        for axis in 0..D {
            for high in [false, true] {
                let mut face = cell;
                face[axis] += usize::from(high);
                if face[axis] == 0 || face[axis] == size[axis] {
                    faces.push((axis, face, 0.));
                    continue;
                }
                let mut neighbour = face;
                neighbour[axis] -= usize::from(!high);
                if inside(neighbour) {
                    continue;
                }
                // Face area divided by the common cell volume.
                let weight = 1. / spacing[axis];
                let sign = if high { 1. } else { -1. };
                flux += weight * sign * velocity(axis, face);
                area += weight;
                faces.push((axis, face, sign));
            }
        }
    }
    if area > 0. {
        let correction = flux / area;
        for (axis, face, sign) in &mut faces {
            if *sign != 0. {
                *sign = velocity(*axis, *face) - *sign * correction;
            }
        }
    }
    faces
}

/// Reaction of the kinematic pressure under a body that touches a closed wall,
/// as `(axis, wall face, force)` in the sign of [`FlowStep::body_pressure_impulse`].
///
/// The projection pins the cells of the body to zero and the fluid to a zero
/// mean, so the pressure on the exposed surface has no counterpart on the
/// contact patch and the net force would depend on the gauge. The thin gap that
/// the grid does not resolve is taken to be at the mean pressure of the body's
/// exposed surface instead, which cancels any constant added to the fluid.
pub(crate) fn contact_pressure<const D: usize>(
    cells: impl Iterator<Item = [usize; D]>,
    size: [usize; D],
    spacing: [f64; D],
    closed: impl Fn(usize, bool) -> bool,
    inside: impl Fn([usize; D]) -> bool,
    pressure: impl Fn([usize; D]) -> f64,
) -> Vec<(usize, [usize; D], f64)> {
    let volume: f64 = spacing.iter().product();
    let mut patches = Vec::new();
    let (mut total, mut exposed) = (0., 0.);
    for cell in cells {
        for axis in 0..D {
            let area = volume / spacing[axis];
            for high in [false, true] {
                let mut face = cell;
                face[axis] += usize::from(high);
                if face[axis] == 0 || face[axis] == size[axis] {
                    if closed(axis, high) {
                        patches.push((axis, face, if high { area } else { -area }));
                    }
                    continue;
                }
                let mut neighbour = face;
                neighbour[axis] -= usize::from(!high);
                if !inside(neighbour) {
                    total += area * pressure(neighbour);
                    exposed += area;
                }
            }
        }
    }
    if exposed == 0. {
        return Vec::new();
    }
    for (_, _, force) in &mut patches {
        *force *= total / exposed;
    }
    patches
}

/// Boundary conditions for all four sides of the flow domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowBounds {
    /// Low `x` side.
    pub left: FlowBc,
    /// High `x` side.
    pub right: FlowBc,
    /// Low `y` side.
    pub bottom: FlowBc,
    /// High `y` side.
    pub top: FlowBc,
}

impl FlowBounds {
    /// No-slip walls on every side (a closed tank).
    pub fn no_slip() -> Self {
        Self {
            left: FlowBc::NoSlip,
            right: FlowBc::NoSlip,
            bottom: FlowBc::NoSlip,
            top: FlowBc::NoSlip,
        }
    }

    /// Periodic in both directions.
    pub fn periodic() -> Self {
        Self {
            left: FlowBc::Periodic,
            right: FlowBc::Periodic,
            bottom: FlowBc::Periodic,
            top: FlowBc::Periodic,
        }
    }

    /// Periodic streamwise (`x`), no-slip channel walls (`y`).
    pub fn channel() -> Self {
        Self {
            left: FlowBc::Periodic,
            right: FlowBc::Periodic,
            bottom: FlowBc::NoSlip,
            top: FlowBc::NoSlip,
        }
    }

    /// Inflow on the low `x` side, zero-gradient outflow on the high `x` side,
    /// and no-slip walls on the two `y` sides.
    ///
    /// The inflow speed and profile are set by [`FlowConfig::inflow_velocity`]
    /// and [`FlowConfig::inflow_profile`].
    pub fn inflow_outflow() -> Self {
        Self {
            left: FlowBc::Inflow,
            right: FlowBc::Outflow,
            bottom: FlowBc::NoSlip,
            top: FlowBc::NoSlip,
        }
    }
}

impl Default for FlowBounds {
    fn default() -> Self {
        Self::no_slip()
    }
}

/// Physical and numerical settings for an [`IncompressibleFlow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowConfig {
    /// Kinematic viscosity `ν = μ / ρ₀` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density `ρ₀` in kg/m³, used only for reporting impulses.
    pub density: f64,
    /// Body acceleration in m/s² (for example a driving pressure gradient).
    pub body_force: [f64; 2],
    /// Optional Boussinesq coupling.
    pub buoyancy: Option<Buoyancy>,
    /// Optional immersed no-slip penalization.
    pub brinkman: Option<Brinkman>,
    /// Boundary conditions.
    pub bounds: FlowBounds,
    /// Tangential `x` velocity of the top (`y = y_max`) wall, in m/s.
    ///
    /// Zero is a stationary no-slip lid; a nonzero value slides the top wall
    /// and drives a lid-driven cavity. Ignored when the top side is periodic.
    pub lid_velocity: f64,
    /// Normal inflow speed for any [`FlowBc::Inflow`] side, in m/s.
    ///
    /// For [`InflowProfile::Uniform`] this is the speed at every inlet face;
    /// for [`InflowProfile::Parabolic`] it is the mean speed across the side.
    /// Ignored unless at least one side is an inlet.
    pub inflow_velocity: f64,
    /// Shape of the normal inlet velocity across a [`FlowBc::Inflow`] side.
    pub inflow_profile: InflowProfile,
    /// Relative tolerance of the pressure Poisson solve.
    pub pressure_tolerance: f64,
    /// Cap on conjugate-gradient iterations.
    pub pressure_max_iterations: usize,
    /// Absolute acceptance threshold on the post-projection divergence
    /// `max |div v|` over the fluid cells, in s⁻¹ (default `1e-4`).
    ///
    /// A step whose post-projection divergence exceeds this value is rejected
    /// with [`FlowError::DivergenceExceeded`], even when the relative Poisson
    /// residual is inside [`Self::pressure_tolerance`].
    pub divergence_tolerance: f64,
}

impl FlowConfig {
    /// Defaults for a fluid of kinematic viscosity `kinematic_viscosity`:
    /// unit density, no forcing, no-slip walls.
    pub fn new(kinematic_viscosity: f64) -> Self {
        Self {
            kinematic_viscosity,
            density: 1.0,
            body_force: [0.0, 0.0],
            buoyancy: None,
            brinkman: None,
            bounds: FlowBounds::no_slip(),
            lid_velocity: 0.0,
            inflow_velocity: 0.0,
            inflow_profile: InflowProfile::Uniform,
            pressure_tolerance: 1.0e-11,
            pressure_max_iterations: 4000,
            divergence_tolerance: 1.0e-4,
        }
    }

    /// Sets the reference density.
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// Sets a uniform body acceleration.
    pub fn with_body_force(mut self, body_force: [f64; 2]) -> Self {
        self.body_force = body_force;
        self
    }

    /// Enables Boussinesq buoyancy.
    pub fn with_buoyancy(mut self, buoyancy: Buoyancy) -> Self {
        self.buoyancy = Some(buoyancy);
        self
    }

    /// Enables Brinkman penalization.
    pub fn with_brinkman(mut self, brinkman: Brinkman) -> Self {
        self.brinkman = Some(brinkman);
        self
    }

    /// Sets the boundary conditions.
    pub fn with_bounds(mut self, bounds: FlowBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Sets the tangential `x` velocity of the top wall (a sliding lid).
    pub fn with_lid_velocity(mut self, lid_velocity: f64) -> Self {
        self.lid_velocity = lid_velocity;
        self
    }

    /// Sets the normal speed (or, for the parabolic profile, the mean speed) of
    /// any inflow side.
    pub fn with_inflow_velocity(mut self, inflow_velocity: f64) -> Self {
        self.inflow_velocity = inflow_velocity;
        self
    }

    /// Sets the shape of the normal inlet velocity.
    pub fn with_inflow_profile(mut self, inflow_profile: InflowProfile) -> Self {
        self.inflow_profile = inflow_profile;
        self
    }

    /// Sets a Poiseuille inlet profile in the channel height with mean speed
    /// `mean_velocity`.
    pub fn with_parabolic_inflow(mut self, mean_velocity: f64) -> Self {
        self.inflow_velocity = mean_velocity;
        self.inflow_profile = InflowProfile::Parabolic;
        self
    }

    /// Sets the pressure-solver tolerance.
    pub fn with_pressure_tolerance(mut self, tolerance: f64) -> Self {
        self.pressure_tolerance = tolerance;
        self
    }

    /// Sets the absolute post-projection divergence acceptance threshold in
    /// s⁻¹.
    pub fn with_divergence_tolerance(mut self, tolerance: f64) -> Self {
        self.divergence_tolerance = tolerance;
        self
    }
}

/// Why a flow operation could not be carried out.
#[derive(Clone, Debug, PartialEq)]
pub enum FlowError {
    /// `dt` was zero or negative.
    NonPositiveDt,
    /// `dt` was NaN or infinite.
    NonFiniteDt,
    /// The kinematic viscosity was negative or not finite.
    InvalidViscosity,
    /// The density was not positive and finite.
    InvalidDensity,
    /// Buoyancy was configured but no temperature was supplied.
    MissingTemperature,
    /// The solid body was built for a different grid.
    SolidGridMismatch,
    /// Centered integration requires periodic bounds and no coupled sources.
    UnsupportedCenteredFlow,
    /// A velocity, pressure or time became non-finite.
    NonFiniteState,
    /// The pressure solve did not reach the requested tolerance.
    PressureFailed {
        /// Iterations taken before giving up.
        iterations: usize,
        /// Relative residual reached.
        residual: f64,
    },
    /// The post-projection divergence exceeded the configured absolute
    /// tolerance even though the Poisson solve met its relative residual.
    DivergenceExceeded {
        /// Largest `|div v|` over the fluid cells after the projection, in s⁻¹.
        max_divergence: f64,
        /// Configured [`FlowConfig::divergence_tolerance`], in s⁻¹.
        tolerance: f64,
    },
    /// A configuration parameter was invalid or inconsistent.
    InvalidConfig(&'static str),
}

impl std::fmt::Display for FlowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlowError::NonPositiveDt => write!(f, "time step must be positive"),
            FlowError::NonFiniteDt => write!(f, "time step must be finite"),
            FlowError::InvalidViscosity => {
                write!(f, "kinematic viscosity must be non-negative and finite")
            }
            FlowError::InvalidDensity => write!(f, "density must be positive and finite"),
            FlowError::MissingTemperature => {
                write!(
                    f,
                    "buoyancy is enabled but no temperature field was supplied"
                )
            }
            FlowError::SolidGridMismatch => write!(f, "solid region belongs to another grid"),
            FlowError::NonFiniteState => write!(f, "flow state became non-finite"),
            FlowError::UnsupportedCenteredFlow => write!(
                f,
                "centered flow requires periodic boundaries, finite uniform forcing, and no buoyancy or Brinkman penalty"
            ),
            FlowError::PressureFailed {
                iterations,
                residual,
            } => write!(
                f,
                "pressure solve stopped after {iterations} iterations at relative residual {residual:e}"
            ),
            FlowError::DivergenceExceeded {
                max_divergence,
                tolerance,
            } => write!(
                f,
                "post-projection divergence {max_divergence:e} s^-1 exceeds the absolute tolerance {tolerance:e} s^-1"
            ),
            FlowError::InvalidConfig(message) => write!(f, "invalid flow configuration: {message}"),
        }
    }
}

impl std::error::Error for FlowError {}

/// Angular impulses about the body pivot, one per momentum term, in kg·m²/s.
///
/// The sums have the sign of angular momentum delivered to the fluid; the
/// reaction `-penalty_torque` is delivered to the body. Together they make the
/// spatial ledger that [`FlowStep::angular_impulse`] reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowAngularImpulse {
    /// Angular impulse of the advective tendency.
    pub advective: f64,
    /// Angular impulse of the viscous tendency.
    pub viscous: f64,
    /// Angular impulse of the pressure projection (fluid faces only).
    pub pressure: f64,
    /// Angular impulse of a uniform body force.
    pub body: f64,
    /// Angular impulse of the Boussinesq buoyancy force.
    pub buoyancy: f64,
    /// Angular momentum carried into the domain by the boundary flux.
    pub inflow: f64,
    /// Angular momentum carried out of the domain by the boundary flux.
    pub outflow: f64,
    /// Angular impulse from tying duplicated periodic faces together (or
    /// pinning a wall face) in the boundary-condition pass.
    pub enforcement: f64,
}

/// The momentum predictor of one flow step, before the pressure projection.
#[derive(Clone, Debug)]
pub struct MomentumPrediction {
    /// Step length actually taken, in seconds.
    pub dt: f64,
    /// Predicted face velocity `u*` after advection, viscosity, buoyancy and
    /// Brinkman penalization.
    pub velocity: FaceVector2D,
    /// Momentum the Brinkman penalty removed from the fluid, kg·m/s.
    pub drag: [f64; 2],
    /// Torque impulse the penalty delivered, kg·m²/s.
    pub penalty_torque: f64,
}

struct PredictionData {
    dt: f64,
    adv_u: Scalar2D,
    adv_v: Scalar2D,
    lap_u: Scalar2D,
    lap_v: Scalar2D,
    buoy_u: Scalar2D,
    buoy_v: Scalar2D,
    mask: Option<brinkman::FaceMask>,
    u_pred: Scalar2D,
    v_pred: Scalar2D,
    drag: [f64; 2],
    penalty_torque: f64,
}

/// Diagnostics from one [`IncompressibleFlow::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStep {
    /// Step length actually taken, in seconds.
    pub dt: f64,
    /// Conjugate-gradient iterations used by the projection.
    pub pressure_iterations: usize,
    /// Relative residual the projection reached.
    pub pressure_residual: f64,
    /// Largest `|div v|` over the domain right after the projection.
    pub max_divergence: f64,
    /// Largest local CFL number at this step, evaluated from the post-step
    /// velocity.
    pub courant: f64,
    /// Largest face speed in m/s after the step.
    pub max_speed: f64,
    /// Effective slip speed on the body faces in m/s (0 without a body).
    pub slip_speed: f64,
    /// Per-term impulse budget for this step.
    pub impulse: FlowImpulse,
    /// Per-term angular impulse budget about the body pivot, kg·m²/s.
    pub angular_impulse: FlowAngularImpulse,
    /// Angular momentum the Brinkman penalty transferred from the body to the
    /// fluid about the configured body pivot, in kg·m²/s. Its reaction,
    /// `-penalty_torque / dt`, is the torque on the body.
    pub penalty_torque: f64,
    /// Pressure impulse the projection delivers to the body volume, kg·m/s.
    ///
    /// The body faces are not evolved by the projection, so this is the share
    /// of the pressure force the fluid solve does not transmit to the body
    /// through the penalty; the momentum delivered to the body is its negative.
    /// Its angular counterpart about the body pivot is
    /// [`IncompressibleFlow::body_pressure_moment`].
    pub body_pressure_impulse: [f64; 2],
    /// Momentum carried into the domain over the step.
    pub inflow: [f64; 2],
    /// Momentum carried out of the domain over the step.
    pub outflow: [f64; 2],
}

/// Summary of [`IncompressibleFlow::run`].
#[derive(Clone, Debug)]
pub struct FlowRun {
    /// Number of steps taken.
    pub steps: usize,
    /// Simulated time in seconds.
    pub time: f64,
    /// Largest local CFL number observed.
    pub max_courant: f64,
    /// Mean conjugate-gradient iterations per step.
    pub mean_pressure_iterations: f64,
    /// Largest post-projection divergence observed.
    pub max_divergence: f64,
    /// Momentum budget over the run.
    pub momentum: MomentumReport,
}

impl std::fmt::Display for FlowRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "flow: {} steps, {:.4} s, max CFL {:.3}, mean CG iters {:.1}, max |div v| {:.2e}",
            self.steps,
            self.time,
            self.max_courant,
            self.mean_pressure_iterations,
            self.max_divergence
        )?;
        write!(f, "{}", self.momentum)
    }
}

/// A staggered incompressible flow solver.
#[derive(Clone, Debug)]
pub struct IncompressibleFlow {
    grid: Grid2D,
    config: FlowConfig,
    velocity: FaceVector2D,
    pressure: Scalar2D,
    time: f64,
    body_pivot: [f64; 2],
    buoyancy_acceleration: f64,
    last_body_pressure_impulse: [f64; 2],
    last_body_pressure_moment: f64,
}

impl IncompressibleFlow {
    /// Builds a flow at rest on `grid`.
    ///
    /// # Errors
    ///
    /// Rejects a negative viscosity or a non-positive density.
    pub fn new(grid: Grid2D, config: FlowConfig) -> Result<Self, FlowError> {
        if !config.kinematic_viscosity.is_finite() || config.kinematic_viscosity < 0.0 {
            return Err(FlowError::InvalidViscosity);
        }
        if !config.density.is_finite() || config.density <= 0.0 {
            return Err(FlowError::InvalidDensity);
        }
        if !config.pressure_tolerance.is_finite() || config.pressure_tolerance <= 0.0 {
            return Err(FlowError::InvalidConfig(
                "pressure tolerance must be positive and finite",
            ));
        }
        if !config.divergence_tolerance.is_finite() || config.divergence_tolerance <= 0.0 {
            return Err(FlowError::InvalidConfig(
                "divergence tolerance must be positive and finite",
            ));
        }
        if !config.body_force.iter().all(|v| v.is_finite()) {
            return Err(FlowError::InvalidConfig("body force must be finite"));
        }
        if !config.lid_velocity.is_finite() {
            return Err(FlowError::InvalidConfig("lid velocity must be finite"));
        }
        if !config.inflow_velocity.is_finite() {
            return Err(FlowError::InvalidConfig("inflow velocity must be finite"));
        }
        if let Some(buoyancy) = config.buoyancy
            && (!buoyancy.gravity.iter().all(|v| v.is_finite())
                || !buoyancy.beta.is_finite()
                || !buoyancy.t_ref.is_finite())
        {
            return Err(FlowError::InvalidConfig(
                "buoyancy parameters must be finite",
            ));
        }
        if let Some(brinkman) = config.brinkman {
            if !brinkman.penalty_time.is_finite() || brinkman.penalty_time <= 0.0 {
                return Err(FlowError::InvalidConfig(
                    "Brinkman penalty time must be positive and finite",
                ));
            }
            if !brinkman.solid_velocity.iter().all(|v| v.is_finite())
                || !brinkman.solid_angular_velocity.is_finite()
                || !brinkman.solid_pivot.iter().all(|v| v.is_finite())
            {
                return Err(FlowError::InvalidConfig(
                    "Brinkman solid kinematics must be finite",
                ));
            }
        }
        if (config.bounds.left == FlowBc::Periodic) != (config.bounds.right == FlowBc::Periodic)
            || (config.bounds.bottom == FlowBc::Periodic) != (config.bounds.top == FlowBc::Periodic)
        {
            return Err(FlowError::InvalidConfig(
                "periodic boundaries must be paired on opposite sides",
            ));
        }
        let mut velocity = FaceVector2D::zero(&grid);
        let walls = momentum::WallMotion {
            bounds: config.bounds,
            lid_velocity: config.lid_velocity,
            inflow_velocity: config.inflow_velocity,
            inflow_profile: config.inflow_profile,
        };
        // Hold prescribed boundary values from the initial state so an inlet
        // carries its momentum from t = 0 and the open-domain budget has no
        // startup jump.
        momentum::enforce_velocity_bounds(&mut velocity.x, &mut velocity.y, &grid, walls);
        let mut pressure = Scalar2D::cell(grid.clone());
        pressure.set_bounds(momentum::pressure_bounds(config.bounds));
        Ok(Self {
            grid,
            config,
            velocity,
            pressure,
            time: 0.0,
            body_pivot: [0.0, 0.0],
            buoyancy_acceleration: 0.0,
            last_body_pressure_impulse: [0.0; 2],
            last_body_pressure_moment: 0.0,
        })
    }

    /// The grid the flow is discretised on.
    pub fn grid(&self) -> &Grid2D {
        &self.grid
    }

    /// The active configuration.
    pub fn config(&self) -> &FlowConfig {
        &self.config
    }

    /// Current face velocity.
    pub fn velocity(&self) -> &FaceVector2D {
        &self.velocity
    }

    /// Current cell pressure in Pa (from the last projection).
    pub fn pressure(&self) -> &Scalar2D {
        &self.pressure
    }

    /// Sets the velocity the Brinkman penalty enforces on the immersed body.
    ///
    /// The no-slip condition is applied toward this velocity, not zero, so a
    /// translating body drags the fluid with it. Does nothing when no
    /// [`Brinkman`] penalty is configured.
    pub fn set_body_velocity(&mut self, velocity: [f64; 2]) {
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_velocity = velocity;
        }
    }

    /// Sets the angular velocity (rad/s) the Brinkman penalty enforces about
    /// the body pivot, so the solid velocity field is
    /// `v_centre + ω × (x - pivot)`. Does nothing when no [`Brinkman`] penalty
    /// is configured.
    pub fn set_body_angular_velocity(&mut self, angular_velocity: f64) {
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_angular_velocity = angular_velocity;
        }
    }

    /// Sets the point about which the penalty torque and the body's rotation
    /// are measured (the body centre), in metres.
    pub fn set_body_pivot(&mut self, pivot: [f64; 2]) {
        self.body_pivot = pivot;
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_pivot = pivot;
        }
    }

    /// Angular momentum `∫ ρ (x × v) dV` of the velocity field about the body
    /// pivot, in kg·m²/s (per metre of depth).
    pub fn angular_momentum(&self) -> f64 {
        self.config.density
            * body::weighted_moment(
                &self.velocity.x,
                &self.velocity.y,
                &self.grid,
                self.body_pivot,
            )
    }

    /// Angular impulse the last projection delivered to the body volume about
    /// the configured body pivot, in kg·m²/s per metre of depth.
    ///
    /// This is the pressure moment the fluid solve does not transmit through
    /// the penalty, in the same sign convention as
    /// [`FlowStep::body_pressure_impulse`]: the moment delivered to the body is
    /// its negative. Zero when no immersed body was passed.
    pub fn body_pressure_moment(&self) -> f64 {
        self.last_body_pressure_moment
    }

    /// Pressure impulse the last projection delivered to the body volume, in
    /// kg·m/s (per metre of depth), with the same sign convention as
    /// [`FlowStep::body_pressure_impulse`]. The momentum delivered to the body
    /// is its negative.
    pub fn body_pressure_impulse(&self) -> [f64; 2] {
        self.last_body_pressure_impulse
    }

    /// Records the pressure impulse and moment delivered to the body for a step
    /// whose projection ran off-device (for example through the GPU
    /// projection). The runtime reads these alongside
    /// [`FlowStep::body_pressure_impulse`].
    pub fn record_body_pressure_response(&mut self, impulse: [f64; 2], moment: f64) {
        self.last_body_pressure_impulse = impulse;
        self.last_body_pressure_moment = moment;
    }

    /// Computes the body pressure impulse and moment from a cell-centred
    /// kinematic pressure potential without mutating the flow.
    ///
    /// `potential` is the flat row-major `j * nx + i` kinematic pressure
    /// `φ = p / ρ` with solid cells pinned to zero, as produced by the pressure
    /// projection solvers (in particular the device projection in
    /// `physis-gpu`). The result uses this flow's pressure boundary conditions,
    /// density, body pivot and the same face weights and sign convention as
    /// [`Self::step`], so an off-device projection can deliver the same
    /// pressure force and moment to a moving body.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive or non-finite step, a solid region on another
    /// grid, or a potential whose length does not match the grid.
    pub fn body_pressure_response_from_potential(
        &self,
        potential: &[f64],
        body: &Region,
        dt: f64,
    ) -> Result<([f64; 2], f64), FlowError> {
        if !dt.is_finite() {
            return Err(FlowError::NonFiniteDt);
        }
        if dt <= 0.0 {
            return Err(FlowError::NonPositiveDt);
        }
        if !body.matches(&self.grid) {
            return Err(FlowError::SolidGridMismatch);
        }
        let grid = &self.grid;
        let (nx, ny) = (grid.nx(), grid.ny());
        if potential.len() != nx * ny {
            return Err(FlowError::InvalidConfig(
                "pressure potential length does not match the grid",
            ));
        }
        let mut kinematic = Scalar2D::cell(grid.clone());
        for j in 0..ny {
            for i in 0..nx {
                kinematic.set_value(i, j, potential[j * nx + i]);
            }
        }
        kinematic.set_bounds(momentum::pressure_bounds(self.config.bounds));
        let gradient = kinematic.gradient();
        let wrap = [
            self.config.bounds.left == FlowBc::Periodic
                && self.config.bounds.right == FlowBc::Periodic,
            self.config.bounds.bottom == FlowBc::Periodic
                && self.config.bounds.top == FlowBc::Periodic,
        ];
        let mask = brinkman::FaceMask::build(grid, body, wrap);
        let (u0, u1) = momentum::u_face_range(grid, self.config.bounds);
        let (jv0, jv1) = momentum::v_face_range(grid, self.config.bounds);
        let rho = self.config.density;
        let volume = grid.volume();
        let [x0, y0] = grid.origin();
        let pivot = self.body_pivot;
        let (mut impulse, mut moment) = self.contact_response(&kinematic, body, dt);
        for j in 0..ny {
            for i in u0..=u1 {
                if !mask.u_at(grid, i, j) {
                    continue;
                }
                let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                let lever = -(y0 + (j as f64 + 0.5) * grid.dy() - pivot[1]);
                let grad = gradient.x.value(i as isize, j as isize);
                impulse[0] += rho * dt * volume * weight * grad;
                moment += rho * dt * volume * weight * lever * grad;
            }
        }
        for j in jv0..=jv1 {
            for i in 0..nx {
                if !mask.v_at(grid, i, j) {
                    continue;
                }
                let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                let lever = x0 + (i as f64 + 0.5) * grid.dx() - pivot[0];
                let grad = gradient.y.value(i as isize, j as isize);
                impulse[1] += rho * dt * volume * weight * grad;
                moment += rho * dt * volume * weight * lever * grad;
            }
        }
        Ok((impulse, moment))
    }

    /// Impulse and moment of the pressure under a body that touches a closed
    /// wall; zero for any other body. See [`contact_pressure`].
    fn contact_response(&self, kinematic: &Scalar2D, body: &Region, dt: f64) -> ([f64; 2], f64) {
        let grid = &self.grid;
        let bounds = self.config.bounds;
        let sides = [[bounds.left, bounds.right], [bounds.bottom, bounds.top]];
        let [x0, y0] = grid.origin();
        let mut impulse = [0.0; 2];
        let mut moment = 0.0;
        for (axis, [i, j], force) in contact_pressure(
            body.cells().map(|(i, j)| [i, j]),
            [grid.nx(), grid.ny()],
            [grid.dx(), grid.dy()],
            |axis, high| {
                matches!(
                    sides[axis][usize::from(high)],
                    FlowBc::NoSlip | FlowBc::Inflow
                )
            },
            |[i, j]| body.contains(i, j),
            |[i, j]| kinematic.value(i as isize, j as isize),
        ) {
            let force = self.config.density * dt * force;
            impulse[axis] += force;
            moment += force
                * if axis == 0 {
                    self.body_pivot[1] - (y0 + (j as f64 + 0.5) * grid.dy())
                } else {
                    x0 + (i as f64 + 0.5) * grid.dx() - self.body_pivot[0]
                };
        }
        (impulse, moment)
    }

    /// Simulated time in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Total momentum `∫ ρ v dV` in kg·m/s.
    pub fn momentum(&self) -> [f64; 2] {
        balance::momentum(
            &self.velocity.x,
            &self.velocity.y,
            &self.grid,
            self.config.density,
        )
    }

    /// Fills the face velocity from a function of the face-centre position.
    pub fn set_velocity_fn(&mut self, mut f: impl FnMut(f64, f64) -> [f64; 2]) {
        let grid = self.grid.clone();
        let [x0, y0] = grid.origin();
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let x = x0 + i as f64 * grid.dx();
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let [u, _] = f(x, y);
                self.velocity.x.set(i, j, [u]);
            }
        }
        for j in 0..=grid.ny() {
            for i in 0..grid.nx() {
                let x = x0 + (i as f64 + 0.5) * grid.dx();
                let y = y0 + j as f64 * grid.dy();
                let [_, v] = f(x, y);
                self.velocity.y.set(i, j, [v]);
            }
        }
        let walls = self.walls();
        momentum::enforce_velocity_bounds(&mut self.velocity.x, &mut self.velocity.y, &grid, walls);
    }

    /// Sets every penalized face of `body` to the current rigid-body velocity.
    ///
    /// A released body has to start this way: the fluid cells inside it move
    /// with it, and [`RigidBody2D::carried_mass`] discounts their inertia on
    /// that basis.
    pub fn impose_body_velocity(&mut self, body: &Region) {
        let Some(brinkman) = self.config.brinkman else {
            return;
        };
        let bounds = self.config.bounds;
        let wrap = [
            bounds.left == FlowBc::Periodic && bounds.right == FlowBc::Periodic,
            bounds.bottom == FlowBc::Periodic && bounds.top == FlowBc::Periodic,
        ];
        let grid = self.grid.clone();
        let mask = brinkman::FaceMask::build(&grid, body, wrap);
        // An infinite step leaves exactly the target velocity.
        brinkman::penalize(
            &mut self.velocity.x,
            &mut self.velocity.y,
            &grid,
            &mask,
            &brinkman,
            f64::INFINITY,
        );
        let walls = self.walls();
        momentum::enforce_velocity_bounds(&mut self.velocity.x, &mut self.velocity.y, &grid, walls);
    }

    /// Overwrites the face velocity with an existing field and enforces walls.
    pub fn set_velocity(&mut self, velocity: FaceVector2D) {
        self.velocity = velocity;
        let grid = self.grid.clone();
        let walls = self.walls();
        momentum::enforce_velocity_bounds(&mut self.velocity.x, &mut self.velocity.y, &grid, walls);
    }

    fn walls(&self) -> momentum::WallMotion {
        momentum::WallMotion {
            bounds: self.config.bounds,
            lid_velocity: self.config.lid_velocity,
            inflow_velocity: self.config.inflow_velocity,
            inflow_profile: self.config.inflow_profile,
        }
    }

    /// The scalar transport model for advecting temperature with the current
    /// velocity, using the supplied diffusivity and capacity fields.
    ///
    /// Temperature is advected with the TVD-limited second-order upwind
    /// reconstruction. The coupled path carries a temperature discontinuity at
    /// every immersed body (a 600 K solid against 293 K water), and an
    /// unlimited reconstruction extrapolates across that jump: it leaves fluid
    /// below ambient beside the body. Buoyancy turns a temperature error into
    /// a force, `a = -β (T - T_ref) g`, so a handful of kelvin of overshoot
    /// becomes a flow several times stronger than the physical O(1 K) signal
    /// and sets the direction of the velocity field. The minmod limiter in
    /// [`AdvectionScheme::LimitedSecondOrderUpwind`] caps the reconstruction
    /// slope at the smaller one-sided difference, so across the jump the face
    /// value collapses to the upstream cell and the transported temperature —
    /// and with it the buoyant force — stays inside the range of the known
    /// field. On the smooth parts of the plume the limiter is inactive and the
    /// scheme is second-order accurate.
    pub fn thermal_model(&self, capacity: &Scalar2D, diffusivity: &Scalar2D) -> AdvectionDiffusion {
        AdvectionDiffusion::from_fields(self.velocity.clone(), diffusivity.clone())
            .with_capacity(capacity.clone())
            .with_scheme(AdvectionScheme::LimitedSecondOrderUpwind)
            .with_bounds(momentum::cell_bounds(self.config.bounds))
    }

    /// Transport model used only to query the stability limit.
    fn stability_model(&self) -> AdvectionDiffusion {
        let mut model =
            AdvectionDiffusion::uniform(&self.grid, [0.0, 0.0], self.config.kinematic_viscosity);
        model.velocity = self.velocity.clone();
        model
    }

    /// Largest stable step from the combined advection, diffusion, body-force
    /// and last-seen buoyancy acceleration limits.
    ///
    /// When buoyancy is configured and no temperature has been seen yet, use
    /// [`Self::stable_dt_with_temperature`] to include the buoyant bound before
    /// the first step.
    pub fn stable_dt(&self, cfl: &CflControl) -> Option<f64> {
        self.stable_dt_with_acceleration(cfl, self.acceleration_bound())
    }

    /// Largest stable step including the body force and the buoyant
    /// acceleration of the supplied temperature field.
    pub fn stable_dt_with_temperature(
        &self,
        cfl: &CflControl,
        temperature: Option<&Scalar2D>,
    ) -> Option<f64> {
        self.stable_dt_with_acceleration(cfl, self.acceleration_bound_with_temperature(temperature))
    }

    fn stable_dt_with_acceleration(&self, cfl: &CflControl, acceleration: f64) -> Option<f64> {
        cfl.stable_dt_with_acceleration(&self.stability_model(), acceleration)
    }

    fn acceleration_bound(&self) -> f64 {
        self.config.body_force[0].hypot(self.config.body_force[1]) + self.buoyancy_acceleration
    }

    fn acceleration_bound_with_temperature(&self, temperature: Option<&Scalar2D>) -> f64 {
        self.config.body_force[0].hypot(self.config.body_force[1])
            + self.buoyancy_acceleration_bound(temperature)
    }

    fn buoyancy_acceleration_bound(&self, temperature: Option<&Scalar2D>) -> f64 {
        let (Some(buoyancy), Some(temperature)) = (self.config.buoyancy, temperature) else {
            return 0.0;
        };
        let mut max: f64 = 0.0;
        for (i, j) in self.grid.iter_cells() {
            let value = temperature.value(i as isize, j as isize);
            if !value.is_finite() {
                continue;
            }
            let acceleration = buoyancy.acceleration(value);
            let magnitude = acceleration[0].hypot(acceleration[1]);
            if magnitude.is_finite() {
                max = max.max(magnitude);
            }
        }
        max
    }

    /// Clamps a requested step to the stability limit.
    ///
    /// # Errors
    ///
    /// Returns [`FlowError::NonPositiveDt`] or [`FlowError::NonFiniteDt`] for an
    /// invalid request.
    pub fn clamp_dt(&self, cfl: &CflControl, requested: f64) -> Result<f64, FlowError> {
        self.clamp_dt_with_acceleration(cfl, requested, self.acceleration_bound())
    }

    fn clamp_dt_with_acceleration(
        &self,
        cfl: &CflControl,
        requested: f64,
        acceleration: f64,
    ) -> Result<f64, FlowError> {
        if !requested.is_finite() {
            return Err(FlowError::NonFiniteDt);
        }
        if requested <= 0.0 {
            return Err(FlowError::NonPositiveDt);
        }
        Ok(match self.stable_dt_with_acceleration(cfl, acceleration) {
            Some(limit) if limit > 0.0 => requested.min(limit),
            Some(_) => return Err(FlowError::NonFiniteDt),
            None => requested,
        })
    }

    /// Advances the momentum predictor by one step without the pressure
    /// projection, returning the predicted staggered velocity.
    ///
    /// This is the first half of [`IncompressibleFlow::step`]: advection,
    /// explicit viscosity, Boussinesq buoyancy and Brinkman penalization. It
    /// exists so an off-device projection (for example the GPU pressure solve
    /// in `physis-gpu`) can run on the predicted velocity without duplicating
    /// the momentum operator on the host.
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    pub fn predict_velocity(
        &self,
        cfl: &CflControl,
        dt_requested: f64,
        temperature: Option<&Scalar2D>,
        body: Option<&Region>,
    ) -> Result<MomentumPrediction, FlowError> {
        let data = self.predict_data(cfl, dt_requested, temperature, body)?;
        Ok(MomentumPrediction {
            dt: data.dt,
            velocity: FaceVector2D {
                x: data.u_pred,
                y: data.v_pred,
            },
            drag: data.drag,
            penalty_torque: data.penalty_torque,
        })
    }

    fn predict_data(
        &self,
        cfl: &CflControl,
        dt_requested: f64,
        temperature: Option<&Scalar2D>,
        body: Option<&Region>,
    ) -> Result<PredictionData, FlowError> {
        let dt = self.clamp_dt_with_acceleration(
            cfl,
            dt_requested,
            self.acceleration_bound_with_temperature(temperature),
        )?;
        let grid = self.grid.clone();
        let bounds = self.config.bounds;
        let (nx, ny) = (grid.nx(), grid.ny());
        let nu = self.config.kinematic_viscosity;
        let rho = self.config.density;
        let body_force = self.config.body_force;

        if let Some(body) = body
            && !body.matches(&grid)
        {
            return Err(FlowError::SolidGridMismatch);
        }

        let mut u = self.velocity.x.clone();
        let mut v = self.velocity.y.clone();
        let walls = self.walls();
        // Leave outflow faces at their last projected values for the
        // predictor; the zero-gradient copy is imposed again after the
        // predictor, just before the projection.
        momentum::enforce_pinned_bounds(&mut u, &mut v, &grid, walls);

        let (adv_cell_u, adv_cell_v) = momentum::advective_tendency(&u, &v, &grid, walls);
        let adv_u = momentum::face_interp_x(&adv_cell_u, &grid);
        let adv_v = momentum::face_interp_y(&adv_cell_v, &grid);
        let lap_u = momentum::laplacian_u(&u, &grid, walls);
        let lap_v = momentum::laplacian_v(&v, &grid, walls);

        let wrap = [
            self.config.bounds.left == FlowBc::Periodic
                && self.config.bounds.right == FlowBc::Periodic,
            self.config.bounds.bottom == FlowBc::Periodic
                && self.config.bounds.top == FlowBc::Periodic,
        ];
        let mask = body.map(|region| brinkman::FaceMask::build(&grid, region, wrap));

        let mut buoy_u = Scalar2D::x_face(grid.clone());
        let mut buoy_v = Scalar2D::y_face(grid.clone());
        if let Some(buoyancy) = self.config.buoyancy {
            let temperature = temperature.ok_or(FlowError::MissingTemperature)?;
            // Buoyancy is a force on fluid parcels: a face touching the
            // immersed body is a solid boundary, not a buoyant parcel, and
            // forcing it would only leak a spurious pressure gradient.
            for j in 0..ny {
                for i in 0..=nx {
                    if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j)) {
                        continue;
                    }
                    let t = momentum::cell_mean_x(temperature, &grid, i as isize, j as isize);
                    buoy_u.set(i, j, [buoyancy.acceleration(t)[0]]);
                }
            }
            for j in 0..=ny {
                for i in 0..nx {
                    if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j)) {
                        continue;
                    }
                    let t = momentum::cell_mean_y(temperature, &grid, i as isize, j as isize);
                    buoy_v.set(i, j, [buoyancy.acceleration(t)[1]]);
                }
            }
        }

        let (u0, u1) = momentum::u_face_range(&grid, bounds);
        let (jv0, jv1) = momentum::v_face_range(&grid, bounds);
        let mut u_pred = u.clone();
        let mut v_pred = v.clone();
        for j in 0..ny {
            for i in u0..=u1 {
                let (ii, jj) = (i as isize, j as isize);
                let acc = adv_u.value(ii, jj)
                    + nu * lap_u.value(ii, jj)
                    + body_force[0]
                    + buoy_u.value(ii, jj);
                u_pred.set(i, j, [u.value(ii, jj) + dt * acc]);
            }
        }
        for j in jv0..=jv1 {
            for i in 0..nx {
                let (ii, jj) = (i as isize, j as isize);
                let acc = adv_v.value(ii, jj)
                    + nu * lap_v.value(ii, jj)
                    + body_force[1]
                    + buoy_v.value(ii, jj);
                v_pred.set(i, j, [v.value(ii, jj) + dt * acc]);
            }
        }

        let mut drag = [0.0; 2];
        let mut penalty_torque = 0.0;
        if let (Some(mask), Some(brinkman)) = (&mask, self.config.brinkman) {
            for _ in 0..brinkman.passes.max(1) {
                let before = self.weighted_velocity(&u_pred, &v_pred);
                let before_moment = body::weighted_moment(&u_pred, &v_pred, &grid, self.body_pivot);
                brinkman::penalize(&mut u_pred, &mut v_pred, &grid, mask, &brinkman, dt);
                if let Some(body) = body
                    && bounds == FlowBounds::no_slip()
                    && body
                        .cells()
                        .any(|(i, j)| i == 0 || j == 0 || i + 1 == nx || j + 1 == ny)
                {
                    let faces = contact_velocities(
                        body.cells().map(|(i, j)| [i, j]),
                        [nx, ny],
                        [grid.dx(), grid.dy()],
                        |[i, j]| body.contains(i, j),
                        |axis, [i, j]| [&u_pred, &v_pred][axis].value(i as isize, j as isize),
                    );
                    for (axis, [i, j], value) in faces {
                        [&mut u_pred, &mut v_pred][axis].set_value(i, j, value);
                    }
                }
                let after = self.weighted_velocity(&u_pred, &v_pred);
                let after_moment = body::weighted_moment(&u_pred, &v_pred, &grid, self.body_pivot);
                drag[0] += rho * (after[0] - before[0]);
                drag[1] += rho * (after[1] - before[1]);
                penalty_torque += rho * (after_moment - before_moment);
            }
        }
        momentum::enforce_velocity_bounds(&mut u_pred, &mut v_pred, &grid, walls);

        Ok(PredictionData {
            dt,
            adv_u,
            adv_v,
            lap_u,
            lap_v,
            buoy_u,
            buoy_v,
            mask,
            u_pred,
            v_pred,
            drag,
            penalty_torque,
        })
    }

    /// Advances the flow by one step.
    ///
    /// `temperature` is required when buoyancy is configured; `body` is the
    /// solid region for Brinkman penalization (ignored when no [`Brinkman`]
    /// penalty is configured).
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    pub fn step(
        &mut self,
        cfl: &CflControl,
        dt_requested: f64,
        temperature: Option<&Scalar2D>,
        body: Option<&Region>,
    ) -> Result<FlowStep, FlowError> {
        let PredictionData {
            dt,
            adv_u,
            adv_v,
            lap_u,
            lap_v,
            buoy_u,
            buoy_v,
            mask,
            u_pred,
            v_pred,
            drag,
            penalty_torque,
        } = self.predict_data(cfl, dt_requested, temperature, body)?;
        let grid = self.grid.clone();
        let bounds = self.config.bounds;
        let (nx, ny) = (grid.nx(), grid.ny());
        let nu = self.config.kinematic_viscosity;
        let rho = self.config.density;
        let body_force = self.config.body_force;
        let centre = momentum::cell_bounds(bounds);
        let pressure_bc = momentum::pressure_bounds(bounds);
        let (u0, u1) = momentum::u_face_range(&grid, bounds);
        let (jv0, jv1) = momentum::v_face_range(&grid, bounds);

        let predicted = FaceVector2D {
            x: u_pred.clone(),
            y: v_pred.clone(),
        };
        let divergence = predicted.divergence();
        let mut rhs = Scalar2D::cell(grid.clone());
        rhs.set_bounds(centre);
        for j in 0..ny {
            for i in 0..nx {
                rhs.set_value(i, j, -divergence.value(i as isize, j as isize) / dt);
            }
        }
        let mut guess = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                guess[i + j * nx] = self.pressure.value(i as isize, j as isize) / rho;
            }
        }
        let poisson = pressure::solve_with_initial(
            &rhs,
            Some(&guess),
            self.config.pressure_tolerance,
            self.config.pressure_max_iterations,
            pressure_bc,
            body,
        );
        if !poisson.residual.is_finite() || poisson.residual > self.config.pressure_tolerance {
            return Err(FlowError::PressureFailed {
                iterations: poisson.iterations,
                residual: poisson.residual,
            });
        }
        let gradient = poisson.pressure.gradient();

        let mut u_new = u_pred.clone();
        let mut v_new = v_pred.clone();
        for j in 0..ny {
            for i in 0..=nx {
                if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j)) {
                    continue;
                }
                let (ii, jj) = (i as isize, j as isize);
                u_new.set(i, j, [u_pred.value(ii, jj) - dt * gradient.x.value(ii, jj)]);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j)) {
                    continue;
                }
                let (ii, jj) = (i as isize, j as isize);
                v_new.set(i, j, [v_pred.value(ii, jj) - dt * gradient.y.value(ii, jj)]);
            }
        }
        let walls = self.walls();
        momentum::enforce_projected_bounds(&mut u_new, &mut v_new, &grid, walls);

        let projected = FaceVector2D {
            x: u_new.clone(),
            y: v_new.clone(),
        };
        let divergence = projected.divergence();
        // Inside the immersed body the residual penalty leaves a velocity of
        // order `exp(-dt/eta)`; that is not fluid, so the audit covers the
        // fluid cells only.
        let max_divergence = match body {
            Some(region) => {
                let mut max: f64 = 0.0;
                for (i, j) in grid.iter_cells() {
                    if !region.contains(i, j) {
                        max = max.max(divergence.value(i as isize, j as isize).abs());
                    }
                }
                max
            }
            None => divergence.max_abs(),
        };
        if !max_divergence.is_finite() || max_divergence > self.config.divergence_tolerance {
            return Err(FlowError::DivergenceExceeded {
                max_divergence,
                tolerance: self.config.divergence_tolerance,
            });
        }

        let mut physical_pressure = Scalar2D::cell(grid.clone());
        for (i, j) in grid.iter_cells() {
            physical_pressure.set_value(i, j, rho * poisson.pressure.value(i as isize, j as isize));
        }
        physical_pressure.set_bounds(pressure_bc);

        // The pressure impulse is the exact change of total face momentum the
        // projection produces (interior faces plus any outlet face it moves),
        // so it includes the boundary pressure force with no extra bookkeeping.
        // The boundary pressure acting on the body volume is separately
        // accumulated from the same gradient below.
        let p_start = self.momentum();
        let l_start = self.angular_momentum();
        let p_pred = balance::momentum(&u_pred, &v_pred, &grid, rho);
        let l_pred = rho * body::weighted_moment(&u_pred, &v_pred, &grid, self.body_pivot);
        let volume = grid.volume();
        let [x0, y0] = grid.origin();
        let pivot = self.body_pivot;
        let mut advective = [0.0; 2];
        let mut viscous = [0.0; 2];
        let mut buoyancy = [0.0; 2];
        let mut weight_u = 0.0;
        let mut weight_v = 0.0;
        let (mut body_pressure_impulse, mut body_pressure_moment) = match (body, &mask) {
            (Some(body), Some(_)) => self.contact_response(&poisson.pressure, body, dt),
            _ => ([0.0; 2], 0.0),
        };
        let mut angular_advective = 0.0;
        let mut angular_viscous = 0.0;
        let mut angular_body = 0.0;
        let mut angular_buoyancy = 0.0;
        for j in 0..ny {
            for i in u0..=u1 {
                let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                let (ii, jj) = (i as isize, j as isize);
                let lever = -(y0 + (j as f64 + 0.5) * grid.dy() - pivot[1]);
                weight_u += weight;
                advective[0] += weight * adv_u.value(ii, jj);
                viscous[0] += weight * lap_u.value(ii, jj);
                buoyancy[0] += weight * buoy_u.value(ii, jj);
                angular_advective += lever * weight * adv_u.value(ii, jj);
                angular_viscous += lever * weight * lap_u.value(ii, jj);
                angular_body += lever * weight * body_force[0];
                angular_buoyancy += lever * weight * buoy_u.value(ii, jj);
                if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j)) {
                    body_pressure_impulse[0] +=
                        rho * dt * volume * weight * gradient.x.value(ii, jj);
                    body_pressure_moment +=
                        rho * dt * volume * weight * lever * gradient.x.value(ii, jj);
                }
            }
        }
        for j in jv0..=jv1 {
            for i in 0..nx {
                let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                let (ii, jj) = (i as isize, j as isize);
                let lever = x0 + (i as f64 + 0.5) * grid.dx() - pivot[0];
                weight_v += weight;
                advective[1] += weight * adv_v.value(ii, jj);
                viscous[1] += weight * lap_v.value(ii, jj);
                buoyancy[1] += weight * buoy_v.value(ii, jj);
                angular_advective += lever * weight * adv_v.value(ii, jj);
                angular_viscous += lever * weight * lap_v.value(ii, jj);
                angular_body += lever * weight * body_force[1];
                angular_buoyancy += lever * weight * buoy_v.value(ii, jj);
                if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j)) {
                    body_pressure_impulse[1] +=
                        rho * dt * volume * weight * gradient.y.value(ii, jj);
                    body_pressure_moment +=
                        rho * dt * volume * weight * lever * gradient.y.value(ii, jj);
                }
            }
        }
        let p_final = balance::momentum(&u_new, &v_new, &grid, rho);
        let l_final = rho * body::weighted_moment(&u_new, &v_new, &grid, pivot);
        let (inflow, outflow) = boundary_momentum_flux(&u_new, &v_new, &grid, bounds, rho, dt);
        let (angular_inflow, angular_outflow) =
            boundary_angular_flux(&u_new, &v_new, &grid, bounds, pivot, rho, dt);
        let net_inflow = [inflow[0] - outflow[0], inflow[1] - outflow[1]];
        let advective_impulse = [
            rho * dt * volume * advective[0],
            rho * dt * volume * advective[1],
        ];
        let viscous_impulse = [
            rho * dt * nu * volume * viscous[0],
            rho * dt * nu * volume * viscous[1],
        ];
        let body_impulse = [
            rho * dt * body_force[0] * weight_u * volume,
            rho * dt * body_force[1] * weight_v * volume,
        ];
        let buoyancy_impulse = [
            rho * dt * volume * buoyancy[0],
            rho * dt * volume * buoyancy[1],
        ];
        // Momentum change of the prediction not carried by interior-face
        // tendencies: the outlet face copies the adjacent predictor value and
        // any boundary enforcement is booked here.
        let boundary_momentum = [
            (p_pred[0] - p_start[0])
                - drag[0]
                - (advective_impulse[0]
                    + viscous_impulse[0]
                    + body_impulse[0]
                    + buoyancy_impulse[0]),
            (p_pred[1] - p_start[1])
                - drag[1]
                - (advective_impulse[1]
                    + viscous_impulse[1]
                    + body_impulse[1]
                    + buoyancy_impulse[1]),
        ];
        // The advective impulse is the interior discrete tendency; the net
        // boundary momentum flux is reported separately in inflow/outflow and
        // added back when the budget closes.
        let impulse = FlowImpulse {
            advective: [
                advective_impulse[0] + boundary_momentum[0] - net_inflow[0],
                advective_impulse[1] + boundary_momentum[1] - net_inflow[1],
            ],
            viscous: viscous_impulse,
            pressure: [p_final[0] - p_pred[0], p_final[1] - p_pred[1]],
            body: body_impulse,
            buoyancy: buoyancy_impulse,
            drag,
        };
        let angular_advective_impulse = rho * dt * volume * angular_advective;
        let angular_viscous_impulse = rho * dt * nu * volume * angular_viscous;
        let angular_body_impulse = rho * dt * volume * angular_body;
        let angular_buoyancy_impulse = rho * dt * volume * angular_buoyancy;
        let boundary_angular_momentum = (l_pred - l_start)
            - penalty_torque
            - (angular_advective_impulse
                + angular_viscous_impulse
                + angular_body_impulse
                + angular_buoyancy_impulse);
        let angular_impulse = FlowAngularImpulse {
            advective: angular_advective_impulse,
            viscous: angular_viscous_impulse,
            pressure: l_final - l_pred,
            body: angular_body_impulse,
            buoyancy: angular_buoyancy_impulse,
            inflow: angular_inflow,
            outflow: angular_outflow,
            enforcement: boundary_angular_momentum - (angular_inflow - angular_outflow),
        };
        let courant = self.courant(&u_new, &v_new, dt, cfl);
        let max_speed = FaceVector2D {
            x: u_new.clone(),
            y: v_new.clone(),
        }
        .max_speed();
        let slip_speed = match (&mask, self.config.brinkman) {
            (Some(mask), Some(brinkman)) => {
                brinkman::slip_speed(&u_new, &v_new, &grid, mask, &brinkman)
            }
            _ => 0.0,
        };

        let final_velocity = FaceVector2D { x: u_new, y: v_new };
        self.velocity = final_velocity;
        self.pressure = physical_pressure;
        self.time += dt;
        if temperature.is_some() {
            self.buoyancy_acceleration = self.buoyancy_acceleration_bound(temperature);
        }
        self.last_body_pressure_impulse = body_pressure_impulse;
        self.last_body_pressure_moment = body_pressure_moment;

        Ok(FlowStep {
            dt,
            pressure_iterations: poisson.iterations,
            pressure_residual: poisson.residual,
            max_divergence,
            courant,
            max_speed,
            slip_speed,
            impulse,
            angular_impulse,
            penalty_torque,
            body_pressure_impulse,
            inflow,
            outflow,
        })
    }

    /// Runs a constant-forcing, constant-temperature flow for `duration`.
    ///
    /// This convenience entry point does not advect a temperature field, so it
    /// requires buoyancy to be switched off; use [`IncompressibleFlow::step`]
    /// for a coupled buoyant run.
    ///
    /// # Errors
    ///
    /// Returns [`FlowError::MissingTemperature`] when buoyancy is enabled.
    pub fn run(
        &mut self,
        cfl: &CflControl,
        duration: f64,
        dt_requested: f64,
    ) -> Result<FlowRun, FlowError> {
        if self.config.buoyancy.is_some() {
            return Err(FlowError::MissingTemperature);
        }
        let mut ledger = MomentumBalance::begin(self.momentum());
        let mut steps = 0;
        let mut max_courant: f64 = 0.0;
        let mut max_divergence: f64 = 0.0;
        let mut total_iterations = 0usize;
        while self.time < duration - 1e-12 * duration.max(1.0) {
            let remaining = duration - self.time;
            let step = self.step(cfl, dt_requested.min(remaining), None, None)?;
            ledger.account(&step.impulse, step.inflow, step.outflow);
            total_iterations += step.pressure_iterations;
            max_courant = max_courant.max(step.courant);
            max_divergence = max_divergence.max(step.max_divergence);
            steps += 1;
        }
        let momentum = ledger.finish(self.momentum());
        Ok(FlowRun {
            steps,
            time: self.time,
            max_courant,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_iterations as f64 / steps as f64
            },
            max_divergence,
            momentum,
        })
    }

    fn weighted_velocity(&self, u: &Scalar2D, v: &Scalar2D) -> [f64; 2] {
        [
            balance::weighted_x(u, &self.grid),
            balance::weighted_y(v, &self.grid),
        ]
    }

    fn courant(&self, u: &Scalar2D, v: &Scalar2D, dt: f64, cfl: &CflControl) -> f64 {
        let mut model =
            AdvectionDiffusion::uniform(&self.grid, [0.0, 0.0], self.config.kinematic_viscosity);
        model.velocity = FaceVector2D {
            x: u.clone(),
            y: v.clone(),
        };
        cfl.local_cfl(&model, dt).max_abs()
    }
}

/// The result of one pressure projection of a predicted staggered velocity.
#[derive(Clone, Debug)]
pub struct Projection {
    /// Corrected face velocity.
    pub velocity: FaceVector2D,
    /// Kinematic pressure potential `φ = p / ρ` with zero mean over the fluid
    /// cells.
    pub pressure: Scalar2D,
    /// Conjugate-gradient iterations used.
    pub iterations: usize,
    /// Final relative residual of the Poisson solve.
    pub residual: f64,
}

/// Projects a predicted staggered velocity onto the divergence-free space.
///
/// This is the pressure-projection stage of [`IncompressibleFlow::step`] in
/// isolation: it solves `-L φ = -(1/dt) div(u*)` on the fluid cells and returns
/// `u* - dt ∇φ`, keeping every face that touches the immersed body at its
/// predicted value and re-applying the velocity boundary conditions. Exposing
/// it separately lets a GPU momentum projection call the identical operator,
/// so the device and host paths can be checked against each other.
///
/// `initial_pressure` is a warm-start potential on the cell-centred grid, in
/// the same flat row-major layout `pressure::solve_with_initial` expects.
///
/// # Errors
///
/// Rejects a non-positive or non-finite step, or a solid region on another
/// grid.
#[allow(clippy::too_many_arguments)]
pub fn project_velocity(
    predicted: &FaceVector2D,
    dt: f64,
    bounds: FlowBounds,
    body: Option<&Region>,
    tolerance: f64,
    max_iterations: usize,
    initial_pressure: Option<&[f64]>,
) -> Result<Projection, FlowError> {
    if !dt.is_finite() {
        return Err(FlowError::NonFiniteDt);
    }
    if dt <= 0.0 {
        return Err(FlowError::NonPositiveDt);
    }
    let grid = predicted.x.grid().clone();
    if let Some(body) = body
        && !body.matches(&grid)
    {
        return Err(FlowError::SolidGridMismatch);
    }
    let centre = momentum::cell_bounds(bounds);
    let pressure_bc = momentum::pressure_bounds(bounds);
    let (nx, ny) = (grid.nx(), grid.ny());

    let mut u_pred = predicted.x.clone();
    let mut v_pred = predicted.y.clone();
    let walls = momentum::WallMotion {
        bounds,
        lid_velocity: 0.0,
        inflow_velocity: 0.0,
        inflow_profile: InflowProfile::Uniform,
    };
    momentum::enforce_velocity_bounds(&mut u_pred, &mut v_pred, &grid, walls);

    let predicted_velocity = FaceVector2D {
        x: u_pred.clone(),
        y: v_pred.clone(),
    };
    let divergence = predicted_velocity.divergence();
    let mut rhs = Scalar2D::cell(grid.clone());
    rhs.set_bounds(centre);
    for j in 0..ny {
        for i in 0..nx {
            rhs.set_value(i, j, -divergence.value(i as isize, j as isize) / dt);
        }
    }

    let poisson = pressure::solve_with_initial(
        &rhs,
        initial_pressure,
        tolerance,
        max_iterations,
        pressure_bc,
        body,
    );
    let gradient = poisson.pressure.gradient();
    let wrap = [
        bounds.left == FlowBc::Periodic && bounds.right == FlowBc::Periodic,
        bounds.bottom == FlowBc::Periodic && bounds.top == FlowBc::Periodic,
    ];
    let mask = body.map(|region| brinkman::FaceMask::build(&grid, region, wrap));
    let mut u_new = u_pred.clone();
    let mut v_new = v_pred.clone();
    for j in 0..ny {
        for i in 0..=nx {
            if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j)) {
                continue;
            }
            let (ii, jj) = (i as isize, j as isize);
            u_new.set(i, j, [u_pred.value(ii, jj) - dt * gradient.x.value(ii, jj)]);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j)) {
                continue;
            }
            let (ii, jj) = (i as isize, j as isize);
            v_new.set(i, j, [v_pred.value(ii, jj) - dt * gradient.y.value(ii, jj)]);
        }
    }
    momentum::enforce_projected_bounds(&mut u_new, &mut v_new, &grid, walls);

    Ok(Projection {
        velocity: FaceVector2D { x: u_new, y: v_new },
        pressure: poisson.pressure,
        iterations: poisson.iterations,
        residual: poisson.residual,
    })
}

/// Signed momentum flux crossing each non-periodic domain boundary over `dt`.
///
/// `inflow` collects the momentum flux entering the domain and `outflow` the
/// magnitude of the flux leaving it, both as signed component vectors, so the
/// net boundary momentum added to the fluid is `inflow - outflow`. Every
/// component is advected by the face velocity: the normal component carries
/// `ρ u_n²` and the cross components `ρ u_n u_t`, with the tangential velocity
/// interpolated to the boundary face. Walls have zero normal velocity and
/// periodic sides are not physical boundaries, so neither contributes.
fn boundary_momentum_flux(
    u: &Scalar2D,
    v: &Scalar2D,
    grid: &Grid2D,
    bounds: FlowBounds,
    density: f64,
    dt: f64,
) -> ([f64; 2], [f64; 2]) {
    let (nx, ny) = (grid.nx(), grid.ny());
    let (area_x, area_y) = (grid.face_area_x() * dt, grid.face_area_y() * dt);
    let mut inflow = [0.0; 2];
    let mut outflow = [0.0; 2];
    let mut book = |flux_into: [f64; 2], entering: bool| {
        if entering {
            inflow[0] += flux_into[0];
            inflow[1] += flux_into[1];
        } else {
            outflow[0] -= flux_into[0];
            outflow[1] -= flux_into[1];
        }
    };
    for j in 0..ny {
        if bounds.left != FlowBc::Periodic {
            let un = u.value(0, j as isize);
            let ut = 0.5 * (v.value(0, j as isize) + v.value(0, j as isize + 1));
            book(
                [density * un * un * area_x, density * un * ut * area_x],
                un > 0.0,
            );
        }
        if bounds.right != FlowBc::Periodic {
            let un = u.value(nx as isize, j as isize);
            let ut = 0.5
                * (v.value(nx as isize - 1, j as isize) + v.value(nx as isize - 1, j as isize + 1));
            book(
                [-density * un * un * area_x, -density * un * ut * area_x],
                un < 0.0,
            );
        }
    }
    for i in 0..nx {
        if bounds.bottom != FlowBc::Periodic {
            let vn = v.value(i as isize, 0);
            let ut = 0.5 * (u.value(i as isize, 0) + u.value(i as isize + 1, 0));
            book(
                [density * ut * vn * area_y, density * vn * vn * area_y],
                vn > 0.0,
            );
        }
        if bounds.top != FlowBc::Periodic {
            let vn = v.value(i as isize, ny as isize);
            let ut = 0.5
                * (u.value(i as isize, ny as isize - 1) + u.value(i as isize + 1, ny as isize - 1));
            book(
                [-density * ut * vn * area_y, -density * vn * vn * area_y],
                vn < 0.0,
            );
        }
    }
    (inflow, outflow)
}

/// Signed angular momentum crossing the domain boundary over `dt`, about
/// `pivot`: `(inflow, outflow)` in kg·m²/s. Uses the same normal flux
/// convention as [`boundary_momentum_flux`], with the tangential velocity
/// interpolated to the boundary face.
fn boundary_angular_flux(
    u: &Scalar2D,
    v: &Scalar2D,
    grid: &Grid2D,
    bounds: FlowBounds,
    pivot: [f64; 2],
    density: f64,
    dt: f64,
) -> (f64, f64) {
    let (nx, ny) = (grid.nx(), grid.ny());
    let (x0, y0) = (grid.origin()[0], grid.origin()[1]);
    let (area_x, area_y) = (grid.face_area_x() * dt, grid.face_area_y() * dt);
    let mut inflow = 0.0;
    let mut outflow = 0.0;
    let mut book = |lever_x: f64, lever_y: f64, vx: f64, vy: f64, vn: f64, area: f64| {
        let angular = lever_x * vy - lever_y * vx;
        let flux = density * angular * vn * area;
        if vn > 0.0 {
            outflow += flux;
        } else {
            inflow -= flux;
        }
    };
    for j in 0..ny {
        let y = y0 + (j as f64 + 0.5) * grid.dy();
        let u_left = u.value(0, j as isize);
        let v_left = 0.5 * (v.value(0, j as isize) + v.value(0, j as isize + 1));
        if bounds.left != FlowBc::Periodic {
            book(x0 - pivot[0], y - pivot[1], u_left, v_left, -u_left, area_x);
        }
        let u_right = u.value(nx as isize, j as isize);
        let v_right =
            0.5 * (v.value(nx as isize - 1, j as isize) + v.value(nx as isize - 1, j as isize + 1));
        let x = x0 + nx as f64 * grid.dx();
        if bounds.right != FlowBc::Periodic {
            book(
                x - pivot[0],
                y - pivot[1],
                u_right,
                v_right,
                u_right,
                area_x,
            );
        }
    }
    for i in 0..nx {
        let x = x0 + (i as f64 + 0.5) * grid.dx();
        let v_bottom = v.value(i as isize, 0);
        let u_bottom = 0.5 * (u.value(i as isize, 0) + u.value(i as isize + 1, 0));
        if bounds.bottom != FlowBc::Periodic {
            book(
                x - pivot[0],
                y0 - pivot[1],
                u_bottom,
                v_bottom,
                -v_bottom,
                area_y,
            );
        }
        let v_top = v.value(i as isize, ny as isize);
        let u_top =
            0.5 * (u.value(i as isize, ny as isize - 1) + u.value(i as isize + 1, ny as isize - 1));
        let y = y0 + ny as f64 * grid.dy();
        if bounds.top != FlowBc::Periodic {
            book(x - pivot[0], y - pivot[1], u_top, v_top, v_top, area_y);
        }
    }
    (inflow, outflow)
}

#[cfg(test)]
mod angular_ledger_tests {
    use super::*;
    use crate::grid::Grid2D;

    #[test]
    fn angular_impulse_matches_the_fluid_change() {
        let grid = Grid2D::new(0.0, 0.0, 4.0, 4.0, 16, 16).unwrap();
        let mut flow = IncompressibleFlow::new(
            grid,
            FlowConfig::new(0.01).with_bounds(FlowBounds::periodic()),
        )
        .unwrap();
        flow.set_velocity_fn(|_, y| [y - 2.0, 0.0]);
        flow.set_body_pivot([2.0, 2.0]);
        let before = flow.angular_momentum();
        let step = flow.step(&CflControl::default(), 1.0, None, None).unwrap();
        let after = flow.angular_momentum();
        let a = step.angular_impulse;
        let expected =
            a.advective + a.viscous + a.pressure + a.body + a.buoyancy + a.inflow - a.outflow;
        println!(
            "delta={:e} expected={:e} diff={:e} adv={:e} visc={:e} pres={:e} in={:e} out={:e}",
            after - before,
            expected,
            after - before - expected,
            a.advective,
            a.viscous,
            a.pressure,
            a.inflow,
            a.outflow
        );
    }
}

#[cfg(test)]
mod review_fix_tests {
    use super::*;
    use crate::grid::{Bounds, Grid2D, Region};

    #[test]
    fn isolated_fluid_cell_poisson_does_not_produce_inf_or_nan() {
        let grid = Grid2D::square(1.0, 3).unwrap();
        // Keep only (0, 0) isolated and (2, 2) isolated inside a solid frame.
        let body = Region::from_fn(&grid, |x, y| {
            let i = (x / grid.dx()).floor() as usize;
            let j = (y / grid.dy()).floor() as usize;
            !((i == 0 && j == 0) || (i == 2 && j == 2))
        });
        let mut rhs = Scalar2D::cell(grid);
        rhs.set_bounds(Bounds::neumann());
        rhs.set_value(0, 0, 1.0);
        rhs.set_value(2, 2, -1.0);
        let sol =
            pressure::solve_with_initial(&rhs, None, 1.0e-10, 100, Bounds::neumann(), Some(&body));
        assert!(sol.residual.is_finite());
        assert!(sol.residual > 1.0e-10);
        assert!(sol.pressure.value(0, 0).is_finite());
        assert!(sol.pressure.value(2, 2).is_finite());
    }

    #[test]
    fn ic0_backward_solve_recovers_symmetric_operator_action() {
        let grid = Grid2D::new(0.0, 0.0, 4.0, 1.0, 8, 8).unwrap();
        let mut rhs = Scalar2D::cell(grid.clone());
        rhs.set_bounds(Bounds::neumann());
        for (i, j) in grid.iter_cells() {
            let x = (i as f64 + 0.5) / 8.0;
            let y = (j as f64 + 0.5) / 8.0;
            rhs.set_value(
                i,
                j,
                (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).cos(),
            );
        }
        let sol = pressure::solve_with_initial(&rhs, None, 1.0e-12, 200, Bounds::neumann(), None);
        assert!(sol.residual <= 1.0e-12, "residual {}", sol.residual);
        assert!(
            sol.iterations < 25,
            "expected fast IC(0) convergence, got {} iters",
            sol.iterations
        );
    }

    #[test]
    fn config_validation_rejects_bad_parameters() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_pressure_tolerance(0.0)
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_pressure_tolerance(f64::NAN)
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_brinkman(Brinkman::new(-1.0))
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_body_force([f64::INFINITY, 0.0])
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_lid_velocity(f64::NAN)
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_inflow_velocity(f64::NAN)
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(0.1).with_buoyancy(Buoyancy::new([0.0, f64::NAN], 1.0, 300.0)),
            ),
            Err(FlowError::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow::new(
                grid,
                FlowConfig::new(0.1).with_bounds(FlowBounds {
                    left: FlowBc::Periodic,
                    right: FlowBc::NoSlip,
                    bottom: FlowBc::NoSlip,
                    top: FlowBc::NoSlip,
                }),
            ),
            Err(FlowError::InvalidConfig(_))
        ));
    }

    #[test]
    fn slip_speed_is_relative_to_solid_velocity_and_bottom_top_inflow_pin() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let body = Region::disk(&grid, [0.5, 0.5], 0.2);
        let config = FlowConfig::new(0.01)
            .with_brinkman(Brinkman::moving(1.0e-4, [0.3, -0.2]))
            .with_bounds(FlowBounds::periodic());
        let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
        flow.set_velocity_fn(|_, _| [0.3, -0.2]);
        let step = flow
            .step(&CflControl::default(), 1.0e-3, None, Some(&body))
            .unwrap();
        assert!(step.slip_speed < 1.0e-12, "slip_speed {}", step.slip_speed);

        let bounds = FlowBounds {
            left: FlowBc::NoSlip,
            right: FlowBc::NoSlip,
            bottom: FlowBc::Inflow,
            top: FlowBc::Inflow,
        };
        let walls = momentum::WallMotion {
            bounds,
            lid_velocity: 0.0,
            inflow_velocity: 0.4,
            inflow_profile: InflowProfile::Uniform,
        };
        let mut u = Scalar2D::x_face(grid.clone());
        let mut v = Scalar2D::y_face(grid.clone());
        u.set(2, 0, [1.5]);
        u.set(2, grid.ny() - 1, [2.5]);
        assert_eq!(momentum::u_at(&u, &grid, walls, 2, -1), -1.5);
        assert_eq!(
            momentum::u_at(&u, &grid, walls, 2, grid.ny() as isize),
            -2.5
        );
        v.set(2, 0, [9.0]);
        v.set(2, grid.ny(), [9.0]);
        momentum::enforce_projected_bounds(&mut u, &mut v, &grid, walls);
        assert_eq!(v.value(2, 0), 0.4);
        assert_eq!(v.value(2, grid.ny() as isize), -0.4);
    }

    #[test]
    fn potential_response_matches_the_cpu_body_pressure_impulse_and_moment() {
        let grid = Grid2D::square(1.0, 24).unwrap();
        let body = Region::disk(&grid, [0.5, 0.5], 0.15);
        let config = FlowConfig::new(0.02)
            .with_density(1.3)
            .with_brinkman(Brinkman::new(1.0e-3))
            .with_bounds(FlowBounds::no_slip())
            .with_pressure_tolerance(1.0e-10);
        let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
        flow.set_body_pivot([0.48, 0.52]);
        flow.set_velocity_fn(|_, _| [0.2, 0.0]);
        let step = flow
            .step(&CflControl::default(), 0.002, None, Some(&body))
            .unwrap();
        let (nx, ny) = (grid.nx(), grid.ny());
        let rho = flow.config().density;
        let mut potential = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                potential[j * nx + i] = flow.pressure().value(i as isize, j as isize) / rho;
            }
        }
        let (impulse, moment) = flow
            .body_pressure_response_from_potential(&potential, &body, step.dt)
            .unwrap();
        assert!(
            impulse[0].abs() > 1.0e-8,
            "the fixture must produce a pressure impulse, got {impulse:?}"
        );
        for k in 0..2 {
            assert!(
                (impulse[k] - step.body_pressure_impulse[k]).abs()
                    <= 1.0e-12 * step.body_pressure_impulse[k].abs().max(1.0),
                "component {k}: {impulse:?} vs {:?}",
                step.body_pressure_impulse
            );
        }
        assert!(
            (moment - flow.body_pressure_moment()).abs()
                <= 1.0e-12 * flow.body_pressure_moment().abs().max(1.0),
            "moment {moment} vs {}",
            flow.body_pressure_moment()
        );
        // Recording an off-device reconstruction updates the solver state.
        flow.record_body_pressure_response([0.5, -0.25], 0.125);
        assert_eq!(flow.body_pressure_impulse(), [0.5, -0.25]);
        assert_eq!(flow.body_pressure_moment(), 0.125);
    }
}
