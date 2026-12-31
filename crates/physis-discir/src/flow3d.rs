//! Incompressible flow in three dimensions: the 2D [`crate::flow`] solver
//! lifted to the staggered 3D grid.
//!
//! The velocity is stored in the finite-volume layout the rest of the crate
//! already uses — `u` on `x` faces, `v` on `y` faces and `w` on `z` faces
//! ([`FaceVector3D`]) — and the pressure and temperature live at cell centres.
//! One [`IncompressibleFlow3D::step`] advances the momentum equation
//! explicitly,
//!
//! ```text
//! ∂v/∂t = -(v·∇)v + ν ∇²v + a_body + a_buoy(T) - (v - v_s)/η,
//! ```
//!
//! then removes the divergence with a pressure projection `v ← v* - dt ∇φ`.
//!
//! - **Advection** is flux form with the TVD-limited second-order upwind face
//!   value ([`crate::flux::AdvectionScheme::LimitedSecondOrderUpwind`]), the
//!   same reconstruction as the 2D momentum operator and the 3D scalar
//!   transport. Built-in validation and the runtime therefore exercise the same
//!   monotone scheme; on smooth profiles the minmod limiter is inactive and the
//!   scheme is second-order accurate, while across a jump it collapses to the
//!   upstream value. [`AdvectionScheme::SecondOrderUpwind`] is available as an
//!   unrestricted second-order option for resolved smooth flows, and
//!   [`AdvectionScheme::Upwind`] is the first-order fallback that reproduces
//!   the 2D solver cell for cell.
//! - **Diffusion** is an explicit three-point stencil per direction with the
//!   no-slip mirror ghost in the transverse directions. [`FlowConfig3D::lid_velocity`]
//!   moves the `z = z_max` lid tangentially by mirroring its ghost across the
//!   moving wall; zero keeps the stationary no-slip wall.
//! - **Boundaries** are configured per face: no-slip walls, periodic wrap, a
//!   uniform normal inlet ([`FlowBc3D::Inflow`], speed
//!   [`FlowConfig3D::inflow_velocity`]) and a zero-gradient velocity outlet
//!   ([`FlowBc3D::Outflow`]). The outlet copies the adjacent interior face
//!   before the momentum predictor and is updated by the pressure projection.
//!   Its pressure is a homogeneous Dirichlet pressure outlet, exactly as in 2D,
//!   so the projection adjusts the outlet flux locally to satisfy continuity
//!   instead of applying a uniform global shift to the outlet faces.
//! - **Pressure** is a matrix-free multigrid-preconditioned conjugate-gradient
//!   Poisson solve over the fluid cells only; its iterations
//!   are reported on [`FlowStep3D`]. Each step warm-starts from the previous
//!   pressure potential. The projection is accepted when the relative CG
//!   residual drops below [`FlowConfig3D::pressure_tolerance`] (default `1e-11`)
//!   and the absolute post-projection divergence over the fluid cells stays
//!   below [`FlowConfig3D::divergence_tolerance`] (default `1e-4 s⁻¹`);
//!   otherwise the step fails with [`FlowError3D::PressureFailed`] or
//!   [`FlowError3D::DivergenceExceeded`] and leaves the state unchanged.
//! - **Buoyancy** adds `-β (T - T_ref) g` with a 3D gravity vector
//!   ([`Buoyancy3D`]).
//! - **Immersed no-slip** is a Brinkman drag over a [`Region3D`] ([`Brinkman3D`]);
//!   the residual slip decays linearly with the penalty time.
//! - **Rigid-body translation** is a [`RigidBody3D`] driven by the face-weighted
//!   Brinkman reaction, the pressure impulse and torque the projection delivers
//!   to the body volume, and the sphere's weight, re-rasterising its
//!   [`Region3D`] each step ([`Flow3DBody`]). Rotation about its centre is
//!   driven by the penalty and pressure torques and integrated through the same
//!   angular-momentum ledger.
//! - **Stability** clamps `dt` to the 3D [`CflControl3D`] advection-plus-diffusion
//!   bound (with `ν` as the diffusivity) together with a quadratic acceleration
//!   bound for [`FlowConfig3D::body_force`] and buoyancy, so a fluid at rest
//!   under a strong body force has a finite stable step. The reported
//!   [`FlowStep3D::courant`] is evaluated from the post-step velocity.
//! - **Momentum accounting** is a face-weighted impulse budget in the style of
//!   [`crate::conservation::ConservationReport`] ([`MomentumReport3D`]).
//!
//! ```no_run
//! use physis_discir::flow3d::{FlowConfig3D, IncompressibleFlow3D};
//! use physis_discir::{CflControl3D, Grid3D};
//!
//! let grid = Grid3D::cube(1.0, 16).unwrap();
//! let mut flow = IncompressibleFlow3D::new(grid, FlowConfig3D::new(1.0e-3)).unwrap();
//! let run = flow.run(&CflControl3D::default(), 0.05, 0.01).unwrap();
//! println!("{run}");
//! ```

use crate::advection3d::{AdvectionDiffusion3D, CflControl3D};
use crate::field3d::{FaceVector3D, Scalar3D};
use crate::flux::AdvectionScheme;
use crate::grid3d::{Grid3D, Region3D};
use crate::material::Material;

/// Cell index `(i, j, k)` on a 3D grid.
type CellIndex = (isize, isize, isize);

mod body;

pub use body::{
    BodyError3D, BodyStep3D, Flow3DBody, Flow3DBodyError, Flow3DBodyRun, Flow3DBodyStage,
    Flow3DBodyStep, RigidBody3D,
};

/// Boundary condition on one side of the flow domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowBc3D {
    /// A no-slip wall: zero wall-normal velocity, mirrored tangential ghost.
    NoSlip,
    /// Periodic wrap to the opposite side.
    Periodic,
    /// A uniform normal inlet. On the low side the stored face velocity is
    /// `+u_in`; on the high side it is `-u_in`, so the flow enters the
    /// domain. The tangential velocity is zero.
    Inflow,
    /// A zero-gradient outlet: the boundary face copies the adjacent interior
    /// face, for both velocity components.
    Outflow,
}

/// Boundary conditions for all six sides of the flow domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowBounds3D {
    /// Low `x` side.
    pub left: FlowBc3D,
    /// High `x` side.
    pub right: FlowBc3D,
    /// Low `y` side.
    pub bottom: FlowBc3D,
    /// High `y` side.
    pub top: FlowBc3D,
    /// Low `z` side.
    pub back: FlowBc3D,
    /// High `z` side.
    pub front: FlowBc3D,
}

impl FlowBounds3D {
    /// No-slip walls on every side (a closed tank).
    pub fn no_slip() -> Self {
        Self {
            left: FlowBc3D::NoSlip,
            right: FlowBc3D::NoSlip,
            bottom: FlowBc3D::NoSlip,
            top: FlowBc3D::NoSlip,
            back: FlowBc3D::NoSlip,
            front: FlowBc3D::NoSlip,
        }
    }

    /// Periodic in all three directions.
    pub fn periodic() -> Self {
        Self {
            left: FlowBc3D::Periodic,
            right: FlowBc3D::Periodic,
            bottom: FlowBc3D::Periodic,
            top: FlowBc3D::Periodic,
            back: FlowBc3D::Periodic,
            front: FlowBc3D::Periodic,
        }
    }

    /// Periodic streamwise (`x`), no-slip channel walls (`y`), periodic span
    /// (`z`): a duct.
    pub fn channel() -> Self {
        Self {
            left: FlowBc3D::Periodic,
            right: FlowBc3D::Periodic,
            bottom: FlowBc3D::NoSlip,
            top: FlowBc3D::NoSlip,
            back: FlowBc3D::Periodic,
            front: FlowBc3D::Periodic,
        }
    }

    /// Uniform inflow on the low `x` side, zero-gradient outflow on the high
    /// `x` side, no-slip channel walls (`y`), and a periodic span (`z`).
    ///
    /// The inflow speed is set by [`FlowConfig3D::inflow_velocity`].
    pub fn inflow_outflow() -> Self {
        Self {
            left: FlowBc3D::Inflow,
            right: FlowBc3D::Outflow,
            bottom: FlowBc3D::NoSlip,
            top: FlowBc3D::NoSlip,
            back: FlowBc3D::Periodic,
            front: FlowBc3D::Periodic,
        }
    }
}

impl Default for FlowBounds3D {
    fn default() -> Self {
        Self::no_slip()
    }
}

/// The Boussinesq coupling constants with a 3D gravity vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Buoyancy3D {
    /// Gravitational acceleration in m/s², e.g. `[0.0, -9.81, 0.0]`.
    pub gravity: [f64; 3],
    /// Volumetric thermal expansion coefficient in 1/K.
    pub beta: f64,
    /// Reference temperature in K.
    pub t_ref: f64,
}

impl Buoyancy3D {
    /// Builds the coupling from a gravity vector and material data.
    pub fn new(gravity: [f64; 3], beta: f64, t_ref: f64) -> Self {
        Self {
            gravity,
            beta,
            t_ref,
        }
    }

    /// Reads `β` and `T_ref` from a material and pairs them with `gravity`.
    pub fn from_material(gravity: [f64; 3], material: &Material) -> Self {
        Self::new(
            gravity,
            material.thermal_expansion(),
            material.reference_temperature(),
        )
    }

    /// Buoyant acceleration `-β (T - T_ref) g` at a temperature in K.
    pub fn acceleration(&self, temperature: f64) -> [f64; 3] {
        let deviation = -self.beta * (temperature - self.t_ref);
        [
            deviation * self.gravity[0],
            deviation * self.gravity[1],
            deviation * self.gravity[2],
        ]
    }

    /// Buoyant force per unit volume `ρ₀ g β (T - T_ref)` at a temperature.
    pub fn force_per_volume(&self, density: f64, temperature: f64) -> [f64; 3] {
        let acceleration = self.acceleration(temperature);
        [
            density * acceleration[0],
            density * acceleration[1],
            density * acceleration[2],
        ]
    }
}

/// Brinkman penalization parameters for an immersed 3D body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brinkman3D {
    /// Penalty time `η` in seconds; smaller is a stiffer, better no-slip.
    pub penalty_time: f64,
    /// Velocity the body centre enforces, in m/s (zero for a fixed body).
    pub solid_velocity: [f64; 3],
    /// Angular velocity of the body about [`Self::solid_pivot`], in rad/s.
    pub solid_angular_velocity: [f64; 3],
    /// Pivot of the body's rotation (its centre), in metres.
    pub solid_pivot: [f64; 3],
    /// Penalization passes per step, applied before the pressure projection.
    pub passes: usize,
}

impl Brinkman3D {
    /// A stationary body with penalty time `penalty_time`.
    pub fn new(penalty_time: f64) -> Self {
        Self {
            penalty_time,
            solid_velocity: [0.0; 3],
            solid_angular_velocity: [0.0; 3],
            solid_pivot: [0.0; 3],
            passes: 2,
        }
    }

    /// A body moving with a prescribed velocity.
    pub fn moving(penalty_time: f64, solid_velocity: [f64; 3]) -> Self {
        Self {
            penalty_time,
            solid_velocity,
            solid_angular_velocity: [0.0; 3],
            solid_pivot: [0.0; 3],
            passes: 2,
        }
    }

    /// The rigid-body velocity at `point`: centre translation plus the
    /// tangential field `ω × (x - x_c)` of the rotation.
    pub fn solid_velocity_at(&self, point: [f64; 3]) -> [f64; 3] {
        let dx = point[0] - self.solid_pivot[0];
        let dy = point[1] - self.solid_pivot[1];
        let dz = point[2] - self.solid_pivot[2];
        let omega = self.solid_angular_velocity;
        [
            self.solid_velocity[0] + omega[1] * dz - omega[2] * dy,
            self.solid_velocity[1] + omega[2] * dx - omega[0] * dz,
            self.solid_velocity[2] + omega[0] * dy - omega[1] * dx,
        ]
    }

    /// Per-step decay factor `exp(-dt / η)`.
    pub fn decay(&self, dt: f64) -> f64 {
        (-dt / self.penalty_time).exp()
    }
}

/// Physical and numerical settings for an [`IncompressibleFlow3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowConfig3D {
    /// Kinematic viscosity `ν = μ / ρ₀` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density `ρ₀` in kg/m³, used only for reporting impulses.
    pub density: f64,
    /// Body acceleration in m/s² (for example a driving pressure gradient).
    pub body_force: [f64; 3],
    /// Optional Boussinesq coupling.
    pub buoyancy: Option<Buoyancy3D>,
    /// Optional immersed no-slip penalization.
    pub brinkman: Option<Brinkman3D>,
    /// Boundary conditions.
    pub bounds: FlowBounds3D,
    /// Tangential velocity of the `z = z_max` lid, in m/s.
    ///
    /// The `x` and `y` components mirror their ghosts across the moving wall,
    /// so a nonzero value drives a lid-driven cavity; the normal `z` component
    /// is ignored. Zero is a stationary no-slip wall, and the velocity is
    /// ignored when the `z = z_max` side is periodic.
    pub lid_velocity: [f64; 3],
    /// Uniform normal inflow speed for any [`FlowBc3D::Inflow`] side, in m/s.
    ///
    /// Ignored unless at least one side is an inlet.
    pub inflow_velocity: f64,
    /// Momentum advection reconstruction.
    pub advection: AdvectionScheme,
    /// Relative tolerance of the pressure Poisson solve.
    pub pressure_tolerance: f64,
    /// Cap on conjugate-gradient iterations.
    pub pressure_max_iterations: usize,
    /// Absolute acceptance threshold on the post-projection divergence
    /// `max |div v|` over the fluid cells, in s⁻¹ (default `1e-4`).
    ///
    /// A step whose post-projection divergence exceeds this value is rejected
    /// with [`FlowError3D::DivergenceExceeded`], even when the relative Poisson
    /// residual is inside [`Self::pressure_tolerance`].
    pub divergence_tolerance: f64,
}

impl FlowConfig3D {
    /// Defaults for a fluid of kinematic viscosity `kinematic_viscosity`:
    /// unit density, no forcing, no-slip walls and TVD-limited second-order
    /// upwind momentum advection.
    pub fn new(kinematic_viscosity: f64) -> Self {
        Self {
            kinematic_viscosity,
            density: 1.0,
            body_force: [0.0; 3],
            buoyancy: None,
            brinkman: None,
            bounds: FlowBounds3D::no_slip(),
            lid_velocity: [0.0; 3],
            inflow_velocity: 0.0,
            advection: AdvectionScheme::LimitedSecondOrderUpwind,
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
    pub fn with_body_force(mut self, body_force: [f64; 3]) -> Self {
        self.body_force = body_force;
        self
    }

    /// Enables Boussinesq buoyancy.
    pub fn with_buoyancy(mut self, buoyancy: Buoyancy3D) -> Self {
        self.buoyancy = Some(buoyancy);
        self
    }

    /// Enables Brinkman penalization.
    pub fn with_brinkman(mut self, brinkman: Brinkman3D) -> Self {
        self.brinkman = Some(brinkman);
        self
    }

    /// Sets the boundary conditions.
    pub fn with_bounds(mut self, bounds: FlowBounds3D) -> Self {
        self.bounds = bounds;
        self
    }

    /// Sets the tangential velocity of the `z = z_max` lid, in m/s.
    pub fn with_lid_velocity(mut self, lid_velocity: [f64; 3]) -> Self {
        self.lid_velocity = lid_velocity;
        self
    }

    /// Sets the uniform normal speed of any inflow side.
    pub fn with_inflow_velocity(mut self, inflow_velocity: f64) -> Self {
        self.inflow_velocity = inflow_velocity;
        self
    }

    /// Selects the momentum advection reconstruction.
    pub fn with_advection(mut self, advection: AdvectionScheme) -> Self {
        self.advection = advection;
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

/// Why a 3D flow operation could not be carried out.
#[derive(Clone, Debug, PartialEq)]
pub enum FlowError3D {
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
        /// Configured [`FlowConfig3D::divergence_tolerance`], in s⁻¹.
        tolerance: f64,
    },
    /// A configuration parameter was invalid or inconsistent.
    InvalidConfig(&'static str),
}

impl std::fmt::Display for FlowError3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlowError3D::NonPositiveDt => write!(f, "time step must be positive"),
            FlowError3D::NonFiniteDt => write!(f, "time step must be finite"),
            FlowError3D::InvalidViscosity => {
                write!(f, "kinematic viscosity must be non-negative and finite")
            }
            FlowError3D::InvalidDensity => write!(f, "density must be positive and finite"),
            FlowError3D::MissingTemperature => {
                write!(
                    f,
                    "buoyancy is enabled but no temperature field was supplied"
                )
            }
            FlowError3D::SolidGridMismatch => write!(f, "solid region belongs to another grid"),
            FlowError3D::PressureFailed {
                iterations,
                residual,
            } => write!(
                f,
                "pressure solve stopped after {iterations} iterations at relative residual {residual:e}"
            ),
            FlowError3D::DivergenceExceeded {
                max_divergence,
                tolerance,
            } => write!(
                f,
                "post-projection divergence {max_divergence:e} s^-1 exceeds the absolute tolerance {tolerance:e} s^-1"
            ),
            FlowError3D::InvalidConfig(message) => {
                write!(f, "invalid 3D flow configuration: {message}")
            }
        }
    }
}

impl std::error::Error for FlowError3D {}

/// Per-term momentum impulse carried by one step, in kg·m/s.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowImpulse3D {
    /// Advective momentum impulse.
    pub advective: [f64; 3],
    /// Viscous momentum impulse.
    pub viscous: [f64; 3],
    /// Pressure-gradient momentum impulse.
    pub pressure: [f64; 3],
    /// Body-force momentum impulse.
    pub body: [f64; 3],
    /// Buoyancy momentum impulse.
    pub buoyancy: [f64; 3],
    /// Brinkman drag momentum impulse.
    pub drag: [f64; 3],
}

/// Angular impulses about the body pivot, one per momentum term, in kg·m²/s.
///
/// The sums have the sign of angular momentum delivered to the fluid; the
/// reaction `-penalty_torque` is delivered to the body. Together they make the
/// spatial ledger that [`FlowStep3D::angular_impulse`] reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowAngularImpulse3D {
    /// Angular impulse of the advective tendency.
    pub advective: [f64; 3],
    /// Angular impulse of the viscous tendency.
    pub viscous: [f64; 3],
    /// Angular impulse of the pressure projection (fluid faces only).
    pub pressure: [f64; 3],
    /// Angular impulse of a uniform body force.
    pub body: [f64; 3],
    /// Angular impulse of the Boussinesq buoyancy force.
    pub buoyancy: [f64; 3],
    /// Angular momentum carried into the domain by the boundary flux.
    pub inflow: [f64; 3],
    /// Angular momentum carried out of the domain by the boundary flux.
    pub outflow: [f64; 3],
    /// Angular impulse from tying duplicated periodic faces together (or
    /// pinning a wall face) in the boundary-condition pass.
    pub enforcement: [f64; 3],
}

/// Momentum totals before and after a run, with the impulse budget.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MomentumReport3D {
    /// Total momentum at the start.
    pub initial: [f64; 3],
    /// Total momentum at the end.
    pub final_momentum: [f64; 3],
    /// Momentum carried into the domain through the boundary.
    pub inflow: [f64; 3],
    /// Momentum carried out of the domain through the boundary.
    pub outflow: [f64; 3],
    /// Advective momentum impulse accumulated over the run.
    pub advective: [f64; 3],
    /// Viscous momentum impulse accumulated over the run.
    pub viscous: [f64; 3],
    /// Pressure-gradient impulse accumulated over the run.
    pub pressure: [f64; 3],
    /// Body-force impulse accumulated over the run.
    pub body: [f64; 3],
    /// Buoyancy impulse accumulated over the run.
    pub buoyancy: [f64; 3],
    /// Brinkman drag impulse accumulated over the run.
    pub drag: [f64; 3],
    /// `P_final - P_initial`.
    pub accumulated: [f64; 3],
    /// Unexplained momentum change (should be at round-off).
    pub residual: [f64; 3],
}

impl MomentumReport3D {
    /// Residual magnitude relative to the largest momentum or impulse scale.
    pub fn residual_relative(&self) -> f64 {
        let scale = magnitude3(self.initial)
            .max(magnitude3(self.final_momentum))
            .max(magnitude3(self.inflow))
            .max(magnitude3(self.outflow))
            .max(magnitude3(self.pressure))
            .max(magnitude3(self.advective))
            .max(magnitude3(self.viscous))
            .max(magnitude3(self.body))
            .max(magnitude3(self.buoyancy))
            .max(magnitude3(self.drag))
            .max(f64::MIN_POSITIVE);
        magnitude3(self.residual) / scale
    }
}

impl std::fmt::Display for MomentumReport3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "momentum balance (x, y, z in kg·m/s)")?;
        let mut row = |label: &str, v: [f64; 3]| -> std::fmt::Result {
            writeln!(
                f,
                "  {label:<9} ({:>13.6e}, {:>13.6e}, {:>13.6e})",
                v[0], v[1], v[2]
            )
        };
        row("initial", self.initial)?;
        row("final", self.final_momentum)?;
        row("in", self.inflow)?;
        row("out", self.outflow)?;
        row("accum", self.accumulated)?;
        row("advect", self.advective)?;
        row("viscous", self.viscous)?;
        row("pressure", self.pressure)?;
        row("body", self.body)?;
        row("buoyancy", self.buoyancy)?;
        row("drag", self.drag)?;
        write!(
            f,
            "  residual  ({:>13.6e}, {:>13.6e}, {:>13.6e})  rel {:>9.2e}",
            self.residual[0],
            self.residual[1],
            self.residual[2],
            self.residual_relative()
        )
    }
}

/// Accumulates the per-step impulse budget into a [`MomentumReport3D`].
#[derive(Clone, Debug, Default)]
pub struct MomentumBalance3D {
    initial: [f64; 3],
    inflow: [f64; 3],
    outflow: [f64; 3],
    impulse: FlowImpulse3D,
}

impl MomentumBalance3D {
    /// Starts a budget from the current total momentum.
    pub fn begin(initial: [f64; 3]) -> Self {
        Self {
            initial,
            ..Self::default()
        }
    }

    /// Adds one step's impulses and boundary amounts.
    pub fn account(&mut self, impulse: &FlowImpulse3D, inflow: [f64; 3], outflow: [f64; 3]) {
        add3(&mut self.impulse.advective, &impulse.advective);
        add3(&mut self.impulse.viscous, &impulse.viscous);
        add3(&mut self.impulse.pressure, &impulse.pressure);
        add3(&mut self.impulse.body, &impulse.body);
        add3(&mut self.impulse.buoyancy, &impulse.buoyancy);
        add3(&mut self.impulse.drag, &impulse.drag);
        add3(&mut self.inflow, &inflow);
        add3(&mut self.outflow, &outflow);
    }

    /// Closes the budget against the final total momentum.
    pub fn finish(&self, final_momentum: [f64; 3]) -> MomentumReport3D {
        let mut total = [0.0; 3];
        add3(&mut total, &self.impulse.advective);
        add3(&mut total, &self.impulse.viscous);
        add3(&mut total, &self.impulse.pressure);
        add3(&mut total, &self.impulse.body);
        add3(&mut total, &self.impulse.buoyancy);
        add3(&mut total, &self.impulse.drag);
        for (k, sum) in total.iter_mut().enumerate() {
            *sum += self.inflow[k] - self.outflow[k];
        }
        let mut accumulated = [0.0; 3];
        let mut residual = [0.0; 3];
        for k in 0..3 {
            accumulated[k] = final_momentum[k] - self.initial[k];
            residual[k] = accumulated[k] - total[k];
        }
        MomentumReport3D {
            initial: self.initial,
            final_momentum,
            inflow: self.inflow,
            outflow: self.outflow,
            advective: self.impulse.advective,
            viscous: self.impulse.viscous,
            pressure: self.impulse.pressure,
            body: self.impulse.body,
            buoyancy: self.impulse.buoyancy,
            drag: self.impulse.drag,
            accumulated,
            residual,
        }
    }
}

/// The momentum predictor of one 3D flow step, before the pressure projection.
#[derive(Clone, Debug)]
pub struct MomentumPrediction3D {
    /// Step length actually taken, in seconds.
    pub dt: f64,
    /// Predicted face velocity `v*` after advection, viscosity, buoyancy and
    /// Brinkman penalization.
    pub velocity: FaceVector3D,
    /// Momentum the Brinkman penalty removed from the fluid, kg·m/s.
    pub drag: [f64; 3],
    /// Torque impulse the penalty delivered, kg·m²/s.
    pub penalty_torque: [f64; 3],
}

struct PredictionData3D {
    dt: f64,
    adv_u: Scalar3D,
    adv_v: Scalar3D,
    adv_w: Scalar3D,
    lap_u: Scalar3D,
    lap_v: Scalar3D,
    lap_w: Scalar3D,
    buoy_u: Scalar3D,
    buoy_v: Scalar3D,
    buoy_w: Scalar3D,
    mask: Option<brinkman3d::FaceMask3D>,
    u_pred: Scalar3D,
    v_pred: Scalar3D,
    w_pred: Scalar3D,
    drag: [f64; 3],
    penalty_torque: [f64; 3],
}

/// The host predictor's advective, viscous and buoyancy face fields.
struct StepTerms3D {
    adv_u: Scalar3D,
    adv_v: Scalar3D,
    adv_w: Scalar3D,
    lap_u: Scalar3D,
    lap_v: Scalar3D,
    lap_w: Scalar3D,
    buoy_u: Scalar3D,
    buoy_v: Scalar3D,
    buoy_w: Scalar3D,
}

/// How the per-term impulse budget of a step is assembled.
enum StepImpulses3D {
    /// The host predictor kept the advective, viscous and buoyancy fields, so
    /// the budget is split term by term.
    Terms(Box<StepTerms3D>),
    /// An off-device predictor only supplies the predicted velocity and the
    /// penalty reaction; the non-drag change is booked as one advective lump.
    Lumped {
        momentum_before: [f64; 3],
        angular_before: [f64; 3],
    },
}

/// Diagnostics from one [`IncompressibleFlow3D::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStep3D {
    /// Step length actually taken, in seconds.
    pub dt: f64,
    /// Conjugate-gradient iterations used by the projection.
    pub pressure_iterations: usize,
    /// Relative residual the projection reached.
    pub pressure_residual: f64,
    /// Largest `|div v|` over the fluid domain right after the projection.
    pub max_divergence: f64,
    /// Largest local CFL number at this step.
    pub courant: f64,
    /// Largest face speed in m/s after the step.
    pub max_speed: f64,
    /// Effective slip speed on the body faces in m/s (0 without a body).
    pub slip_speed: f64,
    /// Angular impulse the Brinkman penalty transferred to the fluid about the
    /// configured body pivot, in kg·m²/s. Its reaction, `-penalty_torque / dt`,
    /// is the torque the fluid exerts on the body.
    pub penalty_torque: [f64; 3],
    /// Pressure impulse the projection delivers to the body volume, kg·m/s.
    ///
    /// The body faces are not evolved by the projection, so this is the share
    /// of the pressure force the fluid solve does not transmit to the body
    /// through the penalty. The momentum delivered to the body is its negative,
    /// matching the 2D [`FlowStep::body_pressure_impulse`](crate::flow::FlowStep::body_pressure_impulse).
    pub body_pressure_impulse: [f64; 3],
    /// Pressure angular impulse the projection delivers to the body volume
    /// about the configured body pivot, kg·m²/s, in the same sign convention as
    /// [`Self::body_pressure_impulse`]. The angular impulse delivered to the
    /// body is its negative.
    pub body_pressure_torque: [f64; 3],
    /// Per-term impulse budget for this step.
    pub impulse: FlowImpulse3D,
    /// Per-term angular impulse budget about the body pivot, kg·m²/s.
    pub angular_impulse: FlowAngularImpulse3D,
    /// Momentum carried into the domain over the step.
    pub inflow: [f64; 3],
    /// Momentum carried out of the domain over the step.
    pub outflow: [f64; 3],
}

/// Summary of [`IncompressibleFlow3D::run`].
#[derive(Clone, Debug)]
pub struct FlowRun3D {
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
    pub momentum: MomentumReport3D,
}

impl std::fmt::Display for FlowRun3D {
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

/// A staggered incompressible 3D flow solver.
#[derive(Clone, Debug)]
pub struct IncompressibleFlow3D {
    grid: Grid3D,
    config: FlowConfig3D,
    velocity: FaceVector3D,
    pressure: Scalar3D,
    time: f64,
    body_pivot: [f64; 3],
    buoyancy_acceleration: f64,
}

impl IncompressibleFlow3D {
    /// Builds a flow at rest on `grid`.
    ///
    /// # Errors
    ///
    /// Rejects a negative viscosity or a non-positive density.
    pub fn new(grid: Grid3D, config: FlowConfig3D) -> Result<Self, FlowError3D> {
        if !config.kinematic_viscosity.is_finite() || config.kinematic_viscosity < 0.0 {
            return Err(FlowError3D::InvalidViscosity);
        }
        if !config.density.is_finite() || config.density <= 0.0 {
            return Err(FlowError3D::InvalidDensity);
        }
        if !config.pressure_tolerance.is_finite() || config.pressure_tolerance <= 0.0 {
            return Err(FlowError3D::InvalidConfig(
                "pressure tolerance must be positive and finite",
            ));
        }
        if !config.divergence_tolerance.is_finite() || config.divergence_tolerance <= 0.0 {
            return Err(FlowError3D::InvalidConfig(
                "divergence tolerance must be positive and finite",
            ));
        }
        if !config.body_force.iter().all(|v| v.is_finite()) {
            return Err(FlowError3D::InvalidConfig("body force must be finite"));
        }
        if !config.lid_velocity.iter().all(|v| v.is_finite()) {
            return Err(FlowError3D::InvalidConfig("lid velocity must be finite"));
        }
        if !config.inflow_velocity.is_finite() {
            return Err(FlowError3D::InvalidConfig("inflow velocity must be finite"));
        }
        if let Some(buoyancy) = config.buoyancy
            && (!buoyancy.gravity.iter().all(|v| v.is_finite())
                || !buoyancy.beta.is_finite()
                || !buoyancy.t_ref.is_finite())
        {
            return Err(FlowError3D::InvalidConfig(
                "buoyancy parameters must be finite",
            ));
        }
        if let Some(brinkman) = config.brinkman {
            if !brinkman.penalty_time.is_finite() || brinkman.penalty_time <= 0.0 {
                return Err(FlowError3D::InvalidConfig(
                    "Brinkman penalty time must be positive and finite",
                ));
            }
            if !brinkman.solid_velocity.iter().all(|v| v.is_finite())
                || !brinkman
                    .solid_angular_velocity
                    .iter()
                    .all(|v| v.is_finite())
                || !brinkman.solid_pivot.iter().all(|v| v.is_finite())
            {
                return Err(FlowError3D::InvalidConfig(
                    "Brinkman solid kinematics must be finite",
                ));
            }
        }
        if (config.bounds.left == FlowBc3D::Periodic) != (config.bounds.right == FlowBc3D::Periodic)
            || (config.bounds.bottom == FlowBc3D::Periodic)
                != (config.bounds.top == FlowBc3D::Periodic)
            || (config.bounds.back == FlowBc3D::Periodic)
                != (config.bounds.front == FlowBc3D::Periodic)
        {
            return Err(FlowError3D::InvalidConfig(
                "periodic boundaries must be paired on opposite sides",
            ));
        }
        let mut velocity = FaceVector3D::zero(&grid);
        let walls = momentum3d::WallMotion3D {
            bounds: config.bounds,
            lid_velocity: config.lid_velocity,
            inflow_velocity: config.inflow_velocity,
        };
        // Hold prescribed boundary values from the initial state so an inlet
        // carries its momentum from t = 0 and the open-domain budget has no
        // startup jump.
        momentum3d::enforce_velocity_bounds(
            &mut velocity.x,
            &mut velocity.y,
            &mut velocity.z,
            &grid,
            walls,
        );
        let mut pressure = Scalar3D::cell(grid.clone());
        pressure.set_bounds(momentum3d::pressure_bounds(config.bounds));
        Ok(Self {
            grid,
            config,
            velocity,
            pressure,
            time: 0.0,
            body_pivot: [0.0; 3],
            buoyancy_acceleration: 0.0,
        })
    }

    /// The grid the flow is discretised on.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// The active configuration.
    pub fn config(&self) -> &FlowConfig3D {
        &self.config
    }

    /// Current face velocity.
    pub fn velocity(&self) -> &FaceVector3D {
        &self.velocity
    }

    /// Current cell pressure in Pa (from the last projection).
    pub fn pressure(&self) -> &Scalar3D {
        &self.pressure
    }

    /// Simulated time in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Total momentum `∫ ρ v dV` in kg·m/s.
    pub fn momentum(&self) -> [f64; 3] {
        balance3d::momentum(&self.velocity, &self.grid, self.config.density)
    }

    /// Sets the velocity the Brinkman penalty enforces on the immersed body.
    ///
    /// The no-slip condition is applied toward this velocity, not zero, so a
    /// translating body drags the fluid with it. Does nothing when no
    /// [`Brinkman3D`] penalty is configured.
    pub fn set_body_velocity(&mut self, velocity: [f64; 3]) {
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_velocity = velocity;
        }
    }

    /// Sets the angular velocity (rad/s) the Brinkman penalty enforces about
    /// the body pivot, so the solid velocity field is
    /// `v_centre + ω × (x - pivot)`. Does nothing when no [`Brinkman3D`]
    /// penalty is configured.
    pub fn set_body_angular_velocity(&mut self, angular_velocity: [f64; 3]) {
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_angular_velocity = angular_velocity;
        }
    }

    /// Sets the point about which the penalty torque and the body's rotation
    /// are measured (the body centre), in metres.
    pub fn set_body_pivot(&mut self, pivot: [f64; 3]) {
        self.body_pivot = pivot;
        if let Some(brinkman) = self.config.brinkman.as_mut() {
            brinkman.solid_pivot = pivot;
        }
    }

    /// Angular momentum `∫ ρ (x × v) dV` of the velocity field about the body
    /// pivot, in kg·m²/s.
    pub fn angular_momentum(&self) -> [f64; 3] {
        let [lx, ly, lz] = balance3d::angular_momentum(
            &self.velocity.x,
            &self.velocity.y,
            &self.velocity.z,
            &self.grid,
            self.body_pivot,
        );
        let rho = self.config.density;
        [rho * lx, rho * ly, rho * lz]
    }

    /// Computes the body pressure impulse and torque from a cell-centred
    /// kinematic pressure potential without mutating the flow.
    ///
    /// `potential` is the flat row-major `i + nx * (j + ny * k)` kinematic
    /// pressure `φ = p / ρ` with solid cells pinned to zero, as produced by the
    /// 3D pressure projection solvers (in particular the device projection in
    /// `physis-gpu`). The result uses this flow's pressure boundary conditions,
    /// density, body pivot and the same body-face stencil, weights and sign
    /// conventions as [`Self::step`], so an off-device projection can deliver
    /// the same pressure force and torque to a moving body. The momentum and
    /// torque delivered to the body are the negatives of the returned values.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive or non-finite step, a solid region on another
    /// grid, or a potential whose length does not match the grid.
    pub fn body_pressure_response_from_potential(
        &self,
        potential: &[f64],
        body: &Region3D,
        dt: f64,
    ) -> Result<([f64; 3], [f64; 3]), FlowError3D> {
        if !dt.is_finite() {
            return Err(FlowError3D::NonFiniteDt);
        }
        if dt <= 0.0 {
            return Err(FlowError3D::NonPositiveDt);
        }
        if !body.matches(&self.grid) {
            return Err(FlowError3D::SolidGridMismatch);
        }
        let grid = &self.grid;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        if potential.len() != nx * ny * nz {
            return Err(FlowError3D::InvalidConfig(
                "pressure potential length does not match the grid",
            ));
        }
        let mut kinematic = Scalar3D::cell(grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    kinematic.set_value(i, j, k, potential[grid.flat_index(i, j, k)]);
                }
            }
        }
        kinematic.set_bounds(momentum3d::pressure_bounds(self.config.bounds));
        let gradient = kinematic.gradient();
        let wrap = [
            self.config.bounds.left == FlowBc3D::Periodic
                && self.config.bounds.right == FlowBc3D::Periodic,
            self.config.bounds.bottom == FlowBc3D::Periodic
                && self.config.bounds.top == FlowBc3D::Periodic,
            self.config.bounds.back == FlowBc3D::Periodic
                && self.config.bounds.front == FlowBc3D::Periodic,
        ];
        let mask = brinkman3d::FaceMask3D::build(grid, body, wrap);
        let rho = self.config.density;
        let volume = grid.volume();
        let [x0, y0, z0] = grid.origin();
        let pivot = self.body_pivot;
        let scale = rho * dt * volume;
        let (mut impulse, mut torque) = self.contact_response(&kinematic, body, dt);
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let (ry, rz) = (y - pivot[1], z - pivot[2]);
                for i in 0..=nx {
                    if !mask.u_at(grid, i, j, k) {
                        continue;
                    }
                    let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                    let force =
                        scale * weight * gradient.x.value(i as isize, j as isize, k as isize);
                    impulse[0] += force;
                    torque[1] += rz * force;
                    torque[2] -= ry * force;
                }
            }
        }
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            let rz = z - pivot[2];
            for j in 0..=ny {
                let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                for i in 0..nx {
                    if !mask.v_at(grid, i, j, k) {
                        continue;
                    }
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let force =
                        scale * weight * gradient.y.value(i as isize, j as isize, k as isize);
                    impulse[1] += force;
                    torque[0] -= rz * force;
                    torque[2] += (x - pivot[0]) * force;
                }
            }
        }
        for k in 0..=nz {
            let weight = if k == 0 || k == nz { 0.5 } else { 1.0 };
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                for i in 0..nx {
                    if !mask.w_at(grid, i, j, k) {
                        continue;
                    }
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let force =
                        scale * weight * gradient.z.value(i as isize, j as isize, k as isize);
                    impulse[2] += force;
                    torque[0] += (y - pivot[1]) * force;
                    torque[1] -= (x - pivot[0]) * force;
                }
            }
        }
        Ok((impulse, torque))
    }

    /// Impulse and torque of the pressure under a body that touches a closed
    /// wall; zero for any other body. See [`crate::flow::contact_pressure`].
    fn contact_response(
        &self,
        kinematic: &Scalar3D,
        body: &Region3D,
        dt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let grid = &self.grid;
        let bounds = self.config.bounds;
        let sides = [
            [bounds.left, bounds.right],
            [bounds.bottom, bounds.top],
            [bounds.back, bounds.front],
        ];
        let origin = grid.origin();
        let spacing = [grid.dx(), grid.dy(), grid.dz()];
        let mut impulse = [0.0; 3];
        let mut torque = [0.0; 3];
        for (axis, face, force) in crate::flow::contact_pressure(
            body.cells().map(|(i, j, k)| [i, j, k]),
            [grid.nx(), grid.ny(), grid.nz()],
            spacing,
            |axis, high| {
                matches!(
                    sides[axis][usize::from(high)],
                    FlowBc3D::NoSlip | FlowBc3D::Inflow
                )
            },
            |[i, j, k]| body.contains(i, j, k),
            |[i, j, k]| kinematic.value(i as isize, j as isize, k as isize),
        ) {
            let force = self.config.density * dt * force;
            let arm: [f64; 3] = std::array::from_fn(|a| {
                origin[a] + (face[a] as f64 + 0.5) * spacing[a] - self.body_pivot[a]
            });
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            impulse[axis] += force;
            torque[next] += arm[last] * force;
            torque[last] -= arm[next] * force;
        }
        (impulse, torque)
    }

    /// Sets every penalized face of `body` to the current rigid-body velocity.
    ///
    /// A released body has to start this way: the fluid cells inside it move
    /// with it, and [`RigidBody3D::carried_mass`] discounts their inertia on
    /// that basis.
    pub fn impose_body_velocity(&mut self, body: &Region3D) {
        let Some(brinkman) = self.config.brinkman else {
            return;
        };
        let bounds = self.config.bounds;
        let wrap = [
            bounds.left == FlowBc3D::Periodic && bounds.right == FlowBc3D::Periodic,
            bounds.bottom == FlowBc3D::Periodic && bounds.top == FlowBc3D::Periodic,
            bounds.back == FlowBc3D::Periodic && bounds.front == FlowBc3D::Periodic,
        ];
        let grid = self.grid.clone();
        let mask = brinkman3d::FaceMask3D::build(&grid, body, wrap);
        // An infinite step leaves exactly the target velocity.
        brinkman3d::penalize(
            &mut self.velocity.x,
            &mut self.velocity.y,
            &mut self.velocity.z,
            &grid,
            &mask,
            &brinkman,
            f64::INFINITY,
        );
        let walls = self.walls();
        momentum3d::enforce_velocity_bounds(
            &mut self.velocity.x,
            &mut self.velocity.y,
            &mut self.velocity.z,
            &grid,
            walls,
        );
    }

    /// Fills the face velocity from a function of the face-centre position.
    pub fn set_velocity_fn(&mut self, mut f: impl FnMut(f64, f64, f64) -> [f64; 3]) {
        let grid = self.grid.clone();
        let [x0, y0, z0] = grid.origin();
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..=grid.nx() {
                    let x = x0 + i as f64 * grid.dx();
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    let z = z0 + (k as f64 + 0.5) * grid.dz();
                    let [u, _, _] = f(x, y, z);
                    self.velocity.x.set(i, j, k, [u]);
                }
            }
        }
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let y = y0 + j as f64 * grid.dy();
                    let z = z0 + (k as f64 + 0.5) * grid.dz();
                    let [_, v, _] = f(x, y, z);
                    self.velocity.y.set(i, j, k, [v]);
                }
            }
        }
        for k in 0..=grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    let z = z0 + k as f64 * grid.dz();
                    let [_, _, w] = f(x, y, z);
                    self.velocity.z.set(i, j, k, [w]);
                }
            }
        }
        let walls = self.walls();
        momentum3d::enforce_velocity_bounds(
            &mut self.velocity.x,
            &mut self.velocity.y,
            &mut self.velocity.z,
            &grid,
            walls,
        );
    }

    /// Overwrites the face velocity with an existing field and enforces walls.
    pub fn set_velocity(&mut self, velocity: FaceVector3D) {
        self.velocity = velocity;
        let grid = self.grid.clone();
        let walls = self.walls();
        momentum3d::enforce_velocity_bounds(
            &mut self.velocity.x,
            &mut self.velocity.y,
            &mut self.velocity.z,
            &grid,
            walls,
        );
    }

    fn walls(&self) -> momentum3d::WallMotion3D {
        momentum3d::WallMotion3D {
            bounds: self.config.bounds,
            lid_velocity: self.config.lid_velocity,
            inflow_velocity: self.config.inflow_velocity,
        }
    }

    /// The scalar transport model for advecting temperature with the current
    /// velocity, using the supplied diffusivity and capacity fields.
    ///
    /// Temperature is advected with the TVD-limited second-order upwind
    /// reconstruction, as in 2D. The coupled path carries a temperature
    /// discontinuity at every immersed body (a 600 K solid against 293 K
    /// water), and an unlimited reconstruction extrapolates across that jump:
    /// it leaves fluid below ambient beside the body. Buoyancy turns a
    /// temperature error into a force, `a = -β (T - T_ref) g`, so a handful of
    /// kelvin of overshoot becomes a flow several times stronger than the
    /// physical O(1 K) signal and sets the direction of the velocity field.
    /// The minmod limiter in
    /// [`AdvectionScheme::LimitedSecondOrderUpwind`] caps the reconstruction
    /// slope at the smaller one-sided difference, so across the jump the face
    /// value collapses to the upstream cell and the transported temperature —
    /// and with it the buoyant force — stays inside the range of the known
    /// field. On the smooth parts of the plume the limiter is inactive and the
    /// scheme is second-order accurate.
    pub fn thermal_model(
        &self,
        capacity: &Scalar3D,
        diffusivity: &Scalar3D,
    ) -> AdvectionDiffusion3D {
        AdvectionDiffusion3D::from_fields(self.velocity.clone(), diffusivity.clone())
            .with_capacity(capacity.clone())
            .with_scheme(AdvectionScheme::LimitedSecondOrderUpwind)
            .with_bounds(momentum3d::cell_bounds(self.config.bounds))
    }

    /// Projects heat transport in a closed tank relative to a rigid body.
    ///
    /// Moving the material mask transfers the swept volume separately. Set
    /// its normal flux to zero here, then restore zero divergence in the
    /// remaining fluid. Merely deleting the body faces creates local sources
    /// even in a constant temperature field.
    pub fn relative_thermal_velocity(
        &self,
        region: &Region3D,
    ) -> Result<FaceVector3D, FlowError3D> {
        if !region.matches(&self.grid) {
            return Err(FlowError3D::SolidGridMismatch);
        }
        let close_faces = |velocity: &mut FaceVector3D| {
            for (i, j, k) in region.cells() {
                velocity.x.set_value(i, j, k, 0.0);
                velocity.x.set_value(i + 1, j, k, 0.0);
                velocity.y.set_value(i, j, k, 0.0);
                velocity.y.set_value(i, j + 1, k, 0.0);
                velocity.z.set_value(i, j, k, 0.0);
                velocity.z.set_value(i, j, k + 1, 0.0);
            }
        };
        let mut velocity = self.velocity.clone();
        close_faces(&mut velocity);
        let mut rhs = velocity.divergence();
        for (i, j, k) in self.grid.iter_cells() {
            rhs.set_value(i, j, k, -rhs.value(i as isize, j as isize, k as isize));
        }
        let tolerance = 1e-12;
        let poisson = pressure3d::solve_with_initial(
            &rhs,
            None,
            tolerance,
            25_000,
            crate::Bounds3D::neumann(),
            Some(region),
        );
        if !poisson.residual.is_finite() || poisson.residual > tolerance {
            return Err(FlowError3D::PressureFailed {
                iterations: poisson.iterations,
                residual: poisson.residual,
            });
        }
        let gradient = poisson.pressure.gradient();
        velocity.x.axpy(-1.0, &gradient.x);
        velocity.y.axpy(-1.0, &gradient.y);
        velocity.z.axpy(-1.0, &gradient.z);
        close_faces(&mut velocity);
        Ok(velocity)
    }

    /// Transport model used only to query the stability limit.
    fn stability_model(&self) -> AdvectionDiffusion3D {
        let mut model =
            AdvectionDiffusion3D::uniform(&self.grid, [0.0; 3], self.config.kinematic_viscosity);
        model.velocity = self.velocity.clone();
        model
    }

    /// Largest stable step from the combined advection, diffusion, body-force
    /// and last-seen buoyancy acceleration limits.
    ///
    /// When buoyancy is configured and no temperature has been seen yet, use
    /// [`Self::stable_dt_with_temperature`] to include the buoyant bound before
    /// the first step.
    pub fn stable_dt(&self, cfl: &CflControl3D) -> Option<f64> {
        self.stable_dt_with_acceleration(cfl, self.acceleration_bound())
    }

    /// Largest stable step including the body force and the buoyant
    /// acceleration of the supplied temperature field.
    pub fn stable_dt_with_temperature(
        &self,
        cfl: &CflControl3D,
        temperature: Option<&Scalar3D>,
    ) -> Option<f64> {
        self.stable_dt_with_acceleration(cfl, self.acceleration_bound_with_temperature(temperature))
    }

    fn stable_dt_with_acceleration(&self, cfl: &CflControl3D, acceleration: f64) -> Option<f64> {
        cfl.stable_dt_with_acceleration(&self.stability_model(), acceleration)
    }

    fn acceleration_bound(&self) -> f64 {
        self.config.body_force[0]
            .hypot(self.config.body_force[1])
            .hypot(self.config.body_force[2])
            + self.buoyancy_acceleration
    }

    fn acceleration_bound_with_temperature(&self, temperature: Option<&Scalar3D>) -> f64 {
        self.config.body_force[0]
            .hypot(self.config.body_force[1])
            .hypot(self.config.body_force[2])
            + self.buoyancy_acceleration_bound(temperature)
    }

    fn buoyancy_acceleration_bound(&self, temperature: Option<&Scalar3D>) -> f64 {
        let (Some(buoyancy), Some(temperature)) = (self.config.buoyancy, temperature) else {
            return 0.0;
        };
        let mut max: f64 = 0.0;
        for (i, j, k) in self.grid.iter_cells() {
            let value = temperature.value(i as isize, j as isize, k as isize);
            if !value.is_finite() {
                continue;
            }
            let acceleration = buoyancy.acceleration(value);
            let magnitude = acceleration[0]
                .hypot(acceleration[1])
                .hypot(acceleration[2]);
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
    /// Returns [`FlowError3D::NonPositiveDt`] or [`FlowError3D::NonFiniteDt`]
    /// for an invalid request.
    pub fn clamp_dt(&self, cfl: &CflControl3D, requested: f64) -> Result<f64, FlowError3D> {
        self.clamp_dt_with_acceleration(cfl, requested, self.acceleration_bound())
    }

    fn clamp_dt_with_acceleration(
        &self,
        cfl: &CflControl3D,
        requested: f64,
        acceleration: f64,
    ) -> Result<f64, FlowError3D> {
        if !requested.is_finite() {
            return Err(FlowError3D::NonFiniteDt);
        }
        if requested <= 0.0 {
            return Err(FlowError3D::NonPositiveDt);
        }
        Ok(match self.stable_dt_with_acceleration(cfl, acceleration) {
            Some(limit) if limit > 0.0 => requested.min(limit),
            Some(_) => return Err(FlowError3D::NonFiniteDt),
            None => requested,
        })
    }

    /// Advances the flow by one step.
    ///
    /// `temperature` is required when buoyancy is configured; `body` is the
    /// solid region for Brinkman penalization (ignored when no penalty is
    /// configured).
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    /// Predicts the momentum half of a step without projecting it.
    ///
    /// Advection, explicit viscosity, Boussinesq buoyancy and Brinkman
    /// penalization are applied on the staggered faces; the result is enforced
    /// on the boundary faces exactly as [`Self::step`] does before its pressure
    /// solve. An off-device predictor (for example the GPU kernel in
    /// `physis-gpu`) returns the same fields and feeds them to
    /// [`Self::step_from_prediction`].
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    pub fn predict_velocity(
        &self,
        cfl: &CflControl3D,
        dt_requested: f64,
        temperature: Option<&Scalar3D>,
        body: Option<&Region3D>,
    ) -> Result<MomentumPrediction3D, FlowError3D> {
        let data = self.predict_data(cfl, dt_requested, temperature, body)?;
        Ok(MomentumPrediction3D {
            dt: data.dt,
            velocity: FaceVector3D {
                x: data.u_pred,
                y: data.v_pred,
                z: data.w_pred,
            },
            drag: data.drag,
            penalty_torque: data.penalty_torque,
        })
    }

    fn predict_data(
        &self,
        cfl: &CflControl3D,
        dt_requested: f64,
        temperature: Option<&Scalar3D>,
        body: Option<&Region3D>,
    ) -> Result<PredictionData3D, FlowError3D> {
        let dt = self.clamp_dt_with_acceleration(
            cfl,
            dt_requested,
            self.acceleration_bound_with_temperature(temperature),
        )?;
        let grid = self.grid.clone();
        let bounds = self.config.bounds;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let nu = self.config.kinematic_viscosity;
        let rho = self.config.density;
        let body_force = self.config.body_force;

        if let Some(body) = body
            && !body.matches(&grid)
        {
            return Err(FlowError3D::SolidGridMismatch);
        }

        let mut u = self.velocity.x.clone();
        let mut v = self.velocity.y.clone();
        let mut w = self.velocity.z.clone();
        let walls = self.walls();
        // Leave outflow faces at their last projected values for the
        // predictor; the zero-gradient copy is imposed again after the
        // predictor, just before the projection.
        momentum3d::enforce_pinned_bounds(&mut u, &mut v, &mut w, &grid, walls);

        let (adv_cell_u, adv_cell_v, adv_cell_w) =
            momentum3d::advective_tendency(&u, &v, &w, &grid, walls, self.config.advection);
        let adv_u = momentum3d::face_interp_x(&adv_cell_u, &grid);
        let adv_v = momentum3d::face_interp_y(&adv_cell_v, &grid);
        let adv_w = momentum3d::face_interp_z(&adv_cell_w, &grid);
        let lap_u = momentum3d::laplacian_u(&u, &grid, walls);
        let lap_v = momentum3d::laplacian_v(&v, &grid, walls);
        let lap_w = momentum3d::laplacian_w(&w, &grid, walls);

        let wrap = [
            self.config.bounds.left == FlowBc3D::Periodic
                && self.config.bounds.right == FlowBc3D::Periodic,
            self.config.bounds.bottom == FlowBc3D::Periodic
                && self.config.bounds.top == FlowBc3D::Periodic,
            self.config.bounds.back == FlowBc3D::Periodic
                && self.config.bounds.front == FlowBc3D::Periodic,
        ];
        let mask = body.map(|region| brinkman3d::FaceMask3D::build(&grid, region, wrap));

        let mut buoy_u = Scalar3D::x_face(grid.clone());
        let mut buoy_v = Scalar3D::y_face(grid.clone());
        let mut buoy_w = Scalar3D::z_face(grid.clone());
        if let Some(buoyancy) = self.config.buoyancy {
            let temperature = temperature.ok_or(FlowError3D::MissingTemperature)?;
            // A face touching the immersed body is a solid boundary, not a
            // buoyant parcel; forcing it would only leak a spurious pressure
            // gradient.
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..=nx {
                        if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j, k)) {
                            continue;
                        }
                        let t = momentum3d::cell_mean_x(
                            temperature,
                            &grid,
                            i as isize,
                            j as isize,
                            k as isize,
                        );
                        buoy_u.set(i, j, k, [buoyancy.acceleration(t)[0]]);
                    }
                }
            }
            for k in 0..nz {
                for j in 0..=ny {
                    for i in 0..nx {
                        if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j, k)) {
                            continue;
                        }
                        let t = momentum3d::cell_mean_y(
                            temperature,
                            &grid,
                            i as isize,
                            j as isize,
                            k as isize,
                        );
                        buoy_v.set(i, j, k, [buoyancy.acceleration(t)[1]]);
                    }
                }
            }
            for k in 0..=nz {
                for j in 0..ny {
                    for i in 0..nx {
                        if mask.as_ref().is_some_and(|mask| mask.w_at(&grid, i, j, k)) {
                            continue;
                        }
                        let t = momentum3d::cell_mean_z(
                            temperature,
                            &grid,
                            i as isize,
                            j as isize,
                            k as isize,
                        );
                        buoy_w.set(i, j, k, [buoyancy.acceleration(t)[2]]);
                    }
                }
            }
        }

        let (iu0, iu1) = momentum3d::u_face_range(&grid, bounds);
        let (jv0, jv1) = momentum3d::v_face_range(&grid, bounds);
        let (kw0, kw1) = momentum3d::w_face_range(&grid, bounds);
        let mut u_pred = u.clone();
        let mut v_pred = v.clone();
        let mut w_pred = w.clone();
        for k in 0..nz {
            for j in 0..ny {
                for i in iu0..=iu1 {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let acc = adv_u.value(ii, jj, kk)
                        + nu * lap_u.value(ii, jj, kk)
                        + body_force[0]
                        + buoy_u.value(ii, jj, kk);
                    u_pred.set(i, j, k, [u.value(ii, jj, kk) + dt * acc]);
                }
            }
        }
        for k in 0..nz {
            for j in jv0..=jv1 {
                for i in 0..nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let acc = adv_v.value(ii, jj, kk)
                        + nu * lap_v.value(ii, jj, kk)
                        + body_force[1]
                        + buoy_v.value(ii, jj, kk);
                    v_pred.set(i, j, k, [v.value(ii, jj, kk) + dt * acc]);
                }
            }
        }
        for k in kw0..=kw1 {
            for j in 0..ny {
                for i in 0..nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let acc = adv_w.value(ii, jj, kk)
                        + nu * lap_w.value(ii, jj, kk)
                        + body_force[2]
                        + buoy_w.value(ii, jj, kk);
                    w_pred.set(i, j, k, [w.value(ii, jj, kk) + dt * acc]);
                }
            }
        }

        let mut drag = [0.0; 3];
        let mut penalty_torque = [0.0; 3];
        if let (Some(mask), Some(brinkman)) = (&mask, self.config.brinkman) {
            for _ in 0..brinkman.passes.max(1) {
                let before = self.weighted_velocity(&u_pred, &v_pred, &w_pred);
                let before_moment =
                    balance3d::angular_momentum(&u_pred, &v_pred, &w_pred, &grid, self.body_pivot);
                brinkman3d::penalize(
                    &mut u_pred,
                    &mut v_pred,
                    &mut w_pred,
                    &grid,
                    mask,
                    &brinkman,
                    dt,
                );
                if let Some(body) = body
                    && bounds == FlowBounds3D::no_slip()
                    && body.cells().any(|(i, j, k)| {
                        i == 0 || j == 0 || k == 0 || i + 1 == nx || j + 1 == ny || k + 1 == nz
                    })
                {
                    let faces = crate::flow::contact_velocities(
                        body.cells().map(|(i, j, k)| [i, j, k]),
                        [nx, ny, nz],
                        [grid.dx(), grid.dy(), grid.dz()],
                        |[i, j, k]| body.contains(i, j, k),
                        |axis, [i, j, k]| {
                            [&u_pred, &v_pred, &w_pred][axis]
                                .value(i as isize, j as isize, k as isize)
                        },
                    );
                    for (axis, [i, j, k], value) in faces {
                        [&mut u_pred, &mut v_pred, &mut w_pred][axis].set_value(i, j, k, value);
                    }
                }
                let after = self.weighted_velocity(&u_pred, &v_pred, &w_pred);
                let after_moment =
                    balance3d::angular_momentum(&u_pred, &v_pred, &w_pred, &grid, self.body_pivot);
                for k in 0..3 {
                    drag[k] += rho * (after[k] - before[k]);
                    penalty_torque[k] += rho * (after_moment[k] - before_moment[k]);
                }
            }
        }
        momentum3d::enforce_velocity_bounds(&mut u_pred, &mut v_pred, &mut w_pred, &grid, walls);

        Ok(PredictionData3D {
            dt,
            adv_u,
            adv_v,
            adv_w,
            lap_u,
            lap_v,
            lap_w,
            buoy_u,
            buoy_v,
            buoy_w,
            mask,
            u_pred,
            v_pred,
            w_pred,
            drag,
            penalty_torque,
        })
    }

    /// Advances the flow by one step.
    ///
    /// `temperature` is required when buoyancy is configured; `body` is the
    /// solid region for Brinkman penalization (ignored when no penalty is
    /// configured).
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    pub fn step(
        &mut self,
        cfl: &CflControl3D,
        dt_requested: f64,
        temperature: Option<&Scalar3D>,
        body: Option<&Region3D>,
    ) -> Result<FlowStep3D, FlowError3D> {
        let data = self.predict_data(cfl, dt_requested, temperature, body)?;
        let PredictionData3D {
            dt,
            adv_u,
            adv_v,
            adv_w,
            lap_u,
            lap_v,
            lap_w,
            buoy_u,
            buoy_v,
            buoy_w,
            mask,
            u_pred,
            v_pred,
            w_pred,
            drag,
            penalty_torque,
        } = data;
        let step = self.finish_step(
            cfl,
            dt,
            body,
            u_pred,
            v_pred,
            w_pred,
            mask,
            drag,
            penalty_torque,
            StepImpulses3D::Terms(Box::new(StepTerms3D {
                adv_u,
                adv_v,
                adv_w,
                lap_u,
                lap_v,
                lap_w,
                buoy_u,
                buoy_v,
                buoy_w,
            })),
        )?;
        if temperature.is_some() {
            self.buoyancy_acceleration = self.buoyancy_acceleration_bound(temperature);
        }
        Ok(step)
    }

    /// Stage a no-slip predictor for an external pressure projection.
    ///
    /// This is the intermediate handoff used by the coupled 3D GPU step.
    /// It books momentum through the prediction (including the penalty),
    /// leaving the pressure impulse and its diagnostics to the projector.
    /// The caller must complete the projection before using the flow for
    /// transport or for another step. The pressure residual is unbounded
    /// until that projector replaces the intermediate diagnostics.
    pub fn stage_for_device_projection(
        &mut self,
        cfl: &CflControl3D,
        prediction: MomentumPrediction3D,
    ) -> Result<FlowStep3D, FlowError3D> {
        use crate::grid3d::Location3D;

        let MomentumPrediction3D {
            dt,
            velocity,
            drag,
            penalty_torque,
        } = prediction;
        if self.config.bounds != FlowBounds3D::no_slip()
            || self.clamp_dt(cfl, dt)? < dt
            || !velocity.max_speed().is_finite()
            || !drag.iter().chain(&penalty_torque).all(|x| x.is_finite())
        {
            return Err(FlowError3D::InvalidConfig("invalid device prediction"));
        }
        for (field, location) in [
            (&velocity.x, Location3D::XFace),
            (&velocity.y, Location3D::YFace),
            (&velocity.z, Location3D::ZFace),
        ] {
            if field.grid() != &self.grid || field.location() != location {
                return Err(FlowError3D::InvalidConfig(
                    "device prediction grid mismatch",
                ));
            }
        }
        let before = self.momentum();
        let angular_before = self.angular_momentum();
        self.set_velocity(velocity);
        self.time += dt;
        let after = self.momentum();
        let angular_after = self.angular_momentum();
        let v = &self.velocity;
        Ok(FlowStep3D {
            dt,
            pressure_iterations: 0,
            pressure_residual: f64::INFINITY,
            max_divergence: v.divergence().max_abs(),
            courant: self.courant(&v.x, &v.y, &v.z, dt, cfl),
            max_speed: v.max_speed(),
            slip_speed: 0.0,
            penalty_torque,
            body_pressure_impulse: [0.0; 3],
            body_pressure_torque: [0.0; 3],
            impulse: FlowImpulse3D {
                advective: std::array::from_fn(|i| after[i] - before[i] - drag[i]),
                drag,
                ..FlowImpulse3D::default()
            },
            angular_impulse: FlowAngularImpulse3D {
                advective: std::array::from_fn(|i| {
                    angular_after[i] - angular_before[i] - penalty_torque[i]
                }),
                ..FlowAngularImpulse3D::default()
            },
            inflow: [0.0; 3],
            outflow: [0.0; 3],
        })
    }

    /// Advances the flow from a momentum prediction computed elsewhere.
    ///
    /// The projection, boundary enforcement and diagnostics are the same as
    /// [`Self::step`]; only the predictor is supplied by the caller (for
    /// example the 3D device kernel in `physis-gpu`). The per-term impulse
    /// budget is collapsed into one advective lump, while the Brinkman drag
    /// reaction is still booked separately, so a coupled body residual closes
    /// on the same total momentum and angular momentum. Boundary momentum
    /// fluxes are zero for the no-slip, periodic and uniform-inflow domains
    /// this entry point serves.
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, a buoyancy model without a temperature, or a
    /// solid region on another grid.
    pub fn step_from_prediction(
        &mut self,
        cfl: &CflControl3D,
        dt_requested: f64,
        prediction: MomentumPrediction3D,
        temperature: Option<&Scalar3D>,
        body: Option<&Region3D>,
    ) -> Result<FlowStep3D, FlowError3D> {
        let dt = self.clamp_dt(cfl, dt_requested)?;
        if let Some(body) = body
            && !body.matches(&self.grid)
        {
            return Err(FlowError3D::SolidGridMismatch);
        }
        if self.config.buoyancy.is_some() && temperature.is_none() {
            return Err(FlowError3D::MissingTemperature);
        }
        let grid = self.grid.clone();
        let wrap = [
            self.config.bounds.left == FlowBc3D::Periodic
                && self.config.bounds.right == FlowBc3D::Periodic,
            self.config.bounds.bottom == FlowBc3D::Periodic
                && self.config.bounds.top == FlowBc3D::Periodic,
            self.config.bounds.back == FlowBc3D::Periodic
                && self.config.bounds.front == FlowBc3D::Periodic,
        ];
        let mask = body.map(|region| brinkman3d::FaceMask3D::build(&grid, region, wrap));
        let momentum_before = self.momentum();
        let angular_before = self.angular_momentum();
        let FaceVector3D { x, y, z } = prediction.velocity;
        let step = self.finish_step(
            cfl,
            dt,
            body,
            x,
            y,
            z,
            mask,
            prediction.drag,
            prediction.penalty_torque,
            StepImpulses3D::Lumped {
                momentum_before,
                angular_before,
            },
        )?;
        if temperature.is_some() {
            self.buoyancy_acceleration = self.buoyancy_acceleration_bound(temperature);
        }
        Ok(step)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_step(
        &mut self,
        cfl: &CflControl3D,
        dt: f64,
        body: Option<&Region3D>,
        u_pred: Scalar3D,
        v_pred: Scalar3D,
        w_pred: Scalar3D,
        mask: Option<brinkman3d::FaceMask3D>,
        drag: [f64; 3],
        penalty_torque: [f64; 3],
        impulses: StepImpulses3D,
    ) -> Result<FlowStep3D, FlowError3D> {
        let grid = self.grid.clone();
        let bounds = self.config.bounds;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let nu = self.config.kinematic_viscosity;
        let rho = self.config.density;
        let body_force = self.config.body_force;
        let pivot = self.body_pivot;
        let pressure_bc = momentum3d::pressure_bounds(bounds);
        let walls = self.walls();
        let (iu0, iu1) = momentum3d::u_face_range(&grid, bounds);
        let (jv0, jv1) = momentum3d::v_face_range(&grid, bounds);
        let (kw0, kw1) = momentum3d::w_face_range(&grid, bounds);

        let predicted = FaceVector3D {
            x: u_pred.clone(),
            y: v_pred.clone(),
            z: w_pred.clone(),
        };
        // Pre-projection totals used to split the predictor's exact momentum
        // change into interior terms and boundary-face momentum.
        let p_start = self.momentum();
        let l_start = self.angular_momentum();
        let p_pred = balance3d::momentum(&predicted, &grid, rho);
        let l_pred = {
            let l = balance3d::angular_momentum(&u_pred, &v_pred, &w_pred, &grid, pivot);
            [rho * l[0], rho * l[1], rho * l[2]]
        };
        let divergence = predicted.divergence();
        let mut rhs = Scalar3D::cell(grid.clone());
        rhs.set_bounds(pressure_bc);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    rhs.set_value(
                        i,
                        j,
                        k,
                        -divergence.value(i as isize, j as isize, k as isize) / dt,
                    );
                }
            }
        }
        let mut guess = vec![0.0; nx * ny * nz];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    guess[grid.flat_index(i, j, k)] =
                        self.pressure.value(i as isize, j as isize, k as isize) / rho;
                }
            }
        }
        let poisson = pressure3d::solve_with_initial(
            &rhs,
            Some(&guess),
            self.config.pressure_tolerance,
            self.config.pressure_max_iterations,
            pressure_bc,
            body,
        );
        if !poisson.residual.is_finite() || poisson.residual > self.config.pressure_tolerance {
            return Err(FlowError3D::PressureFailed {
                iterations: poisson.iterations,
                residual: poisson.residual,
            });
        }
        let gradient = poisson.pressure.gradient();
        // Pressure force and moment the projection would have delivered to the
        // fluid faces inside the body. The projection skips those faces, so the
        // reaction belongs to the body and is reported separately from the
        // Brinkman drag; the momentum delivered to the body is its negative.
        let mut body_pressure_impulse = [0.0; 3];
        let mut body_pressure_torque = [0.0; 3];
        if let (Some(mask), Some(body)) = (&mask, body) {
            (body_pressure_impulse, body_pressure_torque) =
                self.contact_response(&poisson.pressure, body, dt);
            let volume = grid.volume();
            let [x0, y0, z0] = grid.origin();
            let scale = rho * dt * volume;
            for k in 0..nz {
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                for j in 0..ny {
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    let (ry, rz) = (y - pivot[1], z - pivot[2]);
                    for i in 0..=nx {
                        if !mask.u_at(&grid, i, j, k) {
                            continue;
                        }
                        let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                        let force =
                            scale * weight * gradient.x.value(i as isize, j as isize, k as isize);
                        body_pressure_impulse[0] += force;
                        body_pressure_torque[1] += rz * force;
                        body_pressure_torque[2] -= ry * force;
                    }
                }
            }
            for k in 0..nz {
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                let rz = z - pivot[2];
                for j in 0..=ny {
                    let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                    for i in 0..nx {
                        if !mask.v_at(&grid, i, j, k) {
                            continue;
                        }
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let force =
                            scale * weight * gradient.y.value(i as isize, j as isize, k as isize);
                        body_pressure_impulse[1] += force;
                        body_pressure_torque[0] -= rz * force;
                        body_pressure_torque[2] += (x - pivot[0]) * force;
                    }
                }
            }
            for k in 0..=nz {
                let weight = if k == 0 || k == nz { 0.5 } else { 1.0 };
                for j in 0..ny {
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    for i in 0..nx {
                        if !mask.w_at(&grid, i, j, k) {
                            continue;
                        }
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let force =
                            scale * weight * gradient.z.value(i as isize, j as isize, k as isize);
                        body_pressure_impulse[2] += force;
                        body_pressure_torque[0] += (y - pivot[1]) * force;
                        body_pressure_torque[1] -= (x - pivot[0]) * force;
                    }
                }
            }
        }

        let mut u_new = u_pred.clone();
        let mut v_new = v_pred.clone();
        let mut w_new = w_pred.clone();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    if mask.as_ref().is_some_and(|mask| mask.u_at(&grid, i, j, k)) {
                        continue;
                    }
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    u_new.set(
                        i,
                        j,
                        k,
                        [u_pred.value(ii, jj, kk) - dt * gradient.x.value(ii, jj, kk)],
                    );
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    if mask.as_ref().is_some_and(|mask| mask.v_at(&grid, i, j, k)) {
                        continue;
                    }
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    v_new.set(
                        i,
                        j,
                        k,
                        [v_pred.value(ii, jj, kk) - dt * gradient.y.value(ii, jj, kk)],
                    );
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    if mask.as_ref().is_some_and(|mask| mask.w_at(&grid, i, j, k)) {
                        continue;
                    }
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    w_new.set(
                        i,
                        j,
                        k,
                        [w_pred.value(ii, jj, kk) - dt * gradient.z.value(ii, jj, kk)],
                    );
                }
            }
        }
        let moment_before_enforce =
            balance3d::angular_momentum(&u_new, &v_new, &w_new, &grid, pivot);
        momentum3d::enforce_projected_bounds(&mut u_new, &mut v_new, &mut w_new, &grid, walls);
        let moment_after_enforce =
            balance3d::angular_momentum(&u_new, &v_new, &w_new, &grid, pivot);
        let enforcement_angular = [
            rho * (moment_after_enforce[0] - moment_before_enforce[0]),
            rho * (moment_after_enforce[1] - moment_before_enforce[1]),
            rho * (moment_after_enforce[2] - moment_before_enforce[2]),
        ];

        let projected = FaceVector3D {
            x: u_new.clone(),
            y: v_new.clone(),
            z: w_new.clone(),
        };
        let divergence = projected.divergence();
        // Inside the immersed body the residual penalty leaves a velocity of
        // order `exp(-dt/eta)`; that is not fluid, so the audit covers the
        // fluid cells only.
        let max_divergence = match body {
            Some(region) => {
                let mut max: f64 = 0.0;
                for (i, j, k) in grid.iter_cells() {
                    if !region.contains(i, j, k) {
                        max = max.max(divergence.value(i as isize, j as isize, k as isize).abs());
                    }
                }
                max
            }
            None => divergence.max_abs(),
        };
        if !max_divergence.is_finite() || max_divergence > self.config.divergence_tolerance {
            return Err(FlowError3D::DivergenceExceeded {
                max_divergence,
                tolerance: self.config.divergence_tolerance,
            });
        }

        let mut physical_pressure = Scalar3D::cell(grid.clone());
        for (i, j, k) in grid.iter_cells() {
            physical_pressure.set_value(
                i,
                j,
                k,
                rho * poisson.pressure.value(i as isize, j as isize, k as isize),
            );
        }
        physical_pressure.set_bounds(pressure_bc);

        let (impulse, angular_impulse, inflow, outflow) = match impulses {
            StepImpulses3D::Terms(terms) => {
                let StepTerms3D {
                    adv_u,
                    adv_v,
                    adv_w,
                    lap_u,
                    lap_v,
                    lap_w,
                    buoy_u,
                    buoy_v,
                    buoy_w,
                } = *terms;
                let advective_interior = [
                    rho * dt * balance3d::weighted_x_range(&adv_u, &grid, iu0, iu1),
                    rho * dt * balance3d::weighted_y_range(&adv_v, &grid, jv0, jv1),
                    rho * dt * balance3d::weighted_z_range(&adv_w, &grid, kw0, kw1),
                ];
                let viscous = [
                    rho * dt * nu * balance3d::weighted_x_range(&lap_u, &grid, iu0, iu1),
                    rho * dt * nu * balance3d::weighted_y_range(&lap_v, &grid, jv0, jv1),
                    rho * dt * nu * balance3d::weighted_z_range(&lap_w, &grid, kw0, kw1),
                ];
                let body_impulse = [
                    rho * dt * body_force[0] * balance3d::count_x(&grid, iu0, iu1),
                    rho * dt * body_force[1] * balance3d::count_y(&grid, jv0, jv1),
                    rho * dt * body_force[2] * balance3d::count_z(&grid, kw0, kw1),
                ];
                let buoyancy = [
                    rho * dt * balance3d::weighted_x_range(&buoy_u, &grid, iu0, iu1),
                    rho * dt * balance3d::weighted_y_range(&buoy_v, &grid, jv0, jv1),
                    rho * dt * balance3d::weighted_z_range(&buoy_w, &grid, kw0, kw1),
                ];
                let (inflow, outflow) = boundary_momentum_flux(&projected, &grid, bounds, rho, dt);
                let net_inflow = [
                    inflow[0] - outflow[0],
                    inflow[1] - outflow[1],
                    inflow[2] - outflow[2],
                ];
                // Momentum change of the prediction not carried by interior
                // face tendencies: the outlet face copies the adjacent
                // predictor value and boundary enforcement is booked here.
                let boundary_momentum: [f64; 3] = std::array::from_fn(|k| {
                    (p_pred[k] - p_start[k])
                        - drag[k]
                        - (advective_interior[k] + viscous[k] + body_impulse[k] + buoyancy[k])
                });
                let p_final = balance3d::momentum(&projected, &grid, rho);
                // The advective impulse is the interior discrete tendency; the
                // net boundary momentum flux is reported in inflow/outflow and
                // added back when the budget closes.
                let impulse = FlowImpulse3D {
                    advective: std::array::from_fn(|k| {
                        advective_interior[k] + boundary_momentum[k] - net_inflow[k]
                    }),
                    viscous,
                    pressure: std::array::from_fn(|k| p_final[k] - p_pred[k]),
                    body: body_impulse,
                    buoyancy,
                    drag,
                };
                let sum_angular = |x: [f64; 3], y: [f64; 3], z: [f64; 3]| {
                    [x[0] + y[0] + z[0], x[1] + y[1] + z[1], x[2] + y[2] + z[2]]
                };
                let scale_angular =
                    |v: [f64; 3], factor: f64| [v[0] * factor, v[1] * factor, v[2] * factor];
                let angular_advective = sum_angular(
                    balance3d::angular_x_range(&adv_u, &grid, iu0, iu1, pivot),
                    balance3d::angular_y_range(&adv_v, &grid, jv0, jv1, pivot),
                    balance3d::angular_z_range(&adv_w, &grid, kw0, kw1, pivot),
                );
                let angular_viscous = sum_angular(
                    balance3d::angular_x_range(&lap_u, &grid, iu0, iu1, pivot),
                    balance3d::angular_y_range(&lap_v, &grid, jv0, jv1, pivot),
                    balance3d::angular_z_range(&lap_w, &grid, kw0, kw1, pivot),
                );
                let angular_body = sum_angular(
                    scale_angular(
                        balance3d::angular_x_count(&grid, iu0, iu1, pivot),
                        rho * dt * body_force[0],
                    ),
                    scale_angular(
                        balance3d::angular_y_count(&grid, jv0, jv1, pivot),
                        rho * dt * body_force[1],
                    ),
                    scale_angular(
                        balance3d::angular_z_count(&grid, kw0, kw1, pivot),
                        rho * dt * body_force[2],
                    ),
                );
                let angular_buoyancy = sum_angular(
                    balance3d::angular_x_range(&buoy_u, &grid, iu0, iu1, pivot),
                    balance3d::angular_y_range(&buoy_v, &grid, jv0, jv1, pivot),
                    balance3d::angular_z_range(&buoy_w, &grid, kw0, kw1, pivot),
                );
                let (angular_inflow, angular_outflow) =
                    boundary_angular_flux(&projected, &grid, bounds, pivot, rho, dt);
                let angular_advective_impulse = scale_angular(angular_advective, rho * dt);
                let angular_viscous_impulse = scale_angular(angular_viscous, rho * dt * nu);
                let angular_body_impulse = angular_body;
                let angular_buoyancy_impulse = scale_angular(angular_buoyancy, rho * dt);
                let l_final = {
                    let l = balance3d::angular_momentum(&u_new, &v_new, &w_new, &grid, pivot);
                    [rho * l[0], rho * l[1], rho * l[2]]
                };
                let boundary_angular_momentum: [f64; 3] = std::array::from_fn(|k| {
                    (l_pred[k] - l_start[k])
                        - penalty_torque[k]
                        - (angular_advective_impulse[k]
                            + angular_viscous_impulse[k]
                            + angular_body_impulse[k]
                            + angular_buoyancy_impulse[k])
                });
                let angular_impulse = FlowAngularImpulse3D {
                    advective: angular_advective_impulse,
                    viscous: angular_viscous_impulse,
                    pressure: std::array::from_fn(|k| l_final[k] - l_pred[k]),
                    body: angular_body_impulse,
                    buoyancy: angular_buoyancy_impulse,
                    inflow: angular_inflow,
                    outflow: angular_outflow,
                    enforcement: std::array::from_fn(|k| {
                        boundary_angular_momentum[k] - (angular_inflow[k] - angular_outflow[k])
                    }),
                };
                (impulse, angular_impulse, inflow, outflow)
            }
            StepImpulses3D::Lumped {
                momentum_before,
                angular_before,
            } => {
                let momentum_pred = balance3d::momentum(&predicted, &grid, rho);
                let momentum_after = balance3d::momentum(&projected, &grid, rho);
                let angular_pred_u =
                    balance3d::angular_momentum(&u_pred, &v_pred, &w_pred, &grid, pivot);
                let angular_pred = [
                    rho * angular_pred_u[0],
                    rho * angular_pred_u[1],
                    rho * angular_pred_u[2],
                ];
                let angular_after_u =
                    balance3d::angular_momentum(&u_new, &v_new, &w_new, &grid, pivot);
                let angular_after = [
                    rho * angular_after_u[0],
                    rho * angular_after_u[1],
                    rho * angular_after_u[2],
                ];
                let impulse = FlowImpulse3D {
                    advective: [
                        momentum_pred[0] - momentum_before[0] - drag[0],
                        momentum_pred[1] - momentum_before[1] - drag[1],
                        momentum_pred[2] - momentum_before[2] - drag[2],
                    ],
                    viscous: [0.0; 3],
                    pressure: [
                        momentum_after[0] - momentum_pred[0],
                        momentum_after[1] - momentum_pred[1],
                        momentum_after[2] - momentum_pred[2],
                    ],
                    body: [0.0; 3],
                    buoyancy: [0.0; 3],
                    drag,
                };
                let angular_impulse = FlowAngularImpulse3D {
                    advective: [
                        angular_pred[0] - angular_before[0] - penalty_torque[0],
                        angular_pred[1] - angular_before[1] - penalty_torque[1],
                        angular_pred[2] - angular_before[2] - penalty_torque[2],
                    ],
                    viscous: [0.0; 3],
                    pressure: [
                        angular_after[0] - angular_pred[0],
                        angular_after[1] - angular_pred[1],
                        angular_after[2] - angular_pred[2],
                    ],
                    body: [0.0; 3],
                    buoyancy: [0.0; 3],
                    inflow: [0.0; 3],
                    outflow: [0.0; 3],
                    enforcement: enforcement_angular,
                };
                (impulse, angular_impulse, [0.0; 3], [0.0; 3])
            }
        };

        let courant = self.courant(&u_new, &v_new, &w_new, dt, cfl);
        let max_speed = FaceVector3D {
            x: u_new.clone(),
            y: v_new.clone(),
            z: w_new.clone(),
        }
        .max_speed();
        let slip_speed = match (&mask, self.config.brinkman) {
            (Some(mask), Some(brinkman)) => {
                brinkman3d::slip_speed(&u_new, &v_new, &w_new, &grid, mask, &brinkman)
            }
            _ => 0.0,
        };

        let final_velocity = FaceVector3D {
            x: u_new,
            y: v_new,
            z: w_new,
        };
        self.velocity = final_velocity;
        self.pressure = physical_pressure;
        self.time += dt;

        Ok(FlowStep3D {
            dt,
            pressure_iterations: poisson.iterations,
            pressure_residual: poisson.residual,
            max_divergence,
            courant,
            max_speed,
            slip_speed,
            penalty_torque,
            body_pressure_impulse,
            body_pressure_torque,
            impulse,
            angular_impulse,
            inflow,
            outflow,
        })
    }

    /// Runs a constant-forcing, constant-temperature flow for `duration`.
    ///
    /// This convenience entry point does not advect a temperature field, so it
    /// requires buoyancy to be switched off; use [`IncompressibleFlow3D::step`]
    /// for a coupled buoyant run.
    ///
    /// # Errors
    ///
    /// Returns [`FlowError3D::MissingTemperature`] when buoyancy is enabled.
    pub fn run(
        &mut self,
        cfl: &CflControl3D,
        duration: f64,
        dt_requested: f64,
    ) -> Result<FlowRun3D, FlowError3D> {
        if self.config.buoyancy.is_some() {
            return Err(FlowError3D::MissingTemperature);
        }
        let mut ledger = MomentumBalance3D::begin(self.momentum());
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
        Ok(FlowRun3D {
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

    fn weighted_velocity(&self, u: &Scalar3D, v: &Scalar3D, w: &Scalar3D) -> [f64; 3] {
        [
            balance3d::weighted_x(u, &self.grid),
            balance3d::weighted_y(v, &self.grid),
            balance3d::weighted_z(w, &self.grid),
        ]
    }

    /// Courant number of the current field, including a device projection
    /// that replaced the provisional velocity after prediction.
    pub fn projected_courant(&self, dt: f64, cfl: &CflControl3D) -> f64 {
        cfl.local_cfl(&self.stability_model(), dt).max_abs()
    }

    fn courant(
        &self,
        u: &Scalar3D,
        v: &Scalar3D,
        w: &Scalar3D,
        dt: f64,
        cfl: &CflControl3D,
    ) -> f64 {
        let mut model =
            AdvectionDiffusion3D::uniform(&self.grid, [0.0; 3], self.config.kinematic_viscosity);
        model.velocity = FaceVector3D {
            x: u.clone(),
            y: v.clone(),
            z: w.clone(),
        };
        cfl.local_cfl(&model, dt).max_abs()
    }
}

fn add3(accumulator: &mut [f64; 3], value: &[f64; 3]) {
    for k in 0..3 {
        accumulator[k] += value[k];
    }
}

fn magnitude3(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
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
    velocity: &FaceVector3D,
    grid: &Grid3D,
    bounds: FlowBounds3D,
    density: f64,
    dt: f64,
) -> ([f64; 3], [f64; 3]) {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let area_x = grid.face_area_x() * dt;
    let area_y = grid.face_area_y() * dt;
    let area_z = grid.face_area_z() * dt;
    let mut inflow = [0.0; 3];
    let mut outflow = [0.0; 3];
    let mut book = |flux_into: [f64; 3], entering: bool| {
        if entering {
            for k in 0..3 {
                inflow[k] += flux_into[k];
            }
        } else {
            for k in 0..3 {
                outflow[k] -= flux_into[k];
            }
        }
    };
    for k in 0..nz {
        for j in 0..ny {
            if bounds.left != FlowBc3D::Periodic {
                let un = velocity.x.value(0, j as isize, k as isize);
                let vt = 0.5
                    * (velocity.y.value(0, j as isize, k as isize)
                        + velocity.y.value(0, j as isize + 1, k as isize));
                let wt = 0.5
                    * (velocity.z.value(0, j as isize, k as isize)
                        + velocity.z.value(0, j as isize, k as isize + 1));
                book(
                    [
                        density * un * un * area_x,
                        density * un * vt * area_x,
                        density * un * wt * area_x,
                    ],
                    un > 0.0,
                );
            }
            if bounds.right != FlowBc3D::Periodic {
                let i = nx as isize - 1;
                let un = velocity.x.value(nx as isize, j as isize, k as isize);
                let vt = 0.5
                    * (velocity.y.value(i, j as isize, k as isize)
                        + velocity.y.value(i, j as isize + 1, k as isize));
                let wt = 0.5
                    * (velocity.z.value(i, j as isize, k as isize)
                        + velocity.z.value(i, j as isize, k as isize + 1));
                book(
                    [
                        -density * un * un * area_x,
                        -density * un * vt * area_x,
                        -density * un * wt * area_x,
                    ],
                    un < 0.0,
                );
            }
        }
    }
    for k in 0..nz {
        for i in 0..nx {
            if bounds.bottom != FlowBc3D::Periodic {
                let vn = velocity.y.value(i as isize, 0, k as isize);
                let ut = 0.5
                    * (velocity.x.value(i as isize, 0, k as isize)
                        + velocity.x.value(i as isize + 1, 0, k as isize));
                let wt = 0.5
                    * (velocity.z.value(i as isize, 0, k as isize)
                        + velocity.z.value(i as isize, 0, k as isize + 1));
                book(
                    [
                        density * ut * vn * area_y,
                        density * vn * vn * area_y,
                        density * wt * vn * area_y,
                    ],
                    vn > 0.0,
                );
            }
            if bounds.top != FlowBc3D::Periodic {
                let j = ny as isize - 1;
                let vn = velocity.y.value(i as isize, ny as isize, k as isize);
                let ut = 0.5
                    * (velocity.x.value(i as isize, j, k as isize)
                        + velocity.x.value(i as isize + 1, j, k as isize));
                let wt = 0.5
                    * (velocity.z.value(i as isize, j, k as isize)
                        + velocity.z.value(i as isize, j, k as isize + 1));
                book(
                    [
                        -density * ut * vn * area_y,
                        -density * vn * vn * area_y,
                        -density * wt * vn * area_y,
                    ],
                    vn < 0.0,
                );
            }
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            if bounds.back != FlowBc3D::Periodic {
                let wn = velocity.z.value(i as isize, j as isize, 0);
                let ut = 0.5
                    * (velocity.x.value(i as isize, j as isize, 0)
                        + velocity.x.value(i as isize + 1, j as isize, 0));
                let vt = 0.5
                    * (velocity.y.value(i as isize, j as isize, 0)
                        + velocity.y.value(i as isize, j as isize + 1, 0));
                book(
                    [
                        density * ut * wn * area_z,
                        density * vt * wn * area_z,
                        density * wn * wn * area_z,
                    ],
                    wn > 0.0,
                );
            }
            if bounds.front != FlowBc3D::Periodic {
                let k = nz as isize - 1;
                let wn = velocity.z.value(i as isize, j as isize, nz as isize);
                let ut = 0.5
                    * (velocity.x.value(i as isize, j as isize, k)
                        + velocity.x.value(i as isize + 1, j as isize, k));
                let vt = 0.5
                    * (velocity.y.value(i as isize, j as isize, k)
                        + velocity.y.value(i as isize, j as isize + 1, k));
                book(
                    [
                        -density * ut * wn * area_z,
                        -density * vt * wn * area_z,
                        -density * wn * wn * area_z,
                    ],
                    wn < 0.0,
                );
            }
        }
    }
    (inflow, outflow)
}

/// Signed angular momentum crossing the domain boundary over `dt`, about
/// `pivot`: `(inflow, outflow)` in kg·m²/s. Uses the same normal flux
/// convention as [`boundary_momentum_flux`], with the tangential velocity
/// interpolated to the boundary face.
fn boundary_angular_flux(
    velocity: &FaceVector3D,
    grid: &Grid3D,
    bounds: FlowBounds3D,
    pivot: [f64; 3],
    density: f64,
    dt: f64,
) -> ([f64; 3], [f64; 3]) {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let [x0, y0, z0] = grid.origin();
    let area_x = grid.face_area_x() * dt;
    let area_y = grid.face_area_y() * dt;
    let area_z = grid.face_area_z() * dt;
    let mut inflow = [0.0; 3];
    let mut outflow = [0.0; 3];
    let mut book = |lever: [f64; 3], v: [f64; 3], vn: f64, area: f64| {
        let angular = [
            lever[1] * v[2] - lever[2] * v[1],
            lever[2] * v[0] - lever[0] * v[2],
            lever[0] * v[1] - lever[1] * v[0],
        ];
        let flux = [
            density * angular[0] * vn * area,
            density * angular[1] * vn * area,
            density * angular[2] * vn * area,
        ];
        if vn > 0.0 {
            for k in 0..3 {
                outflow[k] += flux[k];
            }
        } else {
            for k in 0..3 {
                inflow[k] -= flux[k];
            }
        }
    };
    for k in 0..nz {
        let z = z0 + (k as f64 + 0.5) * grid.dz();
        for j in 0..ny {
            let y = y0 + (j as f64 + 0.5) * grid.dy();
            let u_left = velocity.x.value(0, j as isize, k as isize);
            let v_left = 0.5
                * (velocity.y.value(0, j as isize, k as isize)
                    + velocity.y.value(0, j as isize + 1, k as isize));
            let w_left = 0.5
                * (velocity.z.value(0, j as isize, k as isize)
                    + velocity.z.value(0, j as isize, k as isize + 1));
            if bounds.left != FlowBc3D::Periodic {
                book(
                    [x0 - pivot[0], y - pivot[1], z - pivot[2]],
                    [u_left, v_left, w_left],
                    -u_left,
                    area_x,
                );
            }
            let u_right = velocity.x.value(nx as isize, j as isize, k as isize);
            let v_right = 0.5
                * (velocity.y.value(nx as isize - 1, j as isize, k as isize)
                    + velocity
                        .y
                        .value(nx as isize - 1, j as isize + 1, k as isize));
            let w_right = 0.5
                * (velocity.z.value(nx as isize - 1, j as isize, k as isize)
                    + velocity
                        .z
                        .value(nx as isize - 1, j as isize, k as isize + 1));
            let x = x0 + nx as f64 * grid.dx();
            if bounds.right != FlowBc3D::Periodic {
                book(
                    [x - pivot[0], y - pivot[1], z - pivot[2]],
                    [u_right, v_right, w_right],
                    u_right,
                    area_x,
                );
            }
        }
    }
    for k in 0..nz {
        let z = z0 + (k as f64 + 0.5) * grid.dz();
        for i in 0..nx {
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            let v_bottom = velocity.y.value(i as isize, 0, k as isize);
            let u_bottom = 0.5
                * (velocity.x.value(i as isize, 0, k as isize)
                    + velocity.x.value(i as isize + 1, 0, k as isize));
            let w_bottom = 0.5
                * (velocity.z.value(i as isize, 0, k as isize)
                    + velocity.z.value(i as isize, 0, k as isize + 1));
            if bounds.bottom != FlowBc3D::Periodic {
                book(
                    [x - pivot[0], y0 - pivot[1], z - pivot[2]],
                    [u_bottom, v_bottom, w_bottom],
                    -v_bottom,
                    area_y,
                );
            }
            let v_top = velocity.y.value(i as isize, ny as isize, k as isize);
            let u_top = 0.5
                * (velocity.x.value(i as isize, ny as isize - 1, k as isize)
                    + velocity
                        .x
                        .value(i as isize + 1, ny as isize - 1, k as isize));
            let w_top = 0.5
                * (velocity.z.value(i as isize, ny as isize - 1, k as isize)
                    + velocity
                        .z
                        .value(i as isize, ny as isize - 1, k as isize + 1));
            let y = y0 + ny as f64 * grid.dy();
            if bounds.top != FlowBc3D::Periodic {
                book(
                    [x - pivot[0], y - pivot[1], z - pivot[2]],
                    [u_top, v_top, w_top],
                    v_top,
                    area_y,
                );
            }
        }
    }
    for j in 0..ny {
        let y = y0 + (j as f64 + 0.5) * grid.dy();
        for i in 0..nx {
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            let w_back = velocity.z.value(i as isize, j as isize, 0);
            let u_back = 0.5
                * (velocity.x.value(i as isize, j as isize, 0)
                    + velocity.x.value(i as isize + 1, j as isize, 0));
            let v_back = 0.5
                * (velocity.y.value(i as isize, j as isize, 0)
                    + velocity.y.value(i as isize, j as isize + 1, 0));
            if bounds.back != FlowBc3D::Periodic {
                book(
                    [x - pivot[0], y - pivot[1], z0 - pivot[2]],
                    [u_back, v_back, w_back],
                    -w_back,
                    area_z,
                );
            }
            let w_front = velocity.z.value(i as isize, j as isize, nz as isize);
            let u_front = 0.5
                * (velocity.x.value(i as isize, j as isize, nz as isize - 1)
                    + velocity
                        .x
                        .value(i as isize + 1, j as isize, nz as isize - 1));
            let v_front = 0.5
                * (velocity.y.value(i as isize, j as isize, nz as isize - 1)
                    + velocity
                        .y
                        .value(i as isize, j as isize + 1, nz as isize - 1));
            let z = z0 + nz as f64 * grid.dz();
            if bounds.front != FlowBc3D::Periodic {
                book(
                    [x - pivot[0], y - pivot[1], z - pivot[2]],
                    [u_front, v_front, w_front],
                    w_front,
                    area_z,
                );
            }
        }
    }
    (inflow, outflow)
}

/// Face-weighted momentum accounting, the 3D twin of the 2D balance module.
mod balance3d {
    use crate::field3d::{FaceVector3D, Scalar3D};
    use crate::grid3d::Grid3D;
    use crate::kahan::KahanSum;

    /// Face-weighted sum `Σ w · value` along `x` restricted to the faces
    /// `i0..=i1` the momentum update actually evolved. Pinned wall faces carry
    /// no momentum and must not be charged to the budget.
    pub(super) fn weighted_x_range(field: &Scalar3D, grid: &Grid3D, i0: usize, i1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let mut sum = KahanSum::new();
        for k in 0..nz {
            for j in 0..ny {
                for i in i0..=i1 {
                    let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                    sum.add(weight * volume * field.value(i as isize, j as isize, k as isize));
                }
            }
        }
        sum.value()
    }

    /// Face-weighted sum `Σ w · value` along `y` restricted to `j0..=j1`.
    pub(super) fn weighted_y_range(field: &Scalar3D, grid: &Grid3D, j0: usize, j1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let mut sum = KahanSum::new();
        for k in 0..nz {
            for j in j0..=j1 {
                for i in 0..nx {
                    let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                    sum.add(weight * volume * field.value(i as isize, j as isize, k as isize));
                }
            }
        }
        sum.value()
    }

    /// Face-weighted sum `Σ w · value` along `z` restricted to `k0..=k1`.
    pub(super) fn weighted_z_range(field: &Scalar3D, grid: &Grid3D, k0: usize, k1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let mut sum = KahanSum::new();
        for k in k0..=k1 {
            for j in 0..ny {
                for i in 0..nx {
                    let weight = if k == 0 || k == nz { 0.5 } else { 1.0 };
                    sum.add(weight * volume * field.value(i as isize, j as isize, k as isize));
                }
            }
        }
        sum.value()
    }

    /// Face-weighted sum `Σ w · value` along `x`, `w = volume` inside and half
    /// a volume on the two boundary faces.
    pub(super) fn weighted_x(field: &Scalar3D, grid: &Grid3D) -> f64 {
        weighted_x_range(field, grid, 0, grid.nx())
    }

    /// Face-weighted sum `Σ w · value` along `y`.
    pub(super) fn weighted_y(field: &Scalar3D, grid: &Grid3D) -> f64 {
        weighted_y_range(field, grid, 0, grid.ny())
    }

    /// Face-weighted sum `Σ w · value` along `z`.
    pub(super) fn weighted_z(field: &Scalar3D, grid: &Grid3D) -> f64 {
        weighted_z_range(field, grid, 0, grid.nz())
    }

    /// Weighted face count along `x` for the faces `i0..=i1`, in units of the
    /// cell volume: the discrete momentum an acceleration on those faces adds.
    pub(super) fn count_x(grid: &Grid3D, i0: usize, i1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let count: f64 = (i0..=i1)
            .map(|i| if i == 0 || i == nx { 0.5 } else { 1.0 })
            .sum();
        count * (ny * nz) as f64 * grid.volume()
    }

    /// Weighted face count along `y` for the faces `j0..=j1`.
    pub(super) fn count_y(grid: &Grid3D, j0: usize, j1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let count: f64 = (j0..=j1)
            .map(|j| if j == 0 || j == ny { 0.5 } else { 1.0 })
            .sum();
        count * (nx * nz) as f64 * grid.volume()
    }

    /// Weighted face count along `z` for the faces `k0..=k1`.
    pub(super) fn count_z(grid: &Grid3D, k0: usize, k1: usize) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let count: f64 = (k0..=k1)
            .map(|k| if k == 0 || k == nz { 0.5 } else { 1.0 })
            .sum();
        count * (nx * ny) as f64 * grid.volume()
    }

    /// Total momentum vector `∫ ρ v dV` from the staggered face velocities.
    pub(super) fn momentum(velocity: &FaceVector3D, grid: &Grid3D, density: f64) -> [f64; 3] {
        [
            density * weighted_x(&velocity.x, grid),
            density * weighted_y(&velocity.y, grid),
            density * weighted_z(&velocity.z, grid),
        ]
    }

    /// Face-weighted angular momentum `∫ (x - pivot) × v dV` from the staggered
    /// face velocities, in the same half-volume convention as [`weighted_x`].
    pub(super) fn angular_momentum(
        u: &Scalar3D,
        v: &Scalar3D,
        w: &Scalar3D,
        grid: &Grid3D,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let [x0, y0, z0] = grid.origin();
        let mut sum_x = KahanSum::new();
        let mut sum_y = KahanSum::new();
        let mut sum_z = KahanSum::new();
        for k in 0..nz {
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                let (ry, rz) = (y - pivot[1], z - pivot[2]);
                for i in 0..=nx {
                    let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                    let velocity = u.value(i as isize, j as isize, k as isize);
                    sum_y.add(weight * volume * rz * velocity);
                    sum_z.add(-weight * volume * ry * velocity);
                }
            }
        }
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            let rz = z - pivot[2];
            for j in 0..=ny {
                let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                for i in 0..nx {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let velocity = v.value(i as isize, j as isize, k as isize);
                    sum_x.add(-weight * volume * rz * velocity);
                    sum_z.add(weight * volume * (x - pivot[0]) * velocity);
                }
            }
        }
        for k in 0..=nz {
            let weight = if k == 0 || k == nz { 0.5 } else { 1.0 };
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let ry = y - pivot[1];
                for i in 0..nx {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let velocity = w.value(i as isize, j as isize, k as isize);
                    sum_x.add(weight * volume * ry * velocity);
                    sum_y.add(-weight * volume * (x - pivot[0]) * velocity);
                }
            }
        }
        [sum_x.value(), sum_y.value(), sum_z.value()]
    }

    /// Angular-weighted sum of an `x`-face field about `pivot`, with levers
    /// `(0, z - z_p, -(y - y_p))` and the same face weights and range as
    /// [`weighted_x_range`].
    pub(super) fn angular_x_range(
        field: &Scalar3D,
        grid: &Grid3D,
        i0: usize,
        i1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_x_with(grid, i0, i1, pivot, |i, j, k| {
            field.value(i as isize, j as isize, k as isize)
        })
    }

    /// Lever sum `Σ w · lever` for a uniform `x`-face value over `i0..=i1`.
    pub(super) fn angular_x_count(
        grid: &Grid3D,
        i0: usize,
        i1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_x_with(grid, i0, i1, pivot, |_, _, _| 1.0)
    }

    fn angular_x_with(
        grid: &Grid3D,
        i0: usize,
        i1: usize,
        pivot: [f64; 3],
        mut value_at: impl FnMut(usize, usize, usize) -> f64,
    ) -> [f64; 3] {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let [_, y0, z0] = grid.origin();
        let mut sum_y = KahanSum::new();
        let mut sum_z = KahanSum::new();
        for k in 0..nz {
            let rz = z0 + (k as f64 + 0.5) * grid.dz() - pivot[2];
            for j in 0..ny {
                let ry = y0 + (j as f64 + 0.5) * grid.dy() - pivot[1];
                for i in i0..=i1 {
                    let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                    let value = value_at(i, j, k);
                    sum_y.add(weight * volume * rz * value);
                    sum_z.add(-weight * volume * ry * value);
                }
            }
        }
        [0.0, sum_y.value(), sum_z.value()]
    }

    /// Angular-weighted sum of a `y`-face field about `pivot`, with levers
    /// `(-(z - z_p), 0, x - x_p)` and the same face weights and range as
    /// [`weighted_y_range`].
    pub(super) fn angular_y_range(
        field: &Scalar3D,
        grid: &Grid3D,
        j0: usize,
        j1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_y_with(grid, j0, j1, pivot, |i, j, k| {
            field.value(i as isize, j as isize, k as isize)
        })
    }

    /// Lever sum `Σ w · lever` for a uniform `y`-face value over `j0..=j1`.
    pub(super) fn angular_y_count(
        grid: &Grid3D,
        j0: usize,
        j1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_y_with(grid, j0, j1, pivot, |_, _, _| 1.0)
    }

    fn angular_y_with(
        grid: &Grid3D,
        j0: usize,
        j1: usize,
        pivot: [f64; 3],
        mut value_at: impl FnMut(usize, usize, usize) -> f64,
    ) -> [f64; 3] {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let [x0, _, z0] = grid.origin();
        let mut sum_x = KahanSum::new();
        let mut sum_z = KahanSum::new();
        for k in 0..nz {
            let rz = z0 + (k as f64 + 0.5) * grid.dz() - pivot[2];
            for j in j0..=j1 {
                let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
                for i in 0..nx {
                    let rx = x0 + (i as f64 + 0.5) * grid.dx() - pivot[0];
                    let value = value_at(i, j, k);
                    sum_x.add(-weight * volume * rz * value);
                    sum_z.add(weight * volume * rx * value);
                }
            }
        }
        [sum_x.value(), 0.0, sum_z.value()]
    }

    /// Angular-weighted sum of a `z`-face field about `pivot`, with levers
    /// `(y - y_p, -(x - x_p), 0)` and the same face weights and range as
    /// [`weighted_z_range`].
    pub(super) fn angular_z_range(
        field: &Scalar3D,
        grid: &Grid3D,
        k0: usize,
        k1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_z_with(grid, k0, k1, pivot, |i, j, k| {
            field.value(i as isize, j as isize, k as isize)
        })
    }

    /// Lever sum `Σ w · lever` for a uniform `z`-face value over `k0..=k1`.
    pub(super) fn angular_z_count(
        grid: &Grid3D,
        k0: usize,
        k1: usize,
        pivot: [f64; 3],
    ) -> [f64; 3] {
        angular_z_with(grid, k0, k1, pivot, |_, _, _| 1.0)
    }

    fn angular_z_with(
        grid: &Grid3D,
        k0: usize,
        k1: usize,
        pivot: [f64; 3],
        mut value_at: impl FnMut(usize, usize, usize) -> f64,
    ) -> [f64; 3] {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let volume = grid.volume();
        let [x0, y0, _] = grid.origin();
        let mut sum_x = KahanSum::new();
        let mut sum_y = KahanSum::new();
        for k in k0..=k1 {
            let weight = if k == 0 || k == nz { 0.5 } else { 1.0 };
            for j in 0..ny {
                let ry = y0 + (j as f64 + 0.5) * grid.dy() - pivot[1];
                for i in 0..nx {
                    let rx = x0 + (i as f64 + 0.5) * grid.dx() - pivot[0];
                    let value = value_at(i, j, k);
                    sum_x.add(weight * volume * ry * value);
                    sum_y.add(-weight * volume * rx * value);
                }
            }
        }
        [sum_x.value(), sum_y.value(), 0.0]
    }
}

/// Immersed no-slip by Brinkman penalization in 3D.
mod brinkman3d {
    use crate::field3d::Scalar3D;
    use crate::grid3d::{Grid3D, Region3D};

    use super::Brinkman3D;

    /// Which faces the body penalizes, for all three velocity components.
    pub(super) struct FaceMask3D {
        u: Vec<bool>,
        v: Vec<bool>,
        w: Vec<bool>,
    }

    impl FaceMask3D {
        /// Marks every face whose adjacent cell is part of the body, wrapping
        /// across periodic seams so duplicate boundary faces stay consistent.
        pub(super) fn build(grid: &Grid3D, body: &Region3D, wrap: [bool; 3]) -> Self {
            let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
            let mut u = vec![false; (nx + 1) * ny * nz];
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..=nx {
                        let west = if i > 0 {
                            body.contains(i - 1, j, k)
                        } else {
                            wrap[0] && body.contains(nx - 1, j, k)
                        };
                        let east = if i < nx {
                            body.contains(i, j, k)
                        } else {
                            wrap[0] && body.contains(0, j, k)
                        };
                        u[i + (nx + 1) * (j + ny * k)] = west || east;
                    }
                }
            }
            let mut v = vec![false; nx * (ny + 1) * nz];
            for k in 0..nz {
                for j in 0..=ny {
                    for i in 0..nx {
                        let south = if j > 0 {
                            body.contains(i, j - 1, k)
                        } else {
                            wrap[1] && body.contains(i, ny - 1, k)
                        };
                        let north = if j < ny {
                            body.contains(i, j, k)
                        } else {
                            wrap[1] && body.contains(i, 0, k)
                        };
                        v[i + nx * (j + (ny + 1) * k)] = south || north;
                    }
                }
            }
            let mut w = vec![false; nx * ny * (nz + 1)];
            for k in 0..=nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let back = if k > 0 {
                            body.contains(i, j, k - 1)
                        } else {
                            wrap[2] && body.contains(i, j, nz - 1)
                        };
                        let front = if k < nz {
                            body.contains(i, j, k)
                        } else {
                            wrap[2] && body.contains(i, j, 0)
                        };
                        w[i + nx * (j + ny * k)] = back || front;
                    }
                }
            }
            Self { u, v, w }
        }

        /// Whether `x` face `(i, j, k)` is penalized.
        pub(super) fn u_at(&self, grid: &Grid3D, i: usize, j: usize, k: usize) -> bool {
            self.u[i + (grid.nx() + 1) * (j + grid.ny() * k)]
        }

        /// Whether `y` face `(i, j, k)` is penalized.
        pub(super) fn v_at(&self, grid: &Grid3D, i: usize, j: usize, k: usize) -> bool {
            self.v[i + grid.nx() * (j + (grid.ny() + 1) * k)]
        }

        /// Whether `z` face `(i, j, k)` is penalized.
        pub(super) fn w_at(&self, grid: &Grid3D, i: usize, j: usize, k: usize) -> bool {
            self.w[i + grid.nx() * (j + grid.ny() * k)]
        }
    }

    /// Applies one implicit penalization pass to every body face.
    pub(super) fn penalize(
        u: &mut Scalar3D,
        v: &mut Scalar3D,
        w: &mut Scalar3D,
        grid: &Grid3D,
        mask: &FaceMask3D,
        brinkman: &Brinkman3D,
        dt: f64,
    ) {
        let decay = brinkman.decay(dt);
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let [x0, y0, z0] = grid.origin();
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                for i in 0..=nx {
                    if mask.u_at(grid, i, j, k) {
                        let x = x0 + i as f64 * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[0];
                        let old = u.value(i as isize, j as isize, k as isize);
                        u.set(i, j, k, [target + (old - target) * decay]);
                    }
                }
            }
        }
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            for j in 0..=ny {
                let y = y0 + j as f64 * grid.dy();
                for i in 0..nx {
                    if mask.v_at(grid, i, j, k) {
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[1];
                        let old = v.value(i as isize, j as isize, k as isize);
                        v.set(i, j, k, [target + (old - target) * decay]);
                    }
                }
            }
        }
        for k in 0..=nz {
            let z = z0 + k as f64 * grid.dz();
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                for i in 0..nx {
                    if mask.w_at(grid, i, j, k) {
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[2];
                        let old = w.value(i as isize, j as isize, k as isize);
                        w.set(i, j, k, [target + (old - target) * decay]);
                    }
                }
            }
        }
    }

    /// Largest slip speed relative to the solid velocity on any face touching
    /// the body.
    pub(super) fn slip_speed(
        u: &Scalar3D,
        v: &Scalar3D,
        w: &Scalar3D,
        grid: &Grid3D,
        mask: &FaceMask3D,
        brinkman: &Brinkman3D,
    ) -> f64 {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let [x0, y0, z0] = grid.origin();
        let mut slip: f64 = 0.0;
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                for i in 0..=nx {
                    if mask.u_at(grid, i, j, k) {
                        let x = x0 + i as f64 * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[0];
                        slip =
                            slip.max((u.value(i as isize, j as isize, k as isize) - target).abs());
                    }
                }
            }
        }
        for k in 0..nz {
            let z = z0 + (k as f64 + 0.5) * grid.dz();
            for j in 0..=ny {
                let y = y0 + j as f64 * grid.dy();
                for i in 0..nx {
                    if mask.v_at(grid, i, j, k) {
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[1];
                        slip =
                            slip.max((v.value(i as isize, j as isize, k as isize) - target).abs());
                    }
                }
            }
        }
        for k in 0..=nz {
            let z = z0 + k as f64 * grid.dz();
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                for i in 0..nx {
                    if mask.w_at(grid, i, j, k) {
                        let x = x0 + (i as f64 + 0.5) * grid.dx();
                        let target = brinkman.solid_velocity_at([x, y, z])[2];
                        slip =
                            slip.max((w.value(i as isize, j as isize, k as isize) - target).abs());
                    }
                }
            }
        }
        slip
    }
}

/// Momentum operators on the staggered 3D (MAC) grid.
mod momentum3d {
    use super::{CellIndex, FlowBc3D, FlowBounds3D};
    use crate::field3d::{FaceVector3D, Scalar3D};
    use crate::flux::AdvectionScheme;
    use crate::grid::Bc;
    use crate::grid3d::{Bounds3D, Grid3D};

    /// Wall motion passed alongside the boundary layout: the domain bounds plus
    /// the tangential velocity of the `z = z_max` lid (zero for a stationary
    /// lid) and the normal speed of any inflow side.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct WallMotion3D {
        pub bounds: FlowBounds3D,
        pub lid_velocity: [f64; 3],
        pub inflow_velocity: f64,
    }

    /// Cell-centred boundary conditions: a no-slip wall becomes a zero-gradient
    /// (mirror) cell ghost, a periodic side wraps.
    pub(super) fn cell_bounds(bounds: FlowBounds3D) -> Bounds3D {
        let map = |side: FlowBc3D| match side {
            FlowBc3D::NoSlip | FlowBc3D::Inflow | FlowBc3D::Outflow => Bc::Neumann,
            FlowBc3D::Periodic => Bc::Periodic,
        };
        Bounds3D {
            left: map(bounds.left),
            right: map(bounds.right),
            bottom: map(bounds.bottom),
            top: map(bounds.top),
            back: map(bounds.back),
            front: map(bounds.front),
        }
    }

    /// Cell-centred boundary conditions for the pressure potential.
    ///
    /// No-slip walls and prescribed-velocity inlets are homogeneous Neumann
    /// boundaries, where the pressure correction leaves the velocity alone. An
    /// outlet is a homogeneous Dirichlet pressure outlet: the pressure
    /// gradient on that face is free to adjust the outlet flux so the
    /// projection conserves mass locally, as in the 2D solver. Without it the
    /// Poisson problem is singular on an open domain and needs a global outlet
    /// flux shift to be compatible.
    pub(super) fn pressure_bounds(bounds: FlowBounds3D) -> Bounds3D {
        let map = |side: FlowBc3D| match side {
            FlowBc3D::NoSlip | FlowBc3D::Inflow => Bc::Neumann,
            FlowBc3D::Outflow => Bc::Dirichlet(0.0),
            FlowBc3D::Periodic => Bc::Periodic,
        };
        Bounds3D {
            left: map(bounds.left),
            right: map(bounds.right),
            bottom: map(bounds.bottom),
            top: map(bounds.top),
            back: map(bounds.back),
            front: map(bounds.front),
        }
    }

    /// Velocity at `x` face `(i, j, k)`, resolving the staggered boundary
    /// conditions (mirror in `y`/`z`, wall or wrap in `x`).
    pub(super) fn u_at(
        u: &Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let bounds = walls.bounds;
        let nx = grid.nx() as isize;
        let ny = grid.ny() as isize;
        let nz = grid.nz() as isize;
        let jj = if j < 0 {
            match bounds.bottom {
                FlowBc3D::Periodic => j + ny,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -u_at(u, grid, walls, i, 0, k),
                FlowBc3D::Outflow => return u_at(u, grid, walls, i, 0, k),
            }
        } else if j >= ny {
            match bounds.top {
                FlowBc3D::Periodic => j - ny,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => {
                    return -u_at(u, grid, walls, i, ny - 1, k);
                }
                FlowBc3D::Outflow => return u_at(u, grid, walls, i, ny - 1, k),
            }
        } else {
            j
        };
        let kk = if k < 0 {
            match bounds.back {
                FlowBc3D::Periodic => k + nz,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -u_at(u, grid, walls, i, j, 0),
                FlowBc3D::Outflow => return u_at(u, grid, walls, i, j, 0),
            }
        } else if k >= nz {
            match bounds.front {
                FlowBc3D::Periodic => k - nz,
                FlowBc3D::NoSlip => {
                    return 2.0 * walls.lid_velocity[0] - u_at(u, grid, walls, i, j, nz - 1);
                }
                FlowBc3D::Inflow => return -u_at(u, grid, walls, i, j, nz - 1),
                FlowBc3D::Outflow => return u_at(u, grid, walls, i, j, nz - 1),
            }
        } else {
            k
        };
        let ii = if i < 0 {
            match bounds.left {
                FlowBc3D::Periodic => ((i % nx) + nx) % nx,
                FlowBc3D::NoSlip => return 0.0,
                FlowBc3D::Inflow => return walls.inflow_velocity,
                FlowBc3D::Outflow => return u_at(u, grid, walls, 0, jj, kk),
            }
        } else if i > nx {
            match bounds.right {
                FlowBc3D::Periodic => i % nx,
                FlowBc3D::NoSlip => return 0.0,
                FlowBc3D::Inflow => return -walls.inflow_velocity,
                FlowBc3D::Outflow => return u_at(u, grid, walls, nx, jj, kk),
            }
        } else {
            i
        };
        u.value(ii, jj, kk)
    }

    /// Velocity at `y` face `(i, j, k)`.
    pub(super) fn v_at(
        v: &Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let bounds = walls.bounds;
        let nx = grid.nx() as isize;
        let ny = grid.ny() as isize;
        let nz = grid.nz() as isize;
        let ii = if i < 0 {
            match bounds.left {
                FlowBc3D::Periodic => i + nx,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -v_at(v, grid, walls, 0, j, k),
                FlowBc3D::Outflow => return v_at(v, grid, walls, 0, j, k),
            }
        } else if i >= nx {
            match bounds.right {
                FlowBc3D::Periodic => i - nx,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => {
                    return -v_at(v, grid, walls, nx - 1, j, k);
                }
                FlowBc3D::Outflow => return v_at(v, grid, walls, nx - 1, j, k),
            }
        } else {
            i
        };
        let kk = if k < 0 {
            match bounds.back {
                FlowBc3D::Periodic => k + nz,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -v_at(v, grid, walls, i, j, 0),
                FlowBc3D::Outflow => return v_at(v, grid, walls, i, j, 0),
            }
        } else if k >= nz {
            match bounds.front {
                FlowBc3D::Periodic => k - nz,
                FlowBc3D::NoSlip => {
                    return 2.0 * walls.lid_velocity[1] - v_at(v, grid, walls, i, j, nz - 1);
                }
                FlowBc3D::Inflow => return -v_at(v, grid, walls, i, j, nz - 1),
                FlowBc3D::Outflow => return v_at(v, grid, walls, i, j, nz - 1),
            }
        } else {
            k
        };
        let jj = if j < 0 {
            match bounds.bottom {
                FlowBc3D::Periodic => ((j % ny) + ny) % ny,
                FlowBc3D::NoSlip | FlowBc3D::Outflow => return 0.0,
                FlowBc3D::Inflow => return walls.inflow_velocity,
            }
        } else if j > ny {
            match bounds.top {
                FlowBc3D::Periodic => j % ny,
                FlowBc3D::NoSlip | FlowBc3D::Outflow => return 0.0,
                FlowBc3D::Inflow => return -walls.inflow_velocity,
            }
        } else {
            j
        };
        v.value(ii, jj, kk)
    }

    /// Velocity at `z` face `(i, j, k)`.
    pub(super) fn w_at(
        w: &Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let bounds = walls.bounds;
        let nx = grid.nx() as isize;
        let ny = grid.ny() as isize;
        let nz = grid.nz() as isize;
        let ii = if i < 0 {
            match bounds.left {
                FlowBc3D::Periodic => i + nx,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -w_at(w, grid, walls, 0, j, k),
                FlowBc3D::Outflow => return w_at(w, grid, walls, 0, j, k),
            }
        } else if i >= nx {
            match bounds.right {
                FlowBc3D::Periodic => i - nx,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => {
                    return -w_at(w, grid, walls, nx - 1, j, k);
                }
                FlowBc3D::Outflow => return w_at(w, grid, walls, nx - 1, j, k),
            }
        } else {
            i
        };
        let jj = if j < 0 {
            match bounds.bottom {
                FlowBc3D::Periodic => j + ny,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => return -w_at(w, grid, walls, i, 0, k),
                FlowBc3D::Outflow => return w_at(w, grid, walls, i, 0, k),
            }
        } else if j >= ny {
            match bounds.top {
                FlowBc3D::Periodic => j - ny,
                FlowBc3D::NoSlip | FlowBc3D::Inflow => {
                    return -w_at(w, grid, walls, i, ny - 1, k);
                }
                FlowBc3D::Outflow => return w_at(w, grid, walls, i, ny - 1, k),
            }
        } else {
            j
        };
        let kk = if k < 0 {
            match bounds.back {
                FlowBc3D::Periodic => ((k % nz) + nz) % nz,
                FlowBc3D::NoSlip | FlowBc3D::Outflow => return 0.0,
                FlowBc3D::Inflow => return walls.inflow_velocity,
            }
        } else if k > nz {
            match bounds.front {
                FlowBc3D::Periodic => k % nz,
                FlowBc3D::NoSlip | FlowBc3D::Outflow => return 0.0,
                FlowBc3D::Inflow => return -walls.inflow_velocity,
            }
        } else {
            k
        };
        w.value(ii, jj, kk)
    }

    /// Vanishes the wall-normal velocity on no-slip sides, prescribes the
    /// normal inflow speed, extrapolates the outlet, and ties duplicated
    /// periodic faces together.
    pub(super) fn enforce_velocity_bounds(
        u: &mut Scalar3D,
        v: &mut Scalar3D,
        w: &mut Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
    ) {
        enforce_velocity_bounds_impl(u, v, w, grid, walls, false);
    }

    /// Pins no-slip walls, inlets and periodic duplicates while leaving an
    /// outflow face at its stored value. This is the pre-prediction boundary
    /// pass for open domains; the zero-gradient copy is re-imposed after the
    /// predictor, so the stored outlet momentum stays continuous across steps.
    pub(super) fn enforce_pinned_bounds(
        u: &mut Scalar3D,
        v: &mut Scalar3D,
        w: &mut Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
    ) {
        enforce_velocity_bounds_impl(u, v, w, grid, walls, true);
    }

    fn enforce_velocity_bounds_impl(
        u: &mut Scalar3D,
        v: &mut Scalar3D,
        w: &mut Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        preserve_outflow: bool,
    ) {
        let bounds = walls.bounds;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        for k in 0..nz {
            for j in 0..ny {
                match bounds.left {
                    FlowBc3D::NoSlip => u.set(0, j, k, [0.0]),
                    FlowBc3D::Inflow => u.set(0, j, k, [walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = u.value(1, j as isize, k as isize);
                            u.set(0, j, k, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
                match bounds.right {
                    FlowBc3D::NoSlip => u.set(nx, j, k, [0.0]),
                    FlowBc3D::Inflow => u.set(nx, j, k, [-walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = u.value(nx as isize - 1, j as isize, k as isize);
                            u.set(nx, j, k, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
            }
        }
        if bounds.left == FlowBc3D::Periodic && bounds.right == FlowBc3D::Periodic {
            for k in 0..nz {
                for j in 0..ny {
                    let val = u.value(0, j as isize, k as isize);
                    u.set(nx, j, k, [val]);
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                match bounds.bottom {
                    FlowBc3D::NoSlip => v.set(i, 0, k, [0.0]),
                    FlowBc3D::Inflow => v.set(i, 0, k, [walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = v.value(i as isize, 1, k as isize);
                            v.set(i, 0, k, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
                match bounds.top {
                    FlowBc3D::NoSlip => v.set(i, ny, k, [0.0]),
                    FlowBc3D::Inflow => v.set(i, ny, k, [-walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = v.value(i as isize, ny as isize - 1, k as isize);
                            v.set(i, ny, k, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
            }
        }
        if bounds.bottom == FlowBc3D::Periodic && bounds.top == FlowBc3D::Periodic {
            for k in 0..nz {
                for i in 0..nx {
                    let val = v.value(i as isize, 0, k as isize);
                    v.set(i, ny, k, [val]);
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                match bounds.back {
                    FlowBc3D::NoSlip => w.set(i, j, 0, [0.0]),
                    FlowBc3D::Inflow => w.set(i, j, 0, [walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = w.value(i as isize, j as isize, 1);
                            w.set(i, j, 0, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
                match bounds.front {
                    FlowBc3D::NoSlip => w.set(i, j, nz, [0.0]),
                    FlowBc3D::Inflow => w.set(i, j, nz, [-walls.inflow_velocity]),
                    FlowBc3D::Outflow => {
                        if !preserve_outflow {
                            let value = w.value(i as isize, j as isize, nz as isize - 1);
                            w.set(i, j, nz, [value]);
                        }
                    }
                    FlowBc3D::Periodic => {}
                }
            }
        }
        if bounds.back == FlowBc3D::Periodic && bounds.front == FlowBc3D::Periodic {
            for j in 0..ny {
                for i in 0..nx {
                    let val = w.value(i as isize, j as isize, 0);
                    w.set(i, j, nz, [val]);
                }
            }
        }
    }

    /// Post-projection enforcement: pins walls, inlets and periodic duplicates
    /// but leaves an outflow face at the value the projection gave it.
    ///
    /// Re-imposing a zero-gradient copy on the outlet after the projection
    /// would overwrite the pressure correction there and inject a divergence in
    /// the last fluid cell. The zero-gradient condition is applied before the
    /// momentum predictor instead; the projection then updates the outlet face
    /// through the pressure gradient of the Dirichlet pressure outlet, so the
    /// correction sets the outlet flux that makes the last cell divergence-free.
    pub(super) fn enforce_projected_bounds(
        u: &mut Scalar3D,
        v: &mut Scalar3D,
        w: &mut Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
    ) {
        let bounds = walls.bounds;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        for k in 0..nz {
            for j in 0..ny {
                if bounds.left == FlowBc3D::NoSlip {
                    u.set(0, j, k, [0.0]);
                }
                if bounds.left == FlowBc3D::Inflow {
                    u.set(0, j, k, [walls.inflow_velocity]);
                }
                if bounds.right == FlowBc3D::NoSlip {
                    u.set(nx, j, k, [0.0]);
                }
                if bounds.right == FlowBc3D::Inflow {
                    u.set(nx, j, k, [-walls.inflow_velocity]);
                }
            }
        }
        if bounds.left == FlowBc3D::Periodic && bounds.right == FlowBc3D::Periodic {
            for k in 0..nz {
                for j in 0..ny {
                    let val = u.value(0, j as isize, k as isize);
                    u.set(nx, j, k, [val]);
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                if bounds.bottom == FlowBc3D::NoSlip {
                    v.set(i, 0, k, [0.0]);
                }
                if bounds.bottom == FlowBc3D::Inflow {
                    v.set(i, 0, k, [walls.inflow_velocity]);
                }
                if bounds.top == FlowBc3D::NoSlip {
                    v.set(i, ny, k, [0.0]);
                }
                if bounds.top == FlowBc3D::Inflow {
                    v.set(i, ny, k, [-walls.inflow_velocity]);
                }
            }
        }
        if bounds.bottom == FlowBc3D::Periodic && bounds.top == FlowBc3D::Periodic {
            for k in 0..nz {
                for i in 0..nx {
                    let val = v.value(i as isize, 0, k as isize);
                    v.set(i, ny, k, [val]);
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                if bounds.back == FlowBc3D::NoSlip {
                    w.set(i, j, 0, [0.0]);
                }
                if bounds.back == FlowBc3D::Inflow {
                    w.set(i, j, 0, [walls.inflow_velocity]);
                }
                if bounds.front == FlowBc3D::NoSlip {
                    w.set(i, j, nz, [0.0]);
                }
                if bounds.front == FlowBc3D::Inflow {
                    w.set(i, j, nz, [-walls.inflow_velocity]);
                }
            }
        }
        if bounds.back == FlowBc3D::Periodic && bounds.front == FlowBc3D::Periodic {
            for j in 0..ny {
                for i in 0..nx {
                    let val = w.value(i as isize, j as isize, 0);
                    w.set(i, j, nz, [val]);
                }
            }
        }
    }

    /// Faces of `u` that participate in the momentum update.
    pub(super) fn u_face_range(grid: &Grid3D, bounds: FlowBounds3D) -> (usize, usize) {
        if bounds.left == FlowBc3D::Periodic && bounds.right == FlowBc3D::Periodic {
            (0, grid.nx())
        } else {
            (1, grid.nx() - 1)
        }
    }

    /// Faces of `v` that participate in the momentum update.
    pub(super) fn v_face_range(grid: &Grid3D, bounds: FlowBounds3D) -> (usize, usize) {
        if bounds.bottom == FlowBc3D::Periodic && bounds.top == FlowBc3D::Periodic {
            (0, grid.ny())
        } else {
            (1, grid.ny() - 1)
        }
    }

    /// Faces of `w` that participate in the momentum update.
    pub(super) fn w_face_range(grid: &Grid3D, bounds: FlowBounds3D) -> (usize, usize) {
        if bounds.back == FlowBc3D::Periodic && bounds.front == FlowBc3D::Periodic {
            (0, grid.nz())
        } else {
            (1, grid.nz() - 1)
        }
    }

    /// Discrete Laplacian of the `x` velocity on the faces it evolves.
    pub(super) fn laplacian_u(u: &Scalar3D, grid: &Grid3D, walls: WallMotion3D) -> Scalar3D {
        let bounds = walls.bounds;
        let (ny, nz) = (grid.ny(), grid.nz());
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let (i0, i1) = u_face_range(grid, bounds);
        let mut out = Scalar3D::x_face(grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in i0..=i1 {
                    out.set(
                        i,
                        j,
                        k,
                        [laplacian_at(
                            |ii, jj, kk| u_at(u, grid, walls, ii, jj, kk),
                            i as isize,
                            j as isize,
                            k as isize,
                            dx,
                            dy,
                            dz,
                        )],
                    );
                }
            }
        }
        out
    }

    /// Discrete Laplacian of the `y` velocity on the faces it evolves.
    pub(super) fn laplacian_v(v: &Scalar3D, grid: &Grid3D, walls: WallMotion3D) -> Scalar3D {
        let bounds = walls.bounds;
        let (nx, nz) = (grid.nx(), grid.nz());
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let (j0, j1) = v_face_range(grid, bounds);
        let mut out = Scalar3D::y_face(grid.clone());
        for k in 0..nz {
            for j in j0..=j1 {
                for i in 0..nx {
                    out.set(
                        i,
                        j,
                        k,
                        [laplacian_at(
                            |ii, jj, kk| v_at(v, grid, walls, ii, jj, kk),
                            i as isize,
                            j as isize,
                            k as isize,
                            dx,
                            dy,
                            dz,
                        )],
                    );
                }
            }
        }
        out
    }

    /// Discrete Laplacian of the `z` velocity on the faces it evolves.
    pub(super) fn laplacian_w(w: &Scalar3D, grid: &Grid3D, walls: WallMotion3D) -> Scalar3D {
        let bounds = walls.bounds;
        let (nx, ny) = (grid.nx(), grid.ny());
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let (k0, k1) = w_face_range(grid, bounds);
        let mut out = Scalar3D::z_face(grid.clone());
        for k in k0..=k1 {
            for j in 0..ny {
                for i in 0..nx {
                    out.set(
                        i,
                        j,
                        k,
                        [laplacian_at(
                            |ii, jj, kk| w_at(w, grid, walls, ii, jj, kk),
                            i as isize,
                            j as isize,
                            k as isize,
                            dx,
                            dy,
                            dz,
                        )],
                    );
                }
            }
        }
        out
    }

    /// Seven-point Laplacian of a face component sampled through `at`.
    fn laplacian_at(
        at: impl Fn(isize, isize, isize) -> f64,
        i: isize,
        j: isize,
        k: isize,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> f64 {
        let centre = at(i, j, k);
        let lap_x = (at(i + 1, j, k) - 2.0 * centre + at(i - 1, j, k)) / (dx * dx);
        let lap_y = (at(i, j + 1, k) - 2.0 * centre + at(i, j - 1, k)) / (dy * dy);
        let lap_z = (at(i, j, k + 1) - 2.0 * centre + at(i, j, k - 1)) / (dz * dz);
        lap_x + lap_y + lap_z
    }

    /// Cell-centred `-div(u ⊗ u)` for the three velocity components, using the
    /// configured upwind reconstruction.
    pub(super) fn advective_tendency(
        u: &Scalar3D,
        v: &Scalar3D,
        w: &Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        scheme: AdvectionScheme,
    ) -> (Scalar3D, Scalar3D, Scalar3D) {
        let bounds = walls.bounds;
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut uc = Scalar3D::cell(grid.clone());
        let mut vc = Scalar3D::cell(grid.clone());
        let mut wc = Scalar3D::cell(grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    uc.set_value(
                        i,
                        j,
                        k,
                        0.5 * (u_at(u, grid, walls, ii, jj, kk)
                            + u_at(u, grid, walls, ii + 1, jj, kk)),
                    );
                    vc.set_value(
                        i,
                        j,
                        k,
                        0.5 * (v_at(v, grid, walls, ii, jj, kk)
                            + v_at(v, grid, walls, ii, jj + 1, kk)),
                    );
                    wc.set_value(
                        i,
                        j,
                        k,
                        0.5 * (w_at(w, grid, walls, ii, jj, kk)
                            + w_at(w, grid, walls, ii, jj, kk + 1)),
                    );
                }
            }
        }
        let centre = cell_bounds(bounds);
        uc.set_bounds(centre);
        vc.set_bounds(centre);
        wc.set_bounds(centre);
        (
            tendency(&uc, 0, u, v, w, grid, walls, scheme),
            tendency(&vc, 1, u, v, w, grid, walls, scheme),
            tendency(&wc, 2, u, v, w, grid, walls, scheme),
        )
    }

    /// `-div(u φ)` at cell centres for the cell sample `phi` of velocity
    /// `component`.
    ///
    /// Flow entering through an inlet carries the prescribed velocity: the
    /// inflow speed for the normal component and zero for the others. The ghost
    /// behind the inlet puts that value on the face.
    #[allow(clippy::too_many_arguments)]
    fn tendency(
        phi: &Scalar3D,
        component: usize,
        u: &Scalar3D,
        v: &Scalar3D,
        w: &Scalar3D,
        grid: &Grid3D,
        walls: WallMotion3D,
        scheme: AdvectionScheme,
    ) -> Scalar3D {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let bounds = walls.bounds;
        let sides = [
            [bounds.left, bounds.right],
            [bounds.bottom, bounds.top],
            [bounds.back, bounds.front],
        ];
        // Prescribed value on the low (0) or high (1) side of `axis`.
        let inlet = |axis: usize, high: usize| {
            (sides[axis][high] == FlowBc3D::Inflow).then(|| match (axis == component, high) {
                (false, _) => 0.0,
                (true, 0) => walls.inflow_velocity,
                (true, _) => -walls.inflow_velocity,
            })
        };
        let entering = |axis: usize, face: usize, count: usize, speed: f64| {
            if face == 0 && speed >= 0.0 {
                inlet(axis, 0)
            } else if face == count && speed < 0.0 {
                inlet(axis, 1)
            } else {
                None
            }
        };
        let cells = [nx as isize, ny as isize, nz as isize];
        let at = |cell: CellIndex| {
            let mut first = [cell.0, cell.1, cell.2];
            for axis in 0..3 {
                let high = usize::from(first[axis] >= cells[axis]);
                if (0..cells[axis]).contains(&first[axis]) {
                    continue;
                }
                if let Some(value) = inlet(axis, high) {
                    first[axis] = if high == 1 { cells[axis] - 1 } else { 0 };
                    return 2.0 * value - phi.value(first[0], first[1], first[2]);
                }
            }
            phi.value(cell.0, cell.1, cell.2)
        };
        let mut fx = Scalar3D::x_face(grid.clone());
        let mut fy = Scalar3D::y_face(grid.clone());
        let mut fz = Scalar3D::z_face(grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let speed = u_at(u, grid, walls, ii, jj, kk);
                    let (near, far, down) = upwind_cells(ii, jj, kk, speed, Axis3::X);
                    let face = entering(0, i, nx, speed)
                        .unwrap_or_else(|| face_value(&at, near, far, down, scheme));
                    fx.set(i, j, k, [-speed * face]);
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let speed = v_at(v, grid, walls, ii, jj, kk);
                    let (near, far, down) = upwind_cells(ii, jj, kk, speed, Axis3::Y);
                    let face = entering(1, j, ny, speed)
                        .unwrap_or_else(|| face_value(&at, near, far, down, scheme));
                    fy.set(i, j, k, [-speed * face]);
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                    let speed = w_at(w, grid, walls, ii, jj, kk);
                    let (near, far, down) = upwind_cells(ii, jj, kk, speed, Axis3::Z);
                    let face = entering(2, k, nz, speed)
                        .unwrap_or_else(|| face_value(&at, near, far, down, scheme));
                    fz.set(i, j, k, [-speed * face]);
                }
            }
        }
        let flux = FaceVector3D {
            x: fx,
            y: fy,
            z: fz,
        };
        let mut out = flux.divergence();
        out.set_bounds(phi.bounds());
        out
    }

    /// The three face-normal axes of the MAC grid.
    #[derive(Clone, Copy)]
    enum Axis3 {
        X,
        Y,
        Z,
    }

    impl Axis3 {
        fn offset(self) -> (isize, isize, isize) {
            match self {
                Axis3::X => (1, 0, 0),
                Axis3::Y => (0, 1, 0),
                Axis3::Z => (0, 0, 1),
            }
        }
    }

    /// The adjacent, far-upstream and downstream cells for face `(i, j, k)`.
    ///
    /// Face `(i, j, k)` sits on the low side of cell `(i, j, k)` (the grid's
    /// `divergence` differences `F(i+1) - F(i)`), so for a positive speed the
    /// upstream cell is `(i - di, ...)` and for a negative speed it is
    /// `(i, j, k)` itself — the same convention as the 2D momentum advection.
    fn upwind_cells(
        i: isize,
        j: isize,
        k: isize,
        speed: f64,
        axis: Axis3,
    ) -> (CellIndex, CellIndex, CellIndex) {
        let (di, dj, dk) = axis.offset();
        if speed >= 0.0 {
            (
                (i - di, j - dj, k - dk),
                (i - 2 * di, j - 2 * dj, k - 2 * dk),
                (i, j, k),
            )
        } else {
            (
                (i, j, k),
                (i + di, j + dj, k + dk),
                (i - di, j - dj, k - dk),
            )
        }
    }

    /// Upwind face value from the adjacent, far-upstream and downstream cells.
    fn face_value(
        at: &impl Fn(CellIndex) -> f64,
        near: CellIndex,
        far: CellIndex,
        down: CellIndex,
        scheme: AdvectionScheme,
    ) -> f64 {
        let first = at(near);
        match scheme {
            AdvectionScheme::Upwind => first,
            AdvectionScheme::SecondOrderUpwind => 1.5 * first - 0.5 * at(far),
            AdvectionScheme::LimitedSecondOrderUpwind => {
                crate::flux::limited_upwind_face(first, at(far), at(down))
            }
        }
    }

    /// Cell value with the boundary wrap (periodic) or clamp (wall) resolved
    /// without relying on a previously filled ghost layer.
    fn cell_sample(field: &Scalar3D, grid: &Grid3D, i: isize, j: isize, k: isize) -> f64 {
        let nx = grid.nx() as isize;
        let ny = grid.ny() as isize;
        let nz = grid.nz() as isize;
        let bounds = field.bounds();
        let i = if i < 0 {
            if bounds.left == Bc::Periodic {
                i.rem_euclid(nx)
            } else {
                0
            }
        } else if i >= nx {
            if bounds.right == Bc::Periodic {
                i.rem_euclid(nx)
            } else {
                nx - 1
            }
        } else {
            i
        };
        let j = if j < 0 {
            if bounds.bottom == Bc::Periodic {
                j.rem_euclid(ny)
            } else {
                0
            }
        } else if j >= ny {
            if bounds.top == Bc::Periodic {
                j.rem_euclid(ny)
            } else {
                ny - 1
            }
        } else {
            j
        };
        let k = if k < 0 {
            if bounds.back == Bc::Periodic {
                k.rem_euclid(nz)
            } else {
                0
            }
        } else if k >= nz {
            if bounds.front == Bc::Periodic {
                k.rem_euclid(nz)
            } else {
                nz - 1
            }
        } else {
            k
        };
        field.value(i, j, k)
    }

    /// Interpolates a cell-centred tendency to the `x` faces it drives.
    pub(super) fn face_interp_x(cell: &Scalar3D, grid: &Grid3D) -> Scalar3D {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut out = Scalar3D::x_face(grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let west = cell_sample(cell, grid, i as isize - 1, j as isize, k as isize);
                    let east = cell_sample(cell, grid, i as isize, j as isize, k as isize);
                    out.set(i, j, k, [0.5 * (west + east)]);
                }
            }
        }
        out
    }

    /// Interpolates a cell-centred tendency to the `y` faces it drives.
    pub(super) fn face_interp_y(cell: &Scalar3D, grid: &Grid3D) -> Scalar3D {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut out = Scalar3D::y_face(grid.clone());
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let south = cell_sample(cell, grid, i as isize, j as isize - 1, k as isize);
                    let north = cell_sample(cell, grid, i as isize, j as isize, k as isize);
                    out.set(i, j, k, [0.5 * (south + north)]);
                }
            }
        }
        out
    }

    /// Interpolates a cell-centred tendency to the `z` faces it drives.
    pub(super) fn face_interp_z(cell: &Scalar3D, grid: &Grid3D) -> Scalar3D {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut out = Scalar3D::z_face(grid.clone());
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let back = cell_sample(cell, grid, i as isize, j as isize, k as isize - 1);
                    let front = cell_sample(cell, grid, i as isize, j as isize, k as isize);
                    out.set(i, j, k, [0.5 * (back + front)]);
                }
            }
        }
        out
    }

    /// Average of a cell field at an `x` face.
    pub(super) fn cell_mean_x(
        field: &Scalar3D,
        grid: &Grid3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let west = cell_sample(field, grid, i - 1, j, k);
        let east = cell_sample(field, grid, i, j, k);
        0.5 * (west + east)
    }

    /// Average of a cell field at a `y` face.
    pub(super) fn cell_mean_y(
        field: &Scalar3D,
        grid: &Grid3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let south = cell_sample(field, grid, i, j - 1, k);
        let north = cell_sample(field, grid, i, j, k);
        0.5 * (south + north)
    }

    /// Average of a cell field at a `z` face.
    pub(super) fn cell_mean_z(
        field: &Scalar3D,
        grid: &Grid3D,
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let back = cell_sample(field, grid, i, j, k - 1);
        let front = cell_sample(field, grid, i, j, k);
        0.5 * (back + front)
    }
}

/// Pressure projection: a matrix-free multigrid-preconditioned conjugate-gradient
/// solve of the 3D Poisson equation for the kinematic pressure.
///
/// The preconditioner is a symmetric V-cycle: two Gauss-Seidel sweeps on each
/// level, trilinear restriction and prolongation, and a fixed-sweep coarse
/// solve two grid coarsenings below the fine grid. The hierarchy coarsens the
/// masked seven-point stencil by averaging the body mask, so a coarse cell is
/// fluid when any of its eight fine children is fluid.
///
/// With `φ = p / ρ₀` and the discrete cell Laplacian `L = div(grad)`, the
/// correction `u ← u* - dt grad φ` with `-L φ = (1/dt) div u*` leaves
/// `div u = 0`. The system is symmetric positive definite on the fluid cells;
/// the body cells are not unknowns and the faces touching them carry zero
/// velocity, so the corrected field is divergence-free *and* no-slip in one
/// projection. Closed and periodic domains give `A` a constant null space, so
/// the right-hand side is projected to zero mean and the gauge is fixed to zero
/// mean after the solve.
mod pressure3d {
    use crate::field3d::Scalar3D;
    use crate::grid::Bc;
    use crate::grid3d::{Bounds3D, Region3D};
    use crate::kahan::KahanSum;

    /// Iterations between exact-residual restarts of the conjugate-gradient loop.
    const RESTART_INTERVAL: usize = 256;

    /// Number of grid coarsenings in the multigrid hierarchy.
    const COARSE_LEVELS: usize = 2;

    /// Gauss-Seidel sweeps before and after each coarse-grid correction.
    const PRE_SWEEPS: usize = 2;
    const POST_SWEEPS: usize = 2;

    /// Symmetric Gauss-Seidel sweeps on the coarsest grid.
    const COARSE_SWEEPS: usize = 12;

    /// Six axis neighbours in west, east, south, north, back, front order.
    const NEIGHBOURS: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];

    /// Dirichlet value on one side of the box, if that side prescribes the
    /// pressure.
    fn dirichlet_value(bounds: Bounds3D, axis: usize, high: bool) -> Option<f64> {
        let side = match (axis, high) {
            (0, false) => bounds.left,
            (0, true) => bounds.right,
            (1, false) => bounds.bottom,
            (1, true) => bounds.top,
            (2, false) => bounds.back,
            _ => bounds.front,
        };
        match side {
            Bc::Dirichlet(value) => Some(value),
            _ => None,
        }
    }

    /// One level of the geometric multigrid hierarchy: the masked seven-point
    /// stencil on the fine grid or a coarsened copy of it.
    struct Level {
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
        wrap: [bool; 3],
        fluid: Vec<bool>,
        diagonal: Vec<f64>,
        links: Vec<[(usize, f64); 6]>,
    }

    impl Level {
        fn build(
            dims: [usize; 3],
            dx: f64,
            dy: f64,
            dz: f64,
            wrap: [bool; 3],
            bounds: Bounds3D,
            fluid: Vec<bool>,
        ) -> Self {
            let [nx, ny, nz] = dims;
            let count = nx * ny * nz;
            let (inv_dx2, inv_dy2, inv_dz2) = (1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz));
            let index = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);

            // Seven-point stencil with the body faces removed: a face touching
            // a solid cell is a wall (zero velocity), so it contributes nothing
            // to the cell's divergence or to its potential equation.
            let mut diagonal = vec![0.0; count];
            let mut links: Vec<[(usize, f64); 6]> = vec![[(0, 0.0); 6]; count];
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = index(i, j, k);
                        if !fluid[idx] {
                            diagonal[idx] = 1.0;
                            continue;
                        }
                        let mut sum = 0.0;
                        let mut stencil = [(0usize, 0.0f64); 6];
                        for (slot, (di, dj, dk)) in NEIGHBOURS.into_iter().enumerate() {
                            let (axis, weight) = match (di, dj, dk) {
                                (-1, 0, 0) | (1, 0, 0) => (0, inv_dx2),
                                (0, -1, 0) | (0, 1, 0) => (1, inv_dy2),
                                _ => (2, inv_dz2),
                            };
                            let (base, delta, length) = match axis {
                                0 => (i, di, nx),
                                1 => (j, dj, ny),
                                _ => (k, dk, nz),
                            };
                            let raw = base as isize + delta;
                            let along = if raw < 0 || raw >= length as isize {
                                if wrap[axis] {
                                    Some(raw.rem_euclid(length as isize) as usize)
                                } else {
                                    None
                                }
                            } else {
                                Some(raw as usize)
                            };
                            let Some(along) = along else {
                                // A Dirichlet boundary places the prescribed
                                // value on the domain face; the cell-centred
                                // ghost `2g - interior` contributes `2 w` to
                                // the diagonal (and `2 w g` to the RHS).
                                if dirichlet_value(bounds, axis, delta > 0).is_some() {
                                    sum += 2.0 * weight;
                                }
                                continue;
                            };
                            let (ni, nj, nk) = match axis {
                                0 => (along, j, k),
                                1 => (i, along, k),
                                _ => (i, j, along),
                            };
                            let neighbour = index(ni, nj, nk);
                            if fluid[neighbour] {
                                stencil[slot] = (neighbour, weight);
                                sum += weight;
                            }
                        }
                        links[idx] = stencil;
                        diagonal[idx] = sum;
                    }
                }
            }
            Self {
                nx,
                ny,
                nz,
                dx,
                dy,
                dz,
                wrap,
                fluid,
                diagonal,
                links,
            }
        }

        fn len(&self) -> usize {
            self.nx * self.ny * self.nz
        }

        fn index(&self, i: usize, j: usize, k: usize) -> usize {
            i + self.nx * (j + self.ny * k)
        }

        fn apply(&self, input: &[f64], out: &mut [f64]) {
            for idx in 0..self.len() {
                let mut value = self.diagonal[idx] * input[idx];
                for &(neighbour, weight) in &self.links[idx] {
                    if weight != 0.0 {
                        value -= weight * input[neighbour];
                    }
                }
                out[idx] = value;
            }
        }

        fn smooth_forward(&self, x: &mut [f64], b: &[f64]) {
            for idx in 0..self.len() {
                if !self.fluid[idx] || self.diagonal[idx] == 0.0 {
                    continue;
                }
                let mut value = b[idx];
                for &(neighbour, weight) in &self.links[idx] {
                    if weight != 0.0 {
                        value += weight * x[neighbour];
                    }
                }
                x[idx] = value / self.diagonal[idx];
            }
        }

        fn smooth_backward(&self, x: &mut [f64], b: &[f64]) {
            for idx in (0..self.len()).rev() {
                if !self.fluid[idx] || self.diagonal[idx] == 0.0 {
                    continue;
                }
                let mut value = b[idx];
                for &(neighbour, weight) in &self.links[idx] {
                    if weight != 0.0 {
                        value += weight * x[neighbour];
                    }
                }
                x[idx] = value / self.diagonal[idx];
            }
        }

        /// Coarsens by a factor of two on every axis. A coarse cell is fluid
        /// when any of its eight fine children is fluid.
        fn coarsen(&self, bounds: Bounds3D) -> Option<Level> {
            if self.nx < 4 || self.ny < 4 || self.nz < 4 {
                return None;
            }
            if !self.nx.is_multiple_of(2)
                || !self.ny.is_multiple_of(2)
                || !self.nz.is_multiple_of(2)
            {
                return None;
            }
            let (nx, ny, nz) = (self.nx / 2, self.ny / 2, self.nz / 2);
            let mut fluid = vec![false; nx * ny * nz];
            for k in 0..self.nz {
                for j in 0..self.ny {
                    for i in 0..self.nx {
                        if self.fluid[self.index(i, j, k)] {
                            fluid[i / 2 + nx * (j / 2 + ny * (k / 2))] = true;
                        }
                    }
                }
            }
            Some(Level::build(
                [nx, ny, nz],
                self.dx * 2.0,
                self.dy * 2.0,
                self.dz * 2.0,
                self.wrap,
                bounds,
                fluid,
            ))
        }
    }

    /// Trilinear interpolation weights of fine cell `i` on the coarse axis.
    fn axis_weights(i: usize, nc: usize, periodic: bool) -> [(usize, f64); 2] {
        if i.is_multiple_of(2) {
            let upper = i / 2;
            if upper == 0 {
                if periodic {
                    [(0, 0.75), (nc - 1, 0.25)]
                } else {
                    [(0, 1.0), (0, 0.0)]
                }
            } else {
                [(upper - 1, 0.25), (upper, 0.75)]
            }
        } else {
            let lower = i / 2;
            let upper = lower + 1;
            if upper < nc {
                [(lower, 0.75), (upper, 0.25)]
            } else if periodic {
                [(lower, 0.75), (0, 0.25)]
            } else {
                [(lower, 1.0), (0, 0.0)]
            }
        }
    }

    /// Restricts the fine residual with the transpose of trilinear
    /// prolongation, scaled by the eight fine cells of a coarse cell.
    fn restrict(fine: &Level, coarse: &Level, residual: &[f64], out: &mut [f64]) {
        for k in 0..fine.nz {
            for j in 0..fine.ny {
                for i in 0..fine.nx {
                    let idx = fine.index(i, j, k);
                    if !fine.fluid[idx] {
                        continue;
                    }
                    let value = residual[idx];
                    if value == 0.0 {
                        continue;
                    }
                    let wx = axis_weights(i, coarse.nx, fine.wrap[0]);
                    let wy = axis_weights(j, coarse.ny, fine.wrap[1]);
                    let wz = axis_weights(k, coarse.nz, fine.wrap[2]);
                    for &(ci, wxi) in &wx {
                        for &(cj, wyj) in &wy {
                            for &(ck, wzk) in &wz {
                                let weight = wxi * wyj * wzk;
                                if weight != 0.0 {
                                    out[coarse.index(ci, cj, ck)] += value * weight * 0.125;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Adds the trilinearly interpolated coarse correction to the fine error.
    fn prolongate(fine: &Level, coarse: &Level, correction: &[f64], x: &mut [f64]) {
        for k in 0..fine.nz {
            for j in 0..fine.ny {
                for i in 0..fine.nx {
                    let idx = fine.index(i, j, k);
                    if !fine.fluid[idx] {
                        continue;
                    }
                    let wx = axis_weights(i, coarse.nx, fine.wrap[0]);
                    let wy = axis_weights(j, coarse.ny, fine.wrap[1]);
                    let wz = axis_weights(k, coarse.nz, fine.wrap[2]);
                    let mut value = 0.0;
                    for &(ci, wxi) in &wx {
                        for &(cj, wyj) in &wy {
                            for &(ck, wzk) in &wz {
                                let weight = wxi * wyj * wzk;
                                if weight != 0.0 {
                                    value += weight * correction[coarse.index(ci, cj, ck)];
                                }
                            }
                        }
                    }
                    x[idx] += value;
                }
            }
        }
    }

    /// Symmetric multigrid V-cycle solving `A x ≈ b` in place.
    fn v_cycle(levels: &[Level], level: usize, b: &[f64], x: &mut [f64]) {
        let fine = &levels[level];
        if level + 1 == levels.len() {
            for _ in 0..COARSE_SWEEPS {
                fine.smooth_forward(x, b);
                fine.smooth_backward(x, b);
            }
            return;
        }
        for _ in 0..PRE_SWEEPS {
            fine.smooth_forward(x, b);
        }
        let mut ax = vec![0.0; fine.len()];
        fine.apply(x, &mut ax);
        let mut residual = vec![0.0; fine.len()];
        for idx in 0..fine.len() {
            residual[idx] = b[idx] - ax[idx];
        }
        let coarse = &levels[level + 1];
        let mut coarse_rhs = vec![0.0; coarse.len()];
        restrict(fine, coarse, &residual, &mut coarse_rhs);
        let mut coarse_error = vec![0.0; coarse.len()];
        v_cycle(levels, level + 1, &coarse_rhs, &mut coarse_error);
        prolongate(fine, coarse, &coarse_error, x);
        for _ in 0..POST_SWEEPS {
            fine.smooth_backward(x, b);
        }
    }

    /// A completed 3D Poisson solve.
    pub(super) struct PoissonSolution3D {
        /// Kinematic pressure `φ` with zero mean over the fluid cells.
        pub pressure: Scalar3D,
        /// Conjugate-gradient iterations taken.
        pub iterations: usize,
        /// Final relative residual `||r|| / ||b||`.
        pub residual: f64,
    }

    /// Solves `-L φ = rhs` starting from `initial` (the previous step's
    /// potential).
    pub(super) fn solve_with_initial(
        rhs: &Scalar3D,
        initial: Option<&[f64]>,
        tolerance: f64,
        max_iterations: usize,
        bounds: Bounds3D,
        solid: Option<&Region3D>,
    ) -> PoissonSolution3D {
        let grid = rhs.grid().clone();
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let count = nx * ny * nz;
        let wrap = [
            bounds.left == crate::grid::Bc::Periodic && bounds.right == crate::grid::Bc::Periodic,
            bounds.bottom == crate::grid::Bc::Periodic && bounds.top == crate::grid::Bc::Periodic,
            bounds.back == crate::grid::Bc::Periodic && bounds.front == crate::grid::Bc::Periodic,
        ];
        let has_dirichlet = (0..3).any(|axis| {
            dirichlet_value(bounds, axis, false).is_some()
                || dirichlet_value(bounds, axis, true).is_some()
        });

        let index = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
        let is_fluid = |i: usize, j: usize, k: usize| solid.is_none_or(|r| !r.contains(i, j, k));

        let mut fluid = vec![false; count];
        for (i, j, k) in grid.iter_cells() {
            fluid[index(i, j, k)] = is_fluid(i, j, k);
        }
        let mut levels = vec![Level::build([nx, ny, nz], dx, dy, dz, wrap, bounds, fluid)];
        while levels.len() <= COARSE_LEVELS {
            let Some(coarse) = levels.last().unwrap().coarsen(bounds) else {
                break;
            };
            levels.push(coarse);
        }
        let apply = |input: &[f64], out: &mut [f64]| levels[0].apply(input, out);

        // Non-zero Dirichlet face values enter the right-hand side as the
        // same `2 w g` term that the ghost face contributes to the diagonal.
        let mut boundary_rhs = vec![0.0; count];
        if has_dirichlet {
            let (inv_dx2, inv_dy2, inv_dz2) = (1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz));
            for (i, j, k) in grid.iter_cells() {
                let idx = index(i, j, k);
                let mut add = |axis: usize, high: bool, weight: f64| {
                    if let Some(value) = dirichlet_value(bounds, axis, high) {
                        boundary_rhs[idx] += 2.0 * value * weight;
                    }
                };
                if i == 0 {
                    add(0, false, inv_dx2);
                }
                if i + 1 == nx {
                    add(0, true, inv_dx2);
                }
                if j == 0 {
                    add(1, false, inv_dy2);
                }
                if j + 1 == ny {
                    add(1, true, inv_dy2);
                }
                if k == 0 {
                    add(2, false, inv_dz2);
                }
                if k + 1 == nz {
                    add(2, true, inv_dz2);
                }
            }
        }

        let mut fluid_count = 0usize;
        let mut sum = KahanSum::new();
        for (i, j, k) in grid.iter_cells() {
            if is_fluid(i, j, k) {
                sum.add(rhs.value(i as isize, j as isize, k as isize));
                fluid_count += 1;
            }
        }
        let mean = if fluid_count == 0 {
            0.0
        } else {
            sum.value() / fluid_count as f64
        };
        let mut b = vec![0.0; count];
        for (i, j, k) in grid.iter_cells() {
            if is_fluid(i, j, k) {
                let idx = index(i, j, k);
                let gauge_shift = if has_dirichlet { 0.0 } else { mean };
                b[idx] =
                    rhs.value(i as isize, j as isize, k as isize) - gauge_shift + boundary_rhs[idx];
            }
        }

        let mut x = vec![0.0; count];
        if let Some(guess) = initial.filter(|guess| guess.len() == count) {
            let mut total = 0.0;
            for (i, j, k) in grid.iter_cells() {
                if is_fluid(i, j, k) {
                    total += guess[index(i, j, k)];
                }
            }
            let guess_mean = if fluid_count == 0 {
                0.0
            } else {
                total / fluid_count as f64
            };
            let guess_shift = if has_dirichlet { 0.0 } else { guess_mean };
            for (i, j, k) in grid.iter_cells() {
                if is_fluid(i, j, k) {
                    let idx = index(i, j, k);
                    x[idx] = guess[idx] - guess_shift;
                }
            }
        }

        // Symmetric multigrid V-cycle preconditioner: two Gauss-Seidel sweeps
        // on each level, trilinear restriction and prolongation, and a
        // fixed-sweep coarse solve.
        let precondition = |r: &[f64], out: &mut [f64]| {
            out.fill(0.0);
            v_cycle(&levels, 0, r, out);
        };

        let mut ap = vec![0.0; count];
        apply(&x, &mut ap);
        let mut r: Vec<f64> = b.iter().zip(&ap).map(|(b, ap)| b - ap).collect();
        let b_norm = norm(&b).max(f64::MIN_POSITIVE);
        let mut residual = norm(&r) / b_norm;
        // A rapid change in body motion or forcing can make the previous
        // pressure a worse guess than zero. Avoid subtracting a much larger
        // potential to recover a tiny correction in a singular system.
        if residual > 1.0 {
            x.fill(0.);
            r.copy_from_slice(&b);
            residual = norm(&r) / b_norm;
        }
        let mut z = vec![0.0; count];
        precondition(&r, &mut z);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);

        let mut iterations = 0;

        let mut since_restart = 0usize;
        while residual.is_finite() && residual > tolerance && iterations < max_iterations {
            if !rz.is_finite() || rz == 0.0 {
                break;
            }
            apply(&p, &mut ap);
            let curvature = dot(&p, &ap);
            // Loss of conjugacy shows up as a non-positive curvature; rebuild
            // the exact residual from `b - A x` instead of trusting the
            // recursively updated one.
            if !curvature.is_finite() || curvature <= 0.0 || since_restart >= RESTART_INTERVAL {
                let non_positive = !curvature.is_finite() || curvature <= 0.0;
                if non_positive && since_restart == 0 {
                    break;
                }
                apply(&x, &mut ap);
                for idx in 0..count {
                    r[idx] = b[idx] - ap[idx];
                }
                precondition(&r, &mut z);
                p.copy_from_slice(&z);
                rz = dot(&r, &z);
                residual = norm(&r) / b_norm;
                since_restart = 0;
                iterations += 1;
                if !curvature.is_finite() || !rz.is_finite() || rz == 0.0 {
                    break;
                }
                continue;
            }
            let alpha = rz / curvature;
            for idx in 0..count {
                x[idx] += alpha * p[idx];
                r[idx] -= alpha * ap[idx];
            }
            iterations += 1;
            since_restart += 1;
            residual = norm(&r) / b_norm;
            if !residual.is_finite() {
                break;
            }
            if residual <= tolerance {
                // The recursively updated residual can drift below the true
                // one; confirm with `b - A x` before accepting the projection.
                apply(&x, &mut ap);
                residual = exact_residual(&b, &ap) / b_norm;
                if !residual.is_finite() || residual <= tolerance {
                    break;
                }
                for idx in 0..count {
                    r[idx] = b[idx] - ap[idx];
                }
                precondition(&r, &mut z);
                p.copy_from_slice(&z);
                rz = dot(&r, &z);
                since_restart = 0;
                continue;
            }
            precondition(&r, &mut z);
            let rz_next = dot(&r, &z);
            if !rz_next.is_finite() || rz_next == 0.0 {
                break;
            }
            let beta = rz_next / rz;
            for idx in 0..count {
                p[idx] = z[idx] + beta * p[idx];
            }
            rz = rz_next;
        }

        let mut gauge = 0.0;
        if !has_dirichlet {
            for (i, j, k) in grid.iter_cells() {
                if is_fluid(i, j, k) {
                    gauge += x[index(i, j, k)];
                }
            }
            gauge = if fluid_count == 0 {
                0.0
            } else {
                gauge / fluid_count as f64
            };
        }
        let mut pressure = Scalar3D::cell(grid);
        pressure.set_bounds(bounds);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if is_fluid(i, j, k) {
                        pressure.set_value(i, j, k, x[index(i, j, k)] - gauge);
                    }
                }
            }
        }

        PoissonSolution3D {
            pressure,
            iterations,
            residual,
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        let mut sum = KahanSum::new();
        for (x, y) in a.iter().zip(b) {
            sum.add(x * y);
        }
        sum.value()
    }

    fn norm(a: &[f64]) -> f64 {
        dot(a, a).max(0.0).sqrt()
    }

    fn exact_residual(b: &[f64], ax: &[f64]) -> f64 {
        let mut sum = KahanSum::new();
        for (b, ax) in b.iter().zip(ax) {
            let difference = b - ax;
            sum.add(difference * difference);
        }
        sum.value().max(0.0).sqrt()
    }
}

#[cfg(test)]
mod review_fix_tests {
    use super::*;
    use crate::grid::Bc;
    use crate::grid3d::{Bounds3D, Grid3D, Region3D};

    #[test]
    fn lumped_angular_impulse_scales_with_density() {
        let grid = Grid3D::cube(0.1, 8).unwrap();
        let rho = 998.0;
        let config = FlowConfig3D::new(0.5 / rho)
            .with_density(rho)
            .with_brinkman(Brinkman3D::new(1.0e-3))
            .with_bounds(FlowBounds3D::no_slip())
            .with_pressure_tolerance(1.0e-10);
        let body = RigidBody3D::new(
            [0.05; 3],
            [0.2, -0.1, 0.05],
            0.02,
            2500.0,
            rho,
            [0.0, -9.81, 0.0],
        )
        .unwrap();
        let mut coupled = Flow3DBody::new(grid, config, body).unwrap();
        let mut angular = [0.0; 3];
        angular[2] = 5.0;
        coupled.flow_mut().set_body_angular_velocity(angular);
        coupled
            .flow_mut()
            .set_velocity_fn(|x, y, _| [-(y - 0.05) * 2.0, (x - 0.05) * 2.0, 0.0]);
        let step = coupled
            .step(&CflControl3D::default(), 1.0e-3, None)
            .unwrap();
        assert!(
            step.angular_scale > 1.0e-10,
            "expected non-trivial angular scale, got {}",
            step.angular_scale
        );
        assert!(
            step.angular_residual_relative() < 1.0e-9,
            "angular residual {} (scale {})",
            step.angular_residual_relative(),
            step.angular_scale
        );
    }

    #[test]
    fn isolated_fluid_cell_poisson3d_does_not_produce_nan() {
        let grid = Grid3D::cube(1.0, 3).unwrap();
        let body = Region3D::from_fn(&grid, |[x, y, z]| {
            let i = (x / grid.dx()).floor() as usize;
            let j = (y / grid.dy()).floor() as usize;
            let k = (z / grid.dz()).floor() as usize;
            !((i == 0 && j == 0 && k == 0) || (i == 2 && j == 2 && k == 2))
        });
        let mut rhs = Scalar3D::cell(grid);
        rhs.set_bounds(Bounds3D::neumann());
        rhs.set_value(0, 0, 0, 1.0);
        rhs.set_value(2, 2, 2, -1.0);
        let sol = pressure3d::solve_with_initial(
            &rhs,
            None,
            1.0e-10,
            50,
            Bounds3D::neumann(),
            Some(&body),
        );
        assert!(sol.residual.is_finite());
        assert!(sol.residual > 1.0e-10);
        assert!(sol.pressure.value(0, 0, 0).is_finite());
        assert!(sol.pressure.value(2, 2, 2).is_finite());
    }

    #[test]
    fn limited_momentum_advection_bounds_a_sharp_front() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 4, 32, 4).unwrap();
        let bounds = FlowBounds3D::periodic();
        let walls = momentum3d::WallMotion3D {
            bounds,
            lid_velocity: [0.0; 3],
            inflow_velocity: 0.0,
        };
        let mut u = Scalar3D::x_face(grid.clone());
        let mut v = Scalar3D::y_face(grid.clone());
        let w = Scalar3D::z_face(grid.clone());
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    v.set(i, j, k, [1.0]);
                }
            }
        }
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                let value = if (j as f64 + 0.5) < 16.0 { 1.0 } else { 0.0 };
                for i in 0..=grid.nx() {
                    u.set(i, j, k, [value]);
                }
            }
        }
        let dt = 0.25 * grid.dy();
        let step_and_extrema = |scheme: AdvectionScheme| -> (f64, f64) {
            let (adv, _, _) = momentum3d::advective_tendency(&u, &v, &w, &grid, walls, scheme);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..grid.nz() {
                for j in 0..grid.ny() {
                    for i in 0..grid.nx() {
                        let cell = 0.5
                            * (u.value(i as isize, j as isize, k as isize)
                                + u.value(i as isize + 1, j as isize, k as isize));
                        let next = cell + dt * adv.value(i as isize, j as isize, k as isize);
                        lo = lo.min(next);
                        hi = hi.max(next);
                    }
                }
            }
            (lo, hi)
        };
        let (lo, hi) = step_and_extrema(AdvectionScheme::LimitedSecondOrderUpwind);
        assert!(
            lo >= -1.0e-12 && hi <= 1.0 + 1.0e-12,
            "the limited sharp front left [0, 1]: [{lo}, {hi}]"
        );
        let (lo_unlimited, hi_unlimited) = step_and_extrema(AdvectionScheme::SecondOrderUpwind);
        assert!(
            lo_unlimited < -1.0e-9 || hi_unlimited > 1.0 + 1.0e-9,
            "the unlimited scheme must create a new extremum: [{lo_unlimited}, {hi_unlimited}]"
        );
    }

    #[test]
    fn inflow_on_y_and_z_and_tangential_mirror_match_contract() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        let bounds = FlowBounds3D {
            left: FlowBc3D::Inflow,
            right: FlowBc3D::Inflow,
            bottom: FlowBc3D::Inflow,
            top: FlowBc3D::Inflow,
            back: FlowBc3D::Inflow,
            front: FlowBc3D::Inflow,
        };
        let walls = momentum3d::WallMotion3D {
            bounds,
            lid_velocity: [1.0, 2.0, 3.0],
            inflow_velocity: 0.75,
        };
        let mut u = Scalar3D::x_face(grid.clone());
        let mut v = Scalar3D::y_face(grid.clone());
        let mut w = Scalar3D::z_face(grid.clone());
        u.set(1, 0, 1, [1.2]);
        u.set(1, 3, 1, [1.3]);
        u.set(1, 1, 0, [1.4]);
        u.set(1, 1, 3, [1.5]);
        v.set(1, 1, 0, [2.1]);
        v.set(1, 1, 3, [2.2]);
        assert_eq!(momentum3d::u_at(&u, &grid, walls, 1, -1, 1), -1.2);
        assert_eq!(momentum3d::u_at(&u, &grid, walls, 1, 4, 1), -1.3);
        assert_eq!(momentum3d::u_at(&u, &grid, walls, 1, 1, -1), -1.4);
        assert_eq!(momentum3d::u_at(&u, &grid, walls, 1, 1, 4), -1.5);
        assert_eq!(momentum3d::v_at(&v, &grid, walls, 1, -1, 1), 0.75);
        assert_eq!(momentum3d::v_at(&v, &grid, walls, 1, 5, 1), -0.75);
        assert_eq!(momentum3d::v_at(&v, &grid, walls, 1, 1, -1), -2.1);
        assert_eq!(momentum3d::v_at(&v, &grid, walls, 1, 1, 4), -2.2);
        assert_eq!(momentum3d::w_at(&w, &grid, walls, 1, 1, -1), 0.75);
        assert_eq!(momentum3d::w_at(&w, &grid, walls, 1, 1, 5), -0.75);
        w.set(0, 0, 0, [0.0]);
    }

    #[test]
    fn periodic_face_interp_and_cell_mean_wrap() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        let mut cell = Scalar3D::cell(grid.clone());
        cell.set_bounds(Bounds3D::periodic());
        cell.set_value(0, 1, 2, 10.0);
        cell.set_value(3, 1, 2, 2.0);
        cell.set_value(1, 0, 2, 8.0);
        cell.set_value(1, 3, 2, 4.0);
        cell.set_value(1, 2, 0, 6.0);
        cell.set_value(1, 2, 3, 14.0);

        let fx = momentum3d::face_interp_x(&cell, &grid);
        let fy = momentum3d::face_interp_y(&cell, &grid);
        let fz = momentum3d::face_interp_z(&cell, &grid);
        assert_eq!(fx.value(0, 1, 2), 6.0);
        assert_eq!(fx.value(4, 1, 2), 6.0);
        assert_eq!(fy.value(1, 0, 2), 6.0);
        assert_eq!(fy.value(1, 4, 2), 6.0);
        assert_eq!(fz.value(1, 2, 0), 10.0);
        assert_eq!(fz.value(1, 2, 4), 10.0);
        assert_eq!(momentum3d::cell_mean_x(&cell, &grid, 0, 1, 2), 6.0);
        assert_eq!(momentum3d::cell_mean_x(&cell, &grid, 4, 1, 2), 6.0);
        assert_eq!(momentum3d::cell_mean_y(&cell, &grid, 1, 0, 2), 6.0);
        assert_eq!(momentum3d::cell_mean_y(&cell, &grid, 1, 4, 2), 6.0);
        assert_eq!(momentum3d::cell_mean_z(&cell, &grid, 1, 2, 0), 10.0);
        assert_eq!(momentum3d::cell_mean_z(&cell, &grid, 1, 2, 4), 10.0);

        cell.set_bounds(Bounds3D {
            left: Bc::Neumann,
            right: Bc::Neumann,
            bottom: Bc::Periodic,
            top: Bc::Periodic,
            back: Bc::Periodic,
            front: Bc::Periodic,
        });
        assert_eq!(momentum3d::cell_mean_x(&cell, &grid, 0, 1, 2), 10.0);
        assert_eq!(momentum3d::cell_mean_x(&cell, &grid, 4, 1, 2), 2.0);
    }

    #[test]
    fn config_validation_and_relative_slip_and_angular_scale() {
        let grid = Grid3D::cube(1.0, 6).unwrap();
        assert!(matches!(
            IncompressibleFlow3D::new(
                grid.clone(),
                FlowConfig3D::new(0.1).with_pressure_tolerance(0.0)
            ),
            Err(FlowError3D::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow3D::new(
                grid.clone(),
                FlowConfig3D::new(0.1).with_brinkman(Brinkman3D::new(0.0))
            ),
            Err(FlowError3D::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow3D::new(
                grid.clone(),
                FlowConfig3D::new(0.1).with_bounds(FlowBounds3D {
                    left: FlowBc3D::Periodic,
                    right: FlowBc3D::NoSlip,
                    ..FlowBounds3D::no_slip()
                }),
            ),
            Err(FlowError3D::InvalidConfig(_))
        ));
        assert!(matches!(
            IncompressibleFlow3D::new(
                grid.clone(),
                FlowConfig3D::new(0.1).with_lid_velocity([f64::NAN, 0.0, 0.0])
            ),
            Err(FlowError3D::InvalidConfig(_))
        ));

        let body = Region3D::sphere(&grid, [0.5; 3], 0.2);
        let config = FlowConfig3D::new(0.01)
            .with_brinkman(Brinkman3D::moving(1.0e-4, [0.3, -0.2, 0.1]))
            .with_bounds(FlowBounds3D::periodic());
        let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
        flow.set_velocity_fn(|_, _, _| [0.3, -0.2, 0.1]);
        let step = flow
            .step(&CflControl3D::default(), 1.0e-3, None, Some(&body))
            .unwrap();
        assert!(step.slip_speed < 1.0e-12, "slip_speed {}", step.slip_speed);

        let body_step = Flow3DBodyStep {
            flow: step,
            body: BodyStep3D {
                force: [0.0; 3],
                torque: [0.0; 3],
                displacement: 0.0,
                travelled: 0.0,
                velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                centre: [0.5; 3],
                wall_impulse: [0.0; 3],
                lagged_impulse: [0.0; 3],
                lagged_angular_impulse: [0.0; 3],
            },
            region_changed: false,
            momentum_residual: [0.0; 3],
            momentum_scale: 1.0,
            angular_residual: [1.0e-12, 0.0, 0.0],
            angular_scale: 1.0e-11,
        };
        assert!((body_step.angular_residual_relative() - 0.1).abs() < 1.0e-12);
    }

    #[test]
    fn three_d_potential_response_matches_the_cpu_body_pressure_fields() {
        let grid = Grid3D::cube(1.0, 12).unwrap();
        let body = Region3D::sphere(&grid, [0.5, 0.45, 0.5], 0.18);
        let rho = 998.0;
        let config = FlowConfig3D::new(0.02 / rho)
            .with_density(rho)
            .with_brinkman(Brinkman3D::new(1.0e-3))
            .with_bounds(FlowBounds3D::no_slip())
            .with_pressure_tolerance(1.0e-10);
        let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
        flow.set_velocity_fn(|_, _, _| [0.2, 0.0, 0.0]);
        flow.set_body_pivot([0.48, 0.47, 0.5]);
        let step = flow
            .step(&CflControl3D::default(), 0.002, None, Some(&body))
            .unwrap();
        assert!(
            step.body_pressure_impulse
                .iter()
                .any(|value| value.abs() > 1.0e-8),
            "the fixture must produce a pressure impulse: {:?}",
            step.body_pressure_impulse
        );
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut potential = vec![0.0; nx * ny * nz];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    potential[grid.flat_index(i, j, k)] =
                        flow.pressure().value(i as isize, j as isize, k as isize) / rho;
                }
            }
        }
        let (impulse, torque) = flow
            .body_pressure_response_from_potential(&potential, &body, step.dt)
            .unwrap();
        for k in 0..3 {
            let scale = step.body_pressure_impulse[k].abs().max(1.0);
            assert!(
                (impulse[k] - step.body_pressure_impulse[k]).abs() <= 1.0e-12 * scale,
                "impulse[{k}] {impulse:?} vs {:?}",
                step.body_pressure_impulse
            );
            let torque_scale = step.body_pressure_torque[k].abs().max(1.0);
            assert!(
                (torque[k] - step.body_pressure_torque[k]).abs() <= 1.0e-12 * torque_scale,
                "torque[{k}] {torque:?} vs {:?}",
                step.body_pressure_torque
            );
        }
    }
}
