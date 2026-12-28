//! Two-way coupling of MPM soft bodies to an incompressible flow.
//!
//! Blueprint §5.4 couples a vessel wall to the blood flowing past it through a
//! `couple` on `∂(Vessel ∩ Tissue)`: the fluid exerts a traction on the wall and
//! the wall exerts the equal and opposite reaction on the fluid. This module is
//! that interface for the reverse arrangement — a body moving through the
//! fluid, where the wall is the moving phase and the lumen fluid the other —
//! with the particle state of [`crate::Mpm`] on one side and the staggered
//! [`flow3d::Flow3D`] on the other.
//!
//! # The exchange
//!
//! For a material point at `xₚ` with velocity `vₚ`, the fluid is sampled there
//! to get `uₚ`. At the low Reynolds numbers this coupling targets, the viscous
//! boundary layer around a body of effective radius `a` has a strain rate of
//! order `|uₚ - vₚ| / a`; the wall shear stress `μ |uₚ - vₚ| / a` acting over an
//! effective area `6π a²` gives the Stokes drag
//!
//! ```text
//! Fₚ = -6π μ a (vₚ - uₚ).
//! ```
//!
//! The body sees that force and the fluid receives `-Fₚ`, spread to the
//! staggered faces with the *transpose* of the interpolation used to sample
//! `uₚ`. Because both directions use the same weights, whose sum is one, the
//! impulse the body gains is exactly the impulse the fluid loses:
//!
//! ```text
//! Σₚ Δpₚ + Σ_faces Δp_face = 0   (to round-off)
//! ```
//!
//! That identity is checked every step and reported as a ledger rather than
//! assumed. In a periodic domain the pressure projection and viscous diffusion
//! have no net momentum flux, so the only boundary term is zero.
//!
//! Buoyancy is folded into the body side as the reduced gravity
//! `g_eff = g (1 - ρ_f / ρ_body)`, using the body's total mass over total rest
//! volume (uniform-density bodies), so the fluid does not need a Boussinesq
//! term and the ledger contains only the interface exchange.
//!
//! The drag integration is the exact solution of
//! `m dv/dt = -γ (v - u) + m g_eff` over the step:
//!
//! ```text
//! v ← v∞ + (v - v∞) exp(-dt/τ),    v∞ = u + τ g_eff,    τ = m/γ.
//! ```
//!
//! It is unconditionally stable, so the step is limited by the flow, not by a
//! stiff Stokes relaxation. For a sphere the terminal velocity is
//! `τ g_eff = 2 Δρ g a² / (9 μ)`, and [`DragModel::SchillerNaumann`] multiplies
//! the drag by `1 + 0.15 Re^0.687` when the Reynolds number is not small.
//!
//! ```no_run
//! use physis_discir::Grid3D;
//! use physis_mpm::coupling::{Coupling, CouplingConfig};
//! use physis_mpm::{NeoHookean, block};
//!
//! let geometry = Grid3D::cube(1.0, 32).unwrap();
//! let material = NeoHookean::from_youngs(1.0e6, 0.3, 2000.0).unwrap();
//! let particles = block([0.49, 0.49, 0.49], [0.51, 0.51, 0.51], 0.005, 2000.0).unwrap();
//! let config = CouplingConfig::new(1.0e-3, 1000.0, 1.0e-3, 1.0e-3);
//! let mut coupling = Coupling::new(geometry, material, particles, config).unwrap();
//! let run = coupling.run(100).unwrap();
//! println!("worst ledger residual {:.2e}", run.worst_ledger_relative);
//! ```

pub mod flow3d;

use std::fmt;

use physis_discir::Grid3D;

pub use flow3d::{Flow3D, Flow3DConfig, Flow3DError, Flow3DStep};

use crate::damage::{DamageReport, FractureBody, FractureConfig, FractureError, FractureParams};
use crate::grid::Walls;
use crate::mat3::norm;
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::plastic_damage::{
    PlasticDamage, PlasticDamageBody, PlasticDamageConfig, PlasticDamageReport,
};
use crate::plasticity::{J2Plasticity, PlasticBody, PlasticConfig, PlasticReport, PlasticityError};
use crate::solver::{Mpm, MpmConfig, StepError, StepReport};
use crate::sum::Kahan;
use crate::transfer::TransferScheme;

/// The drag closure used to exchange momentum with the fluid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DragModel {
    /// Stokes drag `6π μ a`, the `Re → 0` limit.
    #[default]
    Stokes,
    /// Stokes drag corrected by the Schiller–Naumann factor
    /// `1 + 0.15 Re^0.687` for a sphere.
    SchillerNaumann,
}

/// Physical and numerical settings for a [`Coupling`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingConfig {
    /// Time step (s).
    pub dt: f64,
    /// The fluid's density, viscosity and solver tolerances.
    pub fluid: Flow3DConfig,
    /// Gravity vector (m/s²).
    pub gravity: [f64; 3],
    /// Effective radius of the body as a sphere (m): the length scale of the
    /// Stokes drag and of the Reynolds number.
    pub effective_radius: f64,
    /// Drag closure.
    pub drag: DragModel,
}

impl CouplingConfig {
    /// A configuration with the given step, fluid density and dynamic viscosity,
    /// and effective body radius.
    pub fn new(dt: f64, fluid_density: f64, dynamic_viscosity: f64, effective_radius: f64) -> Self {
        Self {
            dt,
            fluid: Flow3DConfig {
                density: fluid_density,
                dynamic_viscosity,
                ..Flow3DConfig::new(dynamic_viscosity)
            },
            gravity: [0.0, 0.0, 0.0],
            effective_radius,
            drag: DragModel::Stokes,
        }
    }

    /// Sets gravity.
    pub fn with_gravity(mut self, gravity: [f64; 3]) -> Self {
        self.gravity = gravity;
        self
    }

    /// Selects the drag closure.
    pub fn with_drag(mut self, drag: DragModel) -> Self {
        self.drag = drag;
        self
    }
}

/// Why a coupling step could not be carried out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CouplingError {
    /// The time step was not positive and finite.
    InvalidStep,
    /// The effective radius was not positive and finite.
    InvalidRadius,
    /// The body had zero or non-finite density.
    InvalidBodyDensity,
    /// The Stokes coefficient `6π μ a` was not positive and finite.
    InvalidDrag,
    /// The MPM update failed.
    Mpm(StepError),
    /// The plastic update failed.
    Plastic(PlasticityError),
    /// The damage update failed.
    Damage(FractureError),
    /// The flow update failed.
    Flow(Flow3DError),
}

impl fmt::Display for CouplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CouplingError::InvalidStep => write!(f, "time step must be positive and finite"),
            CouplingError::InvalidRadius => {
                write!(f, "effective radius must be positive and finite")
            }
            CouplingError::InvalidBodyDensity => {
                write!(f, "body density must be positive and finite")
            }
            CouplingError::InvalidDrag => {
                write!(f, "the drag coefficient 6π μ a must be positive and finite")
            }
            CouplingError::Mpm(error) => write!(f, "MPM update failed: {error}"),
            CouplingError::Plastic(error) => write!(f, "MPM plastic update failed: {error}"),
            CouplingError::Damage(error) => write!(f, "MPM damage update failed: {error}"),
            CouplingError::Flow(error) => write!(f, "flow update failed: {error}"),
        }
    }
}

impl std::error::Error for CouplingError {}

impl From<StepError> for CouplingError {
    fn from(error: StepError) -> Self {
        CouplingError::Mpm(error)
    }
}

impl From<PlasticityError> for CouplingError {
    fn from(error: PlasticityError) -> Self {
        CouplingError::Plastic(error)
    }
}

impl From<FractureError> for CouplingError {
    fn from(error: FractureError) -> Self {
        CouplingError::Damage(error)
    }
}

impl From<Flow3DError> for CouplingError {
    fn from(error: Flow3DError) -> Self {
        CouplingError::Flow(error)
    }
}

/// One step's interface audit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingStep<R> {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Body momentum after the step (kg·m/s).
    pub body_momentum: [f64; 3],
    /// Momentum the body gained from the fluid over this step.
    pub body_coupling_gain: [f64; 3],
    /// Fluid momentum after the step (kg·m/s).
    pub fluid_momentum: [f64; 3],
    /// Fluid momentum change over the step.
    pub fluid_gain: [f64; 3],
    /// Momentum carried through the boundary (zero in a periodic domain).
    pub boundary_flux: [f64; 3],
    /// `fluid_gain + body_coupling_gain - boundary_flux`.
    pub ledger_residual: [f64; 3],
    /// Largest component of the residual relative to the exchanged impulse.
    pub ledger_relative: f64,
    /// Largest `|div v|` after the projection.
    pub max_divergence: f64,
    /// Pressure-solve iterations.
    pub pressure_iterations: usize,
    /// Largest particle speed after the step.
    pub max_particle_speed: f64,
    /// Largest boundary-layer strain rate `|v - u| / a` used by the drag
    /// closure.
    pub max_strain_rate: f64,
    /// The body step report (the elastic [`StepReport`], [`PlasticReport`] or
    /// [`DamageReport`], according to the body).
    pub body: R,
}

/// Summary of [`Coupling::run`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingRun<R> {
    /// Steps taken.
    pub steps: usize,
    /// Simulated time (s).
    pub time: f64,
    /// Last step's audit.
    pub last: CouplingStep<R>,
    /// Worst per-step relative ledger residual over the run.
    pub worst_ledger_relative: f64,
    /// Largest post-projection divergence over the run.
    pub worst_divergence: f64,
}

mod sealed {
    pub trait Sealed {}
}

impl sealed::Sealed for Mpm {}
impl sealed::Sealed for PlasticBody {}
impl sealed::Sealed for FractureBody {}
impl sealed::Sealed for PlasticDamageBody {}

/// The body-side surface the exchange needs, shared by the elastic, plastic,
/// damaging and plastic-damage MPM solvers.
///
/// This trait is sealed: it is implemented by [`Mpm`], [`PlasticBody`],
/// [`FractureBody`] and [`PlasticDamageBody`] only.
pub trait CoupledBody: sealed::Sealed + Clone + fmt::Debug + PartialEq {
    /// The per-step report type of the body.
    type Report: Clone + Copy + fmt::Debug + PartialEq;

    /// The body's material points.
    fn body_particles(&self) -> &[Particle];
    /// Mutable access to the body's material points.
    fn body_particles_mut(&mut self) -> &mut [Particle];
    /// Aligns the particle velocities with the staggered grid.
    fn prime(&mut self) -> Result<(), CouplingError>;
    /// Advances the body by one step.
    fn step(&mut self) -> Result<Self::Report, CouplingError>;
    /// The body's kinetic, elastic and gravitational energy (J).
    fn total_energy(&self) -> f64;
}

impl CoupledBody for Mpm {
    type Report = StepReport;

    fn body_particles(&self) -> &[Particle] {
        self.particles()
    }

    fn body_particles_mut(&mut self) -> &mut [Particle] {
        self.particles_mut()
    }

    fn prime(&mut self) -> Result<(), CouplingError> {
        Mpm::prime(self).map_err(CouplingError::Mpm)
    }

    fn step(&mut self) -> Result<Self::Report, CouplingError> {
        Mpm::step(self).map_err(CouplingError::Mpm)
    }

    fn total_energy(&self) -> f64 {
        self.energies()[3]
    }
}

impl CoupledBody for PlasticBody {
    type Report = PlasticReport;

    fn body_particles(&self) -> &[Particle] {
        self.particles()
    }

    fn body_particles_mut(&mut self) -> &mut [Particle] {
        self.particles_mut()
    }

    fn prime(&mut self) -> Result<(), CouplingError> {
        PlasticBody::prime(self).map_err(CouplingError::Plastic)
    }

    fn step(&mut self) -> Result<Self::Report, CouplingError> {
        PlasticBody::step(self).map_err(CouplingError::Plastic)
    }

    fn total_energy(&self) -> f64 {
        let [kinetic, elastic, gravitational, _] = self.energies();
        kinetic + elastic + gravitational
    }
}

impl CoupledBody for FractureBody {
    type Report = DamageReport;

    fn body_particles(&self) -> &[Particle] {
        self.particles()
    }

    fn body_particles_mut(&mut self) -> &mut [Particle] {
        self.particles_mut()
    }

    fn prime(&mut self) -> Result<(), CouplingError> {
        FractureBody::prime(self).map_err(CouplingError::Damage)
    }

    fn step(&mut self) -> Result<Self::Report, CouplingError> {
        FractureBody::step(self).map_err(CouplingError::Damage)
    }

    fn total_energy(&self) -> f64 {
        let [kinetic, elastic, gravitational, _] = self.energies();
        kinetic + elastic + gravitational
    }
}

impl CoupledBody for PlasticDamageBody {
    type Report = PlasticDamageReport;

    fn body_particles(&self) -> &[Particle] {
        self.particles()
    }

    fn body_particles_mut(&mut self) -> &mut [Particle] {
        self.particles_mut()
    }

    fn prime(&mut self) -> Result<(), CouplingError> {
        PlasticDamageBody::prime(self).map_err(CouplingError::Plastic)
    }

    fn step(&mut self) -> Result<Self::Report, CouplingError> {
        PlasticDamageBody::step(self).map_err(CouplingError::Plastic)
    }

    fn total_energy(&self) -> f64 {
        let [kinetic, elastic, gravitational, _] = self.energies();
        kinetic + elastic + gravitational
    }
}

/// Validates the coupling settings and derives the buoyancy-reduced gravity,
/// the Stokes coefficient and the common relaxation time.
fn coupling_setup(
    particles: &[Particle],
    config: &CouplingConfig,
) -> Result<([f64; 3], f64, f64), CouplingError> {
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(CouplingError::InvalidStep);
    }
    if !config.effective_radius.is_finite() || config.effective_radius <= 0.0 {
        return Err(CouplingError::InvalidRadius);
    }
    let mass: f64 = particles.iter().map(|particle| particle.mass).sum();
    let volume: f64 = particles.iter().map(|particle| particle.rest_volume).sum();
    let density = mass / volume;
    if !density.is_finite() || density <= 0.0 {
        return Err(CouplingError::InvalidBodyDensity);
    }
    let mut effective_gravity = [0.0; 3];
    for (axis, gravity) in effective_gravity.iter_mut().enumerate() {
        *gravity = config.gravity[axis] * (1.0 - config.fluid.density / density);
    }
    let drag_coefficient =
        6.0 * std::f64::consts::PI * config.fluid.dynamic_viscosity * config.effective_radius;
    if !drag_coefficient.is_finite() || drag_coefficient <= 0.0 {
        return Err(CouplingError::InvalidDrag);
    }
    let relaxation_time = mass / drag_coefficient;
    Ok((effective_gravity, drag_coefficient, relaxation_time))
}

/// An MPM body exchanging momentum with a periodic incompressible flow.
///
/// The default body is the elastic [`Mpm`] solver. [`Coupling::plastic`] and
/// [`Coupling::damage`] pair the J2 plastic and scalar damage solvers with the
/// same flow exchange.
#[derive(Clone, Debug, PartialEq)]
pub struct Coupling<B = Mpm> {
    body: B,
    flow: Flow3D,
    config: CouplingConfig,
    effective_gravity: [f64; 3],
    /// Total Stokes coefficient `6π μ a` (kg/s).
    drag_coefficient: f64,
    /// Relaxation time `τ = m_body / 6π μ a` (s), equal for every particle.
    relaxation_time: f64,
    time: f64,
    steps: usize,
    worst_ledger_relative: f64,
    worst_divergence: f64,
}

impl Coupling<Mpm> {
    /// Assembles a body on `geometry` and a flow on the same lattice.
    ///
    /// The MPM solve is built with zero gravity: the coupling supplies reduced
    /// gravity itself so buoyancy enters exactly once. The body density is the
    /// total mass divided by the total rest volume, so buoyancy assumes a
    /// uniform-density body.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step or radius, a body with non-positive density, and
    /// a fluid configuration the flow solver refuses.
    pub fn new(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        config: CouplingConfig,
    ) -> Result<Self, CouplingError> {
        let (effective_gravity, drag_coefficient, relaxation_time) =
            coupling_setup(&particles, &config)?;
        let mut mpm_config = MpmConfig::new(config.dt);
        mpm_config.scheme = TransferScheme::Apic;
        mpm_config.walls = Walls::open();
        let mpm = Mpm::new(geometry.clone(), material, particles, mpm_config);
        let flow = Flow3D::new(geometry, config.fluid)?;
        Ok(Self::assemble(
            mpm,
            flow,
            config,
            effective_gravity,
            drag_coefficient,
            relaxation_time,
        ))
    }

    /// The body.
    pub fn mpm(&self) -> &Mpm {
        &self.body
    }

    /// Mutable body access, for initial conditions.
    pub fn mpm_mut(&mut self) -> &mut Mpm {
        &mut self.body
    }

    /// Runs `steps` steps and returns the run summary.
    ///
    /// # Errors
    ///
    /// Propagates the first step failure.
    pub fn run(&mut self, steps: usize) -> Result<CouplingRun<StepReport>, CouplingError> {
        let preview = self.body.run(0)?;
        let mut last = CouplingStep {
            step: self.steps,
            time: self.time,
            body_momentum: self.momentum(),
            body_coupling_gain: [0.0; 3],
            fluid_momentum: self.flow.momentum(),
            fluid_gain: [0.0; 3],
            boundary_flux: [0.0; 3],
            ledger_residual: [0.0; 3],
            ledger_relative: 0.0,
            max_divergence: self.flow.max_divergence(),
            pressure_iterations: 0,
            max_particle_speed: 0.0,
            max_strain_rate: 0.0,
            body: preview,
        };
        for _ in 0..steps {
            last = self.step()?;
        }
        Ok(CouplingRun {
            steps: self.steps,
            time: self.time,
            last,
            worst_ledger_relative: self.worst_ledger_relative,
            worst_divergence: self.worst_divergence,
        })
    }
}

impl Coupling<PlasticBody> {
    /// Assembles a J2 plastic body on `geometry` and a flow on the same lattice.
    ///
    /// The plastic solver is built with zero gravity, APIC transfer and open
    /// walls: the coupling supplies the reduced gravity itself so buoyancy
    /// enters exactly once, as for the elastic body.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step or radius, a body with non-positive density, and
    /// a fluid configuration the flow solver refuses.
    pub fn plastic(
        geometry: Grid3D,
        material: J2Plasticity,
        particles: Vec<Particle>,
        mut plastic: PlasticConfig,
        config: CouplingConfig,
    ) -> Result<Self, CouplingError> {
        let (effective_gravity, drag_coefficient, relaxation_time) =
            coupling_setup(&particles, &config)?;
        plastic.dt = config.dt;
        plastic.gravity = [0.0; 3];
        plastic.scheme = TransferScheme::Apic;
        plastic.walls = Walls::open();
        let body = PlasticBody::new(geometry.clone(), material, particles, plastic);
        let flow = Flow3D::new(geometry, config.fluid)?;
        Ok(Self::assemble(
            body,
            flow,
            config,
            effective_gravity,
            drag_coefficient,
            relaxation_time,
        ))
    }

    /// The plastic body.
    pub fn plastic_body(&self) -> &PlasticBody {
        &self.body
    }
}

impl Coupling<FractureBody> {
    /// Assembles a scalar-damage body on `geometry` and a flow on the same
    /// lattice.
    ///
    /// The damaging solver is built with zero gravity, APIC transfer and open
    /// walls: the coupling supplies the reduced gravity itself so buoyancy
    /// enters exactly once, as for the elastic body.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step or radius, a body with non-positive density, and
    /// a fluid configuration the flow solver refuses.
    pub fn damage(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        params: FractureParams,
        mut fracture: FractureConfig,
        config: CouplingConfig,
    ) -> Result<Self, CouplingError> {
        let (effective_gravity, drag_coefficient, relaxation_time) =
            coupling_setup(&particles, &config)?;
        fracture.dt = config.dt;
        fracture.gravity = [0.0; 3];
        fracture.scheme = TransferScheme::Apic;
        fracture.walls = Walls::open();
        let body = FractureBody::new(geometry.clone(), material, particles, params, fracture);
        let flow = Flow3D::new(geometry, config.fluid)?;
        Ok(Self::assemble(
            body,
            flow,
            config,
            effective_gravity,
            drag_coefficient,
            relaxation_time,
        ))
    }

    /// The damaging body.
    pub fn damage_body(&self) -> &FractureBody {
        &self.body
    }
}

impl Coupling<PlasticDamageBody> {
    /// Assembles a combined plastic-damage body on `geometry` and a flow on the
    /// same lattice.
    ///
    /// The body runs with zero gravity, APIC transfer and open walls: the
    /// coupling supplies the reduced gravity itself so buoyancy enters exactly
    /// once, as for the other bodies.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step or radius, a body with non-positive density, and
    /// a fluid configuration the flow solver refuses.
    pub fn plastic_damage(
        geometry: Grid3D,
        material: PlasticDamage,
        particles: Vec<Particle>,
        mut config: PlasticDamageConfig,
        coupling: CouplingConfig,
    ) -> Result<Self, CouplingError> {
        let (effective_gravity, drag_coefficient, relaxation_time) =
            coupling_setup(&particles, &coupling)?;
        config.dt = coupling.dt;
        config.gravity = [0.0; 3];
        config.scheme = TransferScheme::Apic;
        config.walls = Walls::open();
        let body = PlasticDamageBody::new(geometry.clone(), material, particles, config);
        let flow = Flow3D::new(geometry, coupling.fluid)?;
        Ok(Self::assemble(
            body,
            flow,
            coupling,
            effective_gravity,
            drag_coefficient,
            relaxation_time,
        ))
    }

    /// The combined plastic-damage body.
    pub fn plastic_damage_body(&self) -> &PlasticDamageBody {
        &self.body
    }
}

impl<B: CoupledBody> Coupling<B> {
    fn assemble(
        body: B,
        flow: Flow3D,
        config: CouplingConfig,
        effective_gravity: [f64; 3],
        drag_coefficient: f64,
        relaxation_time: f64,
    ) -> Self {
        Self {
            body,
            flow,
            config,
            effective_gravity,
            drag_coefficient,
            relaxation_time,
            time: 0.0,
            steps: 0,
            worst_ledger_relative: 0.0,
            worst_divergence: 0.0,
        }
    }

    /// The body.
    pub fn body(&self) -> &B {
        &self.body
    }

    /// Mutable body access, for initial conditions.
    pub fn body_mut(&mut self) -> &mut B {
        &mut self.body
    }

    /// The body's material points.
    pub fn particles(&self) -> &[Particle] {
        self.body.body_particles()
    }

    /// The fluid.
    pub fn flow(&self) -> &Flow3D {
        &self.flow
    }

    /// The active configuration.
    pub fn config(&self) -> &CouplingConfig {
        &self.config
    }

    /// Simulated time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps taken.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Body mass (kg).
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(
            self.body
                .body_particles()
                .iter()
                .map(|particle| particle.mass),
        )
    }

    /// Body momentum (kg·m/s).
    pub fn momentum(&self) -> [f64; 3] {
        let mut momentum = [0.0; 3];
        for (axis, value) in momentum.iter_mut().enumerate() {
            *value = Kahan::sum_of(
                self.body
                    .body_particles()
                    .iter()
                    .map(|particle| particle.mass * particle.velocity[axis]),
            );
        }
        momentum
    }

    /// Centre of mass (m).
    pub fn centroid(&self) -> [f64; 3] {
        let mut centre = [0.0; 3];
        let mut mass = 0.0;
        for particle in self.body.body_particles() {
            mass += particle.mass;
            for (component, position) in centre.iter_mut().zip(particle.position) {
                *component += particle.mass * position;
            }
        }
        for component in &mut centre {
            *component /= mass;
        }
        centre
    }

    /// Gravity reduced by buoyancy, `g (1 - ρ_f / ρ_body)` (m/s²).
    pub fn effective_gravity(&self) -> [f64; 3] {
        self.effective_gravity
    }

    /// Total Stokes coefficient `6π μ a` (kg/s).
    pub fn drag_coefficient(&self) -> f64 {
        self.drag_coefficient
    }

    /// Relaxation time `τ = m / 6π μ a` (s).
    pub fn relaxation_time(&self) -> f64 {
        self.relaxation_time
    }

    /// Strain rate `|v - u| / a` the Stokes boundary layer carries at a
    /// relative speed; multiplied by `μ` and the area `6π a²`, it is the drag
    /// traction this coupling applies.
    pub fn boundary_layer_strain_rate(&self, relative_speed: f64) -> f64 {
        relative_speed / self.config.effective_radius
    }

    /// Worst per-step relative ledger residual so far.
    pub fn worst_ledger_relative(&self) -> f64 {
        self.worst_ledger_relative
    }

    /// Kinetic, stored elastic and gravitational energy of the body (J).
    ///
    /// The body runs with zero gravity, so the reduced gravity the coupling
    /// applies does not appear here; this is the energy the elastic, plastic
    /// or damaging solver reports.
    pub fn total_energy(&self) -> f64 {
        self.body.total_energy()
    }

    /// Advances the pair by one step.
    ///
    /// # Errors
    ///
    /// Propagates a body or flow failure.
    pub fn step(&mut self) -> Result<CouplingStep<B::Report>, CouplingError> {
        self.body.prime()?;
        let dt = self.config.dt;
        let gravity = self.effective_gravity;
        let tau = self.relaxation_time;
        let density = self.config.fluid.density;
        let viscosity = self.config.fluid.dynamic_viscosity;
        let radius = self.config.effective_radius;
        let total_mass = self.mass();

        let mut body_gain = [0.0; 3];
        let mut max_strain_rate: f64 = 0.0;
        let mut reactions = Vec::with_capacity(self.body.body_particles().len());
        for particle in self.body.body_particles_mut() {
            let fluid = self.flow.velocity_at(particle.position);
            let relative = [
                particle.velocity[0] - fluid[0],
                particle.velocity[1] - fluid[1],
                particle.velocity[2] - fluid[2],
            ];
            max_strain_rate = max_strain_rate.max(norm(relative) / radius);
            let factor = match self.config.drag {
                DragModel::Stokes => 1.0,
                DragModel::SchillerNaumann => {
                    let reynolds =
                        (density * norm(relative) * 2.0 * radius / viscosity).clamp(0.0, 1.0e6);
                    1.0 + 0.15 * reynolds.powf(0.687)
                }
            };
            // Exact solution of m dv/dt = -γ (v - u) + m g over the step: the
            // velocity relaxes toward `u + τ g` (with τ = m/γ) instead of
            // being kicked by gravity and then damped, which would make the
            // reported velocity depend on dt/τ.
            let tau_eff = tau / factor;
            let decay = (-dt / tau_eff).exp();
            let mut impulse = [0.0; 3];
            let mut velocity = particle.velocity;
            for (component, value) in velocity.iter_mut().enumerate() {
                let equilibrium = fluid[component] + tau_eff * gravity[component];
                let target = equilibrium + (*value - equilibrium) * decay;
                // The momentum transfer through the interface excludes the
                // gravity impulse, which is external to the pair.
                impulse[component] = particle.mass * (target - *value - dt * gravity[component]);
                *value = target;
                body_gain[component] += impulse[component];
            }
            particle.velocity = velocity;
            reactions.push((particle.position, [-impulse[0], -impulse[1], -impulse[2]]));
        }
        debug_assert!((total_mass - self.mass()).abs() <= f64::EPSILON * total_mass.max(1.0));

        let body_report = self.body.step()?;

        let fluid_before = self.flow.momentum();
        for (position, impulse) in &reactions {
            self.flow.add_impulse(*position, *impulse);
        }
        let flow_step = self.flow.advance(dt)?;
        let fluid_after = flow_step.momentum;
        let mut fluid_gain = [0.0; 3];
        for (component, value) in fluid_gain.iter_mut().enumerate() {
            *value = fluid_after[component] - fluid_before[component];
        }

        let boundary_flux = [0.0; 3];
        let mut residual = [0.0; 3];
        let mut scale: f64 = 0.0;
        for (component, value) in residual.iter_mut().enumerate() {
            *value = fluid_gain[component] + body_gain[component] - boundary_flux[component];
            scale = scale
                .max(body_gain[component].abs())
                .max(fluid_gain[component].abs());
        }
        let ledger_relative = if scale > 0.0 {
            norm(residual) / scale
        } else {
            0.0
        };

        self.time += dt;
        self.steps += 1;
        self.worst_ledger_relative = self.worst_ledger_relative.max(ledger_relative);
        self.worst_divergence = self.worst_divergence.max(flow_step.max_divergence);
        let max_particle_speed = self
            .body
            .body_particles()
            .iter()
            .map(|particle| norm(particle.velocity))
            .fold(0.0_f64, f64::max);
        Ok(CouplingStep {
            step: self.steps,
            time: self.time,
            body_momentum: self.momentum(),
            body_coupling_gain: body_gain,
            fluid_momentum: fluid_after,
            fluid_gain,
            boundary_flux,
            ledger_residual: residual,
            ledger_relative,
            max_divergence: flow_step.max_divergence,
            pressure_iterations: flow_step.pressure_iterations,
            max_particle_speed,
            max_strain_rate,
            body: body_report,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Coupling, CouplingConfig, DragModel};
    use crate::damage::{FractureConfig, FractureParams};
    use crate::material::NeoHookean;
    use crate::particle::block;
    use crate::plasticity::{J2Plasticity, PlasticConfig};
    use physis_discir::Grid3D;

    fn small_pair(density: f64) -> Coupling {
        let geometry = Grid3D::cube(1.0, 8).unwrap();
        let material = NeoHookean::from_youngs(1.0e6, 0.3, density).unwrap();
        let particles = block([0.48, 0.48, 0.48], [0.52, 0.52, 0.52], 0.01, density).unwrap();
        let config = CouplingConfig::new(1.0e-3, 1000.0, 0.5, 1.0e-3)
            .with_gravity([0.0, 0.0, -9.81])
            .with_drag(DragModel::Stokes);
        Coupling::new(geometry, material, particles, config).unwrap()
    }

    #[test]
    fn reduced_gravity_removes_exactly_the_buoyancy() {
        let coupling = small_pair(2000.0);
        assert!((coupling.effective_gravity()[2] + 4.905).abs() < 1.0e-12);
    }

    #[test]
    fn one_step_closes_the_momentum_ledger() {
        let mut coupling = small_pair(2000.0);
        let step = coupling.step().unwrap();
        assert!(step.ledger_relative < 1.0e-10, "{step:?}");
    }

    #[test]
    fn plastic_body_one_step_closes_the_momentum_ledger() {
        let density = 2000.0;
        let geometry = Grid3D::cube(1.0, 8).unwrap();
        let elastic = NeoHookean::from_youngs(1.0e6, 0.3, density).unwrap();
        let particles = block([0.48, 0.48, 0.48], [0.52, 0.52, 0.52], 0.01, density).unwrap();
        let material = J2Plasticity::new(elastic, 1000.0, 0.0).unwrap();
        let config = CouplingConfig::new(1.0e-3, 1000.0, 0.5, 1.0e-3)
            .with_gravity([0.0, 0.0, -9.81])
            .with_drag(DragModel::Stokes);
        let mut coupling = Coupling::plastic(
            geometry,
            material,
            particles,
            PlasticConfig::new(1.0e-3),
            config,
        )
        .unwrap();
        let step = coupling.step().unwrap();
        assert!(step.ledger_relative < 1.0e-10, "{step:?}");
        assert_eq!(step.body.step, 1);
        assert_eq!(coupling.plastic_body().report().step, 1);
        assert!((coupling.effective_gravity()[2] + 4.905).abs() < 1.0e-12);
    }

    #[test]
    fn damage_body_one_step_closes_the_momentum_ledger() {
        let density = 2000.0;
        let geometry = Grid3D::cube(1.0, 8).unwrap();
        let material = NeoHookean::from_youngs(1.0e6, 0.3, density).unwrap();
        let particles = block([0.48, 0.48, 0.48], [0.52, 0.52, 0.52], 0.01, density).unwrap();
        let params = FractureParams::new(200.0, 1.6, 0.01, 1.0e6).unwrap();
        let config = CouplingConfig::new(1.0e-3, 1000.0, 0.5, 1.0e-3)
            .with_gravity([0.0, 0.0, -9.81])
            .with_drag(DragModel::Stokes);
        let mut coupling = Coupling::damage(
            geometry,
            material,
            particles,
            params,
            FractureConfig::new(1.0e-3),
            config,
        )
        .unwrap();
        let step = coupling.step().unwrap();
        assert!(step.ledger_relative < 1.0e-10, "{step:?}");
        assert_eq!(step.body.step, 1);
        assert_eq!(coupling.damage_body().report().step, 1);
        assert!((coupling.effective_gravity()[2] + 4.905).abs() < 1.0e-12);
    }

    #[test]
    fn coupled_body_constructors_sync_dt_to_coupling_config() {
        let density = 2000.0;
        let geometry = Grid3D::cube(1.0, 8).unwrap();
        let elastic = NeoHookean::from_youngs(1.0e6, 0.3, density).unwrap();
        let particles = block([0.48, 0.48, 0.48], [0.52, 0.52, 0.52], 0.01, density).unwrap();
        let config = CouplingConfig::new(2.0e-3, 1000.0, 0.5, 1.0e-3)
            .with_gravity([0.0, 0.0, -9.81])
            .with_drag(DragModel::Stokes);

        let plastic = Coupling::plastic(
            geometry.clone(),
            J2Plasticity::new(elastic.clone(), 1.0e5, 0.0).unwrap(),
            particles.clone(),
            PlasticConfig::new(9.0e-3),
            config,
        )
        .unwrap();
        assert_eq!(plastic.plastic_body().dt(), 2.0e-3);

        let damage = Coupling::damage(
            geometry.clone(),
            elastic.clone(),
            particles.clone(),
            FractureParams::new(200.0, 1.6, 0.01, 1.0e6).unwrap(),
            FractureConfig::new(9.0e-3),
            config,
        )
        .unwrap();
        assert_eq!(damage.damage_body().config().dt, 2.0e-3);

        let pd_mat = crate::PlasticDamage::new(
            J2Plasticity::new(elastic, 1.0e5, 0.0).unwrap(),
            FractureParams::new(200.0, 1.6, 0.01, 1.0e6).unwrap(),
        );
        let pd = Coupling::plastic_damage(
            geometry,
            pd_mat,
            particles,
            crate::PlasticDamageConfig::new(9.0e-3),
            config,
        )
        .unwrap();
        assert_eq!(pd.plastic_damage_body().config().dt, 2.0e-3);
    }
}
