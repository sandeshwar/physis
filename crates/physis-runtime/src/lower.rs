//! Lowering from checked PhysIR declarations to the CPU finite-volume solver.
//!
//! The reference solver in `physis-discir` can integrate conjugate heat
//! conduction on a uniform two-dimensional grid. This module maps exactly the
//! declarations that model supports:
//!
//! - a `Volume2D` domain's `box` and `adaptive` range to a [`Grid2D`];
//! - `material` bindings to [`Material`] through [`physis_core::Quantity`];
//! - scalar and vector `field` initial values to the initial state;
//! - a `RigidBody`'s `Circle2D` to a [`Region`];
//! - the fluid and solid thermal laws to one piecewise
//!   advection–diffusion model;
//! - `solve … for <duration>` and `timestep: local_cfl(max_courant: …)` to
//!   the run horizon and [`CflControl`].
//!
//! A `Volume3D` domain with a `Sphere3D` body takes the 3D twin: a
//! `Grid3D`/`Region3D`, piecewise `HeatCapacity3D`, and `AdvectionDiffusion3D`
//! with `CflControl3D`. A declared momentum law lifts the 3D path to
//! [`IncompressibleFlow3D`] with Boussinesq buoyancy and Brinkman no-slip on
//! the sphere; a body that declares `gravity`, `vel` or `omega` translates and
//! rotates through the grid, while a body that declares none of them is held.
//! Without a momentum law the run stays conduction only.
//!
//! Everything the numerical core does not integrate — a stress-derived
//! declared interface traction, rigid-body motion when the body is held, and
//! the `refine`/`sleep`/`target` hints — is reported as an advisory note
//! instead of being silently replaced by a default. A constant couple
//! `traction` binding is integrated as a uniform surface force on the 2D body.
//! Declarations outside the supported subset fail with
//! `error: <declaration>: <what is not supported yet>`.
//!
//! [`IncompressibleFlow3D`]: physis_discir::flow3d::IncompressibleFlow3D

use std::fmt;

use crate::local_check::check_local;
use physis_core::{Quantity, parse_unit};
use physis_discir::flow::{Brinkman, Buoyancy};
use physis_discir::flow3d::{Brinkman3D, Buoyancy3D};
use physis_discir::{
    CflControl, CflControl3D, FaceVector2D, Grid2D, Grid3D, HeatCapacity, HeatCapacity3D,
    Location3D, Material, Region, Region3D, Scalar2D, Scalar3D,
};
use physis_mpm::damage::{FractureParams, Grips};
use physis_mpm::grid::{Wall, Walls};
use physis_mpm::plasticity::J2Plasticity;
use physis_mpm::{MpmConfig as MpmRunConfig, NeoHookean, Particle, ResampleConfig, block};
use physis_reaction::spatial3d::{Diffusivity as SpatialDiffusivity, SpatialGrid3};
use physis_reaction::{Formula, MassAction, MichaelisMenten, ReactionNetwork, ReactionSpec};
use physis_syntax::ast::{
    Argument, AssignOp, BinOp, Body, Couple, Domain, DomainSet, Expr, ExprKind, Field, Item, Law,
    Material as AstMaterial, Member, Population, Reaction, Solve, SolveClause, Species, Stmt,
    StringPart, UnaryOp,
};

use crate::constitutive::{ConstitutiveEvaluation, evaluate_material};

/// How many cells we want across the diameter of a body before accepting a
/// coarser grid from the adaptive range.
const BODY_CELLS_ACROSS: f64 = 8.0;

/// Body resolution the explicit coupled flow path uses. The thermal path is
/// cheap enough for `BODY_CELLS_ACROSS`; the momentum projection costs
/// `O(cells · CG iterations)` per step, so it starts from a coarser body.
const FLOW_BODY_CELLS_ACROSS: f64 = 4.0;

/// Body resolution the 3D conduction path uses.
///
/// A 3D grid costs `N³` cells, so the default resolves the body with four
/// cells across its diameter instead of the eight the 2D path uses. `--grid N`
/// still sets `N` cells per axis on all axes.
const BODY_CELLS_3D_ACROSS: f64 = 4.0;

/// Body resolution the 3D coupled flow path uses. The 3D projection costs
/// `O(cells · CG iterations)` per step, so the coupled path starts from the
/// same coarse body as the conduction path rather than refining further.
const FLOW_BODY_CELLS_3D_ACROSS: f64 = 4.0;

/// Largest 3D grid the default coupled solver selects without an explicit
/// `--grid`.
///
/// The host projection costs `O(cells · CG iterations)` per step: the 80³ grid
/// of `examples/hot_sphere_3d.phys` takes about half a minute for two steps in
/// a debug build, so a default grid above the budget stays on the
/// conduction-only path with a note. An explicit `--grid` overrides the
/// budget for a released body, and above the device threshold the
/// coupled run uses the device projection instead of the host solve.
const FLOW_3D_CELL_BUDGET: usize = 64_000;

/// Gravity in the buoyancy force when the source leaves `g` free and the body
/// declares no gravity either (see [`buoyancy_gravity`]).
/// Defined standard gravity: 9.80665 m/s^2 exact by definition.
const STANDARD_GRAVITY: [f64; 2] = [0.0, -9.80665];

/// Standard gravity for the 3D coupled path, pointing down the `y` axis.
const STANDARD_GRAVITY_3D: [f64; 3] = [0.0, -9.80665, 0.0];

/// Brinkman penalty time for the immersed no-slip body, in seconds.
const BRINKMAN_PENALTY_TIME: f64 = 1.0e-4;

/// Initial concentration of a reactant that has no declared tissue field.
///
/// Its concentration is held fixed. Reservoir exchange contributes to the
/// element balance using the same extent as the other species.
const UNTRACKED_REACTANT_CONCENTRATION: f64 = 1.0;

/// Avogadro's number, the conversion from moles to the integer molecule counts
/// the 3D spatial compartment solver keeps.
pub use physis_reaction::AVOGADRO;

/// A declaration that could not be lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowerError {
    /// Source location, when the lowerer can isolate a specific expression.
    pub span: Option<physis_syntax::Span>,
    /// Name of the declaration at fault.
    pub declaration: String,
    /// What about it is not supported or malformed.
    pub detail: String,
}

impl LowerError {
    fn new(declaration: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            span: None,
            declaration: declaration.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.declaration, self.detail)
    }
}

impl std::error::Error for LowerError {}

/// A compiled scalar equation system and its selected output.
#[derive(Debug)]
pub struct EquationConfig {
    pub program: physis_equations::Program,
    /// Field used for scalar exports. By default the first evolution equation.
    pub output: usize,
}

/// A solver configuration built from one checked module.
#[derive(Debug)]
pub enum Config {
    Equations(Box<EquationConfig>),
    /// Conjugate heat conduction on a fluid/solid grid.
    Thermal(Box<ThermalConfig>),
    /// Conduction-only heat transport on a 3D fluid/solid grid.
    Thermal3D(Box<Thermal3DConfig>),
    /// Coupled incompressible flow and thermal transport with a buoyant
    /// Boussinesq force and an immersed no-slip body.
    Flow(Box<FlowThermalConfig>),
    /// Coupled incompressible flow and thermal transport on a 3D grid.
    Flow3D(Box<FlowThermal3DConfig>),
    /// Incompressible momentum on an open channel with inflow/outflow bounds.
    Channel(Box<ChannelConfig>),
    /// Reaction–diffusion of one substrate with a Michaelis–Menten sink.
    Reaction(Box<ReactionConfig>),
    /// Reaction–diffusion of one substrate on the 3D spatial compartment lattice.
    ReactionSpatial3D(Box<ReactionSpatial3DConfig>),
    /// A soft body lowered to material points on a 3D MPM grid.
    Mpm(Box<MpmCase>),
    /// A well-mixed stochastic population lowered to a Gillespie birth–death
    /// process.
    Population(Box<PopulationConfig>),
}

impl Config {
    /// Notes about declarations the reference solver accepted but did not
    /// integrate.
    pub fn notes(&self) -> &[String] {
        match self {
            Self::Equations(_) => &[],
            Self::Thermal(config) => &config.notes,
            Self::Thermal3D(config) => &config.notes,
            Self::Flow(config) => &config.notes,
            Self::Flow3D(config) => &config.notes,
            Self::Channel(config) => &config.notes,
            Self::Reaction(config) => &config.notes,
            Self::ReactionSpatial3D(config) => &config.notes,
            Self::Mpm(config) => &config.notes,
            Self::Population(config) => &config.notes,
        }
    }
}

/// Default number of independent sample paths in a population run.
pub const POPULATION_DEFAULT_REPLICATES: usize = 400;

/// Default base seed for a population run.
pub const POPULATION_DEFAULT_SEED: u64 = 42;

/// A population lowered to a linear birth–death process.
#[derive(Debug)]
pub struct PopulationConfig {
    /// Species whose molecules make up the population.
    pub species: String,
    /// Domain the population is declared `over`, when one is given.
    pub domain: Option<String>,
    /// Initial molecule count.
    pub initial_count: u64,
    /// Per-capita birth rate, in `1/s`.
    pub birth_rate: f64,
    /// Per-capita death rate, in `1/s`.
    pub death_rate: f64,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Number of independent sample paths.
    pub replicates: usize,
    /// Base seed; replicate `k` uses `seed + k`.
    pub seed: u64,
    /// Properties accepted but not used by the population run.
    pub notes: Vec<String>,
}

/// How many material points the default lattice puts across the smallest
/// body extent.
const MPM_PARTICLES_ACROSS: f64 = 4.0;
/// Default width of a crack band in material-point spacings.
const MPM_CRACK_LAYERS: f64 = 5.0;

/// Default Young's modulus when a `SoftBody` material omits `E`.
const MPM_DEFAULT_YOUNGS: f64 = 1.0e6;

/// Default Poisson ratio when a `SoftBody` material omits `nu`.
const MPM_DEFAULT_POISSON: f64 = 0.3;

/// Constitutive model selected for an MPM soft body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpmModel {
    /// Undamaged neo-Hookean elasticity.
    Elastic,
    /// J2 (von Mises) plasticity with linear isotropic hardening.
    Plastic {
        /// Initial yield stress `σ_y` (Pa).
        yield_stress: f64,
        /// Linear isotropic hardening modulus `H` (Pa).
        hardening: f64,
    },
    /// Scalar tensile damage with crack-band fracture energy.
    Damage {
        /// Tensile strength `f_t` (Pa).
        tensile_strength: f64,
        /// Fracture energy `G_c` (J/m²).
        fracture_energy: f64,
        /// Crack-band width `ℓ_c` (m), equal to the material-point spacing.
        band_width: f64,
    },
    /// J2 plasticity degraded by scalar tensile damage.
    PlasticDamage {
        /// Initial yield stress `σ_y` (Pa).
        yield_stress: f64,
        /// Linear isotropic hardening modulus `H` (Pa).
        hardening: f64,
        /// Tensile strength `f_t` (Pa).
        tensile_strength: f64,
        /// Fracture energy `G_c` (J/m²).
        fracture_energy: f64,
        /// Crack-band width `ℓ_c` (m), equal to the material-point spacing.
        band_width: f64,
    },
}

/// A `SoftBody` lowered to `physis-mpm` material points.
#[derive(Debug)]
pub struct MpmCase {
    /// Background grid the material points live on.
    pub grid: Grid3D,
    /// Neo-Hookean material mapped from the declared material.
    pub material: NeoHookean,
    /// Constitutive model selected by the body properties.
    pub model: MpmModel,
    /// Material points filling the declared shape.
    pub particles: Vec<Particle>,
    /// Material-point spacing declared by the body (m).
    pub spacing: f64,
    /// Gravity, initial velocity, scheme and walls for the run.
    pub config: MpmRunConfig,
    /// Particle resampling, when the body declares `max_stretch`.
    pub resample: Option<ResampleConfig>,
    /// Prescribed end-layer velocities for a loaded plastic or damaging body.
    pub grips: Option<Grips>,
    /// Loading and axial-reporting axis, when `grips` is set.
    pub load_axis: Option<usize>,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Name of the body declaration.
    pub body_name: String,
    /// Name of the material declaration.
    pub material_name: String,
    /// Declared material mass in kg.
    pub mass: f64,
    /// Fluid the body is coupled to, when the body declares `fluid: <name>`.
    pub fluid: Option<MpmFluid>,
    /// Properties accepted but not integrated by the MPM path.
    pub notes: Vec<String>,
}

/// Fluid coupling lowered from a `fluid: <material>` body property.
///
/// The named material supplies the fluid's density `rho` (or `rho0`) and
/// dynamic viscosity `mu` (or `viscosity`). The body's shape supplies the
/// effective radius `a = (3V / 4π)^(1/3)` of the volume-matched sphere the
/// Stokes and Schiller–Naumann drag laws use.
#[derive(Clone, Debug, PartialEq)]
pub struct MpmFluid {
    /// Name of the fluid's material declaration.
    pub name: String,
    /// Fluid density `ρ_f` in kg/m³.
    pub density: f64,
    /// Dynamic viscosity `μ` in Pa·s.
    pub dynamic_viscosity: f64,
    /// Effective radius `a` of the volume-matched sphere in metres.
    pub effective_radius: f64,
}

/// A `solve` block's `surrogate <target> via learned_operator(...)` clause.
#[derive(Clone, Debug, PartialEq)]
pub struct SurrogateClause {
    /// Law or reaction the learned operator stands in for.
    pub target: String,
    /// Declared error bound, when the clause gives one.
    pub error_bound: Option<f64>,
    /// Whether the clause asks for exact conservation on every step.
    pub enforce_conservation: bool,
}

/// Conjugate heat conduction on a fluid/solid grid.
#[derive(Debug)]
pub struct ThermalConfig {
    /// Grid the module's domain box is discretised on.
    pub grid: Grid2D,
    /// Cells occupied by the rigid body.
    pub sphere: Region,
    /// Initial temperature field.
    pub temperature: Scalar2D,
    /// Piecewise volumetric heat capacity.
    pub capacity: HeatCapacity,
    /// Piecewise thermal diffusivity `k / (rho cp)`.
    pub diffusivity: Scalar2D,
    /// Initial velocity used for advection.
    pub velocity: [f64; 2],
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Total material mass in kg; the thermal solve transports no mass, so the
    /// total is constant by construction.
    pub mass: f64,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
    /// The `surrogate` clause the solve requested, if any.
    #[allow(dead_code)]
    pub surrogate: Option<SurrogateClause>,
}

impl ThermalConfig {
    /// The staggered velocity field used for advection.
    pub fn velocity_field(&self) -> FaceVector2D {
        FaceVector2D::uniform(&self.grid, self.velocity)
    }
}

/// Conduction-only heat transport on a 3D fluid/solid grid.
///
/// This path has no momentum projection, so the fluid is at rest and heat
/// moves by conduction alone. It is used for modules without a momentum law,
/// and for momentum modules whose default grid exceeds the coupled solver's
/// 64,000-cell budget; declared velocities and momentum laws are advisory
/// notes rather than silently applied.
#[derive(Debug)]
pub struct Thermal3DConfig {
    /// Grid the module's domain box is discretised on.
    pub grid: Grid3D,
    /// Cells occupied by the rigid body.
    pub sphere: Region3D,
    /// Initial temperature field.
    pub temperature: Scalar3D,
    /// Piecewise volumetric heat capacity.
    pub capacity: HeatCapacity3D,
    /// Piecewise thermal diffusivity `k / (rho cp)`.
    pub diffusivity: Scalar3D,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl3D,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Total material mass in kg; the thermal solve transports no mass, so the
    /// total is constant by construction.
    pub mass: f64,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
    /// The `surrogate` clause the solve requested, if any.
    #[allow(dead_code)]
    pub surrogate: Option<SurrogateClause>,
}

/// Coupled incompressible flow and thermal transport on a fluid/solid grid.
///
/// The momentum law lowers to an [`IncompressibleFlow`] with Boussinesq
/// buoyancy reading the temperature field and a Brinkman penalty on the body;
/// the energy law is the same piecewise advection–diffusion model the thermal
/// path integrates, advected by the projected velocity.
///
/// [`IncompressibleFlow`]: physis_discir::flow::IncompressibleFlow
#[derive(Debug)]
pub struct FlowThermalConfig {
    /// Grid the module's domain box is discretised on.
    pub grid: Grid2D,
    /// Centre of the body in metres.
    pub sphere_centre: [f64; 2],
    /// Radius of the body in metres.
    pub sphere_radius: f64,
    /// Density of the solid body in kg/m³.
    pub sphere_density: f64,
    /// Declared initial velocity of the body in m/s.
    pub body_velocity: [f64; 2],
    /// Declared initial angular velocity of the body in rad/s.
    pub body_angular_velocity: f64,
    /// Gravity acting on the body in m/s²; zero when the body declares none.
    pub body_gravity: [f64; 2],
    /// Declared uniform interface traction on the body in Pa, when the couple
    /// binds `traction` to a constant `Vector<Pa>` quantity.
    ///
    /// The 2D body is a unit-depth disk, so the traction integrates to
    /// `traction * perimeter` N on the body; a uniform traction has zero moment
    /// about the centre.
    pub body_traction: Option<[f64; 2]>,
    /// Initial temperature field.
    pub temperature: Scalar2D,
    /// Piecewise volumetric heat capacity at the initial body position.
    pub capacity: HeatCapacity,
    /// Piecewise thermal diffusivity `k / (rho cp)` at the initial position.
    pub diffusivity: Scalar2D,
    /// Volumetric heat capacity of the solid, J/(m³·K), for re-rasterising.
    pub solid_material: Material,
    /// The fluid's material, for re-rasterising as the body moves.
    pub fluid_material: Material,
    /// Declared initial velocity in m/s.
    pub velocity: [f64; 2],
    /// Kinematic viscosity `mu / rho0` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density in kg/m³.
    pub density: f64,
    /// Boussinesq coupling, when the momentum law reads the temperature.
    pub buoyancy: Option<Buoyancy>,
    /// Immersed no-slip penalty on the body.
    pub brinkman: Brinkman,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Total material mass in kg; the flow solve transports no mass.
    pub mass: f64,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
}

impl FlowThermalConfig {
    /// Whether the body is released rather than held: gravity, a declared
    /// interface traction or a declared initial velocity/angular velocity
    /// integrates its motion.
    pub fn body_released(&self) -> bool {
        self.body_gravity != [0.0, 0.0]
            || self
                .body_traction
                .is_some_and(|traction| traction != [0.0, 0.0])
            || self.body_velocity != [0.0, 0.0]
            || self.body_angular_velocity != 0.0
    }
}

/// Incompressible momentum on an open two-dimensional channel.
///
/// A body-less momentum module whose domain declares `inflow` lowers here:
/// the low-`x` side is an inlet with the declared speed, the high-`x` side a
/// zero-gradient outlet, and the top and bottom walls are no-slip. The
/// velocity gradient is integrated by [`IncompressibleFlow`].
///
/// [`IncompressibleFlow`]: physis_discir::flow::IncompressibleFlow
#[derive(Debug)]
pub struct ChannelConfig {
    /// Grid the module's domain box is discretised on.
    pub grid: Grid2D,
    /// Declared initial velocity in m/s.
    pub velocity: [f64; 2],
    /// Kinematic viscosity `mu / rho0` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density in kg/m³.
    pub density: f64,
    /// Normal inflow speed on the low-`x` inlet, in m/s.
    pub inflow: f64,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
}

/// A non-uniform initial velocity profile declared in a 3D module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VelocityProfile3D {
    /// The periodic-unit-cube Taylor–Green vortex of the given amplitude, m/s.
    TaylorGreen {
        /// Peak speed of the continuum field, in m/s.
        amplitude: f64,
    },
}

impl VelocityProfile3D {
    /// Peak speed of the profile, in m/s.
    pub fn amplitude(self) -> f64 {
        match self {
            Self::TaylorGreen { amplitude } => amplitude,
        }
    }
}

/// Coupled incompressible flow and thermal transport on a 3D fluid/solid grid.
///
/// The momentum law lowers to an [`IncompressibleFlow3D`] with Boussinesq
/// buoyancy reading the temperature field and a Brinkman penalty on the
/// `Sphere3D`; the energy law is the piecewise 3D advection–diffusion model the
/// conduction path integrates, advected by the projected velocity. A body that
/// declares `gravity`, `vel` or `omega` is released, translating and rotating
/// through the grid with its region re-rasterised each step; a body that
/// declares none of them is held at its initial position.
///
/// [`IncompressibleFlow3D`]: physis_discir::flow3d::IncompressibleFlow3D
#[derive(Debug)]
pub struct FlowThermal3DConfig {
    /// Grid the module's domain box is discretised on.
    pub grid: Grid3D,
    /// Cells occupied by the rigid body at its initial position.
    pub sphere: Region3D,
    /// Centre of the body in metres.
    pub sphere_centre: [f64; 3],
    /// Radius of the body in metres.
    pub sphere_radius: f64,
    /// Density of the solid body in kg/m³.
    pub sphere_density: f64,
    /// Declared initial velocity of the body in m/s.
    pub body_velocity: [f64; 3],
    /// Declared initial angular velocity of the body in rad/s.
    pub body_angular_velocity: [f64; 3],
    /// Gravity acting on the body in m/s²; zero when the body declares none.
    pub body_gravity: [f64; 3],
    /// Declared uniform interface traction on the body in Pa, when the couple
    /// binds `traction` to a constant `Vector<Pa>` quantity.
    ///
    /// The body is a sphere, so the traction integrates to
    /// `traction × 4πR²` N on the body; a uniform traction has zero moment
    /// about the centre.
    pub body_traction: Option<[f64; 3]>,
    /// Initial temperature field.
    pub temperature: Scalar3D,
    /// Piecewise volumetric heat capacity.
    pub capacity: HeatCapacity3D,
    /// Piecewise thermal diffusivity `k / (rho cp)`.
    pub diffusivity: Scalar3D,
    /// Volumetric heat capacity of the solid, J/(m³·K), for re-rasterising.
    pub solid_material: Material,
    /// The fluid's material, for re-rasterising as the body moves.
    pub fluid_material: Material,
    /// Declared initial velocity in m/s.
    pub velocity: [f64; 3],
    /// A spatially varying initial velocity profile, when one was declared.
    pub velocity_profile: Option<VelocityProfile3D>,
    /// Kinematic viscosity `mu / rho0` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density in kg/m³.
    pub density: f64,
    /// Boussinesq coupling, when the momentum law reads the temperature.
    pub buoyancy: Option<Buoyancy3D>,
    /// Immersed no-slip penalty on the body.
    pub brinkman: Brinkman3D,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl3D,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Total material mass in kg; the flow solve transports no mass.
    pub mass: f64,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
    /// The `surrogate` clause the solve requested, if any.
    #[allow(dead_code)]
    pub surrogate: Option<SurrogateClause>,
}

impl FlowThermal3DConfig {
    /// Whether the body is released rather than held: gravity, a declared
    /// interface traction or a declared initial velocity/angular velocity
    /// integrates its motion.
    pub fn body_released(&self) -> bool {
        self.body_gravity != [0.0; 3]
            || self
                .body_traction
                .is_some_and(|traction| traction != [0.0; 3])
            || self.body_velocity != [0.0; 3]
            || self.body_angular_velocity != [0.0; 3]
    }
}

/// One species' concentration field on the reaction grid.
#[derive(Debug)]
pub struct SpeciesField {
    /// Initial concentration field.
    pub initial: Scalar2D,
    /// Uniform diffusivity in `m²/s`; zero for immobile species.
    pub diffusivity: f64,
}

/// Several reactions on a 2D tissue grid, integrated together with diffusion.
#[derive(Debug)]
pub struct ReactionConfig {
    /// Grid the tissue domain's box is discretised on.
    pub grid: Grid2D,
    /// Uniform substrate diffusivity, `m²/s`.
    pub diffusivity: f64,
    /// Fixed concentration held at the vessel wall, `mol/m³`.
    pub wall_value: f64,
    /// Declared capillary-wall permeability, `m/s`.
    ///
    /// `f64::INFINITY` when the couple omits `permeability`, which is the
    /// fixed-concentration (`p → ∞`) limit.
    pub permeability: f64,
    /// Cells the reaction acts in.
    pub region: Region,
    /// The reaction network built from the module's species and reactions.
    pub network: ReactionNetwork,
    /// Species held at fixed concentration by an implicit reservoir.
    pub buffered: Vec<usize>,
    /// Index of the first Michaelis–Menten reaction in `network`, or zero when
    /// the network has none.
    pub reaction_index: usize,
    /// Species index of the diffusing substrate.
    pub substrate: usize,
    /// Stoichiometric coefficient of the substrate in the primary reaction
    /// (negative for a reactant).
    pub substrate_delta: i64,
    /// Saturated reaction rate of the primary Michaelis–Menten reaction,
    /// `mol/(m³ s)`.
    pub vmax: f64,
    /// Half-saturation concentration of the primary Michaelis–Menten reaction,
    /// `mol/m³`.
    pub km: f64,
    /// First-order reaction–diffusion length `sqrt(D Km / (n Vmax))`, where
    /// `n` is the substrate stoichiometric coefficient, `m`; `None` when the
    /// module has no Michaelis–Menten reaction.
    pub analytic_depth: Option<f64>,
    /// One concentration field per network species, in species order.
    pub species_fields: Vec<SpeciesField>,
    /// Per-species elemental composition, in species order; empty for a species
    /// with no known formula (for example an energy carrier such as ATP).
    pub formulas: Vec<Formula>,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl,
    /// Properties accepted but not integrated by the reference solver.
    pub notes: Vec<String>,
}

/// A 3D tissue slab lowered onto the 3D spatial compartment solver.
#[derive(Debug)]
pub struct ReactionSpatial3DConfig {
    /// Cubic-cell lattice built from the tissue domain's box.
    pub grid: SpatialGrid3,
    /// Uniform substrate diffusivity, `m²/s`.
    pub diffusivity: f64,
    /// Fixed concentration outside the capillary wall, `mol/m³`.
    pub wall_value: f64,
    /// Declared capillary-wall permeability, `m/s`.
    pub permeability: f64,
    /// The reaction network built from the module's species and reactions.
    pub network: ReactionNetwork,
    /// Species held at fixed concentration by an implicit reservoir.
    pub buffered: Vec<usize>,
    /// Species index of the diffusing substrate.
    pub substrate: usize,
    /// Stoichiometric coefficient of the substrate in the primary reaction
    /// (negative for a reactant).
    pub substrate_delta: i64,
    /// Saturated reaction rate of the primary Michaelis–Menten reaction,
    /// `mol/(m³ s)`.
    pub vmax: f64,
    /// Half-saturation concentration of the primary Michaelis–Menten reaction,
    /// `mol/m³`.
    pub km: f64,
    /// First-order reaction–diffusion length `sqrt(D Km / (n Vmax))`, where
    /// `n` is the substrate stoichiometric coefficient, `m`; `None` when the
    /// module has no Michaelis–Menten reaction.
    pub analytic_depth: Option<f64>,
    /// Per-species initial concentrations in species order, `mol/m³`.
    pub initial_concentrations: Vec<f64>,
    /// Per-species elemental compositions, in species order.
    pub formulas: Vec<Formula>,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// CFL control lowered from the `timestep` setting.
    pub cfl: CflControl3D,
    /// Properties accepted but not integrated by the spatial solver.
    pub notes: Vec<String>,
}

/// Lowers a checked module onto a grid chosen from the domain's `adaptive`
/// range, or onto `cells` by `cells` cells when `--grid` overrides it.
///
/// # Errors
///
/// Returns the first unsupported or malformed declaration.
pub fn lower_with_grid(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    if items.iter().any(|item| matches!(item, Item::Experiment(_))) {
        return Err(LowerError::new(
            "module",
            "an experiment requires the simulation driver",
        ));
    }
    if items.iter().any(|item| matches!(item, Item::Block(_))) {
        return Err(LowerError::new(
            "module",
            "building blocks have no grid; use `physis run` on a scene",
        ));
    }
    // An ordinary system of field equations is compiled from its operators.
    // Never recover from a failed specialized lowering by dropping a body,
    // interface, reaction, or a prescribed channel boundary.
    let specialized = items.iter().any(|item| {
        matches!(
            item,
            Item::Body(_) | Item::Population(_) | Item::Reaction(_) | Item::Couple(_)
        )
    });
    if !specialized
        && !has_open_channel(items)
        && items.iter().any(|item| matches!(item, Item::Law(_)))
    {
        let program = physis_equations::compile(items, cells).map_err(|e| LowerError {
            span: Some(e.span),
            declaration: "equations".into(),
            detail: e.message,
        })?;
        // Tensor-classified programs carry no scalar evolution equation
        // (`Program::evolved` is empty): isotropic/thermoelastic programs
        // dispatch to `tensor::Elasticity2d` in the equations runtime and
        // non-dispatchable `TensorLaw` programs surface that runtime's
        // explicit not-executed error there. Route all three to the
        // equations path instead of panicking on user input; the output
        // index is the dispatch displacement field when available, else
        // the first declared field (never used on the TensorLaw error
        // path, which fails before any frame or summary is built).
        let output = program
            .evolved()
            .next()
            .or_else(|| match program.tensor_classification() {
                physis_equations::TensorClassification::IsotropicElasticity2d { .. }
                | physis_equations::TensorClassification::ThermoElastic2d { .. }
                | physis_equations::TensorClassification::AnisotropicElasticity2d { .. } => {
                    physis_equations::elasticity_dispatch(&program)
                        .map(|dispatch| dispatch.displacement)
                }
                physis_equations::TensorClassification::TensorLaw { .. } => {
                    (!program.fields().is_empty()).then_some(0)
                }
                physis_equations::TensorClassification::None => None,
            })
            .ok_or_else(|| {
                LowerError::new(
                    "equations",
                    "compiler requires an equation: no evolving field and no tensor dispatch",
                )
            })?;
        return Ok(Config::Equations(Box::new(EquationConfig {
            program,
            output,
        })));
    }
    for item in items {
        match item {
            Item::Domain(d) if d.attributes.iter().any(|a| a.name == "region") => {
                return Err(LowerError::new(
                    &d.name,
                    "the region attribute requires a scalar equation system",
                ));
            }
            Item::Domain(d)
                if !has_soft_body(items) && d.attributes.iter().any(|a| a.name == "boundary") =>
            {
                return Err(LowerError::new(
                    &d.name,
                    "the boundary attribute requires a scalar equation system",
                ));
            }
            Item::Solve(s) => {
                for clause in &s.clauses {
                    if let SolveClause::Setting { name, .. } = clause
                        && matches!(name.as_str(), "max_dt" | "diffusion_scheme" | "integrator")
                    {
                        return Err(LowerError::new(
                            &s.name,
                            format!("{name} requires a scalar equation system"),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    if items.iter().any(|item| matches!(item, Item::Population(_))) {
        return lower_population(items);
    }
    if has_soft_body(items) {
        return lower_mpm(items, cells);
    }
    if items.iter().any(|item| matches!(item, Item::Reaction(_))) {
        return lower_reaction(items, cells);
    }
    if items
        .iter()
        .any(|item| matches!(item, Item::Domain(domain) if domain.ty.name == "Volume3D"))
    {
        return lower_thermal3d(items, cells);
    }
    if has_open_channel(items) {
        return lower_channel(items, cells);
    }
    lower_thermal(items, cells)
}

/// Whether the module is a body-less 2D momentum module with an `inflow`
/// attribute on its domain.
fn has_open_channel(items: &[Item]) -> bool {
    let open = items.iter().any(|item| match item {
        Item::Domain(domain) => domain
            .attributes
            .iter()
            .any(|attribute| attribute.name == "inflow"),
        _ => false,
    });
    let has_body = items.iter().any(|item| matches!(item, Item::Body(_)));
    open && !has_body
}

/// Lowers a body-less 2D momentum module with an `inflow` domain attribute.
fn lower_channel(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    let mut domain: Option<&Domain> = None;
    let mut materials: Vec<&AstMaterial> = Vec::new();
    let mut fields: Vec<&Field> = Vec::new();
    let mut laws: Vec<&Law> = Vec::new();
    let mut solves: Vec<&Solve> = Vec::new();

    for item in items {
        match item {
            Item::Domain(found) => {
                if domain.replace(found).is_some() {
                    return Err(LowerError::new(
                        &found.name,
                        "multiple domains are not supported yet",
                    ));
                }
            }
            Item::Material(found) => materials.push(found),
            Item::Field(found) => fields.push(found),
            Item::Law(found) => laws.push(found),
            Item::Solve(found) => solves.push(found),
            Item::Body(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "a body is not supported in an open channel module yet",
                ));
            }
            Item::Couple(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "a `couple` is not supported in an open channel module yet",
                ));
            }
            Item::Species(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "species declarations are not supported yet",
                ));
            }
            Item::Population(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "population declarations are not supported yet",
                ));
            }
            Item::Reaction(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "reaction declarations are not supported yet",
                ));
            }
            Item::Function(_) | Item::Experiment(_) | Item::Block(_) => {}
        }
    }

    let domain = domain.ok_or_else(|| LowerError::new("module", "a `domain` is required"))?;
    let geometry = domain_geometry(domain)?;
    let inflow = geometry.inflow.ok_or_else(|| {
        LowerError::new(&domain.name, "an open channel needs an `inflow` attribute")
    })?;
    let solve = *solves
        .first()
        .ok_or_else(|| LowerError::new("module", "a `solve` block is required"))?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }

    let mut momentum_law: Option<&Law> = None;
    for law in &laws {
        if is_momentum_law(law, &fields) {
            if momentum_law.is_some() {
                return Err(LowerError::new(
                    &law.name,
                    "multiple momentum laws are not supported yet",
                ));
            }
            if !matches!(&law.over, Some(DomainSet::Name(name)) if name == &domain.name) {
                return Err(LowerError::new(
                    &law.name,
                    "an open channel law must be `over` the domain",
                ));
            }
            momentum_law = Some(law);
        } else {
            let quantity = law.conserves.first().map_or("nothing", String::as_str);
            return Err(LowerError::new(
                &law.name,
                format!("conserving `{quantity}` is not supported in an open channel module yet"),
            ));
        }
    }
    let momentum_law = momentum_law
        .ok_or_else(|| LowerError::new("module", "an open channel needs a momentum `law`"))?;

    let fluid_material_name = momentum_law
        .params
        .first()
        .map(|param| param.ty.name.clone())
        .ok_or_else(|| {
            LowerError::new(
                &momentum_law.name,
                "a momentum law needs a material parameter (not supported yet)",
            )
        })?;
    let mut density = "rho";
    for stmt in &momentum_law.body {
        visit_stmt(stmt, &mut |e| {
            if property_of(e, &momentum_law.params[0].name, "rho0") {
                density = "rho0";
            }
        });
    }
    let flow_binding = ThermalBinding {
        name: &fluid_material_name,
        density,
        density_phase: None,
        cp_phase: None,
        k_phase: None,
        temperature: "",
    };
    let fluid_material = build_material(&materials, flow_binding, MaterialRole::Flow, None)?;
    let velocity = velocity_field(&fields, &domain.name)?;
    let velocity_name = fields
        .iter()
        .find(|field| field.ty.name == "Vector")
        .map(|field| field.name.as_str());
    check_momentum_law(momentum_law, flow_binding, velocity_name, "", &fields)?;
    let grid = choose_channel_grid(domain, &geometry, cells)?;
    let (duration, cfl, solve_notes, surrogate) = lower_solve(solve, &domain.name, None)?;

    let mut notes = solve_notes;
    append_constitutive_notes(
        &mut notes,
        &materials,
        &fluid_material_name,
        "",
        fluid_material.reference_temperature(),
        None,
    )?;
    for field in &fields {
        if field.ty.name == "Scalar" && !law_mentions_ident(momentum_law, &field.name) {
            notes.push(format!(
                "field `{}` is not used by the open channel momentum solve",
                field.name
            ));
        }
    }
    if let Some(clause) = &surrogate {
        notes.push(format!(
            "surrogate `{}`: the learned operator covers 32x32 Neumann conduction only; \
             this open channel falls back to the FVM reference",
            clause.target
        ));
    }
    notes.push(format!(
        "law `{}`: incompressible momentum on an open channel is integrated on the staggered grid",
        momentum_law.name
    ));
    notes.push(format!(
        "open boundary: left side inflow {inflow:?} m/s, right side zero-gradient outflow; \
         bottom and top no-slip"
    ));
    notes.push(format!(
        "grid: the open channel uses the adaptive cell size on {}x{} cells; `--grid` overrides it",
        grid.nx(),
        grid.ny()
    ));
    notes.push(format!(
        "advection uses the projected velocity; the declared initial velocity {:?} m/s seeds the \
         first step",
        velocity
    ));

    Ok(Config::Channel(Box::new(ChannelConfig {
        grid,
        velocity,
        kinematic_viscosity: fluid_material.dynamic_viscosity() / fluid_material.density(),
        density: fluid_material.density(),
        inflow,
        cfl,
        duration,
        notes,
    })))
}

/// Whether the module declares a `SoftBody`.
pub fn has_soft_body(items: &[Item]) -> bool {
    items
        .iter()
        .any(|item| matches!(item, Item::Body(body) if body.ty.name == "SoftBody"))
}

/// Lowers a `population` module to a well-mixed linear birth–death process.
///
/// The block supplies the species, initial count and per-capita birth and
/// death rates; the `solve` block supplies the horizon. All molecules live in
/// a unit volume, so mass-action propensities `b·n` and `d·n` match the
/// canonical linear birth–death process.
fn lower_population(items: &[Item]) -> Result<Config, LowerError> {
    let mut population: Option<&Population> = None;
    let mut solves: Vec<&Solve> = Vec::new();
    let mut domains: Vec<&str> = Vec::new();

    for item in items {
        match item {
            Item::Population(found) => {
                if let Some(first) = population.replace(found) {
                    return Err(LowerError::new(
                        &first.name,
                        "multiple populations are not supported yet",
                    ));
                }
            }
            Item::Solve(found) => solves.push(found),
            Item::Domain(found) => domains.push(found.name.as_str()),
            Item::Field(Field { name, .. })
            | Item::Body(Body { name, .. })
            | Item::Law(Law { name, .. })
            | Item::Reaction(Reaction { name, .. })
            | Item::Couple(Couple { name, .. }) => {
                return Err(LowerError::new(
                    name,
                    "a module with a `population` runs only the stochastic population solver, \
                     which would ignore this declaration; move the population to its own module",
                ));
            }
            Item::Material(_)
            | Item::Species(_)
            | Item::Function(_)
            | Item::Experiment(_)
            | Item::Block(_) => {}
        }
    }

    let population = population.ok_or_else(|| {
        LowerError::new(
            "module",
            "a `population` declaration is required for a population run",
        )
    })?;
    let solve = *solves.first().ok_or_else(|| {
        LowerError::new(
            &population.name,
            "a `solve` block is required to give the population horizon",
        )
    })?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }
    if let Some(domain) = &population.over
        && !domains.contains(&domain.as_str())
    {
        return Err(LowerError::new(
            &population.name,
            format!("population is declared over unknown domain `{domain}`"),
        ));
    }

    let species = match population_property(population, "species") {
        Some(expr) => match &expr.kind {
            ExprKind::Ident(name) => name.clone(),
            _ => {
                return Err(LowerError::new(
                    &population.name,
                    "`species` must be a species name, e.g. `species: Bacterium`",
                ));
            }
        },
        None => population.ty.arg.clone().ok_or_else(|| {
            LowerError::new(
                &population.name,
                "a population needs a species, e.g. `species: Bacterium` or `Agents<Bacterium>`",
            )
        })?,
    };

    let count_expr = population_property(population, "count").ok_or_else(|| {
        LowerError::new(
            &population.name,
            "a population needs an initial `count`, e.g. `count: 100`",
        )
    })?;
    let initial_count = integer_literal(count_expr, &population.name, "count")?;
    if initial_count == 0 {
        return Err(LowerError::new(
            &population.name,
            "`count` must be positive",
        ));
    }

    let birth_rate = population_rate(population, "birth")?;
    let death_rate = population_rate(population, "death")?;
    if birth_rate <= 0.0 && death_rate <= 0.0 {
        return Err(LowerError::new(
            &population.name,
            "a population needs a positive `birth` and/or `death` rate",
        ));
    }

    let replicates = match population_property(population, "replicates") {
        Some(expr) => {
            let value = integer_literal(expr, &population.name, "replicates")?;
            if value == 0 {
                return Err(LowerError::new(
                    &population.name,
                    "`replicates` must be positive",
                ));
            }
            value as usize
        }
        None => POPULATION_DEFAULT_REPLICATES,
    };
    let seed = match population_property(population, "seed") {
        Some(expr) => integer_literal(expr, &population.name, "seed")?,
        None => POPULATION_DEFAULT_SEED,
    };

    let duration = quantity_in(&solve.horizon, None, "s", &solve.name, "solve horizon")?;
    if !(duration.is_finite() && duration > 0.0) {
        return Err(LowerError::new(
            &solve.name,
            "the solve horizon must be positive",
        ));
    }
    let mut notes = Vec::new();
    for clause in &solve.clauses {
        let label = match clause {
            SolveClause::Refine { target, .. } => format!("refine `{target}`"),
            SolveClause::Surrogate { target, .. } => format!("surrogate `{target}`"),
            SolveClause::Setting { name, .. } => format!("`{name}`"),
        };
        notes.push(format!(
            "solve clause {label} is ignored by the stochastic population solver"
        ));
    }

    Ok(Config::Population(Box::new(PopulationConfig {
        species,
        domain: population.over.clone(),
        initial_count,
        birth_rate,
        death_rate,
        duration,
        replicates,
        seed,
        notes,
    })))
}

fn population_property<'a>(population: &'a Population, name: &str) -> Option<&'a Expr> {
    population.entries.iter().find_map(|member| match member {
        Member::Property(binding) if binding.name == name => Some(&binding.value),
        _ => None,
    })
}

fn integer_literal(expr: &Expr, declaration: &str, what: &str) -> Result<u64, LowerError> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse::<u64>().map_err(|_| {
            LowerError::new(
                declaration,
                format!("`{what}` must be a non-negative integer"),
            )
        }),
        _ => Err(LowerError::new(
            declaration,
            format!("`{what}` must be an integer literal"),
        )),
    }
}

fn population_rate(population: &Population, name: &str) -> Result<f64, LowerError> {
    let Some(expr) = population_property(population, name) else {
        return Ok(0.0);
    };
    let rate = quantity_in(expr, None, "1/s", &population.name, &format!("`{name}`"))?;
    if !(rate.is_finite() && rate > 0.0) {
        return Err(LowerError::new(
            &population.name,
            format!("`{name}` must be a positive rate"),
        ));
    }
    Ok(rate)
}

const NOT_IN_SOFT_BODY_MODULE: &str = "a module with a `SoftBody` runs only the material point \
     solver, which would ignore this declaration; move it to its own module";

/// Cells added out of plane on each side of an extruded 2D slab, so that the
/// slab can thicken without running off its own grid.
const SLAB_MARGIN_CELLS: usize = 2;

/// Lowers a `SoftBody` module to MPM material points.
///
/// Mapping from the declaration to `physis-mpm`:
///
/// - `material` density comes from `rho` (or `rho0`), in kg/m³;
/// - Young's modulus comes from `E` (or `youngs`, `youngs_modulus`), in Pa, defaulting to
///   [`MPM_DEFAULT_YOUNGS`] when absent;
/// - Poisson ratio comes from `nu` (or `poisson`, `poisson_ratio`), defaulting to
///   [`MPM_DEFAULT_POISSON`] when absent;
/// - `Box2D(size: (w, h))` becomes a 3D slab whose out-of-plane depth is
///   `min(w, h)`; `Box3D(size: (x, y, z))` is used as declared;
/// - `pos` is the box centre, `gravity` is mapped component-for-component
///   (the 2D plane is `x`–`y`, with `z` out of plane), and `vel` is the
///   initial material-point velocity;
/// - the background grid is the domain box with `z` extruded to the slab
///   depth plus [`SLAB_MARGIN_CELLS`], and the time step is the MPM stability
///   limit for the declared `max_courant`;
/// - the faces are open unless the domain declares `boundary: free_slip` or
///   `boundary: no_slip`, and a body that leaves an open domain stops the run.
fn lower_mpm(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    let mut domain: Option<&Domain> = None;
    let mut materials: Vec<&AstMaterial> = Vec::new();
    let mut bodies: Vec<&Body> = Vec::new();
    let mut solves: Vec<&Solve> = Vec::new();
    let mut ignored_laws = 0usize;
    let mut ignored_couples = 0usize;

    for item in items {
        match item {
            Item::Domain(found) => {
                if domain.replace(found).is_some() {
                    return Err(LowerError::new(
                        &found.name,
                        "multiple domains are not supported yet",
                    ));
                }
            }
            Item::Material(found) => materials.push(found),
            Item::Body(found) => bodies.push(found),
            Item::Solve(found) => solves.push(found),
            Item::Law(_) => ignored_laws += 1,
            Item::Couple(_) => ignored_couples += 1,
            Item::Field(Field { name, .. })
            | Item::Species(Species { name, .. })
            | Item::Population(Population { name, .. })
            | Item::Reaction(Reaction { name, .. }) => {
                return Err(LowerError::new(name, NOT_IN_SOFT_BODY_MODULE));
            }
            Item::Function(_) | Item::Experiment(_) | Item::Block(_) => {}
        }
    }
    if let Some(other) = bodies.iter().find(|body| body.ty.name != "SoftBody") {
        return Err(LowerError::new(&other.name, NOT_IN_SOFT_BODY_MODULE));
    }

    let soft_bodies: Vec<&Body> = bodies
        .iter()
        .copied()
        .filter(|body| body.ty.name == "SoftBody")
        .collect();
    let Some(&body) = soft_bodies.first() else {
        return Err(LowerError::new("module", "a `SoftBody` is required"));
    };
    if soft_bodies.len() > 1 {
        return Err(LowerError::new(
            &soft_bodies[1].name,
            "multiple soft bodies are not supported yet",
        ));
    }
    let domain = domain.ok_or_else(|| LowerError::new("module", "a `domain` is required"))?;
    let solve = *solves
        .first()
        .ok_or_else(|| LowerError::new("module", "a `solve` block is required"))?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }

    let material_name = body.ty.arg.as_deref().ok_or_else(|| {
        LowerError::new(
            &body.name,
            "a `SoftBody` needs a material argument, as in `SoftBody<Steel>`",
        )
    })?;
    let material = materials
        .iter()
        .copied()
        .find(|material| material.name == material_name)
        .ok_or_else(|| {
            LowerError::new(
                &body.name,
                format!("`SoftBody` names unknown material `{material_name}`"),
            )
        })?;

    let mut notes = Vec::new();
    check_soft_material(material, &mut notes)?;
    check_soft_body(body)?;
    let density_expr = binding(material, &["rho", "rho0"]).ok_or_else(|| {
        LowerError::new(
            material_name,
            "an MPM material needs a density, e.g. `rho: 7850<kg/m³>`",
        )
    })?;
    let density = quantity_in(density_expr, None, "kg/m^3", material_name, "`rho`")?;
    let youngs = match binding(material, &["E", "youngs", "youngs_modulus"]) {
        Some(expr) => quantity_in(expr, None, "Pa", material_name, "`E`")?,
        None => {
            notes.push(format!(
                "material `{material_name}`: no `E` (Young's modulus) declared; using the default {MPM_DEFAULT_YOUNGS:e} Pa"
            ));
            MPM_DEFAULT_YOUNGS
        }
    };
    let poisson = match binding(material, &["nu", "poisson", "poisson_ratio"]) {
        Some(expr) => dimensionless_in(expr, material_name, "`nu`")?,
        None => {
            notes.push(format!(
                "material `{material_name}`: no `nu` (Poisson ratio) declared; using the default {MPM_DEFAULT_POISSON}"
            ));
            MPM_DEFAULT_POISSON
        }
    };
    let elasticity = NeoHookean::from_youngs(youngs, poisson, density).map_err(|error| {
        LowerError::new(
            material_name,
            format!("cannot build an MPM material from `{material_name}`: {error}"),
        )
    })?;
    notes.push(format!(
        "material `{material_name}`: neo-Hookean with rho = {density:e} kg/m³, E = {youngs:e} Pa, nu = {poisson}"
    ));

    let shape = body_property(body, "shape")
        .ok_or_else(|| LowerError::new(&body.name, "a `SoftBody` needs a `shape`"))?;
    let ExprKind::Call { callee, args } = &shape.kind else {
        return Err(LowerError::new(
            &body.name,
            "`shape` must be a `Box2D(size: …)` or `Box3D(size: …)` call",
        ));
    };
    let ExprKind::Ident(shape_name) = &callee.kind else {
        return Err(LowerError::new(&body.name, "`shape` must be a named shape"));
    };
    let spatial_dimensions = match shape_name.as_str() {
        "Box2D" => 2,
        "Box3D" => 3,
        other => {
            return Err(LowerError::new(
                &body.name,
                format!(
                    "shape `{other}` is not supported for a `SoftBody` yet (use `Box2D` or `Box3D`)"
                ),
            ));
        }
    };
    unique_arguments(args, &body.name)?;
    let size_expr = named_arg(args, "size").ok_or_else(|| {
        LowerError::new(
            &body.name,
            format!("`{shape_name}` needs a `size` argument"),
        )
    })?;
    let extents = length_extents(size_expr, spatial_dimensions, &body.name, "shape size")?;
    if extents.len() != spatial_dimensions {
        return Err(LowerError::new(
            &body.name,
            format!(
                "`size` of body `{}` has {} component(s) but `{shape_name}` needs {spatial_dimensions}",
                body.name,
                extents.len()
            ),
        ));
    }
    if extents.iter().any(|extent| *extent <= 0.0) {
        return Err(LowerError::new(
            &body.name,
            "the body size must be positive on every axis",
        ));
    }

    let position = body_property(body, "pos")
        .ok_or_else(|| LowerError::new(&body.name, "a `SoftBody` needs a `pos`"))?;
    let (centre, half_extents) = match shape_name.as_str() {
        "Box2D" => {
            let point = point_in(position, &body.name, "pos")?;
            let depth = extents[0].min(extents[1]);
            notes.push(format!(
                "body `{}`: `Box2D` is extruded out of plane to a slab depth of {depth:e} m (min of width and height)",
                body.name
            ));
            (
                [point[0], point[1], 0.0],
                [0.5 * extents[0], 0.5 * extents[1], 0.5 * depth],
            )
        }
        _ => {
            let point = point_in3d(position, &body.name, "pos")?;
            (
                point,
                [0.5 * extents[0], 0.5 * extents[1], 0.5 * extents[2]],
            )
        }
    };
    let low = [
        centre[0] - half_extents[0],
        centre[1] - half_extents[1],
        centre[2] - half_extents[2],
    ];
    let high = [
        centre[0] + half_extents[0],
        centre[1] + half_extents[1],
        centre[2] + half_extents[2],
    ];
    let min_extent = half_extents
        .iter()
        .map(|half| 2.0 * half)
        .fold(f64::INFINITY, f64::min);
    let spacing = match body_property(body, "spacing") {
        Some(expr) => length_in(expr, "", &body.name, "`spacing`")?,
        None => min_extent / MPM_PARTICLES_ACROSS,
    };
    if !(spacing.is_finite() && spacing > 0.0) {
        return Err(LowerError::new(
            &body.name,
            "the material-point spacing must be positive",
        ));
    }
    let max_stretch = match body_property(body, "max_stretch") {
        Some(expr) => {
            let ratio = dimensionless_in(expr, &body.name, "`max_stretch`")?;
            if !(ratio.is_finite() && ratio > 1.0) {
                return Err(LowerError::new(
                    &body.name,
                    "`max_stretch` must be a finite ratio greater than 1: it bounds the current \
                     particle axis in multiples of the material-point spacing",
                ));
            }
            Some(ratio)
        }
        None => None,
    };
    let mut particles = block(low, high, spacing, density).map_err(|error| {
        LowerError::new(
            &body.name,
            format!("cannot fill the body with material points: {error}"),
        )
    })?;
    notes.push(format!(
        "body `{}`: {} material points at {spacing:e} m spacing, mass {:.6e} kg",
        body.name,
        particles.len(),
        elasticity.density() * (high[0] - low[0]) * (high[1] - low[1]) * (high[2] - low[2])
    ));

    let yield_expr = body_property(body, "yield_stress").or_else(|| body_property(body, "sigma_y"));
    let hardening_expr = body_property(body, "hardening");
    let strength_expr = body_property(body, "fracture_strength")
        .or_else(|| body_property(body, "tensile_strength"))
        .or_else(|| body_property(body, "f_t"));
    let energy_expr = body_property(body, "fracture_energy").or_else(|| body_property(body, "G_c"));
    if hardening_expr.is_some() && yield_expr.is_none() {
        return Err(LowerError::new(
            &body.name,
            "`hardening` needs a `yield_stress` (J2 plasticity) declaration",
        ));
    }
    let fracture = if strength_expr.is_some() || energy_expr.is_some() {
        let strength_expr = strength_expr.ok_or_else(|| {
            LowerError::new(
                &body.name,
                "`fracture_strength` and `fracture_energy` must be declared together",
            )
        })?;
        let energy_expr = energy_expr.ok_or_else(|| {
            LowerError::new(
                &body.name,
                "`fracture_strength` and `fracture_energy` must be declared together",
            )
        })?;
        let tensile_strength =
            quantity_in(strength_expr, None, "Pa", &body.name, "`fracture_strength`")?;
        let fracture_energy =
            quantity_in(energy_expr, None, "J/m^2", &body.name, "`fracture_energy`")?;
        let band_expr = body_property(body, "fracture_band")
            .or_else(|| body_property(body, "crack_band"))
            .or_else(|| body_property(body, "band_width"));
        let band_width = match band_expr {
            Some(expr) => quantity_in(expr, None, "m", &body.name, "`fracture_band`")?,
            None => MPM_CRACK_LAYERS * spacing,
        };
        FractureParams::new(tensile_strength, fracture_energy, band_width, youngs).map_err(
            |error| {
                LowerError::new(
                    &body.name,
                    format!("cannot build the scalar damage model: {error}"),
                )
            },
        )?;
        Some((tensile_strength, fracture_energy, band_width))
    } else {
        None
    };
    let model = if let Some(expr) = yield_expr {
        let yield_stress = quantity_in(expr, None, "Pa", &body.name, "`yield_stress`")?;
        let hardening = match hardening_expr {
            Some(expr) => quantity_in(expr, None, "Pa", &body.name, "`hardening`")?,
            None => 0.0,
        };
        J2Plasticity::new(elasticity, yield_stress, hardening).map_err(|error| {
            LowerError::new(
                &body.name,
                format!("cannot build the J2 plastic model: {error}"),
            )
        })?;
        if let Some((tensile_strength, fracture_energy, band_width)) = fracture {
            notes.push(format!(
                "plastic-damage: J2 yield with sigma_y = {yield_stress:e} Pa and isotropic \
                 hardening H = {hardening:e} Pa, degraded by scalar tensile damage with \
                 f_t = {tensile_strength:e} Pa, G_c = {fracture_energy:e} J/m² and a \
                 crack-band width of {band_width:e} m"
            ));
            MpmModel::PlasticDamage {
                yield_stress,
                hardening,
                tensile_strength,
                fracture_energy,
                band_width,
            }
        } else {
            notes.push(format!(
                "plasticity: J2 yield with sigma_y = {yield_stress:e} Pa and isotropic hardening \
                 H = {hardening:e} Pa"
            ));
            MpmModel::Plastic {
                yield_stress,
                hardening,
            }
        }
    } else if let Some((tensile_strength, fracture_energy, band_width)) = fracture {
        notes.push(format!(
            "damage: scalar tensile damage with f_t = {tensile_strength:e} Pa, \
             G_c = {fracture_energy:e} J/m² and a crack-band width of {band_width:e} m"
        ));
        MpmModel::Damage {
            tensile_strength,
            fracture_energy,
            band_width,
        }
    } else {
        MpmModel::Elastic
    };

    let body_volume = (high[0] - low[0]) * (high[1] - low[1]) * (high[2] - low[2]);
    let fluid = match body_property(body, "fluid") {
        Some(expr) => Some(lower_mpm_fluid(expr, &materials, &body.name, body_volume)?),
        None => None,
    };

    let resample = match max_stretch {
        Some(ratio) => {
            if model != MpmModel::Elastic || fluid.is_some() {
                return Err(LowerError::new(
                    &body.name,
                    "`max_stretch` resampling is only supported for an elastic `SoftBody` without \
                     fluid coupling yet (it cannot be combined with J2 plasticity, scalar damage \
                     or `fluid`)",
                ));
            }
            let resolution = ratio * spacing;
            let config = ResampleConfig::new(resolution).map_err(|error| {
                LowerError::new(
                    &body.name,
                    format!("cannot configure `max_stretch` resampling: {error}"),
                )
            })?;
            notes.push(format!(
                "resampling: particles split when their current axis (V0)^(1/3) λ_max(F) exceeds \
                 {ratio}× spacing = {resolution:e} m (up to {} split levels, {} particle cap)",
                config.max_split_depth, config.max_particles
            ));
            Some(config)
        }
        None => None,
    };

    let grip_expr =
        body_property(body, "grip_velocity").or_else(|| body_property(body, "pull_velocity"));
    let axis_expr = body_property(body, "load_axis");
    let (grips, load_axis) = match (grip_expr, axis_expr) {
        (Some(expr), axis_expr) => {
            if model == MpmModel::Elastic {
                return Err(LowerError::new(
                    &body.name,
                    "`grip_velocity` needs a plasticity (`yield_stress`) or damage \
                     (`fracture_strength`) declaration",
                ));
            }
            let velocity = quantity_in(expr, None, "m/s", &body.name, "`grip_velocity`")?;
            if !(velocity.is_finite() && velocity != 0.0) {
                return Err(LowerError::new(
                    &body.name,
                    "`grip_velocity` must be a finite non-zero speed",
                ));
            }
            let axis = match axis_expr {
                Some(expr) => load_axis_in(expr, &body.name)?,
                None => (0..3)
                    .max_by(|left, right| {
                        half_extents[*left]
                            .total_cmp(&half_extents[*right])
                            .then(right.cmp(left))
                    })
                    .unwrap_or(0),
            };
            let along_axis = [high[0] - low[0], high[1] - low[1], high[2] - low[2]][axis];
            if along_axis <= 2.0 * spacing {
                return Err(LowerError::new(
                    &body.name,
                    format!(
                        "the body is too thin along the loading axis for grips: its extent is \
                         {along_axis:e} m, needs more than {:.2e} m",
                        2.0 * spacing
                    ),
                ));
            }
            notes.push(format!(
                "loading: end layers at `{}` move apart at {velocity:e} m/s (left -, right +); \
                 the gauge between the grips spans {:.6} m",
                ["x", "y", "z"][axis],
                high[axis] - low[axis] - 2.0 * spacing
            ));
            (
                Some(Grips {
                    low_x: low[axis] + spacing,
                    high_x: high[axis] - spacing,
                    left_velocity: -velocity,
                    right_velocity: velocity,
                }),
                Some(axis),
            )
        }
        (None, Some(_)) => {
            return Err(LowerError::new(
                &body.name,
                "`load_axis` needs a `grip_velocity` declaration",
            ));
        }
        (None, None) => (None, None),
    };

    let gravity = match body_property(body, "gravity") {
        Some(expr) if shape_name == "Box2D" => {
            let value = vector_in(expr, None, "m/s^2", &body.name, "`gravity`")?;
            [value[0], value[1], 0.0]
        }
        Some(expr) => vector3_in(expr, None, "m/s^2", &body.name, "`gravity`")?,
        None => [0.0, 0.0, 0.0],
    };
    let velocity = match body_property(body, "vel") {
        Some(expr) if shape_name == "Box2D" => {
            let value = vector_in(expr, None, "m/s", &body.name, "`vel`")?;
            [value[0], value[1], 0.0]
        }
        Some(expr) => vector3_in(expr, None, "m/s", &body.name, "`vel`")?,
        None => [0.0, 0.0, 0.0],
    };
    for particle in &mut particles {
        particle.velocity = velocity;
    }

    let wall = soft_body_wall(domain)?;
    if fluid.is_some() && wall != Wall::Open {
        return Err(LowerError::new(
            &domain.name,
            "`boundary` is not supported for a `SoftBody` coupled to a `fluid` yet",
        ));
    }
    // The box and cell range are read by the same parsers as every other path.
    let mut domain = domain.clone();
    domain.attributes.retain(|found| found.name != "boundary");
    let domain = &domain;
    let extruded = domain.ty.name == "Volume2D";
    let (mut origin, mut extent, cell_min, cell_max) = match domain.ty.name.as_str() {
        "Volume2D" => {
            let geometry = domain_geometry(domain)?;
            let depth = high[2] - low[2];
            (
                [geometry.x0, geometry.y0, -0.5 * depth],
                [geometry.x1 - geometry.x0, geometry.y1 - geometry.y0, depth],
                geometry.cell_min,
                geometry.cell_max,
            )
        }
        "Volume3D" => {
            let geometry = domain_geometry3d(domain)?;
            (
                geometry.origin,
                geometry.extent,
                geometry.cell_min,
                geometry.cell_max,
            )
        }
        other => {
            return Err(LowerError::new(
                &domain.name,
                format!("domain type `{other}` is not supported for MPM yet"),
            ));
        }
    };
    let cell = spacing.clamp(cell_min, cell_max);
    let mut cell_counts = match cells {
        Some(count) => [count, count, count],
        None => [
            (extent[0] / cell).round().max(1.0) as usize,
            (extent[1] / cell).round().max(1.0) as usize,
            (extent[2] / cell).round().max(1.0) as usize,
        ],
    };
    if extruded {
        let margin = SLAB_MARGIN_CELLS as f64 * extent[2] / cell_counts[2] as f64;
        origin[2] -= margin;
        extent[2] += 2.0 * margin;
        cell_counts[2] += 2 * SLAB_MARGIN_CELLS;
    }
    let grid = Grid3D::new(
        origin[0],
        origin[1],
        origin[2],
        origin[0] + extent[0],
        origin[1] + extent[1],
        origin[2] + extent[2],
        cell_counts[0],
        cell_counts[1],
        cell_counts[2],
    )
    .map_err(|error| {
        LowerError::new(
            &domain.name,
            format!("cannot build the MPM background grid: {error}"),
        )
    })?;

    if let Some((tensile_strength, fracture_energy, band_width)) = fracture {
        let scale = spacing.max(grid.dx()).max(grid.dy()).max(grid.dz());
        notes.extend(fracture_warnings(
            tensile_strength,
            fracture_energy,
            band_width,
            youngs,
            scale,
        ));
    }

    let (duration, cfl, solve_notes, surrogate) =
        lower_solve(solve, &domain.name, Some(&body.name))?;
    notes.extend(solve_notes);
    if let Some(clause) = &surrogate {
        notes.push(format!(
            "surrogate `{}`: the learned operator covers 32x32 2D thermal solves only \
             (Neumann conduction or periodic uniform advection); \
             this MPM soft-body solve falls back to the FVM reference",
            clause.target
        ));
    }
    let dt = MpmRunConfig::stable_dt(&grid, &elasticity, &particles, cfl.max_courant);
    if !(dt.is_finite() && dt > 0.0) {
        return Err(LowerError::new(
            &body.name,
            "the MPM stability limit did not produce a positive time step",
        ));
    }
    notes.push(format!(
        "timestep: {dt:e} s from the MPM wave-speed limit at max_courant {}",
        cfl.max_courant
    ));
    if let Some(fluid) = &fluid {
        notes.push(format!(
            "coupled: body `{}` exchanges momentum with fluid `{}` (rho = {:e} kg/m³, mu = {:e} Pa·s) \
             on the same 3D grid; effective sphere radius {:e} m, Schiller–Naumann drag",
            body.name, fluid.name, fluid.density, fluid.dynamic_viscosity, fluid.effective_radius
        ));
    } else if matches!(
        model,
        MpmModel::Damage { .. } | MpmModel::PlasticDamage { .. }
    ) {
        notes.push(
            "not coupled: the MPM body is not coupled to a fluid solve; scalar damage is integrated"
                .to_string(),
        );
    } else {
        notes.push(
            "not coupled: the MPM body is not coupled to a fluid solve, and damage is off \
             (no damage declaration is integrated on this path)"
                .to_string(),
        );
    }
    if ignored_laws > 0 || ignored_couples > 0 {
        notes.push(format!(
            "laws ({ignored_laws}) and couples ({ignored_couples}) are not integrated on the MPM path"
        ));
    }

    let mut config = MpmRunConfig::new(dt);
    config.gravity = gravity;
    config.walls = Walls {
        left: wall,
        right: wall,
        bottom: wall,
        top: wall,
        ..Walls::open()
    };
    if !extruded {
        (config.walls.back, config.walls.front) = (wall, wall);
    }

    let mass = elasticity.density() * (high[0] - low[0]) * (high[1] - low[1]) * (high[2] - low[2]);
    Ok(Config::Mpm(Box::new(MpmCase {
        grid,
        material: elasticity,
        model,
        particles,
        spacing,
        config,
        resample,
        grips,
        load_axis,
        duration,
        body_name: body.name.clone(),
        material_name: material_name.to_string(),
        mass,
        fluid,
        notes,
    })))
}

/// Reasons why a crack of a soft body would not cost its fracture energy, with
/// `scale` the larger of the material-point spacing and the grid cell.
fn fracture_warnings(
    tensile_strength: f64,
    fracture_energy: f64,
    band_width: f64,
    youngs: f64,
    scale: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if band_width < 3.0 * scale * (1.0 - 1e-9) {
        warnings.push(format!(
            "warning: the crack band of {band_width:e} m is less than three times the spacing or \
             grid cell of {scale:e} m, so a crack may dissipate up to {:.1} times G_c",
            1.0 + 2.0 * scale / band_width
        ));
    }
    let widest = 2.0 * youngs * fracture_energy / (tensile_strength * tensile_strength);
    if band_width >= widest {
        warnings.push(format!(
            "warning: a crack band of {band_width:e} m stores more energy at the tensile strength \
             than G_c, so a crack dissipates {:.1} times G_c; `fracture_band` must be below \
             2 E G_c / f_t² = {widest:e} m, with a `spacing` that resolves it",
            band_width / widest
        ));
    }
    let opening = 2.0 * fracture_energy / tensile_strength;
    if opening > 1.6 * scale {
        warnings.push(format!(
            "warning: a crack opens by 2 G_c / f_t = {opening:e} m before it carries no stress, \
             more than 1.6 times the spacing or grid cell of {scale:e} m: material points may \
             lose contact first, so a crack can dissipate less than G_c"
        ));
    }
    warnings
}

/// The wall a `boundary` attribute puts on the faces of a soft body's domain.
fn soft_body_wall(domain: &Domain) -> Result<Wall, LowerError> {
    let Some(attribute) = domain.attributes.iter().find(|a| a.name == "boundary") else {
        return Ok(Wall::Open);
    };
    match &attribute.value.kind {
        ExprKind::Ident(name) if name == "free_slip" => Ok(Wall::FreeSlip),
        ExprKind::Ident(name) if name == "no_slip" => Ok(Wall::NoSlip),
        _ => Err(LowerError::new(
            &domain.name,
            "`boundary` must be `free_slip` or `no_slip` for a `SoftBody`; leave it out for open faces",
        )),
    }
}

/// Lowers a `fluid: <material>` body property to an [`MpmFluid`].
///
/// The referenced material supplies the fluid's density (`rho`/`rho0`) and
/// dynamic viscosity (`mu`/`viscosity`). The body's volume `V` sets the
/// effective sphere radius `a = (3V / 4π)^(1/3)` used by the drag closure.
/// Properties the MPM path reads from a `SoftBody` material. Each group is one
/// quantity under its accepted spellings.
const SOFT_MATERIAL_PROPERTIES: [&[&str]; 3] = [
    &["rho", "rho0"],
    &["E", "youngs", "youngs_modulus"],
    &["nu", "poisson", "poisson_ratio"],
];

/// Thermal and flow properties of a material shared with another solver. They
/// have no effect on the mechanics, so they are reported rather than refused.
const NON_MECHANICAL_PROPERTIES: [&str; 8] = [
    "cp",
    "k",
    "beta",
    "alpha",
    "T_ref",
    "mu",
    "viscosity",
    "dynamic_viscosity",
];

/// Properties the MPM path reads from a `SoftBody`, grouped the same way.
const SOFT_BODY_PROPERTIES: [&[&str]; 14] = [
    &["shape"],
    &["pos"],
    &["vel"],
    &["gravity"],
    &["spacing"],
    &["max_stretch"],
    &["yield_stress", "sigma_y"],
    &["hardening"],
    &["fracture_strength", "tensile_strength", "f_t"],
    &["fracture_energy", "G_c"],
    &["fracture_band", "crack_band", "band_width"],
    &["fluid"],
    &["grip_velocity", "pull_velocity"],
    &["load_axis"],
];

/// Descriptive body properties with no physical meaning.
const TEXT_PROPERTIES: [&str; 6] = ["title", "label", "name", "description", "units", "formula"];

/// Rejects a second spelling of a quantity already read, which would otherwise
/// be dropped in favour of the first. Returns whether `name` is known at all.
fn claim_property<'a>(
    name: &'a str,
    groups: &[&[&str]],
    seen: &mut Vec<(usize, &'a str)>,
    declaration: &str,
) -> Result<bool, LowerError> {
    let Some(group) = groups.iter().position(|names| names.contains(&name)) else {
        return Ok(false);
    };
    if let Some((_, first)) = seen.iter().find(|(found, _)| *found == group) {
        return Err(LowerError::new(
            declaration,
            format!("`{first}` and `{name}` declare the same property; keep one"),
        ));
    }
    seen.push((group, name));
    Ok(true)
}

/// A misspelt modulus must not turn into the default one.
fn check_soft_material(material: &AstMaterial, notes: &mut Vec<String>) -> Result<(), LowerError> {
    let mut seen = Vec::new();
    for entry in &material.entries {
        let name = entry.name.as_str();
        if claim_property(name, &SOFT_MATERIAL_PROPERTIES, &mut seen, &material.name)? {
            continue;
        }
        if NON_MECHANICAL_PROPERTIES.contains(&name) {
            notes.push(format!(
                "material `{}`: `{name}` is not used by the MPM solve",
                material.name
            ));
            continue;
        }
        return Err(LowerError::new(
            &material.name,
            format!(
                "property `{name}` is not used by an MPM material (it reads `rho`, `E` and `nu`; \
                 yield and fracture properties go on the `SoftBody`)"
            ),
        ));
    }
    Ok(())
}

fn check_soft_body(body: &Body) -> Result<(), LowerError> {
    let mut seen = Vec::new();
    for member in &body.entries {
        let Member::Property(property) = member else {
            continue;
        };
        let name = property.name.as_str();
        if !claim_property(name, &SOFT_BODY_PROPERTIES, &mut seen, &body.name)?
            && !TEXT_PROPERTIES.contains(&name)
        {
            return Err(LowerError::new(
                &body.name,
                format!("body property `{name}` is not supported on a `SoftBody`"),
            ));
        }
    }
    Ok(())
}

fn lower_mpm_fluid(
    expr: &Expr,
    materials: &[&AstMaterial],
    body_name: &str,
    body_volume: f64,
) -> Result<MpmFluid, LowerError> {
    let ExprKind::Ident(fluid_name) = &expr.kind else {
        return Err(LowerError::new(
            body_name,
            "`fluid` must name a material declaration, as in `fluid: Water`",
        ));
    };
    let material = materials
        .iter()
        .copied()
        .find(|material| material.name == *fluid_name)
        .ok_or_else(|| {
            LowerError::new(
                body_name,
                format!("`fluid` names unknown material `{fluid_name}`"),
            )
        })?;
    let density_expr = binding(material, &["rho", "rho0"]).ok_or_else(|| {
        LowerError::new(
            fluid_name,
            "a coupled fluid needs a density, e.g. `rho: 1000<kg/m³>`",
        )
    })?;
    let density = quantity_in(density_expr, None, "kg/m^3", fluid_name, "`rho`")?;
    let viscosity_expr =
        binding(material, &["mu", "dynamic_viscosity", "viscosity"]).ok_or_else(|| {
            LowerError::new(
                fluid_name,
                "a coupled fluid needs a dynamic viscosity, e.g. `mu: 1.0e-3<Pa*s>`",
            )
        })?;
    let dynamic_viscosity = quantity_in(viscosity_expr, None, "Pa*s", fluid_name, "`mu`")?;
    if !(density.is_finite() && density > 0.0) {
        return Err(LowerError::new(
            fluid_name,
            "the fluid density must be positive and finite",
        ));
    }
    if !(dynamic_viscosity.is_finite() && dynamic_viscosity > 0.0) {
        return Err(LowerError::new(
            fluid_name,
            "the fluid dynamic viscosity must be positive and finite",
        ));
    }
    let effective_radius = (3.0 * body_volume / (4.0 * std::f64::consts::PI)).cbrt();
    if !(effective_radius.is_finite() && effective_radius > 0.0) {
        return Err(LowerError::new(
            body_name,
            "the body volume must be positive to derive an effective radius",
        ));
    }
    Ok(MpmFluid {
        name: fluid_name.clone(),
        density,
        dynamic_viscosity,
        effective_radius,
    })
}

fn binding<'a>(material: &'a AstMaterial, names: &[&str]) -> Option<&'a Expr> {
    material
        .entries
        .iter()
        .find(|entry| names.contains(&entry.name.as_str()))
        .map(|entry| &entry.value)
}

fn length_extents(
    expr: &Expr,
    dimensions: usize,
    declaration: &str,
    what: &str,
) -> Result<Vec<f64>, LowerError> {
    let is_vector = matches!(&expr.kind, ExprKind::Tuple(_))
        || matches!(&expr.kind, ExprKind::Quantity { value, .. } if matches!(&value.kind, ExprKind::Tuple(_)));
    if is_vector {
        return if dimensions == 2 {
            vector_in(expr, None, "m", declaration, what).map(|value| value.to_vec())
        } else {
            vector3_in(expr, None, "m", declaration, what).map(|value| value.to_vec())
        };
    }
    let value = length_in(expr, "", declaration, what)?;
    Ok(vec![value; dimensions])
}

fn body_property<'a>(body: &'a Body, name: &str) -> Option<&'a Expr> {
    body.entries.iter().find_map(|entry| match entry {
        Member::Property(found) if found.name == name => Some(&found.value),
        _ => None,
    })
}

fn load_axis_in(expr: &Expr, declaration: &str) -> Result<usize, LowerError> {
    match &expr.kind {
        ExprKind::Ident(name) => match name.as_str() {
            "x" => Ok(0),
            "y" => Ok(1),
            "z" => Ok(2),
            other => Err(LowerError::new(
                declaration,
                format!("`load_axis` must be `x`, `y` or `z`, not `{other}`"),
            )),
        },
        _ => Err(LowerError::new(
            declaration,
            "`load_axis` must be `x`, `y` or `z`",
        )),
    }
}

/// No named input should silently override another or depend on source order.
fn unique_arguments(args: &[Argument], declaration: &str) -> Result<(), LowerError> {
    let mut seen = std::collections::BTreeSet::new();
    for arg in args {
        if let Argument::Named { name, .. } = arg
            && !seen.insert(name)
        {
            return Err(LowerError::new(
                declaration,
                format!("duplicate argument `{name}`"),
            ));
        }
    }
    Ok(())
}

fn named_arg<'a>(args: &'a [Argument], name: &str) -> Option<&'a Expr> {
    args.iter().find_map(|argument| match argument {
        Argument::Named { name: found, value } if found == name => Some(value),
        _ => None,
    })
}

fn dimensionless_in(expr: &Expr, declaration: &str, what: &str) -> Result<f64, LowerError> {
    quantity_in(expr, Some("1"), "1", declaration, what)
}

fn lower_thermal(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    let mut domain: Option<&Domain> = None;
    let mut materials: Vec<&physis_syntax::ast::Material> = Vec::new();
    let mut fields: Vec<&Field> = Vec::new();
    let mut bodies: Vec<&Body> = Vec::new();
    let mut laws: Vec<&Law> = Vec::new();
    let mut couples: Vec<&Couple> = Vec::new();
    let mut solves: Vec<&Solve> = Vec::new();

    for item in items {
        match item {
            Item::Domain(found) => {
                if domain.replace(found).is_some() {
                    return Err(LowerError::new(
                        &found.name,
                        "multiple domains are not supported yet",
                    ));
                }
            }
            Item::Material(found) => materials.push(found),
            Item::Field(found) => fields.push(found),
            Item::Body(found) => bodies.push(found),
            Item::Law(found) => laws.push(found),
            Item::Couple(found) => couples.push(found),
            Item::Solve(found) => solves.push(found),
            Item::Species(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "species declarations are not supported yet",
                ));
            }
            Item::Population(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "population declarations are not supported yet",
                ));
            }
            Item::Reaction(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "reaction declarations are not supported yet",
                ));
            }
            Item::Function(_) | Item::Experiment(_) | Item::Block(_) => {}
        }
    }

    let domain = domain.ok_or_else(|| LowerError::new("module", "a `domain` is required"))?;
    let solve = *solves
        .first()
        .ok_or_else(|| LowerError::new("module", "a `solve` block is required"))?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }
    if couples.len() > 1 {
        return Err(LowerError::new(
            &couples[1].name,
            "multiple `couple` blocks are not supported yet",
        ));
    }

    let body = *bodies
        .first()
        .ok_or_else(|| LowerError::new("module", "a `body` is required"))?;
    if bodies.len() > 1 {
        return Err(LowerError::new(
            &bodies[1].name,
            "multiple bodies are not supported yet",
        ));
    }

    let geometry = domain_geometry(domain)?;
    if geometry.inflow.is_some() {
        return Err(LowerError::new(
            &domain.name,
            "an `inflow` boundary is only supported for a body-less momentum module \
             (the coupled body–flow path keeps its no-slip tank)",
        ));
    }
    let body_shape = body_geometry(body)?;
    let coupled = resolves_momentum(&laws, &fields);
    let couple = couples.first().ok_or_else(|| {
        LowerError::new(
            &body.name,
            "a `couple` declaration is required for the body interface",
        )
    })?;
    let traction = declared_traction(couple)?;
    let traction_force = integrated_traction_force(&traction, body_shape.radius);
    let released = body_shape.released() || traction_force.is_some_and(|force| force != [0.0, 0.0]);

    let mut notes = if !coupled {
        vec![format!(
            "body `{}`: rigid-body motion (translation/rotation through the grid) is not \
             integrated; the body stays at its initial position",
            body.name
        )]
    } else if let Some(force) = traction_force.filter(|force| *force != [0.0, 0.0]) {
        vec![format!(
            "body `{}`: the declared interface traction {:?} Pa releases translation and rotation \
             through the grid; integrated over the {:.4} m surface it is a force of {:?} N",
            body.name,
            traction.declared().unwrap_or([0.0, 0.0]),
            std::f64::consts::TAU * body_shape.radius,
            force
        )]
    } else if !released {
        vec![format!(
            "body `{}`: no gravity, velocity or angular velocity is declared, so the body is \
             held at its initial position and the interface traction does not move it",
            body.name
        )]
    } else if body_shape.gravity == [0.0, 0.0] {
        vec![format!(
            "body `{}`: no gravity is declared, so the declared initial velocity {:?} m/s and \
             angular velocity {} rad/s release translation and rotation through the grid, \
             integrated from the immersed-interface traction",
            body.name, body_shape.velocity, body_shape.angular_velocity
        )]
    } else {
        vec![format!(
            "body `{}`: translation and rotation through the grid are integrated from the \
             immersed-interface traction and the body's net weight (initial omega = {} rad/s)",
            body.name, body_shape.angular_velocity
        )]
    };
    if coupled && body_shape.gravity != [0.0, 0.0] {
        notes.push(format!(
            "body `{}`: gravity {:?} m/s² acts on the solid; the net weight uses the solid \
             density and the displaced fluid density",
            body.name, body_shape.gravity
        ));
    }
    if coupled && released {
        notes.push(format!(
            "body `{}`: the tank walls confine the body (inelastic contact), so a settling body \
             comes to rest on the floor instead of leaving the domain",
            body.name
        ));
    }

    let grid = choose_grid(domain, &geometry, &body_shape, cells, coupled)?;
    let sphere = Region::disk(&grid, body_shape.centre, body_shape.radius);
    if sphere.is_empty() {
        return Err(LowerError::new(
            &body.name,
            format!(
                "the body covers no cell of the {}x{} grid chosen from the adaptive range",
                grid.nx(),
                grid.ny()
            ),
        ));
    }
    let fluid = sphere.complement();

    // Classify laws. Energy laws carry the temperature fields; a momentum law
    // is integrated as incompressible flow when one is declared.
    let mut fluid_law: Option<&Law> = None;
    let mut solid_law: Option<&Law> = None;
    let mut fluid_temperature: Option<&Field> = None;
    let mut solid_temperature: Option<&Field> = None;
    let mut momentum_law: Option<&Law> = None;

    let body_field_names: Vec<&str> = body
        .entries
        .iter()
        .filter_map(|member| match member {
            Member::Field(field) => Some(field.name.as_str()),
            Member::Property(_) => None,
        })
        .collect();

    for law in &laws {
        if law.conserves.iter().any(|quantity| quantity == "energy") {
            let mut derived = Vec::new();
            for statement in &law.body {
                visit_stmt(statement, &mut |expr| {
                    collect_time_derivative(expr, &mut derived);
                });
            }
            if derived.len() != 1 {
                return Err(LowerError::new(
                    &law.name,
                    "an energy law must evolve exactly one temperature field",
                ));
            }
            let name = &derived[0];
            if body_field_names.iter().any(|candidate| candidate == name) {
                if solid_law.is_some() {
                    return Err(LowerError::new(
                        &law.name,
                        "multiple solid thermal laws are not supported yet",
                    ));
                }
                let field = body
                    .entries
                    .iter()
                    .find_map(|member| match member {
                        Member::Field(field) if &field.name == name => Some(field),
                        _ => None,
                    })
                    .expect("the field name came from the body");
                check_solid_domain(law, &body.name)?;
                solid_law = Some(law);
                solid_temperature = Some(field);
            } else {
                if fluid_law.is_some() {
                    return Err(LowerError::new(
                        &law.name,
                        "multiple fluid thermal laws are not supported yet",
                    ));
                }
                let field = fields
                    .iter()
                    .find(|field| &field.name == name)
                    .ok_or_else(|| {
                        LowerError::new(
                            &law.name,
                            format!("temperature field `{name}` is not declared"),
                        )
                    })?;
                check_fluid_domain(law, &domain.name, &body.name)?;
                fluid_law = Some(law);
                fluid_temperature = Some(*field);
            }
        } else if is_momentum_law(law, &fields) {
            if momentum_law.is_some() {
                return Err(LowerError::new(
                    &law.name,
                    "multiple momentum laws are not supported yet",
                ));
            }
            check_fluid_domain(law, &domain.name, &body.name)?;
            momentum_law = Some(law);
        } else {
            let quantity = law.conserves.first().map_or("nothing", String::as_str);
            return Err(LowerError::new(
                &law.name,
                format!("conserving `{quantity}` is not supported yet"),
            ));
        }
    }

    let (fluid_law, fluid_temperature) = fluid_law
        .zip(fluid_temperature)
        .ok_or_else(|| LowerError::new("module", "a fluid thermal `law` is required"))?;
    let (solid_law, solid_temperature) = solid_law.zip(solid_temperature).ok_or_else(|| {
        LowerError::new(
            &body.name,
            "a thermal law over the body is required (not supported yet otherwise)",
        )
    })?;

    let velocity = velocity_field(&fields, &domain.name)?;
    let velocity_name = fields
        .iter()
        .find(|field| field.ty.name == "Vector")
        .map(|field| field.name.as_str());
    let fluid_binding = check_energy_law(
        fluid_law,
        fluid_temperature,
        None,
        velocity_name,
        coupled || velocity != [0.0; 2],
        items,
    )?;
    let solid_binding =
        check_energy_law(solid_law, solid_temperature, Some(body), None, false, items)?;
    check_couple(
        couple,
        domain,
        body,
        fluid_binding,
        solid_binding,
        velocity_name,
        momentum_law
            .and_then(momentum_stress_binding)
            .unwrap_or("sigma"),
    )?;
    if coupled {
        let motion = if released {
            "driving the body's translation and rotation"
        } else {
            "though the body is held because neither gravity nor a velocity is declared"
        };
        match &traction {
            CoupleTraction::Constant(declared) => {
                let force = integrated_traction_force(&traction, body_shape.radius)
                    .unwrap_or([0.0, 0.0]);
                notes.push(format!(
                    "couple `{}`: temperature continuity is realised by the piecewise material \
                     properties; the declared uniform interface traction ({:?}, {:?}) Pa is \
                     integrated over the body surface as a force of ({:?}, {:?}) N, and the \
                     Brinkman penalization force and torque remain the fluid's no-slip reaction, \
                     {motion}",
                    couple.name, declared[0], declared[1], force[0], force[1]
                ));
            }
            _ => notes.push(format!(
                "couple `{}`: temperature continuity is realised by the piecewise material properties; \
                 the interface traction is integrated from the Brinkman penalization force and torque, \
                 {motion}",
                couple.name
            )),
        }
    } else {
        notes.push(format!(
            "couple `{}`: temperature continuity is realised by the piecewise material properties; \
             interface traction/torque and body motion are not integrated",
            couple.name
        ));
    }

    let fluid_material = build_material(&materials, fluid_binding, MaterialRole::Fluid, None)?;
    let solid_material = build_material(
        &materials,
        solid_binding,
        MaterialRole::Solid,
        Some(fluid_material.reference_temperature()),
    )?;

    let buoyant = if let Some(law) = momentum_law
        && coupled
    {
        check_momentum_law(
            law,
            fluid_binding,
            velocity_name,
            &fluid_temperature.name,
            &fields,
        )?
    } else {
        None
    };
    let boussinesq = buoyant.as_ref().map(|_| BoussinesqDensity {
        rho0: fluid_material.density(),
        beta: fluid_material.thermal_expansion(),
        t_ref: fluid_material.reference_temperature(),
    });
    append_constitutive_notes(
        &mut notes,
        &materials,
        fluid_binding.name,
        &fluid_temperature.name,
        fluid_material.reference_temperature(),
        boussinesq,
    )?;
    append_constitutive_notes(
        &mut notes,
        &materials,
        solid_binding.name,
        &solid_temperature.name,
        solid_material.reference_temperature(),
        None,
    )?;

    let water_temperature = initial_scalar(fluid_temperature, &domain.name)?;
    let sphere_temperature = initial_scalar(solid_temperature, &body.name)?;

    let mut temperature = Scalar2D::constant(
        grid.clone(),
        physis_discir::Location::Cell,
        water_temperature,
    );
    for (i, j) in sphere.cells() {
        temperature.set_value(i, j, sphere_temperature);
    }

    let mut capacity = HeatCapacity::zeroed(&grid);
    capacity.assign(&sphere, &solid_material);
    capacity.assign(&fluid, &fluid_material);

    let mut conductivity = Scalar2D::cell(grid.clone());
    for (i, j) in fluid.cells() {
        conductivity.set_value(i, j, fluid_material.conductivity());
    }
    for (i, j) in sphere.cells() {
        conductivity.set_value(i, j, solid_material.conductivity());
    }

    let mut diffusivity = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let heat_capacity = capacity.at(i as isize, j as isize);
        let value = conductivity.value(i as isize, j as isize) / heat_capacity;
        diffusivity.set_value(i, j, value);
    }

    if velocity != [0.0, 0.0] && momentum_law.is_none() {
        // One velocity on every face carries `rho cp T` straight through the
        // body. Where the two phases differ that creates and destroys heat, so
        // only a thermally uniform domain can be advected this way.
        let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs());
        if !(same(
            fluid_material.density() * fluid_material.heat_capacity(),
            solid_material.density() * solid_material.heat_capacity(),
        ) && same(fluid_material.conductivity(), solid_material.conductivity()))
        {
            return Err(LowerError::new(
                velocity_name.unwrap_or(&domain.name),
                format!(
                    "a uniform velocity would flow through body `{}`, whose thermal properties differ from the fluid's; add a momentum law to solve the flow around it, or set the velocity to zero",
                    body.name
                ),
            ));
        }
        notes.push(format!(
            "advection uses the fixed initial velocity ({velocity:?} m/s); it is not updated by the momentum law"
        ));
    }

    let (duration, cfl, solve_notes, surrogate) =
        lower_solve(solve, &domain.name, Some(&body.name))?;
    notes.extend(solve_notes);

    // Fields that neither phase evolves are carried but not used; say so.
    for field in &fields {
        if field.name != fluid_temperature.name && Some(field.name.as_str()) != velocity_name {
            if momentum_law.is_some()
                && field.ty.name == "Scalar"
                && field.ty.marker.as_deref() == Some("Cell")
            {
                notes.push(format!(
                    "field `{}`: its initial value is not used; the pressure is the \
                     projection potential (zero-mean gauge)",
                    field.name
                ));
            } else {
                notes.push(format!(
                    "field `{}` is not used by the thermal solve",
                    field.name
                ));
            }
        }
    }

    let mass = grid.volume()
        * (sphere.count() as f64 * solid_material.density()
            + fluid.count() as f64 * fluid_material.density());
    notes.push(
        "mass: the flow transports no mass through the closed tank; the material mass total is constant"
            .to_string(),
    );

    if let Some(momentum_law) = momentum_law {
        let mut gravity_source = "";
        let buoyancy = match buoyant {
            Some(BuoyantForce { gravity }) => {
                let declared = gravity
                    .map(|expr| vector_in(expr, None, "m/s^2", &momentum_law.name, "`g`"))
                    .transpose()?;
                let (gravity, source) = buoyancy_gravity(
                    declared,
                    body_property(body, "gravity").map(|_| body_shape.gravity),
                    STANDARD_GRAVITY,
                    &momentum_law.name,
                )?;
                gravity_source = source;
                Some(Buoyancy::new(
                    gravity,
                    fluid_material.thermal_expansion(),
                    fluid_material.reference_temperature(),
                ))
            }
            None => None,
        };
        notes.push(format!(
            "law `{}`: incompressible momentum{}, Brinkman no-slip on `{}` and a \
             pressure projection is integrated on the staggered grid",
            momentum_law.name,
            if buoyancy.is_some() {
                " with buoyancy"
            } else {
                ""
            },
            body.name
        ));
        match &buoyancy {
            Some(buoyancy) => notes.push(format!(
                "buoyancy: Boussinesq -beta (T - T_ref) g with beta {:e} 1/K, T_ref {:?} K, \
                 g {:?} m/s² ({gravity_source})",
                buoyancy.beta, buoyancy.t_ref, buoyancy.gravity
            )),
            None => notes.push(
                "buoyancy: the momentum law does not read the temperature field, so no buoyant \
                 force is applied"
                    .to_string(),
            ),
        }
        notes.push(format!(
            "immersed no-slip: Brinkman penalty time {:e} s on the faces touching the body",
            BRINKMAN_PENALTY_TIME
        ));
        notes.push(
            "operator split per step: momentum prediction (advection, viscosity, buoyancy) -> \
             Brinkman penalization -> pressure projection -> energy advection–diffusion with the \
             projected velocity"
                .to_string(),
        );
        notes.push(format!(
            "grid: the coupled flow path resolves the body with {FLOW_BODY_CELLS_ACROSS} cells \
             across its diameter ({}x{} cells); `--grid` overrides it",
            grid.nx(),
            grid.ny()
        ));
        notes.push(format!(
            "advection uses the projected velocity; the declared initial velocity {:?} m/s only \
             seeds the first step",
            velocity
        ));

        let fluid_density = fluid_material.density();
        let fluid_dynamic_viscosity = fluid_material.dynamic_viscosity();
        if let Some(clause) = &surrogate {
            notes.push(format!(
                "surrogate `{}`: the learned operator covers 32x32 2D thermal solves only \
                 (Neumann conduction or periodic uniform advection); \
                 this 2D coupled thermal–flow solve falls back to the FVM reference",
                clause.target
            ));
        }
        return Ok(Config::Flow(Box::new(FlowThermalConfig {
            grid,
            sphere_centre: body_shape.centre,
            sphere_radius: body_shape.radius,
            sphere_density: solid_material.density(),
            body_velocity: body_shape.velocity,
            body_angular_velocity: body_shape.angular_velocity,
            body_gravity: body_shape.gravity,
            body_traction: traction.declared(),
            temperature,
            capacity,
            diffusivity,
            solid_material,
            fluid_material,
            velocity,
            kinematic_viscosity: fluid_dynamic_viscosity / fluid_density,
            density: fluid_density,
            buoyancy,
            brinkman: Brinkman::new(BRINKMAN_PENALTY_TIME),
            cfl,
            duration,
            mass,
            notes,
        })));
    }

    Ok(Config::Thermal(Box::new(ThermalConfig {
        grid,
        sphere,
        temperature,
        capacity,
        diffusivity,
        velocity,
        cfl,
        duration,
        mass,
        notes,
        surrogate,
    })))
}

/// Lowers a `Volume3D`/`Sphere3D` module to the conduction-only 3D solver.
fn lower_thermal3d(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    let mut domain: Option<&Domain> = None;
    let mut materials: Vec<&physis_syntax::ast::Material> = Vec::new();
    let mut fields: Vec<&Field> = Vec::new();
    let mut bodies: Vec<&Body> = Vec::new();
    let mut laws: Vec<&Law> = Vec::new();
    let mut couples: Vec<&Couple> = Vec::new();
    let mut solves: Vec<&Solve> = Vec::new();

    for item in items {
        match item {
            Item::Domain(found) => {
                if domain.replace(found).is_some() {
                    return Err(LowerError::new(
                        &found.name,
                        "multiple domains are not supported yet",
                    ));
                }
            }
            Item::Material(found) => materials.push(found),
            Item::Field(found) => fields.push(found),
            Item::Body(found) => bodies.push(found),
            Item::Law(found) => laws.push(found),
            Item::Couple(found) => couples.push(found),
            Item::Solve(found) => solves.push(found),
            Item::Species(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "species declarations are not supported yet",
                ));
            }
            Item::Population(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "population declarations are not supported yet",
                ));
            }
            Item::Reaction(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "reaction declarations are not supported yet",
                ));
            }
            Item::Function(_) | Item::Experiment(_) | Item::Block(_) => {}
        }
    }

    let domain = domain.ok_or_else(|| LowerError::new("module", "a `domain` is required"))?;
    let solve = *solves
        .first()
        .ok_or_else(|| LowerError::new("module", "a `solve` block is required"))?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }
    if couples.len() > 1 {
        return Err(LowerError::new(
            &couples[1].name,
            "multiple `couple` blocks are not supported yet",
        ));
    }

    let body = *bodies
        .first()
        .ok_or_else(|| LowerError::new("module", "a `body` is required"))?;
    if bodies.len() > 1 {
        return Err(LowerError::new(
            &bodies[1].name,
            "multiple bodies are not supported yet",
        ));
    }

    let geometry = domain_geometry3d(domain)?;
    let body_shape = body_geometry3d(body)?;

    let couple = couples.first().ok_or_else(|| {
        LowerError::new(
            &body.name,
            "a `couple` declaration is required for the body interface",
        )
    })?;
    let traction = declared_traction3d(couple)?;
    let traction_force = integrated_traction_force3d(&traction, body_shape.radius);
    let released = body_shape.released() || traction_force.is_some_and(|force| force != [0.0; 3]);

    let coupled = resolves_momentum(&laws, &fields);
    let mut notes = Vec::new();

    let grid = choose_grid3d(domain, &geometry, &body_shape, cells, coupled)?;
    // The 64,000-cell budget guards the default host-coupled 3D solve. An
    // explicit `--grid` is a request for that resolution for a released body,
    // which can use the device projection above the threshold; a held body
    // above the budget stays on the conduction-only path.
    let coupled = coupled
        && (grid.nx() * grid.ny() * grid.nz() <= FLOW_3D_CELL_BUDGET
            || (cells.is_some() && released));
    if !coupled {
        notes.push(format!(
            "body `{}`: rigid-body motion (translation/rotation through the grid) is not \
             integrated; the body stays at its initial position",
            body.name
        ));
    } else if let Some(force) = traction_force.filter(|force| *force != [0.0; 3]) {
        notes.push(format!(
            "body `{}`: the declared interface traction {:?} Pa releases translation and rotation \
             through the grid; integrated over the {:.4} m² surface it is a force of {:?} N",
            body.name,
            traction.declared().unwrap_or([0.0; 3]),
            4.0 * std::f64::consts::PI * body_shape.radius * body_shape.radius,
            force
        ));
    } else if !released {
        notes.push(format!(
            "body `{}`: no gravity, velocity or angular velocity is declared, so the body is \
             held at its initial position and the interface traction does not move it",
            body.name
        ));
    } else if body_shape.gravity == [0.0, 0.0, 0.0] {
        notes.push(format!(
            "body `{}`: no gravity is declared, so the declared initial velocity {:?} m/s and \
             angular velocity {:?} rad/s release translation and rotation through the grid, \
             integrated from the immersed-interface traction",
            body.name, body_shape.velocity, body_shape.angular_velocity
        ));
    } else {
        notes.push(format!(
            "body `{}`: translation and rotation through the grid are integrated from the \
             immersed-interface traction and the body's net weight (initial omega = {:?} rad/s)",
            body.name, body_shape.angular_velocity
        ));
        notes.push(format!(
            "body `{}`: gravity {:?} m/s² acts on the solid; the net weight uses the solid \
             density and the displaced fluid density",
            body.name, body_shape.gravity
        ));
    }
    if coupled && released {
        notes.push(format!(
            "body `{}`: the tank walls confine the body (inelastic contact), so a settling body \
             comes to rest on the floor instead of leaving the domain",
            body.name
        ));
    }
    let sphere = Region3D::sphere(&grid, body_shape.centre, body_shape.radius);
    if sphere.is_empty() {
        return Err(LowerError::new(
            &body.name,
            format!(
                "the body covers no cell of the {}x{}x{} grid chosen from the adaptive range",
                grid.nx(),
                grid.ny(),
                grid.nz()
            ),
        ));
    }
    let fluid = sphere.complement();

    // Classify laws exactly as the 2D path does. A momentum law selects the
    // coupled flow path; without one the 3D solve stays conduction only.
    let mut fluid_law: Option<&Law> = None;
    let mut solid_law: Option<&Law> = None;
    let mut fluid_temperature: Option<&Field> = None;
    let mut solid_temperature: Option<&Field> = None;
    let mut momentum_law: Option<&Law> = None;

    let body_field_names: Vec<&str> = body
        .entries
        .iter()
        .filter_map(|member| match member {
            Member::Field(field) => Some(field.name.as_str()),
            Member::Property(_) => None,
        })
        .collect();

    for law in &laws {
        if law.conserves.iter().any(|quantity| quantity == "energy") {
            let mut derived = Vec::new();
            for statement in &law.body {
                visit_stmt(statement, &mut |expr| {
                    collect_time_derivative(expr, &mut derived);
                });
            }
            if derived.len() != 1 {
                return Err(LowerError::new(
                    &law.name,
                    "an energy law must evolve exactly one temperature field",
                ));
            }
            let name = &derived[0];
            if body_field_names.iter().any(|candidate| candidate == name) {
                if solid_law.is_some() {
                    return Err(LowerError::new(
                        &law.name,
                        "multiple solid thermal laws are not supported yet",
                    ));
                }
                let field = body
                    .entries
                    .iter()
                    .find_map(|member| match member {
                        Member::Field(field) if &field.name == name => Some(field),
                        _ => None,
                    })
                    .expect("the field name came from the body");
                check_solid_domain(law, &body.name)?;
                solid_law = Some(law);
                solid_temperature = Some(field);
            } else {
                if fluid_law.is_some() {
                    return Err(LowerError::new(
                        &law.name,
                        "multiple fluid thermal laws are not supported yet",
                    ));
                }
                let field = fields
                    .iter()
                    .find(|field| &field.name == name)
                    .ok_or_else(|| {
                        LowerError::new(
                            &law.name,
                            format!("temperature field `{name}` is not declared"),
                        )
                    })?;
                check_fluid_domain(law, &domain.name, &body.name)?;
                fluid_law = Some(law);
                fluid_temperature = Some(*field);
            }
        } else if is_momentum_law(law, &fields) {
            if momentum_law.is_some() {
                return Err(LowerError::new(
                    &law.name,
                    "multiple momentum laws are not supported yet",
                ));
            }
            check_fluid_domain(law, &domain.name, &body.name)?;
            momentum_law = Some(law);
        } else {
            let quantity = law.conserves.first().map_or("nothing", String::as_str);
            return Err(LowerError::new(
                &law.name,
                format!("conserving `{quantity}` is not supported yet"),
            ));
        }
    }

    let (fluid_law, fluid_temperature) = fluid_law
        .zip(fluid_temperature)
        .ok_or_else(|| LowerError::new("module", "a fluid thermal `law` is required"))?;
    let (solid_law, solid_temperature) = solid_law.zip(solid_temperature).ok_or_else(|| {
        LowerError::new(
            &body.name,
            "a thermal law over the body is required (not supported yet otherwise)",
        )
    })?;

    let (velocity, velocity_profile) = velocity_field3d(&fields, &domain.name)?;
    let velocity_name = fields
        .iter()
        .find(|field| field.ty.name == "Vector")
        .map(|field| field.name.as_str());
    let fluid_binding = check_energy_law(
        fluid_law,
        fluid_temperature,
        None,
        velocity_name,
        coupled,
        items,
    )?;
    let solid_binding =
        check_energy_law(solid_law, solid_temperature, Some(body), None, false, items)?;
    check_couple(
        couple,
        domain,
        body,
        fluid_binding,
        solid_binding,
        velocity_name,
        momentum_law
            .and_then(momentum_stress_binding)
            .unwrap_or("sigma"),
    )?;
    if coupled {
        let motion = if released {
            "body motion and rotation are integrated from the immersed-interface traction"
        } else {
            "the body is held because neither gravity nor a velocity is declared"
        };
        match &traction {
            CoupleTraction3D::Constant(declared) => {
                let force = integrated_traction_force3d(&traction, body_shape.radius)
                    .unwrap_or([0.0; 3]);
                notes.push(format!(
                    "couple `{}`: temperature continuity is realised by the piecewise material \
                     properties; the declared uniform interface traction ({:?}, {:?}, {:?}) Pa is \
                     integrated over the body surface as a force of ({:?}, {:?}, {:?}) N, and the \
                     Brinkman penalization force and torque remain the fluid's no-slip reaction, \
                     {motion}",
                    couple.name,
                    declared[0],
                    declared[1],
                    declared[2],
                    force[0],
                    force[1],
                    force[2]
                ));
            }
            _ => notes.push(format!(
                "couple `{}`: temperature continuity is realised by the piecewise material properties; \
                 the interface traction is integrated from the Brinkman penalization force ({motion})",
                couple.name
            )),
        }
    } else {
        notes.push(format!(
            "couple `{}`: temperature continuity is realised by the piecewise material properties; \
             interface traction/torque and body motion are not integrated",
            couple.name
        ));
    }

    let fluid_material = build_material(&materials, fluid_binding, MaterialRole::Fluid, None)?;
    let solid_material = build_material(
        &materials,
        solid_binding,
        MaterialRole::Solid,
        Some(fluid_material.reference_temperature()),
    )?;

    let buoyant = if let Some(law) = momentum_law
        && coupled
    {
        check_momentum_law(
            law,
            fluid_binding,
            velocity_name,
            &fluid_temperature.name,
            &fields,
        )?
    } else {
        None
    };
    let boussinesq = buoyant.as_ref().map(|_| BoussinesqDensity {
        rho0: fluid_material.density(),
        beta: fluid_material.thermal_expansion(),
        t_ref: fluid_material.reference_temperature(),
    });
    append_constitutive_notes(
        &mut notes,
        &materials,
        fluid_binding.name,
        &fluid_temperature.name,
        fluid_material.reference_temperature(),
        boussinesq,
    )?;
    append_constitutive_notes(
        &mut notes,
        &materials,
        solid_binding.name,
        &solid_temperature.name,
        solid_material.reference_temperature(),
        None,
    )?;

    let water_temperature = initial_scalar(fluid_temperature, &domain.name)?;
    let sphere_temperature = initial_scalar(solid_temperature, &body.name)?;

    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, water_temperature);
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, sphere_temperature);
    }

    let mut capacity = HeatCapacity3D::zeroed(&grid);
    capacity.assign(&sphere, &solid_material);
    capacity.assign(&fluid, &fluid_material);

    let mut conductivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in fluid.cells() {
        conductivity.set_value(i, j, k, fluid_material.conductivity());
    }
    for (i, j, k) in sphere.cells() {
        conductivity.set_value(i, j, k, solid_material.conductivity());
    }

    let mut diffusivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let heat_capacity = capacity.at(i as isize, j as isize, k as isize);
        let value = conductivity.value(i as isize, j as isize, k as isize) / heat_capacity;
        diffusivity.set_value(i, j, k, value);
    }

    if let Some(name) = velocity_name
        && !coupled
    {
        notes.push(format!(
            "field `{name}`: the 3D conduction solve does not advect; the declared velocity is \
             not applied"
        ));
    }

    let (duration, cfl, solve_notes, surrogate) =
        lower_solve3d(solve, &domain.name, Some(&body.name))?;
    notes.extend(solve_notes);

    for field in &fields {
        if field.name != fluid_temperature.name && Some(field.name.as_str()) != velocity_name {
            if coupled && field.ty.name == "Scalar" && field.ty.marker.as_deref() == Some("Cell") {
                notes.push(format!(
                    "field `{}`: its initial value is not used; the pressure is the \
                     projection potential (zero-mean gauge)",
                    field.name
                ));
            } else if coupled {
                notes.push(format!(
                    "field `{}` is not used by the 3D coupled thermal-flow solve",
                    field.name
                ));
            } else if field.ty.name == "Scalar" && field.ty.marker.as_deref() == Some("Cell") {
                notes.push(format!(
                    "field `{}`: its initial value is not used by the 3D conduction solve",
                    field.name
                ));
            } else {
                notes.push(format!(
                    "field `{}` is not used by the 3D thermal solve",
                    field.name
                ));
            }
        }
    }

    let mass = grid.volume()
        * (sphere.count() as f64 * solid_material.density()
            + fluid.count() as f64 * fluid_material.density());

    if let Some(momentum_law) = momentum_law
        && !coupled
    {
        notes.push(format!(
            "law `{}`: momentum is not integrated in the 3D reference solve; the run is \
             conduction only and buoyancy is advisory",
            momentum_law.name
        ));
        notes.push(format!(
            "law `{}`: the {}x{}x{} grid has {} cells, beyond the coupled 3D reference solver's \
             budget of {FLOW_3D_CELL_BUDGET}, so the run stays conduction only; pass a coarser \
             `--grid` to run the coupled 3D solve",
            momentum_law.name,
            grid.nx(),
            grid.ny(),
            grid.nz(),
            grid.nx() * grid.ny() * grid.nz()
        ));
    }

    if let Some(momentum_law) = momentum_law
        && coupled
    {
        let mut gravity_source = "";
        let buoyancy = match buoyant {
            Some(BuoyantForce { gravity }) => {
                let declared = gravity
                    .map(|expr| vector3_in(expr, None, "m/s^2", &momentum_law.name, "`g`"))
                    .transpose()?;
                let (gravity, source) = buoyancy_gravity(
                    declared,
                    body_property(body, "gravity").map(|_| body_shape.gravity),
                    STANDARD_GRAVITY_3D,
                    &momentum_law.name,
                )?;
                gravity_source = source;
                Some(Buoyancy3D::new(
                    gravity,
                    fluid_material.thermal_expansion(),
                    fluid_material.reference_temperature(),
                ))
            }
            None => None,
        };
        notes.push(format!(
            "law `{}`: incompressible momentum{}, Brinkman no-slip on `{}` and a \
             pressure projection is integrated on the staggered 3D grid",
            momentum_law.name,
            if buoyancy.is_some() {
                " with buoyancy"
            } else {
                ""
            },
            body.name
        ));
        match &buoyancy {
            Some(buoyancy) => notes.push(format!(
                "buoyancy: Boussinesq -beta (T - T_ref) g with beta {:e} 1/K, T_ref {:?} K, \
                 g {:?} m/s² ({gravity_source})",
                buoyancy.beta, buoyancy.t_ref, buoyancy.gravity
            )),
            None => notes.push(
                "buoyancy: the momentum law does not read the temperature field, so no buoyant \
                 force is applied"
                    .to_string(),
            ),
        }
        notes.push(format!(
            "immersed no-slip: Brinkman penalty time {:e} s on the faces touching the body",
            BRINKMAN_PENALTY_TIME
        ));
        notes.push(
            "operator split per step: momentum prediction (advection, viscosity, buoyancy) -> \
             Brinkman penalization -> pressure projection -> energy advection–diffusion with the \
             projected velocity"
                .to_string(),
        );
        notes.push(format!(
            "grid: the 3D coupled flow path resolves the body with {FLOW_BODY_CELLS_3D_ACROSS} \
             cells across its diameter ({}x{}x{} cells); `--grid` overrides it",
            grid.nx(),
            grid.ny(),
            grid.nz()
        ));
        match velocity_profile {
            Some(profile) => notes.push(format!(
                "advection uses the projected velocity; the declared Taylor–Green initial \
                 velocity (amplitude {} m/s) seeds the first step",
                profile.amplitude()
            )),
            None => notes.push(format!(
                "advection uses the projected velocity; the declared initial velocity {:?} m/s \
                 only seeds the first step",
                velocity
            )),
        }
        notes.push(
            "mass: the flow transports no mass through the closed tank; the material mass total is constant"
                .to_string(),
        );

        let fluid_density = fluid_material.density();
        let fluid_dynamic_viscosity = fluid_material.dynamic_viscosity();
        return Ok(Config::Flow3D(Box::new(FlowThermal3DConfig {
            grid,
            sphere,
            sphere_centre: body_shape.centre,
            sphere_radius: body_shape.radius,
            sphere_density: solid_material.density(),
            body_velocity: body_shape.velocity,
            body_angular_velocity: body_shape.angular_velocity,
            body_gravity: body_shape.gravity,
            body_traction: traction.declared(),
            temperature,
            capacity,
            diffusivity,
            solid_material,
            fluid_material,
            velocity,
            velocity_profile,
            kinematic_viscosity: fluid_dynamic_viscosity / fluid_density,
            density: fluid_density,
            buoyancy,
            brinkman: Brinkman3D::new(BRINKMAN_PENALTY_TIME),
            cfl,
            duration,
            mass,
            notes,
            surrogate,
        })));
    }

    notes.push(
        "mass: the 3D conduction solve transports no mass through the closed tank; the material \
         mass total is constant"
            .to_string(),
    );
    notes.push(format!(
        "grid: the 3D conduction path resolves the body with {BODY_CELLS_3D_ACROSS} cells across \
         its diameter ({}x{}x{} cells); `--grid` overrides it",
        grid.nx(),
        grid.ny(),
        grid.nz()
    ));

    Ok(Config::Thermal3D(Box::new(Thermal3DConfig {
        grid,
        sphere,
        temperature,
        capacity,
        diffusivity,
        cfl,
        duration,
        mass,
        notes,
        surrogate,
    })))
}

fn lower_reaction(items: &[Item], cells: Option<usize>) -> Result<Config, LowerError> {
    let mut domains: Vec<&Domain> = Vec::new();
    let mut materials: Vec<&physis_syntax::ast::Material> = Vec::new();
    let mut species: Vec<&Species> = Vec::new();
    let mut fields: Vec<&Field> = Vec::new();
    let mut reactions: Vec<&physis_syntax::ast::Reaction> = Vec::new();
    let mut couples: Vec<&Couple> = Vec::new();
    let mut solves: Vec<&Solve> = Vec::new();

    for item in items {
        match item {
            Item::Domain(found) => domains.push(found),
            Item::Material(found) => materials.push(found),
            Item::Species(found) => species.push(found),
            Item::Field(found) => fields.push(found),
            Item::Reaction(found) => reactions.push(found),
            Item::Couple(found) => couples.push(found),
            Item::Solve(found) => solves.push(found),
            Item::Body(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "bodies are not supported by the reaction solve yet",
                ));
            }
            Item::Population(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "populations are not supported yet",
                ));
            }
            Item::Law(found) => {
                return Err(LowerError::new(
                    &found.name,
                    "laws are not supported by the reaction solve yet",
                ));
            }
            Item::Function(_) | Item::Experiment(_) | Item::Block(_) => {}
        }
    }

    let reaction = *reactions.first().ok_or_else(|| {
        LowerError::new(
            "module",
            "the reaction solve needs a `reaction` declaration",
        )
    })?;
    let solve = *solves
        .first()
        .ok_or_else(|| LowerError::new("module", "a `solve` block is required"))?;
    if solves.len() > 1 {
        return Err(LowerError::new(
            &solve.name,
            "multiple `solve` blocks are not supported yet",
        ));
    }
    let couple = *couples.first().ok_or_else(|| {
        LowerError::new(
            &reaction.name,
            "a `couple` permeable wall is required for the reaction solve",
        )
    })?;
    if couples.len() > 1 {
        return Err(LowerError::new(
            &couples[1].name,
            "multiple `couple` blocks are not supported yet",
        ));
    }

    let tissue_name = reaction_domain_name(reaction).ok_or_else(|| {
        LowerError::new(
            &reaction.name,
            "the reaction must be declared `over` a single domain, e.g. `over Tissue`",
        )
    })?;
    for other in &reactions {
        let domain = reaction_domain_name(other).ok_or_else(|| {
            LowerError::new(
                &other.name,
                "the reaction must be declared `over` a single domain, e.g. `over Tissue`",
            )
        })?;
        if domain != tissue_name {
            return Err(LowerError::new(
                &other.name,
                format!("all reactions in one reaction solve must be over `{tissue_name}`"),
            ));
        }
    }
    let tissue = domains
        .iter()
        .find(|domain| domain.name == tissue_name)
        .copied()
        .ok_or_else(|| {
            LowerError::new(
                &reaction.name,
                format!("the reaction domain `{tissue_name}` is not declared"),
            )
        })?;
    // The 3D spatial solver keeps integer molecule counts, so its concentration
    // unit is molecules/m³ rather than mol/m³. The network is converted on
    // that path; the module's declarations and the analytic length stay in
    // physical units.
    let is_spatial3d = tissue.ty.name == "Volume3D";
    let geometry = if is_spatial3d {
        None
    } else {
        Some(domain_geometry(tissue)?)
    };

    let vessel_name = couple_domain_names(&couple.on)
        .into_iter()
        .find(|name| name != &tissue_name)
        .ok_or_else(|| {
            LowerError::new(
                &couple.name,
                "the couple must connect the tissue domain to a vessel domain",
            )
        })?;
    if !is_wall_between(&couple.on, &vessel_name, &tissue_name) {
        return Err(LowerError::new(
            &couple.name,
            "only a `∂(Vessel ∩ Tissue)` permeable wall is supported yet",
        ));
    }

    let vessel = domains
        .iter()
        .find(|domain| domain.name == vessel_name)
        .ok_or_else(|| LowerError::new(&couple.name, "the vessel domain is not declared"))?;
    check_vessel_wall(tissue, vessel, couple)?;

    let mut species_names: Vec<String> = species.iter().map(|item| item.name.clone()).collect();
    let mut stoichiometries: Vec<(Stoichiometry, Stoichiometry)> =
        Vec::with_capacity(reactions.len());
    for reaction_item in &reactions {
        let (reactants, products) = reaction_stoichiometry(reaction_item)?;
        for (name, _) in reactants.iter().chain(products.iter()) {
            if !species_names.contains(name) {
                species_names.push(name.clone());
            }
        }
        stoichiometries.push((reactants, products));
    }
    let mut network = ReactionNetwork::new(species_names.clone())
        .map_err(|error| LowerError::new(&reaction.name, error.to_string()))?;

    let mut primary_mm = None;
    for (reaction_item, (reactants, products)) in reactions.iter().zip(stoichiometries.iter()) {
        let order: f64 = reactants.iter().map(|(_, coefficient)| *coefficient).sum();
        let law = reaction_rate_law(reaction_item, order)?;
        match law {
            LoweredRate::MichaelisMenten {
                vmax,
                km,
                substrate,
            } => {
                if !(vmax.is_finite() && vmax > 0.0) {
                    return Err(LowerError::new(
                        &reaction_item.name,
                        "`Vmax` must be a positive rate",
                    ));
                }
                if !(km.is_finite() && km > 0.0) {
                    return Err(LowerError::new(
                        &reaction_item.name,
                        "`Km` must be a positive concentration",
                    ));
                }
                if !reactants
                    .iter()
                    .any(|(name, coefficient)| name == &substrate && *coefficient > 0.0)
                {
                    return Err(LowerError::new(
                        &substrate,
                        "the Michaelis–Menten substrate must appear on the reactant side",
                    ));
                }
                let spec =
                    ReactionSpec::new(&reaction_item.name, reactants.clone(), products.clone())
                        .with_law(MichaelisMenten::new(vmax, km))
                        .with_substrate(&substrate);
                let index = network
                    .add_reaction(spec)
                    .map_err(|error| LowerError::new(&reaction_item.name, error.to_string()))?;
                if primary_mm.is_none() {
                    primary_mm = Some((substrate, vmax, km, index));
                }
            }
            LoweredRate::MassAction { rate_constant } => {
                if !(rate_constant.is_finite() && rate_constant > 0.0) {
                    return Err(LowerError::new(
                        &reaction_item.name,
                        "the mass-action rate constant must be positive",
                    ));
                }
                let scale = AVOGADRO.powf(1.0 - order);
                if is_spatial3d && !(rate_constant * scale).is_normal() {
                    return Err(LowerError::new(
                        &reaction_item.name,
                        "mass-action rate is outside the representable range in molecule units",
                    ));
                }
                let spec =
                    ReactionSpec::new(&reaction_item.name, reactants.clone(), products.clone())
                        .with_law(MassAction::new(rate_constant));
                network
                    .add_reaction(spec)
                    .map_err(|error| LowerError::new(&reaction_item.name, error.to_string()))?;
            }
        }
    }

    if is_spatial3d {
        network = network.in_molecule_units();
    }

    let (wall_species, reservoir, permeability) = wall_coupling(couple)?;
    let has_michaelis_menten = primary_mm.is_some();
    let (primary_name, vmax, km, reaction_index) =
        primary_mm.unwrap_or_else(|| (wall_species.to_owned(), 0.0, 1.0, 0));
    if wall_species != primary_name {
        return Err(LowerError::new(
            &couple.name,
            format!("the wall must supply the Michaelis–Menten substrate `{primary_name}`"),
        ));
    }
    let diffusivity = substrate_diffusivity(&species, &materials, &primary_name)?;
    if !(diffusivity.is_finite() && diffusivity > 0.0) {
        return Err(LowerError::new(
            &primary_name,
            "the substrate diffusivity must be positive",
        ));
    }
    let substrate = network.species_index(&primary_name).ok_or_else(|| {
        LowerError::new(
            &reaction.name,
            format!("substrate `{primary_name}` is not part of the reaction network"),
        )
    })?;
    let substrate_delta = network.reactions()[reaction_index].delta(substrate);
    if has_michaelis_menten && substrate_delta >= 0 {
        return Err(LowerError::new(
            &primary_name,
            "the Michaelis–Menten substrate must be consumed by the reaction",
        ));
    }
    let analytic_depth = if has_michaelis_menten {
        Some((diffusivity * km / (substrate_delta.unsigned_abs() as f64 * vmax)).sqrt())
    } else {
        None
    };

    let mut tissue_initial: std::collections::BTreeMap<String, f64> =
        std::collections::BTreeMap::new();
    for field in &fields {
        if field_over(field, &tissue_name) {
            if !species_names.contains(&field.name) {
                return Err(LowerError::new(
                    &field.name,
                    "the field does not name a species in the reaction network",
                ));
            }
            let value = match field.init.as_ref() {
                Some(init) => scalar_in(init, field, "mol/m³", &tissue_name)?,
                None => 0.0,
            };
            if !value.is_finite() || value < 0.0 {
                return Err(LowerError::new(
                    &field.name,
                    "a tissue concentration must be finite and non-negative",
                ));
            }
            tissue_initial.insert(field.name.clone(), value);
        } else if !field_over(field, &vessel_name) {
            return Err(LowerError::new(
                &field.name,
                "only tissue species fields and the vessel reservoir field are supported yet",
            ));
        }
    }
    if !tissue_initial.contains_key(&primary_name) {
        return Err(LowerError::new(
            &primary_name,
            format!("the substrate `{primary_name}` needs a `field` declaration on the tissue"),
        ));
    }
    let initial_value = tissue_initial[&primary_name];

    let wall_field = fields
        .iter()
        .find(|field| field.name == reservoir && field_over(field, &vessel_name))
        .copied()
        .ok_or_else(|| {
            LowerError::new(
                &couple.name,
                format!("the vessel needs a concentration `field` named `{reservoir}` to set the wall value"),
            )
        })?;
    let wall_init = wall_field.init.as_ref().ok_or_else(|| {
        LowerError::new(
            &wall_field.name,
            format!("field `{}` has no initial value", wall_field.name),
        )
    })?;
    let wall_value = scalar_in(wall_init, wall_field, "mol/m³", &vessel_name)?;
    if !(wall_value.is_finite() && wall_value > 0.0) {
        return Err(LowerError::new(
            &wall_field.name,
            "the vessel concentration must be positive",
        ));
    }

    if permeability.is_nan() || permeability < 0.0 {
        return Err(LowerError::new(
            &couple.name,
            "`permeability` must be a non-negative rate",
        ));
    }

    let mut species_initials = Vec::with_capacity(species_names.len());
    let mut species_diffusivities = Vec::with_capacity(species_names.len());
    let mut buffered = Vec::new();
    for (kind, name) in species_names.iter().enumerate() {
        let is_reactant = stoichiometries.iter().any(|(reactants, _)| {
            reactants
                .iter()
                .any(|(species_name, _)| species_name == name)
        });
        let value = match tissue_initial.get(name) {
            Some(value) => *value,
            None if is_reactant => {
                buffered.push(kind);
                UNTRACKED_REACTANT_CONCENTRATION
            }
            None => 0.0,
        };
        let field_diffusivity = if name == &primary_name {
            diffusivity
        } else {
            declared_species_diffusivity(&species, name)?.unwrap_or(0.0)
        };
        species_initials.push(value);
        // A uniform reservoir has no degrees of freedom to diffuse. In
        // particular, stochastic hops would perturb the fixed local counts.
        species_diffusivities.push(if buffered.contains(&kind) {
            0.0
        } else {
            field_diffusivity
        });
    }
    let formulas: Vec<Formula> = species_names
        .iter()
        .map(|name| species_formula(name, &species))
        .collect();

    let (duration, max_courant, solve_notes, surrogate) =
        lower_solve_settings(solve, &tissue.name, None)?;

    if tissue.ty.name == "Volume3D" {
        return lower_reaction_spatial3d(ReactionSpatial3DInput {
            tissue,
            cells,
            couple,
            reactions: &reactions,
            stoichiometries: &stoichiometries,
            species_names: &species_names,
            primary_name: &primary_name,
            initial_value,
            buffered,
            network,
            substrate,
            substrate_delta,
            vmax,
            km,
            diffusivity,
            analytic_depth,
            wall_value,
            permeability,
            species_initials,
            species_diffusivities,
            formulas,
            duration,
            max_courant,
            solve_notes,
            surrogate,
        });
    }

    let geometry = geometry.expect("the 2D tissue geometry was checked above");
    let grid = match cells {
        Some(cells) => {
            if cells == 0 {
                return Err(LowerError::new(
                    &tissue.name,
                    "`--grid` needs at least one cell per axis",
                ));
            }
            Grid2D::new(
                geometry.x0,
                geometry.y0,
                geometry.x1,
                geometry.y1,
                cells,
                cells,
            )
            .map_err(|error| {
                LowerError::new(
                    &tissue.name,
                    format!("the grid could not be built from `--grid`: {error}"),
                )
            })?
        }
        None => {
            let cell = match analytic_depth {
                Some(depth) => (depth / 8.0).clamp(geometry.cell_min, geometry.cell_max),
                None => geometry.cell_max,
            };
            let width = geometry.x1 - geometry.x0;
            let height = geometry.y1 - geometry.y0;
            let nx = ((width / cell).round() as usize).max(1);
            let ny = ((height / cell).round() as usize).max(1);
            Grid2D::new(geometry.x0, geometry.y0, geometry.x1, geometry.y1, nx, ny)
                .map_err(|error| LowerError::new(&tissue.name, error.to_string()))?
        }
    };

    let mut species_fields = Vec::with_capacity(species_names.len());
    for (value, field_diffusivity) in species_initials.iter().zip(&species_diffusivities) {
        species_fields.push(SpeciesField {
            initial: Scalar2D::constant(grid.clone(), physis_discir::Location::Cell, *value),
            diffusivity: *field_diffusivity,
        });
    }
    let region = Region::full(&grid);

    let wall_x = geometry.x0;
    let mut notes = vec![if permeability.is_finite() {
        format!(
            "couple `{}`: the permeable wall is integrated as `J = p (c_blood - c_wall)` \
                 per boundary face with p = {} m/s and c_blood = {} mol/m³ on the x = {wall_x} face",
            couple.name, permeability, wall_value
        )
    } else {
        format!(
            "couple `{}`: no `permeability` is declared, so the wall is held at the \
                 reservoir concentration {} mol/m³ on the x = {wall_x} face (the `p -> infinity` limit)",
            couple.name, wall_value
        )
    }];
    for reaction_item in &reactions {
        notes.push(format!(
            "reaction `{}`: diffusion and reaction are operator-split (diffuse, then consume); \
             the splitting error is first order in dt",
            reaction_item.name
        ));
    }
    for (reaction_item, (_, products)) in reactions.iter().zip(&stoichiometries) {
        let product_names: Vec<String> = products.iter().map(|(name, _)| name.clone()).collect();
        if !product_names.is_empty() {
            notes.push(format!(
                "reaction `{}` products ({}) are tracked as tissue totals",
                reaction_item.name,
                product_names.join(", ")
            ));
        }
    }
    if initial_value != 0.0 {
        notes.push(format!(
            "field `{primary_name}` starts at {initial_value} mol/m³; the solver warms up \
             to the reaction–diffusion steady state before accounting"
        ));
    }
    for &kind in &buffered {
        let name = &species_names[kind];
        notes.push(format!(
            "species `{name}` has no tissue field and is buffered at \
             {UNTRACKED_REACTANT_CONCENTRATION} mol/m³. Its reservoir exchange contributes to element supply"
        ));
    }

    let cfl = CflControl::new(max_courant);
    notes.extend(solve_notes);
    if let Some(clause) = &surrogate {
        notes.push(format!(
            "surrogate `{}`: the learned operator covers 32x32 2D thermal solves only \
             (Neumann conduction or periodic uniform advection); \
             this reaction–diffusion solve falls back to the FVM reference",
            clause.target
        ));
    }

    Ok(Config::Reaction(Box::new(ReactionConfig {
        grid,
        diffusivity,
        wall_value,
        permeability,
        region,
        network,
        buffered,
        reaction_index,
        substrate,
        substrate_delta,
        vmax,
        km,
        analytic_depth,
        species_fields,
        formulas,
        duration,
        cfl,
        notes,
    })))
}

/// The parsed pieces a 3D reaction module shares with the 2D lowering.
struct ReactionSpatial3DInput<'a> {
    tissue: &'a Domain,
    cells: Option<usize>,
    couple: &'a Couple,
    reactions: &'a [&'a physis_syntax::ast::Reaction],
    stoichiometries: &'a [(Stoichiometry, Stoichiometry)],
    species_names: &'a [String],
    primary_name: &'a str,
    initial_value: f64,
    buffered: Vec<usize>,
    network: ReactionNetwork,
    substrate: usize,
    substrate_delta: i64,
    vmax: f64,
    km: f64,
    diffusivity: f64,
    analytic_depth: Option<f64>,
    wall_value: f64,
    permeability: f64,
    species_initials: Vec<f64>,
    species_diffusivities: Vec<f64>,
    formulas: Vec<Formula>,
    duration: f64,
    max_courant: f64,
    solve_notes: Vec<String>,
    surrogate: Option<SurrogateClause>,
}

fn lower_reaction_spatial3d(input: ReactionSpatial3DInput<'_>) -> Result<Config, LowerError> {
    let ReactionSpatial3DInput {
        tissue,
        cells,
        couple,
        reactions,
        stoichiometries,
        species_names,
        primary_name,
        initial_value,
        buffered,
        network,
        substrate,
        substrate_delta,
        vmax,
        km,
        diffusivity,
        analytic_depth,
        wall_value,
        permeability,
        species_initials,
        species_diffusivities,
        formulas,
        duration,
        max_courant,
        solve_notes,
        surrogate,
    } = input;

    if !(permeability.is_finite() && permeability > 0.0) {
        return Err(LowerError::new(
            &couple.name,
            "the 3D spatial reaction solve needs a positive finite `permeability`",
        ));
    }
    let geometry = domain_geometry3d(tissue)?;
    let longest = geometry.extent.iter().copied().fold(0.0_f64, f64::max);
    let cell = match cells {
        Some(cells) => {
            if cells == 0 {
                return Err(LowerError::new(
                    &tissue.name,
                    "`--grid` needs at least one cell per axis",
                ));
            }
            longest / cells as f64
        }
        None => match analytic_depth {
            Some(depth) => (depth / 4.0).clamp(geometry.cell_min, geometry.cell_max),
            None => geometry.cell_max,
        },
    };
    if !(cell.is_finite() && cell > 0.0) {
        return Err(LowerError::new(
            &tissue.name,
            "the spatial grid cell width must be positive",
        ));
    }
    let counts = geometry
        .extent
        .map(|extent| ((extent / cell).round() as usize).max(1));
    let grid = SpatialGrid3::new(
        counts[0],
        counts[1],
        counts[2],
        cell,
        SpatialDiffusivity::PerSpecies(species_diffusivities.clone()),
    )
    .map_err(|error| {
        LowerError::new(
            &tissue.name,
            format!("the spatial grid could not be built: {error}"),
        )
    })?;

    let wall_x = geometry.origin[0];
    let mut notes = vec![format!(
        "couple `{}`: the permeable wall is integrated as `J = p (c_blood - c_wall)` per boundary \
         face with p = {} m/s and c_blood = {} mol/m³ on the x = {wall_x} face",
        couple.name, permeability, wall_value
    )];
    notes.push(format!(
        "spatial solver: 3D compartment SSA on {}x{}x{} cubic cells of {} m; every transfer \
         and reaction closes the integer ledger exactly",
        counts[0], counts[1], counts[2], cell
    ));
    for reaction_item in reactions {
        notes.push(format!(
            "reaction `{}`: diffusion and reaction are operator-split (diffuse, then consume); \
             the splitting error is first order in dt",
            reaction_item.name
        ));
    }
    let product_names: Vec<String> = stoichiometries
        .first()
        .map(|(_, products)| products.iter().map(|(name, _)| name.clone()).collect())
        .unwrap_or_default();
    notes.push(format!(
        "products of `{}` ({}) are tracked as species totals",
        reactions
            .first()
            .map_or("the reaction", |reaction| reaction.name.as_str()),
        product_names.join(", ")
    ));
    if initial_value != 0.0 {
        notes.push(format!(
            "field `{primary_name}` starts at {initial_value} mol/m³; the solver warms up \
             to the reaction–diffusion steady state before accounting"
        ));
    }
    for &kind in &buffered {
        let name = &species_names[kind];
        notes.push(format!(
            "species `{name}` has no tissue field and is buffered at \
             {UNTRACKED_REACTANT_CONCENTRATION} mol/m³. Its reservoir exchange contributes to element supply"
        ));
    }
    notes.extend(solve_notes);
    if let Some(clause) = &surrogate {
        notes.push(format!(
            "surrogate `{}`: the learned operator covers 32x32 2D thermal solves only \
             (Neumann conduction or periodic uniform advection); \
             this reaction–diffusion solve falls back to the reference solver",
            clause.target
        ));
    }

    Ok(Config::ReactionSpatial3D(Box::new(
        ReactionSpatial3DConfig {
            grid,
            diffusivity,
            wall_value,
            permeability,
            network,
            buffered,
            substrate,
            substrate_delta,
            vmax,
            km,
            analytic_depth,
            initial_concentrations: species_initials,
            formulas,
            duration,
            cfl: CflControl3D::new(max_courant),
            notes,
        },
    )))
}

enum LoweredRate {
    MichaelisMenten {
        vmax: f64,
        km: f64,
        substrate: String,
    },
    MassAction {
        rate_constant: f64,
    },
}

fn reaction_rate_law(
    reaction: &physis_syntax::ast::Reaction,
    order: f64,
) -> Result<LoweredRate, LowerError> {
    let binding = reaction
        .entries
        .iter()
        .find(|binding| binding.name == "rate")
        .ok_or_else(|| {
            LowerError::new(
                &reaction.name,
                "a `rate: michaelis_menten(...)` or `rate: mass_action(...)` binding is required",
            )
        })?;
    let ExprKind::Call { callee, args } = &binding.value.kind else {
        return Ok(LoweredRate::MassAction {
            rate_constant: mass_action_rate(&reaction.name, &binding.value, order)?,
        });
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return Err(LowerError::new(
            &reaction.name,
            "`rate` must call a named rate law",
        ));
    };
    match name.as_str() {
        "michaelis_menten" => {
            let (vmax, km, substrate) = michaelis_menten_arguments(&reaction.name, args)?;
            Ok(LoweredRate::MichaelisMenten {
                vmax,
                km,
                substrate,
            })
        }
        "mass_action" => Ok(LoweredRate::MassAction {
            rate_constant: mass_action_arguments(&reaction.name, args, order)?,
        }),
        other => Err(LowerError::new(
            &reaction.name,
            format!(
                "rate law `{other}` is not supported yet \
                 (only `michaelis_menten` and `mass_action`)"
            ),
        )),
    }
}

fn michaelis_menten_arguments(
    declaration: &str,
    args: &[Argument],
) -> Result<(f64, f64, String), LowerError> {
    unique_arguments(args, declaration)?;
    let mut vmax = None;
    let mut km = None;
    let mut substrate = None;
    for argument in args {
        let Argument::Named { name, value } = argument else {
            return Err(LowerError::new(
                declaration,
                "positional `michaelis_menten` arguments are not supported yet",
            ));
        };
        match name.as_str() {
            "Vmax" => {
                vmax = Some(quantity_in(
                    value,
                    None,
                    "mol/(m³*s)",
                    declaration,
                    "`Vmax`",
                )?)
            }
            "Km" => km = Some(quantity_in(value, None, "mol/m³", declaration, "`Km`")?),
            "substrate" => match &value.kind {
                ExprKind::Ident(species) => substrate = Some(species.clone()),
                _ => {
                    return Err(LowerError::new(
                        declaration,
                        "`substrate` must name a species, e.g. `substrate: O2_tissue`",
                    ));
                }
            },
            other => {
                return Err(LowerError::new(
                    declaration,
                    format!("`michaelis_menten` argument `{other}` is not supported yet"),
                ));
            }
        }
    }
    let substrate =
        substrate.ok_or_else(|| LowerError::new(declaration, "`substrate` is required"))?;
    Ok((
        vmax.ok_or_else(|| LowerError::new(declaration, "`Vmax` is required"))?,
        km.ok_or_else(|| LowerError::new(declaration, "`Km` is required"))?,
        substrate,
    ))
}

fn mass_action_arguments(
    declaration: &str,
    args: &[Argument],
    order: f64,
) -> Result<f64, LowerError> {
    let value = match args {
        [Argument::Positional(value)] => value,
        [Argument::Named { name, value }]
            if matches!(name.as_str(), "k" | "rate" | "rate_constant") =>
        {
            value
        }
        [Argument::Named { name, .. }] => {
            return Err(LowerError::new(
                declaration,
                format!("`mass_action` argument `{name}` is not supported yet"),
            ));
        }
        _ => {
            return Err(LowerError::new(
                declaration,
                "`mass_action` needs exactly one rate constant `k`",
            ));
        }
    };
    mass_action_rate(declaration, value, order)
}

/// A rate law of order n produces concentration per second from concentrationⁿ.
/// Bare constants are in SI, while annotated constants must be converted to SI.
fn mass_action_rate(declaration: &str, value: &Expr, order: f64) -> Result<f64, LowerError> {
    if !(0.0..=f64::from(u32::MAX)).contains(&order) || order.fract() != 0.0 {
        return Err(LowerError::new(
            declaration,
            "mass-action order must be a non-negative integer",
        ));
    }
    let target = format!("(mol/m³)^{}/s", 1 - order as i64);
    quantity_in(
        value,
        Some(&target),
        &target,
        declaration,
        "mass-action rate constant `k`",
    )
}

type Stoichiometry = Vec<(String, f64)>;

fn reaction_stoichiometry(
    reaction: &physis_syntax::ast::Reaction,
) -> Result<(Stoichiometry, Stoichiometry), LowerError> {
    let side = |terms: &[physis_syntax::ast::StoichTerm]| {
        terms
            .iter()
            .map(|term| {
                let coefficient = match term.coefficient.as_deref() {
                    Some(text) => text.parse::<f64>().map_err(|_| {
                        LowerError::new(
                            &reaction.name,
                            format!("stoichiometric coefficient `{text}` is not a number"),
                        )
                    })?,
                    None => 1.0,
                };
                Ok((term.species.clone(), coefficient))
            })
            .collect::<Result<Vec<_>, LowerError>>()
    };
    Ok((side(&reaction.reactants)?, side(&reaction.products)?))
}

fn declared_species_diffusivity(
    species: &[&Species],
    name: &str,
) -> Result<Option<f64>, LowerError> {
    let Some(declaration) = species.iter().find(|item| item.name == name) else {
        return Ok(None);
    };
    for binding_name in ["D", "diffusivity"] {
        if let Some(binding) = declaration
            .entries
            .iter()
            .find(|binding| binding.name == binding_name)
        {
            return quantity_in(
                &binding.value,
                None,
                "m²/s",
                &declaration.name,
                "diffusivity",
            )
            .map(Some);
        }
    }
    Ok(None)
}

fn substrate_diffusivity(
    species: &[&Species],
    materials: &[&physis_syntax::ast::Material],
    substrate: &str,
) -> Result<f64, LowerError> {
    if let Some(diffusivity) = declared_species_diffusivity(species, substrate)? {
        return Ok(diffusivity);
    }
    for material in materials {
        for name in ["D", "diffusivity"] {
            if let Some(binding) = material.entries.iter().find(|binding| binding.name == name) {
                return quantity_in(
                    &binding.value,
                    None,
                    "m²/s",
                    &material.name,
                    "material diffusivity",
                );
            }
        }
    }
    Err(LowerError::new(
        substrate,
        "the substrate needs a diffusivity binding, e.g. `D: 2.0e-9<m²/s>`",
    ))
}

fn species_formula(name: &str, species: &[&Species]) -> Formula {
    if let Some(declaration) = species.iter().find(|item| item.name == name)
        && let Some(binding) = declaration
            .entries
            .iter()
            .find(|binding| binding.name == "formula")
    {
        match &binding.value.kind {
            ExprKind::String(text) | ExprKind::Ident(text) => {
                if let Some(formula) = Formula::parse(text) {
                    return formula;
                }
            }
            _ => {}
        }
    }
    let mut candidate = name;
    loop {
        if let Some(formula) = builtin_formula(candidate) {
            return formula;
        }
        let Some((base, _)) = candidate.rsplit_once('_') else {
            break;
        };
        candidate = base;
    }
    Formula::default()
}

fn builtin_formula(name: &str) -> Option<Formula> {
    match name {
        "Glucose" => Formula::parse("C6H12O6"),
        "O2" => Formula::parse("O2"),
        "CO2" => Formula::parse("CO2"),
        "H2O" => Formula::parse("H2O"),
        "ATP" => Some(Formula::default()),
        _ => None,
    }
}

/// The solver applies one inward flux. Resolve both fields from that equation,
/// so declaration order can never select a different reservoir or substrate.
fn wall_coupling(couple: &Couple) -> Result<(&str, &str, f64), LowerError> {
    let unsupported = || {
        LowerError::new(
            &couple.name,
            "unsupported wall flux: expected `flux(tissue)|_M == permeability * (blood|_M - tissue|_M)`",
        )
    };
    let mut permeability = None;
    let mut equation = None;
    for statement in &couple.body {
        match statement {
            Stmt::Let { name, value, .. } if name == "permeability" && permeability.is_none() => {
                permeability = Some(quantity_in(
                    value,
                    None,
                    "m/s",
                    &couple.name,
                    "`permeability`",
                )?);
            }
            Stmt::Equation { lhs, rhs, .. } if equation.is_none() => equation = Some((lhs, rhs)),
            _ => return Err(unsupported()),
        }
    }

    let (lhs, rhs) = equation.ok_or_else(unsupported)?;
    let ExprKind::Call { callee, args } = &restricted_to(lhs, &couple.surface)
        .ok_or_else(unsupported)?
        .kind
    else {
        return Err(unsupported());
    };
    let [
        Argument::Positional(Expr {
            kind: ExprKind::Ident(species),
            ..
        }),
    ] = args.as_slice()
    else {
        return Err(unsupported());
    };
    let (p, difference) = binary(rhs, BinOp::Mul).ok_or_else(unsupported)?;
    let (blood, tissue) = binary(difference, BinOp::Sub).ok_or_else(unsupported)?;
    let ExprKind::Ident(reservoir) = &restricted_to(blood, &couple.surface)
        .ok_or_else(unsupported)?
        .kind
    else {
        return Err(unsupported());
    };
    if !ident(callee, "flux")
        || !ident(p, "permeability")
        || !restricted_to(tissue, &couple.surface).is_some_and(|e| ident(e, species))
    {
        return Err(unsupported());
    }
    // Omitting the binding denotes a fixed-concentration wall in the 2D model.
    Ok((species, reservoir, permeability.unwrap_or(f64::INFINITY)))
}

fn field_over(field: &Field, domain: &str) -> bool {
    field.over.as_deref() == Some(domain)
}

fn reaction_domain_name(reaction: &physis_syntax::ast::Reaction) -> Option<String> {
    match reaction.over.as_ref()? {
        DomainSet::Name(name) => Some(name.clone()),
        _ => None,
    }
}

fn couple_domain_names(set: &DomainSet) -> Vec<String> {
    let mut names = Vec::new();
    collect_domain_names(set, &mut names);
    names
}

fn collect_domain_names(set: &DomainSet, names: &mut Vec<String>) {
    match set {
        DomainSet::Name(name) => {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        DomainSet::Union(left, right)
        | DomainSet::Inter(left, right)
        | DomainSet::Diff(left, right) => {
            collect_domain_names(left, names);
            collect_domain_names(right, names);
        }
        DomainSet::Boundary(inner) => collect_domain_names(inner, names),
    }
}

/// Both reaction solvers exchange across the complete low-x face only.
/// Compare physical coordinates so the two domains can use different units.
fn check_vessel_wall(tissue: &Domain, vessel: &Domain, couple: &Couple) -> Result<(), LowerError> {
    let unsupported = || {
        LowerError::new(
            &couple.name,
            "the vessel must abut the entire left (minimum x) face of the tissue",
        )
    };
    let dimensions = if tissue.ty.name == "Volume3D" { 3 } else { 2 };
    if vessel.ty.name != tissue.ty.name {
        return Err(unsupported());
    }
    let bounds = |domain: &Domain| -> Result<Vec<(f64, f64)>, LowerError> {
        let unit = domain.ty.arg.as_deref().ok_or_else(unsupported)?;
        let Some(ExprKind::Tuple(axes)) = domain
            .attributes
            .iter()
            .find(|a| a.name == "box")
            .map(|a| &a.value.kind)
        else {
            return Err(unsupported());
        };
        if axes.len() != dimensions {
            return Err(unsupported());
        }
        axes.iter()
            .map(|range| {
                let (low, high) = range_endpoints(range).ok_or_else(unsupported)?;
                let low = length_in(low, unit, &domain.name, "box")?;
                let high = length_in(high, unit, &domain.name, "box")?;
                if low >= high {
                    return Err(unsupported());
                }
                Ok((low, high))
            })
            .collect()
    };
    let tissue = bounds(tissue)?;
    let vessel = bounds(vessel)?;
    let same = |a: f64, b: f64| (a - b).abs() <= 8.0 * f64::EPSILON * a.abs().max(b.abs());
    if !same(vessel[0].1, tissue[0].0)
        || (1..dimensions).any(|axis| {
            let ((lo, hi), (start, end)) = (vessel[axis], tissue[axis]);
            (lo > start && !same(lo, start)) || (hi < end && !same(hi, end))
        })
    {
        return Err(unsupported());
    }
    Ok(())
}

fn is_wall_between(set: &DomainSet, first: &str, second: &str) -> bool {
    match set {
        DomainSet::Boundary(inner) => match inner.as_ref() {
            DomainSet::Inter(left, right) => match (left.as_ref(), right.as_ref()) {
                (DomainSet::Name(a), DomainSet::Name(b)) => {
                    (a == first && b == second) || (a == second && b == first)
                }
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

struct DomainGeometry {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    cell_min: f64,
    cell_max: f64,
    inflow: Option<f64>,
}

fn domain_geometry(domain: &Domain) -> Result<DomainGeometry, LowerError> {
    if domain.ty.name != "Volume2D" {
        return Err(LowerError::new(
            &domain.name,
            format!(
                "domain type `{}` is not supported yet (only `Volume2D`)",
                domain.ty.name
            ),
        ));
    }
    if let Some(embedding) = &domain.embedded_in {
        return Err(LowerError::new(
            &domain.name,
            format!("`embedded_in {embedding}` is not supported yet"),
        ));
    }
    let unit = domain
        .ty
        .arg
        .clone()
        .ok_or_else(|| LowerError::new(&domain.name, "the domain needs a coordinate unit"))?;
    if parse_unit(&unit).is_err() {
        return Err(LowerError::new(
            &domain.name,
            format!("coordinate unit `{unit}` is not supported"),
        ));
    }

    let mut box_value = None;
    let mut adaptive = None;
    let mut inflow = None;
    for attribute in &domain.attributes {
        match attribute.name.as_str() {
            "box" => box_value = Some(attribute),
            "adaptive" => adaptive = Some(attribute),
            "inflow" => {
                let speed = quantity_in(
                    &attribute.value,
                    None,
                    "m/s",
                    &domain.name,
                    "`inflow` boundary speed",
                )?;
                if !(speed.is_finite() && speed > 0.0) {
                    return Err(LowerError::new(
                        &domain.name,
                        "the `inflow` boundary speed must be positive",
                    ));
                }
                inflow = Some(speed);
            }
            other => {
                return Err(LowerError::new(
                    &domain.name,
                    format!("domain attribute `{other}` is not supported yet"),
                ));
            }
        }
    }
    let box_value = box_value
        .ok_or_else(|| LowerError::new(&domain.name, "the domain needs a `box` attribute"))?;
    let adaptive = adaptive.ok_or_else(|| {
        LowerError::new(
            &domain.name,
            "domains without an `adaptive` range are not supported yet",
        )
    })?;

    let ExprKind::Tuple(axes) = &box_value.value.kind else {
        return Err(LowerError::new(
            &domain.name,
            "`box` must be a pair of ranges, e.g. `(0..2, 0..2)`",
        ));
    };
    if axes.len() != 2 {
        return Err(LowerError::new(
            &domain.name,
            "only two-dimensional boxes are supported yet",
        ));
    }
    let (x0, x1) = range_endpoints(&axes[0])
        .ok_or_else(|| LowerError::new(&domain.name, "`box` axes must be ranges such as `0..2`"))?;
    let (y0, y1) = range_endpoints(&axes[1])
        .ok_or_else(|| LowerError::new(&domain.name, "`box` axes must be ranges such as `0..2`"))?;
    let x0 = length_in(x0, &unit, &domain.name, "box")?;
    let x1 = length_in(x1, &unit, &domain.name, "box")?;
    let y0 = length_in(y0, &unit, &domain.name, "box")?;
    let y1 = length_in(y1, &unit, &domain.name, "box")?;
    if !(x1 > x0 && y1 > y0 && (x1 - x0).is_finite() && (y1 - y0).is_finite()) {
        return Err(LowerError::new(
            &domain.name,
            "`box` ranges must increase, e.g. `(0..2, 0..2)`",
        ));
    }

    let (low, high) = range_endpoints(&adaptive.value).ok_or_else(|| {
        LowerError::new(
            &domain.name,
            "`adaptive` must be a range such as `2mm..5cm`",
        )
    })?;
    let cell_min = length_in(low, "", &domain.name, "adaptive minimum")?;
    let cell_max = length_in(high, "", &domain.name, "adaptive maximum")?;
    if !(cell_max >= cell_min && cell_min > 0.0) {
        return Err(LowerError::new(
            &domain.name,
            "the `adaptive` range must increase, e.g. `2mm..5cm`",
        ));
    }

    Ok(DomainGeometry {
        x0,
        y0,
        x1,
        y1,
        cell_min,
        cell_max,
        inflow,
    })
}

struct DomainGeometry3D {
    origin: [f64; 3],
    extent: [f64; 3],
    cell_min: f64,
    cell_max: f64,
}

fn domain_geometry3d(domain: &Domain) -> Result<DomainGeometry3D, LowerError> {
    if domain.ty.name != "Volume3D" {
        return Err(LowerError::new(
            &domain.name,
            format!(
                "domain type `{}` is not supported yet (only `Volume3D` here)",
                domain.ty.name
            ),
        ));
    }
    if let Some(embedding) = &domain.embedded_in {
        return Err(LowerError::new(
            &domain.name,
            format!("`embedded_in {embedding}` is not supported yet"),
        ));
    }
    let unit = domain
        .ty
        .arg
        .clone()
        .ok_or_else(|| LowerError::new(&domain.name, "the domain needs a coordinate unit"))?;
    if parse_unit(&unit).is_err() {
        return Err(LowerError::new(
            &domain.name,
            format!("coordinate unit `{unit}` is not supported"),
        ));
    }

    let mut box_value = None;
    let mut adaptive = None;
    for attribute in &domain.attributes {
        match attribute.name.as_str() {
            "box" => box_value = Some(attribute),
            "adaptive" => adaptive = Some(attribute),
            other => {
                return Err(LowerError::new(
                    &domain.name,
                    format!("domain attribute `{other}` is not supported yet"),
                ));
            }
        }
    }
    let box_value = box_value
        .ok_or_else(|| LowerError::new(&domain.name, "the domain needs a `box` attribute"))?;
    let adaptive = adaptive.ok_or_else(|| {
        LowerError::new(
            &domain.name,
            "domains without an `adaptive` range are not supported yet",
        )
    })?;

    let ExprKind::Tuple(axes) = &box_value.value.kind else {
        return Err(LowerError::new(
            &domain.name,
            "`box` must be three ranges, e.g. `(0..2, 0..2, 0..2)`",
        ));
    };
    if axes.len() != 3 {
        return Err(LowerError::new(
            &domain.name,
            "a `Volume3D` box needs exactly three ranges, e.g. `(0..2, 0..2, 0..2)`",
        ));
    }
    let mut origin = [0.0; 3];
    let mut extent = [0.0; 3];
    for (axis, range) in axes.iter().enumerate() {
        let (low, high) = range_endpoints(range).ok_or_else(|| {
            LowerError::new(&domain.name, "`box` axes must be ranges such as `0..2`")
        })?;
        let low = length_in(low, &unit, &domain.name, "box")?;
        let high = length_in(high, &unit, &domain.name, "box")?;
        if !(high - low).is_finite() || high <= low {
            return Err(LowerError::new(
                &domain.name,
                "`box` ranges must increase, e.g. `(0..2, 0..2, 0..2)`",
            ));
        }
        origin[axis] = low;
        extent[axis] = high - low;
    }

    let (low, high) = range_endpoints(&adaptive.value).ok_or_else(|| {
        LowerError::new(
            &domain.name,
            "`adaptive` must be a range such as `2mm..5cm`",
        )
    })?;
    let cell_min = length_in(low, "", &domain.name, "adaptive minimum")?;
    let cell_max = length_in(high, "", &domain.name, "adaptive maximum")?;
    if !(cell_max >= cell_min && cell_min > 0.0) {
        return Err(LowerError::new(
            &domain.name,
            "the `adaptive` range must increase, e.g. `2mm..5cm`",
        ));
    }

    Ok(DomainGeometry3D {
        origin,
        extent,
        cell_min,
        cell_max,
    })
}

/// Picks the grid for an open channel: the adaptive coarsest cell, unless
/// `--grid` asks for a square `N x N` lattice.
fn choose_channel_grid(
    domain: &Domain,
    geometry: &DomainGeometry,
    cells: Option<usize>,
) -> Result<Grid2D, LowerError> {
    if let Some(cells) = cells {
        if cells == 0 {
            return Err(LowerError::new(
                &domain.name,
                "`--grid` needs at least one cell per axis",
            ));
        }
        return Grid2D::new(
            geometry.x0,
            geometry.y0,
            geometry.x1,
            geometry.y1,
            cells,
            cells,
        )
        .map_err(|error| {
            LowerError::new(
                &domain.name,
                format!("the grid could not be built from `--grid`: {error}"),
            )
        });
    }
    let cell = geometry.cell_max;
    let nx = (((geometry.x1 - geometry.x0) / cell).round() as usize).max(1);
    let ny = (((geometry.y1 - geometry.y0) / cell).round() as usize).max(1);
    Grid2D::new(geometry.x0, geometry.y0, geometry.x1, geometry.y1, nx, ny).map_err(|error| {
        LowerError::new(
            &domain.name,
            format!("the grid could not be built from the box and adaptive range: {error}"),
        )
    })
}

fn choose_grid(
    domain: &Domain,
    geometry: &DomainGeometry,
    body: &BodyGeometry,
    cells: Option<usize>,
    coupled_flow: bool,
) -> Result<Grid2D, LowerError> {
    if let Some(cells) = cells {
        if cells == 0 {
            return Err(LowerError::new(
                &domain.name,
                "`--grid` needs at least one cell per axis",
            ));
        }
        return Grid2D::new(
            geometry.x0,
            geometry.y0,
            geometry.x1,
            geometry.y1,
            cells,
            cells,
        )
        .map_err(|error| {
            LowerError::new(
                &domain.name,
                format!("the grid could not be built from `--grid`: {error}"),
            )
        });
    }
    // Start from the coarsest cell the adaptive range allows, then refine just
    // enough that the body spans the target number of cells.
    let mut cell = geometry.cell_max;
    let across = if coupled_flow {
        FLOW_BODY_CELLS_ACROSS
    } else {
        BODY_CELLS_ACROSS
    };
    let wanted = 2.0 * body.radius / across;
    if wanted < cell {
        cell = wanted.max(geometry.cell_min);
    }
    let width = geometry.x1 - geometry.x0;
    let height = geometry.y1 - geometry.y0;
    let nx = ((width / cell).round() as usize).max(1);
    let ny = ((height / cell).round() as usize).max(1);
    Grid2D::new(geometry.x0, geometry.y0, geometry.x1, geometry.y1, nx, ny).map_err(|error| {
        LowerError::new(
            &domain.name,
            format!("the grid could not be built from the box and adaptive range: {error}"),
        )
    })
}

fn choose_grid3d(
    domain: &Domain,
    geometry: &DomainGeometry3D,
    body: &BodyGeometry3D,
    cells: Option<usize>,
    coupled_flow: bool,
) -> Result<Grid3D, LowerError> {
    if let Some(cells) = cells {
        if cells == 0 {
            return Err(LowerError::new(
                &domain.name,
                "`--grid` needs at least one cell per axis",
            ));
        }
        return Grid3D::new(
            geometry.origin[0],
            geometry.origin[1],
            geometry.origin[2],
            geometry.origin[0] + geometry.extent[0],
            geometry.origin[1] + geometry.extent[1],
            geometry.origin[2] + geometry.extent[2],
            cells,
            cells,
            cells,
        )
        .map_err(|error| {
            LowerError::new(
                &domain.name,
                format!("the grid could not be built from `--grid`: {error}"),
            )
        });
    }
    // Start from the coarsest cell the adaptive range allows, then refine just
    // enough that the body spans the target number of cells. All three axes
    // share one cell size, as in 2D.
    let mut cell = geometry.cell_max;
    let across = if coupled_flow {
        FLOW_BODY_CELLS_3D_ACROSS
    } else {
        BODY_CELLS_3D_ACROSS
    };
    let wanted = 2.0 * body.radius / across;
    if wanted < cell {
        cell = wanted.max(geometry.cell_min);
    }
    let counts = geometry
        .extent
        .map(|extent| ((extent / cell).round() as usize).max(1));
    Grid3D::new(
        geometry.origin[0],
        geometry.origin[1],
        geometry.origin[2],
        geometry.origin[0] + geometry.extent[0],
        geometry.origin[1] + geometry.extent[1],
        geometry.origin[2] + geometry.extent[2],
        counts[0],
        counts[1],
        counts[2],
    )
    .map_err(|error| {
        LowerError::new(
            &domain.name,
            format!("the grid could not be built from the box and adaptive range: {error}"),
        )
    })
}

struct BodyGeometry {
    centre: [f64; 2],
    radius: f64,
    velocity: [f64; 2],
    angular_velocity: f64,
    gravity: [f64; 2],
}

impl BodyGeometry {
    /// Whether gravity or a declared initial velocity/angular velocity
    /// releases the body rather than holding it.
    fn released(&self) -> bool {
        self.gravity != [0.0, 0.0] || self.velocity != [0.0, 0.0] || self.angular_velocity != 0.0
    }
}

fn body_geometry(body: &Body) -> Result<BodyGeometry, LowerError> {
    if body.ty.name != "RigidBody" {
        return Err(LowerError::new(
            &body.name,
            format!(
                "body type `{}` is not supported yet (only `RigidBody`)",
                body.ty.name
            ),
        ));
    }
    let mut shape = None;
    let mut position = None;
    let mut velocity = None;
    let mut angular_velocity = None;
    let mut gravity = None;
    for member in &body.entries {
        let Member::Property(binding) = member else {
            continue;
        };
        match binding.name.as_str() {
            "shape" => shape = Some(&binding.value),
            "pos" => position = Some(&binding.value),
            "vel" => velocity = Some(vector_in(&binding.value, None, "m/s", &body.name, "`vel`")?),
            "omega" => {
                angular_velocity = Some(quantity_in(
                    &binding.value,
                    None,
                    "rad/s",
                    &body.name,
                    "`omega`",
                )?)
            }
            "gravity" => {
                gravity = Some(vector_in(
                    &binding.value,
                    None,
                    "m/s^2",
                    &body.name,
                    "`gravity`",
                )?)
            }
            other => {
                return Err(LowerError::new(
                    &body.name,
                    format!("body property `{other}` is not supported yet"),
                ));
            }
        }
    }
    let shape = shape.ok_or_else(|| LowerError::new(&body.name, "the body needs a `shape`"))?;
    let ExprKind::Call { callee, args } = &shape.kind else {
        return Err(LowerError::new(
            &body.name,
            "`shape` must be a `Circle2D(radius: …)` call",
        ));
    };
    let ExprKind::Ident(shape_name) = &callee.kind else {
        return Err(LowerError::new(&body.name, "`shape` must be a named shape"));
    };
    if shape_name != "Circle2D" {
        return Err(LowerError::new(
            &body.name,
            format!("shape `{shape_name}` is not supported yet (only `Circle2D`)"),
        ));
    }
    unique_arguments(args, &body.name)?;
    let mut radius = None;
    for argument in args {
        match argument {
            Argument::Named { name, value } if name == "radius" => {
                radius = Some(length_in(value, "", &body.name, "shape radius")?);
            }
            Argument::Named { name, .. } => {
                return Err(LowerError::new(
                    &body.name,
                    format!("shape argument `{name}` is not supported yet"),
                ));
            }
            Argument::Positional(_) => {
                return Err(LowerError::new(
                    &body.name,
                    "positional shape arguments are not supported yet",
                ));
            }
        }
    }
    let radius = radius
        .ok_or_else(|| LowerError::new(&body.name, "`Circle2D` needs a `radius` argument"))?;
    if radius <= 0.0 {
        return Err(LowerError::new(
            &body.name,
            "the body radius must be positive",
        ));
    }

    let position = position.ok_or_else(|| LowerError::new(&body.name, "the body needs a `pos`"))?;
    let centre = point_in(position, &body.name, "pos")?;
    Ok(BodyGeometry {
        centre,
        radius,
        velocity: velocity.unwrap_or([0.0, 0.0]),
        angular_velocity: angular_velocity.unwrap_or(0.0),
        gravity: gravity.unwrap_or([0.0, 0.0]),
    })
}

struct BodyGeometry3D {
    centre: [f64; 3],
    radius: f64,
    velocity: [f64; 3],
    angular_velocity: [f64; 3],
    gravity: [f64; 3],
}

impl BodyGeometry3D {
    /// Whether gravity or a declared initial velocity/angular velocity
    /// releases the body rather than holding it.
    fn released(&self) -> bool {
        self.gravity != [0.0; 3] || self.velocity != [0.0; 3] || self.angular_velocity != [0.0; 3]
    }
}

fn body_geometry3d(body: &Body) -> Result<BodyGeometry3D, LowerError> {
    if body.ty.name != "RigidBody" {
        return Err(LowerError::new(
            &body.name,
            format!(
                "body type `{}` is not supported yet (only `RigidBody`)",
                body.ty.name
            ),
        ));
    }
    let mut shape = None;
    let mut position = None;
    let mut velocity = None;
    let mut angular_velocity = None;
    let mut gravity = None;
    for member in &body.entries {
        let Member::Property(binding) = member else {
            continue;
        };
        match binding.name.as_str() {
            "shape" => shape = Some(&binding.value),
            "pos" => position = Some(&binding.value),
            "vel" => {
                velocity = Some(vector3_in(
                    &binding.value,
                    None,
                    "m/s",
                    &body.name,
                    "`vel`",
                )?)
            }
            "omega" => {
                angular_velocity = Some(vector3_in(
                    &binding.value,
                    None,
                    "rad/s",
                    &body.name,
                    "`omega`",
                )?)
            }
            "gravity" => {
                gravity = Some(vector3_in(
                    &binding.value,
                    None,
                    "m/s^2",
                    &body.name,
                    "`gravity`",
                )?)
            }
            other => {
                return Err(LowerError::new(
                    &body.name,
                    format!("body property `{other}` is not supported yet"),
                ));
            }
        }
    }
    let shape = shape.ok_or_else(|| LowerError::new(&body.name, "the body needs a `shape`"))?;
    let ExprKind::Call { callee, args } = &shape.kind else {
        return Err(LowerError::new(
            &body.name,
            "`shape` must be a `Sphere3D(radius: …)` call",
        ));
    };
    let ExprKind::Ident(shape_name) = &callee.kind else {
        return Err(LowerError::new(&body.name, "`shape` must be a named shape"));
    };
    if shape_name != "Sphere3D" {
        return Err(LowerError::new(
            &body.name,
            format!("shape `{shape_name}` is not supported yet (only `Sphere3D`)"),
        ));
    }
    unique_arguments(args, &body.name)?;
    let mut radius = None;
    for argument in args {
        match argument {
            Argument::Named { name, value } if name == "radius" => {
                radius = Some(length_in(value, "", &body.name, "shape radius")?);
            }
            Argument::Named { name, .. } => {
                return Err(LowerError::new(
                    &body.name,
                    format!("shape argument `{name}` is not supported yet"),
                ));
            }
            Argument::Positional(_) => {
                return Err(LowerError::new(
                    &body.name,
                    "positional shape arguments are not supported yet",
                ));
            }
        }
    }
    let radius = radius
        .ok_or_else(|| LowerError::new(&body.name, "`Sphere3D` needs a `radius` argument"))?;
    if radius <= 0.0 {
        return Err(LowerError::new(
            &body.name,
            "the body radius must be positive",
        ));
    }

    let position = position.ok_or_else(|| LowerError::new(&body.name, "the body needs a `pos`"))?;
    let centre = point_in3d(position, &body.name, "pos")?;
    Ok(BodyGeometry3D {
        centre,
        radius,
        velocity: velocity.unwrap_or([0.0; 3]),
        angular_velocity: angular_velocity.unwrap_or([0.0; 3]),
        gravity: gravity.unwrap_or([0.0; 3]),
    })
}

fn point_in3d(expr: &Expr, declaration: &str, what: &str) -> Result<[f64; 3], LowerError> {
    let (items, unit) = match &expr.kind {
        ExprKind::Quantity { value, unit } => match &value.kind {
            ExprKind::Tuple(items) => (items, Some(unit.text.as_str())),
            _ => {
                return Err(LowerError::new(
                    declaration,
                    format!("`{what}` must be a three-component quantity"),
                ));
            }
        },
        ExprKind::Tuple(items) => (items, None),
        _ => {
            return Err(LowerError::new(
                declaration,
                format!("`{what}` must be a three-component tuple"),
            ));
        }
    };
    if items.len() != 3 {
        return Err(LowerError::new(
            declaration,
            format!("`{what}` must have exactly three components"),
        ));
    }
    let default = unit.unwrap_or("m");
    Ok([
        quantity_in(&items[0], Some(default), "m", declaration, what)?,
        quantity_in(&items[1], Some(default), "m", declaration, what)?,
        quantity_in(&items[2], Some(default), "m", declaration, what)?,
    ])
}

fn check_solid_domain(law: &Law, body: &str) -> Result<(), LowerError> {
    if matches!(law.over.as_ref(), Some(DomainSet::Name(name)) if name == body) {
        Ok(())
    } else {
        Err(LowerError::new(
            &law.name,
            format!("the solid thermal law must be declared over the body `{body}`"),
        ))
    }
}

fn check_fluid_domain(law: &Law, domain: &str, body: &str) -> Result<(), LowerError> {
    let supported = match &law.over {
        Some(DomainSet::Name(name)) => name == domain,
        Some(DomainSet::Diff(left, right)) => matches!((left.as_ref(), right.as_ref()),
            (DomainSet::Name(a), DomainSet::Name(b)) if a == domain && b == body),
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(LowerError::new(
            &law.name,
            format!("the fluid law must be declared over `{domain}` or `{domain} \\ {body}`"),
        ))
    }
}

/// What a couple's `traction` binding declares.
enum CoupleTraction {
    /// No `traction` binding; the Brinkman penalization is the default.
    None,
    /// A constant `Vector<Pa>` quantity that can be integrated over the body.
    Constant([f64; 2]),
    /// A `traction` binding that is not a constant vector (for example a
    /// stress-derived `sigma · n_out`); the Brinkman default is kept.
    Symbolic,
}

impl CoupleTraction {
    fn declared(&self) -> Option<[f64; 2]> {
        match self {
            CoupleTraction::Constant(traction) => Some(*traction),
            _ => None,
        }
    }
}

/// Reads the `traction` binding of a couple. The checker has already required
/// it to be a `Vector<Pa>` force per area; here a constant quantity is lowered
/// into a uniform surface traction and an expression-valued binding stays on
/// the Brinkman default.
fn declared_traction(couple: &Couple) -> Result<CoupleTraction, LowerError> {
    let Some(value) = couple.body.iter().find_map(|statement| match statement {
        Stmt::Let { name, value, .. } if name.eq_ignore_ascii_case("traction") => Some(value),
        _ => None,
    }) else {
        return Ok(CoupleTraction::None);
    };
    let constant = match &value.kind {
        ExprKind::Quantity { value, .. } => {
            matches!(&value.kind, ExprKind::Tuple(items) if items.len() == 2)
        }
        ExprKind::Tuple(items) => items.len() == 2,
        _ => false,
    };
    if !constant {
        return Ok(CoupleTraction::Symbolic);
    }
    let traction = vector_in(value, None, "Pa", &couple.name, "the declared `traction`")?;
    Ok(CoupleTraction::Constant(traction))
}

/// Total force on a unit-depth circular body of `radius` from a uniform
/// surface traction: `traction × perimeter`, in N.
fn integrated_traction_force(traction: &CoupleTraction, radius: f64) -> Option<[f64; 2]> {
    let [tx, ty] = traction.declared()?;
    let perimeter = std::f64::consts::TAU * radius;
    Some([tx * perimeter, ty * perimeter])
}

/// What a 3D couple's `traction` binding declares.
enum CoupleTraction3D {
    /// No `traction` binding; the Brinkman penalization is the default.
    None,
    /// A constant `Vector<Pa>` quantity that can be integrated over the sphere.
    Constant([f64; 3]),
    /// A `traction` binding that is not a constant vector (for example a
    /// stress-derived `sigma · n_out`); the Brinkman default is kept.
    Symbolic,
}

impl CoupleTraction3D {
    fn declared(&self) -> Option<[f64; 3]> {
        match self {
            CoupleTraction3D::Constant(traction) => Some(*traction),
            _ => None,
        }
    }
}

/// Reads the `traction` binding of a 3D couple. The checker has already
/// required it to be a `Vector<Pa>` force per area; here a constant quantity
/// is lowered into a uniform surface traction and an expression-valued binding
/// stays on the Brinkman default.
fn declared_traction3d(couple: &Couple) -> Result<CoupleTraction3D, LowerError> {
    let Some(value) = couple.body.iter().find_map(|statement| match statement {
        Stmt::Let { name, value, .. } if name.eq_ignore_ascii_case("traction") => Some(value),
        _ => None,
    }) else {
        return Ok(CoupleTraction3D::None);
    };
    let constant = match &value.kind {
        ExprKind::Quantity { value, .. } => {
            matches!(&value.kind, ExprKind::Tuple(items) if items.len() == 3)
        }
        ExprKind::Tuple(items) => items.len() == 3,
        _ => false,
    };
    if !constant {
        return Ok(CoupleTraction3D::Symbolic);
    }
    let traction = vector3_in(value, None, "Pa", &couple.name, "the declared `traction`")?;
    Ok(CoupleTraction3D::Constant(traction))
}

/// Total force on a sphere of `radius` from a uniform surface traction:
/// `traction × 4πR²`, in N.
fn integrated_traction_force3d(traction: &CoupleTraction3D, radius: f64) -> Option<[f64; 3]> {
    let [tx, ty, tz] = traction.declared()?;
    let area = 4.0 * std::f64::consts::PI * radius * radius;
    Some([tx * area, ty * area, tz * area])
}

fn binary(expr: &Expr, expected: BinOp) -> Option<(&Expr, &Expr)> {
    match &expr.kind {
        ExprKind::Binary { op, lhs, rhs } if *op == expected => Some((lhs, rhs)),
        _ => None,
    }
}

fn ident(expr: &Expr, expected: &str) -> bool {
    matches!(&expr.kind, ExprKind::Ident(name) if name == expected)
}

fn law_mentions_ident(law: &Law, target: &str) -> bool {
    let mut found = false;
    for stmt in &law.body {
        visit_stmt(stmt, &mut |expr| {
            if ident(expr, target) {
                found = true;
            }
        });
    }
    found
}

fn constant_scalar(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse::<f64>().ok().filter(|v| v.is_finite()),
        ExprKind::Quantity { value, .. } => constant_scalar(value),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => constant_scalar(expr).map(|v| -v),
        _ => None,
    }
}

/// A qualified material parameter selects the named phase independently
/// for each coefficient (e.g. m.Liquid.rho multiplied by m.cp).
fn property_phase(expr: &Expr) -> Option<&str> {
    if let ExprKind::Member { base, .. } = &expr.kind
        && let ExprKind::Member { name, .. } = &base.kind
    {
        Some(name)
    } else {
        None
    }
}

fn property_of(expr: &Expr, owner: &str, key: &str) -> bool {
    matches!(&expr.kind, ExprKind::Member { base, name } if name == key && (ident(base, owner)
        || matches!(&base.kind, ExprKind::Member {base: material, ..} if ident(material, owner))))
}

/// Check the incompressible Newtonian equation that the projection solver
/// advances. Only an applied Boussinesq force enables buoyancy. In particular,
/// the transpose in `(∇v)^T` does not refer to the temperature field `T`.
///
/// Returns the buoyant force the law applies, if any.
fn check_momentum_law<'a>(
    law: &'a Law,
    fluid_material: ThermalBinding<'_>,
    velocity: Option<&str>,
    temperature: &str,
    fields: &[&Field],
) -> Result<Option<BuoyantForce<'a>>, LowerError> {
    let unsupported = || {
        LowerError::new(
            &law.name,
            "unsupported momentum equation: expected incompressible Newtonian flow with optional Boussinesq buoyancy",
        )
    };
    let [material] = law.params.as_slice() else {
        return Err(unsupported());
    };
    if material.ty.name != fluid_material.name {
        return Err(LowerError::new(
            &law.name,
            "momentum and heat must use the same fluid material",
        ));
    }
    let velocity = velocity.ok_or_else(unsupported)?;
    let is_velocity = |expr: &Expr| ident(expr, velocity);
    let property = |expr: &Expr, name| {
        property_of(expr, &material.name, name) && property_phase(expr).is_none()
    };
    let density = |expr: &Expr| {
        property_of(expr, &material.name, fluid_material.density)
            && property_phase(expr) == fluid_material.density_phase
    };
    let binding = |name: &str| {
        law.body.iter().find_map(|statement| match statement {
            Stmt::Let {
                name: id, value, ..
            } if name == id => Some(value),
            _ => None,
        })
    };
    let mut momentum = None;
    let mut incompressible = false;
    for statement in &law.body {
        if let Stmt::Equation { lhs, rhs, .. } = statement {
            if matches!(&lhs.kind, ExprKind::Divergence(v) if is_velocity(v)) {
                if incompressible
                    || quantity_in(rhs, Some("1/s"), "1/s", &law.name, "velocity divergence")?
                        != 0.0
                {
                    return Err(unsupported());
                }
                incompressible = true;
            } else if momentum.replace((lhs, rhs)).is_some() {
                return Err(unsupported());
            }
        } else if !matches!(statement, Stmt::Let { .. }) {
            return Err(unsupported());
        }
    }
    let (lhs, rhs) = momentum.ok_or_else(unsupported)?;
    let (rho, acceleration) = binary(lhs, BinOp::Mul).ok_or_else(unsupported)?;
    if !incompressible || !density(rho) {
        return Err(unsupported());
    }
    if !matches!(&acceleration.kind, ExprKind::MaterialDerivative(v) if is_velocity(v)) {
        let (local, advective) = binary(acceleration, BinOp::Add).ok_or_else(unsupported)?;
        let (transport, v) = binary(advective, BinOp::Mul).ok_or_else(unsupported)?;
        let (carrier, grad) = binary(transport, BinOp::Dot).ok_or_else(unsupported)?;
        if !matches!(&local.kind, ExprKind::Partial { var, expr } if var == "t" && is_velocity(expr))
            || !is_velocity(v)
            || !is_velocity(carrier)
            || !matches!(&grad.kind, ExprKind::GradOp)
        {
            return Err(unsupported());
        }
    }

    let (stress, force) = match binary(rhs, BinOp::Add) {
        Some((stress, force)) => (stress, Some(force)),
        None => (rhs, None),
    };
    let ExprKind::Divergence(stress) = &stress.kind else {
        return Err(unsupported());
    };
    let resolve = |expr: &Expr| match &expr.kind {
        ExprKind::Ident(name) => binding(name),
        _ => None,
    };
    let stress = resolve(stress).unwrap_or(stress);
    let (isotropic, viscous) = binary(stress, BinOp::Add).ok_or_else(unsupported)?;
    let (pressure, identity) = binary(isotropic, BinOp::Mul).ok_or_else(unsupported)?;
    let (mu, strain) = binary(viscous, BinOp::Mul).ok_or_else(unsupported)?;
    // With constant viscosity and zero divergence, the transposed gradient
    // contributes grad(div(v)) = 0 to the momentum equation. The periodic
    // flow models use the equivalent Laplacian form.
    let gradient = if let Some((gradient, transpose)) = binary(strain, BinOp::Add) {
        let (transposed, exponent) = binary(transpose, BinOp::Pow).ok_or_else(unsupported)?;
        if transposed != gradient || !ident(exponent, "T") {
            return Err(unsupported());
        }
        gradient
    } else {
        strain
    };
    let pascal = parse_unit("Pa").expect("pressure unit is valid");
    let is_pressure = |expr: &Expr| {
        fields.iter().any(|field| {
            ident(expr, &field.name)
                && field.ty.name == "Scalar"
                && field.ty.marker.as_deref() == Some("Cell")
                && field.ty.unit.as_ref().is_some_and(|unit| {
                    parse_unit(&unit.text).is_ok_and(|unit| unit.compatible(&pascal))
                })
        })
    };
    if !matches!(&pressure.kind, ExprKind::Unary { op: UnaryOp::Neg, expr } if is_pressure(expr))
        || !ident(identity, "I")
        || !property(mu, "mu")
        || !matches!(&gradient.kind, ExprKind::Grad(v) if is_velocity(v))
    {
        return Err(unsupported());
    }

    let Some(force) = force else { return Ok(None) };
    let force = resolve(force).unwrap_or(force);
    let (weight, expansion) = binary(force, BinOp::Mul).ok_or_else(unsupported)?;
    let (rho, gravity) = binary(weight, BinOp::Mul).ok_or_else(unsupported)?;
    let (one, change) = binary(expansion, BinOp::Sub).ok_or_else(unsupported)?;
    let (beta, delta) = binary(change, BinOp::Mul).ok_or_else(unsupported)?;
    let (t, reference) = binary(delta, BinOp::Sub).ok_or_else(unsupported)?;
    if !density(rho)
        || !ident(gravity, "g")
        || number(one) != Some(1.0)
        || !property(beta, "beta")
        || !ident(t, temperature)
        || !property(reference, "T_ref")
    {
        return Err(unsupported());
    }
    Ok(Some(BuoyantForce {
        gravity: binding("g"),
    }))
}

/// The Boussinesq force of a momentum law.
struct BuoyantForce<'a> {
    /// The law's own `let g`, when it has one.
    gravity: Option<&'a Expr>,
}

/// The gravity that acts on the fluid, and where it came from.
///
/// Fluid and body share one gravity, so the law's `g` and the body's `gravity`
/// must agree when both are given. Either one alone sets it, and standard
/// gravity applies only when the source gives neither.
fn buoyancy_gravity<const N: usize>(
    declared: Option<[f64; N]>,
    body: Option<[f64; N]>,
    standard: [f64; N],
    law: &str,
) -> Result<([f64; N], &'static str), LowerError> {
    match (declared, body) {
        (Some(declared), Some(body)) if declared != body => Err(LowerError::new(
            law,
            format!(
                "`g` is {declared:?} m/s² but the body's `gravity` is {body:?} m/s²; the fluid \
                 and the body share one gravity"
            ),
        )),
        (Some(declared), _) => Ok((declared, "declared by the law")),
        (None, Some(body)) => Ok((body, "the body's declared gravity")),
        (None, None) => Ok((standard, "standard gravity; none is declared")),
    }
}

/// The exact material properties and temperature selected by a heat law.
/// A material may define both a reference and a current density.
#[derive(Clone, Copy)]
struct ThermalBinding<'a> {
    name: &'a str,
    density: &'static str,
    density_phase: Option<&'a str>,
    cp_phase: Option<&'a str>,
    k_phase: Option<&'a str>,
    temperature: &'a str,
}

/// The solver builds the capacity and conductivity directly from the material.
/// Only lower equations for which that substitution represents the written law.
fn check_energy_law<'a>(
    law: &'a Law,
    field: &'a Field,
    solid: Option<&Body>,
    velocity: Option<&str>,
    advects: bool,
    items: &[Item],
) -> Result<ThermalBinding<'a>, LowerError> {
    let unsupported = || {
        LowerError::new(
            &law.name,
            "unsupported energy equation: expected density * cp * temperature rate == div(k * grad(temperature))",
        )
    };
    let [material] = law.params.as_slice() else {
        return Err(unsupported());
    };
    if solid.is_some_and(|body| body.ty.arg.as_ref() != Some(&material.ty.name)) {
        return Err(LowerError::new(
            &law.name,
            "the thermal law must use the body's material",
        ));
    }
    let mut local_bindings = std::collections::BTreeSet::new();
    for stmt in &law.body {
        if let Stmt::Let { name, .. } = stmt {
            local_bindings.insert(name.as_str());
        }
    }
    let mut conservation = None;
    for stmt in &law.body {
        match stmt {
            Stmt::Let { .. } => {}
            Stmt::Equation {
                lhs,
                rhs:
                    Expr {
                        kind: ExprKind::Divergence(flux),
                        ..
                    },
                ..
            } => {
                if conservation.replace((lhs, flux)).is_some() {
                    return Err(unsupported());
                }
            }
            Stmt::Equation { lhs, rhs, .. } => {
                let is_local_check = matches!(&lhs.kind, ExprKind::Ident(name) if local_bindings.contains(name.as_str()))
                    && constant_scalar(rhs).is_some();
                if !is_local_check {
                    return Err(unsupported());
                }
                check_local(law, lhs, rhs, items)
                    .map_err(|detail| LowerError::new(&law.name, detail))?;
            }
            Stmt::Assign { op, value, .. } => {
                let is_noop_delta = matches!(
                    op,
                    physis_syntax::ast::AssignOp::Add | physis_syntax::ast::AssignOp::Sub
                ) && constant_scalar(value) == Some(0.0);
                if !is_noop_delta {
                    return Err(unsupported());
                }
            }
        }
    }
    let Some((lhs, flux)) = conservation else {
        return Err(unsupported());
    };
    let property = |expr: &Expr, key: &str| property_of(expr, &material.name, key);
    let temperature =
        |expr: &Expr| matches!(&expr.kind, ExprKind::Ident(name) if name == &field.name);
    let gradient = |expr: &Expr| matches!(&expr.kind, ExprKind::Grad(inner) if temperature(inner));
    let (k, grad) = binary(flux, BinOp::Mul).ok_or_else(unsupported)?;
    if !property(k, "k") || !gradient(grad) {
        return Err(unsupported());
    }

    let (capacity, rate) = binary(lhs, BinOp::Mul).ok_or_else(unsupported)?;
    let (density, cp) = binary(capacity, BinOp::Mul).ok_or_else(unsupported)?;
    let density_phase = property_phase(density);
    let density = ["rho", "rho0"]
        .into_iter()
        .find(|key| property(density, key))
        .ok_or_else(unsupported)?;
    if !property(cp, "cp") {
        return Err(unsupported());
    }
    let partial = |expr: &Expr| matches!(&expr.kind, ExprKind::Partial { var, expr } if var == "t" && temperature(expr));
    let supported = match &rate.kind {
        ExprKind::MaterialDerivative(expr) => solid.is_some() && temperature(expr),
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            solid.is_none()
                && partial(lhs)
                && matches!(&rhs.kind, ExprKind::Binary { op: BinOp::Dot, lhs: v, rhs: grad }
                if matches!(&v.kind, ExprKind::Ident(name) if Some(name.as_str()) == velocity)
                    && gradient(grad))
        }
        _ => !advects && partial(rate),
    };
    if !supported {
        return Err(unsupported());
    }
    Ok(ThermalBinding {
        name: &material.ty.name,
        density,
        density_phase,
        cp_phase: property_phase(cp),
        k_phase: property_phase(k),
        temperature: &field.name,
    })
}

fn restricted_to<'a>(expr: &'a Expr, surface: &str) -> Option<&'a Expr> {
    match &expr.kind {
        ExprKind::Restrict {
            base,
            surface: name,
        } if surface == name => Some(base),
        _ => None,
    }
}

/// Match the normal component of Fourier's law, `-k * ∇T · n_out`.
fn normal_heat_flux(
    expr: &Expr,
    material: ThermalBinding<'_>,
    temperature: impl Fn(&Expr) -> bool,
) -> bool {
    let Some((flux, normal)) = binary(expr, BinOp::Dot) else {
        return false;
    };
    let Some((coefficient, gradient)) = binary(flux, BinOp::Mul) else {
        return false;
    };
    ident(normal, "n_out")
        && matches!(&coefficient.kind, ExprKind::Unary { op: UnaryOp::Neg, expr } if property_of(expr, material.name, "k") && property_phase(expr) == material.k_phase)
        && matches!(&gradient.kind, ExprKind::Grad(inner) if temperature(inner))
}

fn momentum_stress_binding(law: &Law) -> Option<&str> {
    law.body.iter().find_map(|stmt| {
        let Stmt::Equation { rhs, .. } = stmt else {
            return None;
        };
        let stress = binary(rhs, BinOp::Add).map_or(rhs, |(lhs, _)| lhs);
        let ExprKind::Divergence(operand) = &stress.kind else {
            return None;
        };
        let ExprKind::Ident(name) = &operand.kind else {
            return None;
        };
        Some(name.as_str())
    })
}

fn check_couple(
    couple: &Couple,
    domain: &Domain,
    body: &Body,
    fluid_binding: ThermalBinding<'_>,
    solid_binding: ThermalBinding<'_>,
    velocity: Option<&str>,
    stress_name: &str,
) -> Result<(), LowerError> {
    let supported = matches!(
        &couple.on,
        DomainSet::Boundary(inner)
            if matches!(inner.as_ref(), DomainSet::Inter(left, right)
                if matches!((left.as_ref(), right.as_ref()),
                    (DomainSet::Name(a), DomainSet::Name(b))
                        if (a == &domain.name && b == &body.name)
                            || (a == &body.name && b == &domain.name)))
    );
    if !supported {
        return Err(LowerError::new(
            &couple.name,
            "only `on S = ∂(domain ∩ body)` interfaces are supported yet",
        ));
    }

    let fluid = |expr: &Expr| ident(expr, fluid_binding.temperature);
    let solid = |expr: &Expr| property_of(expr, &body.name, solid_binding.temperature);
    let flux = |a: &Expr, b: &Expr| {
        normal_heat_flux(a, fluid_binding, fluid) && normal_heat_flux(b, solid_binding, solid)
    };
    let arm = |expr: &Expr| {
        binary(expr, BinOp::Sub)
            .is_some_and(|(x, pos)| ident(x, "x") && property_of(pos, &body.name, "pos"))
    };
    // The immersed-boundary solver imposes v = V + ω × (x - X).
    let no_slip = |lhs: &Expr, rhs: &Expr| {
        let Some(v) = restricted_to(lhs, &couple.surface) else {
            return false;
        };
        let Some((translation, rotation)) = binary(rhs, BinOp::Add) else {
            return false;
        };
        let Some((omega, offset)) = binary(rotation, BinOp::Cross) else {
            return false;
        };
        velocity.is_some_and(|name| ident(v, name))
            && property_of(translation, &body.name, "vel")
            && property_of(omega, &body.name, "omega")
            && arm(offset)
    };
    let mut continuous = false;
    let mut traction = None;
    let mut force = false;
    let mut torque = false;
    for statement in &couple.body {
        if let Stmt::Equation { lhs, rhs, .. } = statement
            && let (Some(a), Some(b)) = (
                restricted_to(lhs, &couple.surface),
                restricted_to(rhs, &couple.surface),
            )
        {
            if (fluid(a) && solid(b)) || (fluid(b) && solid(a)) {
                continuous = true;
                continue;
            }
            if flux(a, b) || flux(b, a) {
                continue;
            }
        }
        // The solver applies only the reference stress traction, force and
        // torque. Reject a different mechanical model before building it.
        match statement {
            Stmt::Equation { lhs, rhs, .. } if no_slip(lhs, rhs) || no_slip(rhs, lhs) => continue,
            Stmt::Let { name, value, .. }
                if traction.is_none()
                    && (matches!(&value.kind, ExprKind::Tuple(_) | ExprKind::Quantity { .. })
                        && name.eq_ignore_ascii_case("traction")
                        || binary(value, BinOp::Dot).is_some_and(|(stress, normal)| {
                            ident(stress, stress_name) && ident(normal, "n_out")
                        })) =>
            {
                traction = Some(name.as_str());
                continue;
            }
            // Pure heat-transfer examples explicitly add a zero load.
            Stmt::Assign {
                target,
                op: AssignOp::Add,
                value,
                ..
            } if property_of(target, &body.name, "ext_force")
                && (if domain.ty.name == "Volume3D" {
                    vector3_in(value, None, "N", &couple.name, "force").is_ok_and(|f| f == [0.; 3])
                } else {
                    vector_in(value, None, "N", &couple.name, "force").is_ok_and(|f| f == [0.; 2])
                }) =>
            {
                continue;
            }
            Stmt::Assign {
                target,
                op: AssignOp::Add,
                value:
                    Expr {
                        kind:
                            ExprKind::Integral {
                                surface: Some(surface),
                                integrand,
                                measure: Some(measure),
                            },
                        ..
                    },
                ..
            } if surface == &couple.surface && measure == "dA" => {
                let is_traction = |term: &Expr| traction.is_some_and(|name| ident(term, name));
                if !force && property_of(target, &body.name, "ext_force") && is_traction(integrand)
                {
                    force = true;
                    continue;
                }
                if !torque
                    && property_of(target, &body.name, "ext_torque")
                    && binary(integrand, BinOp::Cross)
                        .is_some_and(|(offset, load)| arm(offset) && is_traction(load))
                {
                    torque = true;
                    continue;
                }
            }
            _ => {}
        }
        let mut thermal = false;
        visit_stmt(statement, &mut |expr| thermal |= fluid(expr) || solid(expr));
        return Err(LowerError::new(
            &couple.name,
            if thermal {
                "unsupported thermal interface equation: only temperature continuity and normal heat flux are supported"
            } else {
                "unsupported mechanical interface equation: expected rigid-body no-slip or the reference stress traction, force or torque"
            },
        ));
    }
    if !continuous {
        return Err(LowerError::new(
            &couple.name,
            "only temperature continuity between the fluid and the body is supported yet",
        ));
    }
    Ok(())
}

/// The Boussinesq buoyancy a coupled flow integrates for its material density.
#[derive(Clone, Copy)]
struct BoussinesqDensity {
    rho0: f64,
    beta: f64,
    t_ref: f64,
}

/// Evaluates the named material's `constitutive` relations and appends the
/// lowering notes that say what the solver does with each one.
fn append_constitutive_notes(
    notes: &mut Vec<String>,
    materials: &[&AstMaterial],
    material_name: &str,
    temperature_field: &str,
    reference_temperature: f64,
    boussinesq: Option<BoussinesqDensity>,
) -> Result<(), LowerError> {
    let material = materials
        .iter()
        .copied()
        .find(|material| material.name == material_name)
        .ok_or_else(|| LowerError::new(material_name, "material is not declared"))?;
    notes.extend(constitutive_notes(
        material,
        temperature_field,
        reference_temperature,
        boussinesq,
    ));
    Ok(())
}

/// Reports what a solver path does with a material's `constitutive` relations.
///
/// Each relation is evaluated once at lowering time: a constant relation to a
/// value, and a relation linear in the path's temperature field to the value at
/// `reference_temperature` and its slope. `boussinesq` is present when the
/// coupled flow integrates a Boussinesq buoyancy term, so a linear density
/// relation can be matched against the solver's linearisation.
fn constitutive_notes(
    material: &AstMaterial,
    temperature_field: &str,
    reference_temperature: f64,
    boussinesq: Option<BoussinesqDensity>,
) -> Vec<String> {
    evaluate_material(
        material,
        Some(temperature_field),
        Some(reference_temperature),
    )
    .into_iter()
    .map(|(target, evaluation)| {
        constitutive_note(
            material,
            &target,
            &evaluation,
            temperature_field,
            reference_temperature,
            boussinesq,
        )
    })
    .collect()
}

fn constitutive_note(
    material: &AstMaterial,
    target: &str,
    evaluation: &ConstitutiveEvaluation,
    temperature_field: &str,
    reference_temperature: f64,
    boussinesq: Option<BoussinesqDensity>,
) -> String {
    let unit = target_unit(material, target);
    let prefix = format!("constitutive `{target}` in material `{}`", material.name);
    match evaluation {
        ConstitutiveEvaluation::Constant(value) => format!(
            "{prefix}: evaluated at lowering to {}; the solver uses the constant binding `{target}`",
            quantity_text(*value, unit.as_ref())
        ),
        ConstitutiveEvaluation::Linear {
            at_reference,
            per_kelvin,
        } => {
            let mut note = format!(
                "{prefix}: evaluated at T_ref = {reference_temperature} K to {} with slope {} in \
                 `{temperature_field}`",
                quantity_text(*at_reference, unit.as_ref()),
                slope_text(*per_kelvin, unit.as_ref())
            );
            if target == "rho"
                && let Some(boussinesq) = boussinesq
            {
                let expected_slope = -boussinesq.rho0 * boussinesq.beta;
                if close_enough(*at_reference, boussinesq.rho0)
                    && close_enough(*per_kelvin, expected_slope)
                {
                    note.push_str(&format!(
                        "; matches the Boussinesq buoyancy the coupled flow integrates from rho0 = \
                         {}, beta = {:e} 1/K and T_ref = {} K",
                        quantity_text(boussinesq.rho0, unit.as_ref()),
                        boussinesq.beta,
                        boussinesq.t_ref
                    ));
                } else {
                    note.push_str(&format!(
                        "; the coupled flow's Boussinesq buoyancy integrates rho0 = {}, beta = {:e} \
                         1/K and T_ref = {} K instead",
                        quantity_text(boussinesq.rho0, unit.as_ref()),
                        boussinesq.beta,
                        boussinesq.t_ref
                    ));
                }
            } else {
                note.push_str(&format!(
                    "; the solver evaluates `{target}` as the constant binding, not per cell"
                ));
            }
            note
        }
        ConstitutiveEvaluation::TemperatureDependent { at_reference } => format!(
            "{prefix}: depends non-linearly on `{temperature_field}`; evaluated at T_ref = \
             {reference_temperature} K to {}; the solver uses the constant binding `{target}`",
            quantity_text(*at_reference, unit.as_ref())
        ),
        ConstitutiveEvaluation::Symbolic { names } => format!(
            "{prefix}: not evaluated at lowering (depends on {}); the solver uses the constant \
             binding `{target}`",
            names
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        ConstitutiveEvaluation::Unsupported => format!(
            "{prefix}: not evaluated at lowering (unsupported expression); the solver uses the \
             constant binding `{target}`"
        ),
    }
}

/// The unit a target binding declares and the factor that converts it to SI.
fn target_unit(material: &AstMaterial, target: &str) -> Option<(String, f64)> {
    material
        .entries
        .iter()
        .find(|binding| binding.name == target)
        .and_then(|binding| match &binding.value.kind {
            ExprKind::Quantity { unit, .. } => parse_unit(&unit.text)
                .ok()
                .map(|parsed| (unit.text.clone(), parsed.scale())),
            _ => None,
        })
}

fn quantity_text(value: f64, unit: Option<&(String, f64)>) -> String {
    match unit {
        Some((text, scale)) => format!("{} {text}", compact_number(value / scale)),
        None => compact_number(value),
    }
}

fn slope_text(value: f64, unit: Option<&(String, f64)>) -> String {
    match unit {
        Some((text, scale)) => format!("{} ({text})/K", compact_number(value / scale)),
        None => format!("{} 1/K", compact_number(value)),
    }
}

/// Formats a value in scientific notation without trailing mantissa zeros, so
/// a bound like `9.98e2` does not print the last bits of a unit conversion.
fn compact_number(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let raw = format!("{value:.10e}");
    let (mantissa, exponent) = raw.split_once('e').expect("scientific notation");
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    format!("{mantissa}e{exponent}")
}

fn close_enough(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1.0)
}

enum MaterialRole {
    Fluid,
    Solid,
    Flow,
}

fn build_material(
    materials: &[&physis_syntax::ast::Material],
    binding: ThermalBinding<'_>,
    role: MaterialRole,
    reference: Option<f64>,
) -> Result<Material, LowerError> {
    let name = binding.name;
    let material = materials
        .iter()
        .find(|material| material.name == name)
        .ok_or_else(|| LowerError::new(name, "material is not declared"))?;

    let allowed: &[&str] = match role {
        MaterialRole::Fluid | MaterialRole::Solid => {
            &["rho", "rho0", "cp", "k", "mu", "beta", "T_ref"]
        }
        MaterialRole::Flow => &["rho", "rho0", "mu"],
    };
    for binding in &material.entries {
        if !allowed.contains(&binding.name.as_str()) {
            return Err(LowerError::new(
                &material.name,
                format!("property `{}` is not supported yet", binding.name),
            ));
        }
    }

    let density = required_property(
        material,
        binding.density_phase,
        binding.density,
        "kg/m^3",
        "density",
    )?;
    let heat_capacity = match role {
        MaterialRole::Flow => zero_quantity("J/(kg*K)"),
        _ => required_property(
            material,
            binding.cp_phase,
            "cp",
            "J/(kg*K)",
            "heat capacity",
        )?,
    };
    let conductivity = match role {
        MaterialRole::Flow => zero_quantity("W/(m*K)"),
        _ => required_property(material, binding.k_phase, "k", "W/(m*K)", "conductivity")?,
    };

    let viscosity = match role {
        MaterialRole::Solid => optional_property(material, &["mu"], "Pa*s", "dynamic viscosity")?,
        _ => required_property(material, None, "mu", "Pa*s", "dynamic viscosity")?,
    };
    if density.value() <= 0.0
        || (!matches!(role, MaterialRole::Flow) && heat_capacity.value() <= 0.0)
    {
        return Err(LowerError::new(
            name,
            "density and specific heat capacity must be positive",
        ));
    }
    if conductivity.value() < 0.0 || viscosity.value() < 0.0 {
        return Err(LowerError::new(
            name,
            "conductivity and dynamic viscosity must be non-negative",
        ));
    }
    let expansion = match role {
        MaterialRole::Fluid => {
            required_property(material, None, "beta", "1/K", "thermal expansion")?
        }
        _ => optional_property(material, &["beta"], "1/K", "thermal expansion")?,
    };
    let reference_temperature = match (&role, reference) {
        (MaterialRole::Fluid, _) => {
            required_property(material, None, "T_ref", "K", "reference temperature")?
        }
        (MaterialRole::Solid, Some(default)) => {
            optional_or(material, &["T_ref"], "K", "reference temperature", default)?
        }
        (MaterialRole::Solid, None) => {
            optional_property(material, &["T_ref"], "K", "reference temperature")?
        }
        (MaterialRole::Flow, _) => zero_quantity("K"),
    };

    Material::new(
        &material.name,
        &density,
        &heat_capacity,
        &conductivity,
        &viscosity,
        &expansion,
        &reference_temperature,
    )
    .map_err(|error| LowerError::new(&material.name, error.to_string()))
}

fn zero_quantity(target: &str) -> Quantity {
    Quantity::new(
        0.0,
        parse_unit(target).expect("material target units are valid"),
    )
}

fn required_property(
    material: &AstMaterial,
    phase: Option<&str>,
    name: &str,
    target: &str,
    what: &str,
) -> Result<Quantity, LowerError> {
    let entries = match phase {
        Some(name) => {
            &material
                .phases
                .iter()
                .find(|p| p.name == name)
                .ok_or_else(|| LowerError::new(&material.name, format!("unknown phase `{name}`")))?
                .entries
        }
        None => &material.entries,
    };
    let binding = entries
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| {
            LowerError::new(
                &material.name,
                format!("`{what}` (`{name}`) is required by the thermal solve"),
            )
        })?;
    si_quantity(&binding.value, target, &material.name, what)
}

fn optional_property(
    material: &physis_syntax::ast::Material,
    names: &[&str],
    target: &str,
    what: &str,
) -> Result<Quantity, LowerError> {
    match names.iter().find_map(|name| {
        material
            .entries
            .iter()
            .find(|binding| &binding.name == name)
    }) {
        Some(binding) => si_quantity(&binding.value, target, &material.name, what),
        None => Ok(Quantity::new(
            0.0,
            parse_unit(target).expect("material target units are valid"),
        )),
    }
}

fn optional_or(
    material: &physis_syntax::ast::Material,
    names: &[&str],
    target: &str,
    what: &str,
    default: f64,
) -> Result<Quantity, LowerError> {
    match names.iter().find_map(|name| {
        material
            .entries
            .iter()
            .find(|binding| &binding.name == name)
    }) {
        Some(binding) => si_quantity(&binding.value, target, &material.name, what),
        None => Ok(Quantity::new(
            default,
            parse_unit(target).expect("material target units are valid"),
        )),
    }
}

fn initial_scalar(field: &Field, declaration: &str) -> Result<f64, LowerError> {
    if field.ty.name != "Scalar" || field.ty.marker.as_deref() != Some("Cell") {
        return Err(LowerError::new(
            declaration,
            format!(
                "field `{}` is not supported yet (only `Scalar<K> @Cell` temperatures)",
                field.name
            ),
        ));
    }
    let init = field.init.as_ref().ok_or_else(|| {
        LowerError::new(
            declaration,
            format!("field `{}` has no initial value", field.name),
        )
    })?;
    scalar_in(init, field, "K", declaration)
}

fn scalar_in(
    expr: &Expr,
    field: &Field,
    target: &str,
    declaration: &str,
) -> Result<f64, LowerError> {
    let default = field.ty.unit.as_ref().map(|unit| unit.text.as_str());
    let quantity = quantity_in(
        expr,
        default,
        target,
        declaration,
        &format!("field `{}`", field.name),
    )?;
    Ok(quantity)
}

fn velocity_field(fields: &[&Field], domain: &str) -> Result<[f64; 2], LowerError> {
    let velocity: Vec<&&Field> = fields
        .iter()
        .filter(|field| field.ty.name == "Vector")
        .collect();
    match velocity.as_slice() {
        [] => Ok([0.0, 0.0]),
        [field] => {
            if field.ty.marker.as_deref() != Some("Edge") {
                return Err(LowerError::new(
                    &field.name,
                    "only `Vector<m/s> @Edge` velocity fields are supported yet",
                ));
            }
            if field.over.as_deref().is_some_and(|over| over != domain) {
                return Err(LowerError::new(
                    &field.name,
                    format!(
                        "vector fields over `{}` are not supported yet",
                        field.over.as_deref().unwrap_or("?")
                    ),
                ));
            }
            let init = field.init.as_ref().ok_or_else(|| {
                LowerError::new(
                    domain,
                    format!("field `{}` has no initial value", field.name),
                )
            })?;
            let default = field.ty.unit.as_ref().map(|unit| unit.text.as_str());
            vector_in(init, default, "m/s", &field.name, "initial velocity")
        }
        [_, extra, ..] => Err(LowerError::new(
            &extra.name,
            "multiple vector fields are not supported yet",
        )),
    }
}

fn velocity_field3d(
    fields: &[&Field],
    domain: &str,
) -> Result<([f64; 3], Option<VelocityProfile3D>), LowerError> {
    let velocity: Vec<&&Field> = fields
        .iter()
        .filter(|field| field.ty.name == "Vector")
        .collect();
    match velocity.as_slice() {
        [] => Ok(([0.0, 0.0, 0.0], None)),
        [field] => {
            if field.ty.marker.as_deref() != Some("Edge") {
                return Err(LowerError::new(
                    &field.name,
                    "only `Vector<m/s> @Edge` velocity fields are supported yet",
                ));
            }
            if field.over.as_deref().is_some_and(|over| over != domain) {
                return Err(LowerError::new(
                    &field.name,
                    format!(
                        "vector fields over `{}` are not supported yet",
                        field.over.as_deref().unwrap_or("?")
                    ),
                ));
            }
            let init = field.init.as_ref().ok_or_else(|| {
                LowerError::new(
                    domain,
                    format!("field `{}` has no initial value", field.name),
                )
            })?;
            let default = field.ty.unit.as_ref().map(|unit| unit.text.as_str());
            if let Some(amplitude) = taylor_green_amplitude(init, default, &field.name)? {
                return Ok((
                    [0.0, 0.0, 0.0],
                    Some(VelocityProfile3D::TaylorGreen { amplitude }),
                ));
            }
            let velocity = vector3_in(init, default, "m/s", &field.name, "initial velocity")?;
            Ok((velocity, None))
        }
        [_, extra, ..] => Err(LowerError::new(
            &extra.name,
            "multiple vector fields are not supported yet",
        )),
    }
}

/// Recognises the `taylor_green(<amplitude>)` initial-velocity form.
fn taylor_green_amplitude(
    expr: &Expr,
    default_unit: Option<&str>,
    field: &str,
) -> Result<Option<f64>, LowerError> {
    let ExprKind::Call { callee, args } = &expr.kind else {
        return Ok(None);
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return Ok(None);
    };
    if name != "taylor_green" {
        return Ok(None);
    }
    let [Argument::Positional(amplitude)] = args.as_slice() else {
        return Err(LowerError::new(
            field,
            "`taylor_green` takes one amplitude in m/s",
        ));
    };
    let amplitude = quantity_in(
        amplitude,
        default_unit,
        "m/s",
        field,
        "Taylor–Green amplitude",
    )?;
    if amplitude <= 0.0 {
        return Err(LowerError::new(
            field,
            "a Taylor–Green amplitude must be positive",
        ));
    }
    Ok(Some(amplitude))
}

fn lower_solve(
    solve: &Solve,
    domain: &str,
    body: Option<&str>,
) -> Result<(f64, CflControl, Vec<String>, Option<SurrogateClause>), LowerError> {
    let (duration, max_courant, notes, surrogate) = lower_solve_settings(solve, domain, body)?;
    Ok((duration, CflControl::new(max_courant), notes, surrogate))
}

fn lower_solve3d(
    solve: &Solve,
    domain: &str,
    body: Option<&str>,
) -> Result<(f64, CflControl3D, Vec<String>, Option<SurrogateClause>), LowerError> {
    let (duration, max_courant, notes, surrogate) = lower_solve_settings(solve, domain, body)?;
    Ok((duration, CflControl3D::new(max_courant), notes, surrogate))
}

fn lower_solve_settings(
    solve: &Solve,
    domain: &str,
    body: Option<&str>,
) -> Result<(f64, f64, Vec<String>, Option<SurrogateClause>), LowerError> {
    let duration = quantity_in(&solve.horizon, None, "s", &solve.name, "solve horizon")?;
    if duration <= 0.0 {
        return Err(LowerError::new(
            &solve.name,
            "the solve horizon must be positive",
        ));
    }

    let mut cfl = None;
    let mut notes = Vec::new();
    let mut surrogate = None;
    for clause in &solve.clauses {
        match clause {
            SolveClause::Refine { target, .. } => {
                if target != domain && Some(target.as_str()) != body {
                    return Err(LowerError::new(
                        &solve.name,
                        format!("refining unknown target `{target}` is not supported yet"),
                    ));
                }
                notes.push(format!(
                    "refine `{target}`: the dense grid stays uniform. Adaptive runs use the built-in gradient criterion"
                ));
            }
            SolveClause::Surrogate { target, via } => {
                if surrogate.is_some() {
                    return Err(LowerError::new(
                        &solve.name,
                        "multiple `surrogate` clauses are not supported yet",
                    ));
                }
                surrogate = Some(surrogate_clause(target, via, &solve.name)?);
            }
            SolveClause::Setting { name, value } => match name.as_str() {
                "timestep" => {
                    cfl = Some(cfl_control(value, &solve.name)?.max_courant);
                }
                "sleep" => {
                    if !matches!(&value.kind, ExprKind::Where(_)) {
                        return Err(LowerError::new(
                            &solve.name,
                            "`sleep` must be a `where` guard (not supported otherwise yet)",
                        ));
                    }
                    notes.push(
                        "sleep: cells are not woken or suspended by the reference CPU solve"
                            .to_string(),
                    );
                }
                "target" => {
                    let recognized = matches!(
                        &value.kind,
                        ExprKind::Call { callee, .. }
                            if matches!(&callee.kind, ExprKind::Ident(name) if name == "gpu_auto")
                    );
                    if !recognized {
                        return Err(LowerError::new(
                            &solve.name,
                            "only a `gpu_auto(...)` target is supported yet",
                        ));
                    }
                    notes.push(
                        "target: the reference CPU solve ignores the accelerator hint".to_string(),
                    );
                }
                other => {
                    return Err(LowerError::new(
                        &solve.name,
                        format!("setting `{other}` is not supported yet"),
                    ));
                }
            },
        }
    }

    let max_courant = cfl.ok_or_else(|| {
        LowerError::new(
            &solve.name,
            "a `timestep: local_cfl(max_courant: …)` setting is required",
        )
    })?;
    Ok((duration, max_courant, notes, surrogate))
}

/// Parses `learned_operator(error_bound: …, enforce_conservation: …)`.
fn surrogate_clause(
    target: &str,
    via: &Expr,
    declaration: &str,
) -> Result<SurrogateClause, LowerError> {
    let ExprKind::Call { callee, args } = &via.kind else {
        return Err(LowerError::new(
            declaration,
            "a `surrogate` clause must call `learned_operator(...)`",
        ));
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return Err(LowerError::new(
            declaration,
            "`surrogate` must call a named operator constructor",
        ));
    };
    if name != "learned_operator" {
        return Err(LowerError::new(
            declaration,
            format!("surrogate operator `{name}` is not supported yet (only `learned_operator`)"),
        ));
    }
    unique_arguments(args, declaration)?;
    let mut error_bound = None;
    let mut enforce_conservation = true;
    for argument in args {
        match argument {
            Argument::Named { name, value } if name == "error_bound" => {
                // The comparison is a relative L2 error, so units must
                // cancel and any scale factor must be applied.
                let bound = dimensionless_in(value, declaration, "`error_bound`")?;
                if !(bound.is_finite() && bound > 0.0) {
                    return Err(LowerError::new(
                        declaration,
                        "`error_bound` must be a positive number",
                    ));
                }
                error_bound = Some(bound);
            }
            Argument::Named { name, value } if name == "enforce_conservation" => {
                let ExprKind::Bool(flag) = &value.kind else {
                    return Err(LowerError::new(
                        declaration,
                        "`enforce_conservation` must be `true` or `false`",
                    ));
                };
                enforce_conservation = *flag;
            }
            Argument::Named { name, .. } => {
                return Err(LowerError::new(
                    declaration,
                    format!("`learned_operator` argument `{name}` is not supported yet"),
                ));
            }
            Argument::Positional(_) => {
                return Err(LowerError::new(
                    declaration,
                    "positional `learned_operator` arguments are not supported yet",
                ));
            }
        }
    }
    if !enforce_conservation {
        return Err(LowerError::new(
            declaration,
            "the learned operator always enforces exact conservation; \
             `enforce_conservation: false` is not supported",
        ));
    }
    Ok(SurrogateClause {
        target: target.to_string(),
        error_bound,
        enforce_conservation,
    })
}

fn cfl_control(value: &Expr, declaration: &str) -> Result<CflControl, LowerError> {
    let ExprKind::Call { callee, args } = &value.kind else {
        return Err(LowerError::new(
            declaration,
            "`timestep` must be a `local_cfl(max_courant: …)` call",
        ));
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return Err(LowerError::new(
            declaration,
            "`timestep` must call a named timestep strategy",
        ));
    };
    if name != "local_cfl" {
        return Err(LowerError::new(
            declaration,
            format!("timestep `{name}` is not supported yet (only `local_cfl`)"),
        ));
    }
    unique_arguments(args, declaration)?;
    let mut max_courant = None;
    for argument in args {
        match argument {
            Argument::Named { name, value } if name == "max_courant" => {
                max_courant = Some(dimensionless_in(value, declaration, "`max_courant`")?);
            }
            Argument::Named { name, .. } => {
                return Err(LowerError::new(
                    declaration,
                    format!("`local_cfl` argument `{name}` is not supported yet"),
                ));
            }
            Argument::Positional(_) => {
                return Err(LowerError::new(
                    declaration,
                    "positional `local_cfl` arguments are not supported yet",
                ));
            }
        }
    }
    let max_courant = max_courant
        .ok_or_else(|| LowerError::new(declaration, "`local_cfl` needs `max_courant`"))?;
    if !(max_courant.is_finite() && max_courant > 0.0) {
        return Err(LowerError::new(
            declaration,
            "`max_courant` must be a positive number",
        ));
    }
    Ok(CflControl::new(max_courant))
}

fn quantity_in(
    expr: &Expr,
    default_unit: Option<&str>,
    target: &str,
    declaration: &str,
    what: &str,
) -> Result<f64, LowerError> {
    // The parser places a leading sign outside the unit suffix, so
    // -2<rad/s> is Unary(Neg, Quantity(2, rad/s)).
    let mut expr = expr;
    let mut sign = 1.0;
    while let ExprKind::Unary { op, expr: inner } = &expr.kind {
        match op {
            UnaryOp::Neg => sign = -sign,
            UnaryOp::Pos => {}
            UnaryOp::Not => break,
        }
        expr = inner;
    }
    let (magnitude, unit_text) = match &expr.kind {
        ExprKind::Quantity { value, unit } => (
            number(value).ok_or_else(|| {
                LowerError::new(declaration, format!("{what} must be a numeric quantity"))
            })?,
            unit.text.clone(),
        ),
        _ => {
            let magnitude = number(expr).ok_or_else(|| {
                LowerError::new(declaration, format!("{what} must be a numeric quantity"))
            })?;
            let unit_text = default_unit
                .ok_or_else(|| LowerError::new(declaration, format!("{what} must carry a unit")))?;
            (magnitude, unit_text.to_string())
        }
    };
    let unit = parse_unit(&unit_text).map_err(|error| {
        LowerError::new(
            declaration,
            format!("{what} has an unsupported unit `{unit_text}`: {error}"),
        )
    })?;
    let target_unit = parse_unit(target).expect("lowering target units are valid");
    let value = Quantity::new(sign * magnitude, unit)
        .to_unit(&target_unit)
        .map(|quantity| quantity.value())
        .map_err(|error| {
            LowerError::new(
                declaration,
                format!("{what} is not a `{target}` quantity: {error}"),
            )
        })?;
    if !value.is_finite() {
        return Err(LowerError::new(
            declaration,
            format!("{what} must be finite in {target}"),
        ));
    }
    Ok(value)
}

fn si_quantity(
    expr: &Expr,
    target: &str,
    declaration: &str,
    what: &str,
) -> Result<Quantity, LowerError> {
    let value = quantity_in(expr, None, target, declaration, &format!("`{what}`"))?;
    Ok(Quantity::new(
        value,
        parse_unit(target).expect("material target units are valid"),
    ))
}

fn length_in(
    expr: &Expr,
    default_unit: &str,
    declaration: &str,
    what: &str,
) -> Result<f64, LowerError> {
    let default = if default_unit.is_empty() {
        None
    } else {
        Some(default_unit)
    };
    quantity_in(expr, default, "m", declaration, what)
}

fn point_in(expr: &Expr, declaration: &str, what: &str) -> Result<[f64; 2], LowerError> {
    let (items, unit) = match &expr.kind {
        ExprKind::Quantity { value, unit } => match &value.kind {
            ExprKind::Tuple(items) => (items, Some(unit.text.as_str())),
            _ => {
                return Err(LowerError::new(
                    declaration,
                    format!("`{what}` must be a two-component quantity"),
                ));
            }
        },
        ExprKind::Tuple(items) => (items, None),
        _ => {
            return Err(LowerError::new(
                declaration,
                format!("`{what}` must be a two-component tuple"),
            ));
        }
    };
    if items.len() != 2 {
        return Err(LowerError::new(
            declaration,
            format!("`{what}` must have exactly two components"),
        ));
    }
    let default = unit.unwrap_or("m");
    Ok([
        quantity_in(&items[0], Some(default), "m", declaration, what)?,
        quantity_in(&items[1], Some(default), "m", declaration, what)?,
    ])
}

fn vector_in(
    expr: &Expr,
    default_unit: Option<&str>,
    target: &str,
    declaration: &str,
    what: &str,
) -> Result<[f64; 2], LowerError> {
    let (items, unit) = match &expr.kind {
        ExprKind::Quantity { value, unit } => match &value.kind {
            ExprKind::Tuple(items) => (items, Some(unit.text.as_str())),
            _ => {
                return Err(LowerError::new(
                    declaration,
                    format!("{what} must be a two-component quantity"),
                ));
            }
        },
        ExprKind::Tuple(items) => (items, default_unit),
        _ => {
            return Err(LowerError::new(
                declaration,
                format!("{what} must be a two-component tuple"),
            ));
        }
    };
    if items.len() != 2 {
        return Err(LowerError::new(
            declaration,
            format!("{what} must have exactly two components"),
        ));
    }
    Ok([
        quantity_in(&items[0], unit, target, declaration, what)?,
        quantity_in(&items[1], unit, target, declaration, what)?,
    ])
}

fn vector3_in(
    expr: &Expr,
    default_unit: Option<&str>,
    target: &str,
    declaration: &str,
    what: &str,
) -> Result<[f64; 3], LowerError> {
    let (items, unit) = match &expr.kind {
        ExprKind::Quantity { value, unit } => match &value.kind {
            ExprKind::Tuple(items) => (items, Some(unit.text.as_str())),
            _ => {
                return Err(LowerError::new(
                    declaration,
                    format!("{what} must be a three-component quantity"),
                ));
            }
        },
        ExprKind::Tuple(items) => (items, default_unit),
        _ => {
            return Err(LowerError::new(
                declaration,
                format!("{what} must be a three-component tuple"),
            ));
        }
    };
    if items.len() != 3 {
        return Err(LowerError::new(
            declaration,
            format!("{what} must have exactly three components"),
        ));
    }
    Ok([
        quantity_in(&items[0], unit, target, declaration, what)?,
        quantity_in(&items[1], unit, target, declaration, what)?,
        quantity_in(&items[2], unit, target, declaration, what)?,
    ])
}

fn range_endpoints(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let ExprKind::Binary {
        op: BinOp::Range,
        lhs,
        rhs,
    } = &expr.kind
    else {
        return None;
    };
    Some((lhs, rhs))
}

fn number(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => Some(-number(expr)?),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => number(expr),
        _ => None,
    }
}

fn visit_stmt(statement: &Stmt, visit: &mut impl FnMut(&Expr)) {
    match statement {
        Stmt::Let { value, .. } => visit_expr(value, visit),
        Stmt::Equation { lhs, rhs, .. } => {
            visit_expr(lhs, visit);
            visit_expr(rhs, visit);
        }
        Stmt::Assign { target, value, .. } => {
            visit_expr(target, visit);
            visit_expr(value, visit);
        }
    }
}

fn visit_expr(expr: &Expr, visit: &mut impl FnMut(&Expr)) {
    visit(expr);
    match &expr.kind {
        ExprKind::Tuple(items) => {
            for item in items {
                visit_expr(item, visit);
            }
        }
        ExprKind::Quantity { value, .. } => visit_expr(value, visit),
        ExprKind::Unary { expr, .. } => visit_expr(expr, visit),
        ExprKind::Binary { lhs, rhs, .. } => {
            visit_expr(lhs, visit);
            visit_expr(rhs, visit);
        }
        ExprKind::Call { callee, args } => {
            visit_expr(callee, visit);
            for argument in args {
                match argument {
                    Argument::Positional(value) => visit_expr(value, visit),
                    Argument::Named { value, .. } => visit_expr(value, visit),
                }
            }
        }
        ExprKind::Member { base, .. } | ExprKind::Restrict { base, .. } => visit_expr(base, visit),
        ExprKind::Index { base, index } => {
            visit_expr(base, visit);
            visit_expr(index, visit);
        }
        ExprKind::Grad(inner)
        | ExprKind::Divergence(inner)
        | ExprKind::Curl(inner)
        | ExprKind::MaterialDerivative(inner)
        | ExprKind::FrameConversion { expr: inner, .. }
        | ExprKind::Abs(inner)
        | ExprKind::Where(inner) => visit_expr(inner, visit),
        ExprKind::Partial { expr, .. } => visit_expr(expr, visit),
        ExprKind::Integral { integrand, .. } => visit_expr(integrand, visit),
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expr(expr) = part {
                    visit_expr(expr, visit);
                }
            }
        }
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::GradOp => {}
    }
}

/// Whether `law` is a momentum law: either it claims `conserves momentum`/`mass`
/// or it is an unclaimed law whose body evolves a declared velocity field
/// (`∂v/∂t` or `Dv/Dt`). The unclaimed form is needed for buoyancy-driven
/// momentum equations because strict conservation checking rejects an external
/// force source; the equation itself is still validated by
/// [`check_momentum_law`] before lowering.
fn is_momentum_law(law: &Law, fields: &[&Field]) -> bool {
    if law
        .conserves
        .iter()
        .any(|quantity| quantity == "momentum" || quantity == "mass")
    {
        return true;
    }
    if !law.conserves.is_empty() {
        return false;
    }
    let mut derived = Vec::new();
    for statement in &law.body {
        visit_stmt(statement, &mut |expr| {
            collect_time_derivative(expr, &mut derived);
        });
    }
    derived.iter().any(|name| {
        fields
            .iter()
            .any(|field| field.ty.name == "Vector" && &field.name == name)
    })
}

/// Whether any law evolves momentum or mass, i.e. the module is a coupled
/// thermal–flow case rather than pure heat conduction.
fn resolves_momentum(laws: &[&Law], fields: &[&Field]) -> bool {
    laws.iter().any(|law| is_momentum_law(law, fields))
}

fn collect_time_derivative(expr: &Expr, found: &mut Vec<String>) {
    match &expr.kind {
        ExprKind::Partial { var, expr } if var == "t" => {
            if let ExprKind::Ident(name) = &expr.kind {
                found.push(name.clone());
            }
        }
        ExprKind::MaterialDerivative(inner) => {
            if let ExprKind::Ident(name) = &inner.kind {
                found.push(name.clone());
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{Config, lower_with_grid};
    use physis_syntax::parse;

    #[test]
    fn the_hot_sphere_constitutive_density_is_evaluated_at_lowering() {
        let source = include_str!("../../../examples/hot_sphere_2d.phys");
        let items = parse(source).expect("the hot-sphere example parses");
        let config = lower_with_grid(&items, None).expect("the hot-sphere example lowers");
        let notes = config.notes().join("\n");
        assert!(
            notes.contains("constitutive `rho` in material `Water`"),
            "lowering must report the evaluated density relation:\n{notes}"
        );
        assert!(
            notes.contains("matches the Boussinesq buoyancy"),
            "the linear density relation must match the buoyancy the flow integrates:\n{notes}"
        );
    }

    #[test]
    fn standard_gravity_is_the_defined_value() {
        // CONST-01: defined standard gravity, exact by definition.
        assert_eq!(super::STANDARD_GRAVITY, [0.0, -9.80665]);
        assert_eq!(super::STANDARD_GRAVITY_3D, [0.0, -9.80665, 0.0]);
    }

    #[test]
    fn an_unclaimed_momentum_law_still_lowers_to_coupled_buoyant_flow() {
        // Both examples carry a momentum law with no `conserves` claim (the
        // buoyancy source makes strict conservation ill-posed). Lowering must
        // still classify it as momentum from its velocity time derivative.
        for source in [
            include_str!("../../../examples/hot_sphere_2d.phys"),
            include_str!("../../../examples/hot_sphere_3d.phys"),
        ] {
            let items = parse(source).expect("the hot-sphere example parses");
            // A coarse override keeps the 3D case inside the coupled 3D grid
            // budget while still exercising the momentum classification.
            let config = lower_with_grid(&items, Some(32)).expect("the hot-sphere example lowers");
            match config {
                Config::Flow(flow) => assert!(
                    flow.buoyancy.is_some(),
                    "the unclaimed momentum law must lower to buoyant flow"
                ),
                Config::Flow3D(flow) => assert!(
                    flow.buoyancy.is_some(),
                    "the unclaimed 3D momentum law must lower to buoyant flow"
                ),
                other => panic!(
                    "unexpected lowering variant: {}",
                    match other {
                        Config::Equations(_) => "Equations",
                        Config::Thermal(_) => "Thermal",
                        Config::Thermal3D(_) => "Thermal3D",
                        Config::Flow(_) => "Flow",
                        Config::Flow3D(_) => "Flow3D",
                        Config::Channel(_) => "Channel",
                        Config::Reaction(_) => "Reaction",
                        Config::ReactionSpatial3D(_) => "ReactionSpatial3D",
                        Config::Mpm(_) => "Mpm",
                        Config::Population(_) => "Population",
                    }
                ),
            }
        }
    }
}
