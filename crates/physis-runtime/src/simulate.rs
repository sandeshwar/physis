//! Driving a lowered configuration through the CPU finite-volume solver and
//! rendering the run report.
//!
//! The CPU path is the `physis-discir` reference solver. The GPU path runs the
//! same flux-form thermal step on Metal in double-single (see the `physis` binary's GPU module and
//! `physis_gpu::DsTransportSolver`), reads the field back at census intervals
//! and accumulates the conservation totals in `f64` on the host.

#[path = "moving.rs"]
pub mod moving;
use moving::Remap;

use std::fmt;
use std::time::Duration;

use physis_discir::amr::{AmrConfig, AmrDomain, AmrRunReport, Indicator};
use physis_discir::amr3d::{AmrConfig3D, AmrDomain3D, AmrRunReport3D, Indicator as Indicator3D};
use physis_discir::flow::{FlowBounds, FlowConfig, FlowStep, IncompressibleFlow, RigidBody2D};
use physis_discir::flow3d::{
    Flow3DBody, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D, RigidBody3D,
};
use physis_discir::tiled::{TiledDomain, TiledRunReport};
use physis_discir::tiled3d::{TiledDomain3D, TiledRunReport3D};
use physis_discir::{
    AdvectionDiffusion, AdvectionDiffusion3D, AdvectionScheme, Bc, Bounds, Bounds3D, CflControl,
    CflControl3D, ConservationLedger, ConservationLedger3D, ConservationReport, FaceVector3D,
    FluxBalance, Grid2D, Grid3D, HeatCapacity, HeatCapacity3D, KahanSum, Region, Region3D,
    Scalar2D, Scalar3D, TaylorGreen3D, TimeScheme,
};
#[cfg(feature = "surrogate")]
use physis_surrogate::Field as SurrogateField;
#[cfg(feature = "surrogate")]
use physis_surrogate::Field3D as SurrogateField3D;
#[cfg(feature = "surrogate")]
use physis_surrogate::advection::AdvectionTrainConfig;
#[cfg(feature = "surrogate")]
use physis_surrogate::advection3d::AdvectionOperator3D;
#[cfg(feature = "surrogate")]
use physis_surrogate::data::{
    ADVECTION_DT_FRACTION, STABILITY_FRACTION, Solver as SurrogateSolver,
};
#[cfg(feature = "surrogate")]
use physis_surrogate::data3d::Solver3D as SurrogateSolver3D;
#[cfg(feature = "surrogate")]
use physis_surrogate::fourier::FourierBasis;
#[cfg(feature = "surrogate")]
use physis_surrogate::fourier3d::FourierBasis3D;
#[cfg(feature = "surrogate")]
use physis_surrogate::nonuniform3d::NonUniformTrainConfig;
#[cfg(feature = "surrogate")]
use physis_surrogate::regime::Regime;
#[cfg(feature = "surrogate")]
use physis_surrogate::regime3d::Regime3D;
#[cfg(feature = "surrogate")]
use physis_surrogate::runtime::{Surrogate, SurrogateRuntime};
#[cfg(feature = "surrogate")]
use physis_surrogate::runtime3d::{Surrogate3D, SurrogateRuntime3D};
#[cfg(feature = "surrogate")]
use physis_surrogate::spectral::SpectralBasis;
#[cfg(feature = "surrogate")]
use physis_surrogate::train::{
    ALPHA, K_BAND, LATTICE, MAX_SPEED, TrainConfig, advection_setup, standard_setup,
};
#[cfg(feature = "surrogate")]
use physis_surrogate::train3d::{
    ALPHA_3D, K_BAND_3D, LATTICE_3D, MAX_SPEED_3D, MAX_TAYLOR_GREEN_AMPLITUDE_3D,
    TAYLOR_GREEN_HELD_OUT_SAMPLES_3D, TAYLOR_GREEN_TRAIN_SAMPLES_3D, standard3d_setup,
    taylor_green_setup_3d,
};

use physis_mpm::coupling::{Coupling, CouplingConfig, DragModel};
use physis_mpm::damage::{FractureBody, FractureConfig, FractureParams};
use physis_mpm::plastic_damage::{PlasticDamage, PlasticDamageBody};
use physis_mpm::plasticity::{J2Plasticity, PlasticBody, PlasticConfig};
use physis_mpm::{Mpm, ResampleConfig, ResampledMpm, max_extent};
use physis_reaction::kinetics::{Kinetics, limit_extent};
use physis_reaction::spatial3d::{
    EdgeDiffuser, SpatialError3, SpatialRunReport, SpatialSsa3, WallSide3,
};
use physis_reaction::{
    MassAction, RateLaw, ReactionNetwork, ReactionSpec, Rng, Wall, element_imbalance,
    element_totals, gillespie_direct, relative_drift,
};

use crate::lower::SurrogateClause;
use crate::lower::{
    AVOGADRO, ChannelConfig, Config, FlowThermal3DConfig, FlowThermalConfig, MpmCase, MpmFluid,
    MpmModel, PopulationConfig, ReactionConfig, ReactionSpatial3DConfig, Thermal3DConfig,
    ThermalConfig, VelocityProfile3D,
};

/// The operator split the coupled thermal–flow path applies each step.
pub const FLOW_SPLIT: &str = "momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> \
     pressure projection -> energy advection-diffusion with the projected velocity";

/// Refuse a stalled or non-finite step before entering another solver iteration.
pub fn advance_time(time: f64, dt: f64, horizon: f64) -> Result<f64, String> {
    let next = time + dt;
    if !next.is_finite() || next <= time {
        return Err(format!(
            "solver cannot advance time from {time} s with a step of {dt} s"
        ));
    }
    Ok(next.min(horizon))
}

/// Partition the horizon without ever enlarging a CFL-limited step to fit
/// the interval counter. An explicit step cap may stop a long run early.
fn coarse_intervals(horizon: f64, stable: f64, cap: Option<u32>) -> Result<(u32, f64), String> {
    let needed = (horizon / stable).ceil().max(1.0);
    if let Some(limit) = cap
        && f64::from(limit) < needed
    {
        return Ok((limit, stable));
    }
    if needed > f64::from(u32::MAX) {
        return Err(
            "the solve exceeds the supported interval count, shorten the horizon or use --steps"
                .to_owned(),
        );
    }
    Ok((needed as u32, horizon / needed))
}

/// A completed run.
#[derive(Debug)]
pub struct Outcome {
    /// Backend that produced the report, e.g. `cpu` or `gpu (metal)`.
    pub backend: String,
    /// Time steps taken.
    pub steps: usize,
    /// Simulated seconds.
    pub simulated_seconds: f64,
    /// Largest local CFL number observed.
    pub max_courant: f64,
    /// Conservation accounting.
    pub conservation: ConservationReport,
    /// Mean temperature over the body.
    pub sphere_mean: f64,
    /// Mean temperature over the fluid.
    pub water_mean: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
    /// Oxygen accounting and profile, for a reaction run.
    pub reaction: Option<ReactionOutcome>,
    /// Integer accounting and profile, for a 3D spatial reaction run.
    pub reaction_spatial3d: Option<ReactionSpatial3DOutcome>,
    /// Flow figures, for a coupled thermal–flow run.
    pub flow: Option<FlowOutcome>,
    /// 3D flow figures, for a coupled thermal–flow run on a 3D grid.
    pub flow3d: Option<FlowOutcome3D>,
    /// Channel figures, for an open-boundary momentum run.
    pub channel: Option<ChannelOutcome>,
    /// MPM figures, for a soft-body run.
    pub mpm: Option<MpmOutcome>,
    /// Final-count statistics and ledger, for a stochastic population run.
    pub population: Option<PopulationOutcome>,
    pub equations: Option<crate::equations::Report>,
    /// How a declared `surrogate` clause was resolved.
    pub surrogate: Option<SurrogateOutcome>,
    /// Final scalar field of the run, when the solver can export one.
    pub field: Option<FinalField>,
}

/// A scalar field a run can hand to the exporters.
#[derive(Debug)]
pub enum FinalField {
    /// A 2D scalar field and the array name it should carry.
    TwoD {
        /// Array name written into the exported file.
        name: String,
        /// The field itself.
        field: Scalar2D,
    },
    /// A 3D scalar field and the array name it should carry.
    ThreeD {
        /// Array name written into the exported file.
        name: String,
        /// The field itself.
        field: Scalar3D,
    },
}

impl FinalField {
    /// The array name the exporters should use.
    #[allow(dead_code)]
    pub fn name(&self) -> &str {
        match self {
            FinalField::TwoD { name, .. } | FinalField::ThreeD { name, .. } => name,
        }
    }
}

/// Callback for capturing intermediate fields while a run advances.
///
/// The solver calls [`FrameSink::due`] after every step and only clones the
/// field when the sink says the step should be written, so a run without a
/// series pays one predicate per step.
pub trait FrameSink {
    /// Whether the field after `step` should be recorded.
    fn due(&self, step: usize) -> bool;
    /// Records the field at `step` and `time`.
    ///
    /// # Errors
    ///
    /// Returns a message when writing the frame failed.
    fn record(&mut self, step: usize, time: f64, field: &FinalField) -> Result<(), String>;
}

/// The sink used by runs that do not export a time series.
pub struct NoFrames;

impl FrameSink for NoFrames {
    fn due(&self, _step: usize) -> bool {
        false
    }

    fn record(&mut self, _step: usize, _time: f64, _field: &FinalField) -> Result<(), String> {
        Ok(())
    }
}

/// How a declared `surrogate` clause was resolved for a run.
#[derive(Clone, Debug)]
pub struct SurrogateOutcome {
    /// The law or reaction the solve named.
    pub target: String,
    /// Whether the learned operator ran.
    pub ran: bool,
    /// Which learned regime covered the solve, when the learned operator ran.
    #[cfg(feature = "surrogate")]
    pub regime: Option<SurrogateRegime>,
    /// Relative L2 agreement of the surrogate trajectory with the FVM
    /// reference of the same regime, when the learned operator ran.
    pub agreement: Option<f64>,
    /// Why the solve fell back to the FVM reference, when it did.
    pub fallback: Option<String>,
    /// Per-step conservation audit, for a surrogate run.
    pub audit: Option<SurrogateAudit>,
}

#[cfg(feature = "surrogate")]
/// The learned operator regime a surrogate solve selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurrogateRegime {
    /// The 32x32 Neumann pure-diffusion operator.
    Diffusion,
    /// The 32x32 periodic uniform-velocity advection–diffusion operator.
    Advection,
    /// The 16x16x16 periodic 3D advection–diffusion operator.
    Periodic3D,
    /// The 16x16x16 periodic 3D operator trained on the Taylor–Green vortex.
    TaylorGreen3D,
}

#[cfg(feature = "surrogate")]
impl SurrogateRegime {
    /// Human-readable description used in the text report.
    fn label(self) -> &'static str {
        match self {
            Self::Diffusion => "diffusion (32x32 Neumann)",
            Self::Advection => "advection–diffusion (32x32 periodic)",
            Self::Periodic3D => "advection–diffusion (16x16x16 periodic)",
            Self::TaylorGreen3D => "Taylor–Green advection–diffusion (16x16x16 periodic)",
        }
    }

    /// Machine-readable name used in the JSON report.
    fn key(self) -> &'static str {
        match self {
            Self::Diffusion => "diffusion",
            Self::Advection => "advection",
            Self::Periodic3D => "advection3d",
            Self::TaylorGreen3D => "taylor_green3d",
        }
    }
}

/// The per-step conservation audit of a surrogate run.
#[derive(Clone, Copy, Debug)]
pub struct SurrogateAudit {
    /// Steps the learned operator took.
    pub steps: usize,
    /// Coarse step length, in seconds.
    pub step_seconds: f64,
    /// Largest exact drift across the run; must be `0.0`.
    pub max_drift: f64,
    /// Steps whose exact drift was bitwise zero.
    pub zero_drift_steps: usize,
    /// Largest correction applied, as a percentage of the field's range.
    pub max_shift_percent_of_range: f64,
    /// Spread of the initial field; zero when the audit runs on a constant field.
    pub field_range: f64,
    /// Largest exact residue of a naive re-sum after correction.
    pub max_field_residual: f64,
    /// Largest `max |field|` over the run, relative to the initial one.
    pub max_abs_ratio: f64,
}

/// The accepted-regime verdict for a `surrogate` clause.
#[derive(Clone, Debug)]
pub enum SurrogateResolution {
    /// No `surrogate` clause was declared for a covered solve.
    NotRequested,
    /// The problem is inside the learned operator's accepted regime.
    Run,
    /// The problem is outside the accepted regime; the string says why.
    Fallback(String),
}

/// A `surrogate` clause that passed the regime check.
#[cfg(feature = "surrogate")]
#[derive(Clone, Debug)]
pub struct SurrogatePlan {
    /// The law or reaction the solve named.
    pub target: String,
    /// Which learned regime covers the solve.
    pub regime: SurrogateRegime,
    /// Uniform advection velocity the advection regime was trained for.
    pub velocity: [f64; 2],
    /// Coarse step length of the learned operator, in seconds.
    pub dt: f64,
    /// Whole trained steps requested after applying the optional cap.
    pub steps: usize,
    /// Relative L2 tolerance against the reference trajectory, when requested.
    pub error_bound: Option<f64>,
    /// The state the learned operator starts from.
    pub initial: SurrogateField,
}

/// A 3D `surrogate` clause that passed the regime check.
#[cfg(feature = "surrogate")]
#[derive(Clone, Debug)]
pub struct SurrogatePlan3D {
    /// The law or reaction the solve named.
    pub target: String,
    /// Uniform advection velocity the 3D operator runs with.
    pub velocity: [f64; 3],
    /// Amplitude of the Taylor–Green vortex when that is the selected regime.
    pub taylor_green: Option<f64>,
    /// Coarse step length of the learned operator, in seconds.
    pub dt: f64,
    /// Whole trained steps requested after applying the optional cap.
    pub steps: usize,
    /// Relative L2 tolerance against the reference trajectory, when requested.
    pub error_bound: Option<f64>,
    /// The state the learned operator starts from.
    pub initial: SurrogateField3D,
}

/// A completed `--amr` run.
#[derive(Debug)]
pub struct AmrOutcome {
    /// Everything [`AmrDomain::run`] measured.
    pub report: AmrRunReport,
    /// Simulated seconds covered by the coarse intervals.
    pub simulated_seconds: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
    /// Base brick decomposition, in level-0 bricks.
    pub bricks_xy: [usize; 2],
    /// Finest level the driver was allowed to split to.
    pub max_level: u8,
    /// Coarse interval length passed to the adaptive driver.
    pub coarse_dt: f64,
    /// Grid-averaged diffusivity, converted to base-cell units.
    pub diffusivity: f64,
    /// Grid-averaged volumetric heat capacity.
    pub capacity: f64,
    /// Backend line the report prints, e.g. `cpu (amr)` or `gpu (metal) (amr)`.
    pub backend: String,
}

/// Honest statement about what adaptive brick refinement costs on one CPU
/// thread and what it solves.
pub const AMR_NOTE: &str = "adaptive bricks track the temperature front with local heat \
     capacities and conductivities. The coarse-fine register conserves energy. Reported \
     material means are diagnostics. This run measures refinement and does not estimate speedup.";

/// A completed `--tiles` run.
#[derive(Debug)]
pub struct TiledOutcome {
    /// Everything [`TiledDomain::run`] measured.
    pub report: TiledRunReport,
    /// Simulated seconds covered by the coarse intervals.
    pub simulated_seconds: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
}

/// A completed 2D `--tiles` run on the device.
#[derive(Debug)]
pub struct TiledGpuOutcome {
    /// Device backend that produced the run, e.g. `gpu (metal)`.
    pub backend: String,
    /// Grid width and height in cells.
    pub grid: [usize; 2],
    /// Bricks along `x` and `y`.
    pub bricks_xy: [usize; 2],
    /// Real cells inside one brick, along `x` and `y`.
    pub brick_extents: [usize; 2],
    /// Local two-level steps taken.
    pub steps: u32,
    /// Simulated seconds covered.
    pub simulated_seconds: f64,
    /// Fine substep length.
    pub dt: f64,
    /// Unweighted volume integral of temperature at the start.
    pub scalar_start: f64,
    /// Unweighted volume integral of temperature at the end.
    pub scalar_end: f64,
    /// Capacity-weighted energy at the start.
    pub energy_start: f64,
    /// Capacity-weighted energy at the end.
    pub energy_end: f64,
    /// Energy that entered through the domain boundary.
    pub energy_in: f64,
    /// Energy that left through the domain boundary.
    pub energy_out: f64,
    /// Cells that advance twice per local step.
    pub fine_cells: usize,
    /// Cells that advance once per local step.
    pub coarse_cells: usize,
    /// Compute dispatches issued per local step.
    pub dispatches_per_step: u32,
    /// Mean temperature over the body.
    pub sphere_mean: f64,
    /// Mean temperature over the fluid.
    pub water_mean: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
}

impl TiledGpuOutcome {
    /// Absolute change in the unweighted temperature integral.
    pub fn scalar_drift(&self) -> f64 {
        self.scalar_end - self.scalar_start
    }

    /// [`Self::scalar_drift`] relative to the initial total.
    pub fn scalar_drift_relative(&self) -> f64 {
        relative_thermal_drift(self.scalar_drift(), self.scalar_start)
    }

    /// Change in `sum(capacity * temperature * volume)` that the boundary
    /// fluxes do not account for.
    pub fn energy_drift(&self) -> f64 {
        (self.energy_end - self.energy_start) - (self.energy_in - self.energy_out)
    }

    /// [`Self::energy_drift`] relative to the initial total.
    pub fn energy_drift_relative(&self) -> f64 {
        relative_thermal_drift(self.energy_drift(), self.energy_start)
    }
}

fn relative_thermal_drift(drift: f64, initial: f64) -> f64 {
    drift.abs() / initial.abs().max(f64::MIN_POSITIVE)
}

/// A completed 3D `--tiles` run on the device.
#[derive(Debug)]
pub struct Tiled3dGpuOutcome {
    /// Device backend that produced the run, e.g. `gpu (metal)`.
    pub backend: String,
    /// Grid extents in cells.
    pub grid: [usize; 3],
    /// Bricks along `x`, `y` and `z`.
    pub bricks_xyz: [usize; 3],
    /// Real cells inside one brick, along `x`, `y` and `z`.
    pub brick_extents: [usize; 3],
    /// Local steps taken.
    pub steps: u32,
    /// Simulated seconds covered.
    pub simulated_seconds: f64,
    /// Step length actually applied.
    pub dt: f64,
    /// Largest local Courant number at that step.
    pub max_courant: f64,
    /// Unweighted volume integral of temperature at the start.
    pub scalar_start: f64,
    /// Unweighted volume integral of temperature at the end.
    pub scalar_end: f64,
    /// Capacity-weighted energy at the start.
    pub energy_start: f64,
    /// Capacity-weighted energy at the end.
    pub energy_end: f64,
    /// Boundary inflow accumulated by the solver.
    pub energy_in: f64,
    /// Boundary outflow accumulated by the solver.
    pub energy_out: f64,
    /// Compute dispatches issued per local step.
    pub dispatches_per_step: u32,
    /// Mean temperature over the body.
    pub sphere_mean: f64,
    /// Mean temperature over the fluid.
    pub water_mean: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
}

impl Tiled3dGpuOutcome {
    /// Absolute change in the unweighted temperature integral.
    pub fn scalar_drift(&self) -> f64 {
        self.scalar_end - self.scalar_start
    }

    /// [`Self::scalar_drift`] relative to the initial total.
    pub fn scalar_drift_relative(&self) -> f64 {
        relative_thermal_drift(self.scalar_drift(), self.scalar_start)
    }

    /// Refined absolute energy drift, folding in the boundary ledger.
    pub fn energy_drift(&self) -> f64 {
        (self.energy_end - self.energy_start) - (self.energy_in - self.energy_out)
    }

    /// [`Self::energy_drift`] relative to the initial total.
    pub fn energy_drift_relative(&self) -> f64 {
        relative_thermal_drift(self.energy_drift(), self.energy_start)
    }
}

/// A completed 3D `--amr` run.
#[derive(Debug)]
pub struct Amr3dOutcome {
    /// Everything [`AmrDomain3D::run`] measured.
    pub report: AmrRunReport3D,
    /// Simulated seconds covered by the coarse intervals.
    pub simulated_seconds: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
    /// Base brick decomposition, in level-0 bricks.
    pub bricks_xyz: [usize; 3],
    /// Finest level the driver was allowed to split to.
    pub max_level: u8,
    /// Coarse interval length passed to the adaptive driver.
    pub coarse_dt: f64,
    /// Grid-averaged diffusivity, converted to base-cell units.
    pub diffusivity: f64,
    /// Grid-averaged volumetric heat capacity.
    pub capacity: f64,
    /// Backend line the report prints, e.g. `cpu (amr)` or `gpu (metal) (amr)`.
    pub backend: String,
}

/// A completed 3D `--tiles` run.
#[derive(Debug)]
pub struct Tiled3dOutcome {
    /// Everything [`TiledDomain3D::run`] measured.
    pub report: TiledRunReport3D,
    /// Simulated seconds covered by the coarse intervals.
    pub simulated_seconds: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
}

/// Honest statement about what brick tiling costs on one CPU thread.
pub const TILING_NOTE: &str = "a brick decomposition for adaptivity, not a speedup: \
     measured about 1.5x slower at 4k cells";

/// Why the tiled thermal report has both a mass drift and a temperature
/// integral drift.
pub const THERMAL_INTEGRAL_NOTE: &str = "thermal transport moves no mass, so mass drift is zero; \
     the temperature integral is the unweighted sum of T and changes as heat crosses the piecewise \
     heat capacity, while the capacity-weighted energy is conserved";

/// Cells per side of a level-0 adaptive brick, matching
/// `physis_space::refine::BRICK_SIDE`.
const AMR_BRICK_SIDE: usize = 8;

/// Fine substeps per tiled interval, matching `physis_space::advect::SUBSTEPS`.
const TILED_SUBSTEPS: u32 = 2;

/// Velocity and pressure figures from a coupled run.
#[derive(Debug, Clone, Copy)]
pub struct FlowOutcome {
    /// Largest face speed after any step, m/s.
    pub max_velocity: f64,
    /// Mean cell-centred upward velocity in the column above the body, m/s.
    ///
    /// The column is two body radii each side of the axis and one to four
    /// radii above it, so it spans the rising core *and* the return flow that
    /// closes the circulation. It is reported for continuity; the plume itself
    /// is described by [`Self::plume_peak_velocity`].
    pub mean_upward_velocity: f64,
    /// Cells the plume average was taken over.
    pub plume_cells: usize,
    /// Fastest cell-centred upward velocity in the column, m/s.
    pub plume_peak_velocity: f64,
    /// Distance of that peak from the body's axis, in m.
    pub plume_peak_offset: f64,
    /// Mean upward velocity over the outer band of the column at the height of
    /// the peak, m/s; the return flow makes this negative.
    pub plume_edge_velocity: f64,
    /// Mean conjugate-gradient iterations per pressure projection.
    pub mean_pressure_iterations: f64,
    /// Largest conjugate-gradient iteration count in one projection.
    pub max_pressure_iterations: usize,
    /// Largest `|div v|` immediately after a projection, 1/s.
    pub max_divergence: f64,
    /// Largest residual slip on a face touching the body, m/s.
    pub max_slip_speed: f64,
    /// Final body centre, m.
    pub body_position: [f64; 2],
    /// Final body velocity, m/s.
    pub body_velocity: [f64; 2],
    /// Final net force on the body, N.
    pub body_force: [f64; 2],
    /// Declared uniform interface traction on the body in Pa, when the couple
    /// binds `traction` to a constant `Vector<Pa>` quantity.
    pub body_traction: Option<[f64; 2]>,
    /// Declared interface traction integrated over the body surface, N.
    pub body_traction_force: Option<[f64; 2]>,
    /// Final torque about the body centre, N·m.
    pub body_torque: f64,
    /// Path length the body travelled, m.
    pub body_travel: f64,
    /// Final angular velocity about the body centre, rad/s.
    pub body_angular_velocity: f64,
    /// Final orientation of the body, rad.
    pub body_angle: f64,
    /// Represented material volumes and the separate heat remapping audit.
    pub remap: Remap,
    /// Worst per-step relative residual of the body + fluid momentum budget.
    pub momentum_residual: f64,
    /// Worst per-step relative residual of the body + fluid angular-momentum
    /// budget.
    pub angular_momentum_residual: f64,
}

/// Velocity and pressure figures from a coupled 3D run.
#[derive(Debug, Clone, Copy)]
pub struct FlowOutcome3D {
    /// Largest face speed after any step, m/s.
    pub max_velocity: f64,
    /// Mean cell-centred upward velocity in the column above the body, m/s.
    pub mean_upward_velocity: f64,
    /// Cells the plume average was taken over.
    pub plume_cells: usize,
    /// Fastest cell-centred upward velocity in the column, m/s.
    pub plume_peak_velocity: f64,
    /// Distance of that peak from the body's axis, in m.
    pub plume_peak_offset: f64,
    /// Mean upward velocity over the outer band of the column at the height of
    /// the peak, m/s; the return flow makes this negative.
    pub plume_edge_velocity: f64,
    /// Mean conjugate-gradient iterations per pressure projection.
    pub mean_pressure_iterations: f64,
    /// Largest conjugate-gradient iteration count in one projection.
    pub max_pressure_iterations: usize,
    /// Largest `|div v|` immediately after a projection, 1/s.
    pub max_divergence: f64,
    /// Largest residual slip on a face touching the body, m/s.
    pub max_slip_speed: f64,
    /// Final body centre, m.
    pub body_position: [f64; 3],
    /// Final body velocity, m/s.
    pub body_velocity: [f64; 3],
    /// Final body angular velocity, rad/s.
    pub body_angular_velocity: [f64; 3],
    /// Final net force on the body, N.
    pub body_force: [f64; 3],
    /// Declared uniform interface traction on the body in Pa, when the couple
    /// binds `traction` to a constant `Vector<Pa>` quantity.
    pub body_traction: Option<[f64; 3]>,
    /// Declared interface traction integrated over the sphere surface, N.
    pub body_traction_force: Option<[f64; 3]>,
    /// Final torque about the body centre, N·m.
    pub body_torque: [f64; 3],
    /// Path length the body travelled, m.
    pub body_travel: f64,
    /// Whether the body was held at its initial position.
    pub body_held: bool,
    /// Represented material volumes and the separate heat remapping audit.
    pub remap: Remap,
    /// Worst per-step relative residual of the body + fluid momentum budget.
    pub momentum_residual: f64,
    /// Worst per-step relative residual of the body + fluid angular-momentum
    /// budget.
    pub angular_momentum_residual: f64,
}

/// Channel figures from an open-boundary momentum run.
#[derive(Debug, Clone, Copy)]
pub struct ChannelOutcome {
    /// Largest face speed after any step, m/s.
    pub max_velocity: f64,
    /// Mean `u` across the near-outlet section, m/s.
    pub centreline_mean: f64,
    /// Relative L2 error of the near-outlet `u(y)` against the analytic
    /// Poiseuille parabola with mean `inflow`.
    pub poiseuille_error: f64,
    /// Mean conjugate-gradient iterations per pressure projection.
    pub mean_pressure_iterations: f64,
    /// Largest conjugate-gradient iteration count in one projection.
    pub max_pressure_iterations: usize,
    /// Largest `|div v|` immediately after a projection, 1/s.
    pub max_divergence: f64,
    /// Volume flux through the inlet per unit depth, m²/s.
    pub inlet_flux: f64,
    /// Volume flux through the outlet per unit depth, m²/s.
    pub outlet_flux: f64,
}

/// MPM figures from a soft-body run.
#[derive(Debug, Clone, Copy)]
pub struct MpmOutcome {
    /// Number of material points.
    pub particles: usize,
    /// Initial centre of mass, m.
    pub centroid_initial: [f64; 3],
    /// Final centre of mass, m.
    pub centroid_final: [f64; 3],
    /// Mass-weighted centre-of-mass velocity, m/s.
    pub velocity: [f64; 3],
    /// Fastest material point, m/s.
    pub max_speed: f64,
    /// Total mechanical energy (kinetic + elastic + gravitational), J.
    pub total_energy: f64,
    /// Exact particle mass at the end, kg.
    pub mass: f64,
    /// Absolute change in particle mass over the run, kg.
    pub mass_drift: f64,
    /// Relative change in particle mass over the run.
    pub mass_drift_relative: f64,
    /// Largest particle-to-node transfer mass gap over the run, kg.
    pub transfer_gap: Option<f64>,
    /// J2 plasticity figures, when the body declares `yield_stress`.
    pub plasticity: Option<PlasticityOutcome>,
    /// Scalar damage figures, when the body declares a fracture model.
    pub damage: Option<DamageOutcome>,
    /// Combined J2 plastic-damage figures, when the body declares both.
    pub plastic_damage: Option<PlasticDamageOutcome>,
    /// Fluid-coupling figures, when the body declares `fluid: <material>`.
    pub coupling: Option<CouplingOutcome>,
    /// Resampling figures, when the body declares `max_stretch`.
    pub resample: Option<ResampleOutcome>,
}

/// Resampling summary for a soft body that declared `max_stretch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResampleOutcome {
    /// Declared particle-stretch bound in multiples of the particle spacing.
    pub max_stretch: f64,
    /// Material-point spacing (m).
    pub spacing: f64,
    /// Resolution threshold `max_stretch * spacing` (m).
    pub resolution: f64,
    /// Splits performed over the run.
    pub splits: usize,
    /// Particle count before the first step.
    pub particles_before: usize,
    /// Particle count at the end of the run.
    pub particles_after: usize,
    /// Largest particle axis observed after a step (m).
    pub max_extent: f64,
    /// Largest particle axis observed after a step, in multiples of spacing.
    pub max_extent_ratio: f64,
    /// Whether every pass preserved the exact mass total.
    pub mass_exact: bool,
    /// Largest absolute mass change across one pass (kg).
    pub worst_mass_change: f64,
    /// Largest relative energy change of one resampling pass.
    pub worst_energy_change: f64,
}

/// Fluid-coupling summary for a soft body settling in an incompressible flow.
#[derive(Debug, Clone, Copy)]
pub struct CouplingOutcome {
    /// Fluid density `ρ_f` in kg/m³.
    pub fluid_density: f64,
    /// Fluid dynamic viscosity `μ` in Pa·s.
    pub dynamic_viscosity: f64,
    /// Effective sphere radius `a` of the body in metres.
    pub effective_radius: f64,
    /// Body density `ρ_p` in kg/m³.
    pub body_density: f64,
    /// Mean body speed projected onto gravity over the final window, m/s.
    pub terminal_velocity: f64,
    /// Stokes terminal velocity `2 Δρ |g| a² / (9 μ)`, m/s.
    pub stokes_velocity: f64,
    /// Reynolds number `ρ_f |v| 2a / μ` at the measured terminal velocity.
    pub reynolds: f64,
    /// Schiller–Naumann correction `1 + 0.15 Re^0.687`.
    pub schiller_naumann: f64,
    /// Schiller–Naumann corrected terminal velocity, m/s.
    pub corrected_velocity: f64,
    /// `|v_measured − v_corrected| / v_corrected`.
    pub velocity_error: f64,
    /// Worst per-step relative momentum ledger residual over the run.
    pub momentum_residual: f64,
    /// Largest post-projection divergence over the run, 1/s.
    pub worst_divergence: f64,
    /// Largest pressure-solve iteration count seen over the run.
    pub pressure_iterations: usize,
}

/// J2 plasticity summary for a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasticityOutcome {
    /// Declared yield stress `σ_y` (Pa).
    pub yield_stress: f64,
    /// Declared isotropic hardening modulus `H` (Pa).
    pub hardening: f64,
    /// Largest mean von Mises stress seen over the run (Pa).
    pub peak_mean_equivalent_stress: f64,
    /// Largest mean axial stress seen over the run (Pa).
    pub peak_axial_stress: f64,
    /// Final mean von Mises stress (Pa).
    pub mean_equivalent_stress: f64,
    /// Final mean equivalent plastic strain.
    pub mean_plastic_strain: f64,
    /// Largest equivalent plastic strain of any material point.
    pub max_plastic_strain: f64,
    /// Accumulated plastic dissipation (J).
    pub dissipated: f64,
}

/// Scalar damage summary for a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamageOutcome {
    /// Declared tensile strength `f_t` (Pa).
    pub tensile_strength: f64,
    /// Declared fracture energy `G_c` (J/m²).
    pub fracture_energy: f64,
    /// Crack-band width `ℓ_c` (m).
    pub band_width: f64,
    /// Mean damage over the body.
    pub mean_damage: f64,
    /// Fraction of material points at `d ≥ 1 − 1e-9`.
    pub broken_fraction: f64,
    /// Accumulated dissipated energy (J).
    pub dissipated: f64,
    /// Elastic energy released from its peak (J).
    pub released: f64,
    /// Stored elastic energy at the end of the run (J).
    pub elastic_energy: f64,
    /// Largest mean axial stress seen over the run (Pa).
    pub peak_axial_stress: f64,
    /// Final mean axial stress (Pa).
    pub mean_axial_stress: f64,
}

/// Combined J2 plasticity and scalar damage summary for a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasticDamageOutcome {
    /// Declared yield stress `σ_y` (Pa).
    pub yield_stress: f64,
    /// Declared isotropic hardening modulus `H` (Pa).
    pub hardening: f64,
    /// Declared tensile strength `f_t` (Pa).
    pub tensile_strength: f64,
    /// Declared fracture energy `G_c` (J/m²).
    pub fracture_energy: f64,
    /// Crack-band width `ℓ_c` (m).
    pub band_width: f64,
    /// Final mean degraded von Mises stress (Pa).
    pub mean_equivalent_stress: f64,
    /// Largest mean degraded von Mises stress seen over the run (Pa).
    pub peak_mean_equivalent_stress: f64,
    /// Final mean equivalent plastic strain.
    pub mean_plastic_strain: f64,
    /// Largest equivalent plastic strain of any material point.
    pub max_plastic_strain: f64,
    /// Final mean damage over the body.
    pub mean_damage: f64,
    /// Fraction of material points at `d ≥ 1 − 1e-9`.
    pub broken_fraction: f64,
    /// Accumulated combined dissipation `D_p + D_d` (J).
    pub dissipated: f64,
    /// Accumulated degraded plastic work `D_p` (J).
    pub plastic_dissipation: f64,
    /// Accumulated energy released by damage `D_d` (J).
    pub damage_dissipation: f64,
    /// Stored elastic energy at the end of the run (J).
    pub elastic_energy: f64,
    /// Largest mean axial stress seen over the run (Pa).
    pub peak_axial_stress: f64,
    /// Final mean axial stress (Pa).
    pub mean_axial_stress: f64,
}

/// Element totals before and after the accounting horizon.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementReport {
    /// Element symbol, e.g. `C`, `H`, `O` or `P`.
    pub element: String,
    /// Total amount at the start of the accounting horizon, including the
    /// element content supplied by the capillary wall and buffered reactants.
    pub before: f64,
    /// Total amount at the end of the run.
    pub after: f64,
    /// Element amount supplied by the wall and buffered reactants during accounting.
    pub supplied: f64,
    /// `|after - before| / max(|before|, |after|)`.
    pub relative_drift: f64,
}

/// Oxygen, product and element figures from a reaction run.
#[derive(Debug, Clone)]
pub struct ReactionOutcome {
    /// Total O₂ in the tissue after the steady-state warm-up.
    pub o2_initial: f64,
    /// Total O₂ in the tissue at the end of the run.
    pub o2_final: f64,
    /// O₂ that entered through the capillary wall.
    pub supplied: f64,
    /// O₂ removed by the Michaelis–Menten reaction.
    pub consumed: f64,
    /// Mean O₂ flux through the capillary wall over the accounting horizon,
    /// `mol/(m² s)`.
    pub wall_flux: f64,
    /// `initial + supplied - consumed - final`.
    pub balance: f64,
    /// The same residual relative to the supplied amount.
    pub balance_relative: f64,
    /// Smallest tissue O₂ concentration.
    pub min_tissue: f64,
    /// Mean tissue O₂ concentration.
    pub mean_tissue: f64,
    /// Distance from the wall where O₂ falls to `1/e` of the vessel value.
    pub penetration_depth: f64,
    /// First-order reaction–diffusion length `sqrt(D Km / (n Vmax))`.
    pub analytic_depth: Option<f64>,
    /// Steps advanced before accounting to reach steady state.
    pub warmup_steps: usize,
    /// Species names in network order.
    pub species_names: Vec<String>,
    /// Total moles of every species in the tissue at the end of the run.
    pub species_totals: Vec<f64>,
    /// Per-element totals before and after accounting, for known formulas.
    pub elements: Vec<ElementReport>,
    /// Largest element relative drift over the run.
    pub element_drift: f64,
    /// Whether every reaction balances every known element.
    pub stoichiometry_balanced: bool,
}

/// Which solver engine a 3D spatial reaction run uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpatialEngine {
    /// Hybrid continuum bridge in the exact solver (threshold 1 molecule).
    #[default]
    Exact,
    /// Every cell stochastic, advanced with stability-bounded tau-leaps.
    Tau,
}

impl SpatialEngine {
    /// The label shown in reports and JSON.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            SpatialEngine::Exact => "exact",
            SpatialEngine::Tau => "tau-leaping",
        }
    }
}

/// Integer oxygen accounting and profile from a 3D spatial reaction run.
#[derive(Debug, Clone)]
pub struct ReactionSpatial3DOutcome {
    /// Engine that advanced the spatial state.
    pub engine: SpatialEngine,
    /// Steps advanced before accounting to reach steady state.
    pub warmup_steps: usize,
    /// Whether the substrate profile settled during the warm-up.
    pub warmup_converged: bool,
    /// Substrate molecules in the tissue before the accounting window.
    pub before: u64,
    /// Substrate molecules in the tissue after the accounting window.
    pub after: u64,
    /// Substrate molecules that entered through the capillary wall.
    pub inflow: u64,
    /// Substrate molecules that left through the capillary wall.
    pub outflow: u64,
    /// Substrate molecules consumed by the reactions.
    pub consumed: u64,
    /// Whether every species' integer ledger closes exactly.
    pub ledger_exact: bool,
    /// Mean O₂ flux through the capillary wall, `mol/(m² s)`.
    pub wall_flux: f64,
    /// Smallest time-averaged tissue O₂ concentration, `mol/m³`.
    pub min_tissue: f64,
    /// Mean time-averaged tissue O₂ concentration, `mol/m³`.
    pub mean_tissue: f64,
    /// Diffusion length fitted from the time-averaged profile, `m`.
    pub diffusion_length: f64,
    /// First-order reaction–diffusion length `sqrt(D Km / (n Vmax))`, `m`.
    pub analytic_depth: Option<f64>,
    /// Relative difference between the fitted and analytic lengths.
    pub diffusion_error: f64,
    /// Total moles of every species in the tissue at the end of the run.
    pub species_totals: Vec<f64>,
    /// Species names in network order.
    pub species_names: Vec<String>,
    /// Largest element relative drift over the run.
    pub element_drift: f64,
    /// Whether every reaction balances every known element.
    pub stoichiometry_balanced: bool,
    /// Per-element totals before and after accounting, for known formulas.
    pub elements: Vec<ElementReport>,
}

/// Advances the configuration by at most `step_cap` steps.
///
/// # Errors
///
/// Returns a message when the solver rejects a step (a malformed `dt`, a grid
/// mismatch, or a non-positive coefficient).
#[allow(dead_code)]
pub fn execute(config: &Config, step_cap: Option<u32>) -> Result<Outcome, String> {
    execute_with_engine(config, step_cap, SpatialEngine::Exact)
}

/// Advances the configuration by at most `step_cap` steps with the chosen 3D
/// spatial reaction engine.
///
/// # Errors
///
/// Returns a message when the solver rejects a step.
pub fn execute_with_engine(
    config: &Config,
    step_cap: Option<u32>,
    spatial_engine: SpatialEngine,
) -> Result<Outcome, String> {
    execute_with_sink_engine(config, step_cap, &mut NoFrames, spatial_engine)
}

/// Advances the configuration by at most `step_cap` steps, reporting
/// intermediate fields to `sink`.
///
/// # Errors
///
/// Returns a message when the solver rejects a step (a malformed `dt`, a grid
/// mismatch, or a non-positive coefficient) or the sink rejects a frame.
#[allow(dead_code)]
pub fn execute_with_sink(
    config: &Config,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    execute_with_sink_engine(config, step_cap, sink, SpatialEngine::Exact)
}

/// Advances the configuration by at most `step_cap` steps with the chosen 3D
/// spatial reaction engine, reporting intermediate fields to `sink`.
///
/// # Errors
///
/// Returns a message when the solver rejects a step (a malformed `dt`, a grid
/// mismatch, or a non-positive coefficient) or the sink rejects a frame.
pub fn execute_with_sink_engine(
    config: &Config,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
    spatial_engine: SpatialEngine,
) -> Result<Outcome, String> {
    execute_with_sink_engine_diffusion(
        config,
        step_cap,
        sink,
        spatial_engine,
        None,
        "cpu (spatial 3D)",
    )
}

/// Advances the configuration by at most `step_cap` steps, delegating the 3D
/// spatial continuum diffusion to `diffusion` when one is supplied and naming
/// the backend in the report as `spatial_backend`.
///
/// # Errors
///
/// Returns a message when the solver rejects a step, the sink rejects a
/// frame, or the diffusion backend fails.
pub fn execute_with_sink_engine_diffusion(
    config: &Config,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
    spatial_engine: SpatialEngine,
    diffusion: Option<&mut dyn EdgeDiffuser>,
    spatial_backend: &str,
) -> Result<Outcome, String> {
    match config {
        Config::Thermal(config) => execute_thermal(config, step_cap, sink),
        Config::Thermal3D(config) => execute_thermal3d(config, step_cap, sink),
        Config::Flow(config) => execute_flow(config, step_cap, sink),
        Config::Flow3D(config) => execute_flow3d(config, step_cap, sink),
        Config::Equations(config) => crate::equations::execute(config, step_cap, sink),
        Config::Channel(config) => execute_channel(config, step_cap),
        Config::Reaction(config) => execute_reaction(config, step_cap, sink),
        Config::ReactionSpatial3D(config) => execute_reaction_spatial3d(
            config,
            step_cap,
            sink,
            spatial_engine,
            diffusion,
            spatial_backend,
        ),
        Config::Mpm(config) => execute_mpm(config, step_cap),
        Config::Population(config) => execute_population(config),
    }
}

/// Integer ledger for a population ensemble.
///
/// Every sample path starts at `initial`, gains one molecule per birth event
/// and loses one per death event, so the final count must close
/// `initial + births - deaths == final` exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PopulationLedger {
    /// Sum of the ensemble's initial counts.
    pub initial: u64,
    /// Total birth events across the ensemble.
    pub births: u64,
    /// Total death events across the ensemble.
    pub deaths: u64,
    /// Sum of the ensemble's final counts.
    pub final_counts: u64,
    /// Whether the integer ledger closes exactly.
    pub exact: bool,
}

/// Final-count statistics and ledger from a stochastic population run.
#[derive(Debug, Clone)]
pub struct PopulationOutcome {
    /// Species whose molecules make up the population.
    pub species: String,
    /// Domain the population was declared over, when one was given.
    pub domain: Option<String>,
    /// Initial molecule count per replicate.
    pub initial_count: u64,
    /// Number of independent sample paths.
    pub replicates: usize,
    /// Simulated horizon in seconds.
    pub duration: f64,
    /// Per-capita birth rate, in `1/s`.
    pub birth_rate: f64,
    /// Per-capita death rate, in `1/s`.
    pub death_rate: f64,
    /// Ensemble mean of the final count.
    pub mean_final: f64,
    /// Sample standard deviation of the final count.
    pub std_final: f64,
    /// Analytic mean `N0 exp((b - d) t)`.
    pub analytic_mean: f64,
    /// Analytic standard deviation of the linear birth–death process.
    pub analytic_std: f64,
    /// Relative error of the ensemble mean against the analytic mean.
    pub mean_relative_error: f64,
    /// Relative error of the ensemble standard deviation against the analytic
    /// standard deviation.
    pub std_relative_error: f64,
    /// Integer ledger across the ensemble.
    pub ledger: PopulationLedger,
    /// Total Gillespie events across the ensemble.
    pub events: usize,
}

/// Analytic mean and standard deviation of a linear birth–death process.
///
/// With per-capita birth rate `b` and death rate `d` from `initial` molecules,
/// the mean at time `t` is `N0 exp((b - d) t)` and the variance is
/// `N0 (b + d)/(b - d) exp((b - d) t) (exp((b - d) t) - 1)`, with the `b = d`
/// limit `2 N0 b t`.
#[must_use]
pub fn analytic_birth_death(initial: f64, birth: f64, death: f64, time: f64) -> (f64, f64) {
    let growth = birth - death;
    let exp = (growth * time).exp();
    let mean = initial * exp;
    let factor = if growth.abs() < 1.0e-12 {
        (birth + death) * time
    } else {
        (birth + death) / growth * (exp - 1.0)
    };
    let variance = (initial * exp * factor).max(0.0);
    (mean, variance.sqrt())
}

fn execute_population(config: &PopulationConfig) -> Result<Outcome, String> {
    let species = config.species.as_str();
    let mut network = ReactionNetwork::new([species]).map_err(|error| error.to_string())?;
    if config.birth_rate > 0.0 {
        network
            .add_reaction(
                ReactionSpec::new("birth", [(species, 1.0)], [(species, 2.0)])
                    .with_law(MassAction::new(config.birth_rate)),
            )
            .map_err(|error| error.to_string())?;
    }
    if config.death_rate > 0.0 {
        network
            .add_reaction(
                ReactionSpec::new("death", [(species, 1.0)], Vec::<(&str, f64)>::new())
                    .with_law(MassAction::new(config.death_rate)),
            )
            .map_err(|error| error.to_string())?;
    }

    const MAX_EVENTS: usize = 10_000_000;
    let mut ledger = PopulationLedger::default();
    let mut final_counts = Vec::with_capacity(config.replicates);
    let mut total_events = 0usize;

    for replicate in 0..config.replicates {
        let mut rng = Rng::from_seed(config.seed.wrapping_add(replicate as u64));
        let run = gillespie_direct(
            &network,
            &[config.initial_count],
            1.0,
            config.duration,
            MAX_EVENTS,
            &mut rng,
        )
        .map_err(|error| format!("replicate {replicate}: {error}"))?;

        let mut births = 0_u64;
        let mut deaths = 0_u64;
        for window in run.counts.windows(2) {
            let before = window[0][0];
            let after = window[1][0];
            if after >= before {
                births += after - before;
            } else {
                deaths += before - after;
            }
        }
        let final_count = run
            .final_counts()
            .first()
            .copied()
            .unwrap_or(config.initial_count);
        ledger.initial += config.initial_count;
        ledger.births += births;
        ledger.deaths += deaths;
        ledger.final_counts += final_count;
        total_events += run.events();
        final_counts.push(final_count as f64);
    }

    ledger.exact = i128::from(ledger.initial) + i128::from(ledger.births)
        - i128::from(ledger.deaths)
        == i128::from(ledger.final_counts);

    let replicates = config.replicates as f64;
    let mean = final_counts.iter().sum::<f64>() / replicates;
    let variance = if config.replicates > 1 {
        final_counts
            .iter()
            .map(|count| (count - mean).powi(2))
            .sum::<f64>()
            / (replicates - 1.0)
    } else {
        0.0
    };
    let std = variance.sqrt();
    let (analytic_mean, analytic_std) = analytic_birth_death(
        config.initial_count as f64,
        config.birth_rate,
        config.death_rate,
        config.duration,
    );
    let relative_error = |found: f64, expected: f64| {
        if expected > 0.0 {
            (found - expected).abs() / expected
        } else {
            0.0
        }
    };

    let conservation = ConservationReport {
        mass_initial: ledger.initial as f64,
        mass_final: ledger.final_counts as f64,
        mass_in: ledger.births as f64,
        mass_out: ledger.deaths as f64,
        ..ConservationReport::default()
    };

    Ok(Outcome {
        backend: "cpu (Gillespie direct)".to_owned(),
        steps: config.replicates,
        simulated_seconds: config.duration,
        max_courant: 0.0,
        conservation,
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        channel: None,
        equations: None,
        population: Some(PopulationOutcome {
            species: config.species.clone(),
            domain: config.domain.clone(),
            initial_count: config.initial_count,
            replicates: config.replicates,
            duration: config.duration,
            birth_rate: config.birth_rate,
            death_rate: config.death_rate,
            mean_final: mean,
            std_final: std,
            analytic_mean,
            analytic_std,
            mean_relative_error: relative_error(mean, analytic_mean),
            std_relative_error: relative_error(std, analytic_std),
            ledger,
            events: total_events,
        }),
        flow: None,
        flow3d: None,
        mpm: None,
        surrogate: None,
        field: None,
    })
}

/// Clamps a requested step to the tighter of the momentum, thermal and
/// buoyancy-acceleration stability limits, so the operator-split step is stable
/// in both equations.
///
/// The velocity-based limit only sees the velocity at the start of the step; a
/// hot body accelerates the fluid inside one step, so the clamp additionally
/// requires `dt * 2 (|v| + a dt) / dx <= max_courant` for the largest buoyant
/// acceleration `a`, which bounds the end-of-step velocity as well.
///
/// # Errors
///
/// Returns a message when the request is not a positive finite number.
pub fn clamp_coupled_dt(
    flow: &IncompressibleFlow,
    thermal: &AdvectionDiffusion,
    cfl: &CflControl,
    max_acceleration: f64,
    requested: f64,
) -> Result<f64, String> {
    let mut limit = flow
        .clamp_dt(cfl, requested)
        .map_err(|error| format!("coupled time step rejected: {error}"))?;
    limit = limit.min(cfl.stable_dt(thermal).unwrap_or(f64::INFINITY));
    if max_acceleration.is_finite() && max_acceleration > 0.0 {
        let grid = flow.grid();
        let cell = grid.dx().min(grid.dy());
        let speed = flow.velocity().max_speed();
        let budget = 2.0 * max_acceleration * cfl.max_courant * cell;
        // The root in the form that does not subtract: `-speed + sqrt(..)` cancels
        // to zero when the acceleration is tiny beside the speed.
        let accelerated = cfl.max_courant * cell / (speed + (speed * speed + budget).sqrt());
        limit = limit.min(accelerated);
    }
    Ok(limit)
}

/// The 3D twin of [`clamp_coupled_dt`]: the tighter of the 3D momentum,
/// thermal and buoyant-acceleration stability limits.
///
/// # Errors
///
/// Returns a message when the request is not a positive finite number.
pub fn clamp_coupled_dt3d(
    flow: &IncompressibleFlow3D,
    thermal: &AdvectionDiffusion3D,
    cfl: &CflControl3D,
    max_acceleration: f64,
    requested: f64,
) -> Result<f64, String> {
    let mut limit = flow
        .clamp_dt(cfl, requested)
        .map_err(|error| format!("coupled time step rejected: {error}"))?;
    limit = limit.min(cfl.stable_dt(thermal).unwrap_or(f64::INFINITY));
    if max_acceleration.is_finite() && max_acceleration > 0.0 {
        let grid = flow.grid();
        let cell = grid.dx().min(grid.dy()).min(grid.dz());
        let speed = flow.velocity().max_speed();
        let budget = 2.0 * max_acceleration * cfl.max_courant * cell;
        // The root in the form that does not subtract: `-speed + sqrt(..)` cancels
        // to zero when the acceleration is tiny beside the speed.
        let accelerated = cfl.max_courant * cell / (speed + (speed * speed + budget).sqrt());
        limit = limit.min(accelerated);
    }
    Ok(limit)
}

/// The energy-equation backend of the coupled thermal–flow loop.
///
/// The momentum step is pluggable through [`CoupledFlow`]; the energy step is
/// pluggable here so the GPU path can reuse the same loop, step clamp, body
/// bookkeeping and conservation ledger.
pub trait CoupledThermal {
    /// Backend label printed in the report, e.g. `cpu` or `gpu (metal)`.
    fn backend(&self) -> String;
    /// The current temperature field on the host.
    fn temperature(&self) -> &Scalar2D;
    /// Mutable access used for the material swap when a free body moves.
    fn temperature_mut(&mut self) -> &mut Scalar2D;
    /// Advances the temperature by `dt` with the projected velocity.
    fn advance(
        &mut self,
        model: &AdvectionDiffusion,
        capacity: &HeatCapacity,
        dt: f64,
    ) -> Result<(), String>;
    /// The conservation record for the run so far.
    fn conservation(&mut self, capacity: &HeatCapacity) -> Result<ConservationReport, String>;
}

/// The momentum-step backend of the coupled thermal–flow loop.
///
/// The reference path runs [`IncompressibleFlow::step`] on the host, which
/// predicts and projects with the IC(0) pressure solve. The GPU path splits
/// the same step into [`IncompressibleFlow::predict_velocity`], a device
/// [`physis_gpu::PressureProjection`] and the velocity update, so the coupled
/// loop itself — step clamp, body bookkeeping and energy ledger — is shared.
pub trait CoupledFlow {
    /// Advances the momentum equations by one projected step and reports the
    /// same diagnostics a host [`IncompressibleFlow::step`] would.
    fn advance(
        &mut self,
        flow: &mut IncompressibleFlow,
        cfl: &CflControl,
        dt: f64,
        temperature: &Scalar2D,
        region: &Region,
        pivot: [f64; 2],
    ) -> Result<FlowStep, String>;
}

/// The host momentum step: prediction and IC(0) pressure projection together.
pub struct HostFlow;

impl CoupledFlow for HostFlow {
    fn advance(
        &mut self,
        flow: &mut IncompressibleFlow,
        cfl: &CflControl,
        dt: f64,
        temperature: &Scalar2D,
        region: &Region,
        _pivot: [f64; 2],
    ) -> Result<FlowStep, String> {
        flow.step(cfl, dt, Some(temperature), Some(region))
            .map_err(|error| format!("flow step failed: {error}"))
    }
}

/// The CPU reference energy step and its running conservation ledger.
struct CpuThermal {
    temperature: Scalar2D,
    ledger: ConservationLedger,
}

impl CpuThermal {
    fn new(temperature: Scalar2D, capacity: &HeatCapacity) -> Self {
        let mut ledger = ConservationLedger::new();
        ledger.begin_energy(&temperature, capacity);
        Self {
            temperature,
            ledger,
        }
    }
}

impl CoupledThermal for CpuThermal {
    fn backend(&self) -> String {
        "cpu".to_owned()
    }

    fn temperature(&self) -> &Scalar2D {
        &self.temperature
    }

    fn temperature_mut(&mut self) -> &mut Scalar2D {
        &mut self.temperature
    }

    fn advance(
        &mut self,
        model: &AdvectionDiffusion,
        _capacity: &HeatCapacity,
        dt: f64,
    ) -> Result<(), String> {
        let energy_step = self
            .temperature
            .advance(model, dt)
            .map_err(|error| format!("energy step failed: {error}"))?;
        self.ledger.account_flux(&energy_step.fluxes, dt);
        self.temperature = energy_step.state;
        Ok(())
    }

    fn conservation(&mut self, capacity: &HeatCapacity) -> Result<ConservationReport, String> {
        Ok(self
            .ledger
            .finish(None, Some((&self.temperature, capacity))))
    }
}

fn execute_channel(config: &ChannelConfig, step_cap: Option<u32>) -> Result<Outcome, String> {
    let flow_config = FlowConfig::new(config.kinematic_viscosity)
        .with_density(config.density)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(config.inflow)
        .with_pressure_tolerance(1.0e-12);
    let mut flow = IncompressibleFlow::new(config.grid.clone(), flow_config)
        .map_err(|error| format!("the flow solver could not be built: {error}"))?;
    if config.velocity != [0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _| velocity);
    }

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0usize;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let flow_step = flow
            .step(&config.cfl, horizon - time, None, None)
            .map_err(|error| format!("channel step failed: {error}"))?;
        time = advance_time(time, flow_step.dt, horizon)?;
        steps += 1;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
    }

    let grid = &config.grid;
    let outlet = grid.nx() - 1;
    let height = grid.ny() as f64 * grid.dy();
    let mut error = 0.0;
    let mut norm = 0.0;
    let mut centreline = 0.0;
    for j in 0..grid.ny() {
        let from_wall = (j as f64 + 0.5) * grid.dy();
        let u = 0.5
            * (flow.velocity().x_at(outlet as isize, j as isize)
                + flow.velocity().x_at(outlet as isize + 1, j as isize));
        let exact = 6.0 * config.inflow * from_wall * (height - from_wall) / (height * height);
        error += (u - exact) * (u - exact);
        norm += exact * exact;
        centreline += u;
    }
    let poiseuille_error = (error / norm).sqrt();
    let centreline_mean = centreline / grid.ny() as f64;

    let mut inlet_flux = 0.0;
    let mut outlet_flux = 0.0;
    for j in 0..grid.ny() {
        inlet_flux += flow.velocity().x_at(0, j as isize) * grid.face_area_x();
        outlet_flux += flow.velocity().x_at(grid.nx() as isize, j as isize) * grid.face_area_x();
    }

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation: ConservationReport {
            mass_initial: 0.0,
            mass_final: 0.0,
            mass_in: 0.0,
            mass_out: 0.0,
            mass_drift: 0.0,
            energy_initial: 0.0,
            energy_final: 0.0,
            energy_in: 0.0,
            energy_out: 0.0,
            energy_drift: 0.0,
        },
        sphere_mean: 0.0,
        water_mean: 0.0,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        equations: None,
        population: None,
        channel: Some(ChannelOutcome {
            max_velocity,
            centreline_mean,
            poiseuille_error,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
            max_divergence,
            inlet_flux,
            outlet_flux,
        }),
        mpm: None,
        surrogate: None,
        field: None,
    })
}

fn execute_flow(
    config: &FlowThermalConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    execute_coupled(
        config,
        step_cap,
        sink,
        |_, capacity, _| Ok(CpuThermal::new(config.temperature.clone(), capacity)),
        HostFlow,
    )
}

/// Runs the coupled thermal–flow configuration with a pluggable momentum step
/// and a pluggable energy step.
pub fn execute_coupled<T, F, S>(
    config: &FlowThermalConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
    make_thermal: F,
    mut flow_stepper: S,
) -> Result<Outcome, String>
where
    T: CoupledThermal,
    F: FnOnce(&IncompressibleFlow, &HeatCapacity, &Scalar2D) -> Result<T, String>,
    S: CoupledFlow,
{
    let mut flow_config = FlowConfig::new(config.kinematic_viscosity)
        .with_density(config.density)
        .with_brinkman(config.brinkman)
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-12);
    if let Some(buoyancy) = config.buoyancy {
        flow_config = flow_config.with_buoyancy(buoyancy);
    }
    let mut flow = IncompressibleFlow::new(config.grid.clone(), flow_config)
        .map_err(|error| format!("the flow solver could not be built: {error}"))?;
    if config.velocity != [0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _| velocity);
    }

    let mut body = RigidBody2D::new(
        config.sphere_centre,
        config.body_velocity,
        config.body_angular_velocity,
        config.sphere_radius,
        config.sphere_density,
        config.density,
        config.body_gravity,
    )
    .map_err(|error| format!("the body could not be built: {error}"))?;
    // A declared uniform surface traction integrates over the unit-depth disk
    // to `traction × perimeter`; the uniform moment about the centre is zero.
    let traction_force = config.body_traction.map(|traction| {
        let perimeter = std::f64::consts::TAU * config.sphere_radius;
        [traction[0] * perimeter, traction[1] * perimeter]
    });
    if let Some(force) = traction_force {
        body.external_force = force;
    }
    let mut region = body.region(&config.grid);
    if region.is_empty() {
        return Err(format!(
            "the body covers no cell of the {}x{} grid",
            config.grid.nx(),
            config.grid.ny()
        ));
    }

    if config.body_released() {
        flow.set_body_velocity(body.velocity);
        flow.set_body_angular_velocity(body.angular_velocity);
        flow.set_body_pivot(body.centre);
        flow.impose_body_velocity(&region);
    }

    let mut capacity = config.capacity.clone();
    let mut diffusivity = config.diffusivity.clone();
    let mut thermal = make_thermal(&flow, &capacity, &diffusivity)?;

    let max_acceleration = moving::buoyancy_limit_2d(config);

    let body_mass = body.mass();
    let net_weight = (config.sphere_density - config.density) * body.area();
    let cell = config.grid.dx().min(config.grid.dy());

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_slip_speed: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;
    let mut remap = Remap::new(region.count(), config.grid.cell_count());
    let mut momentum_residual: f64 = 0.0;
    let mut angular_momentum_residual: f64 = 0.0;

    // A declared gravity, velocity or angular velocity releases the body;
    // only a body that declares none of them stays held at its initial
    // position.
    let free_body = config.body_released();
    if !free_body {
        body.velocity = [0.0, 0.0];
    }

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let pre_step_model = flow.thermal_model(capacity.field(), &diffusivity);
        let mut dt = clamp_coupled_dt(
            &flow,
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;
        // A free body must not cross more than a CFL share of a cell in one
        // step, so its region is re-rasterised smoothly rather than jumping.
        let budget = config.cfl.max_courant * cell;
        if free_body {
            dt = moving::body_dt(
                body.velocity,
                body.gravity,
                body.density,
                body.fluid_density,
                budget,
                dt,
            );
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err("the coupled time step with a moving body became invalid".to_owned());
        }

        let added_inertia = body.rotational_added_inertia(config.density, &region, &config.grid);
        let carried_inertia = body.carried_inertia(added_inertia);
        flow.set_body_velocity(if free_body { body.velocity } else { [0.0, 0.0] });
        flow.set_body_angular_velocity(body.angular_velocity);
        flow.set_body_pivot(body.centre);
        let fluid_momentum_before = flow.momentum();
        let body_momentum_before = [body_mass * body.velocity[0], body_mass * body.velocity[1]];
        let fluid_angular_before = flow.angular_momentum();
        let body_angular_before = carried_inertia * body.angular_velocity;
        // The penalized faces carry the displaced fluid with the body. Count
        // that mass so the explicit partitioned update stays stable.
        let added_mass = if free_body {
            4.0 * config.density * region.count() as f64 * config.grid.volume()
        } else {
            0.0
        };
        // Trial on a snapshot for a translating body. Drag is known only
        // after prediction. A rejected step must leave heat and its ledger
        // untouched as well as the momentum state.
        let before = free_body.then(|| flow.clone());
        let (flow_step, body_step, body_pressure_impulse, body_pressure_moment) = loop {
            let step = flow_stepper.advance(
                &mut flow,
                &config.cfl,
                dt,
                thermal.temperature(),
                &region,
                body.centre,
            )?;
            let body_pressure_impulse = if free_body {
                step.body_pressure_impulse.map(|x| -x)
            } else {
                [0.0; 2]
            };
            let body_pressure_moment = if free_body {
                -flow.body_pressure_moment()
            } else {
                0.0
            };
            let mut trial = body;
            let motion = trial
                .advance_with_pressure(
                    step.dt,
                    if free_body {
                        step.impulse.drag
                    } else {
                        [0.0; 2]
                    },
                    body_pressure_impulse,
                    if free_body { step.penalty_torque } else { 0.0 },
                    body_pressure_moment,
                    added_mass,
                    added_inertia,
                    free_body.then_some(&config.grid),
                )
                .map_err(|error| format!("body step failed: {error}"))?;
            if let Some(saved) = &before
                && (motion.displacement > budget || step.courant > config.cfl.max_courant)
            {
                flow.clone_from(saved);
                dt = step.dt * 0.5;
                continue;
            }
            body = trial;
            break (step, motion, body_pressure_impulse, body_pressure_moment);
        };

        let mut model = flow.thermal_model(capacity.field(), &diffusivity);
        if free_body {
            model.velocity =
                moving::relative_velocity(flow.velocity(), &region, thermal.temperature())?;
        }
        let substeps = moving::thermal_steps(flow_step.dt, config.cfl.stable_dt(&model))?;
        for _ in 0..substeps {
            thermal.advance(&model, &capacity, flow_step.dt / f64::from(substeps))?;
        }
        let next_region = body.region(&config.grid);
        if free_body && (!body.within(&config.grid) || next_region.is_empty()) {
            return Err(format!(
                "the body has left the {}x{} domain at ({:.4}, {:.4}) m after {:.4} s; stop \
                 instead of simulating an empty tank",
                config.grid.nx(),
                config.grid.ny(),
                body.centre[0],
                body.centre[1],
                time + flow_step.dt
            ));
        }
        if next_region != region {
            remap.move_2d(
                config,
                &region,
                &next_region,
                thermal.temperature_mut(),
                &mut capacity,
                &mut diffusivity,
            )?;
            region = next_region;
        }

        if free_body {
            // Per-step total momentum audit: body + fluid, against the external
            // impulses and the boundary flux.
            let fluid_momentum_after = flow.momentum();
            let carried_mass = body.carried_mass(added_mass);
            let velocity_before = [
                body_momentum_before[0] / body_mass,
                body_momentum_before[1] / body_mass,
            ];
            let total_before = [
                fluid_momentum_before[0] + carried_mass * velocity_before[0],
                fluid_momentum_before[1] + carried_mass * velocity_before[1],
            ];
            let total_after = [
                fluid_momentum_after[0] + carried_mass * body.velocity[0],
                fluid_momentum_after[1] + carried_mass * body.velocity[1],
            ];
            let impulse = flow_step.impulse;
            let mut expected = [0.0; 2];
            for term in [
                impulse.advective,
                impulse.viscous,
                impulse.pressure,
                impulse.body,
                impulse.buoyancy,
            ] {
                expected[0] += term[0];
                expected[1] += term[1];
            }
            expected[0] += net_weight * body.gravity[0] * flow_step.dt + body_step.wall_impulse[0];
            expected[1] += net_weight * body.gravity[1] * flow_step.dt + body_step.wall_impulse[1];
            let external = traction_force.unwrap_or([0.0, 0.0]);
            expected[0] += external[0] * flow_step.dt;
            expected[1] += external[1] * flow_step.dt;
            expected[0] += body_pressure_impulse[0] + body_step.lagged_impulse[0];
            expected[1] += body_pressure_impulse[1] + body_step.lagged_impulse[1];
            expected[0] += flow_step.inflow[0] - flow_step.outflow[0];
            expected[1] += flow_step.inflow[1] - flow_step.outflow[1];
            let delta = [
                total_after[0] - total_before[0] - expected[0],
                total_after[1] - total_before[1] - expected[1],
            ];
            let scale = total_before[0]
                .hypot(total_before[1])
                .max(total_after[0].hypot(total_after[1]))
                .max(expected[0].hypot(expected[1]))
                // At rest on the floor, gravity and the wall cancel. Keep
                // the scale of those impulses before their cancellation.
                .max(body_step.wall_impulse[0].hypot(body_step.wall_impulse[1]))
                .max(f64::MIN_POSITIVE);
            momentum_residual = momentum_residual.max(delta[0].hypot(delta[1]) / scale);
        }

        // Per-step angular-momentum audit: fluid + body about the pre-step
        // body centre, against the term-by-term angular impulses and boundary
        // flux. The penalty torque cancels for a free body. A fixed support
        // takes the opposite reaction, leaving an external torque on the fluid.
        let fluid_angular_after = flow.angular_momentum();
        let total_angular_before = fluid_angular_before + body_angular_before;
        let total_angular_after = fluid_angular_after + carried_inertia * body.angular_velocity;
        let angular = flow_step.angular_impulse;
        let expected_angular = angular.advective
            + angular.viscous
            + angular.pressure
            + angular.body
            + angular.buoyancy
            + angular.inflow
            - angular.outflow
            + angular.enforcement
            + body_pressure_moment
            + body_step.lagged_angular_impulse
            + if free_body {
                0.0
            } else {
                flow_step.penalty_torque
            };
        let angular_delta = total_angular_after - total_angular_before - expected_angular;
        let angular_scale = total_angular_before
            .abs()
            .max(total_angular_after.abs())
            .max(expected_angular.abs());
        // A quiescent field rounds to a residual comparable to the terms
        // themselves; do not let round-off read as a relative failure.
        if angular_scale > 1.0e-10 {
            angular_momentum_residual =
                angular_momentum_residual.max(angular_delta.abs() / angular_scale);
        }

        time = advance_time(time, flow_step.dt, horizon)?;
        steps += 1;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_slip_speed = max_slip_speed.max(flow_step.slip_speed);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::TwoD {
                    name: "temperature".to_owned(),
                    field: thermal.temperature().clone(),
                },
            )?;
        }
    }

    let mut conservation = thermal.conservation(&capacity)?;
    conservation.mass_initial = config.mass;
    conservation.mass_final = config.mass;
    conservation.mass_drift = 0.0;

    let sphere_mean = mean_temperature(thermal.temperature(), &region);
    let water_mean = mean_temperature(thermal.temperature(), &region.complement());
    let plume = plume_profile(&flow, &region, body.centre, config.sphere_radius);

    Ok(Outcome {
        backend: thermal.backend(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: Some(FlowOutcome {
            max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            max_divergence,
            max_slip_speed,
            body_position: body.centre,
            body_velocity: body.velocity,
            body_force: body.force,
            body_traction: config.body_traction,
            body_traction_force: traction_force,
            body_torque: body.torque,
            body_travel: body.travelled,
            body_angular_velocity: body.angular_velocity,
            body_angle: body.angle,
            remap,
            momentum_residual,
            angular_momentum_residual,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
        }),
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::TwoD {
            name: "temperature".to_owned(),
            field: thermal.temperature().clone(),
        }),
    })
}

/// Total force on the sphere from a declared uniform interface traction:
/// `traction × 4πR²`, in N.
pub fn traction_force_3d(config: &FlowThermal3DConfig) -> Option<[f64; 3]> {
    config.body_traction.map(|traction| {
        let area = 4.0 * std::f64::consts::PI * config.sphere_radius.powi(2);
        [traction[0] * area, traction[1] * area, traction[2] * area]
    })
}

/// The 3D flow configuration shared by the host and device paths.
fn flow_config_3d(config: &FlowThermal3DConfig) -> FlowConfig3D {
    let mut flow_config = FlowConfig3D::new(config.kinematic_viscosity)
        .with_density(config.density)
        .with_brinkman(config.brinkman)
        .with_bounds(FlowBounds3D::no_slip())
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind)
        .with_pressure_tolerance(1.0e-12);
    if let Some(buoyancy) = config.buoyancy {
        flow_config = flow_config.with_buoyancy(buoyancy);
    }
    flow_config
}

/// Rebuilds the piecewise volumetric heat capacity and thermal diffusivity for
/// the moving 3D body, so the material rasterisation follows it.
pub fn phase_fields_3d(
    config: &FlowThermal3DConfig,
    region: &Region3D,
) -> (HeatCapacity3D, Scalar3D) {
    let grid = &config.grid;
    let fluid = region.complement();
    let mut capacity = HeatCapacity3D::zeroed(grid);
    capacity.assign(region, &config.solid_material);
    capacity.assign(&fluid, &config.fluid_material);
    let mut conductivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in fluid.cells() {
        conductivity.set_value(i, j, k, config.fluid_material.conductivity());
    }
    for (i, j, k) in region.cells() {
        conductivity.set_value(i, j, k, config.solid_material.conductivity());
    }
    let mut diffusivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let heat_capacity = capacity.at(i as isize, j as isize, k as isize);
        let value = conductivity.value(i as isize, j as isize, k as isize) / heat_capacity;
        diffusivity.set_value(i, j, k, value);
    }
    (capacity, diffusivity)
}

/// Turns a 3D conservation report into the shared report type.
pub fn conservation_3d(
    config: &FlowThermal3DConfig,
    report: physis_discir::ConservationReport3D,
) -> ConservationReport {
    ConservationReport {
        mass_initial: config.mass,
        mass_final: config.mass,
        mass_in: 0.0,
        mass_out: 0.0,
        mass_drift: 0.0,
        energy_initial: report.energy_initial,
        energy_final: report.energy_final,
        energy_in: report.energy_in,
        energy_out: report.energy_out,
        energy_drift: report.energy_drift,
    }
}

/// Runs the coupled 3D thermal–flow configuration, dispatching to the learned
/// periodic operator when a `surrogate` clause is inside its regime and
/// falling back to the FVM reference otherwise.
fn execute_flow3d(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if config.sphere.is_empty() {
        return Err(format!(
            "the body covers no cell of the {}x{}x{} grid",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.nz()
        ));
    }
    #[cfg(feature = "surrogate")]
    if let Some(clause) = &config.surrogate {
        return match plan_surrogate_flow3d(config, clause, step_cap) {
            Ok(plan) => match run_surrogate_flow3d(config, &plan, sink) {
                Ok(outcome) => Ok(outcome),
                Err(SurrogateFailure::Rejected(reason)) => {
                    execute_flow3d_fallback(config, step_cap, clause, reason, sink)
                }
                Err(SurrogateFailure::Export(error)) => Err(error),
            },
            Err(reason) => execute_flow3d_fallback(config, step_cap, clause, reason, sink),
        };
    }
    #[cfg(not(feature = "surrogate"))]
    if let Some(clause) = &config.surrogate {
        return execute_flow3d_fallback(config, step_cap, clause, SURROGATE_DISABLED.into(), sink);
    }
    execute_flow3d_fvm(config, step_cap, sink)
}

/// Runs the coupled 3D thermal–flow configuration on the CPU by at most
/// `step_cap` steps.
///
/// A body that declares `gravity`, `vel` or `omega` is released through
/// [`Flow3DBody`], which integrates its translation and rotation and
/// re-rasterises the body mask; a body that declares none of them is held at
/// its initial position.
fn execute_flow3d_fvm(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if config.sphere.is_empty() {
        return Err(format!(
            "the body covers no cell of the {}x{}x{} grid",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.nz()
        ));
    }
    if config.body_released() {
        execute_flow3d_free(config, step_cap, sink)
    } else {
        execute_flow3d_held(config, step_cap, sink)
    }
}

/// Runs a held 3D coupled thermal–flow run (the body declares no gravity,
/// velocity or angular velocity).
fn execute_flow3d_held(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut flow = IncompressibleFlow3D::new(config.grid.clone(), flow_config_3d(config))
        .map_err(|error| format!("the flow solver could not be built: {error}"))?;
    if let Some(VelocityProfile3D::TaylorGreen { amplitude }) = config.velocity_profile {
        let vortex = TaylorGreen3D::new(amplitude);
        flow.set_velocity_fn(|x, y, z| vortex.velocity_at(x, y, z));
    } else if config.velocity != [0.0, 0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _, _| velocity);
    }

    let sphere = &config.sphere;
    let traction_force = traction_force_3d(config);
    let mut temperature = config.temperature.clone();
    let capacity = config.capacity.clone();
    let diffusivity = config.diffusivity.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);

    let max_acceleration = moving::buoyancy_limit_3d(config);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_slip_speed: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let pre_step_model = flow.thermal_model(capacity.field(), &diffusivity);
        let dt = clamp_coupled_dt3d(
            &flow,
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;

        let flow_step = flow
            .step(&config.cfl, dt, Some(&temperature), Some(sphere))
            .map_err(|error| format!("flow step failed: {error}"))?;

        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let substeps = moving::thermal_steps(flow_step.dt, config.cfl.stable_dt(&model))?;
        let thermal_dt = flow_step.dt / f64::from(substeps);
        for _ in 0..substeps {
            let energy_step = temperature
                .advance(&model, thermal_dt)
                .map_err(|error| format!("energy step failed: {error}"))?;
            ledger.account_flux(&energy_step.fluxes, thermal_dt);
            temperature = energy_step.state;
        }

        time = advance_time(time, flow_step.dt, horizon)?;
        steps += 1;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_slip_speed = max_slip_speed.max(flow_step.slip_speed);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let sphere_mean = mean_temperature3d(&temperature, sphere);
    let water_mean = mean_temperature3d(&temperature, &sphere.complement());
    let plume = plume_profile3d(&flow, sphere, config.sphere_centre, config.sphere_radius);

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation: conservation_3d(config, report),
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: Some(FlowOutcome3D {
            max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            max_divergence,
            max_slip_speed,
            body_position: config.sphere_centre,
            body_velocity: [0.0; 3],
            body_angular_velocity: [0.0; 3],
            body_force: [0.0; 3],
            body_traction: config.body_traction,
            body_traction_force: traction_force,
            body_torque: [0.0; 3],
            body_travel: 0.0,
            body_held: true,
            remap: Remap::new(sphere.count(), config.grid.cell_count()),
            momentum_residual: 0.0,
            angular_momentum_residual: 0.0,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
        }),
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: temperature,
        }),
    })
}

/// Runs a 3D coupled thermal–flow run with a released body.
fn execute_flow3d_free(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let body = RigidBody3D::new(
        config.sphere_centre,
        config.body_velocity,
        config.sphere_radius,
        config.sphere_density,
        config.density,
        config.body_gravity,
    )
    .map_err(|error| format!("the body could not be built: {error}"))?;
    let mut body = body;
    body.angular_velocity = config.body_angular_velocity;
    // A declared uniform surface traction integrates over the sphere to
    // `traction × 4πR²`; the uniform moment about the centre is zero.
    let traction_force = traction_force_3d(config);
    if let Some(force) = traction_force {
        body.external_force = force;
    }
    let mut coupled = Flow3DBody::new(config.grid.clone(), flow_config_3d(config), body)
        .map_err(|error| format!("the coupled 3D flow could not be built: {error}"))?;
    if let Some(VelocityProfile3D::TaylorGreen { amplitude }) = config.velocity_profile {
        let vortex = TaylorGreen3D::new(amplitude);
        coupled
            .flow_mut()
            .set_velocity_fn(|x, y, z| vortex.velocity_at(x, y, z));
    } else if config.velocity != [0.0, 0.0, 0.0] {
        let velocity = config.velocity;
        coupled.flow_mut().set_velocity_fn(|_, _, _| velocity);
    }
    coupled.impose_body_velocity();

    let mut region = coupled.region().clone();
    let mut temperature = config.temperature.clone();
    let mut capacity = config.capacity.clone();
    let mut diffusivity = config.diffusivity.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);
    let mut remap = Remap::new(region.count(), config.grid.cell_count());

    let max_acceleration = moving::buoyancy_limit_3d(config);

    let cell = config.grid.dx().min(config.grid.dy()).min(config.grid.dz());
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_slip_speed: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;
    let mut momentum_residual: f64 = 0.0;
    let mut angular_momentum_residual: f64 = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let pre_step_model = coupled.flow().thermal_model(capacity.field(), &diffusivity);
        let dt = clamp_coupled_dt3d(
            coupled.flow(),
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;
        let step = moving::advance_body_3d(&mut coupled, &config.cfl, &temperature, cell, dt)?;
        let flow_step = step.flow;
        momentum_residual = momentum_residual.max(step.momentum_residual_relative());
        angular_momentum_residual = angular_momentum_residual.max(step.angular_residual_relative());

        let model = moving::thermal_model_3d(
            coupled.flow(),
            &region,
            &temperature,
            &capacity,
            &diffusivity,
        )?;
        let substeps = moving::thermal_steps(flow_step.dt, config.cfl.stable_dt(&model))?;
        let thermal_dt = flow_step.dt / f64::from(substeps);
        for _ in 0..substeps {
            let energy_step = temperature
                .advance(&model, thermal_dt)
                .map_err(|error| format!("energy step failed: {error}"))?;
            ledger.account_flux(&energy_step.fluxes, thermal_dt);
            temperature = energy_step.state;
        }

        let next_region = coupled.region();
        if *next_region != region {
            remap.move_3d(
                config,
                &region,
                next_region,
                &mut temperature,
                &mut capacity,
                &mut diffusivity,
            )?;
            region.clone_from(next_region);
        }

        time = advance_time(time, flow_step.dt, horizon)?;
        steps += 1;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_slip_speed = max_slip_speed.max(flow_step.slip_speed);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let sphere_mean = mean_temperature3d(&temperature, &region);
    let water_mean = mean_temperature3d(&temperature, &region.complement());
    let body = *coupled.body();
    let plume = plume_profile3d(coupled.flow(), &region, body.centre, config.sphere_radius);

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation: conservation_3d(config, report),
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: Some(FlowOutcome3D {
            max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            max_divergence,
            max_slip_speed,
            body_position: body.centre,
            body_velocity: body.velocity,
            body_angular_velocity: body.angular_velocity,
            body_force: body.force,
            body_traction: config.body_traction,
            body_traction_force: traction_force,
            body_torque: body.torque,
            body_travel: body.travelled,
            body_held: false,
            remap,
            momentum_residual,
            angular_momentum_residual,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
        }),
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: temperature,
        }),
    })
}

/// Vertical velocity in the column of fluid above the body.
#[derive(Clone, Copy, Debug)]
pub struct Plume {
    /// Mean cell-centred upward velocity over the whole column, m/s.
    pub mean: f64,
    /// Number of cells in the column.
    pub cells: usize,
    /// Fastest cell-centred upward velocity in the column, m/s.
    pub peak: f64,
    /// Distance of the peak from the body's axis, in m.
    pub peak_offset: f64,
    /// Mean upward velocity over the column's outer band at the peak's row.
    pub edge: f64,
}

/// Measures the column of fluid above the body: `|x - x_c| < 2R` and
/// `1R < y - y_c < 4R`, as in the flow plume test.
///
/// The column is deliberately wide — two radii each side of the axis — so its
/// mean carries both the rising core and the return flow that closes the
/// circulation. The mean therefore understates a plume that is narrower than
/// the column, and can even change sign, so the plume is also characterised
/// where it actually is: the fastest upward sample (with how far it sits off
/// the axis) and the outer band of that same row, which incompressibility
/// forces downward.
fn plume_profile(
    flow: &IncompressibleFlow,
    sphere: &Region,
    centre: [f64; 2],
    radius: f64,
) -> Plume {
    let grid = flow.grid();
    let mut sum = KahanSum::new();
    let mut cells = 0usize;
    let mut peak = f64::NEG_INFINITY;
    let mut peak_offset = f64::NAN;
    let mut peak_row = 0usize;
    let mut samples: Vec<(usize, f64, f64)> = Vec::new();
    for (i, j) in sphere.complement().cells() {
        let [x, y] = grid.cell_center(i, j);
        let offset = (x - centre[0]).abs();
        if offset >= 2.0 * radius || y <= centre[1] + radius || y >= centre[1] + 4.0 * radius {
            continue;
        }
        let upward = 0.5
            * (flow.velocity().y_at(i as isize, j as isize)
                + flow.velocity().y_at(i as isize, j as isize + 1));
        sum.add(upward);
        cells += 1;
        samples.push((j, offset, upward));
        if upward > peak {
            peak = upward;
            peak_offset = offset;
            peak_row = j;
        }
    }
    // Incompressibility forces the return flow down where the core rises, so
    // the outer band of the peak's own row must carry a downward mean.
    let mut edge = KahanSum::new();
    let mut edge_cells = 0usize;
    for (j, offset, upward) in &samples {
        if *j == peak_row && *offset >= 1.5 * radius {
            edge.add(*upward);
            edge_cells += 1;
        }
    }
    Plume {
        mean: if cells == 0 {
            f64::NAN
        } else {
            sum.value() / cells as f64
        },
        cells,
        peak,
        peak_offset,
        edge: if edge_cells == 0 {
            f64::NAN
        } else {
            edge.value() / edge_cells as f64
        },
    }
}

/// Measures the 3D column of fluid above the body:
/// `|x - x_c| < 2R`, `|z - z_c| < 2R` and `1R < y - y_c < 4R`, mirroring the
/// 2D plume column and its return-flow edge band.
pub fn plume_profile3d(
    flow: &IncompressibleFlow3D,
    sphere: &Region3D,
    centre: [f64; 3],
    radius: f64,
) -> Plume {
    let grid = flow.grid();
    let mut sum = KahanSum::new();
    let mut cells = 0usize;
    let mut peak = f64::NEG_INFINITY;
    let mut peak_offset = f64::NAN;
    let mut peak_row = 0usize;
    let mut samples: Vec<(usize, f64, f64)> = Vec::new();
    for (i, j, k) in sphere.complement().cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let planar = (x - centre[0]).hypot(z - centre[2]);
        if planar >= 2.0 * radius || y <= centre[1] + radius || y >= centre[1] + 4.0 * radius {
            continue;
        }
        let upward = 0.5
            * (flow.velocity().y_at(i as isize, j as isize, k as isize)
                + flow.velocity().y_at(i as isize, j as isize + 1, k as isize));
        sum.add(upward);
        cells += 1;
        samples.push((j, planar, upward));
        if upward > peak {
            peak = upward;
            peak_offset = planar;
            peak_row = j;
        }
    }
    // Incompressibility forces the return flow down around the rising core, so
    // the outer band of the peak's own row must carry a downward mean.
    let mut edge = KahanSum::new();
    let mut edge_cells = 0usize;
    for (j, offset, upward) in &samples {
        if *j == peak_row && *offset >= 1.5 * radius {
            edge.add(*upward);
            edge_cells += 1;
        }
    }
    Plume {
        mean: if cells == 0 {
            f64::NAN
        } else {
            sum.value() / cells as f64
        },
        cells,
        peak,
        peak_offset,
        edge: if edge_cells == 0 {
            f64::NAN
        } else {
            edge.value() / edge_cells as f64
        },
    }
}

#[cfg(feature = "surrogate")]
fn execute_thermal(
    config: &ThermalConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if let Some(clause) = &config.surrogate {
        return match plan_surrogate_thermal(config, clause, step_cap) {
            Ok(plan) => match run_surrogate_thermal(config, &plan, sink) {
                Ok((outcome, _)) => Ok(outcome),
                Err(SurrogateFailure::Rejected(reason)) => {
                    execute_thermal_fallback(config, step_cap, clause, reason, sink)
                }
                Err(SurrogateFailure::Export(error)) => Err(error),
            },
            Err(reason) => execute_thermal_fallback(config, step_cap, clause, reason, sink),
        };
    }
    execute_thermal_fvm(config, step_cap, sink)
}

#[cfg(not(feature = "surrogate"))]
fn execute_thermal(
    config: &ThermalConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if let Some(clause) = &config.surrogate {
        return execute_thermal_fallback(config, step_cap, clause, SURROGATE_DISABLED.into(), sink);
    }
    execute_thermal_fvm(config, step_cap, sink)
}

#[cfg(not(feature = "surrogate"))]
const SURROGATE_DISABLED: &str =
    "this build has the surrogate feature disabled, falling back to the FVM reference";

/// Runs the reference FVM when the learned operator cannot cover the problem.
fn execute_thermal_fallback(
    config: &ThermalConfig,
    step_cap: Option<u32>,
    clause: &SurrogateClause,
    reason: String,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut outcome = execute_thermal_fvm(config, step_cap, sink)?;
    outcome.surrogate = Some(SurrogateOutcome {
        target: clause.target.clone(),
        ran: false,
        #[cfg(feature = "surrogate")]
        regime: None,
        agreement: None,
        fallback: Some(reason),
        audit: None,
    });
    Ok(outcome)
}

/// Resolves a configuration's `surrogate` clause against the shipped operator's
/// accepted regime, so the caller can avoid dispatching a surrogate solve to
/// the GPU backend.
#[cfg(feature = "surrogate")]
pub fn resolve_surrogate(config: &Config, step_cap: Option<u32>) -> SurrogateResolution {
    match config {
        Config::Thermal(thermal) => match &thermal.surrogate {
            Some(clause) => match plan_surrogate_thermal(thermal, clause, step_cap) {
                Ok(_) => SurrogateResolution::Run,
                Err(reason) => SurrogateResolution::Fallback(reason),
            },
            None => SurrogateResolution::NotRequested,
        },
        Config::Thermal3D(thermal) => match &thermal.surrogate {
            Some(clause) => match plan_surrogate_thermal3d(thermal, clause, step_cap) {
                Ok(_) => SurrogateResolution::Run,
                Err(reason) => SurrogateResolution::Fallback(reason),
            },
            None => SurrogateResolution::NotRequested,
        },
        Config::Flow3D(flow) => match &flow.surrogate {
            Some(clause) => match plan_surrogate_flow3d(flow, clause, step_cap) {
                Ok(_) => SurrogateResolution::Run,
                Err(reason) => SurrogateResolution::Fallback(reason),
            },
            None => SurrogateResolution::NotRequested,
        },
        _ => SurrogateResolution::NotRequested,
    }
}

/// Checks whether a 2D conduction problem lies inside the learned regime.
#[cfg(feature = "surrogate")]
fn plan_surrogate_thermal(
    config: &ThermalConfig,
    clause: &SurrogateClause,
    step_cap: Option<u32>,
) -> Result<SurrogatePlan, String> {
    let label = format!("surrogate `{}`", clause.target);
    let initial = SurrogateField::from_scalar2d(&config.temperature);
    let velocity = config.velocity;
    let regime = if velocity == [0.0, 0.0] {
        let basis = SpectralBasis::new(LATTICE, LATTICE, K_BAND)
            .map_err(|error| format!("{label}: the learned basis could not be built: {error}"))?;
        let regime = Regime::standard(LATTICE, LATTICE, K_BAND);
        if let Err(error) = regime.check(&initial, &basis) {
            return Err(format!(
                "{label}: {error}; falling back to the FVM reference"
            ));
        }
        SurrogateRegime::Diffusion
    } else {
        let regime = Regime::advection(LATTICE, LATTICE, K_BAND, MAX_SPEED);
        if let Err(error) = regime.check_velocity(velocity) {
            return Err(format!(
                "{label}: {error}; falling back to the FVM reference"
            ));
        }
        let basis = FourierBasis::new(LATTICE, LATTICE, K_BAND)
            .map_err(|error| format!("{label}: the learned basis could not be built: {error}"))?;
        if let Err(error) = regime.check(&initial, &basis) {
            return Err(format!(
                "{label}: {error}; falling back to the FVM reference"
            ));
        }
        SurrogateRegime::Advection
    };
    let trained_dx = 1.0 / LATTICE as f64;
    let dx = config.grid.dx();
    let dy = config.grid.dy();
    if (dx - trained_dx).abs() > 1e-12 || (dy - trained_dx).abs() > 1e-12 {
        return Err(format!(
            "{label}: the learned operator was trained on a unit-square 32x32 lattice \
             (dx = {trained_dx} m), but this grid has dx = {dx} m, dy = {dy} m; falling back \
             to the FVM reference"
        ));
    }
    let mut diffusivity_min = f64::INFINITY;
    let mut diffusivity_max = f64::NEG_INFINITY;
    let mut capacity_min = f64::INFINITY;
    let mut capacity_max = f64::NEG_INFINITY;
    for (i, j) in config.grid.iter_cells() {
        let diffusivity = config.diffusivity.value(i as isize, j as isize);
        diffusivity_min = diffusivity_min.min(diffusivity);
        diffusivity_max = diffusivity_max.max(diffusivity);
        let capacity = config.capacity.at(i as isize, j as isize);
        capacity_min = capacity_min.min(capacity);
        capacity_max = capacity_max.max(capacity);
    }
    let tolerance = 1e-12 * ALPHA.max(1.0);
    if (diffusivity_max - diffusivity_min).abs() > tolerance {
        return Err(format!(
            "{label}: the learned operator was trained for a uniform diffusivity of {ALPHA} \
             m²/s, but this solve is piecewise in [{diffusivity_min}, {diffusivity_max}] m²/s; \
             falling back to the FVM reference"
        ));
    }
    if (diffusivity_min - ALPHA).abs() > tolerance {
        return Err(format!(
            "{label}: the learned operator was trained at diffusivity {ALPHA} m²/s, but this \
             solve has {diffusivity_min} m²/s; falling back to the FVM reference"
        ));
    }
    if (capacity_max - capacity_min).abs() > 1e-12 * capacity_max.max(1.0) {
        return Err(format!(
            "{label}: the learned operator assumes a uniform volumetric heat capacity, but this \
             solve is piecewise in [{capacity_min}, {capacity_max}] J/(m³·K); falling back to \
             the FVM reference"
        ));
    }
    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_bounds(Bounds::neumann());
    let trained_dt = match regime {
        SurrogateRegime::Diffusion => STABILITY_FRACTION * trained_dx * trained_dx / ALPHA,
        SurrogateRegime::Advection
        | SurrogateRegime::Periodic3D
        | SurrogateRegime::TaylorGreen3D => ADVECTION_DT_FRACTION * trained_dx * trained_dx / ALPHA,
    };
    let stable_dt = config.cfl.stable_dt(&model).ok_or_else(|| {
        format!("{label}: the solve has no finite CFL step; falling back to the FVM reference")
    })?;
    if (stable_dt - trained_dt).abs() > 1e-9 * trained_dt {
        let suggestion = match regime {
            SurrogateRegime::Diffusion => "set `max_courant: 0.8` for the trained step".to_owned(),
            SurrogateRegime::Advection
            | SurrogateRegime::Periodic3D
            | SurrogateRegime::TaylorGreen3D => {
                let rate = config.cfl.local_cfl(&model, 1.0).max_abs();
                format!(
                    "set `max_courant: {}` for the trained step",
                    trained_dt * rate
                )
            }
        };
        return Err(format!(
            "{label}: the learned operator's coarse step is {trained_dt} s, but the solve's CFL \
             step is {stable_dt} s ({suggestion}); falling back to the FVM reference"
        ));
    }
    // The operator was trained for a fixed dt. Rounding a partial step up
    // and then clamping the reported time would mislabel the final field.
    let steps = plan_surrogate_steps(&label, config.duration, trained_dt, step_cap)?;
    Ok(SurrogatePlan {
        steps,
        error_bound: clause.error_bound,
        target: clause.target.clone(),
        regime,
        velocity,
        dt: trained_dt,
        initial,
    })
}

#[cfg(feature = "surrogate")]
fn plan_surrogate_steps(
    label: &str,
    duration: f64,
    trained_dt: f64,
    step_cap: Option<u32>,
) -> Result<usize, String> {
    let raw = duration / trained_dt;
    let count = step_cap.map_or(raw, |cap| raw.min(f64::from(cap)));
    let rounded = count.round();
    if !count.is_finite()
        || count >= usize::MAX as f64
        || (rounded == 0.0 && step_cap != Some(0))
        || (count - rounded).abs() > 8.0 * f64::EPSILON * count
    {
        return Err(format!(
            "{label}: the requested duration requires a partial or unsupported number of trained steps of {trained_dt} s, falling back to the FVM reference"
        ));
    }
    Ok(rounded as usize)
}

#[cfg(feature = "surrogate")]
#[derive(Debug)]
enum SurrogateFailure {
    Rejected(String),
    Export(String),
}

/// Advances a 2D thermal problem with the learned operator for the selected
/// regime and audits every step, returning the outcome and the final state.
#[cfg(feature = "surrogate")]
fn run_surrogate_thermal(
    config: &ThermalConfig,
    plan: &SurrogatePlan,
    sink: &mut dyn FrameSink,
) -> Result<(Outcome, SurrogateField), SurrogateFailure> {
    match plan.regime {
        SurrogateRegime::Diffusion => {
            let setup = standard_setup(&TrainConfig::default()).map_err(|error| {
                SurrogateFailure::Rejected(format!(
                    "surrogate `{}`: training failed: {error}",
                    plan.target
                ))
            })?;
            run_surrogate_operator(config, plan, setup.operator, &setup.solver, sink)
        }
        SurrogateRegime::Advection => {
            let setup = advection_setup(plan.velocity, &AdvectionTrainConfig::default()).map_err(
                |error| {
                    SurrogateFailure::Rejected(format!(
                        "surrogate `{}`: training failed: {error}",
                        plan.target
                    ))
                },
            )?;
            run_surrogate_operator(config, plan, setup.operator, &setup.solver, sink)
        }
        SurrogateRegime::Periodic3D | SurrogateRegime::TaylorGreen3D => {
            Err(SurrogateFailure::Rejected(format!(
                "surrogate `{}`: the 3D periodic regime cannot cover a 2D thermal solve",
                plan.target
            )))
        }
    }
}

/// Runs one trained operator, whichever regime it belongs to, and compares the
/// trajectory with the FVM reference of that same regime.
#[cfg(feature = "surrogate")]
fn run_surrogate_operator<S>(
    config: &ThermalConfig,
    plan: &SurrogatePlan,
    operator: S,
    reference_solver: &SurrogateSolver,
    sink: &mut dyn FrameSink,
) -> Result<(Outcome, SurrogateField), SurrogateFailure>
where
    S: Surrogate + Clone,
    S::Error: fmt::Display,
{
    let steps = plan.steps;
    let mut reference = plan.initial.clone();
    let mut runtime = SurrogateRuntime::new(operator);
    // Validate before publishing any frames. A rejected trajectory can then
    // fall back to the FVM without mixing two runs in the same time series.
    let mut export = None;
    let mut current = plan.initial.clone();
    let initial_max = current.max_abs().max(f64::MIN_POSITIVE);
    let field_range = current.range();
    let mut max_abs_ratio = 0.0_f64;
    let mut max_drift = 0.0_f64;
    let mut max_shift = 0.0_f64;
    let mut max_residual = 0.0_f64;
    let mut zero_drift_steps = 0usize;
    for index in 0..steps {
        if export.is_none() && sink.due(index + 1) {
            export = Some((index, current.clone(), runtime.clone()));
        }
        let (next, audit) = runtime.step(index, &current).map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}` rejected a state at step {index}: {error}, falling back to the FVM reference",
                plan.target
            ))
        })?;
        reference = reference_solver.step(&reference);
        if let Some(bound) = plan.error_bound {
            let error = next.relative_error(&reference);
            if !error.is_finite() || error > bound {
                return Err(SurrogateFailure::Rejected(format!(
                    "surrogate `{}` exceeded error_bound {bound:e} at step {} (relative L2 error {error:e}), falling back to the FVM reference",
                    plan.target,
                    index + 1
                )));
            }
        }
        max_abs_ratio = max_abs_ratio.max(audit.max_abs / initial_max);
        max_drift = max_drift.max(audit.correction.drift.abs());
        max_shift = max_shift.max(audit.correction.shift_percent_of_range);
        max_residual = max_residual.max(audit.correction.field_residual.abs());
        if audit.correction.drift.to_bits() == 0.0_f64.to_bits() {
            zero_drift_steps += 1;
        }
        current = next;
    }
    // Replay only the exported suffix, using bounded memory even on long runs.
    if let Some((first, mut field, mut replay)) = export {
        for index in first..steps {
            field = replay
                .step(index, &field)
                .map_err(|error| SurrogateFailure::Export(error.to_string()))?
                .0;
            let step = index + 1;
            if sink.due(step) {
                sink.record(
                    step,
                    (step as f64 * plan.dt).min(config.duration),
                    &FinalField::TwoD {
                        name: "temperature".to_owned(),
                        field: field.to_scalar2d(&config.grid),
                    },
                )
                .map_err(SurrogateFailure::Export)?;
            }
        }
    }

    let final_scalar = current.to_scalar2d(&config.grid);
    let agreement = current.relative_error(&reference);
    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&config.temperature, &config.capacity);
    let mut conservation = ledger.finish(None, Some((&final_scalar, &config.capacity)));
    conservation.mass_initial = config.mass;
    conservation.mass_final = config.mass;
    conservation.mass_drift = 0.0;
    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_bounds(Bounds::neumann());
    let max_courant = config.cfl.local_cfl(&model, plan.dt).max_abs();
    let sphere_mean = mean_temperature(&final_scalar, &config.sphere);
    let water_mean = mean_temperature(&final_scalar, &config.sphere.complement());
    let simulated_seconds = (steps as f64 * plan.dt).min(config.duration);

    let outcome = Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: Some(SurrogateOutcome {
            target: plan.target.clone(),
            ran: true,
            regime: Some(plan.regime),
            agreement: Some(agreement),
            fallback: None,
            audit: Some(SurrogateAudit {
                steps,
                step_seconds: plan.dt,
                max_drift,
                zero_drift_steps,
                max_shift_percent_of_range: max_shift,
                field_range,
                max_field_residual: max_residual,
                max_abs_ratio,
            }),
        }),
        field: Some(FinalField::TwoD {
            name: "temperature".to_owned(),
            field: final_scalar,
        }),
    };
    Ok((outcome, current))
}

/// Checks the parts of a 3D solve shared by the conduction and coupled
/// surrogate regimes: the trained unit-cube 16x16x16 lattice, a smooth field
/// inside the amplitude band, uniform diffusivity `ALPHA_3D` and uniform
/// capacity. Returns the initial learned state and the trained coarse step.
#[cfg(feature = "surrogate")]
fn plan_surrogate_fields3d(
    grid: &Grid3D,
    temperature: &Scalar3D,
    diffusivity: &Scalar3D,
    capacity: &HeatCapacity3D,
    clause: &SurrogateClause,
) -> Result<(SurrogateField3D, f64), String> {
    let label = format!("surrogate `{}`", clause.target);
    let initial = SurrogateField3D::from_scalar3d(temperature);
    let basis = FourierBasis3D::new(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D)
        .map_err(|error| format!("{label}: the learned 3D basis could not be built: {error}"))?;
    let regime = Regime3D::periodic(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D, MAX_SPEED_3D);
    if let Err(error) = regime.check(&initial, &basis) {
        return Err(format!(
            "{label}: {error}; falling back to the FVM reference"
        ));
    }
    let trained_dx = 1.0 / LATTICE_3D as f64;
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    if (dx - trained_dx).abs() > 1e-12
        || (dy - trained_dx).abs() > 1e-12
        || (dz - trained_dx).abs() > 1e-12
    {
        return Err(format!(
            "{label}: the learned 3D operator was trained on a unit-cube 16x16x16 lattice \
             (dx = {trained_dx} m), but this grid has dx = {dx} m, dy = {dy} m, dz = {dz} m; \
             falling back to the FVM reference"
        ));
    }
    let mut diffusivity_min = f64::INFINITY;
    let mut diffusivity_max = f64::NEG_INFINITY;
    let mut capacity_min = f64::INFINITY;
    let mut capacity_max = f64::NEG_INFINITY;
    for (i, j, k) in grid.iter_cells() {
        let diffusivity = diffusivity.value(i as isize, j as isize, k as isize);
        diffusivity_min = diffusivity_min.min(diffusivity);
        diffusivity_max = diffusivity_max.max(diffusivity);
        let capacity = capacity.at(i as isize, j as isize, k as isize);
        capacity_min = capacity_min.min(capacity);
        capacity_max = capacity_max.max(capacity);
    }
    let tolerance = 1e-12 * ALPHA_3D.max(1.0);
    if (diffusivity_max - diffusivity_min).abs() > tolerance {
        return Err(format!(
            "{label}: the learned 3D operator was trained for a uniform diffusivity of \
             {ALPHA_3D} m²/s, but this solve is piecewise in [{diffusivity_min}, \
             {diffusivity_max}] m²/s; falling back to the FVM reference"
        ));
    }
    if (diffusivity_min - ALPHA_3D).abs() > tolerance {
        return Err(format!(
            "{label}: the learned 3D operator was trained at diffusivity {ALPHA_3D} m²/s, but \
             this solve has {diffusivity_min} m²/s; falling back to the FVM reference"
        ));
    }
    if (capacity_max - capacity_min).abs() > 1e-12 * capacity_max.max(1.0) {
        return Err(format!(
            "{label}: the learned 3D operator assumes a uniform volumetric heat capacity, but \
             this solve is piecewise in [{capacity_min}, {capacity_max}] J/(m³·K); falling back \
             to the FVM reference"
        ));
    }
    let trained_dt = ADVECTION_DT_FRACTION * trained_dx * trained_dx / ALPHA_3D;
    Ok((initial, trained_dt))
}

/// Checks whether a 3D conduction problem lies inside the 3D periodic regime.
///
/// The 3D conduction path does not advect, so the regime is checked at zero
/// velocity. The grid must be the trained 16x16x16 unit cube, diffusivity and
/// capacity uniform, the initial field smooth inside the amplitude band, and
/// the solve's CFL step must equal the trained coarse step.
#[cfg(feature = "surrogate")]
fn plan_surrogate_thermal3d(
    config: &Thermal3DConfig,
    clause: &SurrogateClause,
    step_cap: Option<u32>,
) -> Result<SurrogatePlan3D, String> {
    let label = format!("surrogate `{}`", clause.target);
    let (initial, trained_dt) = plan_surrogate_fields3d(
        &config.grid,
        &config.temperature,
        &config.diffusivity,
        &config.capacity,
        clause,
    )?;
    let mut velocity = FaceVector3D::zero(&config.grid);
    velocity.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_bounds(Bounds3D::periodic());
    let stable_dt = config.cfl.stable_dt(&model).ok_or_else(|| {
        format!("{label}: the solve has no finite CFL step; falling back to the FVM reference")
    })?;
    if (stable_dt - trained_dt).abs() > 1e-9 * trained_dt {
        let rate = config.cfl.local_cfl(&model, 1.0).max_abs();
        return Err(format!(
            "{label}: the learned 3D operator's coarse step is {trained_dt} s, but the solve's \
             CFL step is {stable_dt} s (set `max_courant: {}` for the trained step); falling \
             back to the FVM reference",
            trained_dt * rate
        ));
    }
    let steps = plan_surrogate_steps(&label, config.duration, trained_dt, step_cap)?;
    Ok(SurrogatePlan3D {
        target: clause.target.clone(),
        velocity: [0.0; 3],
        taylor_green: None,
        dt: trained_dt,
        steps,
        error_bound: clause.error_bound,
        initial,
    })
}

/// Checks whether a 3D coupled thermal–flow problem lies inside the 3D
/// periodic regime.
///
/// The shipped 3D operator is a uniform-velocity periodic Fourier multiplier,
/// while the coupled path projects its velocity on the tank walls and advances
/// the energy equation with that projected field. Only the held-body,
/// zero-velocity, non-buoyant slice keeps the projected velocity uniform and
/// zero, so that is the coupled slice the surrogate covers. The material must
/// be uniform at the trained diffusivity and capacity, and the coupled CFL step
/// must equal the trained coarse step.
#[cfg(feature = "surrogate")]
fn plan_surrogate_flow3d(
    config: &FlowThermal3DConfig,
    clause: &SurrogateClause,
    step_cap: Option<u32>,
) -> Result<SurrogatePlan3D, String> {
    let label = format!("surrogate `{}`", clause.target);
    let (initial, trained_dt) = plan_surrogate_fields3d(
        &config.grid,
        &config.temperature,
        &config.diffusivity,
        &config.capacity,
        clause,
    )?;
    if config.body_released() {
        return Err(format!(
            "{label}: the 3D coupled surrogate assumes a held body; a released body \
             re-rasterises the material fields as it moves; falling back to the FVM reference"
        ));
    }
    if config.buoyancy.is_some() {
        return Err(format!(
            "{label}: a buoyancy law drives a time-varying non-uniform velocity field, which \
             the shipped 3D operators do not cover; falling back to the FVM reference"
        ));
    }
    let taylor_green = match config.velocity_profile {
        Some(VelocityProfile3D::TaylorGreen { amplitude }) => {
            if amplitude > MAX_TAYLOR_GREEN_AMPLITUDE_3D {
                return Err(format!(
                    "{label}: the learned 3D Taylor–Green operator was trained for amplitudes up \
                     to {MAX_TAYLOR_GREEN_AMPLITUDE_3D} m/s, but this solve declares {amplitude} \
                     m/s; falling back to the FVM reference"
                ));
            }
            Some(amplitude)
        }
        None => {
            if config.velocity != [0.0, 0.0, 0.0] {
                return Err(format!(
                    "{label}: the shipped 3D operators cover a uniform zero velocity or the \
                     Taylor–Green profile, but the coupled projection on the tank walls makes \
                     the declared velocity {:?} m/s non-uniform; falling back to the FVM \
                     reference",
                    config.velocity
                ));
            }
            None
        }
    };
    let mut velocity = match taylor_green {
        Some(amplitude) => TaylorGreen3D::new(amplitude).face_velocity(&config.grid),
        None => FaceVector3D::zero(&config.grid),
    };
    velocity.set_bounds(Bounds3D::periodic());
    let thermal_model =
        AdvectionDiffusion3D::from_fields(velocity.clone(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_bounds(Bounds3D::periodic());
    let flow_model = AdvectionDiffusion3D::from_fields(
        velocity,
        Scalar3D::constant(
            config.grid.clone(),
            physis_discir::Location3D::Cell,
            config.kinematic_viscosity,
        ),
    )
    .with_bounds(Bounds3D::periodic());
    let thermal_rate = config.cfl.local_cfl(&thermal_model, 1.0).max_abs();
    let flow_rate = config.cfl.local_cfl(&flow_model, 1.0).max_abs();
    let rate = thermal_rate.max(flow_rate);
    if !(rate.is_finite() && rate > 0.0) {
        return Err(format!(
            "{label}: the coupled 3D solve has no finite CFL step; falling back to the FVM \
             reference"
        ));
    }
    let stable_dt = config.cfl.max_courant / rate;
    if (stable_dt - trained_dt).abs() > 1e-9 * trained_dt {
        return Err(format!(
            "{label}: the learned 3D operator's coarse step is {trained_dt} s, but the coupled \
             solve's CFL step is {stable_dt} s (set `max_courant: {}` for the trained step); \
             falling back to the FVM reference",
            trained_dt * rate
        ));
    }
    let steps = plan_surrogate_steps(&label, config.duration, trained_dt, step_cap)?;
    Ok(SurrogatePlan3D {
        target: clause.target.clone(),
        velocity: [0.0; 3],
        taylor_green,
        dt: trained_dt,
        steps,
        error_bound: clause.error_bound,
        initial,
    })
}

/// Advances a 3D thermal problem with the learned 16³ periodic operator and
/// audits every step, returning the outcome.
#[cfg(feature = "surrogate")]
fn run_surrogate_thermal3d(
    config: &Thermal3DConfig,
    plan: &SurrogatePlan3D,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, SurrogateFailure> {
    let setup =
        standard3d_setup(plan.velocity, &AdvectionTrainConfig::default()).map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}`: training failed: {error}",
                plan.target
            ))
        })?;
    run_surrogate_operator_3d(config, plan, setup.operator, &setup.solver, sink)
}

/// Runs the trained 3D operator and compares the trajectory with the periodic
/// FVM reference of the same regime.
#[cfg(feature = "surrogate")]
fn run_surrogate_operator_3d(
    config: &Thermal3DConfig,
    plan: &SurrogatePlan3D,
    operator: AdvectionOperator3D,
    reference_solver: &SurrogateSolver3D,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, SurrogateFailure> {
    let steps = plan.steps;
    let mut reference = plan.initial.clone();
    let mut runtime = SurrogateRuntime3D::new(operator);
    let mut export = None;
    let mut current = plan.initial.clone();
    let initial_max = current.max_abs().max(f64::MIN_POSITIVE);
    let field_range = current.range();
    let mut max_abs_ratio = 0.0_f64;
    let mut max_drift = 0.0_f64;
    let mut max_shift = 0.0_f64;
    let mut max_residual = 0.0_f64;
    let mut zero_drift_steps = 0usize;
    for index in 0..steps {
        if export.is_none() && sink.due(index + 1) {
            export = Some((index, current.clone(), runtime.clone()));
        }
        let (next, audit) = runtime.step(index, &current).map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}` rejected a state at step {index}: {error}; falling back to the \
                 FVM reference",
                plan.target
            ))
        })?;
        reference = reference_solver.step(&reference);
        if let Some(bound) = plan.error_bound {
            let error = next.relative_error(&reference);
            if !error.is_finite() || error > bound {
                return Err(SurrogateFailure::Rejected(format!(
                    "surrogate `{}` exceeded error_bound {bound:e} at step {} (relative L2 error {error:e}), falling back to the FVM reference",
                    plan.target,
                    index + 1
                )));
            }
        }
        max_abs_ratio = max_abs_ratio.max(audit.max_abs / initial_max);
        max_drift = max_drift.max(audit.correction.drift.abs());
        max_shift = max_shift.max(audit.correction.shift_percent_of_range);
        max_residual = max_residual.max(audit.correction.field_residual.abs());
        if audit.correction.drift.to_bits() == 0.0_f64.to_bits() {
            zero_drift_steps += 1;
        }
        current = next;
    }
    if let Some((first, mut field, mut replay)) = export {
        for index in first..steps {
            field = replay
                .step(index, &field)
                .map_err(|error| SurrogateFailure::Export(error.to_string()))?
                .0;
            let step = index + 1;
            if sink.due(step) {
                sink.record(
                    step,
                    (step as f64 * plan.dt).min(config.duration),
                    &FinalField::ThreeD {
                        name: "temperature".to_owned(),
                        field: field.to_scalar3d(&config.grid),
                    },
                )
                .map_err(SurrogateFailure::Export)?;
            }
        }
    }

    let final_scalar = current.to_scalar3d(&config.grid);
    let agreement = current.relative_error(&reference);
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&config.temperature, &config.capacity);
    let report = ledger.finish(None, Some((&final_scalar, &config.capacity)));
    let conservation = ConservationReport {
        mass_initial: config.mass,
        mass_final: config.mass,
        mass_in: 0.0,
        mass_out: 0.0,
        mass_drift: 0.0,
        energy_initial: report.energy_initial,
        energy_final: report.energy_final,
        energy_in: report.energy_in,
        energy_out: report.energy_out,
        energy_drift: report.energy_drift,
    };
    let mut velocity = FaceVector3D::zero(&config.grid);
    velocity.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_bounds(Bounds3D::periodic());
    let max_courant = config.cfl.local_cfl(&model, plan.dt).max_abs();
    let sphere_mean = mean_temperature3d(&final_scalar, &config.sphere);
    let water_mean = mean_temperature3d(&final_scalar, &config.sphere.complement());
    let simulated_seconds = (steps as f64 * plan.dt).min(config.duration);

    let outcome = Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: Some(SurrogateOutcome {
            target: plan.target.clone(),
            ran: true,
            regime: Some(SurrogateRegime::Periodic3D),
            agreement: Some(agreement),
            fallback: None,
            audit: Some(SurrogateAudit {
                steps,
                step_seconds: plan.dt,
                max_drift,
                zero_drift_steps,
                max_shift_percent_of_range: max_shift,
                field_range,
                max_field_residual: max_residual,
                max_abs_ratio,
            }),
        }),
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: final_scalar,
        }),
    };
    Ok(outcome)
}

/// Runs the coupled 3D surrogate: the momentum step still projects the
/// (stationary) velocity and penalises the held body, while the energy step is
/// the learned periodic advection–diffusion operator. The agreement is
/// measured against the periodic FVM reference of the same regime.
#[cfg(feature = "surrogate")]
fn run_surrogate_flow3d(
    config: &FlowThermal3DConfig,
    plan: &SurrogatePlan3D,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, SurrogateFailure> {
    let mut flow = IncompressibleFlow3D::new(config.grid.clone(), flow_config_3d(config)).map_err(
        |error| SurrogateFailure::Rejected(format!("the flow solver could not be built: {error}")),
    )?;
    if let Some(amplitude) = plan.taylor_green {
        let vortex = TaylorGreen3D::new(amplitude);
        flow.set_velocity_fn(|x, y, z| vortex.velocity_at(x, y, z));
    } else if config.velocity != [0.0, 0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _, _| velocity);
    }
    if let Some(amplitude) = plan.taylor_green {
        let setup = taylor_green_setup_3d(
            amplitude,
            &NonUniformTrainConfig::default(),
            TAYLOR_GREEN_TRAIN_SAMPLES_3D,
            TAYLOR_GREEN_HELD_OUT_SAMPLES_3D,
        )
        .map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}`: training failed: {error}",
                plan.target
            ))
        })?;
        return run_surrogate_flow3d_operator(
            config,
            plan,
            setup.operator,
            &setup.solver,
            SurrogateRegime::TaylorGreen3D,
            flow,
            sink,
        );
    }
    let setup =
        standard3d_setup(plan.velocity, &AdvectionTrainConfig::default()).map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}`: training failed: {error}",
                plan.target
            ))
        })?;
    run_surrogate_flow3d_operator(
        config,
        plan,
        setup.operator,
        &setup.solver,
        SurrogateRegime::Periodic3D,
        flow,
        sink,
    )
}

/// Runs one chosen 3D coupled operator and audits every step.
#[cfg(feature = "surrogate")]
#[allow(clippy::too_many_arguments)]
fn run_surrogate_flow3d_operator<S>(
    config: &FlowThermal3DConfig,
    plan: &SurrogatePlan3D,
    operator: S,
    reference_solver: &SurrogateSolver3D,
    regime: SurrogateRegime,
    mut flow: IncompressibleFlow3D,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, SurrogateFailure>
where
    S: Surrogate3D + Clone,
    S::Error: fmt::Display,
{
    let mut runtime = SurrogateRuntime3D::new(operator);
    let sphere = &config.sphere;
    let traction_force = traction_force_3d(config);
    let steps = plan.steps;
    let mut reference = plan.initial.clone();
    let mut export = None;

    let mut current = plan.initial.clone();
    let initial_max = current.max_abs().max(f64::MIN_POSITIVE);
    let field_range = current.range();
    let mut max_abs_ratio = 0.0_f64;
    let mut max_drift = 0.0_f64;
    let mut max_shift = 0.0_f64;
    let mut max_residual = 0.0_f64;
    let mut zero_drift_steps = 0usize;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_slip_speed: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;

    for index in 0..steps {
        if export.is_none() && sink.due(index + 1) {
            export = Some((index, current.clone(), runtime.clone()));
        }
        let scalar = current.to_scalar3d(&config.grid);
        let flow_step = flow
            .step(&config.cfl, plan.dt, Some(&scalar), Some(sphere))
            .map_err(|error| SurrogateFailure::Rejected(format!("flow step failed: {error}")))?;
        let (next, audit) = runtime.step(index, &current).map_err(|error| {
            SurrogateFailure::Rejected(format!(
                "surrogate `{}` rejected a state at step {index}: {error}; falling back to the \
                 FVM reference",
                plan.target
            ))
        })?;
        reference = reference_solver.step(&reference);
        if let Some(bound) = plan.error_bound {
            let error = next.relative_error(&reference);
            if !error.is_finite() || error > bound {
                return Err(SurrogateFailure::Rejected(format!(
                    "surrogate `{}` exceeded error_bound {bound:e} at step {} (relative L2 error {error:e}), falling back to the FVM reference",
                    plan.target,
                    index + 1
                )));
            }
        }
        max_abs_ratio = max_abs_ratio.max(audit.max_abs / initial_max);
        max_drift = max_drift.max(audit.correction.drift.abs());
        max_shift = max_shift.max(audit.correction.shift_percent_of_range);
        max_residual = max_residual.max(audit.correction.field_residual.abs());
        if audit.correction.drift.to_bits() == 0.0_f64.to_bits() {
            zero_drift_steps += 1;
        }
        current = next;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_slip_speed = max_slip_speed.max(flow_step.slip_speed);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
    }
    if let Some((first, mut field, mut replay)) = export {
        for index in first..steps {
            field = replay
                .step(index, &field)
                .map_err(|error| SurrogateFailure::Export(error.to_string()))?
                .0;
            let step = index + 1;
            if sink.due(step) {
                sink.record(
                    step,
                    (step as f64 * plan.dt).min(config.duration),
                    &FinalField::ThreeD {
                        name: "temperature".to_owned(),
                        field: field.to_scalar3d(&config.grid),
                    },
                )
                .map_err(SurrogateFailure::Export)?;
            }
        }
    }

    let final_scalar = current.to_scalar3d(&config.grid);
    let agreement = current.relative_error(&reference);
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&config.temperature, &config.capacity);
    let report = ledger.finish(None, Some((&final_scalar, &config.capacity)));
    let conservation = conservation_3d(config, report);
    let sphere_mean = mean_temperature3d(&final_scalar, sphere);
    let water_mean = mean_temperature3d(&final_scalar, &sphere.complement());
    let plume = plume_profile3d(&flow, sphere, config.sphere_centre, config.sphere_radius);
    let simulated_seconds = (steps as f64 * plan.dt).min(config.duration);

    let outcome = Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: Some(FlowOutcome3D {
            remap: Remap::new(sphere.count(), config.grid.cell_count()),
            max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            max_divergence,
            max_slip_speed,
            body_position: config.sphere_centre,
            body_velocity: [0.0; 3],
            body_angular_velocity: [0.0; 3],
            body_force: [0.0; 3],
            body_traction: config.body_traction,
            body_traction_force: traction_force,
            body_torque: [0.0; 3],
            body_travel: 0.0,
            body_held: true,
            momentum_residual: 0.0,
            angular_momentum_residual: 0.0,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
        }),
        channel: None,
        mpm: None,
        surrogate: Some(SurrogateOutcome {
            target: plan.target.clone(),
            ran: true,
            regime: Some(regime),
            agreement: Some(agreement),
            fallback: None,
            audit: Some(SurrogateAudit {
                steps,
                step_seconds: plan.dt,
                max_drift,
                zero_drift_steps,
                max_shift_percent_of_range: max_shift,
                field_range,
                max_field_residual: max_residual,
                max_abs_ratio,
            }),
        }),
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: final_scalar,
        }),
    };
    Ok(outcome)
}

/// Runs the reference FVM coupled 3D solve when the learned operator cannot
/// cover the problem.
fn execute_flow3d_fallback(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    clause: &SurrogateClause,
    reason: String,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut outcome = execute_flow3d_fvm(config, step_cap, sink)?;
    outcome.surrogate = Some(SurrogateOutcome {
        target: clause.target.clone(),
        ran: false,
        #[cfg(feature = "surrogate")]
        regime: None,
        agreement: None,
        fallback: Some(reason),
        audit: None,
    });
    Ok(outcome)
}

fn execute_thermal_fvm(
    config: &ThermalConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_bounds(Bounds::neumann());

    let mut temperature = config.temperature.clone();
    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&temperature, &config.capacity);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let advance = temperature
            .advance_local(&model, &config.cfl, remaining)
            .map_err(|error| format!("solver step failed: {error}"))?;
        ledger.account_flux(&advance.fluxes, advance.coarse_dt);
        max_courant = max_courant.max(advance.max_courant);
        temperature = advance.state;
        time = advance_time(time, advance.coarse_dt, horizon)?;
        steps += 1;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::TwoD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let mut conservation = ledger.finish(None, Some((&temperature, &config.capacity)));
    conservation.mass_initial = config.mass;
    conservation.mass_final = config.mass;
    conservation.mass_drift = 0.0;
    let sphere_mean = mean_temperature(&temperature, &config.sphere);
    let water_mean = mean_temperature(&temperature, &config.sphere.complement());

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::TwoD {
            name: "temperature".to_owned(),
            field: temperature,
        }),
    })
}

/// Runs the 2D conduction thermal configuration with adaptive brick
/// refinement by at most `step_cap` coarse intervals.
///
/// The base grid supplies the temperature, conductivity and capacity for
/// each refined cell. Each level subcycles at its own resolution. The
/// reported material averages are diagnostics only.
///
/// # Errors
///
/// Returns a message when the grid does not decompose into square bricks of
/// the base brick side, when the maximum level is outside the patch's range,
/// or when the CFL control rejects the step.
pub fn execute_amr(
    config: &ThermalConfig,
    max_level: u8,
    step_cap: Option<u32>,
) -> Result<AmrOutcome, String> {
    let setup = amr_setup(config, max_level, step_cap)?;
    let temperature = &config.temperature;
    let initial = |x: f64, y: f64| {
        let i = x.floor() as isize;
        let j = y.floor() as isize;
        temperature.value(i, j)
    };
    let mut domain = AmrDomain::adaptive(setup.amr_config, initial)
        .map_err(|error| format!("adaptive solver rejected the run: {error}"))?
        .with_thermal_fields(&config.diffusivity, config.capacity.field())?;
    let report = domain.run(setup.intervals);

    Ok(AmrOutcome {
        report,
        simulated_seconds: setup.intervals as f64 * setup.coarse_dt,
        elapsed: Duration::ZERO,
        bricks_xy: [setup.bricks[0] as usize, setup.bricks[1] as usize],
        max_level,
        coarse_dt: setup.coarse_dt,
        diffusivity: setup.diffusivity,
        capacity: setup.capacity,
        backend: "cpu (amr)".to_owned(),
    })
}

/// Prepared inputs for one 2D adaptive conduction run.
pub struct AmrSetup {
    pub amr_config: AmrConfig,
    pub intervals: u32,
    pub coarse_dt: f64,
    pub diffusivity: f64,
    pub capacity: f64,
    pub bricks: [u32; 2],
}

/// Reduces a 2D conduction lowering to the adaptive brick model.
///
/// The piecewise conductivity and capacity are reduced to their grid averages
/// and the initial field is sampled onto the base brick grid; the coarse
/// interval uses the same CFL limit as the dense thermal path and each
/// level-`l` brick subcycles by `2^l`.
///
/// # Errors
///
/// Returns a message when the grid does not decompose into square bricks of
/// the base brick side, when the maximum level is outside the patch's range,
/// or when the CFL control rejects the step.
pub fn amr_setup(
    config: &ThermalConfig,
    max_level: u8,
    step_cap: Option<u32>,
) -> Result<AmrSetup, String> {
    let grid = &config.grid;
    let nx = grid.nx();
    let ny = grid.ny();
    if !nx.is_multiple_of(AMR_BRICK_SIDE) || !ny.is_multiple_of(AMR_BRICK_SIDE) {
        return Err(format!(
            "--amr needs grid dimensions that are multiples of {AMR_BRICK_SIDE} cells; \
             got {nx} x {ny}"
        ));
    }
    let bricks = [
        u32::try_from(nx / AMR_BRICK_SIDE).map_err(|_| "--amr grid is too wide".to_owned())?,
        u32::try_from(ny / AMR_BRICK_SIDE).map_err(|_| "--amr grid is too tall".to_owned())?,
    ];
    if bricks[0] == 0 || bricks[1] == 0 {
        return Err(format!(
            "--amr needs at least one {AMR_BRICK_SIDE} x {AMR_BRICK_SIDE} brick; got {nx} x {ny}"
        ));
    }
    let dx = grid.dx();
    let dy = grid.dy();
    if (dx - dy).abs() > 1e-12 * dx.max(dy) {
        return Err("--amr needs square cells".to_owned());
    }

    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_scheme(AdvectionScheme::Upwind)
            .with_time(TimeScheme::Euler)
            .with_bounds(Bounds::neumann());

    let horizon = config.duration;
    let stable_coarse = config
        .cfl
        .clamp_dt(horizon, &model)
        .map_err(|error| format!("adaptive step rejected: {error}"))?;
    let (intervals, coarse_dt) = coarse_intervals(horizon, stable_coarse, step_cap)?;

    let cells = (nx * ny) as f64;
    let mut diffusivity_sum = 0.0;
    let mut capacity_sum = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            diffusivity_sum += config.diffusivity.value(i as isize, j as isize);
            capacity_sum += config.capacity.at(i as isize, j as isize);
        }
    }
    let mean_diffusivity = diffusivity_sum / cells;
    let mean_capacity = capacity_sum / cells;
    let diffusivity = mean_diffusivity / (dx * dy);

    let amr_config = AmrConfig {
        bricks,
        max_level,
        velocity: [config.velocity[0] / dx, config.velocity[1] / dy],
        diffusivity,
        dt: coarse_dt,
        capacity: mean_capacity,
        indicator: Indicator::Gradient,
        ..AmrConfig::default()
    };
    Ok(AmrSetup {
        amr_config,
        intervals,
        coarse_dt,
        diffusivity,
        capacity: mean_capacity,
        bricks,
    })
}

/// Runs the 2D conduction thermal configuration on the tiled brick
/// decomposition by at most `step_cap` coarse intervals.
///
/// The tiled path only carries the nearest-neighbour upwind reconstruction
/// (its [`TiledError::UnsupportedScheme`](physis_discir::tiled::TiledError::UnsupportedScheme))
/// and an explicit Euler substep, so the model is rebuilt with
/// [`AdvectionScheme::Upwind`] and [`TimeScheme::Euler`] and the same velocity,
/// diffusivity, capacity and Neumann bounds the dense thermal path uses.
/// The schedule runs two fine substeps per interval, so `dt` is the fine
/// substep length and one interval covers the dense path's coarse step.
///
/// # Errors
///
/// Returns a message when the CFL control rejects the step or the tiled
/// domain rejects the decomposition or model.
pub fn execute_tiled(
    config: &ThermalConfig,
    bricks: [usize; 2],
    step_cap: Option<u32>,
) -> Result<TiledOutcome, String> {
    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_scheme(AdvectionScheme::Upwind)
            .with_time(TimeScheme::Euler)
            .with_bounds(Bounds::neumann());

    let horizon = config.duration;
    let stable_coarse = config
        .cfl
        .clamp_dt(horizon, &model)
        .map_err(|error| format!("tiled step rejected: {error}"))?;
    let (intervals, coarse_dt) = coarse_intervals(horizon, stable_coarse, step_cap)?;

    let mut domain = TiledDomain::from_field(&config.temperature, bricks, model)
        .map_err(|error| format!("tiled solver rejected the run: {error}"))?;
    domain.schedule_mut().config_mut().dt = coarse_dt / TILED_SUBSTEPS as f64;
    let report = domain.run(intervals);

    Ok(TiledOutcome {
        report,
        simulated_seconds: intervals as f64 * coarse_dt,
        elapsed: Duration::ZERO,
    })
}

/// Runs the 3D conduction thermal configuration with adaptive brick
/// refinement by at most `step_cap` coarse intervals.
///
/// The base grid supplies the temperature, conductivity and capacity for
/// each refined cell. Each level subcycles at its own resolution. The
/// reported material averages are diagnostics only.
///
/// # Errors
///
/// Returns a message when the grid does not decompose into cubic bricks of the
/// base brick side, when the maximum level is outside the patch's range, or
/// when the CFL control rejects the step.
pub fn execute_amr3d(
    config: &Thermal3DConfig,
    max_level: u8,
    step_cap: Option<u32>,
) -> Result<Amr3dOutcome, String> {
    let setup = amr3d_setup(config, max_level, step_cap)?;
    let temperature = &config.temperature;
    let initial = |x: f64, y: f64, z: f64| {
        let i = x.floor() as isize;
        let j = y.floor() as isize;
        let k = z.floor() as isize;
        temperature.value(i, j, k)
    };
    let mut domain = AmrDomain3D::adaptive(setup.amr_config, initial)
        .map_err(|error| format!("adaptive solver rejected the run: {error}"))?
        .with_thermal_fields(&config.diffusivity, config.capacity.field())?;
    let report = domain.run(setup.intervals);

    Ok(Amr3dOutcome {
        report,
        simulated_seconds: setup.intervals as f64 * setup.coarse_dt,
        elapsed: Duration::ZERO,
        bricks_xyz: [
            setup.bricks[0] as usize,
            setup.bricks[1] as usize,
            setup.bricks[2] as usize,
        ],
        max_level,
        coarse_dt: setup.coarse_dt,
        diffusivity: setup.diffusivity,
        capacity: setup.capacity,
        backend: "cpu (amr)".to_owned(),
    })
}

/// Shared setup for a 3D adaptive conduction run: brick decomposition, coarse
/// interval and the grid-averaged scalar model. The CPU and device adaptive
/// drivers both start from these numbers.
pub struct Amr3dSetup {
    pub amr_config: AmrConfig3D,
    pub intervals: u32,
    pub coarse_dt: f64,
    pub diffusivity: f64,
    pub capacity: f64,
    pub bricks: [u32; 3],
}

/// Reduces a 3D conduction lowering to the adaptive brick model.
///
/// Like the 2D adaptive driver, the piecewise conductivity and capacity are
/// reduced to their grid averages and the initial field is sampled onto the
/// base brick grid; the coarse interval uses the same CFL limit as the dense
/// thermal path and each level-`l` brick subcycles by `2^l`.
///
/// # Errors
///
/// Returns a message when the grid does not decompose into cubic bricks of the
/// base brick side, when the maximum level is outside the patch's range, or
/// when the CFL control rejects the step.
pub fn amr3d_setup(
    config: &Thermal3DConfig,
    max_level: u8,
    step_cap: Option<u32>,
) -> Result<Amr3dSetup, String> {
    let grid = &config.grid;
    let nx = grid.nx();
    let ny = grid.ny();
    let nz = grid.nz();
    if !nx.is_multiple_of(AMR_BRICK_SIDE)
        || !ny.is_multiple_of(AMR_BRICK_SIDE)
        || !nz.is_multiple_of(AMR_BRICK_SIDE)
    {
        return Err(format!(
            "--amr needs grid dimensions that are multiples of {AMR_BRICK_SIDE} cells; \
             got {nx} x {ny} x {nz}"
        ));
    }
    let bricks = [
        u32::try_from(nx / AMR_BRICK_SIDE).map_err(|_| "--amr grid is too wide".to_owned())?,
        u32::try_from(ny / AMR_BRICK_SIDE).map_err(|_| "--amr grid is too deep".to_owned())?,
        u32::try_from(nz / AMR_BRICK_SIDE).map_err(|_| "--amr grid is too tall".to_owned())?,
    ];
    if bricks[0] == 0 || bricks[1] == 0 || bricks[2] == 0 {
        return Err(format!(
            "--amr needs at least one {AMR_BRICK_SIDE} cube; got {nx} x {ny} x {nz}"
        ));
    }
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let scale = dx.max(dy).max(dz);
    if (dx - dy).abs() > 1e-12 * scale || (dy - dz).abs() > 1e-12 * scale {
        return Err("--amr needs cubic cells".to_owned());
    }

    let mut velocity = FaceVector3D::zero(grid);
    velocity.set_bounds(Bounds3D::neumann());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_scheme(AdvectionScheme::Upwind)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds3D::neumann());

    let horizon = config.duration;
    let stable_coarse = config
        .cfl
        .clamp_dt(horizon, &model)
        .map_err(|error| format!("adaptive step rejected: {error}"))?;
    let (intervals, coarse_dt) = coarse_intervals(horizon, stable_coarse, step_cap)?;

    let mut diffusivity_sum = 0.0;
    let mut capacity_sum = 0.0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                diffusivity_sum += config.diffusivity.value(i as isize, j as isize, k as isize);
                capacity_sum += config.capacity.at(i as isize, j as isize, k as isize);
            }
        }
    }
    let cells = (nx * ny * nz) as f64;
    let mean_diffusivity = diffusivity_sum / cells;
    let mean_capacity = capacity_sum / cells;
    let diffusivity = mean_diffusivity / (dx * dx);

    let amr_config = AmrConfig3D {
        bricks,
        max_level,
        velocity: [0.0; 3],
        diffusivity,
        dt: coarse_dt,
        capacity: mean_capacity,
        indicator: Indicator3D::Gradient,
        ..AmrConfig3D::default()
    };
    Ok(Amr3dSetup {
        amr_config,
        intervals,
        coarse_dt,
        diffusivity,
        capacity: mean_capacity,
        bricks,
    })
}

/// Runs the 3D conduction thermal configuration on the tiled brick
/// decomposition by at most `step_cap` coarse intervals.
///
/// The tiled path only carries the nearest-neighbour upwind reconstruction, so
/// the model is rebuilt with [`AdvectionScheme::Upwind`] and
/// [`TimeScheme::Euler`] and the same diffusivity, capacity and Neumann bounds
/// the dense thermal path uses. The schedule runs two fine substeps per
/// interval, so `dt` is the fine substep length and one interval covers the
/// dense path's coarse step.
///
/// # Errors
///
/// Returns a message when the CFL control rejects the step or the tiled
/// domain rejects the decomposition or model.
pub fn execute_tiled3d(
    config: &Thermal3DConfig,
    bricks: [usize; 3],
    step_cap: Option<u32>,
) -> Result<Tiled3dOutcome, String> {
    let mut velocity = FaceVector3D::zero(&config.grid);
    velocity.set_bounds(Bounds3D::neumann());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_scheme(AdvectionScheme::Upwind)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds3D::neumann());

    let horizon = config.duration;
    let stable_coarse = config
        .cfl
        .clamp_dt(horizon, &model)
        .map_err(|error| format!("tiled step rejected: {error}"))?;
    let (intervals, coarse_dt) = coarse_intervals(horizon, stable_coarse, step_cap)?;

    let mut domain = TiledDomain3D::from_field(&config.temperature, bricks, model)
        .map_err(|error| format!("tiled solver rejected the run: {error}"))?;
    domain.schedule_mut().config_mut().dt = coarse_dt / TILED_SUBSTEPS as f64;
    let report = domain.run(intervals);

    Ok(Tiled3dOutcome {
        report,
        simulated_seconds: intervals as f64 * coarse_dt,
        elapsed: Duration::ZERO,
    })
}

/// Runs the conduction-only 3D thermal configuration, dispatching to the
/// learned 16³ periodic operator when a `surrogate` clause is inside its
/// regime and falling back to the FVM reference otherwise.
fn execute_thermal3d(
    config: &Thermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    #[cfg(feature = "surrogate")]
    if let Some(clause) = &config.surrogate {
        return match plan_surrogate_thermal3d(config, clause, step_cap) {
            Ok(plan) => match run_surrogate_thermal3d(config, &plan, sink) {
                Ok(outcome) => Ok(outcome),
                Err(SurrogateFailure::Rejected(reason)) => {
                    execute_thermal3d_fallback(config, step_cap, clause, reason, sink)
                }
                Err(SurrogateFailure::Export(error)) => Err(error),
            },
            Err(reason) => execute_thermal3d_fallback(config, step_cap, clause, reason, sink),
        };
    }
    #[cfg(not(feature = "surrogate"))]
    if let Some(clause) = &config.surrogate {
        return execute_thermal3d_fallback(
            config,
            step_cap,
            clause,
            SURROGATE_DISABLED.into(),
            sink,
        );
    }
    execute_thermal3d_fvm(config, step_cap, sink)
}

/// Runs the reference FVM when the learned 3D operator cannot cover the problem.
fn execute_thermal3d_fallback(
    config: &Thermal3DConfig,
    step_cap: Option<u32>,
    clause: &SurrogateClause,
    reason: String,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut outcome = execute_thermal3d_fvm(config, step_cap, sink)?;
    outcome.surrogate = Some(SurrogateOutcome {
        target: clause.target.clone(),
        ran: false,
        #[cfg(feature = "surrogate")]
        regime: None,
        agreement: None,
        fallback: Some(reason),
        audit: None,
    });
    Ok(outcome)
}

/// Runs the conduction-only 3D thermal configuration with the FVM reference by
/// at most `step_cap` steps.
fn execute_thermal3d_fvm(
    config: &Thermal3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut velocity = FaceVector3D::zero(&config.grid);
    velocity.set_bounds(Bounds3D::neumann());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_bounds(Bounds3D::neumann());

    let mut temperature = config.temperature.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &config.capacity);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let dt = config
            .cfl
            .clamp_dt(remaining, &model)
            .map_err(|error| format!("solver step failed: {error}"))?;
        let advance = temperature
            .advance(&model, dt)
            .map_err(|error| format!("solver step failed: {error}"))?;
        ledger.account_flux(&advance.fluxes, dt);
        max_courant = max_courant.max(config.cfl.local_cfl(&model, dt).max_abs());
        temperature = advance.state;
        time = advance_time(time, dt, horizon)?;
        steps += 1;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let report = ledger.finish(None, Some((&temperature, &config.capacity)));
    let conservation = ConservationReport {
        mass_initial: config.mass,
        mass_final: config.mass,
        mass_in: 0.0,
        mass_out: 0.0,
        mass_drift: 0.0,
        energy_initial: report.energy_initial,
        energy_final: report.energy_final,
        energy_in: report.energy_in,
        energy_out: report.energy_out,
        energy_drift: report.energy_drift,
    };
    let sphere_mean = mean_temperature3d(&temperature, &config.sphere);
    let water_mean = mean_temperature3d(&temperature, &config.sphere.complement());

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: temperature,
        }),
    })
}

/// Runs the MPM soft-body configuration on the CPU by at most `step_cap`
/// steps.
/// Stops a run whose body has moved off the background grid. Outside it there
/// are no nodes to carry the body, so its motion would no longer be computed.
fn check_on_grid(
    config: &MpmCase,
    particles: &[physis_mpm::Particle],
    step: usize,
) -> Result<(), String> {
    let grid = &config.grid;
    let low = grid.origin();
    let size = [
        grid.nx() as f64 * grid.dx(),
        grid.ny() as f64 * grid.dy(),
        grid.nz() as f64 * grid.dz(),
    ];
    for particle in particles {
        for axis in 0..3 {
            let depth = particle.position[axis] - low[axis];
            let slack = 1e-9 * size[axis];
            if depth < -slack || depth > size[axis] + slack {
                return Err(format!(
                    "body `{}` leaves the domain through its {} {} face at t = {:.6e} s; enlarge the \
                     domain, shorten the run, or close the faces with `boundary: free_slip` or \
                     `boundary: no_slip`",
                    config.body_name,
                    if depth < 0.0 { "low" } else { "high" },
                    ["x", "y", "z"][axis],
                    step as f64 * config.config.dt,
                ));
            }
        }
    }
    Ok(())
}

fn execute_mpm(config: &MpmCase, step_cap: Option<u32>) -> Result<Outcome, String> {
    let dt = config.config.dt;
    let planned = (config.duration / dt).ceil().max(1.0);
    let steps = planned.min(u32::MAX as f64) as usize;
    let steps = match step_cap {
        Some(cap) => steps.min(cap as usize),
        None => steps,
    };
    let initial_mass = config
        .particles
        .iter()
        .map(|particle| particle.mass)
        .sum::<f64>();
    let centroid_initial = centroid_of(&config.particles);
    check_on_grid(config, &config.particles, 0)?;
    if let Some(fluid) = &config.fluid {
        return execute_coupled_mpm(config, fluid, steps, initial_mass, centroid_initial);
    }
    match config.model {
        MpmModel::Elastic => execute_elastic_mpm(config, steps, initial_mass, centroid_initial),
        MpmModel::Plastic {
            yield_stress,
            hardening,
        } => execute_plastic_mpm(
            config,
            steps,
            initial_mass,
            centroid_initial,
            yield_stress,
            hardening,
        ),
        MpmModel::Damage {
            tensile_strength,
            fracture_energy,
            band_width,
        } => execute_damage_mpm(
            config,
            steps,
            initial_mass,
            centroid_initial,
            tensile_strength,
            fracture_energy,
            band_width,
        ),
        MpmModel::PlasticDamage {
            yield_stress,
            hardening,
            tensile_strength,
            fracture_energy,
            band_width,
        } => execute_plastic_damage_mpm(
            config,
            steps,
            initial_mass,
            centroid_initial,
            yield_stress,
            hardening,
            tensile_strength,
            fracture_energy,
            band_width,
        ),
    }
}

fn execute_coupled_mpm(
    config: &MpmCase,
    fluid: &MpmFluid,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
) -> Result<Outcome, String> {
    let coupling_config = CouplingConfig::new(
        config.config.dt,
        fluid.density,
        fluid.dynamic_viscosity,
        fluid.effective_radius,
    )
    .with_gravity(config.config.gravity)
    .with_drag(DragModel::SchillerNaumann);
    match config.model {
        MpmModel::Elastic => {
            let mut coupling = Coupling::new(
                config.grid.clone(),
                config.material,
                config.particles.clone(),
                coupling_config,
            )
            .map_err(|error| format!("MPM fluid coupling failed: {error}"))?;
            let stats = run_coupled_loop(config, &mut coupling, steps)?;
            Ok(finish_coupled_mpm_outcome(
                config,
                fluid,
                steps,
                initial_mass,
                centroid_initial,
                stats,
                None,
                None,
                None,
            ))
        }
        MpmModel::Plastic {
            yield_stress,
            hardening,
        } => {
            let material = J2Plasticity::new(config.material, yield_stress, hardening)
                .map_err(|error| format!("MPM plastic model failed: {error}"))?;
            let mut plastic_config = PlasticConfig::new(config.config.dt);
            plastic_config.gravity = config.config.gravity;
            plastic_config.scheme = config.config.scheme;
            plastic_config.walls = config.config.walls;
            if let Some(grips) = config.grips {
                plastic_config.grips = Some(grips);
                plastic_config.axis = config.load_axis.unwrap_or(0);
            }
            let mut coupling = Coupling::plastic(
                config.grid.clone(),
                material,
                config.particles.clone(),
                plastic_config,
                coupling_config,
            )
            .map_err(|error| format!("MPM fluid coupling failed: {error}"))?;
            let stats = run_coupled_loop(config, &mut coupling, steps)?;
            let report = coupling.plastic_body().report();
            let plasticity = PlasticityOutcome {
                yield_stress,
                hardening,
                peak_mean_equivalent_stress: stats.peak_equivalent_stress,
                peak_axial_stress: stats.peak_axial_stress,
                mean_equivalent_stress: report.mean_equivalent_stress,
                mean_plastic_strain: report.mean_plastic_strain,
                max_plastic_strain: report.max_plastic_strain,
                dissipated: report.dissipated,
            };
            Ok(finish_coupled_mpm_outcome(
                config,
                fluid,
                steps,
                initial_mass,
                centroid_initial,
                stats,
                Some(plasticity),
                None,
                None,
            ))
        }
        MpmModel::Damage {
            tensile_strength,
            fracture_energy,
            band_width,
        } => {
            let params = FractureParams::new(
                tensile_strength,
                fracture_energy,
                band_width,
                config.material.youngs_modulus(),
            )
            .map_err(|error| format!("MPM damage model failed: {error}"))?;
            let mut fracture_config = FractureConfig::new(config.config.dt);
            fracture_config.gravity = config.config.gravity;
            fracture_config.scheme = config.config.scheme;
            fracture_config.walls = config.config.walls;
            if let Some(grips) = config.grips {
                fracture_config.grips = Some(grips);
                fracture_config.axis = config.load_axis.unwrap_or(0);
            }
            let mut coupling = Coupling::damage(
                config.grid.clone(),
                config.material,
                config.particles.clone(),
                params,
                fracture_config,
                coupling_config,
            )
            .map_err(|error| format!("MPM fluid coupling failed: {error}"))?;
            let stats = run_coupled_loop(config, &mut coupling, steps)?;
            let report = coupling.damage_body().report();
            let damage = DamageOutcome {
                tensile_strength,
                fracture_energy,
                band_width,
                mean_damage: report.mean_damage,
                broken_fraction: report.broken_fraction,
                dissipated: report.dissipated,
                released: report.released,
                elastic_energy: report.elastic_energy,
                peak_axial_stress: stats.peak_axial_stress,
                mean_axial_stress: report.mean_axial_stress,
            };
            Ok(finish_coupled_mpm_outcome(
                config,
                fluid,
                steps,
                initial_mass,
                centroid_initial,
                stats,
                None,
                Some(damage),
                None,
            ))
        }
        MpmModel::PlasticDamage {
            yield_stress,
            hardening,
            tensile_strength,
            fracture_energy,
            band_width,
        } => {
            let plastic = J2Plasticity::new(config.material, yield_stress, hardening)
                .map_err(|error| format!("MPM plastic-damage model failed: {error}"))?;
            let params = FractureParams::new(
                tensile_strength,
                fracture_energy,
                band_width,
                config.material.youngs_modulus(),
            )
            .map_err(|error| format!("MPM plastic-damage model failed: {error}"))?;
            let material = PlasticDamage::new(plastic, params);
            let mut body_config = PlasticConfig::new(config.config.dt);
            body_config.gravity = config.config.gravity;
            body_config.scheme = config.config.scheme;
            body_config.walls = config.config.walls;
            if let Some(grips) = config.grips {
                body_config.grips = Some(grips);
                body_config.axis = config.load_axis.unwrap_or(0);
            }
            let mut coupling = Coupling::plastic_damage(
                config.grid.clone(),
                material,
                config.particles.clone(),
                body_config,
                coupling_config,
            )
            .map_err(|error| format!("MPM fluid coupling failed: {error}"))?;
            let stats = run_coupled_loop(config, &mut coupling, steps)?;
            let report = coupling.plastic_damage_body().report();
            let combined = PlasticDamageOutcome {
                yield_stress,
                hardening,
                tensile_strength,
                fracture_energy,
                band_width,
                mean_equivalent_stress: report.mean_equivalent_stress,
                peak_mean_equivalent_stress: stats.peak_equivalent_stress,
                mean_plastic_strain: report.mean_plastic_strain,
                max_plastic_strain: report.max_plastic_strain,
                mean_damage: report.mean_damage,
                broken_fraction: report.broken_fraction,
                dissipated: report.dissipated,
                plastic_dissipation: report.plastic_dissipation,
                damage_dissipation: report.damage_dissipation,
                elastic_energy: report.elastic_energy,
                peak_axial_stress: stats.peak_axial_stress,
                mean_axial_stress: report.mean_axial_stress,
            };
            Ok(finish_coupled_mpm_outcome(
                config,
                fluid,
                steps,
                initial_mass,
                centroid_initial,
                stats,
                None,
                None,
                Some(combined),
            ))
        }
    }
}

fn max_particle_speed(particles: &[physis_mpm::Particle]) -> f64 {
    particles
        .iter()
        .map(|particle| {
            (particle.velocity[0] * particle.velocity[0]
                + particle.velocity[1] * particle.velocity[1]
                + particle.velocity[2] * particle.velocity[2])
                .sqrt()
        })
        .fold(0.0_f64, f64::max)
}

/// Per-step figures the coupled runner needs, whatever the body type.
struct CoupledStepFigures {
    ledger_relative: f64,
    max_divergence: f64,
    pressure_iterations: usize,
    transfer_gap: Option<f64>,
    mean_axial_stress: f64,
    mean_equivalent_stress: f64,
}

/// Accumulated figures of a coupled run over any body type.
struct CoupledStats {
    mass: f64,
    momentum: [f64; 3],
    window_velocity: [f64; 3],
    centroid_final: [f64; 3],
    max_speed: f64,
    total_energy: f64,
    transfer_gap: Option<f64>,
    worst_ledger: f64,
    worst_divergence: f64,
    pressure_iterations: usize,
    peak_axial_stress: f64,
    peak_equivalent_stress: f64,
}

/// The operations the coupled runner needs from a body and its flow.
trait CoupledRun {
    fn step_figures(&mut self) -> Result<CoupledStepFigures, String>;
    fn run_mass(&self) -> f64;
    fn run_momentum(&self) -> [f64; 3];
    fn run_centroid(&self) -> [f64; 3];
    fn run_particles(&self) -> &[physis_mpm::Particle];
    fn run_total_energy(&self) -> f64;
}

impl CoupledRun for Coupling<Mpm> {
    fn step_figures(&mut self) -> Result<CoupledStepFigures, String> {
        let report = self
            .step()
            .map_err(|error| format!("MPM fluid coupling step failed: {error}"))?;
        Ok(CoupledStepFigures {
            ledger_relative: report.ledger_relative,
            max_divergence: report.max_divergence,
            pressure_iterations: report.pressure_iterations,
            transfer_gap: Some((report.body.particle_mass - report.body.transferred_mass).abs()),
            mean_axial_stress: 0.0,
            mean_equivalent_stress: 0.0,
        })
    }

    fn run_mass(&self) -> f64 {
        Coupling::mass(self)
    }

    fn run_momentum(&self) -> [f64; 3] {
        Coupling::momentum(self)
    }

    fn run_centroid(&self) -> [f64; 3] {
        Coupling::centroid(self)
    }

    fn run_particles(&self) -> &[physis_mpm::Particle] {
        self.particles()
    }

    fn run_total_energy(&self) -> f64 {
        Coupling::total_energy(self)
    }
}

impl CoupledRun for Coupling<PlasticBody> {
    fn step_figures(&mut self) -> Result<CoupledStepFigures, String> {
        let report = self
            .step()
            .map_err(|error| format!("MPM fluid coupling step failed: {error}"))?;
        Ok(CoupledStepFigures {
            ledger_relative: report.ledger_relative,
            max_divergence: report.max_divergence,
            pressure_iterations: report.pressure_iterations,
            transfer_gap: None,
            mean_axial_stress: report.body.mean_axial_stress,
            mean_equivalent_stress: report.body.mean_equivalent_stress,
        })
    }

    fn run_mass(&self) -> f64 {
        Coupling::mass(self)
    }

    fn run_momentum(&self) -> [f64; 3] {
        Coupling::momentum(self)
    }

    fn run_centroid(&self) -> [f64; 3] {
        Coupling::centroid(self)
    }

    fn run_particles(&self) -> &[physis_mpm::Particle] {
        self.particles()
    }

    fn run_total_energy(&self) -> f64 {
        Coupling::total_energy(self)
    }
}

impl CoupledRun for Coupling<FractureBody> {
    fn step_figures(&mut self) -> Result<CoupledStepFigures, String> {
        let report = self
            .step()
            .map_err(|error| format!("MPM fluid coupling step failed: {error}"))?;
        Ok(CoupledStepFigures {
            ledger_relative: report.ledger_relative,
            max_divergence: report.max_divergence,
            pressure_iterations: report.pressure_iterations,
            transfer_gap: None,
            mean_axial_stress: report.body.mean_axial_stress,
            mean_equivalent_stress: 0.0,
        })
    }

    fn run_mass(&self) -> f64 {
        Coupling::mass(self)
    }

    fn run_momentum(&self) -> [f64; 3] {
        Coupling::momentum(self)
    }

    fn run_centroid(&self) -> [f64; 3] {
        Coupling::centroid(self)
    }

    fn run_particles(&self) -> &[physis_mpm::Particle] {
        self.particles()
    }

    fn run_total_energy(&self) -> f64 {
        Coupling::total_energy(self)
    }
}

impl CoupledRun for Coupling<PlasticDamageBody> {
    fn step_figures(&mut self) -> Result<CoupledStepFigures, String> {
        let report = self
            .step()
            .map_err(|error| format!("MPM fluid coupling step failed: {error}"))?;
        Ok(CoupledStepFigures {
            ledger_relative: report.ledger_relative,
            max_divergence: report.max_divergence,
            pressure_iterations: report.pressure_iterations,
            transfer_gap: None,
            mean_axial_stress: report.body.mean_axial_stress,
            mean_equivalent_stress: report.body.mean_equivalent_stress,
        })
    }

    fn run_mass(&self) -> f64 {
        Coupling::mass(self)
    }

    fn run_momentum(&self) -> [f64; 3] {
        Coupling::momentum(self)
    }

    fn run_centroid(&self) -> [f64; 3] {
        Coupling::centroid(self)
    }

    fn run_particles(&self) -> &[physis_mpm::Particle] {
        self.particles()
    }

    fn run_total_energy(&self) -> f64 {
        Coupling::total_energy(self)
    }
}

fn run_coupled_loop<C: CoupledRun>(
    config: &MpmCase,
    coupling: &mut C,
    steps: usize,
) -> Result<CoupledStats, String> {
    let window = (steps / 5).max(1);
    let sample_from = steps.saturating_sub(window);
    let mut samples = [0.0; 3];
    let mut sample_count = 0usize;
    let mut worst_ledger = 0.0_f64;
    let mut worst_divergence = 0.0_f64;
    let mut pressure_iterations = 0usize;
    let mut transfer_gap: Option<f64> = None;
    let mut peak_axial_stress = 0.0_f64;
    let mut peak_equivalent_stress = 0.0_f64;
    for step in 1..=steps {
        let figures = coupling.step_figures()?;
        check_on_grid(config, coupling.run_particles(), step)?;
        worst_ledger = worst_ledger.max(figures.ledger_relative);
        worst_divergence = worst_divergence.max(figures.max_divergence);
        pressure_iterations = pressure_iterations.max(figures.pressure_iterations);
        if let Some(gap) = figures.transfer_gap {
            transfer_gap = Some(transfer_gap.map_or(gap, |current: f64| current.max(gap)));
        }
        peak_axial_stress = peak_axial_stress.max(figures.mean_axial_stress);
        peak_equivalent_stress = peak_equivalent_stress.max(figures.mean_equivalent_stress);
        if step > sample_from {
            let momentum = coupling.run_momentum();
            let mass = coupling.run_mass();
            for (component, sample) in samples.iter_mut().enumerate() {
                *sample += momentum[component] / mass;
            }
            sample_count += 1;
        }
    }

    let mass = coupling.run_mass();
    let momentum = coupling.run_momentum();
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    let window_velocity = if sample_count > 0 {
        samples.map(|value| value / sample_count as f64)
    } else {
        velocity
    };
    Ok(CoupledStats {
        mass,
        momentum,
        window_velocity,
        centroid_final: coupling.run_centroid(),
        max_speed: max_particle_speed(coupling.run_particles()),
        total_energy: coupling.run_total_energy(),
        transfer_gap,
        worst_ledger,
        worst_divergence,
        pressure_iterations,
        peak_axial_stress,
        peak_equivalent_stress,
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_coupled_mpm_outcome(
    config: &MpmCase,
    fluid: &MpmFluid,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    stats: CoupledStats,
    plasticity: Option<PlasticityOutcome>,
    damage: Option<DamageOutcome>,
    plastic_damage: Option<PlasticDamageOutcome>,
) -> Outcome {
    let gravity = config.config.gravity;
    let gravity_magnitude =
        (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]).sqrt();
    let terminal_velocity = if gravity_magnitude > 0.0 {
        (stats.window_velocity[0] * gravity[0]
            + stats.window_velocity[1] * gravity[1]
            + stats.window_velocity[2] * gravity[2])
            / gravity_magnitude
    } else {
        0.0
    };
    let volume: f64 = config
        .particles
        .iter()
        .map(|particle| particle.rest_volume)
        .sum();
    let body_density = initial_mass / volume;
    let delta_rho = body_density - fluid.density;
    let stokes_velocity =
        2.0 * delta_rho * gravity_magnitude * fluid.effective_radius * fluid.effective_radius
            / (9.0 * fluid.dynamic_viscosity);
    let reynolds = fluid.density * terminal_velocity.abs() * 2.0 * fluid.effective_radius
        / fluid.dynamic_viscosity;
    let schiller_naumann = 1.0 + 0.15 * reynolds.powf(0.687);
    let corrected_velocity = stokes_velocity / schiller_naumann;
    let velocity_error = if corrected_velocity != 0.0 {
        (terminal_velocity - corrected_velocity).abs() / corrected_velocity.abs()
    } else {
        0.0
    };
    let velocity = [
        stats.momentum[0] / stats.mass,
        stats.momentum[1] / stats.mass,
        stats.momentum[2] / stats.mass,
    ];
    finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        stats.mass,
        stats.centroid_final,
        velocity,
        stats.max_speed,
        stats.total_energy,
        stats.transfer_gap,
        plasticity,
        damage,
        plastic_damage,
        Some(CouplingOutcome {
            fluid_density: fluid.density,
            dynamic_viscosity: fluid.dynamic_viscosity,
            effective_radius: fluid.effective_radius,
            body_density,
            terminal_velocity,
            stokes_velocity,
            reynolds,
            schiller_naumann,
            corrected_velocity,
            velocity_error,
            momentum_residual: stats.worst_ledger,
            worst_divergence: stats.worst_divergence,
            pressure_iterations: stats.pressure_iterations,
        }),
        None,
    )
}

fn execute_elastic_mpm(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
) -> Result<Outcome, String> {
    if let Some(resample) = config.resample {
        return execute_resampled_mpm(config, steps, initial_mass, centroid_initial, resample);
    }
    let mut mpm = Mpm::new(
        config.grid.clone(),
        config.material,
        config.particles.clone(),
        config.config,
    );
    let mut transfer_gap = 0.0_f64;
    for step in 1..=steps {
        let report = mpm
            .step()
            .map_err(|error| format!("MPM step failed: {error}"))?;
        check_on_grid(config, mpm.particles(), step)?;
        transfer_gap = transfer_gap.max((report.particle_mass - report.transferred_mass).abs());
    }
    let mass = mpm.mass();
    let centroid_final = centroid_of(mpm.particles());
    let momentum = mpm.momentum();
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    let max_speed = mpm
        .particles()
        .iter()
        .map(|particle| {
            (particle.velocity[0] * particle.velocity[0]
                + particle.velocity[1] * particle.velocity[1]
                + particle.velocity[2] * particle.velocity[2])
                .sqrt()
        })
        .fold(0.0_f64, f64::max);
    let total_energy = mpm.energies()[3];
    Ok(finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        mass,
        centroid_final,
        velocity,
        max_speed,
        total_energy,
        Some(transfer_gap),
        None,
        None,
        None,
        None,
        None,
    ))
}

fn execute_resampled_mpm(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    resample_config: ResampleConfig,
) -> Result<Outcome, String> {
    let mut body = ResampledMpm::new(
        config.grid.clone(),
        config.material,
        config.particles.clone(),
        config.config,
        resample_config,
    )
    .map_err(|error| format!("MPM resampling failed: {error}"))?;
    let particles_before = body.particles().len();
    let mut transfer_gap = 0.0_f64;
    let mut splits = 0usize;
    let mut max_axis = 0.0_f64;
    let mut max_axis_ratio = 0.0_f64;
    let mut mass_exact = true;
    let mut worst_mass_change = 0.0_f64;
    let mut worst_energy_change = 0.0_f64;
    for index in 1..=steps {
        let step = body
            .step()
            .map_err(|error| format!("MPM resampled step failed: {error}"))?;
        check_on_grid(config, body.particles(), index)?;
        let report = step.resample;
        splits += report.splits;
        mass_exact &= report.mass_is_exact();
        worst_mass_change = worst_mass_change.max((report.mass_before - report.mass_after).abs());
        worst_energy_change = worst_energy_change.max(report.relative_energy_change.abs());
        transfer_gap = transfer_gap.max((step.particle_mass - step.transferred_mass).abs());
        let axis = max_extent(body.particles());
        max_axis = max_axis.max(axis);
        max_axis_ratio = max_axis_ratio.max(axis / config.spacing);
    }
    let mass = body.mass();
    let centroid_final = centroid_of(body.particles());
    let (momentum, max_speed) = momentum_and_max_speed(body.particles());
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    let total_energy = body.energies()[3];
    Ok(finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        mass,
        centroid_final,
        velocity,
        max_speed,
        total_energy,
        Some(transfer_gap),
        None,
        None,
        None,
        None,
        Some(ResampleOutcome {
            max_stretch: resample_config.resolution / config.spacing,
            spacing: config.spacing,
            resolution: resample_config.resolution,
            splits,
            particles_before,
            particles_after: body.particles().len(),
            max_extent: max_axis,
            max_extent_ratio: max_axis_ratio,
            mass_exact,
            worst_mass_change,
            worst_energy_change,
        }),
    ))
}

fn execute_plastic_mpm(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    yield_stress: f64,
    hardening: f64,
) -> Result<Outcome, String> {
    let material = J2Plasticity::new(config.material, yield_stress, hardening)
        .map_err(|error| format!("MPM plastic model failed: {error}"))?;
    let mut plastic_config = PlasticConfig::new(config.config.dt);
    plastic_config.gravity = config.config.gravity;
    plastic_config.scheme = config.config.scheme;
    plastic_config.walls = config.config.walls;
    if let Some(grips) = config.grips {
        plastic_config.grips = Some(grips);
        plastic_config.axis = config.load_axis.unwrap_or(0);
    }
    let mut body = PlasticBody::new(
        config.grid.clone(),
        material,
        config.particles.clone(),
        plastic_config,
    );
    let mut peak_mean_equivalent_stress = 0.0_f64;
    let mut peak_axial_stress = 0.0_f64;
    for step in 1..=steps {
        let report = body
            .step()
            .map_err(|error| format!("MPM plastic step failed: {error}"))?;
        check_on_grid(config, body.particles(), step)?;
        peak_mean_equivalent_stress =
            peak_mean_equivalent_stress.max(report.mean_equivalent_stress);
        peak_axial_stress = peak_axial_stress.max(report.mean_axial_stress);
    }
    let report = body.report();
    let [kinetic, elastic, gravitational, _] = body.energies();
    let mass = body.mass();
    let centroid_final = centroid_of(body.particles());
    let (momentum, max_speed) = momentum_and_max_speed(body.particles());
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    Ok(finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        mass,
        centroid_final,
        velocity,
        max_speed,
        kinetic + elastic + gravitational,
        None,
        Some(PlasticityOutcome {
            yield_stress,
            hardening,
            peak_mean_equivalent_stress,
            peak_axial_stress,
            mean_equivalent_stress: report.mean_equivalent_stress,
            mean_plastic_strain: report.mean_plastic_strain,
            max_plastic_strain: report.max_plastic_strain,
            dissipated: report.dissipated,
        }),
        None,
        None,
        None,
        None,
    ))
}

fn execute_damage_mpm(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    tensile_strength: f64,
    fracture_energy: f64,
    band_width: f64,
) -> Result<Outcome, String> {
    let params = FractureParams::new(
        tensile_strength,
        fracture_energy,
        band_width,
        config.material.youngs_modulus(),
    )
    .map_err(|error| format!("MPM damage model failed: {error}"))?;
    let mut fracture_config = FractureConfig::new(config.config.dt);
    fracture_config.gravity = config.config.gravity;
    fracture_config.scheme = config.config.scheme;
    fracture_config.walls = config.config.walls;
    if let Some(grips) = config.grips {
        fracture_config.grips = Some(grips);
        fracture_config.axis = config.load_axis.unwrap_or(0);
    }
    let mut body = FractureBody::new(
        config.grid.clone(),
        config.material,
        config.particles.clone(),
        params,
        fracture_config,
    );
    let mut peak_axial_stress = 0.0_f64;
    for step in 1..=steps {
        let report = body
            .step()
            .map_err(|error| format!("MPM damage step failed: {error}"))?;
        check_on_grid(config, body.particles(), step)?;
        peak_axial_stress = peak_axial_stress.max(report.mean_axial_stress);
    }
    let report = body.report();
    let [kinetic, elastic, gravitational, _] = body.energies();
    let mass = body.mass();
    let centroid_final = centroid_of(body.particles());
    let (momentum, max_speed) = momentum_and_max_speed(body.particles());
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    Ok(finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        mass,
        centroid_final,
        velocity,
        max_speed,
        kinetic + elastic + gravitational,
        None,
        None,
        Some(DamageOutcome {
            tensile_strength,
            fracture_energy,
            band_width,
            mean_damage: report.mean_damage,
            broken_fraction: report.broken_fraction,
            dissipated: report.dissipated,
            released: report.released,
            elastic_energy: report.elastic_energy,
            peak_axial_stress,
            mean_axial_stress: report.mean_axial_stress,
        }),
        None,
        None,
        None,
    ))
}

#[allow(clippy::too_many_arguments)]
fn execute_plastic_damage_mpm(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    yield_stress: f64,
    hardening: f64,
    tensile_strength: f64,
    fracture_energy: f64,
    band_width: f64,
) -> Result<Outcome, String> {
    let plastic = J2Plasticity::new(config.material, yield_stress, hardening)
        .map_err(|error| format!("MPM plastic-damage model failed: {error}"))?;
    let params = FractureParams::new(
        tensile_strength,
        fracture_energy,
        band_width,
        config.material.youngs_modulus(),
    )
    .map_err(|error| format!("MPM plastic-damage model failed: {error}"))?;
    let material = PlasticDamage::new(plastic, params);
    let mut body_config = PlasticConfig::new(config.config.dt);
    body_config.gravity = config.config.gravity;
    body_config.scheme = config.config.scheme;
    body_config.walls = config.config.walls;
    if let Some(grips) = config.grips {
        body_config.grips = Some(grips);
        body_config.axis = config.load_axis.unwrap_or(0);
    }
    let mut body = PlasticDamageBody::new(
        config.grid.clone(),
        material,
        config.particles.clone(),
        body_config,
    );
    let mut peak_axial_stress = 0.0_f64;
    let mut peak_equivalent_stress = 0.0_f64;
    for step in 1..=steps {
        let report = body
            .step()
            .map_err(|error| format!("MPM plastic-damage step failed: {error}"))?;
        check_on_grid(config, body.particles(), step)?;
        peak_axial_stress = peak_axial_stress.max(report.mean_axial_stress);
        peak_equivalent_stress = peak_equivalent_stress.max(report.mean_equivalent_stress);
    }
    let report = body.report();
    let [kinetic, elastic, gravitational, _] = body.energies();
    let mass = body.mass();
    let centroid_final = centroid_of(body.particles());
    let (momentum, max_speed) = momentum_and_max_speed(body.particles());
    let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
    Ok(finish_mpm_outcome(
        config,
        steps,
        initial_mass,
        centroid_initial,
        mass,
        centroid_final,
        velocity,
        max_speed,
        kinetic + elastic + gravitational,
        None,
        None,
        None,
        Some(PlasticDamageOutcome {
            yield_stress,
            hardening,
            tensile_strength,
            fracture_energy,
            band_width,
            mean_equivalent_stress: report.mean_equivalent_stress,
            peak_mean_equivalent_stress: peak_equivalent_stress,
            mean_plastic_strain: report.mean_plastic_strain,
            max_plastic_strain: report.max_plastic_strain,
            mean_damage: report.mean_damage,
            broken_fraction: report.broken_fraction,
            dissipated: report.dissipated,
            plastic_dissipation: report.plastic_dissipation,
            damage_dissipation: report.damage_dissipation,
            elastic_energy: report.elastic_energy,
            peak_axial_stress,
            mean_axial_stress: report.mean_axial_stress,
        }),
        None,
        None,
    ))
}

fn momentum_and_max_speed(particles: &[physis_mpm::Particle]) -> ([f64; 3], f64) {
    let mut momentum = [0.0; 3];
    let mut max_speed = 0.0_f64;
    for particle in particles {
        let mut squared = 0.0;
        for (component, speed) in momentum.iter_mut().zip(particle.velocity) {
            *component += particle.mass * speed;
            squared += speed * speed;
        }
        max_speed = max_speed.max(squared.sqrt());
    }
    (momentum, max_speed)
}

#[allow(clippy::too_many_arguments)]
fn finish_mpm_outcome(
    config: &MpmCase,
    steps: usize,
    initial_mass: f64,
    centroid_initial: [f64; 3],
    mass: f64,
    centroid_final: [f64; 3],
    velocity: [f64; 3],
    max_speed: f64,
    total_energy: f64,
    transfer_gap: Option<f64>,
    plasticity: Option<PlasticityOutcome>,
    damage: Option<DamageOutcome>,
    plastic_damage: Option<PlasticDamageOutcome>,
    coupling: Option<CouplingOutcome>,
    resample: Option<ResampleOutcome>,
) -> Outcome {
    let mass_drift = (mass - initial_mass).abs();
    let mass_drift_relative = mass_drift / initial_mass;
    let conservation = ConservationReport {
        mass_initial: initial_mass,
        mass_final: mass,
        mass_drift,
        ..ConservationReport::default()
    };
    Outcome {
        backend: "cpu (mpm)".to_owned(),
        steps,
        simulated_seconds: steps as f64 * config.config.dt,
        max_courant: 0.0,
        conservation,
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: Some(MpmOutcome {
            particles: config.particles.len(),
            centroid_initial,
            centroid_final,
            velocity,
            max_speed,
            total_energy,
            mass,
            mass_drift,
            mass_drift_relative,
            transfer_gap,
            plasticity,
            damage,
            plastic_damage,
            coupling,
            resample,
        }),
        surrogate: None,
        field: None,
    }
}

fn centroid_of(particles: &[physis_mpm::Particle]) -> [f64; 3] {
    let mut centroid = [0.0; 3];
    let mut total = 0.0;
    for particle in particles {
        total += particle.mass;
        for (component, position) in centroid.iter_mut().zip(particle.position) {
            *component += particle.mass * position;
        }
    }
    for component in &mut centroid {
        *component /= total;
    }
    centroid
}

/// One diffusion step: the advanced state and the boundary exchange that
/// crossed the domain walls over `dt`.
pub(crate) type ReactionDiffusion = Result<(Scalar2D, FluxBalance), String>;

fn cpu_diffuse(state: &Scalar2D, model: &AdvectionDiffusion, dt: f64) -> ReactionDiffusion {
    let advance = state
        .advance(model, dt)
        .map_err(|error| format!("solver step failed: {error}"))?;
    let balance = advance.fluxes.boundary_balance(state.grid(), dt);
    Ok((advance.state, balance))
}

/// Runs the reaction–diffusion configuration on the CPU by at most `step_cap`
/// steps.
fn execute_reaction(
    config: &ReactionConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    run_reaction(config, step_cap, "cpu", sink, cpu_diffuse)
}

/// Runs the reaction–diffusion solve with a pluggable diffusion step.
///
/// The host supplies the capillary wall exchange, the Michaelis–Menten uptake
/// and the conservation ledger; the diffusion step is the reference
/// finite-volume advance on the CPU path and the double-single transport
/// kernel on the GPU path.
pub(crate) fn run_reaction<D>(
    config: &ReactionConfig,
    step_cap: Option<u32>,
    backend: &str,
    sink: &mut dyn FrameSink,
    mut diffuse: D,
) -> Result<Outcome, String>
where
    D: FnMut(&Scalar2D, &AdvectionDiffusion, f64) -> ReactionDiffusion,
{
    let grid = config.grid.clone();
    let models: Vec<Option<AdvectionDiffusion>> = config
        .species_fields
        .iter()
        .map(|field| {
            if field.diffusivity > 0.0 {
                Some(
                    AdvectionDiffusion::uniform(&grid, [0.0, 0.0], field.diffusivity)
                        .with_time(TimeScheme::Euler),
                )
            } else {
                None
            }
        })
        .collect();

    let mut state: Vec<Scalar2D> = config
        .species_fields
        .iter()
        .map(|field| field.initial.clone())
        .collect();
    for (kind, field) in state.iter_mut().enumerate() {
        let mut bounds = Bounds::neumann();
        if kind == config.substrate && !config.permeability.is_finite() {
            bounds.left = Bc::Dirichlet(config.wall_value);
        }
        field.set_bounds(bounds);
    }

    let mut dt = f64::INFINITY;
    let mut cfl_rate: f64 = 0.0;
    for model in models.iter().flatten() {
        if let Some(limit) = config.cfl.stable_dt(model) {
            dt = dt.min(limit);
        }
        cfl_rate = cfl_rate.max(config.cfl.local_cfl(model, 1.0).max_abs());
    }
    if !dt.is_finite() {
        return Err("the reaction grid has no stable time step".to_string());
    }

    // Reach the reaction–diffusion steady state before accounting, so the
    // conserved balance is `supplied = consumed` rather than dominated by the
    // initial charge of the tissue.
    let warmup_tolerance = 1e-10 * config.wall_value;
    let warmup_limit = 400_000;
    let mut warmup_steps = 0;
    let mut extents = vec![KahanSum::new(); config.network.reactions().len()];
    loop {
        let (next, _, _) =
            advance_reaction_step(config, &state, &models, &mut diffuse, dt, &mut extents)?;
        let change = max_change(
            &state[config.substrate],
            &next[config.substrate],
            &config.region,
        );
        state = next;
        warmup_steps += 1;
        if change <= warmup_tolerance || warmup_steps >= warmup_limit {
            break;
        }
    }

    extents.fill(KahanSum::new());
    let initial_totals = species_totals(&state);
    let o2_initial = initial_totals[config.substrate];
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut supplied = KahanSum::new();
    let mut consumed = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let step = dt.min(horizon - time);
        let (next, step_balance, step_consumed) =
            advance_reaction_step(config, &state, &models, &mut diffuse, step, &mut extents)?;
        supplied.add(step_balance.inflow - step_balance.outflow);
        consumed += step_consumed;
        max_courant = max_courant.max(cfl_rate * step);
        state = next;
        time = advance_time(time, step, horizon)?;
        steps += 1;
        if sink.due(steps) {
            sink.record(
                steps,
                time,
                &FinalField::TwoD {
                    name: config.network.species()[config.substrate].clone(),
                    field: state[config.substrate].clone(),
                },
            )?;
        }
    }

    let final_totals = species_totals(&state);
    let o2_final = final_totals[config.substrate];
    let supplied_total = supplied.value();
    let balance = (o2_initial + supplied_total - consumed) - o2_final;
    let balance_relative = if supplied_total.abs() > 0.0 {
        balance.abs() / supplied_total.abs()
    } else {
        0.0
    };

    let (min_tissue, mean_tissue) = tissue_statistics(&state[config.substrate], &config.region);
    let penetration_depth = penetration_depth(&state[config.substrate], config.wall_value);
    let wall_area = grid.face_area_x() * grid.ny() as f64;
    let wall_flux = if time > 0.0 {
        supplied_total / (wall_area * time)
    } else {
        0.0
    };

    let species_names = config.network.species().to_vec();
    let supply_element = element_totals(
        &config.formulas,
        &species_supply(
            &config.network,
            config.substrate,
            supplied_total,
            &config.buffered,
            extents.iter().map(KahanSum::value),
        ),
    );
    let mut before = element_totals(&config.formulas, &initial_totals);
    for (element, amount) in &supply_element {
        *before.entry(element.clone()).or_insert(0.0) += amount;
    }
    let after = element_totals(&config.formulas, &final_totals);
    let drifts = relative_drift(&before, &after);
    let elements: Vec<ElementReport> = drifts
        .iter()
        .map(|(element, drift)| ElementReport {
            element: element.clone(),
            before: before.get(element).copied().unwrap_or(0.0),
            after: after.get(element).copied().unwrap_or(0.0),
            supplied: supply_element.get(element).copied().unwrap_or(0.0),
            relative_drift: *drift,
        })
        .collect();
    let element_drift = elements
        .iter()
        .map(|report| report.relative_drift)
        .fold(0.0_f64, f64::max);
    let stoichiometry_balanced = element_imbalance(&config.network, &config.formulas).is_empty();

    let conservation = ConservationReport {
        mass_initial: o2_initial,
        mass_final: o2_final,
        mass_in: supplied_total,
        mass_drift: balance,
        ..ConservationReport::default()
    };

    Ok(Outcome {
        backend: backend.to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: Some(ReactionOutcome {
            o2_initial,
            o2_final,
            supplied: supplied_total,
            consumed,
            wall_flux,
            balance,
            balance_relative,
            min_tissue,
            mean_tissue,
            penetration_depth,
            analytic_depth: config.analytic_depth,
            warmup_steps,
            species_names,
            species_totals: final_totals,
            elements,
            element_drift,
            stoichiometry_balanced,
        }),
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::TwoD {
            name: config.network.species()[config.substrate].clone(),
            field: state[config.substrate].clone(),
        }),
    })
}

/// Advances the continuum solver to its steady substrate profile and returns
/// the steps taken and whether the profile settled.
///
/// The steady profile of a split step is off by an amount linear in the step.
/// It is found at the largest stable step and at half of that, which gives the
/// profile at `dt` by extrapolation; steps of `dt` then settle what is left.
fn warm_up_spatial3d<D: EdgeDiffuser + ?Sized>(
    solver: &mut SpatialSsa3,
    substrate: usize,
    wall_count: f64,
    span: f64,
    dt: f64,
    mut diffusion: Option<&mut D>,
) -> Result<(usize, bool), String> {
    let mut steps = 0;
    let mut settle = |solver: &mut SpatialSsa3, step: f64| {
        settle_spatial3d(
            solver,
            substrate,
            wall_count,
            span,
            step,
            diffusion.as_deref_mut(),
            &mut steps,
        )
        .map_err(|error| format!("spatial 3D warm-up failed: {error}"))
    };
    let coarse = 0.9 * solver.continuum_max_dt();
    if coarse > 4.0 * dt && settle(solver, coarse)? {
        let first = solver.clone();
        if settle(solver, 0.5 * coarse)? {
            let further = 1.0 - 2.0 * dt / coarse;
            solver
                .replace_counts(substrate, |cell, half| {
                    let full = first.counts(cell).map_or(0, |counts| counts[substrate]);
                    (half as f64 + further * (half as f64 - full as f64)).round() as u64
                })
                .map_err(|error| format!("spatial 3D warm-up failed: {error}"))?;
        }
    }
    let settled = settle(solver, dt)?;
    Ok((steps, settled))
}

/// Runs steps of `step` until the substrate profile is steady, and returns
/// whether it is.
///
/// The profile is compared every `span` seconds. It is steady when the change
/// still to come, extrapolated from how fast the changes shrink, is below 1e-5
/// of the wall concentration.
fn settle_spatial3d<D: EdgeDiffuser + ?Sized>(
    solver: &mut SpatialSsa3,
    substrate: usize,
    wall_count: f64,
    span: f64,
    step: f64,
    mut diffusion: Option<&mut D>,
    steps: &mut usize,
) -> Result<bool, SpatialError3> {
    const MAX_SPANS: usize = 200;
    let profile = |solver: &SpatialSsa3| -> Vec<f64> {
        let grid = solver.grid();
        (0..grid.cells())
            .map(|index| {
                let counts = solver.counts(grid.cell_of(index));
                counts.map_or(0.0, |counts| counts[substrate] as f64)
            })
            .collect()
    };
    // Whole molecules cannot settle closer than a couple of counts.
    const ROUNDING: f64 = 2.0;
    let tolerance = (1e-5 * wall_count).max(ROUNDING);
    let mut previous = profile(solver);
    let mut last_change = f64::INFINITY;
    for _ in 0..MAX_SPANS {
        let end = solver.time() + span;
        let report = solver.run_with_diffuser(end, step, diffusion.as_deref_mut())?;
        *steps += report.steps.len();
        let current = profile(solver);
        let change = (current.iter().zip(&previous))
            .map(|(now, before)| (now - before).abs())
            .fold(0.0, f64::max);
        let ratio = change / last_change;
        if change <= ROUNDING
            || (change <= tolerance && change * ratio <= tolerance * (1.0 - ratio))
        {
            return Ok(true);
        }
        previous = current;
        last_change = change;
    }
    Ok(false)
}

/// Runs a 3D reaction module on the 3D spatial compartment solver.
///
/// In [`SpatialEngine::Exact`] the run uses the solver's continuum hybrid limit
/// (threshold one molecule), so a steady reaction–diffusion profile is reached
/// without sampling billions of individual hopping events, while every transfer
/// and reaction is still materialised as an exact integer molecule move. In
/// [`SpatialEngine::Tau`] every cell stays stochastic and the state advances
/// with stability-bounded tau-leaps; the integer ledger is the same.
fn execute_reaction_spatial3d(
    config: &ReactionSpatial3DConfig,
    step_cap: Option<u32>,
    sink: &mut dyn FrameSink,
    engine: SpatialEngine,
    mut diffusion: Option<&mut dyn EdgeDiffuser>,
    spatial_backend: &str,
) -> Result<Outcome, String> {
    const SEED: u64 = 0x5A11;
    let grid = config.grid.clone();
    let volume = grid.cell_volume();
    let species = config.network.species_count();
    let active = config.network.clone().with_buffers(&config.buffered);
    let rejected = |error| format!("spatial 3D solver rejected the grid: {error}");
    // The steady state is found in the continuum limit for both engines.
    let mut solver =
        SpatialSsa3::with_threshold(active.clone(), grid.clone(), SEED, 1).map_err(rejected)?;
    let initial = config
        .initial_concentrations
        .iter()
        .map(|concentration| {
            let count = (concentration * AVOGADRO * volume).round();
            // u64::MAX rounds up to 2^64 in f64. Exclude that endpoint
            // before conversion, which otherwise saturates silently.
            if !(0.0..u64::MAX as f64).contains(&count) {
                return Err("initial molecule count is outside the u64 range".to_owned());
            }
            Ok(count as u64)
        })
        .collect::<Result<Vec<_>, _>>()?;
    solver
        .seed_all(&initial)
        .map_err(|error| format!("spatial 3D solver rejected the initial state: {error}"))?;
    let mut outside = vec![0.0; species];
    let mut permeability = vec![0.0; species];
    outside[config.substrate] = config.wall_value * AVOGADRO;
    permeability[config.substrate] = config.permeability;
    let wall = Wall::Permeable {
        outside,
        permeability,
    };
    let refused = |error| format!("spatial 3D solver rejected the capillary wall: {error}");
    solver
        .set_wall(WallSide3::Left, wall.clone())
        .map_err(refused)?;

    let max_dt = grid.max_stable_dt().min(solver.wall_max_dt());
    let dt = (config.cfl.max_courant * max_dt).min(solver.continuum_max_dt());
    if !(dt.is_finite() && dt > 0.0) {
        return Err("the spatial 3D solver has no stable time step".to_string());
    }

    let rate_scale = (config.substrate_delta.unsigned_abs() as f64) * config.vmax / config.km;
    let domain_length = grid.cells_x() as f64 * grid.spacing();
    let relaxation =
        rate_scale + config.diffusivity * (std::f64::consts::PI / (2.0 * domain_length)).powi(2);
    let (mut warmup_steps, warmup_converged) = warm_up_spatial3d(
        &mut solver,
        config.substrate,
        config.wall_value * AVOGADRO * volume,
        1.0 / relaxation,
        dt,
        diffusion.as_deref_mut(),
    )?;
    if engine == SpatialEngine::Tau {
        // Start the leaps from the settled counts, then let them develop their
        // own fluctuations.
        let mut leaping = SpatialSsa3::new(active, grid.clone(), SEED).map_err(rejected)?;
        leaping
            .seed_like(&solver)
            .map_err(|error| format!("spatial 3D solver rejected the steady state: {error}"))?;
        leaping.set_wall(WallSide3::Left, wall).map_err(refused)?;
        solver = leaping;
        warmup_steps += solver
            .run_tau(2.0 / relaxation, dt)
            .map_err(|error| format!("spatial 3D warm-up failed: {error}"))?
            .steps
            .len();
    }
    solver.reset_statistics();

    let totals_start = solver.species_totals();
    let snapshot = |solver: &SpatialSsa3| -> Result<Scalar3D, String> {
        let nx = grid.cells_x();
        let ny = grid.cells_y();
        let nz = grid.cells_z();
        let spacing = grid.spacing();
        let lattice = Grid3D::new(
            0.0,
            0.0,
            0.0,
            nx as f64 * spacing,
            ny as f64 * spacing,
            nz as f64 * spacing,
            nx,
            ny,
            nz,
        )
        .map_err(|error| format!("could not build the export lattice: {error}"))?;
        let mut field = Scalar3D::cell(lattice);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let cell = grid.cell_of((z * ny + y) * nx + x);
                    let molecules = solver
                        .mean_counts(cell)
                        .map_or(0.0, |means| means[config.substrate]);
                    field.set_value(x, y, z, molecules / (AVOGADRO * volume));
                }
            }
        }
        Ok(field)
    };
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut steps = Vec::new();
    let mut time = 0.0;
    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps.len() as u32 >= cap) {
            break;
        }
        let step = dt.min(horizon - time);
        let advanced = match engine {
            SpatialEngine::Exact => solver.step_with_diffuser(step, diffusion.as_deref_mut()),
            SpatialEngine::Tau => solver.tau_step(step),
        };
        steps.push(advanced.map_err(|error| format!("spatial 3D step failed: {error}"))?);
        time = advance_time(time, step, horizon)?;
        let step_count = steps.len();
        if sink.due(step_count) {
            sink.record(
                step_count,
                time,
                &FinalField::ThreeD {
                    name: config.network.species()[config.substrate].clone(),
                    field: snapshot(&solver)?,
                },
            )?;
        }
    }
    let report = SpatialRunReport {
        steps,
        totals_start,
        totals_end: solver.species_totals(),
    };

    let mut firings = vec![0_u64; config.network.reactions().len()];
    for step in &report.steps {
        for (index, total) in firings.iter_mut().enumerate() {
            *total += step.events_by_reaction[index] + step.continuum_by_reaction[index];
        }
    }
    let ledger_exact = spatial_ledger_exact(&report, solver.network());
    let mut consumed = 0_u64;
    for (index, reaction) in config.network.reactions().iter().enumerate() {
        let delta = reaction.delta(config.substrate);
        if delta < 0 {
            consumed += delta.unsigned_abs() * firings[index];
        }
    }

    let before = report.totals_start[config.substrate];
    let after = report.totals_end[config.substrate];
    let inflow = report.wall_inflow()[config.substrate];
    let outflow = report.wall_outflow()[config.substrate];

    let mut profile = vec![0.0_f64; grid.cells_x()];
    let mut min_tissue = f64::INFINITY;
    let mut total = 0.0;
    let mut count = 0_usize;
    for z in 0..grid.cells_z() {
        for y in 0..grid.cells_y() {
            for (x, mean) in profile.iter_mut().enumerate() {
                let cell = grid.cell_of((z * grid.cells_y() + y) * grid.cells_x() + x);
                let molecules = solver
                    .mean_counts(cell)
                    .map_or(0.0, |means| means[config.substrate]);
                let concentration = molecules / (AVOGADRO * volume);
                *mean += concentration;
                min_tissue = min_tissue.min(concentration);
                total += concentration;
                count += 1;
            }
        }
    }
    let planes = (grid.cells_y() * grid.cells_z()) as f64;
    for mean in &mut profile {
        *mean /= planes;
    }
    let mean_tissue = total / count as f64;
    let diffusion_length = fit_diffusion_length(&profile, grid.spacing())?;
    let diffusion_error = config
        .analytic_depth
        .map_or(f64::NAN, |depth| (diffusion_length - depth).abs() / depth);

    let wall_area = (grid.cells_y() * grid.cells_z()) as f64 * grid.face_area();
    let elapsed_seconds = time.max(f64::MIN_POSITIVE);
    let net_moles = (inflow as f64 - outflow as f64) / AVOGADRO;
    let wall_flux = if wall_area > 0.0 {
        net_moles / (wall_area * elapsed_seconds)
    } else {
        0.0
    };

    let species_names: Vec<String> = config.network.species().to_vec();
    let species_totals: Vec<f64> = report
        .totals_end
        .iter()
        .map(|molecules| *molecules as f64 / AVOGADRO)
        .collect();
    let initial_totals: Vec<f64> = report
        .totals_start
        .iter()
        .map(|molecules| *molecules as f64 / AVOGADRO)
        .collect();
    let supply_element = element_totals(
        &config.formulas,
        &species_supply(
            &config.network,
            config.substrate,
            net_moles,
            &config.buffered,
            firings.iter().map(|&n| n as f64 / AVOGADRO),
        ),
    );
    let mut element_before = element_totals(&config.formulas, &initial_totals);
    for (element, amount) in &supply_element {
        *element_before.entry(element.clone()).or_insert(0.0) += amount;
    }
    let element_after = element_totals(&config.formulas, &species_totals);
    let drifts = relative_drift(&element_before, &element_after);
    let elements: Vec<ElementReport> = drifts
        .iter()
        .map(|(element, drift)| ElementReport {
            element: element.clone(),
            before: element_before.get(element).copied().unwrap_or(0.0),
            after: element_after.get(element).copied().unwrap_or(0.0),
            supplied: supply_element.get(element).copied().unwrap_or(0.0),
            relative_drift: *drift,
        })
        .collect();
    let element_drift = elements
        .iter()
        .map(|report| report.relative_drift)
        .fold(0.0_f64, f64::max);
    let stoichiometry_balanced = element_imbalance(&config.network, &config.formulas).is_empty();

    Ok(Outcome {
        backend: spatial_backend.to_owned(),
        steps: report.steps.len(),
        simulated_seconds: report.duration(),
        max_courant: config.cfl.max_courant,
        conservation: ConservationReport::default(),
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: Some(ReactionSpatial3DOutcome {
            engine,
            warmup_steps,
            warmup_converged,
            before,
            after,
            inflow,
            outflow,
            consumed,
            ledger_exact,
            wall_flux,
            min_tissue,
            mean_tissue,
            diffusion_length,
            analytic_depth: config.analytic_depth,
            diffusion_error,
            species_totals,
            species_names,
            element_drift,
            stoichiometry_balanced,
            elements,
        }),
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: config.network.species()[config.substrate].clone(),
            field: snapshot(&solver)?,
        }),
    })
}

/// Fits an exponential decay length to a column-averaged concentration profile.
/// Infinite when the profile does not decay.
fn fit_diffusion_length(profile: &[f64], spacing: f64) -> Result<f64, String> {
    if profile.len() < 3 {
        return Err("the tissue profile is too short to fit a diffusion length".to_string());
    }
    let start = 1;
    let floor = profile[start] / std::f64::consts::E.powi(2);
    let mut end = start;
    for (x, value) in profile.iter().enumerate().skip(start + 1) {
        if *value > 0.0 && *value >= floor {
            end = x;
        } else {
            break;
        }
    }
    if end <= start + 1 {
        end = (start + 3).min(profile.len() - 1);
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (x, value) in profile.iter().enumerate().take(end + 1).skip(start) {
        if *value > 0.0 && value.is_finite() {
            xs.push(x as f64);
            ys.push(value.ln());
        }
    }
    if xs.len() < 2 {
        return Err(
            "the tissue profile has too few positive cells to fit a diffusion length".to_string(),
        );
    }
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut covariance = 0.0;
    let mut variance = 0.0;
    for (x, y) in xs.iter().zip(&ys) {
        covariance += (x - mean_x) * (y - mean_y);
        variance += (x - mean_x) * (x - mean_x);
    }
    if covariance >= 0.0 || variance <= 0.0 {
        // With nothing to consume the oxygen, the steady profile is flat.
        return Ok(f64::INFINITY);
    }
    Ok(-spacing / (covariance / variance))
}

/// Whether every species' integer ledger closes over the run and every step.
fn spatial_ledger_exact(
    report: &SpatialRunReport,
    network: &physis_reaction::ReactionNetwork,
) -> bool {
    let per_step = report.steps.iter().all(|step| {
        let firings: Vec<u64> = step
            .events_by_reaction
            .iter()
            .zip(&step.continuum_by_reaction)
            .map(|(events, continuum)| events + continuum)
            .collect();
        ledger_closes(
            &step.totals_before,
            &step.totals_after,
            &step.wall_inflow,
            &step.wall_outflow,
            network,
            &firings,
        )
    });
    if !per_step {
        return false;
    }
    let mut firings = vec![0_u64; network.reactions().len()];
    for step in &report.steps {
        for (total, (events, continuum)) in firings.iter_mut().zip(
            step.events_by_reaction
                .iter()
                .zip(&step.continuum_by_reaction),
        ) {
            *total += events + continuum;
        }
    }
    ledger_closes(
        &report.totals_start,
        &report.totals_end,
        &report.wall_inflow(),
        &report.wall_outflow(),
        network,
        &firings,
    )
}

/// Checks `before + inflow + produced == after + outflow + consumed` for every
/// species in exact integers.
fn ledger_closes(
    before: &[u64],
    after: &[u64],
    inflow: &[u64],
    outflow: &[u64],
    network: &physis_reaction::ReactionNetwork,
    firings: &[u64],
) -> bool {
    for species in 0..network.species_count() {
        let mut lhs = i128::from(before[species]) + i128::from(inflow[species]);
        let mut rhs = i128::from(after[species]) + i128::from(outflow[species]);
        for (index, reaction) in network.reactions().iter().enumerate() {
            let delta = i128::from(reaction.delta(species));
            let fired = i128::from(firings[index]);
            if delta >= 0 {
                lhs += delta * fired;
            } else {
                rhs += (-delta) * fired;
            }
        }
        if lhs != rhs {
            return false;
        }
    }
    true
}

/// Sums the per-cell concentration fields into total moles per species.
pub fn species_totals(state: &[Scalar2D]) -> Vec<f64> {
    state.iter().map(Scalar2D::volume_integral).collect()
}

/// The wall supplies only its substrate. A fixed reservoir replaces
/// exactly the net amount used by the accepted reactions.
pub fn species_supply(
    network: &physis_reaction::ReactionNetwork,
    substrate: usize,
    wall: f64,
    buffered: &[usize],
    extents: impl Iterator<Item = f64>,
) -> Vec<f64> {
    let mut supply = vec![0.0; network.species_count()];
    supply[substrate] = wall;
    for (reaction, extent) in network.reactions().iter().zip(extents) {
        for &kind in buffered {
            supply[kind] -= reaction.delta(kind) as f64 * extent;
        }
    }
    supply
}

/// One operator-split step: diffuse every mobile species, apply the capillary
/// wall exchange to the primary substrate, then react all species together.
fn advance_reaction_step<D>(
    config: &ReactionConfig,
    state: &[Scalar2D],
    models: &[Option<AdvectionDiffusion>],
    diffuse: &mut D,
    dt: f64,
    extents: &mut [KahanSum],
) -> Result<(Vec<Scalar2D>, FluxBalance, f64), String>
where
    D: FnMut(&Scalar2D, &AdvectionDiffusion, f64) -> ReactionDiffusion,
{
    let mut next = Vec::with_capacity(state.len());
    let mut primary_balance = FluxBalance::default();
    for (index, field) in state.iter().enumerate() {
        match &models[index] {
            Some(model) => {
                let (advanced, balance) = diffuse(field, model, dt)?;
                if index == config.substrate {
                    primary_balance = balance;
                }
                next.push(advanced);
            }
            None => next.push(field.clone()),
        }
    }

    if config.permeability.is_finite() {
        // Per boundary face on the vessel wall (x = 0), the capillary flux
        // `J = p (c_blood - c_inner)` passes through the face in series with
        // the half-cell diffusive resistance, so the shared `Wall::face_flux`
        // carries the same `J = p (c_out - c_in)` law as the 1D bridge and its
        // `p -> infinity` limit is the fixed-concentration face condition.
        let grid = state[config.substrate].grid();
        let wall = Wall::permeable(1, config.wall_value, config.permeability);
        let cell_conductance = 2.0 * config.diffusivity / grid.dx();
        let face_area = grid.face_area_x();
        let volume = grid.volume();
        for j in 0..grid.ny() {
            let inside = state[config.substrate].value(0, j as isize);
            let flux = wall.face_flux(0, inside, cell_conductance);
            let exchanged = flux * face_area * dt;
            if exchanged >= 0.0 {
                primary_balance.inflow += exchanged;
            } else {
                primary_balance.outflow -= exchanged;
            }
            let updated = next[config.substrate].value(0, j as isize) + exchanged / volume;
            next[config.substrate].set_value(0, j, updated);
        }
    }

    let consumed = if config.network.reactions().len() == 1
        && matches!(
            config.network.reactions()[0].law(),
            RateLaw::MichaelisMenten(_)
        ) {
        react_single_michaelis_menten(config, &mut next, dt, &mut extents[0])?
    } else {
        react_network(config, &mut next, dt, extents)?
    };

    Ok((next, primary_balance, consumed))
}

/// Implicit Euler for the primary substrate, limited by all finite co-reactants.
fn react_single_michaelis_menten(
    config: &ReactionConfig,
    next: &mut [Scalar2D],
    dt: f64,
    total_extent: &mut KahanSum,
) -> Result<f64, String> {
    let active = config.network.clone().with_buffers(&config.buffered);
    let reaction = &active.reactions()[config.reaction_index];
    let coefficient = -config.substrate_delta as f64;
    let volume = config.grid.volume();
    let mut consumed = 0.0;

    for (i, j) in config.region.cells() {
        let cell = |kind: usize| next[kind].value(i as isize, j as isize);
        let old = cell(config.substrate);
        if old == 0.0 {
            continue;
        }
        // Positive root of (c_new - c)(Km + c_new) + n Vmax dt c_new = 0.
        let a = config.km - old + dt * coefficient * config.vmax;
        let discriminant = a * a + 4.0 * config.km * old;
        if old < 0.0 || !discriminant.is_finite() {
            return Err("invalid concentration or non-finite reaction step".to_string());
        }
        let updated = (0.5 * (-a + discriminant.sqrt())).clamp(0.0, old);
        let requested = (old - updated) / coefficient;
        let extent = limit_extent(reaction, requested, cell);
        // Preserve the implicit root when the co-reactants are plentiful.
        let updated = if extent < requested {
            old - extent * coefficient
        } else {
            updated
        };
        consumed += (old - updated) * volume;
        total_extent.add(extent * volume);
        next[config.substrate].set_value(i, j, updated);
        for &(kind, delta) in reaction.net() {
            if kind == config.substrate || config.buffered.contains(&kind) {
                continue;
            }
            let current = next[kind].value(i as isize, j as isize);
            next[kind].set_value(i, j, (current + extent * delta as f64).max(0.0));
        }
    }
    Ok(consumed)
}

/// The general path for a multi-reaction network: every cell advances the
/// whole network with the sub-stepped kinetics of [`Kinetics`].
fn react_network(
    config: &ReactionConfig,
    next: &mut [Scalar2D],
    dt: f64,
    extents: &mut [KahanSum],
) -> Result<f64, String> {
    let species_count = config.network.species_count();
    let volume = config.grid.volume();
    let active = config.network.clone().with_buffers(&config.buffered);
    let mut cell = vec![0.0; species_count];
    let mut kinetics = Kinetics::new(&active);
    let mut advanced = vec![0.0; active.reactions().len()];
    let mut consumed = 0.0;

    for (i, j) in config.region.cells() {
        for species in 0..species_count {
            cell[species] = next[species].value(i as isize, j as isize);
        }
        let before_primary = cell[config.substrate];
        advanced.fill(0.0);
        kinetics
            .advance(&mut cell, dt, config.wall_value, &mut advanced)
            .map_err(|error| error.to_string())?;
        for (total, extent) in extents.iter_mut().zip(&advanced) {
            total.add(extent * volume);
        }
        for species in 0..species_count {
            next[species].set_value(i, j, cell[species]);
        }
        consumed += (before_primary - cell[config.substrate]) * volume;
    }

    Ok(consumed)
}

fn max_change(before: &Scalar2D, after: &Scalar2D, region: &Region) -> f64 {
    let mut change: f64 = 0.0;
    for (i, j) in region.cells() {
        change = change.max(
            (after.value(i as isize, j as isize) - before.value(i as isize, j as isize)).abs(),
        );
    }
    change
}

pub fn tissue_statistics(state: &Scalar2D, region: &Region) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut total = KahanSum::new();
    let mut count = 0;
    for (i, j) in region.cells() {
        let value = state.value(i as isize, j as isize);
        min = min.min(value);
        total.add(value);
        count += 1;
    }
    let mean = if count > 0 {
        total.value() / count as f64
    } else {
        f64::NAN
    };
    (min, mean)
}

pub fn penetration_depth(state: &Scalar2D, wall_value: f64) -> f64 {
    let grid = state.grid();
    let target = wall_value / std::f64::consts::E;
    let mut previous = column_mean(state, 0);
    if previous <= target {
        return 0.5 * grid.dx();
    }
    for i in 1..grid.nx() {
        let current = column_mean(state, i);
        if current <= target {
            let x0 = (i as f64 - 0.5) * grid.dx();
            let x1 = (i as f64 + 0.5) * grid.dx();
            let fraction = (previous - target) / (previous - current);
            return x0 + fraction * (x1 - x0);
        }
        previous = current;
    }
    0.5 * (grid.nx() as f64 + 1.0) * grid.dx()
}

fn column_mean(state: &Scalar2D, i: usize) -> f64 {
    let mut total = KahanSum::new();
    for j in 0..state.grid().ny() {
        total.add(state.value(i as isize, j as isize));
    }
    total.value() / state.grid().ny() as f64
}

fn mean_temperature(temperature: &Scalar2D, region: &Region) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut total = KahanSum::new();
    for (i, j) in region.cells() {
        total.add(temperature.value(i as isize, j as isize));
    }
    total.value() / count as f64
}

pub fn mean_temperature3d(temperature: &Scalar3D, region: &Region3D) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut total = KahanSum::new();
    for (i, j, k) in region.cells() {
        total.add(temperature.value(i as isize, j as isize, k as isize));
    }
    total.value() / count as f64
}

fn fmt_grid_2d(f: &mut fmt::Formatter<'_>, grid: &Grid2D) -> fmt::Result {
    write!(
        f,
        "grid: {} x {} cells ({:?}",
        grid.nx(),
        grid.ny(),
        grid.dx()
    )?;
    if grid.dy() != grid.dx() {
        write!(f, " x {:?}", grid.dy())?;
    }
    writeln!(f, " m per cell)")
}

fn grid_json_2d(grid: &Grid2D) -> String {
    let dy = if grid.dy() == grid.dx() {
        String::new()
    } else {
        format!(", \"dy\": {}", json_number(grid.dy()))
    };
    format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}{dy}}},\n",
        grid.nx(),
        grid.ny(),
        json_number(grid.dx())
    )
}

fn fmt_grid_3d(f: &mut fmt::Formatter<'_>, grid: &Grid3D) -> fmt::Result {
    write!(
        f,
        "grid: {} x {} x {} cells ({:?}",
        grid.nx(),
        grid.ny(),
        grid.nz(),
        grid.dx()
    )?;
    if grid.dy() != grid.dx() || grid.dz() != grid.dx() {
        write!(f, " x {:?} x {:?}", grid.dy(), grid.dz())?;
    }
    writeln!(f, " m per cell)")
}

fn grid_json_3d(grid: &Grid3D, compact: bool) -> String {
    let extra = if compact && grid.dx() == grid.dy() && grid.dx() == grid.dz() {
        String::new()
    } else {
        format!(
            ", \"dy\": {}, \"dz\": {}",
            json_number(grid.dy()),
            json_number(grid.dz())
        )
    };
    format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}{extra}}},\n",
        grid.nx(),
        grid.ny(),
        grid.nz(),
        json_number(grid.dx())
    )
}

/// Prints which solver ran and, for surrogate steps, the conservation audit.
fn fmt_surrogate(f: &mut fmt::Formatter<'_>, surrogate: &SurrogateOutcome) -> fmt::Result {
    writeln!(f, "surrogate target: {}", surrogate.target)?;
    if let Some(audit) = &surrogate.audit
        && surrogate.ran
    {
        writeln!(f, "solver: surrogate (learned_operator)")?;
        #[cfg(feature = "surrogate")]
        if let Some(regime) = surrogate.regime {
            writeln!(f, "surrogate regime: {}", regime.label())?;
        }
        writeln!(f, "surrogate step: {:?} s", audit.step_seconds)?;
        writeln!(
            f,
            "surrogate conservation: {}/{} steps audited, max drift {:?} (bitwise), worst \
             correction {}, worst field residue {:?}, max |T| ratio {:?}",
            audit.zero_drift_steps,
            audit.steps,
            audit.max_drift,
            if audit.field_range > 0.0 {
                format!("{:?} % of range", audit.max_shift_percent_of_range)
            } else {
                "n/a (uniform field)".to_owned()
            },
            audit.max_field_residual,
            audit.max_abs_ratio
        )?;
        if let Some(agreement) = surrogate.agreement {
            writeln!(f, "surrogate agreement vs FVM: {:?} relative L2", agreement)?;
        }
    } else {
        writeln!(f, "solver: fvm (reference finite-volume)")?;
    }
    Ok(())
}

/// A run report as the text the CLI prints.
pub struct Report<'a> {
    pub outcome: &'a Outcome,
    pub config: &'a Config,
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.config {
            Config::Thermal(config) => self.fmt_thermal(f, config),
            Config::Thermal3D(config) => self.fmt_thermal3d(f, config),
            Config::Flow(config) => self.fmt_flow(f, config),
            Config::Flow3D(config) => self.fmt_flow3d(f, config),
            Config::Equations(config) => crate::equations::report(f, config, self.outcome),
            Config::Channel(config) => self.fmt_channel(f, config),
            Config::Reaction(config) => self.fmt_reaction(f, config),
            Config::ReactionSpatial3D(config) => self.fmt_reaction_spatial3d(f, config),
            Config::Mpm(config) => self.fmt_mpm(f, config),
            Config::Population(config) => self.fmt_population(f, config),
        }
    }
}

impl Report<'_> {
    fn fmt_population(
        &self,
        f: &mut fmt::Formatter<'_>,
        _config: &PopulationConfig,
    ) -> fmt::Result {
        let outcome = self.outcome;
        let population = outcome
            .population
            .as_ref()
            .expect("a population run has population figures");
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "species: {}", population.species)?;
        if let Some(domain) = &population.domain {
            writeln!(f, "domain: {domain}")?;
        }
        writeln!(f, "initial count: {}", population.initial_count)?;
        writeln!(f, "replicates: {}", population.replicates)?;
        writeln!(f, "simulated seconds: {:?}", population.duration)?;
        writeln!(f, "birth rate: {:?} 1/s", population.birth_rate)?;
        writeln!(f, "death rate: {:?} 1/s", population.death_rate)?;
        writeln!(
            f,
            "mean final count: {:?} (analytic {:?}, relative error {:.2}%)",
            population.mean_final,
            population.analytic_mean,
            100.0 * population.mean_relative_error
        )?;
        writeln!(
            f,
            "std final count: {:?} (analytic {:?}, relative error {:.2}%)",
            population.std_final,
            population.analytic_std,
            100.0 * population.std_relative_error
        )?;
        let ledger = population.ledger;
        let residual = i128::from(ledger.initial) + i128::from(ledger.births)
            - i128::from(ledger.deaths)
            - i128::from(ledger.final_counts);
        writeln!(
            f,
            "ledger: initial {} + births {} - deaths {} = final {} (exact: {}, residual {})",
            ledger.initial,
            ledger.births,
            ledger.deaths,
            ledger.final_counts,
            ledger.exact,
            residual
        )?;
        writeln!(f, "events: {}", population.events)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_mpm(&self, f: &mut fmt::Formatter<'_>, config: &MpmCase) -> fmt::Result {
        let outcome = self.outcome;
        let mpm = outcome.mpm.expect("an MPM run has MPM figures");
        let gravity = config.config.gravity;
        fmt_grid_3d(f, &config.grid)?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(
            f,
            "body: {} (material {})",
            config.body_name, config.material_name
        )?;
        writeln!(f, "particles: {}", mpm.particles)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(
            f,
            "gravity: ({:?}, {:?}, {:?}) m/s^2",
            gravity[0], gravity[1], gravity[2]
        )?;
        writeln!(
            f,
            "initial centre of mass height: {:?} m",
            mpm.centroid_initial[1]
        )?;
        writeln!(f, "centre of mass height: {:?} m", mpm.centroid_final[1])?;
        writeln!(
            f,
            "centre of mass: ({:?}, {:?}, {:?}) m",
            mpm.centroid_final[0], mpm.centroid_final[1], mpm.centroid_final[2]
        )?;
        writeln!(
            f,
            "centre of mass velocity: ({:?}, {:?}, {:?}) m/s",
            mpm.velocity[0], mpm.velocity[1], mpm.velocity[2]
        )?;
        writeln!(f, "max |v|: {:?} m/s", mpm.max_speed)?;
        writeln!(f, "total mechanical energy: {:?} J", mpm.total_energy)?;
        writeln!(f, "declared mass: {:?} kg", config.mass)?;
        writeln!(f, "mass: {:?} kg", mpm.mass)?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            mpm.mass_drift, mpm.mass_drift_relative
        )?;
        if let Some(gap) = mpm.transfer_gap {
            writeln!(
                f,
                "mass transfer gap: {gap:?} (largest |particle mass - node mass| over the run, kg)"
            )?;
        }
        if let Some(resample) = &mpm.resample {
            writeln!(
                f,
                "resampling threshold: {:?} x spacing ({:?} m)",
                resample.max_stretch, resample.resolution
            )?;
            writeln!(
                f,
                "resampling particles: {} -> {} ({} splits)",
                resample.particles_before, resample.particles_after, resample.splits
            )?;
            writeln!(
                f,
                "resampling stretch bound: {:?} x spacing ({:?} m; largest particle axis over the run, threshold {:?} x spacing)",
                resample.max_extent_ratio, resample.max_extent, resample.max_stretch
            )?;
            writeln!(
                f,
                "resampling mass exact: {} (largest change per pass {:?} kg)",
                resample.mass_exact, resample.worst_mass_change
            )?;
            writeln!(
                f,
                "resampling energy change: {:?} (worst relative per pass)",
                resample.worst_energy_change
            )?;
        }
        if let Some(plastic) = &mpm.plasticity {
            writeln!(
                f,
                "plasticity: J2 yield stress {:?} Pa, hardening {:?} Pa",
                plastic.yield_stress, plastic.hardening
            )?;
            writeln!(
                f,
                "peak mean von Mises stress: {:?} Pa",
                plastic.peak_mean_equivalent_stress
            )?;
            writeln!(
                f,
                "peak mean axial stress: {:?} Pa",
                plastic.peak_axial_stress
            )?;
            writeln!(
                f,
                "mean von Mises stress: {:?} Pa",
                plastic.mean_equivalent_stress
            )?;
            writeln!(f, "mean plastic strain: {:?}", plastic.mean_plastic_strain)?;
            writeln!(f, "max plastic strain: {:?}", plastic.max_plastic_strain)?;
            writeln!(f, "plastic dissipation: {:?} J", plastic.dissipated)?;
        }
        if let Some(damage) = &mpm.damage {
            writeln!(
                f,
                "damage: scalar tensile strength {:?} Pa, fracture energy {:?} J/m^2, band width {:?} m",
                damage.tensile_strength, damage.fracture_energy, damage.band_width
            )?;
            writeln!(f, "mean damage: {:?}", damage.mean_damage)?;
            writeln!(f, "broken fraction: {:?}", damage.broken_fraction)?;
            writeln!(f, "dissipated energy: {:?} J", damage.dissipated)?;
            writeln!(f, "released energy: {:?} J", damage.released)?;
            writeln!(f, "stored elastic energy: {:?} J", damage.elastic_energy)?;
            writeln!(
                f,
                "peak mean axial stress: {:?} Pa",
                damage.peak_axial_stress
            )?;
            writeln!(f, "mean axial stress: {:?} Pa", damage.mean_axial_stress)?;
        }
        if let Some(combined) = &mpm.plastic_damage {
            writeln!(
                f,
                "plastic-damage: J2 yield stress {:?} Pa, hardening {:?} Pa, scalar tensile strength {:?} Pa, fracture energy {:?} J/m^2, band width {:?} m",
                combined.yield_stress,
                combined.hardening,
                combined.tensile_strength,
                combined.fracture_energy,
                combined.band_width
            )?;
            writeln!(
                f,
                "peak mean von Mises stress: {:?} Pa",
                combined.peak_mean_equivalent_stress
            )?;
            writeln!(
                f,
                "peak mean axial stress: {:?} Pa",
                combined.peak_axial_stress
            )?;
            writeln!(
                f,
                "mean von Mises stress: {:?} Pa",
                combined.mean_equivalent_stress
            )?;
            writeln!(f, "mean plastic strain: {:?}", combined.mean_plastic_strain)?;
            writeln!(f, "max plastic strain: {:?}", combined.max_plastic_strain)?;
            writeln!(f, "mean damage: {:?}", combined.mean_damage)?;
            writeln!(f, "broken fraction: {:?}", combined.broken_fraction)?;
            writeln!(
                f,
                "plastic dissipation: {:?} J",
                combined.plastic_dissipation
            )?;
            writeln!(f, "damage dissipation: {:?} J", combined.damage_dissipation)?;
            writeln!(f, "dissipated energy: {:?} J", combined.dissipated)?;
            writeln!(f, "stored elastic energy: {:?} J", combined.elastic_energy)?;
            writeln!(f, "mean axial stress: {:?} Pa", combined.mean_axial_stress)?;
        }
        if let Some(coupling) = &mpm.coupling {
            let fluid_name = config
                .fluid
                .as_ref()
                .map_or("unknown", |fluid| fluid.name.as_str());
            writeln!(
                f,
                "fluid coupling: {} (rho {:?} kg/m^3, mu {:?} Pa*s), effective radius {:?} m",
                fluid_name,
                coupling.fluid_density,
                coupling.dynamic_viscosity,
                coupling.effective_radius
            )?;
            writeln!(f, "terminal velocity: {:?} m/s", coupling.terminal_velocity)?;
            writeln!(
                f,
                "Stokes terminal velocity: {:?} m/s",
                coupling.stokes_velocity
            )?;
            writeln!(
                f,
                "Reynolds number: {:?} (Schiller-Naumann factor {:?})",
                coupling.reynolds, coupling.schiller_naumann
            )?;
            writeln!(
                f,
                "Schiller-Naumann terminal velocity: {:?} m/s (relative error {:?}%)",
                coupling.corrected_velocity,
                100.0 * coupling.velocity_error
            )?;
            writeln!(
                f,
                "momentum residual: {:?} (relative; worst |div v| = {:?} 1/s)",
                coupling.momentum_residual, coupling.worst_divergence
            )?;
            writeln!(
                f,
                "pressure solve: up to {} CG iterations",
                coupling.pressure_iterations
            )?;
        } else if mpm.damage.is_some() || mpm.plastic_damage.is_some() {
            writeln!(f, "not coupled: fluid flow; scalar damage integrated")?;
        } else {
            writeln!(
                f,
                "not coupled: fluid flow; damage is off unless a damage declaration is integrated"
            )?;
        }
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
    fn fmt_thermal3d(&self, f: &mut fmt::Formatter<'_>, config: &Thermal3DConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        fmt_grid_3d(f, &config.grid)?;
        writeln!(f, "backend: {}", outcome.backend)?;
        if let Some(surrogate) = &outcome.surrogate {
            fmt_surrogate(f, surrogate)?;
        }
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            conservation.mass_drift,
            conservation.mass_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            conservation.energy_drift,
            conservation.energy_drift_relative()
        )?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_thermal(&self, f: &mut fmt::Formatter<'_>, config: &ThermalConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        fmt_grid_2d(f, &config.grid)?;
        writeln!(f, "backend: {}", outcome.backend)?;
        if let Some(surrogate) = &outcome.surrogate {
            fmt_surrogate(f, surrogate)?;
        }
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            conservation.mass_drift,
            conservation.mass_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            conservation.energy_drift,
            conservation.energy_drift_relative()
        )?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_channel(&self, f: &mut fmt::Formatter<'_>, config: &ChannelConfig) -> fmt::Result {
        let outcome = self.outcome;
        let channel = outcome
            .channel
            .expect("an open channel run has channel figures");
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.dx()
        )?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "inflow velocity: {:?} m/s", config.inflow)?;
        writeln!(f, "max velocity: {:?} m/s", channel.max_velocity)?;
        writeln!(f, "mean outlet velocity: {:?} m/s", channel.centreline_mean)?;
        writeln!(
            f,
            "Poiseuille L2 error: {:?} (percent; near-outlet profile against the analytic parabola)",
            100.0 * channel.poiseuille_error
        )?;
        writeln!(
            f,
            "pressure CG iterations per step: mean {:?}, max {}",
            channel.mean_pressure_iterations, channel.max_pressure_iterations
        )?;
        writeln!(
            f,
            "max |div v| after projection: {:?} 1/s",
            channel.max_divergence
        )?;
        writeln!(f, "inlet flux: {:?} m^2/s", channel.inlet_flux)?;
        writeln!(f, "outlet flux: {:?} m^2/s", channel.outlet_flux)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_flow(&self, f: &mut fmt::Formatter<'_>, config: &FlowThermalConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        let flow = outcome.flow.expect("a coupled run has flow figures");
        fmt_grid_2d(f, &config.grid)?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "operator split: {FLOW_SPLIT}")?;
        writeln!(f, "max velocity: {:?} m/s", flow.max_velocity)?;
        writeln!(
            f,
            "mean upward velocity above sphere: {:?} m/s ({} cells; column mean over |x - x_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)",
            flow.mean_upward_velocity, flow.plume_cells
        )?;
        writeln!(
            f,
            "peak upward velocity above sphere: {:?} m/s ({:.2} R off the axis)",
            flow.plume_peak_velocity,
            flow.plume_peak_offset / config.sphere_radius
        )?;
        writeln!(
            f,
            "return flow at the column edge: {:?} m/s (mean over |x - x_c| >= 1.5R at the peak's height)",
            flow.plume_edge_velocity
        )?;
        writeln!(
            f,
            "pressure CG iterations per step: mean {:?}, max {}",
            flow.mean_pressure_iterations, flow.max_pressure_iterations
        )?;
        writeln!(
            f,
            "max |div v| after projection: {:?} 1/s",
            flow.max_divergence
        )?;
        writeln!(f, "max slip speed on body: {:?} m/s", flow.max_slip_speed)?;
        writeln!(
            f,
            "body centre: ({:?}, {:?}) m",
            flow.body_position[0], flow.body_position[1]
        )?;
        writeln!(
            f,
            "body velocity: ({:?}, {:?}) m/s",
            flow.body_velocity[0], flow.body_velocity[1]
        )?;
        writeln!(
            f,
            "body net force: ({:?}, {:?}) N",
            flow.body_force[0], flow.body_force[1]
        )?;
        if let (Some(traction), Some(force)) = (flow.body_traction, flow.body_traction_force) {
            writeln!(
                f,
                "declared interface traction: ({:?}, {:?}) Pa",
                traction[0], traction[1]
            )?;
            writeln!(
                f,
                "declared interface traction force: ({:?}, {:?}) N",
                force[0], force[1]
            )?;
        }
        writeln!(f, "body torque about centre: {:?} N*m", flow.body_torque)?;
        writeln!(
            f,
            "body angular velocity: {:?} rad/s",
            flow.body_angular_velocity
        )?;
        writeln!(f, "body angle: {:?} rad", flow.body_angle)?;
        writeln!(f, "body distance travelled: {:?} m", flow.body_travel)?;
        if flow.body_travel > 0.0 {
            writeln!(
                f,
                "remap energy residual: {:?} J",
                flow.remap.residual.value()
            )?;
            writeln!(
                f,
                "cell volume weights (solid, fluid): {:?}, {:?}",
                flow.remap.solid_weight(),
                flow.remap.fluid_weight()
            )?;
        }
        writeln!(
            f,
            "momentum residual: {:?} (worst, body + fluid, relative, per step)",
            flow.momentum_residual
        )?;
        writeln!(
            f,
            "angular momentum residual: {:?} (worst, body + fluid, relative, per step)",
            flow.angular_momentum_residual
        )?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            conservation.mass_drift,
            conservation.mass_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            conservation.energy_drift,
            conservation.energy_drift_relative()
        )?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_flow3d(&self, f: &mut fmt::Formatter<'_>, config: &FlowThermal3DConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        let flow = outcome.flow3d.expect("a coupled 3D run has flow figures");
        fmt_grid_3d(f, &config.grid)?;
        writeln!(f, "backend: {}", outcome.backend)?;
        if let Some(surrogate) = &outcome.surrogate {
            fmt_surrogate(f, surrogate)?;
        }
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "operator split: {FLOW_SPLIT}")?;
        writeln!(f, "max velocity: {:?} m/s", flow.max_velocity)?;
        writeln!(
            f,
            "mean upward velocity above sphere: {:?} m/s ({} cells; column mean over |x - x_c| < 2R, |z - z_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)",
            flow.mean_upward_velocity, flow.plume_cells
        )?;
        writeln!(
            f,
            "peak upward velocity above sphere: {:?} m/s ({:.2} R off the axis)",
            flow.plume_peak_velocity,
            flow.plume_peak_offset / config.sphere_radius
        )?;
        writeln!(
            f,
            "return flow at the column edge: {:?} m/s (mean over |x - x_c|, |z - z_c| >= 1.5R at the peak's height)",
            flow.plume_edge_velocity
        )?;
        writeln!(
            f,
            "pressure CG iterations per step: mean {:?}, max {}",
            flow.mean_pressure_iterations, flow.max_pressure_iterations
        )?;
        writeln!(
            f,
            "max |div v| after projection: {:?} 1/s",
            flow.max_divergence
        )?;
        writeln!(f, "max slip speed on body: {:?} m/s", flow.max_slip_speed)?;
        writeln!(
            f,
            "body centre: ({:?}, {:?}, {:?}) m{}",
            flow.body_position[0],
            flow.body_position[1],
            flow.body_position[2],
            if flow.body_held {
                " (held; declare `gravity`, `vel` or `omega` to release translation and rotation)"
            } else {
                ""
            }
        )?;
        writeln!(
            f,
            "body velocity: ({:?}, {:?}, {:?}) m/s",
            flow.body_velocity[0], flow.body_velocity[1], flow.body_velocity[2]
        )?;
        writeln!(
            f,
            "body net force: ({:?}, {:?}, {:?}) N",
            flow.body_force[0], flow.body_force[1], flow.body_force[2]
        )?;
        if let (Some(traction), Some(force)) = (flow.body_traction, flow.body_traction_force) {
            writeln!(
                f,
                "declared interface traction: ({:?}, {:?}, {:?}) Pa",
                traction[0], traction[1], traction[2]
            )?;
            writeln!(
                f,
                "declared interface traction force: ({:?}, {:?}, {:?}) N",
                force[0], force[1], force[2]
            )?;
        }
        writeln!(
            f,
            "body angular velocity: ({:?}, {:?}, {:?}) rad/s",
            flow.body_angular_velocity[0],
            flow.body_angular_velocity[1],
            flow.body_angular_velocity[2]
        )?;
        writeln!(
            f,
            "body torque: ({:?}, {:?}, {:?}) N·m",
            flow.body_torque[0], flow.body_torque[1], flow.body_torque[2]
        )?;
        writeln!(f, "body distance travelled: {:?} m", flow.body_travel)?;
        if flow.body_travel > 0.0 {
            writeln!(
                f,
                "remap energy residual: {:?} J",
                flow.remap.residual.value()
            )?;
            writeln!(
                f,
                "cell volume weights (solid, fluid): {:?}, {:?}",
                flow.remap.solid_weight(),
                flow.remap.fluid_weight()
            )?;
        }
        writeln!(
            f,
            "body + fluid momentum residual: {:?} (relative)",
            flow.momentum_residual
        )?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            conservation.mass_drift,
            conservation.mass_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            conservation.energy_drift,
            conservation.energy_drift_relative()
        )?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_reaction(&self, f: &mut fmt::Formatter<'_>, config: &ReactionConfig) -> fmt::Result {
        let outcome = self.outcome;
        let oxygen = outcome
            .reaction
            .as_ref()
            .expect("a reaction run has oxygen figures");
        fmt_grid_2d(f, &config.grid)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "steady-state warm-up steps: {}", oxygen.warmup_steps)?;
        writeln!(f, "O2 total before: {:?} mol", oxygen.o2_initial)?;
        writeln!(f, "O2 total after: {:?} mol", oxygen.o2_final)?;
        writeln!(f, "O2 supplied through wall: {:?} mol", oxygen.supplied)?;
        writeln!(f, "O2 consumed by respiration: {:?} mol", oxygen.consumed)?;
        writeln!(f, "O2 wall flux: {:?} mol/(m² s)", oxygen.wall_flux)?;
        writeln!(
            f,
            "O2 conservation residual: {:?} mol (relative {:?})",
            oxygen.balance, oxygen.balance_relative
        )?;
        writeln!(f, "min tissue O2: {:?} mol/m³", oxygen.min_tissue)?;
        writeln!(f, "mean tissue O2: {:?} mol/m³", oxygen.mean_tissue)?;
        match oxygen.analytic_depth {
            Some(lambda) => writeln!(
                f,
                "penetration depth: {:?} m (analytic lambda {:?} m)",
                oxygen.penetration_depth, lambda
            )?,
            None => writeln!(f, "penetration depth: {:?} m", oxygen.penetration_depth)?,
        }
        let mut participating = vec![false; config.network.species_count()];
        for reaction in config.network.reactions() {
            for &(species, _) in reaction.net() {
                participating[species] = true;
            }
        }
        for (index, name) in oxygen.species_names.iter().enumerate() {
            if index == config.substrate || !participating[index] {
                continue;
            }
            writeln!(f, "{name} total: {:?} mol", oxygen.species_totals[index])?;
        }
        writeln!(
            f,
            "stoichiometry: {}",
            if oxygen.stoichiometry_balanced {
                format!(
                    "atoms balance across {} reaction(s)",
                    config.network.reactions().len()
                )
            } else {
                "elements do not balance across the reaction network".to_string()
            }
        )?;
        for element in &oxygen.elements {
            writeln!(
                f,
                "element {}: before {:?} mol, after {:?} mol \
                 (supplied {:?} mol, relative drift {:?})",
                element.element,
                element.before,
                element.after,
                element.supplied,
                element.relative_drift
            )?;
        }
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }

    fn fmt_reaction_spatial3d(
        &self,
        f: &mut fmt::Formatter<'_>,
        config: &ReactionSpatial3DConfig,
    ) -> fmt::Result {
        let outcome = self.outcome;
        let spatial = outcome
            .reaction_spatial3d
            .as_ref()
            .expect("a spatial 3D reaction run has oxygen figures");
        let grid = &config.grid;
        writeln!(
            f,
            "grid: {} x {} x {} cells ({:?} m per cell)",
            grid.cells_x(),
            grid.cells_y(),
            grid.cells_z(),
            grid.spacing()
        )?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "spatial engine: {}", spatial.engine.label())?;
        match spatial.engine {
            SpatialEngine::Exact => writeln!(
                f,
                "spatial solver: spatial3d continuum bridge (threshold 1 molecule)"
            )?,
            SpatialEngine::Tau => writeln!(
                f,
                "spatial solver: spatial3d tau-leaping (all cells stochastic)"
            )?,
        }
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "steady-state warm-up steps: {}", spatial.warmup_steps)?;
        if !spatial.warmup_converged {
            writeln!(f, "steady-state warm-up: the profile did not settle")?;
        }
        writeln!(f, "O2 molecules before: {}", spatial.before)?;
        writeln!(f, "O2 inflow through wall: {} molecules", spatial.inflow)?;
        writeln!(f, "O2 outflow through wall: {} molecules", spatial.outflow)?;
        writeln!(
            f,
            "O2 consumed by respiration: {} molecules",
            spatial.consumed
        )?;
        writeln!(f, "O2 molecules after: {}", spatial.after)?;
        let residual = i128::from(spatial.before) + i128::from(spatial.inflow)
            - i128::from(spatial.after)
            - i128::from(spatial.outflow)
            - i128::from(spatial.consumed);
        writeln!(
            f,
            "O2 integer balance: before + inflow - outflow - consumed - after = {} (exact: {})",
            residual, spatial.ledger_exact
        )?;
        writeln!(f, "O2 wall flux: {:?} mol/(m² s)", spatial.wall_flux)?;
        writeln!(f, "min tissue O2: {:?} mol/m³", spatial.min_tissue)?;
        writeln!(f, "mean tissue O2: {:?} mol/m³", spatial.mean_tissue)?;
        match spatial.analytic_depth {
            Some(lambda) => writeln!(
                f,
                "diffusion length: {:?} m (analytic lambda {:?} m, error {:.2}%)",
                spatial.diffusion_length,
                lambda,
                100.0 * spatial.diffusion_error
            )?,
            None => writeln!(f, "diffusion length: {:?} m", spatial.diffusion_length)?,
        }
        writeln!(
            f,
            "stoichiometry: {}",
            if spatial.stoichiometry_balanced {
                format!(
                    "atoms balance across {} reaction(s)",
                    config.network.reactions().len()
                )
            } else {
                "elements do not balance across the reaction network".to_string()
            }
        )?;
        for element in &spatial.elements {
            writeln!(
                f,
                "element {}: before {:?} mol, after {:?} mol \
                 (supplied {:?} mol, relative drift {:?})",
                element.element,
                element.before,
                element.after,
                element.supplied,
                element.relative_drift
            )?;
        }
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// An `--amr` run report as the text the CLI prints.
pub struct AmrReport<'a> {
    pub outcome: &'a AmrOutcome,
    pub config: &'a ThermalConfig,
}

impl fmt::Display for AmrReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let report = &self.outcome.report;
        fmt_grid_2d(f, &self.config.grid)?;
        writeln!(f, "backend: {}", self.outcome.backend)?;
        writeln!(f, "steps: {}", report.intervals)?;
        writeln!(f, "simulated seconds: {:?}", self.outcome.simulated_seconds)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            report.mass_drift(),
            report.mass_drift_relative()
        )?;
        writeln!(f, "net boundary heat: {:?} J", report.boundary_heat)?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            report.energy_drift(),
            report.energy_drift_relative()
        )?;
        writeln!(
            f,
            "amr bricks: {} ({} x {} base bricks, up to level {})",
            report.bricks,
            self.outcome.bricks_xy[0],
            self.outcome.bricks_xy[1],
            self.outcome.max_level
        )?;
        writeln!(f, "amr splits: {}", report.splits)?;
        writeln!(f, "amr merges: {}", report.merges)?;
        writeln!(f, "amr cells per level: {:?}", report.cells_per_level)?;
        writeln!(
            f,
            "amr register residual: {:?} (relative {:?})",
            report.register_residual.abs(),
            report.register_residual_relative().abs()
        )?;
        writeln!(
            f,
            "amr register traffic: {:?} (peak pending {:?})",
            report.register_traffic, report.peak_pending
        )?;
        writeln!(f, "note: {AMR_NOTE}")?;
        write!(f, "elapsed: {:?} s", self.outcome.elapsed.as_secs_f64())
    }
}

/// The same `--amr` report as one JSON object.
pub fn amr_to_json(outcome: &AmrOutcome, config: &ThermalConfig) -> String {
    let report = &outcome.report;
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&outcome.backend)
    ));
    out.push_str(&format!("  \"steps\": {},\n", report.intervals));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(report.mass_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(report.mass_drift_relative())
    ));
    out.push_str(&format!(
        "  \"boundary_heat\": {},\n",
        json_number(report.boundary_heat)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(report.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(report.energy_drift_relative())
    ));
    out.push_str(&grid_json_2d(&config.grid));
    out.push_str("  \"amr\": {\n");
    out.push_str(&format!("    \"bricks\": {},\n", report.bricks));
    out.push_str(&format!(
        "    \"base_bricks_xy\": [{}, {}],\n",
        outcome.bricks_xy[0], outcome.bricks_xy[1]
    ));
    out.push_str(&format!("    \"max_level\": {},\n", outcome.max_level));
    out.push_str(&format!("    \"intervals\": {},\n", report.intervals));
    out.push_str(&format!(
        "    \"dt\": {},\n",
        json_number(outcome.coarse_dt)
    ));
    out.push_str(&format!("    \"splits\": {},\n", report.splits));
    out.push_str(&format!("    \"merges\": {},\n", report.merges));
    out.push_str(&format!(
        "    \"cells_per_level\": {:?},\n",
        report.cells_per_level
    ));
    out.push_str(&format!(
        "    \"register_residual\": {},\n",
        json_number(report.register_residual.abs())
    ));
    out.push_str(&format!(
        "    \"register_residual_relative\": {},\n",
        json_number(report.register_residual_relative().abs())
    ));
    out.push_str(&format!(
        "    \"register_traffic\": {},\n",
        json_number(report.register_traffic)
    ));
    out.push_str(&format!(
        "    \"peak_pending\": {},\n",
        json_number(report.peak_pending)
    ));
    out.push_str(&format!(
        "    \"diffusivity\": {},\n",
        json_number(outcome.diffusivity)
    ));
    out.push_str(&format!(
        "    \"capacity\": {},\n",
        json_number(outcome.capacity)
    ));
    out.push_str(&format!("    \"note\": {}\n", json_string(AMR_NOTE)));
    out.push_str("  }\n}\n");
    out
}

/// A 3D `--amr` run report as the text the CLI prints.
pub struct Amr3dReport<'a> {
    pub outcome: &'a Amr3dOutcome,
    pub config: &'a Thermal3DConfig,
}

impl fmt::Display for Amr3dReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let report = &self.outcome.report;
        fmt_grid_3d(f, &self.config.grid)?;
        writeln!(f, "backend: {}", self.outcome.backend)?;
        writeln!(f, "steps: {}", report.intervals)?;
        writeln!(f, "simulated seconds: {:?}", self.outcome.simulated_seconds)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            report.mass_drift(),
            report.mass_drift_relative()
        )?;
        writeln!(f, "net boundary heat: {:?} J", report.boundary_heat)?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            report.energy_drift(),
            report.energy_drift_relative()
        )?;
        writeln!(
            f,
            "amr bricks: {} ({} x {} x {} base bricks, up to level {})",
            report.bricks,
            self.outcome.bricks_xyz[0],
            self.outcome.bricks_xyz[1],
            self.outcome.bricks_xyz[2],
            self.outcome.max_level
        )?;
        writeln!(f, "amr splits: {}", report.splits)?;
        writeln!(f, "amr merges: {}", report.merges)?;
        writeln!(f, "amr cells per level: {:?}", report.cells_per_level)?;
        writeln!(
            f,
            "amr register residual: {:?} (relative {:?})",
            report.register_residual.abs(),
            report.register_residual_relative().abs()
        )?;
        writeln!(
            f,
            "amr register traffic: {:?} (peak pending {:?})",
            report.register_traffic, report.peak_pending
        )?;
        writeln!(f, "note: {AMR_NOTE}")?;
        write!(f, "elapsed: {:?} s", self.outcome.elapsed.as_secs_f64())
    }
}

/// The same 3D `--amr` report as one JSON object.
pub fn amr3d_to_json(outcome: &Amr3dOutcome, config: &Thermal3DConfig) -> String {
    let report = &outcome.report;
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&outcome.backend)
    ));
    out.push_str(&format!("  \"steps\": {},\n", report.intervals));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(report.mass_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(report.mass_drift_relative())
    ));
    out.push_str(&format!(
        "  \"boundary_heat\": {},\n",
        json_number(report.boundary_heat)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(report.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(report.energy_drift_relative())
    ));
    out.push_str(&grid_json_3d(&config.grid, true));
    out.push_str("  \"amr\": {\n");
    out.push_str(&format!("    \"bricks\": {},\n", report.bricks));
    out.push_str(&format!(
        "    \"base_bricks_xyz\": [{}, {}, {}],\n",
        outcome.bricks_xyz[0], outcome.bricks_xyz[1], outcome.bricks_xyz[2]
    ));
    out.push_str(&format!("    \"max_level\": {},\n", outcome.max_level));
    out.push_str(&format!("    \"intervals\": {},\n", report.intervals));
    out.push_str(&format!(
        "    \"dt\": {},\n",
        json_number(outcome.coarse_dt)
    ));
    out.push_str(&format!("    \"splits\": {},\n", report.splits));
    out.push_str(&format!("    \"merges\": {},\n", report.merges));
    out.push_str(&format!(
        "    \"cells_per_level\": {:?},\n",
        report.cells_per_level
    ));
    out.push_str(&format!(
        "    \"register_residual\": {},\n",
        json_number(report.register_residual.abs())
    ));
    out.push_str(&format!(
        "    \"register_residual_relative\": {},\n",
        json_number(report.register_residual_relative().abs())
    ));
    out.push_str(&format!(
        "    \"register_traffic\": {},\n",
        json_number(report.register_traffic)
    ));
    out.push_str(&format!(
        "    \"peak_pending\": {},\n",
        json_number(report.peak_pending)
    ));
    out.push_str(&format!(
        "    \"diffusivity\": {},\n",
        json_number(outcome.diffusivity)
    ));
    out.push_str(&format!(
        "    \"capacity\": {},\n",
        json_number(outcome.capacity)
    ));
    out.push_str(&format!("    \"note\": {}\n", json_string(AMR_NOTE)));
    out.push_str("  }\n}\n");
    out
}

/// A `--tiles` run report as the text the CLI prints.
pub struct TiledReport<'a> {
    pub outcome: &'a TiledOutcome,
    pub config: &'a ThermalConfig,
}

impl fmt::Display for TiledReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let report = &self.outcome.report;
        let levels = report.level_distribution();
        fmt_grid_2d(f, &self.config.grid)?;
        writeln!(f, "backend: cpu (tiled)")?;
        writeln!(f, "steps: {}", report.intervals)?;
        writeln!(f, "simulated seconds: {:?}", self.outcome.simulated_seconds)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            report.scalar_drift(),
            report.scalar_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            report.energy_drift(),
            report.energy_drift_relative()
        )?;
        writeln!(f, "note: {THERMAL_INTEGRAL_NOTE}")?;
        writeln!(
            f,
            "bricks: {} ({} x {} of {} x {} cells, level {})",
            report.bricks,
            report.bricks_xy[0],
            report.bricks_xy[1],
            report.brick_side,
            report.brick_side,
            report.level
        )?;
        writeln!(
            f,
            "level distribution: fine {:.1}% / coarse {:.1}% / asleep {:.1}%",
            levels[0] * 100.0,
            levels[1] * 100.0,
            levels[2] * 100.0
        )?;
        writeln!(
            f,
            "brick-steps: fine {}, coarse {}, skipped {} (coarse is intervals, not substeps)",
            report.steps.fine_brick_steps,
            report.steps.coarse_brick_steps,
            report.steps.skipped_brick_steps
        )?;
        writeln!(
            f,
            "skipped brick-steps: {}",
            report.steps.skipped_brick_steps
        )?;
        writeln!(
            f,
            "peak fine/coarse/asleep bricks: {}/{}/{}, sleeps {}, wakes {}",
            report.max_fine_bricks,
            report.max_coarse_bricks,
            report.max_asleep_bricks,
            report.sleeps,
            report.wakes
        )?;
        writeln!(f, "tiling: {TILING_NOTE}")?;
        write!(f, "elapsed: {:?} s", self.outcome.elapsed.as_secs_f64())
    }
}

/// The same tiled report as one JSON object.
pub fn tiled_to_json(outcome: &TiledOutcome, config: &ThermalConfig) -> String {
    let report = &outcome.report;
    let levels = report.level_distribution();
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (tiled)\",\n");
    out.push_str(&format!("  \"steps\": {},\n", report.intervals));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(report.scalar_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(report.scalar_drift_relative())
    ));
    out.push_str(&format!(
        "  \"thermal_integral_note\": {},\n",
        json_string(THERMAL_INTEGRAL_NOTE)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(report.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(report.energy_drift_relative())
    ));
    out.push_str(&grid_json_2d(&config.grid));
    out.push_str("  \"tiling\": {\n");
    out.push_str(&format!("    \"bricks\": {},\n", report.bricks));
    out.push_str(&format!(
        "    \"bricks_xy\": [{}, {}],\n",
        report.bricks_xy[0], report.bricks_xy[1]
    ));
    out.push_str(&format!("    \"brick_side\": {},\n", report.brick_side));
    out.push_str(&format!("    \"level\": {},\n", report.level));
    out.push_str(&format!("    \"intervals\": {},\n", report.intervals));
    out.push_str(&format!("    \"dt\": {},\n", json_number(report.dt)));
    out.push_str(&format!(
        "    \"fine_brick_steps\": {},\n",
        report.steps.fine_brick_steps
    ));
    out.push_str(&format!(
        "    \"coarse_brick_steps\": {},\n",
        report.steps.coarse_brick_steps
    ));
    out.push_str(&format!(
        "    \"skipped_brick_steps\": {},\n",
        report.steps.skipped_brick_steps
    ));
    out.push_str(&format!(
        "    \"level_distribution\": {{\"fine\": {}, \"coarse\": {}, \"asleep\": {}}},\n",
        json_number(levels[0]),
        json_number(levels[1]),
        json_number(levels[2])
    ));
    out.push_str(&format!(
        "    \"max_fine_bricks\": {},\n",
        report.max_fine_bricks
    ));
    out.push_str(&format!(
        "    \"max_coarse_bricks\": {},\n",
        report.max_coarse_bricks
    ));
    out.push_str(&format!(
        "    \"max_asleep_bricks\": {},\n",
        report.max_asleep_bricks
    ));
    out.push_str(&format!("    \"sleeps\": {},\n", report.sleeps));
    out.push_str(&format!("    \"wakes\": {},\n", report.wakes));
    out.push_str(&format!(
        "    \"elapsed_seconds\": {},\n",
        json_number(report.elapsed.as_secs_f64())
    ));
    out.push_str(&format!("    \"note\": {}\n", json_string(TILING_NOTE)));
    out.push_str("  }\n}\n");
    out
}

/// Honest statement about what the 2D GPU tiled driver runs on the device.
pub const TILING_GPU_NOTE: &str = "the 2D brick decomposition steps on the device \
     with a device-side halo gather; every brick advances together, so brick-level \
     sleeping and skipped brick-steps stay on the CPU tiled path";

/// A 2D GPU `--tiles` run report as the text the CLI prints.
pub struct TiledGpuReport<'a> {
    pub outcome: &'a TiledGpuOutcome,
    pub config: &'a ThermalConfig,
}

impl fmt::Display for TiledGpuReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: {} (tiled)", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            outcome.scalar_drift(),
            outcome.scalar_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            outcome.energy_drift(),
            outcome.energy_drift_relative()
        )?;
        writeln!(f, "note: {THERMAL_INTEGRAL_NOTE}")?;
        writeln!(
            f,
            "bricks: {} ({} x {} of {} x {} cells)",
            outcome.bricks_xy[0] * outcome.bricks_xy[1],
            outcome.bricks_xy[0],
            outcome.bricks_xy[1],
            outcome.brick_extents[0],
            outcome.brick_extents[1]
        )?;
        let total = outcome.fine_cells + outcome.coarse_cells;
        let fine_share = if total == 0 {
            0.0
        } else {
            outcome.fine_cells as f64 / total as f64
        };
        let coarse_share = if total == 0 {
            0.0
        } else {
            outcome.coarse_cells as f64 / total as f64
        };
        writeln!(
            f,
            "cell buckets: fine {:.1}% / coarse {:.1}%",
            fine_share * 100.0,
            coarse_share * 100.0
        )?;
        writeln!(f, "dispatches per step: {}", outcome.dispatches_per_step)?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        writeln!(f, "tiling: {TILING_GPU_NOTE}")?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// The 2D GPU `--tiles` report as one JSON object.
pub fn tiled_gpu_to_json(outcome: &TiledGpuOutcome, config: &ThermalConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&format!("{} (tiled)", outcome.backend))
    ));
    out.push_str(&format!("  \"steps\": {},\n", outcome.steps));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(outcome.scalar_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(outcome.scalar_drift_relative())
    ));
    out.push_str(&format!(
        "  \"thermal_integral_note\": {},\n",
        json_string(THERMAL_INTEGRAL_NOTE)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(outcome.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(outcome.energy_drift_relative())
    ));
    out.push_str(&format!(
        "  \"sphere_mean_temperature\": {},\n",
        json_number(outcome.sphere_mean)
    ));
    out.push_str(&format!(
        "  \"water_mean_temperature\": {},\n",
        json_number(outcome.water_mean)
    ));
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
        outcome.grid[0],
        outcome.grid[1],
        json_number(config.grid.dx())
    ));
    out.push_str("  \"tiling\": {\n");
    out.push_str(&format!(
        "    \"bricks\": {},\n",
        outcome.bricks_xy[0] * outcome.bricks_xy[1]
    ));
    out.push_str(&format!(
        "    \"bricks_xy\": [{}, {}],\n",
        outcome.bricks_xy[0], outcome.bricks_xy[1]
    ));
    out.push_str(&format!(
        "    \"brick_extents\": [{}, {}],\n",
        outcome.brick_extents[0], outcome.brick_extents[1]
    ));
    out.push_str(&format!("    \"steps\": {},\n", outcome.steps));
    out.push_str(&format!("    \"dt\": {},\n", json_number(outcome.dt)));
    out.push_str(&format!("    \"fine_cells\": {},\n", outcome.fine_cells));
    out.push_str(&format!(
        "    \"coarse_cells\": {},\n",
        outcome.coarse_cells
    ));
    out.push_str(&format!(
        "    \"dispatches_per_step\": {},\n",
        outcome.dispatches_per_step
    ));
    out.push_str(&format!(
        "    \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str(&format!("    \"note\": {}\n", json_string(TILING_GPU_NOTE)));
    out.push_str("  }\n}\n");
    out
}

/// Honest statement about what the 3D GPU tiled driver runs on the device.
pub const TILING_3D_GPU_NOTE: &str = "the 3D brick decomposition steps on the device \
     with a device-side halo gather; every brick advances together, so brick-level \
     sleeping and skipped brick-steps stay on the CPU tiled path";

/// A 3D GPU `--tiles` run report as the text the CLI prints.
pub struct Tiled3dGpuReport<'a> {
    pub outcome: &'a Tiled3dGpuOutcome,
    pub config: &'a Thermal3DConfig,
}

impl fmt::Display for Tiled3dGpuReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.nz(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: {} (tiled)", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            outcome.scalar_drift(),
            outcome.scalar_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            outcome.energy_drift(),
            outcome.energy_drift_relative()
        )?;
        writeln!(f, "note: {THERMAL_INTEGRAL_NOTE}")?;
        writeln!(
            f,
            "bricks: {} ({} x {} x {} of {} x {} x {} cells)",
            outcome.bricks_xyz[0] * outcome.bricks_xyz[1] * outcome.bricks_xyz[2],
            outcome.bricks_xyz[0],
            outcome.bricks_xyz[1],
            outcome.bricks_xyz[2],
            outcome.brick_extents[0],
            outcome.brick_extents[1],
            outcome.brick_extents[2]
        )?;
        writeln!(f, "dispatches per step: {}", outcome.dispatches_per_step)?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        writeln!(f, "tiling: {TILING_3D_GPU_NOTE}")?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// The 3D GPU `--tiles` report as one JSON object.
pub fn tiled3d_gpu_to_json(outcome: &Tiled3dGpuOutcome, config: &Thermal3DConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&format!("{} (tiled)", outcome.backend))
    ));
    out.push_str(&format!("  \"steps\": {},\n", outcome.steps));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(outcome.scalar_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(outcome.scalar_drift_relative())
    ));
    out.push_str(&format!(
        "  \"thermal_integral_note\": {},\n",
        json_string(THERMAL_INTEGRAL_NOTE)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(outcome.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(outcome.energy_drift_relative())
    ));
    out.push_str(&format!(
        "  \"sphere_mean_temperature\": {},\n",
        json_number(outcome.sphere_mean)
    ));
    out.push_str(&format!(
        "  \"water_mean_temperature\": {},\n",
        json_number(outcome.water_mean)
    ));
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}}},\n",
        outcome.grid[0],
        outcome.grid[1],
        outcome.grid[2],
        json_number(config.grid.dx())
    ));
    out.push_str("  \"tiling\": {\n");
    out.push_str(&format!(
        "    \"bricks\": {},\n",
        outcome.bricks_xyz[0] * outcome.bricks_xyz[1] * outcome.bricks_xyz[2]
    ));
    out.push_str(&format!(
        "    \"bricks_xyz\": [{}, {}, {}],\n",
        outcome.bricks_xyz[0], outcome.bricks_xyz[1], outcome.bricks_xyz[2]
    ));
    out.push_str(&format!(
        "    \"brick_extents\": [{}, {}, {}],\n",
        outcome.brick_extents[0], outcome.brick_extents[1], outcome.brick_extents[2]
    ));
    out.push_str(&format!("    \"steps\": {},\n", outcome.steps));
    out.push_str(&format!("    \"dt\": {},\n", json_number(outcome.dt)));
    out.push_str(&format!(
        "    \"dispatches_per_step\": {},\n",
        outcome.dispatches_per_step
    ));
    out.push_str(&format!(
        "    \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str(&format!(
        "    \"note\": {}\n",
        json_string(TILING_3D_GPU_NOTE)
    ));
    out.push_str("  }\n}\n");
    out
}

/// A 3D `--tiles` run report as the text the CLI prints.
pub struct Tiled3dReport<'a> {
    pub outcome: &'a Tiled3dOutcome,
    pub config: &'a Thermal3DConfig,
}

impl fmt::Display for Tiled3dReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let report = &self.outcome.report;
        let levels = report.level_distribution();
        fmt_grid_3d(f, &self.config.grid)?;
        writeln!(f, "backend: cpu (tiled)")?;
        writeln!(f, "steps: {}", report.intervals)?;
        writeln!(f, "simulated seconds: {:?}", self.outcome.simulated_seconds)?;
        writeln!(f, "mass drift: 0.0 (relative 0.0)")?;
        writeln!(
            f,
            "temperature integral drift: {:?} (relative {:?})",
            report.scalar_drift(),
            report.scalar_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            report.energy_drift(),
            report.energy_drift_relative()
        )?;
        writeln!(f, "note: {THERMAL_INTEGRAL_NOTE}")?;
        writeln!(
            f,
            "bricks: {} ({} x {} x {} of {} x {} x {} cells, level {})",
            report.bricks,
            report.bricks_xyz[0],
            report.bricks_xyz[1],
            report.bricks_xyz[2],
            report.brick_side,
            report.brick_side,
            report.brick_side,
            report.level
        )?;
        writeln!(
            f,
            "level distribution: fine {:.1}% / coarse {:.1}% / asleep {:.1}%",
            levels[0] * 100.0,
            levels[1] * 100.0,
            levels[2] * 100.0
        )?;
        writeln!(
            f,
            "brick-steps: fine {}, coarse {}, skipped {} (coarse is intervals, not substeps)",
            report.steps.fine_brick_steps,
            report.steps.coarse_brick_steps,
            report.steps.skipped_brick_steps
        )?;
        writeln!(
            f,
            "skipped brick-steps: {}",
            report.steps.skipped_brick_steps
        )?;
        writeln!(
            f,
            "peak fine/coarse/asleep bricks: {}/{}/{}, sleeps {}, wakes {}",
            report.max_fine_bricks,
            report.max_coarse_bricks,
            report.max_asleep_bricks,
            report.sleeps,
            report.wakes
        )?;
        writeln!(f, "tiling: {TILING_NOTE}")?;
        write!(f, "elapsed: {:?} s", self.outcome.elapsed.as_secs_f64())
    }
}

/// The same 3D tiled report as one JSON object.
pub fn tiled3d_to_json(outcome: &Tiled3dOutcome, config: &Thermal3DConfig) -> String {
    let report = &outcome.report;
    let levels = report.level_distribution();
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (tiled)\",\n");
    out.push_str(&format!("  \"steps\": {},\n", report.intervals));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("  \"mass_drift\": 0.0,\n");
    out.push_str("  \"mass_drift_relative\": 0.0,\n");
    out.push_str(&format!(
        "  \"temperature_integral_drift\": {},\n",
        json_number(report.scalar_drift())
    ));
    out.push_str(&format!(
        "  \"temperature_integral_drift_relative\": {},\n",
        json_number(report.scalar_drift_relative())
    ));
    out.push_str(&format!(
        "  \"thermal_integral_note\": {},\n",
        json_string(THERMAL_INTEGRAL_NOTE)
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(report.energy_drift())
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(report.energy_drift_relative())
    ));
    out.push_str(&grid_json_3d(&config.grid, true));
    out.push_str("  \"tiling\": {\n");
    out.push_str(&format!("    \"bricks\": {},\n", report.bricks));
    out.push_str(&format!(
        "    \"bricks_xyz\": [{}, {}, {}],\n",
        report.bricks_xyz[0], report.bricks_xyz[1], report.bricks_xyz[2]
    ));
    out.push_str(&format!("    \"brick_side\": {},\n", report.brick_side));
    out.push_str(&format!("    \"level\": {},\n", report.level));
    out.push_str(&format!("    \"intervals\": {},\n", report.intervals));
    out.push_str(&format!("    \"dt\": {},\n", json_number(report.dt)));
    out.push_str(&format!(
        "    \"fine_brick_steps\": {},\n",
        report.steps.fine_brick_steps
    ));
    out.push_str(&format!(
        "    \"coarse_brick_steps\": {},\n",
        report.steps.coarse_brick_steps
    ));
    out.push_str(&format!(
        "    \"skipped_brick_steps\": {},\n",
        report.steps.skipped_brick_steps
    ));
    out.push_str(&format!(
        "    \"level_distribution\": {{\"fine\": {}, \"coarse\": {}, \"asleep\": {}}},\n",
        json_number(levels[0]),
        json_number(levels[1]),
        json_number(levels[2])
    ));
    out.push_str(&format!(
        "    \"max_fine_bricks\": {},\n",
        report.max_fine_bricks
    ));
    out.push_str(&format!(
        "    \"max_coarse_bricks\": {},\n",
        report.max_coarse_bricks
    ));
    out.push_str(&format!(
        "    \"max_asleep_bricks\": {},\n",
        report.max_asleep_bricks
    ));
    out.push_str(&format!("    \"sleeps\": {},\n", report.sleeps));
    out.push_str(&format!("    \"wakes\": {},\n", report.wakes));
    out.push_str(&format!(
        "    \"elapsed_seconds\": {},\n",
        json_number(report.elapsed.as_secs_f64())
    ));
    out.push_str(&format!("    \"note\": {}\n", json_string(TILING_NOTE)));
    out.push_str("  }\n}\n");
    out
}

/// The same report as one JSON object.
pub fn to_json(outcome: &Outcome, config: &Config) -> String {
    let conservation = &outcome.conservation;
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&outcome.backend)
    ));
    if let Some(surrogate) = &outcome.surrogate {
        let solver = if surrogate.ran {
            "surrogate (learned_operator)"
        } else {
            "fvm (reference finite-volume)"
        };
        out.push_str(&format!("  \"solver\": {},\n", json_string(solver)));
        out.push_str(&format!(
            "  \"surrogate_target\": {},\n",
            json_string(&surrogate.target)
        ));
        #[cfg(feature = "surrogate")]
        if let Some(regime) = surrogate.regime {
            out.push_str(&format!(
                "  \"surrogate_regime\": {},\n",
                json_string(regime.key())
            ));
        }
        if let Some(agreement) = surrogate.agreement {
            out.push_str(&format!(
                "  \"surrogate_agreement\": {},\n",
                json_number(agreement)
            ));
        }
        if let Some(audit) = &surrogate.audit {
            out.push_str(&format!(
                "  \"surrogate_audit\": {{\"steps\": {}, \"step_seconds\": {}, \
                 \"max_drift\": {}, \"max_drift_bits\": {}, \"zero_drift_steps\": {}, \
                 \"max_shift_percent_of_range\": {}, \"field_range\": {}, \
                 \"max_field_residual\": {}, \"max_abs_ratio\": {}}},\n",
                audit.steps,
                json_number(audit.step_seconds),
                json_number(audit.max_drift),
                audit.max_drift.to_bits(),
                audit.zero_drift_steps,
                json_number(audit.max_shift_percent_of_range),
                json_number(audit.field_range),
                json_number(audit.max_field_residual),
                json_number(audit.max_abs_ratio)
            ));
        }
        if let Some(fallback) = &surrogate.fallback {
            out.push_str(&format!(
                "  \"surrogate_fallback\": {},\n",
                json_string(fallback)
            ));
        }
    }
    out.push_str(&format!("  \"steps\": {},\n", outcome.steps));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"max_courant\": {},\n",
        json_number(outcome.max_courant)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    match config {
        Config::Equations(config) => crate::equations::json(&mut out, config, outcome),
        Config::Thermal3D(config) => {
            out.push_str(&format!(
                "  \"mass_drift\": {},\n",
                json_number(conservation.mass_drift)
            ));
            out.push_str(&format!(
                "  \"mass_drift_relative\": {},\n",
                json_number(conservation.mass_drift_relative())
            ));
            out.push_str(&format!(
                "  \"energy_drift\": {},\n",
                json_number(conservation.energy_drift)
            ));
            out.push_str(&format!(
                "  \"energy_drift_relative\": {},\n",
                json_number(conservation.energy_drift_relative())
            ));
            out.push_str(&format!(
                "  \"sphere_mean_temperature\": {},\n",
                json_number(outcome.sphere_mean)
            ));
            out.push_str(&format!(
                "  \"water_mean_temperature\": {},\n",
                json_number(outcome.water_mean)
            ));
            out.push_str(&grid_json_3d(&config.grid, false));
        }
        Config::Thermal(config) => {
            out.push_str(&format!(
                "  \"mass_drift\": {},\n",
                json_number(conservation.mass_drift)
            ));
            out.push_str(&format!(
                "  \"mass_drift_relative\": {},\n",
                json_number(conservation.mass_drift_relative())
            ));
            out.push_str(&format!(
                "  \"energy_drift\": {},\n",
                json_number(conservation.energy_drift)
            ));
            out.push_str(&format!(
                "  \"energy_drift_relative\": {},\n",
                json_number(conservation.energy_drift_relative())
            ));
            out.push_str(&format!(
                "  \"sphere_mean_temperature\": {},\n",
                json_number(outcome.sphere_mean)
            ));
            out.push_str(&format!(
                "  \"water_mean_temperature\": {},\n",
                json_number(outcome.water_mean)
            ));
            out.push_str(&grid_json_2d(&config.grid));
        }
        Config::Channel(config) => {
            let channel = outcome
                .channel
                .expect("an open channel run has channel figures");
            out.push_str(&format!(
                "  \"inflow_velocity\": {},\n",
                json_number(config.inflow)
            ));
            out.push_str(&format!(
                "  \"max_velocity\": {},\n",
                json_number(channel.max_velocity)
            ));
            out.push_str(&format!(
                "  \"mean_outlet_velocity\": {},\n",
                json_number(channel.centreline_mean)
            ));
            out.push_str(&format!(
                "  \"poiseuille_l2_error\": {},\n",
                json_number(channel.poiseuille_error)
            ));
            out.push_str(&format!(
                "  \"pressure_iterations_mean\": {},\n",
                json_number(channel.mean_pressure_iterations)
            ));
            out.push_str(&format!(
                "  \"pressure_iterations_max\": {},\n",
                channel.max_pressure_iterations
            ));
            out.push_str(&format!(
                "  \"max_divergence\": {},\n",
                json_number(channel.max_divergence)
            ));
            out.push_str(&format!(
                "  \"inlet_flux\": {},\n",
                json_number(channel.inlet_flux)
            ));
            out.push_str(&format!(
                "  \"outlet_flux\": {},\n",
                json_number(channel.outlet_flux)
            ));
            out.push_str(&format!(
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}, \"dy\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                json_number(config.grid.dx()),
                json_number(config.grid.dy())
            ));
        }
        Config::Flow(config) => {
            let flow = outcome.flow.expect("a coupled run has flow figures");
            out.push_str(&format!(
                "  \"mass_drift\": {},\n",
                json_number(conservation.mass_drift)
            ));
            out.push_str(&format!(
                "  \"mass_drift_relative\": {},\n",
                json_number(conservation.mass_drift_relative())
            ));
            out.push_str(&format!(
                "  \"energy_drift\": {},\n",
                json_number(conservation.energy_drift)
            ));
            out.push_str(&format!(
                "  \"energy_drift_relative\": {},\n",
                json_number(conservation.energy_drift_relative())
            ));
            out.push_str(&format!(
                "  \"sphere_mean_temperature\": {},\n",
                json_number(outcome.sphere_mean)
            ));
            out.push_str(&format!(
                "  \"water_mean_temperature\": {},\n",
                json_number(outcome.water_mean)
            ));
            out.push_str(&format!(
                "  \"max_velocity\": {},\n",
                json_number(flow.max_velocity)
            ));
            out.push_str(&format!(
                "  \"mean_upward_velocity_above_sphere\": {},\n",
                json_number(flow.mean_upward_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_above_sphere\": {},\n",
                json_number(flow.plume_peak_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_offset\": {},\n",
                json_number(flow.plume_peak_offset)
            ));
            out.push_str(&format!(
                "  \"return_flow_at_column_edge\": {},\n",
                json_number(flow.plume_edge_velocity)
            ));
            out.push_str(&format!("  \"plume_cells\": {},\n", flow.plume_cells));
            out.push_str(&format!(
                "  \"pressure_iterations_mean\": {},\n",
                json_number(flow.mean_pressure_iterations)
            ));
            out.push_str(&format!(
                "  \"pressure_iterations_max\": {},\n",
                flow.max_pressure_iterations
            ));
            out.push_str(&format!(
                "  \"max_divergence\": {},\n",
                json_number(flow.max_divergence)
            ));
            out.push_str(&format!(
                "  \"max_slip_speed\": {},\n",
                json_number(flow.max_slip_speed)
            ));
            out.push_str(&format!(
                "  \"body_position\": [{}, {}],\n",
                json_number(flow.body_position[0]),
                json_number(flow.body_position[1])
            ));
            out.push_str(&format!(
                "  \"body_velocity\": [{}, {}],\n",
                json_number(flow.body_velocity[0]),
                json_number(flow.body_velocity[1])
            ));
            out.push_str(&format!(
                "  \"body_net_force\": [{}, {}],\n",
                json_number(flow.body_force[0]),
                json_number(flow.body_force[1])
            ));
            match (flow.body_traction, flow.body_traction_force) {
                (Some(traction), Some(force)) => {
                    out.push_str(&format!(
                        "  \"body_traction\": [{}, {}],\n",
                        json_number(traction[0]),
                        json_number(traction[1])
                    ));
                    out.push_str(&format!(
                        "  \"body_traction_force\": [{}, {}],\n",
                        json_number(force[0]),
                        json_number(force[1])
                    ));
                }
                _ => out.push_str("  \"body_traction\": null,\n  \"body_traction_force\": null,\n"),
            }
            out.push_str(&format!(
                "  \"body_torque\": {},\n",
                json_number(flow.body_torque)
            ));
            out.push_str(&format!(
                "  \"body_angular_velocity\": {},\n",
                json_number(flow.body_angular_velocity)
            ));
            out.push_str(&format!(
                "  \"body_angle\": {},\n",
                json_number(flow.body_angle)
            ));
            out.push_str(&format!(
                "  \"body_distance_travelled\": {},\n",
                json_number(flow.body_travel)
            ));
            out.push_str(&format!(
                "  \"momentum_residual\": {},\n",
                json_number(flow.momentum_residual)
            ));
            out.push_str(&format!(
                "  \"remap_energy_residual\": {},\n  \"solid_volume_weight\": {},\n  \"fluid_volume_weight\": {},\n",
                json_number(flow.remap.residual.value()),
                json_number(flow.remap.solid_weight()),
                json_number(flow.remap.fluid_weight())
            ));
            out.push_str(&format!(
                "  \"angular_momentum_residual\": {},\n",
                json_number(flow.angular_momentum_residual)
            ));
            out.push_str(&format!(
                "  \"operator_split\": {},\n",
                json_string(FLOW_SPLIT)
            ));
            out.push_str(&grid_json_2d(&config.grid));
        }
        Config::Flow3D(config) => {
            let flow = outcome.flow3d.expect("a coupled 3D run has flow figures");
            out.push_str(&format!(
                "  \"mass_drift\": {},\n",
                json_number(conservation.mass_drift)
            ));
            out.push_str(&format!(
                "  \"mass_drift_relative\": {},\n",
                json_number(conservation.mass_drift_relative())
            ));
            out.push_str(&format!(
                "  \"energy_drift\": {},\n",
                json_number(conservation.energy_drift)
            ));
            out.push_str(&format!(
                "  \"energy_drift_relative\": {},\n",
                json_number(conservation.energy_drift_relative())
            ));
            out.push_str(&format!(
                "  \"sphere_mean_temperature\": {},\n",
                json_number(outcome.sphere_mean)
            ));
            out.push_str(&format!(
                "  \"water_mean_temperature\": {},\n",
                json_number(outcome.water_mean)
            ));
            out.push_str(&format!(
                "  \"max_velocity\": {},\n",
                json_number(flow.max_velocity)
            ));
            out.push_str(&format!(
                "  \"mean_upward_velocity_above_sphere\": {},\n",
                json_number(flow.mean_upward_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_above_sphere\": {},\n",
                json_number(flow.plume_peak_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_offset\": {},\n",
                json_number(flow.plume_peak_offset)
            ));
            out.push_str(&format!(
                "  \"return_flow_at_column_edge\": {},\n",
                json_number(flow.plume_edge_velocity)
            ));
            out.push_str(&format!("  \"plume_cells\": {},\n", flow.plume_cells));
            out.push_str(&format!(
                "  \"pressure_iterations_mean\": {},\n",
                json_number(flow.mean_pressure_iterations)
            ));
            out.push_str(&format!(
                "  \"pressure_iterations_max\": {},\n",
                flow.max_pressure_iterations
            ));
            out.push_str(&format!(
                "  \"max_divergence\": {},\n",
                json_number(flow.max_divergence)
            ));
            out.push_str(&format!(
                "  \"max_slip_speed\": {},\n",
                json_number(flow.max_slip_speed)
            ));
            out.push_str(&format!(
                "  \"body_position\": [{}, {}, {}],\n",
                json_number(flow.body_position[0]),
                json_number(flow.body_position[1]),
                json_number(flow.body_position[2])
            ));
            out.push_str(&format!(
                "  \"body_velocity\": [{}, {}, {}],\n",
                json_number(flow.body_velocity[0]),
                json_number(flow.body_velocity[1]),
                json_number(flow.body_velocity[2])
            ));
            out.push_str(&format!(
                "  \"body_angular_velocity\": [{}, {}, {}],\n",
                json_number(flow.body_angular_velocity[0]),
                json_number(flow.body_angular_velocity[1]),
                json_number(flow.body_angular_velocity[2])
            ));
            out.push_str(&format!(
                "  \"body_net_force\": [{}, {}, {}],\n",
                json_number(flow.body_force[0]),
                json_number(flow.body_force[1]),
                json_number(flow.body_force[2])
            ));
            match (flow.body_traction, flow.body_traction_force) {
                (Some(traction), Some(force)) => {
                    out.push_str(&format!(
                        "  \"body_traction\": [{}, {}, {}],\n",
                        json_number(traction[0]),
                        json_number(traction[1]),
                        json_number(traction[2])
                    ));
                    out.push_str(&format!(
                        "  \"body_traction_force\": [{}, {}, {}],\n",
                        json_number(force[0]),
                        json_number(force[1]),
                        json_number(force[2])
                    ));
                }
                _ => out.push_str("  \"body_traction\": null,\n  \"body_traction_force\": null,\n"),
            }
            out.push_str(&format!(
                "  \"body_torque\": [{}, {}, {}],\n",
                json_number(flow.body_torque[0]),
                json_number(flow.body_torque[1]),
                json_number(flow.body_torque[2])
            ));
            out.push_str(&format!(
                "  \"body_distance_travelled\": {},\n",
                json_number(flow.body_travel)
            ));
            out.push_str(&format!("  \"body_held\": {},\n", flow.body_held));
            out.push_str(&format!(
                "  \"momentum_residual\": {},\n",
                json_number(flow.momentum_residual)
            ));
            out.push_str(&format!(
                "  \"remap_energy_residual\": {},\n  \"solid_volume_weight\": {},\n  \"fluid_volume_weight\": {},\n",
                json_number(flow.remap.residual.value()),
                json_number(flow.remap.solid_weight()),
                json_number(flow.remap.fluid_weight())
            ));
            out.push_str(&format!(
                "  \"angular_momentum_residual\": {},\n",
                json_number(flow.angular_momentum_residual)
            ));
            out.push_str(&format!(
                "  \"operator_split\": {},\n",
                json_string(FLOW_SPLIT)
            ));
            out.push_str(&grid_json_3d(&config.grid, false));
        }
        Config::Reaction(config) => {
            let oxygen = outcome
                .reaction
                .as_ref()
                .expect("a reaction run has oxygen figures");
            out.push_str(&format!(
                "  \"o2_initial\": {},\n",
                json_number(oxygen.o2_initial)
            ));
            out.push_str(&format!(
                "  \"o2_final\": {},\n",
                json_number(oxygen.o2_final)
            ));
            out.push_str(&format!(
                "  \"o2_supplied\": {},\n",
                json_number(oxygen.supplied)
            ));
            out.push_str(&format!(
                "  \"o2_consumed\": {},\n",
                json_number(oxygen.consumed)
            ));
            out.push_str(&format!(
                "  \"o2_wall_flux\": {},\n",
                json_number(oxygen.wall_flux)
            ));
            out.push_str(&format!(
                "  \"o2_conservation_residual\": {},\n",
                json_number(oxygen.balance)
            ));
            out.push_str(&format!(
                "  \"o2_conservation_relative\": {},\n",
                json_number(oxygen.balance_relative)
            ));
            out.push_str(&format!(
                "  \"min_tissue_o2\": {},\n",
                json_number(oxygen.min_tissue)
            ));
            out.push_str(&format!(
                "  \"mean_tissue_o2\": {},\n",
                json_number(oxygen.mean_tissue)
            ));
            out.push_str(&format!(
                "  \"penetration_depth\": {},\n",
                json_number(oxygen.penetration_depth)
            ));
            let analytic_lambda = oxygen
                .analytic_depth
                .map_or_else(|| "null".to_string(), json_number);
            out.push_str(&format!("  \"analytic_lambda\": {analytic_lambda},\n"));
            out.push_str(&format!("  \"warmup_steps\": {},\n", oxygen.warmup_steps));
            out.push_str("  \"species_totals\": {");
            for (index, (name, total)) in oxygen
                .species_names
                .iter()
                .zip(&oxygen.species_totals)
                .enumerate()
            {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{}: {}", json_string(name), json_number(*total)));
            }
            out.push_str("},\n");
            out.push_str(&format!(
                "  \"stoichiometry_balanced\": {},\n",
                oxygen.stoichiometry_balanced
            ));
            out.push_str(&format!(
                "  \"element_drift\": {},\n",
                json_number(oxygen.element_drift)
            ));
            out.push_str("  \"elements\": [");
            for (index, element) in oxygen.elements.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!(
                    "{{\"element\": {}, \"before\": {}, \"after\": {}, \
                     \"supplied\": {}, \"relative_drift\": {}}}",
                    json_string(&element.element),
                    json_number(element.before),
                    json_number(element.after),
                    json_number(element.supplied),
                    json_number(element.relative_drift)
                ));
            }
            out.push_str("],\n");
            out.push_str(&grid_json_2d(&config.grid));
        }
        Config::ReactionSpatial3D(config) => {
            let spatial = outcome
                .reaction_spatial3d
                .as_ref()
                .expect("a spatial 3D reaction run has oxygen figures");
            out.push_str(&format!(
                "  \"spatial_engine\": {},\n",
                json_string(spatial.engine.label())
            ));
            out.push_str(&format!("  \"o2_before\": {},\n", spatial.before));
            out.push_str(&format!("  \"o2_after\": {},\n", spatial.after));
            out.push_str(&format!("  \"o2_inflow\": {},\n", spatial.inflow));
            out.push_str(&format!("  \"o2_outflow\": {},\n", spatial.outflow));
            out.push_str(&format!("  \"o2_consumed\": {},\n", spatial.consumed));
            out.push_str(&format!(
                "  \"integer_ledger_exact\": {},\n",
                spatial.ledger_exact
            ));
            out.push_str(&format!(
                "  \"o2_wall_flux\": {},\n",
                json_number(spatial.wall_flux)
            ));
            out.push_str(&format!(
                "  \"min_tissue_o2\": {},\n",
                json_number(spatial.min_tissue)
            ));
            out.push_str(&format!(
                "  \"mean_tissue_o2\": {},\n",
                json_number(spatial.mean_tissue)
            ));
            out.push_str(&format!(
                "  \"diffusion_length\": {},\n",
                json_number(spatial.diffusion_length)
            ));
            let analytic_lambda = spatial
                .analytic_depth
                .map_or_else(|| "null".to_string(), json_number);
            out.push_str(&format!("  \"analytic_lambda\": {analytic_lambda},\n"));
            out.push_str(&format!(
                "  \"diffusion_error\": {},\n",
                json_number(spatial.diffusion_error)
            ));
            out.push_str(&format!("  \"warmup_steps\": {},\n", spatial.warmup_steps));
            out.push_str(&format!(
                "  \"warmup_converged\": {},\n",
                spatial.warmup_converged
            ));
            out.push_str("  \"species_totals\": {");
            for (index, (name, total)) in spatial
                .species_names
                .iter()
                .zip(&spatial.species_totals)
                .enumerate()
            {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{}: {}", json_string(name), json_number(*total)));
            }
            out.push_str("},\n");
            out.push_str(&format!(
                "  \"stoichiometry_balanced\": {},\n",
                spatial.stoichiometry_balanced
            ));
            out.push_str(&format!(
                "  \"element_drift\": {},\n",
                json_number(spatial.element_drift)
            ));
            out.push_str("  \"elements\": [");
            for (index, element) in spatial.elements.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!(
                    "{{\"element\": {}, \"before\": {}, \"after\": {}, \
                     \"supplied\": {}, \"relative_drift\": {}}}",
                    json_string(&element.element),
                    json_number(element.before),
                    json_number(element.after),
                    json_number(element.supplied),
                    json_number(element.relative_drift)
                ));
            }
            out.push_str("],\n");
            out.push_str(&format!(
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}}},\n",
                config.grid.cells_x(),
                config.grid.cells_y(),
                config.grid.cells_z(),
                json_number(config.grid.spacing())
            ));
        }
        Config::Population(_config) => {
            let population = outcome
                .population
                .as_ref()
                .expect("a population run has population figures");
            let domain = population
                .domain
                .as_deref()
                .map_or_else(|| "null".to_string(), json_string);
            let ledger = population.ledger;
            out.push_str(&format!(
                "  \"population\": {{\"species\": {}, \"domain\": {}, \
                 \"initial_count\": {}, \"replicates\": {}, \"duration\": {}, \
                 \"birth_rate\": {}, \"death_rate\": {}, \
                 \"mean_final_count\": {}, \"std_final_count\": {}, \
                 \"analytic_mean\": {}, \"analytic_std\": {}, \
                 \"mean_relative_error\": {}, \"std_relative_error\": {}, \
                 \"events\": {}, \
                 \"ledger\": {{\"initial\": {}, \"births\": {}, \"deaths\": {}, \
                 \"final\": {}, \"exact\": {}}}}},\n",
                json_string(&population.species),
                domain,
                population.initial_count,
                population.replicates,
                json_number(population.duration),
                json_number(population.birth_rate),
                json_number(population.death_rate),
                json_number(population.mean_final),
                json_number(population.std_final),
                json_number(population.analytic_mean),
                json_number(population.analytic_std),
                json_number(population.mean_relative_error),
                json_number(population.std_relative_error),
                population.events,
                ledger.initial,
                ledger.births,
                ledger.deaths,
                ledger.final_counts,
                ledger.exact
            ));
        }
        Config::Mpm(config) => {
            let mpm = outcome.mpm.expect("an MPM run has MPM figures");
            out.push_str(&format!("  \"particles\": {},\n", mpm.particles));
            out.push_str(&format!(
                "  \"centre_of_mass_height\": {},\n",
                json_number(mpm.centroid_final[1])
            ));
            out.push_str(&format!(
                "  \"initial_centre_of_mass_height\": {},\n",
                json_number(mpm.centroid_initial[1])
            ));
            out.push_str(&format!(
                "  \"centre_of_mass\": [{}, {}, {}],\n",
                json_number(mpm.centroid_final[0]),
                json_number(mpm.centroid_final[1]),
                json_number(mpm.centroid_final[2])
            ));
            out.push_str(&format!(
                "  \"centre_of_mass_velocity\": [{}, {}, {}],\n",
                json_number(mpm.velocity[0]),
                json_number(mpm.velocity[1]),
                json_number(mpm.velocity[2])
            ));
            out.push_str(&format!(
                "  \"max_speed\": {},\n",
                json_number(mpm.max_speed)
            ));
            out.push_str(&format!(
                "  \"total_mechanical_energy\": {},\n",
                json_number(mpm.total_energy)
            ));
            out.push_str(&format!("  \"mass\": {},\n", json_number(mpm.mass)));
            out.push_str(&format!(
                "  \"mass_drift\": {},\n",
                json_number(mpm.mass_drift)
            ));
            out.push_str(&format!(
                "  \"mass_drift_relative\": {},\n",
                json_number(mpm.mass_drift_relative)
            ));
            let gap = mpm
                .transfer_gap
                .map(json_number)
                .unwrap_or_else(|| "null".to_string());
            out.push_str(&format!("  \"mass_transfer_gap\": {gap},\n"));
            if let Some(plastic) = &mpm.plasticity {
                out.push_str(&format!(
                    "  \"plasticity\": {{\"yield_stress\": {}, \"hardening\": {}, \
                     \"peak_mean_equivalent_stress\": {}, \"peak_axial_stress\": {}, \
                     \"mean_equivalent_stress\": {}, \"mean_plastic_strain\": {}, \
                     \"max_plastic_strain\": {}, \"dissipated\": {}}},\n",
                    json_number(plastic.yield_stress),
                    json_number(plastic.hardening),
                    json_number(plastic.peak_mean_equivalent_stress),
                    json_number(plastic.peak_axial_stress),
                    json_number(plastic.mean_equivalent_stress),
                    json_number(plastic.mean_plastic_strain),
                    json_number(plastic.max_plastic_strain),
                    json_number(plastic.dissipated)
                ));
            }
            if let Some(damage) = &mpm.damage {
                out.push_str(&format!(
                    "  \"damage\": {{\"tensile_strength\": {}, \"fracture_energy\": {}, \
                     \"band_width\": {}, \"mean_damage\": {}, \"broken_fraction\": {}, \
                     \"dissipated\": {}, \"released\": {}, \"elastic_energy\": {}, \
                     \"peak_axial_stress\": {}, \"mean_axial_stress\": {}}},\n",
                    json_number(damage.tensile_strength),
                    json_number(damage.fracture_energy),
                    json_number(damage.band_width),
                    json_number(damage.mean_damage),
                    json_number(damage.broken_fraction),
                    json_number(damage.dissipated),
                    json_number(damage.released),
                    json_number(damage.elastic_energy),
                    json_number(damage.peak_axial_stress),
                    json_number(damage.mean_axial_stress)
                ));
            }
            if let Some(combined) = &mpm.plastic_damage {
                out.push_str(&format!(
                    "  \"plastic_damage\": {{\"yield_stress\": {}, \"hardening\": {}, \
                     \"tensile_strength\": {}, \"fracture_energy\": {}, \"band_width\": {}, \
                     \"mean_equivalent_stress\": {}, \"peak_mean_equivalent_stress\": {}, \
                     \"mean_plastic_strain\": {}, \"max_plastic_strain\": {}, \
                     \"mean_damage\": {}, \"broken_fraction\": {}, \"dissipated\": {}, \
                     \"plastic_dissipation\": {}, \"damage_dissipation\": {}, \
                     \"elastic_energy\": {}, \"peak_axial_stress\": {}, \
                     \"mean_axial_stress\": {}}},\n",
                    json_number(combined.yield_stress),
                    json_number(combined.hardening),
                    json_number(combined.tensile_strength),
                    json_number(combined.fracture_energy),
                    json_number(combined.band_width),
                    json_number(combined.mean_equivalent_stress),
                    json_number(combined.peak_mean_equivalent_stress),
                    json_number(combined.mean_plastic_strain),
                    json_number(combined.max_plastic_strain),
                    json_number(combined.mean_damage),
                    json_number(combined.broken_fraction),
                    json_number(combined.dissipated),
                    json_number(combined.plastic_dissipation),
                    json_number(combined.damage_dissipation),
                    json_number(combined.elastic_energy),
                    json_number(combined.peak_axial_stress),
                    json_number(combined.mean_axial_stress)
                ));
            }
            if let Some(coupling) = &mpm.coupling {
                let fluid_name = config
                    .fluid
                    .as_ref()
                    .map_or("unknown", |fluid| fluid.name.as_str());
                out.push_str(&format!(
                    "  \"coupling\": {{\"fluid\": {}, \"fluid_density\": {}, \
                     \"dynamic_viscosity\": {}, \"effective_radius\": {}, \
                     \"body_density\": {}, \"terminal_velocity\": {}, \
                     \"stokes_velocity\": {}, \"reynolds\": {}, \
                     \"schiller_naumann\": {}, \"corrected_velocity\": {}, \
                     \"velocity_error\": {}, \"momentum_residual\": {}, \
                     \"worst_divergence\": {}, \"pressure_iterations\": {}}},\n",
                    json_string(fluid_name),
                    json_number(coupling.fluid_density),
                    json_number(coupling.dynamic_viscosity),
                    json_number(coupling.effective_radius),
                    json_number(coupling.body_density),
                    json_number(coupling.terminal_velocity),
                    json_number(coupling.stokes_velocity),
                    json_number(coupling.reynolds),
                    json_number(coupling.schiller_naumann),
                    json_number(coupling.corrected_velocity),
                    json_number(coupling.velocity_error),
                    json_number(coupling.momentum_residual),
                    json_number(coupling.worst_divergence),
                    coupling.pressure_iterations
                ));
            }
            if let Some(resample) = &mpm.resample {
                out.push_str(&format!(
                    "  \"resample\": {{\"max_stretch\": {}, \"spacing\": {}, \
                     \"resolution\": {}, \"splits\": {}, \"particles_before\": {}, \
                     \"particles_after\": {}, \"max_extent\": {}, \"max_extent_ratio\": {}, \
                     \"mass_exact\": {}, \"worst_mass_change\": {}, \
                     \"worst_energy_change\": {}}},\n",
                    json_number(resample.max_stretch),
                    json_number(resample.spacing),
                    json_number(resample.resolution),
                    resample.splits,
                    resample.particles_before,
                    resample.particles_after,
                    json_number(resample.max_extent),
                    json_number(resample.max_extent_ratio),
                    if resample.mass_exact { "true" } else { "false" },
                    json_number(resample.worst_mass_change),
                    json_number(resample.worst_energy_change)
                ));
            }
            out.push_str(&format!(
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}, \"dy\": {}, \"dz\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                config.grid.nz(),
                json_number(config.grid.dx()),
                json_number(config.grid.dy()),
                json_number(config.grid.dz())
            ));
        }
    }
    out.push_str("  \"notes\": [");
    for (index, note) in config.notes().iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_string(note));
    }
    out.push_str("]\n}\n");
    out
}

pub(crate) fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_string()
    }
}

pub(crate) fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::clamp_coupled_dt;
    use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
    use physis_discir::{AdvectionDiffusion, CflControl, Grid2D};

    #[test]
    fn interval_counts_respect_stability_and_the_requested_cap() {
        assert_eq!(
            super::coarse_intervals(1.0, 0.4, None).unwrap(),
            (3, 1.0 / 3.0)
        );
        let long = f64::from(u32::MAX) + 1.;
        assert!(super::coarse_intervals(long, 1.0, None).is_err());
        assert_eq!(
            super::coarse_intervals(long, 1.0, Some(5)).unwrap(),
            (5, 1.0)
        );
        assert!(super::advance_time(1., 1e-25, 2.).is_err());
        assert!(super::advance_time(0., f64::NAN, 1.).is_err());
    }

    #[test]
    fn the_coupled_step_is_clamped_by_the_buoyant_acceleration() {
        let grid = Grid2D::square(1.0, 24).unwrap();
        let mut flow = IncompressibleFlow::new(
            grid.clone(),
            FlowConfig::new(1.0e-6).with_bounds(FlowBounds::periodic()),
        )
        .unwrap();
        flow.set_velocity_fn(|_, _| [0.05, 0.0]);
        let thermal = AdvectionDiffusion::uniform(&grid, [0.05, 0.0], 1.0e-7);
        let cfl = CflControl::new(0.5);
        let acceleration = 0.633;

        let flow_limit = flow.stable_dt(&cfl).unwrap();
        let acceleration_limit = (-0.05
            + (0.05f64 * 0.05 + 2.0 * acceleration * cfl.max_courant * grid.dx()).sqrt())
            / (2.0 * acceleration);
        let expected = flow_limit
            .min(acceleration_limit)
            .min(cfl.stable_dt(&thermal).unwrap_or(f64::INFINITY));

        let dt = clamp_coupled_dt(&flow, &thermal, &cfl, acceleration, 1.0e9).unwrap();
        assert!(
            dt < 1.0e9,
            "a request past the limit must be clamped, got {dt:e}"
        );
        assert!(
            dt <= expected + 1e-12 * expected,
            "clamped {dt:e} exceeds the coupled limit {expected:e}"
        );
        assert!(
            (dt - expected).abs() <= 1e-9 * expected,
            "dt {dt:e} vs {expected:e}"
        );

        // Rounding in a temperature leaves a buoyancy near 1e-16 m/s². It must
        // give the velocity limit, not a zero step.
        let faint = clamp_coupled_dt(&flow, &thermal, &cfl, 1.0e-16, 1.0e9).unwrap();
        assert!(
            (faint - flow_limit).abs() <= 1e-9 * flow_limit,
            "dt {faint:e} vs {flow_limit:e}"
        );

        // Without a buoyant acceleration the velocity limit is the binding one.
        let passive = clamp_coupled_dt(&flow, &thermal, &cfl, 0.0, 1.0e9).unwrap();
        assert!((passive - flow_limit).abs() <= 1e-12 * flow_limit);
        println!(
            "coupled clamp: flow {flow_limit:e}, buoyant {acceleration_limit:e}, applied {dt:e}"
        );
    }
}

#[cfg(test)]
mod resample_tests {
    use super::*;
    use physis_mpm::{NeoHookean, block};

    const LENGTH: f64 = 0.2;
    const WIDTH: f64 = 0.06;
    const DX: f64 = 0.02;
    const PADDING: usize = 3;
    const POISSON: f64 = 0.3;
    const YOUNGS: f64 = 1.0e4;
    const DENSITY: f64 = 1000.0;
    const STRAIN_RATE: f64 = 16.0;
    const MAX_STRETCH: f64 = 1.25;

    fn stretched_bar_case() -> MpmCase {
        let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
        let pad = PADDING as f64 * DX;
        let across = (WIDTH / DX).round() as usize;
        let cells = (LENGTH / DX).round() as usize;
        let z_cells = cells + 6 * PADDING;
        let grid = Grid3D::new(
            -pad,
            -pad,
            -pad,
            WIDTH + pad,
            WIDTH + pad,
            -pad + z_cells as f64 * DX,
            across + 2 * PADDING,
            across + 2 * PADDING,
            z_cells,
        )
        .unwrap();
        let mut particles = block([0.0, 0.0, 0.0], [WIDTH, WIDTH, LENGTH], DX, DENSITY).unwrap();
        let half_x = 0.5 * WIDTH;
        let half_y = 0.5 * WIDTH;
        let half_z = 0.5 * LENGTH;
        for particle in &mut particles {
            let x = particle.position[0] - half_x;
            let y = particle.position[1] - half_y;
            let z = particle.position[2] - half_z;
            particle.velocity = [
                -POISSON * STRAIN_RATE * x,
                -POISSON * STRAIN_RATE * y,
                STRAIN_RATE * z,
            ];
        }
        let dt = 0.2 * DX / material.dilatational_wave_speed();
        let config = physis_mpm::MpmConfig::new(dt);
        let mass = material.density() * WIDTH * WIDTH * LENGTH;
        MpmCase {
            grid,
            material,
            model: MpmModel::Elastic,
            particles,
            spacing: DX,
            config,
            resample: Some(ResampleConfig::new(MAX_STRETCH * DX).unwrap()),
            grips: None,
            load_axis: None,
            duration: 0.5,
            body_name: "Bar".to_owned(),
            material_name: "Rubber".to_owned(),
            mass,
            fluid: None,
            notes: Vec::new(),
        }
    }

    #[test]
    fn resampled_elastic_bar_bounds_stretch_and_conserves_mass() {
        let case = stretched_bar_case();
        let config = crate::lower::Config::Mpm(Box::new(case));
        let outcome = execute(&config, Some(120)).expect("the resampled bar runs");
        let mpm = outcome.mpm.expect("an MPM run has MPM figures");
        let resample = mpm.resample.expect("resampling figures are reported");
        println!(
            "resampled elastic bar: {} -> {} particles ({} splits), \
             stretch bound {:.4} x spacing (threshold {:.2}), mass exact {}, \
             worst mass change {:.3e} kg, mass drift {:.3e} kg, \
             worst relative energy change {:.3e}",
            resample.particles_before,
            resample.particles_after,
            resample.splits,
            resample.max_extent_ratio,
            resample.max_stretch,
            resample.mass_exact,
            resample.worst_mass_change,
            mpm.mass_drift,
            resample.worst_energy_change
        );
        assert!(resample.splits > 0, "the stretched bar must split");
        assert_eq!(resample.max_stretch, MAX_STRETCH);
        assert_eq!(resample.resolution, MAX_STRETCH * DX);
        assert!(
            resample.max_extent_ratio <= resample.max_stretch + 1e-12,
            "particle axis {:.6} x spacing exceeded the {:.2} bound",
            resample.max_extent_ratio,
            resample.max_stretch
        );
        assert!(
            resample.particles_after > resample.particles_before,
            "splitting must add particles"
        );
        assert!(
            resample.mass_exact,
            "every pass must keep the exact mass total"
        );
        assert_eq!(resample.worst_mass_change, 0.0);
        assert!(
            mpm.mass_drift_relative < 1e-14,
            "mass drift {:.3e} must stay at machine precision",
            mpm.mass_drift_relative
        );
        assert!(
            resample.worst_energy_change < 1e-12,
            "resampling changed energy by {:.3e}",
            resample.worst_energy_change
        );
    }
}

#[cfg(all(test, feature = "surrogate"))]
mod surrogate_tests {
    use super::*;
    use physis_core::{Quantity, parse_unit};
    use physis_discir::{Grid2D, HeatCapacity, Location, Material, Region};
    use physis_surrogate::advection::AdvectionTrainConfig;
    use physis_surrogate::train::{MAX_SPEED, TrainConfig, advection_setup, standard_setup};

    fn test_material() -> Material {
        let quantity = |value: f64, unit: &str| Quantity::new(value, parse_unit(unit).unwrap());
        Material::new(
            "SurrogateTest",
            &quantity(1.0, "kg/m^3"),
            &quantity(1.0, "J/(kg*K)"),
            &quantity(ALPHA, "W/(m*K)"),
            &quantity(1.0e-3, "Pa*s"),
            &quantity(0.0, "1/K"),
            &quantity(1.0, "K"),
        )
        .unwrap()
    }

    fn smooth_config(initial: &SurrogateField) -> ThermalConfig {
        let dx = 1.0 / LATTICE as f64;
        let trained_dt = STABILITY_FRACTION * dx * dx / ALPHA;
        config_for(initial, [0.0, 0.0], 0.8, 200.0 * trained_dt)
    }

    fn config_for(
        initial: &SurrogateField,
        velocity: [f64; 2],
        max_courant: f64,
        duration: f64,
    ) -> ThermalConfig {
        let grid = Grid2D::new(0.0, 0.0, 1.0, 1.0, LATTICE, LATTICE).unwrap();
        let material = test_material();
        ThermalConfig {
            grid: grid.clone(),
            sphere: Region::disk(&grid, [0.5, 0.5], 0.125),
            temperature: initial.to_scalar2d(&grid),
            capacity: HeatCapacity::uniform(&grid, &material),
            diffusivity: Scalar2D::constant(grid, Location::Cell, ALPHA),
            velocity,
            cfl: CflControl::new(max_courant),
            duration,
            mass: 0.0,
            notes: Vec::new(),
            surrogate: Some(SurrogateClause {
                target: "FluidThermal".to_owned(),
                error_bound: Some(1.0e-3),
                enforce_conservation: true,
            }),
        }
    }

    fn uniform_config() -> ThermalConfig {
        smooth_config(
            &SurrogateField::from_values(LATTICE, LATTICE, vec![1.; LATTICE * LATTICE]).unwrap(),
        )
    }

    #[test]
    fn fractional_trained_steps_use_the_reference_unless_capped_earlier() {
        let mut config = uniform_config();
        let dt = config.duration / 200.;
        config.duration = dt * 1.5;
        let clause = config.surrogate.as_ref().unwrap();
        let capped = plan_surrogate_thermal(&config, clause, Some(1)).unwrap();
        assert_eq!(capped.steps, 1);
        let outcome = execute_thermal(&config, None, &mut NoFrames).unwrap();
        assert!(!outcome.surrogate.unwrap().ran);
        assert_eq!(outcome.steps, 2);
        assert_eq!(outcome.simulated_seconds, config.duration);
        config.duration = 1e-14;
        let short = execute_thermal(&config, None, &mut NoFrames).unwrap();
        assert_eq!(short.steps, 1);
        assert_eq!(short.simulated_seconds, config.duration);
    }

    #[test]
    fn export_failure_does_not_restart_the_solver() {
        struct FailingSink(usize);
        impl FrameSink for FailingSink {
            fn due(&self, step: usize) -> bool {
                step == 2
            }
            fn record(&mut self, step: usize, _: f64, _: &FinalField) -> Result<(), String> {
                assert_eq!(step, 2);
                self.0 += 1;
                Err("write failed".to_owned())
            }
        }
        let mut sink = FailingSink(0);
        let error = execute_thermal(&uniform_config(), Some(2), &mut sink).unwrap_err();
        assert_eq!(error, "write failed");
        assert_eq!(sink.0, 1);
    }

    #[test]
    fn a_violated_error_bound_falls_back_before_export() {
        let mut config = uniform_config();
        // A small unresolved mode is inside the amplitude and smoothness
        // regime, but exceeds the requested trajectory tolerance.
        for i in 0..LATTICE {
            for j in 0..LATTICE {
                config
                    .temperature
                    .set_value(i, j, if i % 2 == 0 { 1.001 } else { 0.999 });
            }
        }
        config.surrogate.as_mut().unwrap().error_bound = Some(1e-12);
        let outcome = execute_thermal(&config, Some(1), &mut NoFrames).unwrap();
        let fallback = outcome.surrogate.unwrap().fallback.unwrap();
        assert!(fallback.contains("error_bound"), "{fallback}");
    }

    #[test]
    fn surrogate_trajectory_matches_reference_fvm() {
        let setup = standard_setup(&TrainConfig::default()).unwrap();
        let initial = setup.dataset.held_out[0].input.clone();
        let config = smooth_config(&initial);
        let clause = config.surrogate.as_ref().unwrap();
        let plan = plan_surrogate_thermal(&config, clause, Some(200)).unwrap();
        assert_eq!(plan.regime, SurrogateRegime::Diffusion);
        let (outcome, final_field) = run_surrogate_thermal(&config, &plan, &mut NoFrames).unwrap();
        let surrogate = outcome.surrogate.as_ref().unwrap();
        assert_eq!(surrogate.regime, Some(SurrogateRegime::Diffusion));
        let audit = surrogate.audit.unwrap();
        assert_eq!(audit.steps, 200);
        assert_eq!(audit.max_drift, 0.0);
        assert_eq!(audit.max_drift.to_bits(), 0.0_f64.to_bits());
        assert_eq!(audit.zero_drift_steps, 200);

        let reference = setup.solver.run(&initial, 200);
        let relative = final_field.relative_error(&reference);
        assert_eq!(surrogate.agreement.unwrap(), relative);
        println!("200-step surrogate vs FVM trajectory: relative L2 {relative:.3e}");
        assert!(
            relative < 1.0e-6,
            "trajectory differs from the FVM by {relative:e}"
        );
    }

    #[test]
    fn advection_surrogate_trajectory_matches_reference_fvm() {
        let velocity = [0.032, 0.0];
        let setup = advection_setup(velocity, &AdvectionTrainConfig::default()).unwrap();
        let initial = setup.dataset.held_out[0].input.clone();
        let dx = 1.0 / LATTICE as f64;
        let trained_dt = ADVECTION_DT_FRACTION * dx * dx / ALPHA;
        let config = config_for(&initial, velocity, 0.3, 200.0 * trained_dt);
        let clause = config.surrogate.as_ref().unwrap();
        let plan = plan_surrogate_thermal(&config, clause, Some(200)).unwrap();
        assert_eq!(plan.regime, SurrogateRegime::Advection);
        let (outcome, final_field) = run_surrogate_thermal(&config, &plan, &mut NoFrames).unwrap();
        let surrogate = outcome.surrogate.as_ref().unwrap();
        assert_eq!(surrogate.regime, Some(SurrogateRegime::Advection));
        let audit = surrogate.audit.unwrap();
        assert_eq!(audit.steps, 200);
        assert_eq!(audit.max_drift, 0.0);
        assert_eq!(audit.max_drift.to_bits(), 0.0_f64.to_bits());
        assert_eq!(audit.zero_drift_steps, 200);

        let reference = setup.solver.run(&initial, 200);
        let relative = final_field.relative_error(&reference);
        assert_eq!(surrogate.agreement.unwrap(), relative);
        println!("200-step advection surrogate vs periodic FVM: relative L2 {relative:.3e}");
        assert!(
            relative < 1.0e-5,
            "advection trajectory differs from the FVM by {relative:e}"
        );
    }

    #[test]
    fn advection_outside_speed_band_falls_back() {
        let velocity = [MAX_SPEED + 0.01, 0.0];
        let setup = advection_setup([0.032, 0.0], &AdvectionTrainConfig::default()).unwrap();
        let initial = setup.dataset.held_out[0].input.clone();
        let config = config_for(&initial, velocity, 0.3, 1.0);
        let clause = config.surrogate.as_ref().unwrap();
        let reason = plan_surrogate_thermal(&config, clause, Some(200)).unwrap_err();
        assert!(reason.contains("above the trained limit"), "{reason}");
    }

    #[test]
    fn analytic_birth_death_handles_equal_rates_and_pure_death() {
        let (mean, std) = super::analytic_birth_death(10.0, 2.0, 2.0, 3.0);
        assert!((mean - 10.0).abs() < 1.0e-12);
        assert!((std * std - 120.0).abs() < 1.0e-9);

        let (mean, std) = super::analytic_birth_death(200.0, 0.0, 0.5, 2.0);
        let decay = (-1.0_f64).exp();
        assert!((mean - 200.0 * decay).abs() < 1.0e-12);
        assert!((std * std - 200.0 * decay * (1.0 - decay)).abs() < 1.0e-9);
    }

    #[test]
    fn pure_death_population_matches_the_analytic_mean_and_std() {
        let config = super::PopulationConfig {
            species: "Bacterium".to_owned(),
            domain: None,
            initial_count: 200,
            birth_rate: 0.0,
            death_rate: 0.5,
            duration: 2.0,
            replicates: 400,
            seed: 7,
            notes: Vec::new(),
        };
        let outcome = super::execute_population(&config).unwrap();
        let population = outcome.population.expect("a population outcome");
        let decay = (-1.0_f64).exp();
        let analytic_mean = 200.0 * decay;
        let analytic_std = (200.0 * decay * (1.0 - decay)).sqrt();
        assert!(
            (population.mean_final - analytic_mean).abs() / analytic_mean < 0.05,
            "pure-death mean {} vs analytic {analytic_mean}",
            population.mean_final
        );
        assert!(
            (population.std_final - analytic_std).abs() / analytic_std < 0.15,
            "pure-death std {} vs analytic {analytic_std}",
            population.std_final
        );
        assert!(population.ledger.exact);
        assert_eq!(
            population.ledger.initial - population.ledger.deaths,
            population.ledger.final_counts
        );
    }

    #[test]
    fn json_string_escapes_carriage_return_and_control_chars() {
        assert_eq!(super::json_string("a\rb\x07c"), "\"a\\rb\\u0007c\"");
    }

    #[cfg(feature = "surrogate")]
    #[test]
    fn three_d_surrogate_enforces_error_bound_and_rejects_fractional_steps_before_export() {
        use physis_discir::{Grid3D, HeatCapacity3D, Location3D, Material, Region3D, Scalar3D};
        use physis_surrogate::data::ADVECTION_DT_FRACTION;
        use physis_surrogate::train3d::{ALPHA_3D, LATTICE_3D};

        let grid = Grid3D::cube(1.0, LATTICE_3D).unwrap();
        let dx = 1.0 / LATTICE_3D as f64;
        let trained_dt = ADVECTION_DT_FRACTION * dx * dx / ALPHA_3D;
        let quantity = |value: f64, unit: &str| {
            physis_core::Quantity::new(value, physis_core::parse_unit(unit).unwrap())
        };
        let material = Material::new(
            "Surrogate3DTest",
            &quantity(1.0, "kg/m^3"),
            &quantity(1.0, "J/(kg*K)"),
            &quantity(ALPHA_3D, "W/(m*K)"),
            &quantity(1.0e-3, "Pa*s"),
            &quantity(0.0, "1/K"),
            &quantity(1.0, "K"),
        )
        .unwrap();
        let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
        for i in 0..LATTICE_3D {
            for j in 0..LATTICE_3D {
                for k in 0..LATTICE_3D {
                    if i % 2 == 0 {
                        temperature.set_value(i, j, k, 1.001);
                    } else {
                        temperature.set_value(i, j, k, 0.999);
                    }
                }
            }
        }
        let mut config = super::Thermal3DConfig {
            grid: grid.clone(),
            sphere: Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.125),
            temperature,
            capacity: HeatCapacity3D::uniform(&grid, &material),
            diffusivity: Scalar3D::constant(grid, Location3D::Cell, ALPHA_3D),
            cfl: physis_discir::CflControl3D::new(0.3),
            duration: 1.5 * trained_dt,
            mass: 0.0,
            notes: Vec::new(),
            surrogate: Some(super::SurrogateClause {
                target: "FluidThermal".to_owned(),
                error_bound: Some(1e-12),
                enforce_conservation: true,
            }),
        };

        // Fractional steps fall back to FVM and preserve the declared duration.
        let fractional = super::execute_thermal3d(&config, None, &mut super::NoFrames).unwrap();
        let fractional_surrogate = fractional.surrogate.as_ref().unwrap();
        assert!(!fractional_surrogate.ran);
        assert!(
            fractional_surrogate
                .fallback
                .as_deref()
                .unwrap()
                .contains("partial"),
            "{:?}",
            fractional_surrogate.fallback
        );
        assert_eq!(fractional.simulated_seconds, config.duration);

        // A violated error_bound falls back before publishing surrogate frames.
        config.duration = trained_dt;
        struct CountingSink(usize);
        impl super::FrameSink for CountingSink {
            fn due(&self, _step: usize) -> bool {
                true
            }
            fn record(
                &mut self,
                _step: usize,
                _time: f64,
                _field: &super::FinalField,
            ) -> Result<(), String> {
                self.0 += 1;
                Ok(())
            }
        }
        let mut sink = CountingSink(0);
        let bounded = super::execute_thermal3d(&config, Some(1), &mut sink).unwrap();
        let fallback = bounded.surrogate.unwrap().fallback.unwrap();
        assert!(fallback.contains("error_bound"), "{fallback}");
        // Only the fallback FVM run should have emitted frames (not surrogate + FVM).
        assert_eq!(sink.0, bounded.steps);
    }

    #[test]
    fn held_2d_body_ignores_penalty_torque() {
        let grid = Grid2D::square(1.0, 24).unwrap();
        let quantity = |value: f64, unit: &str| {
            physis_core::Quantity::new(value, physis_core::parse_unit(unit).unwrap())
        };
        let fluid_material = physis_discir::Material::new(
            "Water",
            &quantity(1000.0, "kg/m^3"),
            &quantity(4184.0, "J/(kg*K)"),
            &quantity(0.6, "W/(m*K)"),
            &quantity(1.0, "Pa*s"),
            &quantity(0.0, "1/K"),
            &quantity(293.15, "K"),
        )
        .unwrap();
        let solid_material = physis_discir::Material::new(
            "Steel",
            &quantity(7850.0, "kg/m^3"),
            &quantity(490.0, "J/(kg*K)"),
            &quantity(45.0, "W/(m*K)"),
            &quantity(1.0, "Pa*s"),
            &quantity(0.0, "1/K"),
            &quantity(293.15, "K"),
        )
        .unwrap();
        let sphere = physis_discir::Region::disk(&grid, [0.5, 0.35], 0.15);
        let mut temperature =
            physis_discir::Scalar2D::constant(grid.clone(), physis_discir::Location::Cell, 293.15);
        for (i, j) in sphere.cells() {
            temperature.set_value(i, j, 600.0);
        }
        let capacity = physis_discir::HeatCapacity::uniform(&grid, &fluid_material);
        let diffusivity = physis_discir::Scalar2D::constant(
            grid.clone(),
            physis_discir::Location::Cell,
            fluid_material.thermal_diffusivity(),
        );
        let config = super::FlowThermalConfig {
            grid,
            sphere_centre: [0.5, 0.35],
            sphere_radius: 0.15,
            sphere_density: 7850.0,
            body_velocity: [0.0, 0.0],
            body_angular_velocity: 0.0,
            body_gravity: [0.0, 0.0],
            body_traction: None,
            temperature,
            capacity,
            diffusivity,
            solid_material,
            fluid_material,
            velocity: [0.1, 0.0],
            kinematic_viscosity: 1.0e-3,
            density: 1000.0,
            buoyancy: None,
            brinkman: physis_discir::flow::Brinkman::new(1.0e-4),
            cfl: CflControl::new(0.4),
            duration: 0.05,
            mass: 1000.0,
            notes: Vec::new(),
        };
        let outcome = super::execute_flow(&config, Some(5), &mut super::NoFrames).unwrap();
        let flow = outcome.flow.unwrap();
        assert_eq!(flow.body_angular_velocity, 0.0);
        assert!(flow.angular_momentum_residual < 1e-10);
    }
}

#[cfg(test)]
mod reaction_tests {
    use super::*;

    /// `2 A -> B` in a closed cell follows `c0 / (1 + 2 k c0 t)`. Its rate
    /// grows with concentration, so `k` alone cannot size the substep.
    #[test]
    fn second_order_kinetics_stay_resolved_at_high_concentration() {
        let source = r#"
domain Tissue : Volume2D<mm> [box: (0..1, 0..1), adaptive: 5um..50um]
domain Vessel : Volume2D<mm> [box: (-0.1..0, 0..1), adaptive: 5um..50um]
species A in Tissue { D: 2.0e-9<m²/s> }
species A_blood in Vessel
field A_blood : Scalar<mol/m³> @Cell over Vessel = 1000<mol/m³>
field A : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>
reaction Dimerise over Tissue {
    2 A -> B
    rate : mass_action(k: 0.05<m^3/(mol*s)>)
}
couple Wall on M = ∂(Vessel ∩ Tissue) {
    let permeability : Scalar<m/s> = 5.0e-3<m/s>
    flux(A)|_M == permeability * (A_blood|_M - A|_M)
}
solve S for 5.0<s> { timestep : local_cfl(max_courant: 0.9) }
"#;
        let items = physis_syntax::parse(source).expect("source parses");
        let Ok(Config::Reaction(config)) = crate::lower::lower_with_grid(&items, Some(4)) else {
            panic!("expected a reaction configuration");
        };
        let mut fields: Vec<Scalar2D> = config
            .species_fields
            .iter()
            .map(|field| field.initial.clone())
            .collect();
        for (i, j) in config.region.cells() {
            fields[config.substrate].set_value(i, j, 1000.0);
        }
        let mut extents = vec![KahanSum::new(); config.network.reactions().len()];
        // Operator steps far longer than the initial `1 / (4 k c)` of 5 ms.
        for _ in 0..5 {
            react_network(&config, &mut fields, 1.0, &mut extents).unwrap();
        }
        let exact = 1000.0 / (1.0 + 2.0 * 0.05 * 1000.0 * 5.0);
        for (i, j) in config.region.cells() {
            let value = fields[config.substrate].value(i as isize, j as isize);
            assert!((value / exact - 1.0).abs() < 1e-4, "{value} vs {exact}");
        }
    }
}
