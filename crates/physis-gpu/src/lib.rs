//! GPU backend for Physis simulation kernels.
//!
//! This crate owns the first hardware path: a `wgpu` compute pipeline that
//! prefers Metal on macOS. The initial kernel is a 2D five-point stencil over a
//! cell-centred grid with a one-cell halo, used to prove that upload, dispatch,
//! repeated stepping and readback all work.
//!
//! Precision note: WGSL has no `f64`, so the baseline kernel is `f32` while the
//! CPU reference is `f64`. Programs that need better than ~1e-6 relative
//! accuracy use [`DsStencilSolver`], which carries each value as a
//! double-single `(hi, lo)` pair of `f32`s (about 45-48 bits of mantissa) and
//! evaluates the stencil in two ordered passes. [`conserved_mass`] sums the conserved
//! quantity back on the host in `f64` at configurable bucket boundaries.
//! Rationale and measured numbers: `docs/adr/0009-gpu-mixed-precision.md`.
//!
//! [`DsTransportSolver`] is the second kernel family: the flux-form
//! advection–diffusion step `physis run` uses for the thermal solve, with
//! piecewise cell properties, two-level local time stepping and Neumann walls,
//! all in double-single. `docs/adr/0011-gpu-run.md` records what runs on the
//! device, what stays on the host, and the readback cost.
//!
//! [`DsTransportSolver3D`] is its three-dimensional twin over [`Grid3D`]: the
//! 7-point flux form of `physis_discir::advection3d::AdvectionDiffusion3D`
//! (capacity from the upwind cell, harmonically averaged conductivity,
//! direction-consistent upwind reconstruction, Neumann/Dirichlet/periodic
//! boundaries, Euler or Heun), again in double-single with a batched
//! submission and a `f64` census audit.
//!
//! [`DsAmrTransport2D`] steps the bricks of a 2D adaptive patch: the host
//! keeps the quadtree and the split/merge decisions, and the device runs the
//! same per-level upwind sweep (with `dt / 2^level` subcycling and the
//! coarse–fine register folded into the coarse cells) as
//! `physis_discir::amr::Patch::advance`.
//!
//! [`DsAmrTransport3D`] steps the bricks of a 3D adaptive patch: the host
//! keeps the octree and the split/merge decisions, and the device runs the
//! same per-level upwind sweep (with `dt / 2^level` subcycling and the
//! coarse–fine register folded into the coarse cells) as
//! `physis_discir::amr3d::Patch3D::advance`.
//!
//! [`ReactionSolver`] is the reaction path: the 2D tissue reaction step
//! (explicit-Euler diffusion with Neumann walls, the capillary wall exchange,
//! the implicit Michaelis–Menten uptake and product species) fused into one
//! double-single pointwise dispatch, with the consumption and wall-channel
//! totals accumulated on the device so a step needs no host readback.
//!
//! [`SpatialDiffusion3D`] is the 3D spatial reaction solver's continuum edge
//! diffusion: the residual-carrying rounded face flux over its slot graph,
//! leaving the reactions, wall exchange and stochastic SSA on the host.
//!
//! [`YeeSolver`] advances the source-free Maxwell equations on periodic
//! grids in one to three dimensions. The Faraday and Ampère curls run as
//! ordered double-single dispatches with edge-resolved permittivity.
//!
//! [`PressureProjection`] is the third: a double-single Jacobi-preconditioned
//! conjugate-gradient solve of the cell-centred pressure Poisson equation over
//! the 2D flow's fluid mask, plus the staggered velocity update
//! `u ← u* − dt ∇φ`. It agrees with `physis-discir`'s `flow::project_velocity`
//! to round-off; the convergence is checked on the device against the same
//! `1e-11` relative residual and the host is only synced at chunk boundaries.
//!
//! [`MomentumPredictor`] owns the first half of the same coupled step:
//! TVD-limited second-order-upwind advection, explicit viscosity, Boussinesq
//! buoyancy and Brinkman penalization on the staggered MAC velocity. It matches
//! `IncompressibleFlow::predict_velocity` field by field (and returns the
//! Brinkman drag and torque diagnostics), so the coupled 2D step runs end to
//! end on the device.
//!
//! [`MomentumPredictor3D`] is its 3D twin over a [`Grid3D`]: advection,
//! viscosity, buoyancy and Brinkman penalization on the three staggered face
//! families, matching `IncompressibleFlow3D::predict_velocity` and its drag
//! and torque diagnostics.
//!
//! [`PressureProjection3D`] is its 3D twin: the masked seven-point Poisson
//! solve over a [`Grid3D`] fluid mask and the staggered velocity update on the
//! three face families, matching `physis_discir::flow3d`'s CPU projection.
//!
//! [`StaggeredVelocity3D`] is the shared device handle between the two:
//! `PressureProjection3D::project_resident` leaves the corrected faces on the
//! device and `DsTransportSolver3D::new_coupled_with_velocity` binds those
//! buffers directly, removing the per-step velocity readback and upload.

mod acoustics;
pub use acoustics::WaveStepper;
mod amr2d;
mod amr3d;
mod audit;
mod device;
mod diffusion;
pub use diffusion::{DiffusionRow, DiffusionStepper};
mod ds_stencil;
mod em;
pub mod float_float;
mod grid3d;
mod momentum;
mod momentum3d;
mod projection;
mod projection3d;
mod reaction;
mod spatial3d_diffusion;
mod stencil;
mod support;
mod tiled_transport;
mod tiled_transport3d;
mod transport;
mod transport3d;
mod velocity3d;

pub use amr2d::{AmrBrick2D, DsAmrTransport2D};
pub use amr3d::{AmrBrick3D, DsAmrTransport3D};
pub use audit::{DriftReport, conserved_mass};
pub use device::{Device, DeviceInfo, GpuError, LimitsSnapshot};
pub use ds_stencil::DsStencilSolver;
pub use em::YeeSolver;
pub use float_float::{Ds, PrimitiveCheck, probe_primitives};
pub use grid3d::Grid3D;
pub use momentum::{
    MomentumBc, MomentumBounds, MomentumBrinkman, MomentumBuoyancy, MomentumConfig,
    MomentumInflowProfile, MomentumOutcome, MomentumPredictor,
};
pub use momentum3d::{
    MomentumAdvection3D, MomentumBounds3D, MomentumBrinkman3D, MomentumBuoyancy3D,
    MomentumConfig3D, MomentumOutcome3D, MomentumPredictor3D,
};
pub use projection::{
    ConvergenceSample, PressureProjection, PressureSolution, ProjectionBc, ProjectionBounds,
    ProjectionConfig, ProjectionOutcome,
};
pub use projection3d::{
    PressureProjection3D, PressureSolution3D, ProjectionBounds3D, ProjectionConfig3D,
    ProjectionOutcome3D,
};
pub use reaction::{ReactionModel, ReactionSolver};
pub use spatial3d_diffusion::SpatialDiffusion3D;
pub use stencil::{
    Boundary, Grid, STENCIL_ALPHA, StencilSolver, cpu_reference, cpu_reference_f64,
    cpu_reference_with, max_relative_error, max_relative_error_f64, smooth_field,
};
pub use tiled_transport::DsTiledTransportSolver;
pub use tiled_transport3d::DsTiledTransportSolver3D;
pub use transport::{CoupledModel, DsTransportSolver, GpuTiming, LocalStep, TransportModel};
pub use transport3d::{
    AdvectionScheme3D, ConservationAudit3D, CoupledModel3D, DsTransportSolver3D, GpuTiming3D,
    LocalStep3D, TimeScheme3D, TransportBc3D, TransportBounds3D, TransportModel3D,
    conserved_energy3d, conserved_mass3d,
};
pub use velocity3d::{FaceVelocityHost3D, StaggeredVelocity3D};

/// Entry point for compiling and dispatching kernels on the GPU.
#[derive(Debug, Default)]
pub struct GpuBackend;
