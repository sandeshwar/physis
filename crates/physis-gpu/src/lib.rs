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
//! evaluates the stencil in two ordered passes. [`audit`] sums the conserved
//! quantity back on the host in `f64` at configurable bucket boundaries.
//! Rationale and measured numbers: `docs/adr/0009-gpu-mixed-precision.md`.
//!
//! [`DsTransportSolver`] is the second kernel family: the flux-form
//! advection–diffusion step `physis run` uses for the thermal solve, with
//! piecewise cell properties, two-level local time stepping and Neumann walls,
//! all in double-single. `docs/adr/0011-gpu-run.md` records what runs on the
//! device, what stays on the host, and the readback cost.
//!
//! [`PressureProjection`] is the third: a double-single Jacobi-preconditioned
//! conjugate-gradient solve of the cell-centred pressure Poisson equation over
//! the 2D flow's fluid mask, plus the staggered velocity update
//! `u ← u* − dt ∇φ`. It agrees with `physis-discir`'s `flow::project_velocity`
//! to round-off; the convergence is checked on the device against the same
//! `1e-11` relative residual and the host is only synced at chunk boundaries.

mod audit;
mod device;
mod ds_stencil;
pub mod float_float;
mod projection;
mod stencil;
mod support;
mod transport;

pub use audit::{DriftReport, conserved_mass};
pub use device::{Device, DeviceInfo, GpuError, LimitsSnapshot};
pub use ds_stencil::DsStencilSolver;
pub use float_float::{Ds, PrimitiveCheck, probe_primitives};
pub use projection::{
    ConvergenceSample, PressureProjection, PressureSolution, ProjectionBc, ProjectionBounds,
    ProjectionConfig, ProjectionOutcome,
};
pub use stencil::{
    Boundary, Grid, STENCIL_ALPHA, StencilSolver, cpu_reference, cpu_reference_f64,
    cpu_reference_with, max_relative_error, max_relative_error_f64, smooth_field,
};
pub use transport::{CoupledModel, DsTransportSolver, GpuTiming, LocalStep, TransportModel};

/// Entry point for compiling and dispatching kernels on the GPU.
#[derive(Debug, Default)]
pub struct GpuBackend;
