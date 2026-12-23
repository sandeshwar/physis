//! GPU backend for Physis simulation kernels.
//!
//! This crate owns the first hardware path: a `wgpu` compute pipeline that
//! prefers Metal on macOS. The initial kernel is a 2D five-point stencil over a
//! cell-centred grid with a one-cell halo, used to prove that upload, dispatch,
//! repeated stepping and readback all work.
//!
//! Precision note: WGSL has no `f64`, so the GPU kernel is `f32` while the CPU
//! reference is `f64`. See `docs/adr/0006-gpu-compute-model.md`.

mod device;
mod stencil;

pub use device::{Device, DeviceInfo, GpuError, LimitsSnapshot};
pub use stencil::{
    Grid, STENCIL_ALPHA, StencilSolver, cpu_reference, max_relative_error, smooth_field,
};

/// Entry point for compiling and dispatching kernels on the GPU.
#[derive(Debug, Default)]
pub struct GpuBackend;
