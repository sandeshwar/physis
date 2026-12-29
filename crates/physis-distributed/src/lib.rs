//! Transport-agnostic domain decomposition and halo exchange for Physis.
//!
//! This crate is the domain layer that sits underneath any concrete
//! parallel backend. It provides:
//!
//! - [`halo`]: a 1D structured decomposition (`Decomposition1d`) and a
//!   parallel periodic stencil runner (`run_parallel_stencil`) whose
//!   scoped-std-threads workers exchange one-cell halos through an
//!   `mpsc` ring each step and reproduce the serial result bitwise;
//! - [`scaling`]: pure weak/strong scaling efficiency formulas and a
//!   harness-agnostic weak-scaling measurement helper;
//! - [`process`]: a process transport over OS pipes (spawned
//!   `physis-distributed-worker` binaries, NOT MPI) running a fixed
//!   diffusion stencil bitwise-equal to the serial loop;
//! - [`adapter`]: execution-backend adapters. [`adapter::ThreadTransport`]
//!   is the honest, working backend built on `std` threads, while the
//!   MPI and multi-GPU entry points report
//!   [`DistributedError::BackendUnavailable`] instead of pretending to work.
//!
//! There are deliberately **no dependencies** beyond `std`. In particular,
//! no MPI library is linked in this workspace: `physis-discir` obtains
//! parallelism from launched worker *processes*, and this crate obtains it
//! from scoped threads or, via [`process`], from spawned
//! `physis-distributed-worker` processes over pipes. None of these
//! require an external MPI runtime.
//! - [`adapter`]: execution-backend adapters. [`adapter::ThreadTransport`]
//!   is the honest, working backend built on `std` threads. The MPI
//!   entry point is real only under the optional `mpi` feature (below);
//!   without it, [mpi_transport] reports
//!   [`DistributedError::BackendUnavailable`] instead of pretending to
//!   work, as does the multi-GPU entry point.
//!
//! Dependencies, honestly: with default features this crate has **no
//! dependencies beyond `std`** and links no MPI library -
//! `physis-discir` obtains parallelism from launched worker
//! *processes*, and this crate obtains it from scoped threads or, via
//! [`process`], from spawned `physis-distributed-worker` processes over
//! pipes. The optional, off-by-default `mpi` feature instead links the
//! system OpenMPI (`/opt/homebrew` or `$MPI_HOME`, via `build.rs`) and
//! compiles the `mpi` module: a small hand-written FFI
//! (`MpiContext::init` / `size` / `rank` / `sendrecv` /
//! `halo_exchange_1d`) over `MPI_COMM_WORLD`, with no extra crates.
//!
//! ```
//! use physis_distributed::halo::run_parallel_stencil;
//!
//! let out = run_parallel_stencil(vec![0.0, 1.0, 2.0, 3.0], 2, 1, |l, c, r| {
//!     0.25 * (l + r) + 0.5 * c
//! }).unwrap();
//! assert_eq!(out.len(), 4);
//! ```

pub mod adapter;
pub mod halo;
#[cfg(feature = "mpi")]
pub mod mpi;
pub mod process;
pub mod scaling;

use std::fmt;

/// Errors returned by this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum DistributedError {
    /// The caller supplied an argument the operation cannot honour
    /// (e.g. zero ranks, or more ranks than cells).
    InvalidInput(String),
    /// The requested backend is not available in this build/workspace.
    /// The error is explicit rather than a silent fallback so callers
    /// never mistake a stub for a working transport.
    BackendUnavailable {
        /// Short backend identifier, e.g. `"mpi"` or `"multi-gpu"`.
        backend: String,
        /// Why the backend is unavailable and what to use instead.
        reason: String,
    },
    /// A worker thread failed to produce its chunk of the result.
    WorkerFailed(String),
}

impl fmt::Display for DistributedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::BackendUnavailable { backend, reason } => {
                write!(f, "backend unavailable ({backend}): {reason}")
            }
            Self::WorkerFailed(msg) => write!(f, "worker failed: {msg}"),
        }
    }
}

impl std::error::Error for DistributedError {}

pub use adapter::{
    MpiTransport, MultiGpuRequest, ThreadTransport, Transport, mpi_transport, select_gpu_adapters,
};
pub use halo::{Decomposition1d, exchange_halos, halo_values_1d, run_parallel_stencil};
#[cfg(feature = "mpi")]
pub use mpi::MpiContext;
pub use process::run_parallel_stencil_process;
pub use scaling::{
    ScalingPoint, measure_weak_scaling, measure_weak_scaling_process, strong_scaling_efficiency,
    weak_scaling_efficiency,
};
