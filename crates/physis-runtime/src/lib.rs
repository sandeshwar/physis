//! Runtime session support and deterministic checkpoints for Physis.
//!
//! This crate provides the runtime-facing pieces of a simulation run:
//!
//! - [`checkpoint`]: save and restore a run (solver id, step, time,
//!   named fields, generator state, and pending events) as
//!   deterministic JSON;
//! - [`session`]: the session and stepper driver that advances a
//!   solver one step at a time;
//! - [`simulate`]: driving a lowered configuration through the CPU
//!   reference solver and rendering the run report, shared by the
//!   `physis` binary and the FFI host path. Surrogate-clause support
//!   in this module is behind the crate's default `surrogate` feature.
//!
//! The checkpoint types ([`Checkpoint`], [`CheckpointError`],
//! [`PendingEvent`], [`FORMAT_VERSION`]) and the session types
//! ([`Session`], [`SimpleRng`], [`StepError`], [`Stepper`]) are
//! re-exported at the crate root.

pub mod checkpoint;
pub mod constitutive;
pub mod coupling;
pub mod equations;
mod local_check;
pub mod lower;
pub mod registry;
pub mod session;
pub mod simulate;

pub use checkpoint::{Checkpoint, CheckpointError, FORMAT_VERSION, PendingEvent};
pub use session::{Session, SimpleRng, StepError, Stepper};
