//! Runtime session support and deterministic checkpoints for Physis.
//!
//! This crate provides the runtime-facing pieces of a simulation run:
//!
//! - [`checkpoint`]: save and restore a run (solver id, step, time,
//!   named fields, generator state, and pending events) as
//!   deterministic JSON;
//! - [`session`]: the session and stepper driver that advances a
//!   solver one step at a time.
//!
//! The checkpoint types ([`Checkpoint`], [`CheckpointError`],
//! [`PendingEvent`], [`FORMAT_VERSION`]) and the session types
//! ([`Session`], [`SimpleRng`], [`StepError`], [`Stepper`]) are
//! re-exported at the crate root.

pub mod checkpoint;
pub mod constitutive;
pub mod lower;
pub mod session;

pub use checkpoint::{Checkpoint, CheckpointError, FORMAT_VERSION, PendingEvent};
pub use session::{Session, SimpleRng, StepError, Stepper};
