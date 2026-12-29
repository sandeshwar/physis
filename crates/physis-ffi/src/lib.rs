//! Host-embedding surface for the Physis compiler and reference solver.
//!
//! A host application drives Physis through three C entry points declared in
//! `bindings/include/physis.h`:
//!
//! - [`physis_check`] parses and type-checks a module held in memory and
//!   returns a heap-allocated [`PhysisDiagnostics`] the caller releases with
//!   [`physis_diagnostics_free`]; each diagnostic carries the message,
//!   severity and 1-based line/column that `physis check` prints;
//! - [`physis_run_file`] runs the reference CPU solver on a module on disk and
//!   writes the same JSON object that `physis run --json` prints;
//! - [`physis_version`] reports the crate version.
//!
//! Every exported function catches panics with [`std::panic::catch_unwind`] and
//! reports them as [`PHYSIS_ERROR_PANIC`], so unwinding never crosses the C
//! boundary.
//!
//! # Relationship to the CLI
//!
//! The reference toolchain's lowering (`constitutive` and `lower`) now lives
//! in the shared `physis-runtime` crate, which this crate and the `physis-cli`
//! binary both depend on. Simulation still lives in the `physis-cli` binary
//! crate; to guarantee that [`physis_run_file`] emits exactly the JSON of
//! `physis run --json` — not a second, drifting implementation — this crate
//! compiles that one module from its existing source by path (a transitional
//! arrangement). It is not modified by this crate.
//!
//! Cargo tracks that `#[path]` source in this crate's dep-info, so a change
//! to `simulate.rs` rebuilds the library. The static and shared
//! libraries are separate artifacts from the `rlib` that `cargo test` links,
//! though: a host that loads one built from an older revision keeps running
//! that revision's physics. The C and Python tests therefore rebuild the
//! libraries before loading them, and both compare the host JSON with the CLI
//! JSON field by field.
//!
//! The host path is CPU-only. This crate does not depend on `physis-gpu`, so
//! the report's `backend` field always reads `"cpu"`, including for modules
//! whose `physis run` default (`auto`) would pick a GPU adapter.

#![deny(unsafe_op_in_unsafe_fn)]

// Lowering now comes from the shared `physis-runtime` crate. Re-exporting it
// at this crate root keeps `crate::lower` resolving for the by-path
// `simulate` module below, which uses `crate::lower` paths.
pub use physis_runtime::lower;
// The CLI's human-readable `Report` renderer is unreachable from the JSON-only
// host path.
#[allow(dead_code)]
#[path = "../../physis-cli/src/simulate.rs"]
mod simulate;

mod ffi;

pub use ffi::{
    PHYSIS_ERROR_BUFFER_TOO_SMALL, PHYSIS_ERROR_CHECK, PHYSIS_ERROR_INVALID_ARGUMENT,
    PHYSIS_ERROR_IO, PHYSIS_ERROR_PANIC, PHYSIS_ERROR_SOLVER, PHYSIS_ERROR_UTF8, PHYSIS_OK,
    PhysisDiagnostic, PhysisDiagnostics, PhysisSeverity, physis_check, physis_diagnostics_free,
    physis_run_file, physis_version,
};
