//! Renormalisation: derive coarse laws from fine structure, on demand.
//!
//! Blueprint §7.2 asks a universe-scale runtime to run effective laws cheaply
//! and to zoom down only where an event or observer demands finer truth. This
//! crate is the CPU reference for that exchange on steady diffusion:
//!
//! - [`cell::upscale`] solves the two periodic cell problems of a fine block
//!   and returns its effective tensor **and** the mean fine flux it reproduces.
//! - [`tensor::Bounds`] carries the arithmetic (parallel) and harmonic
//!   (series) bounds every effective value must respect; a value outside them
//!   is an upscaling bug, and [`tensor::Bounds::check`] says so.
//! - [`grid`] solves steady diffusion with full per-cell tensors on a
//!   cell-centred grid, so the fine reference and the coarse model share one
//!   discretisation.
//! - [`zoom`] spawns a fine patch on a `physis_space` tile when a coarse cell
//!   is zoomed, solves the true `k(x)` with macro boundary data, fits the
//!   aggregated boundary flux back into the coarse tensor, and retires the
//!   patch to its effective coefficient once its sub-grid gradient is small.
//!
//! ```no_run
//! use physis_scale::field::FineField;
//! use physis_scale::zoom::{Model, ZoomConfig};
//!
//! let fine = FineField::lognormal(64, 64, 4.0, 1.0, 7).unwrap();
//! let model = Model::new(fine, 8).unwrap();
//! let report = model.zoom(&ZoomConfig::default(), &[(3, 2)]).unwrap();
//! println!("{} zoom steps, continuity {:.2e}", report.zoom_steps, report.flux_continuity);
//! ```
//!
//! The layered-media identities are exact (arithmetic mean for parallel
//! layers, harmonic for series) because the two-point flux scheme with
//! harmonic face conductances reproduces them exactly; the design and the
//! deferred work are in `docs/adr/0010-renormalisation.md`.

pub mod cell;
pub mod field;
pub mod grid;
pub mod linalg;
pub mod runtime;
pub mod tensor;
pub mod zoom;

pub use cell::{CELL_TOLERANCE, EffectiveMedium, UpscaleError, harmonic_pair, upscale};
pub use field::{FieldError, FineField};
pub use grid::{Edge, Sides, Solution, SolveError, Steady};
pub use tensor::{Bounds, BoundsViolation, Tensor};
pub use zoom::{CellZoom, Model, Patch, ZoomConfig, ZoomError, ZoomReport, relative_l2};
