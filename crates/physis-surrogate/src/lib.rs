//! A conservation-bounded learned operator for one coarse sub-domain step.
//!
//! Blueprint §6.4 allows the compiler to embed a learned operator into a fused
//! kernel, but only "while enforcing exact flux conservation at the sub-domain
//! boundary". §4.2 is the reason this crate exists as a *bounded* surrogate and
//! not a world model: it learns one narrow map, it runs only inside a checked
//! regime, and every step is audited.
//!
//! The pieces:
//!
//! - [`field::Field`] — the dense state, convertible to and from
//!   [`physis_discir::Scalar2D`].
//! - [`data::Solver`] — the reference finite-volume solver; [`data::Dataset`]
//!   holds pairs of smooth initial fields and their one-step images, produced
//!   from a fixed seed.
//! - [`spectral::SpectralOperator`] — the learned operator: an orthonormal
//!   cosine (even-symmetric Fourier) analysis, one multiplier per mode below
//!   `k_band`, synthesis. Transform, multiply, inverse — a truncated Fourier
//!   multiplier in the basis the Neumann walls live in.
//! - [`train::train`] — full-batch gradient descent on the L2 loss with the
//!   analytic gradient.
//! - [`regime::Regime`] — the accepted inputs, and the check that rejects
//!   everything else with an error.
//! - [`conservation::ConservationGuard`] — the fix-up that makes the step's
//!   total exactly unchanged, and the expansion arithmetic that proves it.
//! - [`runtime::SurrogateRuntime`] — the composable `step`/`run` interface the
//!   CLI will adopt, auditing conservation on every step.
//!
//! ```no_run
//! use physis_surrogate::runtime::SurrogateRuntime;
//! use physis_surrogate::train::{TrainConfig, standard_setup};
//!
//! let setup = standard_setup(&TrainConfig::default()).unwrap();
//! let state = setup.dataset.held_out[0].input.clone();
//! let mut runtime = SurrogateRuntime::new(setup.operator);
//! let report = runtime.run(&state, 200).unwrap();
//! assert_eq!(report.max_drift, 0.0);
//! ```
//!
//! The measured acceptance numbers are in `docs/adr/0014-learned-surrogates.md`.

pub mod conservation;
pub mod data;
pub mod fft;
pub mod field;
pub mod regime;
pub mod runtime;
pub mod spectral;
pub mod train;

pub use conservation::{ConservationGuard, Correction, ExactSum};
pub use data::{Dataset, Rng, Sample, Solver};
pub use field::{Field, FieldError};
pub use regime::{Regime, RegimeError};
pub use runtime::{RunReport, StepAudit, Surrogate, SurrogateRuntime};
pub use spectral::{BasisError, SpectralBasis, SpectralOperator};
pub use train::{TrainConfig, TrainingReport, train};
