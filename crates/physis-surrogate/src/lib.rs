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
//! - [`spectral::SpectralOperator`] — the learned diffusion operator: an
//!   orthonormal cosine (even-symmetric Fourier) analysis, one multiplier per
//!   mode below `k_band`, synthesis. Transform, multiply, inverse — a
//!   truncated Fourier multiplier in the basis the Neumann walls live in.
//! - [`fourier::FourierBasis`] — the orthonormal periodic Fourier basis, the
//!   basis a uniform velocity is diagonal in.
//! - [`advection::AdvectionOperator`] — the learned advection–diffusion
//!   operator: one complex multiplier per signed mode, contracting or rotating
//!   a mode by `exp(-i k · u dt)` times diffusion.
//! - [`train::train`] — full-batch gradient descent on the L2 loss with the
//!   analytic gradient; [`train::advection_setup`] is the advective setup.
//! - [`regime::Regime`] — the accepted inputs, velocity band included, and the
//!   check that rejects everything else with an error.
//! - [`conservation::ConservationGuard`] — the fix-up that makes the step's
//!   total exactly unchanged, and the expansion arithmetic that proves it.
//! - [`runtime::SurrogateRuntime`] — the composable `step`/`run` interface the
//!   CLI will adopt, auditing conservation on every step.
//! - [`field3d`] / [`fourier3d`] / [`advection3d`] / [`regime3d`] / [`data3d`] /
//!   [`train3d`] / [`runtime3d`] — the 3D periodic analogue: a dense `nx * ny *
//!   nz` state, an orthonormal 3D DFT with Hermitian-pair multipliers, the same
//!   FVM-generated data and conservation-audited runtime.
//! - [`nonuniform3d`] — the 3D learned operator for a non-uniform velocity
//!   ([`physis_discir::TaylorGreen3D`]): a banded complex matrix over the
//!   retained modes, trained by per-row least squares and checked against the
//!   same regime and audit.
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
//! ```no_run
//! use physis_surrogate::advection::AdvectionTrainConfig;
//! use physis_surrogate::runtime::SurrogateRuntime;
//! use physis_surrogate::train::advection_setup;
//!
//! let setup = advection_setup([0.06, 0.03], &AdvectionTrainConfig::default()).unwrap();
//! let state = setup.dataset.held_out[0].input.clone();
//! let mut runtime = SurrogateRuntime::new(setup.operator);
//! let report = runtime.run(&state, 200).unwrap();
//! assert_eq!(report.max_drift, 0.0);
//! ```
//!
//! ```no_run
//! use physis_surrogate::advection::AdvectionTrainConfig;
//! use physis_surrogate::runtime3d::SurrogateRuntime3D;
//! use physis_surrogate::train3d::standard3d_setup;
//!
//! let setup = standard3d_setup([0.04, 0.02, 0.01], &AdvectionTrainConfig::default()).unwrap();
//! let state = setup.dataset.held_out[0].input.clone();
//! let mut runtime = SurrogateRuntime3D::new(setup.operator);
//! let report = runtime.run(&state, 200).unwrap();
//! assert_eq!(report.max_drift, 0.0);
//! ```
//!
//! The measured acceptance numbers are in `docs/adr/0014-learned-surrogates.md`.

pub mod advection;
pub mod advection3d;
pub mod conservation;
pub mod data;
pub mod data3d;
pub mod fft;
pub mod field;
pub mod field3d;
pub mod fourier;
pub mod fourier3d;
pub mod nonuniform3d;
pub mod regime;
pub mod regime3d;
pub mod runtime;
pub mod runtime3d;
pub mod selection;
pub mod spectral;
pub mod train;
pub mod train3d;

pub use advection::{AdvectionOperator, AdvectionPairs, AdvectionTrainConfig, train_advection};
pub use advection3d::{AdvectionOperator3D, AdvectionPairs3D, train_advection_3d};
pub use conservation::{ConservationGuard, Correction, ExactSum};
pub use data::{Dataset, Rng, Sample, Solver, periodic_field};
pub use data3d::{Dataset3D, Sample3D, Solver3D, periodic_field_3d};
pub use field::{Field, FieldError};
pub use field3d::Field3D;
pub use fourier::FourierBasis;
pub use fourier3d::FourierBasis3D;
pub use nonuniform3d::{
    CoupledRow, CoupledTerm, NonUniformOperator3D, NonUniformTrainConfig, NonUniformTrainError,
    train_nonuniform_3d, try_train_nonuniform_3d,
};
pub use regime::{Regime, RegimeError, Truncation};
pub use regime3d::{Regime3D, RegimeError3D, Truncation3D};
pub use runtime::{RunReport, StepAudit, Surrogate, SurrogateRuntime};
pub use runtime3d::{Surrogate3D, SurrogateRuntime3D};
pub use spectral::{BasisError, SpectralBasis, SpectralOperator};
pub use train::{
    AdvectionSetup, TrainConfig, TrainingReport, advection_setup, standard_setup, train,
};
pub use train3d::{
    Setup3D, TaylorGreenSetup3D, advection_setup_3d, standard_taylor_green_setup, standard3d_setup,
    taylor_green_setup_3d,
};
