//! Discretization and conservation: a CPU reference finite-volume core.
//!
//! This crate is the numerical heart of the *Discretization & Conservation IR*
//! (blueprint 6.2). It selects a finite-volume scheme for conservation laws,
//! builds the interface stencils, and records how much mass and energy crosses
//! the domain boundary so every step can be audited.
//!
//! The pieces fit together like this:
//!
//! - [`Grid2D`] — a uniform cell-centred grid with a one-cell ghost ring and a
//!   [`Region`] mask for solids inside a fluid domain ([`grid`]).
//! - [`Field2D`] — scalar and vector fields on cells and faces, with the
//!   operators the laws need: [`Scalar2D::gradient`],
//!   [`FaceVector2D::divergence`], [`Scalar2D::laplacian`],
//!   [`Scalar2D::advect_upwind`] and [`Vector2D::dot`] ([`field`]).
//! - [`face_fluxes`] and [`Scalar2D::advance`] — advection–diffusion in flux
//!   form, returning the new state plus the per-face fluxes ([`flux`]).
//! - [`CflControl`] and [`Scalar2D::advance_local`] — the stable `dt` from local
//!   speeds and the two-level local time-stepping buckets ([`timestep`]).
//! - [`ConservationLedger`] and [`ConservationReport`] — Kahan-compensated mass
//!   and energy accounting ([`conservation`]).
//! - [`HotSphereCase`] — the blueprint's hot steel sphere in a water tank,
//!   rebuilt from Rust constants ([`case`]).
//!
//! The three-dimensional twins live alongside their 2D counterparts:
//!
//! - [`Grid3D`], [`Region3D`] — a cuboid lattice with a ghost ring and a
//!   sphere mask ([`grid3d`]).
//! - [`Scalar3D`], [`Vector3D`] — the same operators on the 7-point stencil
//!   ([`field3d`]).
//! - [`AdvectionDiffusion3D`], [`CflControl3D`], [`ConservationLedger3D`] —
//!   the flux-form update, stability limit and conservation audit in 3D, plus
//!   the [`Sphere3D`] case builder ([`advection3d`]).
//!
//! Quantities are plain `f64` in SI base units. Material properties are
//! constructed as [`physis_core::Quantity`] values and converted once, so the
//! dimensional logic is not duplicated here.
//!
//! ```no_run
//! use physis_discir::{CflControl, HotSphereCase};
//!
//! let mut case = HotSphereCase::standard();
//! let run = case.run(5.0, &CflControl::default(), 0.02).unwrap();
//! println!("{run}");
//! assert!(run.conservation.energy_drift_relative() < 1e-9);
//! ```

pub mod advection3d;
pub mod amg;
pub mod amr;
pub mod amr3d;
pub mod case;
pub mod conservation;
pub mod dg;
pub mod dg2d;
pub mod dg3d;
pub mod field;
pub mod field3d;
pub mod flow;
pub mod flow3d;
pub mod flux;
pub mod grid;
pub mod grid3d;
pub mod implicit;
pub mod integrators;
pub mod kahan;
pub mod lbm;
pub mod material;
pub mod parallel;
pub mod picflip;
pub mod sparse;
pub mod spectral;
pub mod sph;
pub mod taylor_green;
pub mod tiled;
pub mod tiled3d;
pub mod timestep;
pub mod turbulence;

pub use advection3d::{
    AdvectionDiffusion3D, CflControl3D, ConservationLedger3D, ConservationReport3D, FaceFluxes3D,
    HeatCapacity3D, Sphere3D, SphereRunReport3D, Step3D, face_fluxes3d,
};
pub use case::{
    DURATION, HotSphereCase, RunReport, SPHERE_RADIUS, SPHERE_TEMPERATURE, WATER_TEMPERATURE,
};
pub use conservation::{ConservationLedger, ConservationReport, HeatCapacity};
pub use field::{FaceVector2D, Field2D, Scalar2D, Vector2D};
pub use field3d::{FaceVector3D, Field3D, Scalar3D, Vector3D};
pub use flux::{
    AdvectionDiffusion, AdvectionScheme, FaceFluxes, FluxBalance, Step, StepError, TimeScheme,
    face_fluxes,
};
pub use grid::{Bc, Bounds, Grid2D, GridError, Location, Region};
pub use grid3d::{Bounds3D, Grid3D, Location3D, Region3D};
pub use kahan::KahanSum;
pub use material::{Material, MaterialError};
pub use taylor_green::TaylorGreen3D;
pub use timestep::{CflControl, LocalAdvance};

/// Picks discrete schemes and synthesizes conservative interface stencils.
///
/// The scheme table itself is populated once the parser-driven lowering exists;
/// the CPU reference implementations in this crate are what it will target.
#[derive(Debug, Default)]
pub struct Discretizer;
