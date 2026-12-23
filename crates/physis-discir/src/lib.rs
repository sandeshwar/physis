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

pub mod case;
pub mod conservation;
pub mod field;
pub mod flow;
pub mod flux;
pub mod grid;
pub mod kahan;
pub mod material;
pub mod tiled;
pub mod timestep;

pub use case::{
    DURATION, HotSphereCase, RunReport, SPHERE_RADIUS, SPHERE_TEMPERATURE, WATER_TEMPERATURE,
};
pub use conservation::{ConservationLedger, ConservationReport, HeatCapacity};
pub use field::{FaceVector2D, Field2D, Scalar2D, Vector2D};
pub use flux::{
    AdvectionDiffusion, AdvectionScheme, FaceFluxes, FluxBalance, Step, StepError, TimeScheme,
    face_fluxes,
};
pub use grid::{Bc, Bounds, Grid2D, GridError, Location, Region};
pub use kahan::KahanSum;
pub use material::{Material, MaterialError};
pub use timestep::{CflControl, LocalAdvance};

/// Picks discrete schemes and synthesizes conservative interface stencils.
///
/// The scheme table itself is populated once the parser-driven lowering exists;
/// the CPU reference implementations in this crate are what it will target.
#[derive(Debug, Default)]
pub struct Discretizer;
