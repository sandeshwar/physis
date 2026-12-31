//! Material point method (MPM) for large-deformation soft bodies.
//!
//! Blueprint §6.2 makes MPM the discretisation the compiler must pick for
//! large-deformation soft tissue and fracture, and §5.4 is the tissue example
//! that motivates it: a body that folds, shears and tears has no natural
//! Lagrangian mesh and no small-strain assumption, so the constitutive law is
//! evaluated at material points that carry their own history while the
//! equations of motion are solved on a fixed background grid.
//!
//! This crate is the CPU reference implementation of that scheme in 3D:
//!
//! - [`particle::Particle`] — mass, rest volume, position, velocity and the
//!   deformation gradient `F`, plus the APIC affine velocity gradient.
//! - [`grid::NodeGrid`] — the MPM nodes at the corners of a
//!   [`physis_discir::Grid3D`] lattice, with free-slip or no-slip walls.
//! - [`transfer`] — quadratic B-spline weights (27 nodes per particle) in both
//!   directions, with the mass scatter made exactly conservative.
//! - [`material::NeoHookean`] — a neo-Hookean solid in Lamé parameters, its
//!   Kirchhoff stress and strain energy, and the wave speeds they imply.
//! - [`solver::Mpm`] — the step: particle-to-grid, grid update with gravity,
//!   grid-to-particle, advection, and a per-step report of total momentum,
//!   total energy and the largest particle displacement.
//!
//! Every step returns a [`solver::StepReport`] so drift is measured, not
//! assumed. The acceptance figures (free fall, wave speed, mass, energy) are
//! in the integration tests and in `docs/adr/0013-material-point-method.md`.
//! The material regimes are additionally exercised on bars along `z` (both
//! `PlasticConfig::axis` and `FractureConfig::axis` select the loading and
//! axial-reporting axis) in `tests/material_3d.rs`: 3D elastic wave speed, J2
//! uniaxial yield, damage fracture energy and the APIC resampling energy
//! bound.
//!
//! ```no_run
//! use physis_discir::Grid3D;
//! use physis_mpm::{Mpm, MpmConfig, NeoHookean, block};
//!
//! let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
//! let particles = block([0.35, 0.35, 0.35], [0.65, 0.65, 0.65], 0.05, 1000.0).unwrap();
//! let geometry = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 40, 40, 40).unwrap();
//! let mut config = MpmConfig::new(1.0e-3);
//! config.gravity = [0.0, 0.0, -9.81];
//!
//! let mut mpm = Mpm::new(geometry, material, particles, config);
//! let report = mpm.run(50).unwrap();
//! println!("energy {:.6} J, displacement {:.4} m", report.total_energy, report.max_displacement);
//! assert_eq!(report.particle_mass, report.transferred_mass);
//! ```

pub mod coupling;
mod crack;
pub mod damage;
pub mod grid;
pub mod mat3;
pub mod material;
pub mod particle;
pub mod plastic_damage;
pub mod plasticity;
pub mod resample;
pub mod solver;
pub mod sum;
pub mod transfer;
pub mod viscoelastic;

pub use grid::{NodeGrid, Wall, Walls};
pub use mat3::Mat3;
pub use material::{MaterialError, NeoHookean};
pub use particle::{BodyError, Particle, block};
pub use plastic_damage::{
    PlasticDamage, PlasticDamageBody, PlasticDamageConfig, PlasticDamageReport, PlasticDamageState,
};
pub use plasticity::{J2Plasticity, PlasticBody, PlasticConfig, PlasticState};
pub use resample::{
    ResampleConfig, ResampleError, ResampleReport, ResampledMpm, ResampledStep, max_extent,
    max_stretch, resample,
};
pub use solver::{Mpm, MpmConfig, StepError, StepReport};
pub use sum::{ExactSum, Kahan};
pub use transfer::{STENCIL, ScatterAudit, Stencil, TransferScheme, gather, scatter, stencil};
pub use viscoelastic::{Viscoelastic, ViscoelasticBody, ViscoelasticState};
