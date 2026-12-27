//! The reference stencil on a brick decomposition of one physical domain.
//!
//! A [`TiledDomain`] lays a rectangular brick decomposition over a [`Grid2D`]
//! and runs the existing [`AdvectionDiffusion`](crate::flux::AdvectionDiffusion)
//! flux stencil brick by brick. Every brick is a `Grid2D`-shaped tile with the
//! same cell size as the parent grid; before each substep a brick gathers a
//! one-cell halo from its neighbours (or from the domain boundary condition)
//! into its own padded field, so no interior array is shared between bricks.
//! One layer suffices for the first-order upwind reconstruction: a face reads
//! only its adjacent upstream cell. (The second-order reconstruction, rejected
//! on this path, would need two layers.) Only the fluxes on faces
//! between bricks are exchanged, through a face-keyed buffer using the global
//! [`Cell`]/[`Face`](physis_space::advect::Face) convention of
//! `physis_space::advect::FluxBuffer`: a shared face carries one `f64` that
//! both bricks read, so the transfer is antisymmetric by construction and
//! total mass is conserved exactly however the domain is cut.
//!
//! Because the stencil is expanded on a per-brick padded field, the tiled path
//! is limited to the nearest-neighbour [`AdvectionScheme::Upwind`] reconstruction
//! (second-order upwind would need a third halo layer). Per-brick activity (max
//! gradient or local CFL) drives two to four time-step buckets and the sleep threshold
//! of [`physis_space::Schedule`]; the bookkeeping is reported in
//! [`TiledRunReport`].
//!
//! # Cost
//!
//! Tiling is *not* faster at the sizes this crate is tested at. Every substep
//! rebuilds one padded field per brick and copies its halo, and each brick
//! recomputes the fluxes on its four border faces so that a shared face can be
//! published from either side. Measured by `tests/tiled_speed.rs` on `64x64`
//! cells over 120 intervals, the `4x4`-brick run takes about 92 ms against
//! 34 ms for the dense [`Scalar2D::advance`](crate::field::Scalar2D::advance)
//! path (release build, 2.7x) and 1.5x the single-brick tiled run. The
//! single-brick run already pays the padded gather, so the honest comparison
//! against the dense solver is the 2.7x. The benefit of the
//! decomposition is adaptivity — bricks in a quiescent region are skipped or
//! advanced at the coarse pace — not raw throughput; a GPU or shared-memory
//! backend is where the brick layout is expected to pay off.
//!
//! ```
//! use physis_discir::tiled::TiledDomain;
//! use physis_discir::*;
//!
//! let grid = Grid2D::square(1.0, 32).unwrap();
//! let model = AdvectionDiffusion::uniform(&grid, [0.2, 0.0], 1.0e-3)
//!     .with_scheme(AdvectionScheme::Upwind)
//!     .with_bounds(Bounds::periodic());
//! let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
//!     (-((x - 0.3) * (x - 0.3) + (y - 0.5) * (y - 0.5)) / 0.01).exp()
//! });
//! field.set_bounds(Bounds::periodic());
//! let mut domain = TiledDomain::from_field(&field, [2, 2], model).unwrap();
//! domain.schedule_mut().config_mut().dt = 1.0e-3;
//! let report = domain.run(10);
//! assert!(report.scalar_drift_relative() < 1e-12);
//! ```

mod domain;
mod exchange;
mod report;

pub use domain::{Activity, TiledDomain, TiledError, TiledInterval};
pub use report::{Bucket, BucketTally, TiledRunReport};
