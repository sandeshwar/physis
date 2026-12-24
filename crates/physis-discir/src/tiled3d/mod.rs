//! The 3D reference stencil on a cubic brick decomposition of one domain.
//!
//! A [`TiledDomain3D`] lays a cubic brick decomposition over a [`Grid3D`] and
//! runs the existing [`face_fluxes3d`](crate::face_fluxes3d) stencil brick by
//! brick. Every brick is a `Grid3D`-shaped cube with the same cell size as the
//! parent grid; before each substep a brick gathers a one-cell halo from its
//! 26 surrounding neighbours (or from the domain boundary condition) into its
//! own padded field, so no interior array is shared between bricks. One layer
//! suffices for the first-order upwind reconstruction: a face reads only its
//! adjacent upstream cell. (The second-order reconstruction, rejected on this
//! path, would need two layers.) Only the fluxes on faces between bricks are
//! exchanged, through a face-keyed buffer using the global
//! [`Cell3`](physis_space::Cell3)/[`Face3`](physis_space::advect3d::Face3)
//! convention of `physis_space::advect3d`: a shared face carries one `f64` that
//! both bricks read, so the transfer is antisymmetric by construction and
//! total mass is conserved exactly however the domain is cut.
//!
//! Per-brick activity (max gradient or local CFL) drives the 2–4 time-step
//! buckets and the sleep threshold of [`Schedule3`](physis_space::Schedule3);
//! the bookkeeping is reported in [`TiledRunReport3D`], including the work
//! saved against an all-finest run.
//!
//! # Cost
//!
//! As in 2D, tiling is *not* faster at the sizes this crate is tested at.
//! Every substep rebuilds one padded field per brick and copies its 26-brick
//! halo, and each brick computes the flux through its whole padded cube. On a
//! `32x32x32` grid over 30 intervals (release build), the `4x4x4` cut takes
//! about 616 ms against 336 ms for the single-brick tiled run and 126 ms for
//! the dense [`Scalar3D::advance`](crate::field3d::Scalar3D::advance) path
//! with Euler/upwind — about 1.8x the single-brick run and 4.9x the dense
//! solver. The benefit of the decomposition is adaptivity — bricks in a
//! quiescent region are skipped or advanced at the coarse pace — not raw
//! throughput.
//!
//! ```
//! use physis_discir::tiled3d::TiledDomain3D;
//! use physis_discir::*;
//!
//! let grid = Grid3D::cube(1.0, 16).unwrap();
//! let model = AdvectionDiffusion3D::uniform(&grid, [0.2, 0.0, 0.0], 1.0e-3)
//!     .with_scheme(AdvectionScheme::Upwind)
//!     .with_bounds(Bounds3D::periodic());
//! let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
//!     (-((x - 0.3) * (x - 0.3) + (y - 0.5) * (y - 0.5) + (z - 0.5) * (z - 0.5)) / 0.01).exp()
//! });
//! field.set_bounds(Bounds3D::periodic());
//! let mut domain = TiledDomain3D::from_field(&field, [2, 2, 2], model).unwrap();
//! domain.schedule_mut().config_mut().dt = 1.0e-3;
//! let report = domain.run(10);
//! assert!(report.scalar_drift_relative() < 1e-12);
//! ```

mod domain;
mod exchange;
mod report;

pub use crate::tiled::{Activity, Bucket, BucketTally};
pub use domain::{TiledDomain3D, TiledError3D, TiledInterval3D};
pub use report::TiledRunReport3D;
