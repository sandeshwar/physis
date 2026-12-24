//! Stage 3 of the Physis pipeline: sparse hierarchical space IR.
//!
//! SpaceIR backs a continuous domain with a hierarchy of fixed-resolution
//! bricks keyed in Morton Z-order ([`Space`]), advances them on a 2–4 level
//! local time schedule ([`Schedule`]) driven by a local CFL budget, parks
//! quiescent regions in an analytical sleep state until a boundary flux wakes
//! them, and reports where a refinement trigger wants bricks split.
//!
//! ```
//! use physis_space::advect::{Advection, run};
//! use physis_space::schedule::{Schedule, ScheduleConfig};
//! use physis_space::{Cell, Space};
//!
//! let mut space = Space::new(3).unwrap();
//! space.alloc_rect(0, [0, 0], [1, 0]).unwrap(); // 16x8 finest cells
//! space.set(Cell::new(0, 0), 1.0);
//!
//! let mut schedule = Schedule::new(ScheduleConfig::default());
//! let report = run(
//!     &mut space,
//!     &mut schedule,
//!     &Advection::new([1.0, 0.0], 1.0),
//!     4,
//! );
//! assert!(report.mass_drift() < 1e-12);
//! ```
//!
//! The design and the alternatives rejected are recorded in
//! `docs/adr/0007-sparse-space-ir.md`.

pub mod advect;
pub mod advect3d;
pub mod key;
pub mod key3d;
pub mod refine;
pub mod refine3d;
pub mod schedule;
pub mod schedule3d;
pub mod space;
pub mod space3d;

pub use key::{Cell, Key};
pub use key3d::{Cell3, Key3};
pub use space::{MAX_LEVEL, MemoryReport, Space, SpaceError, TILE_SIDE, Tile};
pub use space3d::{MAX_LEVEL_3D, MemoryReport3, Space3, SpaceError3, TILE_SIDE_3D, Tile3};
