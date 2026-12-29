//! Mesh data types, quality diagnostics and repair for Physis.
//!
//! This crate is the shared mesh vocabulary for the Physis mesh
//! pipeline:
//!
//! - [`mesh`] defines the core element types [`TetMesh`], [`TriMesh`] and
//!   [`HexMesh`], the [`Point`] alias, signed-volume helpers, bounding
//!   boxes and the [`MeshError`] type;
//! - [`quality`] computes element-quality diagnostics for tetrahedral and
//!   triangular meshes;
//! - [`repair`] welds duplicate nodes, flips inverted tetrahedra, removes
//!   degenerate elements and drops orphan nodes;
//! - [`io`], [`sdf`] and [`refine`] provide mesh file I/O, signed-distance
//!   field surface extraction and mesh refinement.
//!
//! Meshes are plain node/element index buffers. Elements refer to nodes by
//! index; call `validate` on a mesh to check that it is non-empty and that
//! every element index is in range before handing it to a consumer.

pub mod cutcell;
pub mod delaunay;
pub mod delaunay3d;
pub mod io;
pub mod mesh;
pub mod prism;
pub mod quality;
pub mod refine;
pub mod remesh;
pub mod repair;
pub mod sdf;

pub use mesh::{HexMesh, MeshError, Point, TetMesh, TriMesh, bounding_box, tet_volume};
pub use quality::{SurfaceQualityReport, TetQualityReport, surface_quality, tet_quality};
pub use repair::{RepairReport, repair_tets};
