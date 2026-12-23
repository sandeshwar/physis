//! Field export for tools outside the language core.
//!
//! Blueprint 4.2 keeps Physis out of the rendering business: the solver emits
//! physical state, and external programs display it. This crate is that seam.
//! It reads nothing back from a simulation and adds no physics; it only
//! serialises a [`physis_discir::Scalar2D`] into a format another program can
//! open.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`vti`] | VTK XML `ImageData` (`.vti`) writer and round-trip reader |
//! | [`png`] | Minimal RGBA PNG encoder built on stored deflate blocks |
//! | [`heatmap`] | Colour ramp and nearest-neighbour rasteriser for PNG output |
//!
//! Two-dimensional fields only: `physis-discir` has no `Scalar3D` yet, so
//! there is nothing to serialise as a 3D image. See ADR 0012.
//!
//! ```
//! use physis_discir::{Grid2D, Location, Scalar2D};
//! use physis_io::{HeatmapOptions, VtiImage, render_heatmap};
//!
//! let grid = Grid2D::square(1.0, 4).unwrap();
//! let field = Scalar2D::from_fn(grid, Location::Cell, |x, _| x);
//!
//! let vti = VtiImage::from_scalar(&field, "x");
//! let bytes = vti.to_bytes();
//! assert_eq!(VtiImage::from_bytes(&bytes).unwrap().values, vti.values);
//!
//! let image = render_heatmap(&field, &HeatmapOptions::new(8, 8)).unwrap();
//! assert_eq!((image.width(), image.height()), (8, 8));
//! ```

#![forbid(unsafe_code)]

pub mod heatmap;
pub mod png;
pub mod vti;

pub use heatmap::{HeatmapOptions, RAMP, ramp_color, render_heatmap};
pub use png::{PngError, RgbaImage, encode_png, write_png};
pub use vti::{VtiError, VtiImage, read_vti, write_vti};
