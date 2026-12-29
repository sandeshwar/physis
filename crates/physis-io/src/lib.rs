//! Field export for tools outside the language core.
//!
//! Blueprint 4.2 keeps Physis out of the rendering business: the solver emits
//! physical state, and external programs display it. This crate is that seam.
//! It reads nothing back from a simulation and adds no physics; it only
//! serialises fields into formats another program can open.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`vti`] | VTK XML `ImageData` (`.vti`) writers and round-trip reader |
//! | [`pvd`] | ParaView collection (`.pvd`) index and appending `SeriesWriter` |
//! | [`png`] | Minimal RGBA PNG encoder built on stored deflate blocks |
//! | [`heatmap`] | 256-entry inferno LUT, area-aware rasteriser and annotated figure renderer |
//!
//! Two- and three-dimensional fields are both supported: a [`VtiImage`] holds
//! one scalar over a lattice, and a [`VtiFrame`] holds several point arrays
//! (a velocity and its magnitude). A [`SeriesWriter`] indexes per-frame
//! `.vti` files into a `.pvd` that ParaView opens as an animation. See ADR
//! 0012.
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

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "hdf5")]
mod hdf5_link;

pub mod formats;
pub mod heatmap;
pub mod png;
pub mod pvd;
pub mod viz;
pub mod vti;

pub use heatmap::{
    FigureOptions, HeatmapOptions, INFERNO, RAMP, Sampling, ramp_color, render_heatmap,
    render_heatmap_figure,
};
pub use png::{PngError, RgbaImage, encode_png, write_png};
pub use pvd::{Pvd, PvdError, PvdFrame, SeriesWriter};
pub use vti::{
    VtiError, VtiField, VtiFrame, VtiImage, read_vti, write_vti, write_vti_frame, write_vti3d,
};
