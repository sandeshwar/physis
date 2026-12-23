//! Face-keyed flux exchange between bricks.
//!
//! The buffer follows the convention of `physis_space::advect::FluxBuffer`: a
//! [`Face`] is the face on the high side of its [`Cell`], keyed in global
//! finest-cell coordinates, and a shared face has exactly one entry. A brick
//! that computes a border face publishes it here; every brick that needs the
//! face reads the published value back, so both sides of an exchange apply the
//! same `f64` and the transfer cancels exactly.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use physis_space::Cell;
use physis_space::advect::{Axis, Face};

/// Fluxes published by the bricks built in one substep.
#[derive(Clone, Debug, Default)]
pub(crate) struct FaceExchange {
    faces: BTreeMap<Face, f64>,
}

impl FaceExchange {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Publishes the flux through `face`.
    ///
    /// Two bricks that compute the same shared face must agree bit for bit;
    /// the returned flag is `false` when the face was already present.
    pub(crate) fn publish(&mut self, face: Face, flux: f64) -> bool {
        match self.faces.entry(face) {
            Entry::Vacant(slot) => {
                slot.insert(flux);
                true
            }
            Entry::Occupied(slot) => {
                debug_assert_eq!(
                    slot.get().to_bits(),
                    flux.to_bits(),
                    "bricks disagree on the flux through {face:?}"
                );
                false
            }
        }
    }

    /// Published flux through `face`; faces that were never built carry none.
    pub(crate) fn rate(&self, face: Face) -> f64 {
        self.faces.get(&face).copied().unwrap_or(0.0)
    }

    /// Largest magnitude among `faces`, ignoring unpublished ones.
    pub(crate) fn max_abs(&self, faces: impl IntoIterator<Item = Face>) -> f64 {
        faces
            .into_iter()
            .map(|face| self.rate(face).abs())
            .fold(0.0, f64::max)
    }
}

/// Builds the global `Face` of the x-face at `local` inside a brick.
///
/// `local[0]` is the face index in `0..=side` (face `k` sits between brick
/// cells `k - 1` and `k`), `local[1]` the row of the cell below the face.
pub(crate) fn x_face(origin: [usize; 2], side: usize, local: [usize; 2]) -> Face {
    debug_assert!(local[0] <= side && local[1] < side);
    Face {
        cell: Cell::new(
            origin[0] as i64 + local[0] as i64 - 1,
            origin[1] as i64 + local[1] as i64,
        ),
        axis: Axis::X,
    }
}

/// Builds the global `Face` of the y-face at `local` inside a brick.
///
/// `local[1]` is the face index in `0..=side`, `local[0]` the column of the
/// cell on the low side of the face.
pub(crate) fn y_face(origin: [usize; 2], side: usize, local: [usize; 2]) -> Face {
    debug_assert!(local[0] < side && local[1] <= side);
    Face {
        cell: Cell::new(
            origin[0] as i64 + local[0] as i64,
            origin[1] as i64 + local[1] as i64 - 1,
        ),
        axis: Axis::Y,
    }
}
