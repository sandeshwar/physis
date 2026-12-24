//! Face-keyed flux exchange between 3D bricks.
//!
//! The buffer follows the convention of `physis_space::advect3d::FluxBuffer3`:
//! a [`Face3`] is the face on the high side of its [`Cell3`], keyed in global
//! finest-cell coordinates, and a shared face has exactly one entry. A brick
//! that computes a border face publishes it here; every brick that needs the
//! face reads the published value back, so both sides of an exchange apply the
//! same `f64` and the transfer cancels exactly.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use physis_space::Cell3;
use physis_space::advect3d::{Axis3, Face3};

/// Fluxes published by the bricks built in one substep.
#[derive(Clone, Debug, Default)]
pub(crate) struct FaceExchange3 {
    faces: BTreeMap<Face3, f64>,
}

impl FaceExchange3 {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Publishes the flux through `face`.
    ///
    /// Two bricks that compute the same shared face must agree bit for bit;
    /// the returned flag is `false` when the face was already present.
    pub(crate) fn publish(&mut self, face: Face3, flux: f64) -> bool {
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
    pub(crate) fn rate(&self, face: Face3) -> f64 {
        self.faces.get(&face).copied().unwrap_or(0.0)
    }

    /// Largest magnitude among `faces`, ignoring unpublished ones.
    pub(crate) fn max_abs(&self, faces: impl IntoIterator<Item = Face3>) -> f64 {
        faces
            .into_iter()
            .map(|face| self.rate(face).abs())
            .fold(0.0, f64::max)
    }
}

/// Builds the global `Face3` of the x-face at `local` inside a brick.
///
/// `local[0]` is the face index in `0..=side` (face `k` sits between brick
/// cells `k - 1` and `k`), `local[1]` the row and `local[2]` the layer of the
/// cell on the low side of the face.
pub(crate) fn x_face(origin: [usize; 3], side: usize, local: [usize; 3]) -> Face3 {
    debug_assert!(local[0] <= side && local[1] < side && local[2] < side);
    Face3 {
        cell: Cell3::new(
            origin[0] as i64 + local[0] as i64 - 1,
            origin[1] as i64 + local[1] as i64,
            origin[2] as i64 + local[2] as i64,
        ),
        axis: Axis3::X,
    }
}

/// Builds the global `Face3` of the y-face at `local` inside a brick.
///
/// `local[1]` is the face index in `0..=side`, `local[0]` the column and
/// `local[2]` the layer of the cell on the low side of the face.
pub(crate) fn y_face(origin: [usize; 3], side: usize, local: [usize; 3]) -> Face3 {
    debug_assert!(local[0] < side && local[1] <= side && local[2] < side);
    Face3 {
        cell: Cell3::new(
            origin[0] as i64 + local[0] as i64,
            origin[1] as i64 + local[1] as i64 - 1,
            origin[2] as i64 + local[2] as i64,
        ),
        axis: Axis3::Y,
    }
}

/// Builds the global `Face3` of the z-face at `local` inside a brick.
///
/// `local[2]` is the face index in `0..=side`, `local[0]` the column and
/// `local[1]` the row of the cell on the low side of the face.
pub(crate) fn z_face(origin: [usize; 3], side: usize, local: [usize; 3]) -> Face3 {
    debug_assert!(local[0] < side && local[1] < side && local[2] <= side);
    Face3 {
        cell: Cell3::new(
            origin[0] as i64 + local[0] as i64,
            origin[1] as i64 + local[1] as i64,
            origin[2] as i64 + local[2] as i64 - 1,
        ),
        axis: Axis3::Z,
    }
}
