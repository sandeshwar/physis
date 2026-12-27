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

use crate::{Bc, Bounds3D, Grid3D};

/// Fluxes published by the bricks built in one substep.
#[derive(Clone, Debug, Default)]
pub(crate) struct FaceExchange3 {
    faces: BTreeMap<Face3, f64>,
    periodic_high: [Option<i64>; 3],
}

impl FaceExchange3 {
    pub(crate) fn new(grid: &Grid3D, bounds: Bounds3D) -> Self {
        Self {
            faces: BTreeMap::new(),
            periodic_high: [
                (bounds.left == Bc::Periodic && bounds.right == Bc::Periodic)
                    .then_some(grid.nx() as i64 - 1),
                (bounds.bottom == Bc::Periodic && bounds.top == Bc::Periodic)
                    .then_some(grid.ny() as i64 - 1),
                (bounds.back == Bc::Periodic && bounds.front == Bc::Periodic)
                    .then_some(grid.nz() as i64 - 1),
            ],
        }
    }

    // Both ends of a periodic axis are the same physical face. A sleeping
    // brick must see a flux published at the opposite end of the domain.
    fn canonical(&self, mut face: Face3) -> Face3 {
        let (coordinate, high) = match face.axis {
            Axis3::X => (&mut face.cell.x, self.periodic_high[0]),
            Axis3::Y => (&mut face.cell.y, self.periodic_high[1]),
            Axis3::Z => (&mut face.cell.z, self.periodic_high[2]),
        };
        if Some(*coordinate) == high {
            *coordinate = -1;
        }
        face
    }

    /// Close faces whose transfer was too small to wake their other owner.
    pub(crate) fn close(&mut self, faces: impl IntoIterator<Item = Face3>) {
        for face in faces {
            self.faces.remove(&self.canonical(face));
        }
    }

    /// Publishes the flux through `face`.
    ///
    /// Two bricks that compute the same shared face must agree bit for bit;
    /// the returned flag is `false` when the face was already present.
    pub(crate) fn publish(&mut self, face: Face3, flux: f64) -> bool {
        let key = self.canonical(face);
        match self.faces.entry(key) {
            Entry::Vacant(slot) => {
                slot.insert(flux);
                true
            }
            Entry::Occupied(mut slot) => {
                // If the two user-supplied periodic endpoint velocities differ,
                // prefer the low face, independently of brick iteration order.
                if face != key {
                    return false;
                }
                if key.cell.x == -1 || key.cell.y == -1 || key.cell.z == -1 {
                    slot.insert(flux);
                    return false;
                }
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
        self.faces
            .get(&self.canonical(face))
            .copied()
            .unwrap_or(0.0)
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
