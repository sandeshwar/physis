//! Immersed no-slip by Brinkman penalization.
//!
//! The body is represented by a cell mask ([`Region`]); a face touching a body
//! cell is assigned the drag term `-(v - v_s) / η`. Integrating that term
//! exactly over a step relaxes the face velocity toward the solid velocity,
//!
//! ```text
//! v ← v_s + (v - v_s) exp(-dt / η),
//! ```
//!
//! which is unconditionally stable and drives `v → v_s` as the penalty time
//! `η → 0`. At a steady state the residual slip scales linearly with `η`
//! (the drag balances the inviscid flux through the interface), so halving the
//! penalty halves the slip — the first-order convergence the tests check.

use crate::field::Scalar2D;
use crate::grid::{Grid2D, Region};

/// Brinkman penalization parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brinkman {
    /// Penalty time `η` in seconds; smaller is a stiffer, better no-slip.
    pub penalty_time: f64,
    /// Velocity of the body centre the penalty enforces, in m/s (zero for a
    /// fixed sphere).
    pub solid_velocity: [f64; 2],
    /// Angular velocity of the body about [`Self::solid_pivot`], in rad/s.
    pub solid_angular_velocity: f64,
    /// Pivot of the body's rotation (its centre), in metres.
    pub solid_pivot: [f64; 2],
    /// Penalization passes per step, applied before the pressure projection;
    /// the projection itself keeps the body faces fixed at their penalized
    /// value.
    pub passes: usize,
}

impl Brinkman {
    /// A stationary body with penalty time `penalty_time`.
    pub fn new(penalty_time: f64) -> Self {
        Self {
            penalty_time,
            solid_velocity: [0.0, 0.0],
            solid_angular_velocity: 0.0,
            solid_pivot: [0.0, 0.0],
            passes: 2,
        }
    }

    /// A body moving with a prescribed velocity.
    pub fn moving(penalty_time: f64, solid_velocity: [f64; 2]) -> Self {
        Self {
            penalty_time,
            solid_velocity,
            solid_angular_velocity: 0.0,
            solid_pivot: [0.0, 0.0],
            passes: 2,
        }
    }

    /// The rigid-body velocity at `point`: centre translation plus the
    /// tangential field `ω × (x - x_c)` of the rotation.
    pub fn solid_velocity_at(&self, point: [f64; 2]) -> [f64; 2] {
        let dx = point[0] - self.solid_pivot[0];
        let dy = point[1] - self.solid_pivot[1];
        [
            self.solid_velocity[0] - self.solid_angular_velocity * dy,
            self.solid_velocity[1] + self.solid_angular_velocity * dx,
        ]
    }

    /// Per-step decay factor `exp(-dt / η)`.
    pub fn decay(&self, dt: f64) -> f64 {
        (-dt / self.penalty_time).exp()
    }
}

/// Which faces the body penalizes, for both velocity components.
pub(crate) struct FaceMask {
    pub u: Vec<bool>,
    pub v: Vec<bool>,
}

impl FaceMask {
    /// Marks every face whose adjacent cell is part of the body, wrapping
    /// across periodic seams so duplicate boundary faces stay consistent.
    pub fn build(grid: &Grid2D, body: &Region, wrap: [bool; 2]) -> Self {
        let (nx, ny) = (grid.nx(), grid.ny());
        let mut u = vec![false; (nx + 1) * ny];
        for j in 0..ny {
            for i in 0..=nx {
                let west = if i > 0 {
                    body.contains(i - 1, j)
                } else {
                    wrap[0] && body.contains(nx - 1, j)
                };
                let east = if i < nx {
                    body.contains(i, j)
                } else {
                    wrap[0] && body.contains(0, j)
                };
                u[i + j * (nx + 1)] = west || east;
            }
        }
        let mut v = vec![false; nx * (ny + 1)];
        for j in 0..=ny {
            for i in 0..nx {
                let south = if j > 0 {
                    body.contains(i, j - 1)
                } else {
                    wrap[1] && body.contains(i, ny - 1)
                };
                let north = if j < ny {
                    body.contains(i, j)
                } else {
                    wrap[1] && body.contains(i, 0)
                };
                v[i + j * nx] = south || north;
            }
        }
        Self { u, v }
    }

    /// Whether `x` face `(i, j)` is penalized.
    pub fn u_at(&self, grid: &Grid2D, i: usize, j: usize) -> bool {
        self.u[i + j * (grid.nx() + 1)]
    }

    /// Whether `y` face `(i, j)` is penalized.
    pub fn v_at(&self, grid: &Grid2D, i: usize, j: usize) -> bool {
        self.v[i + j * grid.nx()]
    }
}

/// Applies one implicit penalization pass; returns the velocity change, so the
/// caller can book it as a drag impulse.
pub(crate) fn penalize(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    mask: &FaceMask,
    brinkman: &Brinkman,
    dt: f64,
) -> ([f64; 2], [f64; 2]) {
    let decay = brinkman.decay(dt);
    let (nx, ny) = (grid.nx(), grid.ny());
    let [x0, y0] = grid.origin();
    let mut delta_u = 0.0;
    let mut delta_v = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            if mask.u_at(grid, i, j) {
                let point = [x0 + i as f64 * grid.dx(), y0 + (j as f64 + 0.5) * grid.dy()];
                let target = brinkman.solid_velocity_at(point)[0];
                let old = u.value(i as isize, j as isize);
                let new = target + (old - target) * decay;
                u.set(i, j, [new]);
                delta_u += new - old;
            }
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            if mask.v_at(grid, i, j) {
                let point = [x0 + (i as f64 + 0.5) * grid.dx(), y0 + j as f64 * grid.dy()];
                let target = brinkman.solid_velocity_at(point)[1];
                let old = v.value(i as isize, j as isize);
                let new = target + (old - target) * decay;
                v.set(i, j, [new]);
                delta_v += new - old;
            }
        }
    }
    (
        [delta_u, delta_v],
        [brinkman.solid_velocity[0], brinkman.solid_velocity[1]],
    )
}

/// Largest slip speed relative to the solid velocity on any face touching the body.
pub(crate) fn slip_speed(
    u: &Scalar2D,
    v: &Scalar2D,
    grid: &Grid2D,
    mask: &FaceMask,
    brinkman: &Brinkman,
) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let [x0, y0] = grid.origin();
    let mut slip: f64 = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            if mask.u_at(grid, i, j) {
                let point = [x0 + i as f64 * grid.dx(), y0 + (j as f64 + 0.5) * grid.dy()];
                let target = brinkman.solid_velocity_at(point)[0];
                slip = slip.max((u.value(i as isize, j as isize) - target).abs());
            }
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            if mask.v_at(grid, i, j) {
                let point = [x0 + (i as f64 + 0.5) * grid.dx(), y0 + j as f64 * grid.dy()];
                let target = brinkman.solid_velocity_at(point)[1];
                slip = slip.max((v.value(i as isize, j as isize) - target).abs());
            }
        }
    }
    slip
}
