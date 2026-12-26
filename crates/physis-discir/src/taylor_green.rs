//! The divergence-free Taylor–Green velocity field on the periodic unit cube.
//!
//! On `[0, 1]³` with the fundamental wavenumber `k = 2π`,
//!
//! ```text
//! u =  A sin(kx) cos(ky) cos(kz)
//! v = -A cos(kx) sin(ky) cos(kz)
//! w =  0
//! ```
//!
//! has zero divergence, vanishes on the six cube walls and is the standard
//! smooth non-uniform vortex used to exercise a fully three-dimensional flow.
//! [`TaylorGreen3D::face_velocity`] samples it on the staggered faces of a
//! [`Grid3D`], using the same face positions as [`crate::IncompressibleFlow3D`].

use std::f64::consts::TAU;

use crate::field3d::{FaceVector3D, Scalar3D};
use crate::grid3d::{Bounds3D, Grid3D};

/// The Taylor–Green velocity on the periodic unit cube, with amplitude in m/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaylorGreen3D {
    amplitude: f64,
}

impl TaylorGreen3D {
    /// A Taylor–Green field of the given amplitude in m/s.
    ///
    /// # Panics
    ///
    /// Panics when `amplitude` is not finite.
    pub fn new(amplitude: f64) -> Self {
        assert!(
            amplitude.is_finite(),
            "a Taylor–Green amplitude must be finite"
        );
        Self { amplitude }
    }

    /// Peak speed of the continuum field, in m/s.
    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }

    /// Velocity at the point `(x, y, z)` on the periodic unit cube, in m/s.
    pub fn velocity_at(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        let (sx, cx) = (TAU * x).sin_cos();
        let (sy, cy) = (TAU * y).sin_cos();
        let cz = (TAU * z).cos();
        [
            self.amplitude * sx * cy * cz,
            -self.amplitude * cx * sy * cz,
            0.0,
        ]
    }

    /// Samples the field onto the staggered faces of a periodic grid.
    pub fn face_velocity(&self, grid: &Grid3D) -> FaceVector3D {
        let [x0, y0, z0] = grid.origin();
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let mut x = Scalar3D::x_face(grid.clone());
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..=grid.nx() {
                    let px = x0 + i as f64 * dx;
                    let py = y0 + (j as f64 + 0.5) * dy;
                    let pz = z0 + (k as f64 + 0.5) * dz;
                    let value = self.velocity_at(px, py, pz)[0];
                    x.set(i, j, k, [value]);
                }
            }
        }
        let mut y = Scalar3D::y_face(grid.clone());
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    let px = x0 + (i as f64 + 0.5) * dx;
                    let py = y0 + j as f64 * dy;
                    let pz = z0 + (k as f64 + 0.5) * dz;
                    let value = self.velocity_at(px, py, pz)[1];
                    y.set(i, j, k, [value]);
                }
            }
        }
        let mut z = Scalar3D::z_face(grid.clone());
        for k in 0..=grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let px = x0 + (i as f64 + 0.5) * dx;
                    let py = y0 + (j as f64 + 0.5) * dy;
                    let pz = z0 + k as f64 * dz;
                    let value = self.velocity_at(px, py, pz)[2];
                    z.set(i, j, k, [value]);
                }
            }
        }
        let mut velocity = FaceVector3D { x, y, z };
        velocity.set_bounds(Bounds3D::periodic());
        velocity
    }
}
