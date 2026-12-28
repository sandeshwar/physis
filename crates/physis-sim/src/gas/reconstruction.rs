//! Piecewise linear primitive reconstruction. The primitive Euler equations
//! predict the half-step state using slopes from every active direction.
use super::{Boundary, Cell, Gas};
use std::array::from_fn;

fn mc(l: f64, c: f64, r: f64) -> f64 {
    let a = c - l;
    let b = r - c;
    if a.is_sign_positive() != b.is_sign_positive() {
        return 0.;
    }
    (0.5 * (r - l))
        .abs()
        .min(2. * a.abs())
        .min(2. * b.abs())
        .copysign(a)
}

fn slope(gas: &Gas, q: &[Cell], i: usize, a: usize, stride: usize) -> Cell {
    let n = gas.shape[a];
    let pos = i / stride % n;
    if (pos == 0 || pos + 1 == n) && gas.boundary[a] != Boundary::Periodic {
        return Cell::still(0., 0.);
    }
    let wrap = (n - 1) * stride;
    let l = q[if pos > 0 { i - stride } else { i + wrap }];
    let c = q[i];
    let r = q[if pos + 1 < n { i + stride } else { i - wrap }];
    Cell {
        density: mc(l.density, c.density, r.density),
        pressure: mc(l.pressure, c.pressure, r.pressure),
        velocity: from_fn(|k| mc(l.velocity[k], c.velocity[k], r.velocity[k])),
    }
}

impl Gas {
    /// Enable MUSCL-Hancock reconstruction for the ideal gas flux. The
    /// predictor uses the Euler equations. Diffusion, viscous stresses and
    /// species transport retain their existing time integration. Near a
    /// discontinuity the limiter may locally reduce to constant states.
    pub fn with_muscl(mut self) -> Result<Self, String> {
        if self.time != 0. {
            return Err("reconstruction requires fresh gas".into());
        }
        self.muscl = true;
        Ok(self)
    }

    pub(super) fn predict(&self, q: &[Cell], strides: [usize; 3], dt: f64, mid: &mut [Cell]) {
        mid.copy_from_slice(q);
        for (a, stride) in strides.into_iter().enumerate() {
            if self.shape[a] == 1 {
                continue;
            }
            let scale = 0.5 * dt / self.spacing[a];
            for (i, p) in mid.iter_mut().enumerate() {
                let s = slope(self, q, i, a, stride);
                let c = q[i];
                let u = c.velocity[a];
                p.density -= scale * (u * s.density + c.density * s.velocity[a]);
                p.pressure -= scale * (u * s.pressure + self.gamma * c.pressure * s.velocity[a]);
                for k in 0..3 {
                    p.velocity[k] -= scale * u * s.velocity[k];
                }
                p.velocity[a] -= scale * s.pressure / c.density;
            }
        }
    }

    // Scratch storage is linear in the cell count, independent of dimension.
    // Recompute slopes per axis, avoiding three additional full-grid fields.
    pub(super) fn reconstruct(
        &self,
        q: &[Cell],
        mid: &[Cell],
        a: usize,
        stride: usize,
        faces: &mut [[Cell; 2]],
    ) {
        for (i, pair) in faces.iter_mut().enumerate() {
            let s = slope(self, q, i, a, stride);
            let c = mid[i];
            *pair = [-0.5, 0.5].map(|sign| Cell {
                density: c.density + sign * s.density,
                pressure: c.pressure + sign * s.pressure,
                velocity: from_fn(|k| c.velocity[k] + sign * s.velocity[k]),
            });
            if pair.iter().any(|f| {
                !(f.density > 0.
                    && f.pressure > 0.
                    && f.sound(self.gamma).is_normal()
                    && f.velocity.iter().all(|u| u.is_finite()))
            }) {
                *pair = [q[i]; 2];
            }
        }
    }
}
