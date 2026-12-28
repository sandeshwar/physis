//! Periodic cell problems: the effective tensor of a fine block.
//!
//! For a unit periodic cell `Y` with conductivity `k(y)`, the homogenised
//! tensor is obtained from two cell problems. Find `chi_i`, periodic and
//! zero-mean, such that the flux `k (e_i + grad chi_i)` is divergence free:
//!
//! ```text
//! -div( k (e_i + grad chi_i) ) = 0   in Y,      chi_i periodic
//! ```
//!
//! The effective tensor and the fine flux it reproduces are then
//!
//! ```text
//! K_ij = < k (e_i + grad chi_i) . e_j >,     F_i = < k (e_i + grad chi_i) >
//! ```
//!
//! both averages over the cell. `K` is symmetrised because the two-point flux
//! scheme is symmetric; the raw asymmetry is reported as a convergence check.
//!
//! The discretisation is a cell-centred finite-volume operator on a periodic
//! lattice with harmonic face conductivities. That choice is what makes
//! laminates exact: for layers normal to `x` the discrete flux is constant, so
//! `K_xx` is exactly the harmonic (series) mean of the cell values, and for
//! layers parallel to `x` the fluctuation vanishes and `K_xx` is exactly the
//! arithmetic (parallel) mean.

use crate::field::{FieldError, FineField};
use crate::linalg::{CgReport, cg};
use crate::tensor::{Bounds, Tensor, max_abs, mul_vec, symmetrise};

/// Default relative residual for the cell-problem solve.
pub const CELL_TOLERANCE: f64 = 1e-14;

/// Why an upscaling step failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UpscaleError {
    /// The fine field itself is invalid.
    Field(FieldError),
    /// The cell problem did not reach the requested residual.
    NotConverged(CgReport),
}

impl std::fmt::Display for UpscaleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Field(err) => write!(f, "invalid fine field: {err}"),
            Self::NotConverged(report) => write!(
                f,
                "cell problem stagnated after {} iterations at residual {:.3e}",
                report.iterations, report.residual
            ),
        }
    }
}

impl std::error::Error for UpscaleError {}

/// Effective tensor of a fine block plus the mean flux it reproduces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveMedium {
    /// Symmetrised effective conductivity.
    pub tensor: Tensor,
    /// Mean fine-grid flux under unit macroscopic gradient `e_i`.
    ///
    /// `flux[i]` is the vector `(F_x, F_y)` for a unit gradient along axis `i`.
    pub flux: [[f64; 2]; 2],
    /// `max |K_ij - K_ji| / max |K|` before symmetrisation.
    pub asymmetry: f64,
    /// Conjugate-gradient iterations for the `x` and `y` cell problems.
    pub iterations: [usize; 2],
}

impl EffectiveMedium {
    /// Arithmetic and harmonic bounds of the block this tensor came from.
    pub fn bounds(&self, k: &FineField) -> Bounds {
        Bounds::of(k)
    }

    /// How far the reproduced flux `K e_i` sits from the measured flux.
    pub fn flux_residual(&self) -> f64 {
        let mut worst: f64 = 0.0;
        for (i, flux) in self.flux.iter().enumerate() {
            let mut e = [0.0; 2];
            e[i] = 1.0;
            let predicted = mul_vec(&self.tensor, e);
            for d in 0..2 {
                worst = worst.max((predicted[d] - flux[d]).abs());
            }
        }
        worst / max_abs(&self.tensor).max(f64::MIN_POSITIVE)
    }
}

/// Harmonics-averaged face conductivities, `kx` on `-x` faces, `ky` on `-y`.
fn face_conductance(k: &FineField) -> (Vec<f64>, Vec<f64>) {
    let (nx, ny) = (k.nx(), k.ny());
    let mut kx = vec![0.0; nx * ny];
    let mut ky = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let left = k.at(i + nx - 1, j);
            let right = k.at(i, j);
            kx[j * nx + i] = harmonic_pair(left, right);
            let below = k.at(i, j + ny - 1);
            let above = k.at(i, j);
            ky[j * nx + i] = harmonic_pair(below, above);
        }
    }
    (kx, ky)
}

/// Harmonic mean of two positive conductivities, expressed without overflow.
pub fn harmonic_pair(a: f64, b: f64) -> f64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if hi == 0.0 {
        0.0
    } else {
        lo * (2.0 / (1.0 + lo / hi))
    }
}

/// Solves one periodic cell problem for a unit gradient along `axis`.
fn cell_problem(
    k: &FineField,
    kx: &[f64],
    ky: &[f64],
    axis: usize,
    tolerance: f64,
) -> (Vec<f64>, CgReport) {
    let (nx, ny) = (k.nx(), k.ny());
    let n = nx * ny;
    let at = |field: &[f64], i: usize, j: usize| field[(j % ny) * nx + (i % nx)];

    let weights = |p: usize| {
        let i = p % nx;
        let j = p / nx;
        [
            at(kx, i + 1, j),
            at(kx, i, j),
            at(ky, i, j + 1),
            at(ky, i, j),
        ]
    };

    // b_P = sum_faces w_f (e_axis . n_f) for the outward normal `n_f`.
    let mut b = vec![0.0; n];
    for j in 0..ny {
        for i in 0..nx {
            let [e, w, nn, s] = weights(j * nx + i);
            b[j * nx + i] = match axis {
                0 => e - w,
                _ => nn - s,
            };
        }
    }
    crate::linalg::project_zero_mean(&mut b);
    let b_norm = crate::linalg::norm2(&b);

    let diag: Vec<f64> = (0..n).map(|p| weights(p).iter().sum()).collect();
    let apply = |x: &[f64], y: &mut [f64]| {
        for j in 0..ny {
            for i in 0..nx {
                let p = j * nx + i;
                let [e, w, nn, s] = weights(p);
                y[p] = (e + w + nn + s) * x[p]
                    - e * at(x, i + 1, j)
                    - w * at(x, i + nx - 1, j)
                    - nn * at(x, i, j + 1)
                    - s * at(x, i, j + ny - 1);
            }
        }
    };

    if b_norm == 0.0 {
        return (
            vec![0.0; n],
            CgReport {
                iterations: 0,
                residual: 0.0,
                converged: true,
            },
        );
    }
    let mut chi: Vec<f64> = Vec::new();
    let mut report = CgReport {
        iterations: 0,
        residual: 0.0,
        converged: true,
    };
    if b_norm > 0.0 {
        let out = cg(n, apply, &diag, &b, tolerance, 20 * n + 100);
        chi = out.0;
        report = out.1;
    }
    crate::linalg::project_zero_mean(&mut chi);
    (chi, report)
}

/// Upscales a fine periodic block with the default tolerance.
pub fn upscale(k: &FineField) -> Result<EffectiveMedium, UpscaleError> {
    upscale_with_tolerance(k, CELL_TOLERANCE)
}

/// Upscales a fine periodic block, solving both cell problems.
///
/// The block is treated as one periodic cell: the boundary condition is
/// periodicity, not the surrounding coarse state. Recentring the fluctuation is
/// exact (the cell problem determines `chi` only up to a constant), so the
/// zero-mean projection does not change the flux.
pub fn upscale_with_tolerance(
    k: &FineField,
    tolerance: f64,
) -> Result<EffectiveMedium, UpscaleError> {
    let (nx, ny) = (k.nx(), k.ny());
    let (kx, ky) = face_conductance(k);
    let at = |field: &[f64], i: usize, j: usize| field[(j % ny) * nx + (i % nx)];

    let mut flux = [[0.0; 2]; 2];
    let mut iterations = [0usize; 2];
    for axis in 0..2 {
        let (chi, report) = cell_problem(k, &kx, &ky, axis, tolerance);
        if !report.converged {
            return Err(UpscaleError::NotConverged(report));
        }
        iterations[axis] = report.iterations;

        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut g = [0.0; 2];
        g[axis] = 1.0;
        for j in 0..ny {
            for i in 0..nx {
                let p = j * nx + i;
                let east = at(&kx, i + 1, j);
                let west = kx[p];
                let north = at(&ky, i, j + 1);
                let south = ky[p];
                let chi_p = chi[p];
                let chi_e = at(&chi, i + 1, j);
                let chi_w = at(&chi, i + nx - 1, j);
                let chi_n = at(&chi, i, j + 1);
                let chi_s = at(&chi, i, j + ny - 1);
                let d_xe = chi_e - chi_p + g[0];
                let d_xw = chi_p - chi_w + g[0];
                let d_yn = chi_n - chi_p + g[1];
                let d_ys = chi_p - chi_s + g[1];
                sum_x += 0.5 * (east * d_xe + west * d_xw);
                sum_y += 0.5 * (north * d_yn + south * d_ys);
            }
        }
        let n = (nx * ny) as f64;
        flux[axis] = [sum_x / n, sum_y / n];
    }

    let raw = [[flux[0][0], flux[0][1]], [flux[1][0], flux[1][1]]];
    let tensor = symmetrise(raw);
    let asymmetry = {
        let scale = max_abs(&tensor).max(f64::MIN_POSITIVE);
        ((raw[0][1] - raw[1][0]).abs()) / scale
    };
    Ok(EffectiveMedium {
        tensor,
        flux,
        asymmetry,
        iterations,
    })
}
