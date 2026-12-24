//! Periodic 3D cell problems: the effective tensor of a fine cubic block.
//!
//! The 3D analogue of [`crate::cell`]. For a unit periodic cell `Y` with
//! conductivity `k(y)`, find three periodic zero-mean fluctuations `chi_i`
//! satisfying `div(k (e_i + grad chi_i)) = 0`, then
//!
//! ```text
//! K_ij = < k (e_i + grad chi_i) . e_j >,     F_i = < k (e_i + grad chi_i) >
//! ```
//!
//! The discretisation is the cell-centred finite-volume operator on a periodic
//! cubic lattice with harmonic face conductivities. As in 2D that makes
//! laminates exact: across layers the discrete flux is constant and `K` is the
//! harmonic (series) mean; along layers the fluctuation vanishes and `K` is the
//! arithmetic (parallel) mean.

use crate::cell::{CELL_TOLERANCE, UpscaleError, harmonic_pair};
use crate::field3d::FineField3D;
use crate::linalg::{CgReport, cg, norm2, project_zero_mean};
use crate::tensor3d::{Bounds3, Tensor3, max_abs3, mul_vec3, symmetrise3};

/// Effective tensor of a fine cubic block plus the mean flux it reproduces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveMedium3 {
    /// Symmetrised effective conductivity.
    pub tensor: Tensor3,
    /// Mean fine-grid flux under unit macroscopic gradient `e_i`.
    ///
    /// `flux[i]` is the vector `(F_x, F_y, F_z)` for a unit gradient along
    /// axis `i`.
    pub flux: [[f64; 3]; 3],
    /// `max |K_ij - K_ji| / max |K|` before symmetrisation.
    pub asymmetry: f64,
    /// Conjugate-gradient iterations for the `x`, `y` and `z` cell problems.
    pub iterations: [usize; 3],
}

impl EffectiveMedium3 {
    /// Arithmetic and harmonic bounds of the block this tensor came from.
    pub fn bounds(&self, k: &FineField3D) -> Bounds3 {
        Bounds3::of(k)
    }

    /// How far the reproduced flux `K e_i` sits from the measured flux.
    pub fn flux_residual(&self) -> f64 {
        let mut worst: f64 = 0.0;
        for (i, flux) in self.flux.iter().enumerate() {
            let mut e = [0.0; 3];
            e[i] = 1.0;
            let predicted = mul_vec3(&self.tensor, e);
            for d in 0..3 {
                worst = worst.max((predicted[d] - flux[d]).abs());
            }
        }
        worst / max_abs3(&self.tensor).max(f64::MIN_POSITIVE)
    }
}

/// Harmonic face conductivities: `kx` on `-x` faces, `ky` on `-y`, `kz` on `-z`.
fn face_conductance3(k: &FineField3D) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (nx, ny, nz) = (k.nx(), k.ny(), k.nz());
    let n = nx * ny * nz;
    let mut kx = vec![0.0; n];
    let mut ky = vec![0.0; n];
    let mut kz = vec![0.0; n];
    for kk in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = (kk * ny + j) * nx + i;
                let here = k.at(i, j, kk);
                kx[p] = harmonic_pair(k.at(i + nx - 1, j, kk), here);
                ky[p] = harmonic_pair(k.at(i, j + ny - 1, kk), here);
                kz[p] = harmonic_pair(k.at(i, j, kk + nz - 1), here);
            }
        }
    }
    (kx, ky, kz)
}

/// Solves one periodic cell problem for a unit gradient along `axis`.
fn cell_problem3(
    k: &FineField3D,
    kx: &[f64],
    ky: &[f64],
    kz: &[f64],
    axis: usize,
    tolerance: f64,
) -> (Vec<f64>, CgReport) {
    let (nx, ny, nz) = (k.nx(), k.ny(), k.nz());
    let n = nx * ny * nz;
    let at = |field: &[f64], i: usize, j: usize, kk: usize| {
        let i = i % nx;
        let j = j % ny;
        let kk = kk % nz;
        field[(kk * ny + j) * nx + i]
    };

    let weights = |i: usize, j: usize, kk: usize| {
        [
            at(kx, i + 1, j, kk),
            at(kx, i, j, kk),
            at(ky, i, j + 1, kk),
            at(ky, i, j, kk),
            at(kz, i, j, kk + 1),
            at(kz, i, j, kk),
        ]
    };

    let mut b = vec![0.0; n];
    for kk in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let [e, w, nn, s, top, bot] = weights(i, j, kk);
                b[(kk * ny + j) * nx + i] = match axis {
                    0 => e - w,
                    1 => nn - s,
                    _ => top - bot,
                };
            }
        }
    }
    project_zero_mean(&mut b);
    let b_norm = norm2(&b);

    let mut diag = vec![0.0; n];
    for kk in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let [e, w, nn, s, top, bot] = weights(i, j, kk);
                diag[(kk * ny + j) * nx + i] = e + w + nn + s + top + bot;
            }
        }
    }
    let apply = |x: &[f64], y: &mut [f64]| {
        for kk in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = (kk * ny + j) * nx + i;
                    let [e, w, nn, s, top, bot] = weights(i, j, kk);
                    y[p] = (e + w + nn + s + top + bot) * x[p]
                        - e * at(x, i + 1, j, kk)
                        - w * at(x, i + nx - 1, j, kk)
                        - nn * at(x, i, j + 1, kk)
                        - s * at(x, i, j + ny - 1, kk)
                        - top * at(x, i, j, kk + 1)
                        - bot * at(x, i, j, kk + nz - 1);
                }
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
    let (mut chi, report) = cg(n, apply, &diag, &b, tolerance, 20 * n + 100);
    project_zero_mean(&mut chi);
    (chi, report)
}

/// Upscales a fine periodic cubic block with the default tolerance.
pub fn upscale3d(k: &FineField3D) -> Result<EffectiveMedium3, UpscaleError> {
    upscale3d_with_tolerance(k, CELL_TOLERANCE)
}

/// Upscales a fine periodic cubic block, solving all three cell problems.
pub fn upscale3d_with_tolerance(
    k: &FineField3D,
    tolerance: f64,
) -> Result<EffectiveMedium3, UpscaleError> {
    let (nx, ny, nz) = (k.nx(), k.ny(), k.nz());
    let (kx, ky, kz) = face_conductance3(k);
    let at = |field: &[f64], i: usize, j: usize, kk: usize| {
        let i = i % nx;
        let j = j % ny;
        let kk = kk % nz;
        field[(kk * ny + j) * nx + i]
    };

    let mut flux = [[0.0; 3]; 3];
    let mut iterations = [0usize; 3];
    for axis in 0..3 {
        let (chi, report) = cell_problem3(k, &kx, &ky, &kz, axis, tolerance);
        if !report.converged {
            return Err(UpscaleError::NotConverged(report));
        }
        iterations[axis] = report.iterations;
        let mut g = [0.0; 3];
        g[axis] = 1.0;
        let mut sum = [0.0; 3];
        for kk in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = (kk * ny + j) * nx + i;
                    let east = at(&kx, i + 1, j, kk);
                    let west = kx[p];
                    let north = at(&ky, i, j + 1, kk);
                    let south = ky[p];
                    let top = at(&kz, i, j, kk + 1);
                    let bottom = kz[p];
                    let chi_p = chi[p];
                    let chi_e = at(&chi, i + 1, j, kk);
                    let chi_w = at(&chi, i + nx - 1, j, kk);
                    let chi_n = at(&chi, i, j + 1, kk);
                    let chi_s = at(&chi, i, j + ny - 1, kk);
                    let chi_t = at(&chi, i, j, kk + 1);
                    let chi_b = at(&chi, i, j, kk + nz - 1);
                    let d_xe = chi_e - chi_p + g[0];
                    let d_xw = chi_p - chi_w + g[0];
                    let d_yn = chi_n - chi_p + g[1];
                    let d_ys = chi_p - chi_s + g[1];
                    let d_zt = chi_t - chi_p + g[2];
                    let d_zb = chi_p - chi_b + g[2];
                    sum[0] += 0.5 * (east * d_xe + west * d_xw);
                    sum[1] += 0.5 * (north * d_yn + south * d_ys);
                    sum[2] += 0.5 * (top * d_zt + bottom * d_zb);
                }
            }
        }
        let count = (nx * ny * nz) as f64;
        flux[axis] = [sum[0] / count, sum[1] / count, sum[2] / count];
    }

    let raw = [
        [flux[0][0], flux[0][1], flux[0][2]],
        [flux[1][0], flux[1][1], flux[1][2]],
        [flux[2][0], flux[2][1], flux[2][2]],
    ];
    let tensor = symmetrise3(raw);
    let asymmetry = {
        let scale = max_abs3(&tensor).max(f64::MIN_POSITIVE);
        let worst = raw.iter().enumerate().fold(0.0_f64, |acc, (i, row)| {
            row.iter()
                .enumerate()
                .skip(i + 1)
                .fold(acc, |acc, (j, &value)| acc.max((value - raw[j][i]).abs()))
        });
        worst / scale
    };
    Ok(EffectiveMedium3 {
        tensor,
        flux,
        asymmetry,
        iterations,
    })
}
