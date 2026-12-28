//! Symmetric 3x3 conductivity tensors and the arithmetic/harmonic bounds.
//!
//! The 3D analogue of [`crate::tensor`]. The effective medium of a cubic
//! block is a symmetric second-order tensor, kept as `[[f64; 3]; 3]` so it
//! stays cheap to copy and compare in tests.

use crate::field3d::FineField3D;
use crate::tensor::BoundsViolation;

/// A symmetric 3x3 tensor.
pub type Tensor3 = [[f64; 3]; 3];

/// `k * I` for an isotropic conductivity `k`.
pub fn isotropic3(k: f64) -> Tensor3 {
    [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]]
}

/// `K g`.
pub fn mul_vec3(k: &Tensor3, g: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = k[i][0] * g[0] + k[i][1] * g[1] + k[i][2] * g[2];
    }
    out
}

/// Symmetric part of a tensor.
pub fn symmetrise3(k: Tensor3) -> Tensor3 {
    let mut out = k;
    for i in 0..3 {
        for j in i + 1..3 {
            let off = 0.5 * (k[i][j] + k[j][i]);
            out[i][j] = off;
            out[j][i] = off;
        }
    }
    out
}

/// Eigenvalues of a symmetric 3x3 tensor, ascending.
///
/// Cyclic Jacobi rotations: robust, dependency-free and accurate to machine
/// precision on the small tensors this crate produces.
pub fn eigenvalues3(k: &Tensor3) -> [f64; 3] {
    let mut a = *k;
    for _ in 0..64 {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        let scale = a[0][0]
            .abs()
            .max(a[1][1].abs())
            .max(a[2][2].abs())
            .max(f64::MIN_POSITIVE);
        if off <= 1e-15 * scale {
            break;
        }
        let (p, q) = if a[0][1].abs() >= a[0][2].abs() && a[0][1].abs() >= a[1][2].abs() {
            (0, 1)
        } else if a[0][2].abs() >= a[1][2].abs() {
            (0, 2)
        } else {
            (1, 2)
        };
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
    }
    let mut e = [a[0][0], a[1][1], a[2][2]];
    e.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    e
}

/// Largest absolute entry difference between two tensors.
pub fn max_abs_diff3(a: &Tensor3, b: &Tensor3) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            worst = worst.max((a[i][j] - b[i][j]).abs());
        }
    }
    worst
}

/// Largest absolute entry of a tensor.
pub fn max_abs3(k: &Tensor3) -> f64 {
    k.iter()
        .flatten()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

/// Arithmetic (Voigt) and harmonic (Reuss) bounds for the effective tensor of
/// an isotropic 3D sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds3 {
    /// Parallel maximum.
    pub arithmetic: f64,
    /// Series minimum.
    pub harmonic: f64,
}

impl Bounds3 {
    /// Bounds of a sampled 3D field.
    pub fn of(k: &FineField3D) -> Self {
        Self {
            arithmetic: k.arithmetic_mean(),
            harmonic: k.harmonic_mean(),
        }
    }

    /// Checks that every eigenvalue of `tensor` lies inside the bounds.
    pub fn check(&self, tensor: &Tensor3, tolerance: f64) -> Result<(), BoundsViolation> {
        let eigenvalues = eigenvalues3(tensor);
        let low = eigenvalues[0];
        let high = eigenvalues[2];
        let floor = self.harmonic * (1.0 - tolerance);
        let ceiling = self.arithmetic * (1.0 + tolerance);
        if !low.is_finite() || !high.is_finite() || low < floor || high > ceiling {
            return Err(BoundsViolation {
                harmonic: self.harmonic,
                arithmetic: self.arithmetic,
                low_eigenvalue: low,
                high_eigenvalue: high,
            });
        }
        Ok(())
    }
}
