//! Symmetric 2x2 conductivity tensors and the arithmetic/harmonic bounds.
//!
//! The effective medium of a two-dimensional block is a symmetric second-order
//! tensor. Keeping it a plain `[[f64; 2]; 2]` makes it cheap to copy and easy
//! to compare in tests; the helpers here are the only place that assumes it is
//! symmetric.

use crate::field::FineField;

/// A symmetric 2x2 tensor.
pub type Tensor = [[f64; 2]; 2];

/// `k * I` for an isotropic conductivity `k`.
pub fn isotropic(k: f64) -> Tensor {
    [[k, 0.0], [0.0, k]]
}

/// `K g`.
pub fn mul_vec(k: &Tensor, g: [f64; 2]) -> [f64; 2] {
    [
        k[0][0] * g[0] + k[0][1] * g[1],
        k[1][0] * g[0] + k[1][1] * g[1],
    ]
}

/// Symmetric part of a tensor.
pub fn symmetrise(k: Tensor) -> Tensor {
    let off = 0.5 * (k[0][1] + k[1][0]);
    [[k[0][0], off], [off, k[1][1]]]
}

/// Eigenvalues of a symmetric tensor, ascending.
pub fn eigenvalues(k: &Tensor) -> [f64; 2] {
    let mean = 0.5 * (k[0][0] + k[1][1]);
    let radius = (0.25 * (k[0][0] - k[1][1]).powi(2) + k[0][1] * k[0][1]).sqrt();
    [mean - radius, mean + radius]
}

/// Largest absolute entry difference between two tensors.
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            worst = worst.max((a[i][j] - b[i][j]).abs());
        }
    }
    worst
}

/// Largest absolute entry of a tensor.
pub fn max_abs(k: &Tensor) -> f64 {
    k.iter()
        .flatten()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

/// Arithmetic (Voigt) and harmonic (Reuss) bounds for the effective tensor of
/// an isotropic sample.
///
/// For a laminate the effective conductivity along the layers is the
/// arithmetic mean and across them the harmonic mean; for any microstructure
/// the effective eigenvalues lie between the two, because parallel and series
/// paths are the extremal arrangements of the same material fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// Parallel maximum.
    pub arithmetic: f64,
    /// Series minimum.
    pub harmonic: f64,
}

impl Bounds {
    /// Bounds of a sampled field.
    pub fn of(k: &FineField) -> Self {
        Self {
            arithmetic: k.arithmetic_mean(),
            harmonic: k.harmonic_mean(),
        }
    }

    /// Checks that every eigenvalue of `tensor` lies inside the bounds.
    ///
    /// `tolerance` is a relative slack for floating-point error only; the
    /// coarse-upscaled values sit strictly inside the bounds, and a value
    /// outside them means the upscaling has a bug, not that the medium is
    /// unusual.
    pub fn check(&self, tensor: &Tensor, tolerance: f64) -> Result<(), BoundsViolation> {
        let [low, high] = eigenvalues(tensor);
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

/// An effective tensor outside the arithmetic/harmonic bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundsViolation {
    pub harmonic: f64,
    pub arithmetic: f64,
    pub low_eigenvalue: f64,
    pub high_eigenvalue: f64,
}

impl std::fmt::Display for BoundsViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "effective eigenvalues [{:.6e}, {:.6e}] leave the honest bounds \
             [{:.6e}, {:.6e}]: upscaling bug, not a physical result",
            self.low_eigenvalue, self.high_eigenvalue, self.harmonic, self.arithmetic
        )
    }
}

impl std::error::Error for BoundsViolation {}
