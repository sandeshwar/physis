//! Fine-scale conductivity samples in three dimensions.
//!
//! The 3D analogue of [`crate::field`]: [`FineField3D`] is a dense,
//! cell-centred sampling of `k(x)` on a uniform cubic lattice. Upscaling, the
//! coarse solve and the zoom all take the same sample so that a test can
//! compare every path against one field definition.

use std::fmt;

use crate::field::SplitMix64;

/// Why a 3D fine field could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldError3 {
    /// One of the axis counts was zero.
    Empty,
    /// The value buffer length does not match `nx * ny * nz`.
    ShapeMismatch,
    /// A conductivity must be finite and strictly positive.
    NonPositive,
    /// A refinement factor or correlation length was invalid.
    InvalidParameter,
}

impl fmt::Display for FieldError3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "a 3D field needs at least one cell per axis"),
            Self::ShapeMismatch => write!(f, "field values do not match nx * ny * nz"),
            Self::NonPositive => write!(f, "conductivities must be finite and positive"),
            Self::InvalidParameter => write!(
                f,
                "a refinement factor or correlation length is out of range"
            ),
        }
    }
}

impl std::error::Error for FieldError3 {}

/// Cell-centred conductivity on an `nx * ny * nz` uniform lattice.
///
/// The flat index is `(k * ny + j) * nx + i`, so `x` runs fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct FineField3D {
    nx: usize,
    ny: usize,
    nz: usize,
    values: Vec<f64>,
}

impl FineField3D {
    /// Builds a field, rejecting empty, mismatched or non-positive input.
    pub fn new(nx: usize, ny: usize, nz: usize, values: Vec<f64>) -> Result<Self, FieldError3> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FieldError3::Empty);
        }
        if values.len() != nx * ny * nz {
            return Err(FieldError3::ShapeMismatch);
        }
        if values.iter().any(|k| !k.is_finite() || *k <= 0.0) {
            return Err(FieldError3::NonPositive);
        }
        Ok(Self { nx, ny, nz, values })
    }

    /// A uniform field.
    pub fn constant(nx: usize, ny: usize, nz: usize, k: f64) -> Result<Self, FieldError3> {
        Self::new(nx, ny, nz, vec![k; nx * ny * nz])
    }

    /// Samples a function of the normalised cell centre in `[0, 1]^3`.
    pub fn from_fn(
        nx: usize,
        ny: usize,
        nz: usize,
        mut f: impl FnMut(f64, f64, f64) -> f64,
    ) -> Result<Self, FieldError3> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FieldError3::Empty);
        }
        let mut values = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            let z = (k as f64 + 0.5) / nz as f64;
            for j in 0..ny {
                let y = (j as f64 + 0.5) / ny as f64;
                for i in 0..nx {
                    let x = (i as f64 + 0.5) / nx as f64;
                    values.push(f(x, y, z));
                }
            }
        }
        Self::new(nx, ny, nz, values)
    }

    /// Laminate whose conductivity depends only on `x`.
    ///
    /// `layers` are stacked along `x` with `cells_per_layer` columns each, so
    /// the material interfaces fall on cell faces. For an `x`-directed
    /// gradient this is the series (harmonic) orientation; along `y` and `z`
    /// the same layers are parallel (arithmetic).
    pub fn layered_x(
        layers: &[f64],
        cells_per_layer: usize,
        ny: usize,
        nz: usize,
    ) -> Result<Self, FieldError3> {
        if layers.is_empty() || cells_per_layer == 0 || ny == 0 || nz == 0 {
            return Err(FieldError3::Empty);
        }
        let nx = layers.len() * cells_per_layer;
        let mut values = Vec::with_capacity(nx * ny * nz);
        for _ in 0..nz {
            for _ in 0..ny {
                for &k in layers {
                    values.extend(std::iter::repeat_n(k, cells_per_layer));
                }
            }
        }
        Self::new(nx, ny, nz, values)
    }

    /// Laminate whose conductivity depends only on `y` (parallel to `x` and `z`).
    pub fn layered_y(
        layers: &[f64],
        cells_per_layer: usize,
        nx: usize,
        nz: usize,
    ) -> Result<Self, FieldError3> {
        if layers.is_empty() || cells_per_layer == 0 || nx == 0 || nz == 0 {
            return Err(FieldError3::Empty);
        }
        let ny = layers.len() * cells_per_layer;
        let mut values = Vec::with_capacity(nx * ny * nz);
        for _ in 0..nz {
            for &k in layers {
                for _ in 0..cells_per_layer * nx {
                    values.push(k);
                }
            }
        }
        Self::new(nx, ny, nz, values)
    }

    /// Laminate whose conductivity depends only on `z` (parallel to `x` and `y`).
    pub fn layered_z(
        layers: &[f64],
        cells_per_layer: usize,
        nx: usize,
        ny: usize,
    ) -> Result<Self, FieldError3> {
        if layers.is_empty() || cells_per_layer == 0 || nx == 0 || ny == 0 {
            return Err(FieldError3::Empty);
        }
        let nz = layers.len() * cells_per_layer;
        let mut values = Vec::with_capacity(nx * ny * nz);
        for &k in layers {
            for _ in 0..cells_per_layer * nx * ny {
                values.push(k);
            }
        }
        Self::new(nx, ny, nz, values)
    }

    /// Smooth periodic lognormal field in three dimensions.
    ///
    /// White Gaussian noise is smoothed with a periodic separable Gaussian
    /// kernel of width `correlation` cells, normalised to zero mean and unit
    /// variance, scaled by `sigma` and exponentiated. The result has unit
    /// geometric mean and arithmetic mean `exp(sigma² / 2)`.
    pub fn lognormal(
        nx: usize,
        ny: usize,
        nz: usize,
        correlation: f64,
        sigma: f64,
        seed: u64,
    ) -> Result<Self, FieldError3> {
        if nx == 0
            || ny == 0
            || nz == 0
            || !correlation.is_finite()
            || correlation <= 0.0
            || !sigma.is_finite()
            || sigma < 0.0
        {
            return Err(FieldError3::Empty);
        }
        let mut rng = SplitMix64::new(seed);
        let white: Vec<f64> = (0..nx * ny * nz).map(|_| rng.normal()).collect();
        let smooth = smooth_3d(white, nx, ny, nz, correlation);

        let mean = smooth.iter().sum::<f64>() / smooth.len() as f64;
        let var = smooth.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / smooth.len() as f64;
        let std = var.sqrt();
        if !std.is_finite() || std <= 0.0 {
            return Err(FieldError3::NonPositive);
        }
        let values = smooth
            .iter()
            .map(|v| (sigma * (v - mean) / std).exp())
            .collect();
        Self::new(nx, ny, nz, values)
    }

    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn nz(&self) -> usize {
        self.nz
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Conductivity at cell `(i, j, k)`, wrapping periodically in all axes.
    pub fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        let i = i % self.nx;
        let j = j % self.ny;
        let k = k % self.nz;
        self.values[(k * self.ny + j) * self.nx + i]
    }

    /// Conductivity at cell `(i, j, k)`, or `None` outside the sampling.
    pub fn get(&self, i: usize, j: usize, k: usize) -> Option<f64> {
        (i < self.nx && j < self.ny && k < self.nz)
            .then(|| self.values[(k * self.ny + j) * self.nx + i])
    }

    /// Extracts an inclusive cell block as its own field.
    pub fn block(
        &self,
        i0: usize,
        j0: usize,
        k0: usize,
        w: usize,
        h: usize,
        d: usize,
    ) -> Option<FineField3D> {
        if i0 + w > self.nx || j0 + h > self.ny || k0 + d > self.nz || w == 0 || h == 0 || d == 0 {
            return None;
        }
        let mut values = Vec::with_capacity(w * h * d);
        for k in k0..k0 + d {
            for j in j0..j0 + h {
                for i in i0..i0 + w {
                    values.push(self.values[(k * self.ny + j) * self.nx + i]);
                }
            }
        }
        FineField3D::new(w, h, d, values).ok()
    }

    /// Trilinear refinement by an integer factor.
    ///
    /// Cell-centre samples are interpolated at the refined cell centres, so a
    /// refined field is the same physical medium seen at a finer resolution.
    pub fn refine(&self, factor: usize) -> Result<FineField3D, FieldError3> {
        if factor == 0 {
            return Err(FieldError3::InvalidParameter);
        }
        if factor == 1 {
            return Ok(self.clone());
        }
        let nx = self.nx * factor;
        let ny = self.ny * factor;
        let nz = self.nz * factor;
        let mut values = vec![0.0; nx * ny * nz];
        for k in 0..nz {
            let fz = ((k as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, self.nz as f64 - 1.0);
            let k0 = fz.floor();
            let (k0, k1) = (k0 as usize, (k0 as usize + 1).min(self.nz - 1));
            let tz = fz - k0 as f64;
            for j in 0..ny {
                let fy = ((j as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, self.ny as f64 - 1.0);
                let j0 = fy.floor();
                let (j0, j1) = (j0 as usize, (j0 as usize + 1).min(self.ny - 1));
                let ty = fy - j0 as f64;
                for i in 0..nx {
                    let fx =
                        ((i as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, self.nx as f64 - 1.0);
                    let i0 = fx.floor();
                    let (i0, i1) = (i0 as usize, (i0 as usize + 1).min(self.nx - 1));
                    let tx = fx - i0 as f64;
                    let at = |ii: usize, jj: usize, kk: usize| {
                        self.values[(kk * self.ny + jj) * self.nx + ii]
                    };
                    let c00 = at(i0, j0, k0) * (1.0 - tx) + at(i1, j0, k0) * tx;
                    let c10 = at(i0, j1, k0) * (1.0 - tx) + at(i1, j1, k0) * tx;
                    let c01 = at(i0, j0, k1) * (1.0 - tx) + at(i1, j0, k1) * tx;
                    let c11 = at(i0, j1, k1) * (1.0 - tx) + at(i1, j1, k1) * tx;
                    let c0 = c00 * (1.0 - ty) + c10 * ty;
                    let c1 = c01 * (1.0 - ty) + c11 * ty;
                    values[(k * ny + j) * nx + i] = c0 * (1.0 - tz) + c1 * tz;
                }
            }
        }
        Self::new(nx, ny, nz, values)
    }

    /// Arithmetic (Voigt/parallel) mean.
    pub fn arithmetic_mean(&self) -> f64 {
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    /// Harmonic (Reuss/series) mean.
    pub fn harmonic_mean(&self) -> f64 {
        let n = self.values.len() as f64;
        n / self.values.iter().map(|k| 1.0 / k).sum::<f64>()
    }
}

/// Separable periodic Gaussian smoothing of a flat `nx * ny * nz` buffer.
fn smooth_3d(mut values: Vec<f64>, nx: usize, ny: usize, nz: usize, correlation: f64) -> Vec<f64> {
    let radius = (3.0 * correlation).ceil() as i64;
    let kernel: Vec<(i64, f64)> = (-radius..=radius)
        .map(|d| {
            let r = d as f64;
            (d, (-0.5 * r * r / (correlation * correlation)).exp())
        })
        .collect();
    let weight: f64 = kernel.iter().map(|&(_, w)| w).sum();
    let dims = [nx, ny, nz];
    let mut scratch = vec![0.0; values.len()];
    for (axis, &dim) in dims.iter().enumerate() {
        let dim = dim as i64;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = (k * ny + j) * nx + i;
                    let coord = match axis {
                        0 => i as i64,
                        1 => j as i64,
                        _ => k as i64,
                    };
                    let mut acc = 0.0;
                    for &(d, w) in &kernel {
                        let wrapped = (coord + d).rem_euclid(dim) as usize;
                        let q = match axis {
                            0 => (k * ny + j) * nx + wrapped,
                            1 => (k * ny + wrapped) * nx + i,
                            _ => (wrapped * ny + j) * nx + i,
                        };
                        acc += w * values[q];
                    }
                    scratch[p] = acc / weight;
                }
            }
        }
        std::mem::swap(&mut values, &mut scratch);
    }
    values
}
