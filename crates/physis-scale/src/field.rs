//! Fine-scale conductivity samples: the raw material of an upscaling step.
//!
//! A [`FineField`] is a dense, cell-centred sampling of `k(x)` on a uniform
//! lattice with equal spacing in both directions. It is deliberately plain:
//! upscaling, the coarse solve and the zoom all take the same sample, so a
//! test can compare every path against one field definition.

use std::fmt;

/// Why a fine field could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldError {
    /// One of the axis counts was zero.
    Empty,
    /// The value buffer length does not match `nx * ny`.
    ShapeMismatch,
    /// A conductivity must be finite and strictly positive.
    NonPositive,
}

impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "a field needs at least one cell per axis"),
            Self::ShapeMismatch => write!(f, "field values do not match nx * ny"),
            Self::NonPositive => write!(f, "conductivities must be finite and positive"),
        }
    }
}

impl std::error::Error for FieldError {}

/// Cell-centred conductivity on an `nx * ny` uniform lattice.
#[derive(Debug, Clone, PartialEq)]
pub struct FineField {
    nx: usize,
    ny: usize,
    values: Vec<f64>,
}

impl FineField {
    /// Builds a field, rejecting empty, mismatched or non-positive input.
    pub fn new(nx: usize, ny: usize, values: Vec<f64>) -> Result<Self, FieldError> {
        if nx == 0 || ny == 0 {
            return Err(FieldError::Empty);
        }
        if values.len() != nx * ny {
            return Err(FieldError::ShapeMismatch);
        }
        if values.iter().any(|k| !k.is_finite() || *k <= 0.0) {
            return Err(FieldError::NonPositive);
        }
        Ok(Self { nx, ny, values })
    }

    /// A uniform field.
    pub fn constant(nx: usize, ny: usize, k: f64) -> Result<Self, FieldError> {
        Self::new(nx, ny, vec![k; nx * ny])
    }

    /// Samples a function of the normalised cell centre in `[0, 1]^2`.
    pub fn from_fn(
        nx: usize,
        ny: usize,
        mut f: impl FnMut(f64, f64) -> f64,
    ) -> Result<Self, FieldError> {
        if nx == 0 || ny == 0 {
            return Err(FieldError::Empty);
        }
        let mut values = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.5) / nx as f64;
                let y = (j as f64 + 0.5) / ny as f64;
                values.push(f(x, y));
            }
        }
        Self::new(nx, ny, values)
    }

    /// Laminate whose conductivity depends only on `x`.
    ///
    /// `layers` are stacked along `x` with `cells_per_layer` columns each, so
    /// the material interfaces fall on cell faces. This is the series
    /// orientation for an `x`-directed gradient.
    pub fn layered_x(
        layers: &[f64],
        cells_per_layer: usize,
        ny: usize,
    ) -> Result<Self, FieldError> {
        if layers.is_empty() || cells_per_layer == 0 {
            return Err(FieldError::Empty);
        }
        let nx = layers.len() * cells_per_layer;
        let values = (0..ny)
            .flat_map(|_| {
                layers
                    .iter()
                    .flat_map(|&k| std::iter::repeat_n(k, cells_per_layer))
            })
            .collect();
        Self::new(nx, ny, values)
    }

    /// Laminate whose conductivity depends only on `y` (parallel to `x`).
    pub fn layered_y(
        layers: &[f64],
        cells_per_layer: usize,
        nx: usize,
    ) -> Result<Self, FieldError> {
        if layers.is_empty() || cells_per_layer == 0 {
            return Err(FieldError::Empty);
        }
        let ny = layers.len() * cells_per_layer;
        let mut values = Vec::with_capacity(nx * ny);
        for k in layers {
            for _ in 0..cells_per_layer * nx {
                values.push(*k);
            }
        }
        Self::new(nx, ny, values)
    }

    /// Smooth periodic lognormal field.
    ///
    /// White Gaussian noise is smoothed with a periodic Gaussian kernel of
    /// width `correlation` cells, normalised to zero mean and unit variance,
    /// scaled by `sigma` and exponentiated. The result has unit geometric mean
    /// and arithmetic mean `exp(sigma² / 2)`.
    pub fn lognormal(
        nx: usize,
        ny: usize,
        correlation: f64,
        sigma: f64,
        seed: u64,
    ) -> Result<Self, FieldError> {
        if nx == 0
            || ny == 0
            || !correlation.is_finite()
            || correlation <= 0.0
            || !sigma.is_finite()
            || sigma < 0.0
        {
            return Err(FieldError::Empty);
        }
        let mut rng = SplitMix64::new(seed);
        let white: Vec<f64> = (0..nx * ny).map(|_| rng.normal()).collect();

        let radius = (3.0 * correlation).ceil() as i64;
        let mut kernel = Vec::new();
        let mut weight = 0.0;
        for dj in -radius..=radius {
            for di in -radius..=radius {
                let r2 = (di * di + dj * dj) as f64;
                let w = (-0.5 * r2 / (correlation * correlation)).exp();
                kernel.push((di, dj, w));
                weight += w;
            }
        }

        let mut smooth = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let mut acc = 0.0;
                for &(di, dj, w) in &kernel {
                    let ii = (i as i64 + di).rem_euclid(nx as i64) as usize;
                    let jj = (j as i64 + dj).rem_euclid(ny as i64) as usize;
                    acc += w * white[jj * nx + ii];
                }
                smooth[j * nx + i] = acc / weight;
            }
        }

        let mean = smooth.iter().sum::<f64>() / smooth.len() as f64;
        let var = smooth.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / smooth.len() as f64;
        let std = var.sqrt();
        if !std.is_finite() || std <= 0.0 {
            return Err(FieldError::NonPositive);
        }
        let values = smooth
            .iter()
            .map(|v| (sigma * (v - mean) / std).exp())
            .collect();
        Self::new(nx, ny, values)
    }

    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Conductivity at cell `(i, j)`, wrapping periodically in both axes.
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.values[j % self.ny * self.nx + i % self.nx]
    }

    /// Conductivity at cell `(i, j)`, or `None` outside the sampling.
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        (i < self.nx && j < self.ny).then(|| self.values[j * self.nx + i])
    }

    /// Extracts an inclusive cell block as its own field.
    pub fn block(&self, i0: usize, j0: usize, w: usize, h: usize) -> Option<FineField> {
        if i0 + w > self.nx || j0 + h > self.ny || w == 0 || h == 0 {
            return None;
        }
        let mut values = Vec::with_capacity(w * h);
        for j in j0..j0 + h {
            for i in i0..i0 + w {
                values.push(self.values[j * self.nx + i]);
            }
        }
        FineField::new(w, h, values).ok()
    }

    /// Bilinear refinement by an integer factor.
    ///
    /// Cell-centre samples are interpolated at the refined cell centres, so a
    /// refined field is the *same* physical medium seen at a finer resolution
    /// rather than a fresh random draw. That is what lets a test hold the
    /// macroscopic grid fixed and grow only the scale ratio.
    pub fn refine(&self, factor: usize) -> Result<FineField, FieldError> {
        if factor == 0 {
            return Err(FieldError::Empty);
        }
        if factor == 1 {
            return Ok(self.clone());
        }
        let nx = self.nx * factor;
        let ny = self.ny * factor;
        let mut values = vec![0.0; nx * ny];
        for j in 0..ny {
            let fy = ((j as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, self.ny as f64 - 1.0);
            let j0 = fy.floor();
            let (j0, j1) = (j0 as usize, (j0 as usize + 1).min(self.ny - 1));
            let ty = fy - j0 as f64;
            for i in 0..nx {
                let fx = ((i as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, self.nx as f64 - 1.0);
                let i0 = fx.floor();
                let (i0, i1) = (i0 as usize, (i0 as usize + 1).min(self.nx - 1));
                let tx = fx - i0 as f64;
                let bottom = self.values[j0 * self.nx + i0] * (1.0 - tx)
                    + self.values[j0 * self.nx + i1] * tx;
                let top = self.values[j1 * self.nx + i0] * (1.0 - tx)
                    + self.values[j1 * self.nx + i1] * tx;
                values[j * nx + i] = bottom * (1.0 - ty) + top * ty;
            }
        }
        Self::new(nx, ny, values)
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

/// SplitMix64, so every generated field is reproducible without a dependency.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `(0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal sample (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}
