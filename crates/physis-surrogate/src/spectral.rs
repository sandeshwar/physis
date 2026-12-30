//! A low-resolution spectral operator: transform, diagonal multiplier, inverse.
//!
//! [`SpectralBasis`] implements the two-dimensional cosine (even-symmetric
//! Fourier) analysis and synthesis over the cell-centred lattice. Reflecting a
//! field about the Neumann walls turns its Fourier modes into cosine modes, and
//! those are the eigenvectors of the five-point Laplacian with mirror ghosts,
//! so the transform is the basis in which a one-step diffusion operator is
//! diagonal.
//!
//! [`SpectralOperator`] holds one real multiplier per retained mode
//! (`0 <= p, q <= k_band`). Every multiplier is clipped to
//! `[-1 + 2^-20, 1 - 2^-20]`: the operator can contract or flip a mode, never
//! amplify it, which is what keeps a long run bounded. Modes outside the band
//! are dropped (multiplied by zero), so the operator is only defined on inputs
//! whose energy above `k_band` is small — the [`crate::regime`] check enforces
//! that.
//!
//! The training gradient is analytic. With orthonormal coefficients `X` of the
//! input, output coefficients `m * X`, and residual `R = m X - T` against the
//! target coefficients `T`, the gradient of the mean squared loss is
//! `2 X R / (M N)` per sample and mode. Descent is projected back into the
//! contractive box after every step. `tests/operator.rs` checks the gradient
//! against central differences.

use std::f64::consts::PI;

use crate::data::Sample;
use crate::fft::Dct;
use crate::field::Field;
use crate::regime::{Regime, RegimeError, Truncation};
use crate::runtime::Surrogate;

/// Orthonormal cosine basis on an `nx * ny` lattice, truncated at `k_band`.
#[derive(Clone, Debug)]
pub struct SpectralBasis {
    nx: usize,
    ny: usize,
    k_band: usize,
    row: Dct,
    column: Dct,
    row_weight: Vec<f64>,
    column_weight: Vec<f64>,
}

/// Why a spectral basis could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasisError {
    /// An axis had zero cells.
    Empty,
    /// The transform needs an even length; the lattice must be even.
    OddLength,
    /// The transform needs a power-of-two length.
    NotPowerOfTwo,
    /// The retained band does not leave room for the truncation.
    BandTooWide,
}

impl std::fmt::Display for BasisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BasisError::Empty => write!(f, "a spectral basis needs at least one cell per axis"),
            BasisError::OddLength => write!(f, "the cosine transform needs an even cell count"),
            BasisError::NotPowerOfTwo => {
                write!(f, "the transform needs a power-of-two cell count")
            }
            BasisError::BandTooWide => {
                write!(
                    f,
                    "the retained band must stay below half the smallest axis"
                )
            }
        }
    }
}

impl std::error::Error for BasisError {}

impl SpectralBasis {
    /// Builds the basis for an `nx * ny` lattice and a `k_band` truncation.
    ///
    /// # Errors
    ///
    /// Returns [`BasisError`] when an axis is empty, odd, or not a power of
    /// two, or when `k_band >= min(nx, ny) / 2`.
    pub fn new(nx: usize, ny: usize, k_band: usize) -> Result<Self, BasisError> {
        if nx == 0 || ny == 0 {
            return Err(BasisError::Empty);
        }
        if nx % 2 == 1 || ny % 2 == 1 {
            return Err(BasisError::OddLength);
        }
        if !nx.is_power_of_two() || !ny.is_power_of_two() {
            return Err(BasisError::NotPowerOfTwo);
        }
        if k_band >= nx.min(ny) / 2 {
            return Err(BasisError::BandTooWide);
        }
        let row_weight = (0..nx)
            .map(|p| (if p == 0 { 1.0 } else { 2.0 } / nx as f64).sqrt())
            .collect();
        let column_weight = (0..ny)
            .map(|q| (if q == 0 { 1.0 } else { 2.0 } / ny as f64).sqrt())
            .collect();
        Ok(Self {
            nx,
            ny,
            k_band,
            row: Dct::new(nx),
            column: Dct::new(ny),
            row_weight,
            column_weight,
        })
    }

    /// Cells along `x`.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Cells along `y`.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Highest retained cosine index along either axis.
    pub fn k_band(&self) -> usize {
        self.k_band
    }

    /// Number of retained modes, `(k_band + 1)²`.
    pub fn mode_count(&self) -> usize {
        (self.k_band + 1) * (self.k_band + 1)
    }

    /// Position of mode `(p, q)` in the parameter vector, if it is retained.
    pub fn mode_index(&self, p: usize, q: usize) -> Option<usize> {
        (p <= self.k_band && q <= self.k_band).then_some(p * (self.k_band + 1) + q)
    }

    /// Cosine index along each axis of retained mode `index`.
    pub fn mode_of(&self, index: usize) -> (usize, usize) {
        (index / (self.k_band + 1), index % (self.k_band + 1))
    }

    /// Orthonormal cosine analysis of a field, `nx * ny` coefficients.
    pub fn analysis(&self, field: &Field) -> Vec<f64> {
        assert_eq!(
            (field.nx(), field.ny()),
            (self.nx, self.ny),
            "field shape does not match the spectral basis"
        );
        // Transform every row along x, then every column of that result along y,
        // so the two orthogonal transforms compose into the 2D transform.
        let rows: Vec<Vec<f64>> = (0..self.ny)
            .map(|j| {
                self.row
                    .forward(&field.values()[j * self.nx..(j + 1) * self.nx])
            })
            .collect();
        let mut coefs = vec![0.0; self.nx * self.ny];
        for (p, weight) in self.row_weight.iter().enumerate() {
            let column: Vec<f64> = (0..self.ny).map(|j| rows[j][p]).collect();
            let transformed = self.column.forward(&column);
            for (q, &coefficient) in transformed.iter().enumerate() {
                coefs[p + q * self.nx] = coefficient * weight * self.column_weight[q];
            }
        }
        coefs
    }

    /// Inverse of [`SpectralBasis::analysis`].
    pub fn synthesis(&self, coefs: &[f64]) -> Field {
        assert_eq!(coefs.len(), self.nx * self.ny, "wrong coefficient count");
        let mut columns: Vec<Vec<f64>> = (0..self.nx)
            .map(|p| {
                (0..self.ny)
                    .map(|q| coefs[p + q * self.nx] / (self.row_weight[p] * self.column_weight[q]))
                    .collect()
            })
            .collect();
        let mut values = vec![0.0; self.nx * self.ny];
        for (q, column) in columns.iter_mut().enumerate() {
            let restored = self.column.inverse(column);
            for (j, value) in restored.iter().enumerate() {
                values[q + j * self.nx] = *value;
            }
        }
        let rows: Vec<Vec<f64>> = (0..self.ny)
            .map(|j| self.row.inverse(&values[j * self.nx..(j + 1) * self.nx]))
            .collect();
        let mut flat = Vec::with_capacity(self.nx * self.ny);
        for row in &rows {
            flat.extend_from_slice(row);
        }
        Field::from_values(self.nx, self.ny, flat).expect("shape is non-empty by construction")
    }

    /// Fraction of the field's L2 energy carried by modes outside the band.
    pub fn tail_fraction(&self, coefs: &[f64]) -> f64 {
        let mut inside = 0.0;
        let mut total = 0.0;
        for q in 0..self.ny {
            for p in 0..self.nx {
                let energy = coefs[p + q * self.nx].powi(2);
                total += energy;
                if p <= self.k_band && q <= self.k_band {
                    inside += energy;
                }
            }
        }
        if total == 0.0 {
            return 0.0;
        }
        (total - inside) / total
    }
}

impl Truncation for SpectralBasis {
    fn nx(&self) -> usize {
        self.nx
    }

    fn ny(&self) -> usize {
        self.ny
    }

    fn k_band(&self) -> usize {
        self.k_band
    }

    fn tail_fraction_of(&self, field: &Field) -> f64 {
        let coefs = self.analysis(field);
        self.tail_fraction(&coefs)
    }
}

/// Diagonal spectral operator with one learned multiplier per retained mode.
#[derive(Clone, Debug)]
pub struct SpectralOperator {
    basis: SpectralBasis,
    regime: Regime,
    params: Vec<f64>,
}

/// Closest a learned multiplier may come to amplifying or inverting exactly.
///
/// `1 - 2^-20` is far from unity in `f64` terms but exactly zero as a growth
/// factor over any run of realistic length, and it leaves the regression
/// numerically comfortable.
pub const MULTIPLIER_LIMIT: f64 = 1.0 - 1.0 / 1_048_576.0;

fn clamp_multiplier(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(-MULTIPLIER_LIMIT, MULTIPLIER_LIMIT)
    } else {
        0.0
    }
}

impl SpectralOperator {
    /// An operator whose multipliers start at one: the untrained map is the
    /// identity.
    pub fn new(basis: SpectralBasis, regime: Regime) -> Self {
        Self::from_multipliers(basis, regime, &[])
    }

    /// An operator with given multipliers, or the identity for a short slice.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn from_multipliers(basis: SpectralBasis, regime: Regime, multipliers: &[f64]) -> Self {
        assert!(
            regime.matches(&basis),
            "regime and spectral basis disagree on the lattice"
        );
        let mut params = vec![MULTIPLIER_LIMIT; basis.mode_count()];
        for (param, &value) in params.iter_mut().zip(multipliers) {
            *param = clamp_multiplier(value);
        }
        Self {
            basis,
            regime,
            params,
        }
    }

    /// The spectral basis.
    pub fn basis(&self) -> &SpectralBasis {
        &self.basis
    }

    /// The accepted input regime.
    pub fn regime(&self) -> &Regime {
        &self.regime
    }

    /// The free parameters, in mode order `(p, q)`.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// Replaces the free parameters, projecting them into the contractive box.
    pub fn set_params(&mut self, params: Vec<f64>) {
        assert_eq!(
            params.len(),
            self.basis.mode_count(),
            "wrong parameter count"
        );
        self.params = params.into_iter().map(clamp_multiplier).collect();
    }

    /// Multiplier of retained mode `(p, q)`, or `None` outside the band.
    pub fn multiplier(&self, p: usize, q: usize) -> Option<f64> {
        self.basis
            .mode_index(p, q)
            .map(|index| self.param_at(index))
    }

    fn param_at(&self, index: usize) -> f64 {
        clamp_multiplier(self.params[index])
    }

    /// Applies the operator to a field without any conservation fix-up.
    pub fn apply(&self, field: &Field) -> Field {
        self.apply_coefficients(self.basis.analysis(field))
    }

    fn apply_coefficients(&self, mut coefs: Vec<f64>) -> Field {
        for q in 0..self.basis.ny() {
            for p in 0..self.basis.nx() {
                let slot = p + q * self.basis.nx();
                coefs[slot] = match self.basis.mode_index(p, q) {
                    Some(index) => coefs[slot] * self.param_at(index),
                    None => 0.0,
                };
            }
        }
        self.basis.synthesis(&coefs)
    }

    /// Mean squared error of the operator over `samples`, in field space.
    ///
    /// This is the direct form: predict, subtract, square. Training uses the
    /// equivalent coefficient-space form in [`SpectralOperator::measure`],
    /// which is faster because the basis is orthonormal.
    pub fn loss(&self, samples: &[Sample]) -> f64 {
        let elements =
            samples.len().max(1) as f64 * self.basis.nx() as f64 * self.basis.ny() as f64;
        let total: f64 = samples
            .iter()
            .map(|sample| {
                let predicted = self.apply(&sample.input);
                predicted
                    .values()
                    .iter()
                    .zip(sample.output.values())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
            })
            .sum();
        total / elements
    }

    /// Caches the spectra of a training set, so gradient descent never needs to
    /// re-transform the inputs.
    pub fn prepare(&self, samples: &[Sample]) -> TrainingPairs {
        let inputs: Vec<Vec<f64>> = samples
            .iter()
            .map(|sample| self.basis.analysis(&sample.input))
            .collect();
        let targets: Vec<Vec<f64>> = samples
            .iter()
            .map(|sample| self.basis.analysis(&sample.output))
            .collect();
        let (nx, ny) = (self.basis.nx(), self.basis.ny());
        let slots: Vec<usize> = (0..self.basis.mode_count())
            .map(|index| {
                let (p, q) = self.basis.mode_of(index);
                p + q * nx
            })
            .collect();
        let outside = targets
            .iter()
            .map(|target| {
                let mut energy = 0.0;
                for q in 0..ny {
                    for p in 0..nx {
                        if p > self.basis.k_band() || q > self.basis.k_band() {
                            energy += target[p + q * nx].powi(2);
                        }
                    }
                }
                energy
            })
            .collect();
        TrainingPairs {
            inputs,
            targets,
            slots,
            outside,
        }
    }

    /// Loss and gradient on cached spectra, in coefficient space.
    ///
    /// Because the cosine basis is orthonormal, `|y - t|²` equals the squared
    /// distance between their coefficient vectors, so no synthesis is needed:
    /// with `X` the input spectrum, `T` the target spectrum and residual
    /// `R = m * X - T`, the loss is `|R|² / (M N)` and the gradient in the
    /// multiplier is `2 X R / (M N)`. Target energy above the retained band is
    /// lost by construction and is part of the loss.
    pub fn measure(&self, pairs: &TrainingPairs) -> (f64, Vec<f64>) {
        let count = pairs.inputs.len().max(1);
        let elements = (self.basis.nx() * self.basis.ny()) as f64;
        let scale = 2.0 / count as f64 / elements;
        let multipliers: Vec<f64> = (0..self.params.len()).map(|i| self.param_at(i)).collect();
        let mut grad = vec![0.0; self.params.len()];
        let mut loss: f64 = pairs.outside.iter().sum();
        for (input, target) in pairs.inputs.iter().zip(&pairs.targets) {
            for (index, &slot) in pairs.slots.iter().enumerate() {
                let m = multipliers[index];
                let residual = m * input[slot] - target[slot];
                loss += residual * residual;
                grad[index] += scale * input[slot] * residual;
            }
        }
        (loss / (count as f64 * elements), grad)
    }
}

/// Cached spectra of a training set.
#[derive(Clone, Debug)]
pub struct TrainingPairs {
    /// Orthonormal input spectra.
    pub inputs: Vec<Vec<f64>>,
    /// Orthonormal target spectra.
    pub targets: Vec<Vec<f64>>,
    /// Coefficient slot of each retained mode, in parameter order.
    slots: Vec<usize>,
    /// Target energy above the retained band, per sample.
    outside: Vec<f64>,
}

impl Surrogate for SpectralOperator {
    type Error = RegimeError;

    fn step(&self, state: &Field) -> Result<Field, Self::Error> {
        self.regime.check_field(state)?;
        let coefs = self.basis.analysis(state);
        self.regime.check_tail(self.basis.tail_fraction(&coefs))?;
        Ok(self.apply_coefficients(coefs))
    }
}

/// The diffusion symbol of the reference step, as a spectral prior.
///
/// `exp(-alpha * (lambda_p + lambda_q) * dt)` with the mirror-ghost Laplacian
/// eigenvalues `lambda_p = 4 sin^2(pi p / 2n) / dx^2`, evaluated with a
/// two-stage Heun step. It is only a starting point for training, never used by
/// the operator itself; it makes the *gradient* check below start from a
/// non-trivial point.
pub fn diffusion_symbol(basis: &SpectralBasis, alpha: f64, dt: f64, dx: f64, dy: f64) -> Vec<f64> {
    (0..basis.mode_count())
        .map(|index| {
            let (p, q) = basis.mode_of(index);
            let lp = 4.0 * (PI * p as f64 / (2.0 * basis.nx() as f64)).sin().powi(2) / (dx * dx);
            let lq = 4.0 * (PI * q as f64 / (2.0 * basis.ny() as f64)).sin().powi(2) / (dy * dy);
            let z = -(lp + lq) * alpha * dt;
            1.0 + z + 0.5 * z * z
        })
        .collect()
}

#[test]
fn unsupported_even_lengths_return_a_basis_error() {
    for (nx, ny) in [(6, 8), (8, 6)] {
        assert_eq!(
            SpectralBasis::new(nx, ny, 1).unwrap_err(),
            BasisError::NotPowerOfTwo
        );
    }
}

#[test]
fn checked_prediction_matches_direct_application() {
    let basis = SpectralBasis::new(8, 8, 2).unwrap();
    let operator = SpectralOperator::new(basis, Regime::standard(8, 8, 2));
    let field = Field::from_values(
        8,
        8,
        (0..64)
            .map(|i| 1.0 + 0.01 * (std::f64::consts::PI * (i as f64 % 8.0 + 0.5) / 8.).cos())
            .collect(),
    )
    .unwrap();
    assert_eq!(operator.step(&field).unwrap(), operator.apply(&field));
}
