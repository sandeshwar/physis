//! The accepted input regime, and the check that enforces it.
//!
//! The surrogate is trained on, and only claims, one narrow setting:
//!
//! - the same lattice as the training data (`nx * ny` cells, unit square,
//!   Neumann walls — mirror ghosts, no boundary exchange);
//! - one fixed coarse step `dt` of pure diffusion with the training
//!   diffusivity;
//! - smooth temperature fields: at least 99 % of the L2 energy inside the
//!   retained band `p, q <= k_band`, and every value inside the training
//!   amplitude band `[0.5, 1.5]`.
//!
//! Outside that regime the operator has no error bound and is not allowed to
//! run: [`Regime::check`] returns a [`RegimeError`] that names what was
//! violated. This is the "speed of sound" of the claim: a spectral operator
//! truncated at `k_band` cannot represent shorter waves, and its multipliers
//! were only fitted on fields of this amplitude.

use crate::field::Field;
use crate::spectral::SpectralBasis;

/// Why a state is outside the surrogate's accepted regime.
#[derive(Clone, Debug, PartialEq)]
pub enum RegimeError {
    /// The state is on a different lattice than the one the operator was built for.
    GridMismatch {
        /// Lattice the operator was trained on.
        expected: (usize, usize),
        /// Lattice of the rejected state.
        found: (usize, usize),
    },
    /// A value was NaN or infinite.
    NonFinite,
    /// A value fell outside the training amplitude band.
    OutOfAmplitude {
        /// Smallest value found.
        min: f64,
        /// Largest value found.
        max: f64,
        /// Admissible band.
        band: (f64, f64),
    },
    /// Too much of the field's energy was above the retained band.
    TooRough {
        /// Energy above the band, as a fraction of the total.
        tail_fraction: f64,
        /// Largest admissible fraction.
        limit: f64,
    },
}

impl std::fmt::Display for RegimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RegimeError::GridMismatch { expected, found } => write!(
                f,
                "state is {}x{} but the surrogate was trained on {}x{}",
                found.0, found.1, expected.0, expected.1
            ),
            RegimeError::NonFinite => write!(f, "state contains a non-finite value"),
            RegimeError::OutOfAmplitude { min, max, band } => write!(
                f,
                "state range [{min}, {max}] leaves the training band [{}, {}]",
                band.0, band.1
            ),
            RegimeError::TooRough {
                tail_fraction,
                limit,
            } => write!(
                f,
                "{:.3} % of the state's energy is above the retained band (limit {:.3} %)",
                tail_fraction * 100.0,
                limit * 100.0
            ),
        }
    }
}

impl std::error::Error for RegimeError {}

/// The region of state space in which the surrogate's error bound holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regime {
    nx: usize,
    ny: usize,
    k_band: usize,
    amplitude: (f64, f64),
    max_tail_fraction: f64,
}

impl Regime {
    /// The regime the shipped operator is trained and accepted on.
    ///
    /// # Panics
    ///
    /// Panics when either axis is zero.
    pub fn standard(nx: usize, ny: usize, k_band: usize) -> Self {
        assert!(nx > 0 && ny > 0, "a regime needs a non-empty lattice");
        Self {
            nx,
            ny,
            k_band,
            amplitude: (0.5, 1.5),
            max_tail_fraction: 0.01,
        }
    }

    /// Narrowest and widest admissible value.
    pub fn amplitude(&self) -> (f64, f64) {
        self.amplitude
    }

    /// Largest admissible fraction of energy outside the retained band.
    pub fn max_tail_fraction(&self) -> f64 {
        self.max_tail_fraction
    }

    /// Highest retained cosine index.
    pub fn k_band(&self) -> usize {
        self.k_band
    }

    /// Whether `basis` is the lattice and band this regime describes.
    pub fn matches(&self, basis: &SpectralBasis) -> bool {
        self.nx == basis.nx() && self.ny == basis.ny() && self.k_band == basis.k_band()
    }

    /// Checks a state against the regime.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError`] naming the first violated condition: lattice
    /// shape, finiteness, amplitude band, or smoothness (energy above band).
    pub fn check(&self, field: &Field, basis: &SpectralBasis) -> Result<(), RegimeError> {
        if (field.nx(), field.ny()) != (self.nx, self.ny) {
            return Err(RegimeError::GridMismatch {
                expected: (self.nx, self.ny),
                found: (field.nx(), field.ny()),
            });
        }
        if !field.is_finite() {
            return Err(RegimeError::NonFinite);
        }
        let (min, max) = (field.min(), field.max());
        if min < self.amplitude.0 || max > self.amplitude.1 {
            return Err(RegimeError::OutOfAmplitude {
                min,
                max,
                band: self.amplitude,
            });
        }
        let coefs = basis.analysis(field);
        let tail = basis.tail_fraction(&coefs);
        if tail > self.max_tail_fraction {
            return Err(RegimeError::TooRough {
                tail_fraction: tail,
                limit: self.max_tail_fraction,
            });
        }
        Ok(())
    }
}
