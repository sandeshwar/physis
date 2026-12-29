//! The accepted input regime, and the check that enforces it.
//!
//! The surrogate is trained on, and only claims, a narrow setting:
//!
//! - the same lattice as the training data (`nx * ny` cells, unit square,
//!   periodic or Neumann walls depending on the regime);
//! - one fixed coarse step `dt` of diffusion with the training diffusivity,
//!   plus, in the advection regime, a uniform velocity whose speed lies inside
//!   the trained band;
//! - smooth temperature fields: at least 99 % of the L2 energy inside the
//!   retained band `p, q <= k_band`, and every value inside the training
//!   amplitude band `[0.5, 1.5]`.
//!
//! Outside that regime the operator has no error bound and is not allowed to
//! run: [`Regime::check`] returns a [`RegimeError`] that names what was
//! violated. This is the "speed of sound" of the claim: a spectral operator
//! truncated at `k_band` cannot represent shorter waves, and its multipliers
//! were only fitted on fields of this amplitude and velocity.

use crate::field::Field;

/// What a spectral basis exposes to the regime check.
///
/// Both the Neumann cosine basis ([`crate::spectral::SpectralBasis`]) and the
/// periodic Fourier basis ([`crate::fourier::FourierBasis`]) implement this,
/// so the shape, finiteness, amplitude and smoothness checks are shared.
pub trait Truncation {
    /// Cells along `x`.
    fn nx(&self) -> usize;
    /// Cells along `y`.
    fn ny(&self) -> usize;
    /// Highest retained mode index.
    fn k_band(&self) -> usize;
    /// Fraction of `field`'s L2 energy above the retained band.
    fn tail_fraction_of(&self, field: &Field) -> f64;
}

/// Why a state or a velocity is outside the surrogate's accepted regime.
#[derive(Clone, Debug, PartialEq)]
pub enum RegimeError {
    /// The state is on a different lattice than the one the operator was built for.
    GridMismatch {
        /// Lattice the operator was trained on.
        expected: (usize, usize),
        /// Lattice of the rejected state.
        found: (usize, usize),
    },
    /// The transform cannot represent the requested lattice or band.
    InvalidBasis(crate::BasisError),
    /// The supplied basis uses a different lattice or retained band.
    BasisMismatch,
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
    /// The requested advection velocity is faster than the trained band.
    OutOfVelocity {
        /// Rejected velocity.
        velocity: [f64; 2],
        /// Largest admissible speed.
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
            RegimeError::InvalidBasis(error) => error.fmt(f),
            RegimeError::BasisMismatch => write!(
                f,
                "the spectral basis must match the trained lattice and retained band"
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
            RegimeError::OutOfVelocity { velocity, limit } => write!(
                f,
                "velocity [{}, {}] has speed {:.3} above the trained limit {:.3}",
                velocity[0],
                velocity[1],
                velocity[0].hypot(velocity[1]),
                limit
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
    max_speed: f64,
}

impl Regime {
    /// The regime the shipped operator is trained and accepted on.
    ///
    /// `max_speed = 0`, so this is the pure-diffusion regime: it accepts only
    /// the zero velocity.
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
            max_speed: 0.0,
        }
    }

    /// The advection–diffusion regime: the standard state bounds plus a
    /// velocity speed limit.
    ///
    /// # Panics
    ///
    /// Panics when either axis is zero or `max_speed` is not positive.
    pub fn advection(nx: usize, ny: usize, k_band: usize, max_speed: f64) -> Self {
        assert!(nx > 0 && ny > 0, "a regime needs a non-empty lattice");
        assert!(
            max_speed > 0.0 && max_speed.is_finite(),
            "an advection regime needs a positive finite speed limit"
        );
        Self {
            max_speed,
            ..Self::standard(nx, ny, k_band)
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

    /// Largest admissible advection speed, or `0` for the diffusion regime.
    pub fn max_speed(&self) -> f64 {
        self.max_speed
    }

    /// Whether `basis` is the lattice and band this regime describes.
    pub fn matches(&self, basis: &impl Truncation) -> bool {
        self.nx == basis.nx() && self.ny == basis.ny() && self.k_band == basis.k_band()
    }

    /// Checks a uniform velocity against the trained speed band.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError::OutOfVelocity`] when the speed is non-finite or
    /// exceeds [`Regime::max_speed`].
    pub fn check_velocity(&self, velocity: [f64; 2]) -> Result<(), RegimeError> {
        let speed = velocity[0].hypot(velocity[1]);
        if !speed.is_finite() || speed > self.max_speed {
            return Err(RegimeError::OutOfVelocity {
                velocity,
                limit: self.max_speed,
            });
        }
        Ok(())
    }

    /// Checks the field and the supplied spectral basis against the regime.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError`] naming the first violated condition: lattice
    /// shape, finiteness, amplitude band, basis compatibility or smoothness.
    pub fn check(&self, field: &Field, basis: &impl Truncation) -> Result<(), RegimeError> {
        self.check_field(field)?;
        if !self.matches(basis) {
            return Err(RegimeError::BasisMismatch);
        }
        self.check_tail(basis.tail_fraction_of(field))
    }

    pub(crate) fn check_field(&self, field: &Field) -> Result<(), RegimeError> {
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
        Ok(())
    }

    pub(crate) fn check_tail(&self, tail: f64) -> Result<(), RegimeError> {
        if !tail.is_finite() {
            return Err(RegimeError::NonFinite);
        }
        if tail > self.max_tail_fraction {
            return Err(RegimeError::TooRough {
                tail_fraction: tail,
                limit: self.max_tail_fraction,
            });
        }
        Ok(())
    }
}
