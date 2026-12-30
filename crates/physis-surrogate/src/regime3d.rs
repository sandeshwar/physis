//! The accepted three-dimensional input regime, and the check that enforces it.
//!
//! The 3D operator is a periodic Fourier multiplier, so its regime is the
//! direct cube-lattice extension of the 2D advection–diffusion regime:
//!
//! - the same `nx * ny * nz` lattice as the training data, unit cube, periodic
//!   in all three directions;
//! - one fixed coarse step `dt` of diffusion with the training diffusivity,
//!   plus a uniform velocity inside the trained speed band;
//! - smooth fields: at least 99 % of the L2 energy inside the retained band
//!   `|p|, |q|, |r| <= k_band`, and every value inside `[0.5, 1.5]`.
//!
//! Outside the regime [`Regime3D::check`] returns a [`RegimeError3D`] naming
//! the violation: `OutOfSize` for a lattice mismatch and `OutOfVelocity` for a
//! velocity outside the trained speed band.

use crate::field3d::Field3D;

/// What a 3D spectral basis exposes to the regime check.
pub trait Truncation3D {
    /// Cells along `x`.
    fn nx(&self) -> usize;
    /// Cells along `y`.
    fn ny(&self) -> usize;
    /// Cells along `z`.
    fn nz(&self) -> usize;
    /// Highest retained signed wavenumber along any axis.
    fn k_band(&self) -> usize;
    /// Fraction of `field`'s L2 energy above the retained band.
    fn tail_fraction_of(&self, field: &Field3D) -> f64;
}

/// Why a 3D state or velocity is outside the surrogate's accepted regime.
#[derive(Clone, Debug, PartialEq)]
pub enum RegimeError3D {
    /// The state is on a different lattice than the one the operator was built for.
    OutOfSize {
        /// Lattice the operator was trained on.
        expected: (usize, usize, usize),
        /// Lattice of the rejected state.
        found: (usize, usize, usize),
    },
    /// The transform cannot represent the requested lattice or band.
    InvalidBasis(crate::BasisError),
    /// The supplied basis uses a different lattice or retained band.
    BasisMismatch,
    /// Training was requested without any input pairs.
    EmptyTrainingSet,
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
        velocity: [f64; 3],
        /// Largest admissible speed.
        limit: f64,
    },
}

impl std::fmt::Display for RegimeError3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RegimeError3D::OutOfSize { expected, found } => write!(
                f,
                "state is {}x{}x{} but the 3D surrogate was trained on {}x{}x{}",
                found.0, found.1, found.2, expected.0, expected.1, expected.2
            ),
            RegimeError3D::InvalidBasis(error) => error.fmt(f),
            RegimeError3D::BasisMismatch => write!(
                f,
                "the spectral basis must match the trained lattice and retained band"
            ),
            RegimeError3D::EmptyTrainingSet => write!(f, "training needs at least one sample"),
            RegimeError3D::NonFinite => write!(f, "state contains a non-finite value"),
            RegimeError3D::OutOfAmplitude { min, max, band } => write!(
                f,
                "state range [{min}, {max}] leaves the training band [{}, {}]",
                band.0, band.1
            ),
            RegimeError3D::TooRough {
                tail_fraction,
                limit,
            } => write!(
                f,
                "{:.3} % of the state's energy is above the retained band (limit {:.3} %)",
                tail_fraction * 100.0,
                limit * 100.0
            ),
            RegimeError3D::OutOfVelocity { velocity, limit } => write!(
                f,
                "velocity [{}, {}, {}] has speed {:.3} above the trained limit {:.3}",
                velocity[0],
                velocity[1],
                velocity[2],
                velocity[0].hypot(velocity[1]).hypot(velocity[2]),
                limit
            ),
        }
    }
}

impl std::error::Error for RegimeError3D {}

/// The region of 3D state space in which the surrogate's error bound holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regime3D {
    nx: usize,
    ny: usize,
    nz: usize,
    k_band: usize,
    amplitude: (f64, f64),
    max_tail_fraction: f64,
    max_speed: f64,
}

impl Regime3D {
    /// The periodic advection–diffusion regime on an `nx * ny * nz` lattice.
    ///
    /// # Panics
    ///
    /// Panics when any axis is zero or `max_speed` is not positive.
    pub fn periodic(nx: usize, ny: usize, nz: usize, k_band: usize, max_speed: f64) -> Self {
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "a regime needs a non-empty lattice"
        );
        assert!(
            max_speed > 0.0 && max_speed.is_finite(),
            "an advection regime needs a positive finite speed limit"
        );
        Self {
            nx,
            ny,
            nz,
            k_band,
            amplitude: (0.5, 1.5),
            max_tail_fraction: 0.01,
            max_speed,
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

    /// Highest retained wavenumber along any axis.
    pub fn k_band(&self) -> usize {
        self.k_band
    }

    /// Largest admissible advection speed.
    pub fn max_speed(&self) -> f64 {
        self.max_speed
    }

    /// Whether `basis` is the lattice and band this regime describes.
    pub fn matches(&self, basis: &impl Truncation3D) -> bool {
        self.nx == basis.nx()
            && self.ny == basis.ny()
            && self.nz == basis.nz()
            && self.k_band == basis.k_band()
    }

    /// Checks a uniform velocity against the trained speed band.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D::OutOfVelocity`] when the speed is non-finite
    /// or exceeds [`Regime3D::max_speed`].
    pub fn check_velocity(&self, velocity: [f64; 3]) -> Result<(), RegimeError3D> {
        let speed = velocity[0].hypot(velocity[1]).hypot(velocity[2]);
        if !speed.is_finite() || speed > self.max_speed {
            return Err(RegimeError3D::OutOfVelocity {
                velocity,
                limit: self.max_speed,
            });
        }
        Ok(())
    }

    /// Checks the largest sampled speed of a velocity field against the band.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D::OutOfVelocity`] when the speed is non-finite
    /// or exceeds [`Regime3D::max_speed`].
    pub fn check_speed(&self, speed: f64) -> Result<(), RegimeError3D> {
        if !speed.is_finite() || speed < 0.0 || speed > self.max_speed {
            return Err(RegimeError3D::OutOfVelocity {
                velocity: [speed, 0.0, 0.0],
                limit: self.max_speed,
            });
        }
        Ok(())
    }

    /// Checks a state against the regime.
    /// Checks the field and the supplied spectral basis against the regime.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D`] naming the first violated condition: lattice
    /// size, finiteness, amplitude band, basis compatibility or smoothness.
    pub fn check(&self, field: &Field3D, basis: &impl Truncation3D) -> Result<(), RegimeError3D> {
        self.check_field(field)?;
        if !self.matches(basis) {
            return Err(RegimeError3D::BasisMismatch);
        }
        self.check_tail(basis.tail_fraction_of(field))
    }

    pub(crate) fn check_field(&self, field: &Field3D) -> Result<(), RegimeError3D> {
        if (field.nx(), field.ny(), field.nz()) != (self.nx, self.ny, self.nz) {
            return Err(RegimeError3D::OutOfSize {
                expected: (self.nx, self.ny, self.nz),
                found: (field.nx(), field.ny(), field.nz()),
            });
        }
        if !field.is_finite() {
            return Err(RegimeError3D::NonFinite);
        }
        let (min, max) = (field.min(), field.max());
        if min < self.amplitude.0 || max > self.amplitude.1 {
            return Err(RegimeError3D::OutOfAmplitude {
                min,
                max,
                band: self.amplitude,
            });
        }
        Ok(())
    }

    pub(crate) fn check_tail(&self, tail: f64) -> Result<(), RegimeError3D> {
        if !tail.is_finite() {
            return Err(RegimeError3D::NonFinite);
        }
        if tail > self.max_tail_fraction {
            return Err(RegimeError3D::TooRough {
                tail_fraction: tail,
                limit: self.max_tail_fraction,
            });
        }
        Ok(())
    }
}
