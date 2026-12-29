//! Fourier spectral solver on a one-dimensional periodic grid.
//!
//! This module is deliberately self-contained (standard library only): it
//! provides a small complex type [`C64`], a local iterative radix-2 FFT, and
//! [`SpectralSolver1d`], a pseudospectral solver for smooth periodic problems.
//! It does not depend on any other solver crate.
//!
//! # Grid and conventions
//!
//! The solver owns `n` equally spaced grid points on a periodic domain of
//! [`length`](SpectralSolver1d::length) `L`, with grid spacing
//! `dx = L / n` and points `x_j = j * dx` for `j = 0..n`. The endpoint `x = L`
//! is not stored because it coincides with `x = 0` periodically.
//!
//! `n` must be a nonzero power of two so the radix-2 FFT applies. Mode index
//! `m` in the FFT output corresponds to the signed integer wavenumber
//! `q = m` for `m < n / 2`, `q = m - n` for `m > n / 2`, and the Nyquist mode
//! `m = n / 2` (for even `n`) has `|q| = n / 2`. The physical wavenumber is
//! `k = 2 * pi * q / L`. The forward FFT uses the sign convention
//! `X_m = sum_j x_j * exp(-2 pi i * j * m / n)` and the inverse divides by `n`.
//!
//! # Nyquist-mode treatment
//!
//! A real grid signal has a real Nyquist coefficient, representing `(-1)^j`.
//! Its analytic sine partner vanishes at every grid point, so that partner
//! is not representable on the grid. Each operator therefore treats the
//! Nyquist mode in the way appropriate to a *real* result:
//!
//! - [`derivative`](SpectralSolver1d::derivative) zeroes the Nyquist mode.
//!   The `i * k` multiplier would otherwise produce a purely imaginary,
//!   grid-invisible sine contribution; zeroing it is the standard real FFT
//!   differentiation convention.
//! - [`laplacian`](SpectralSolver1d::laplacian) applies the real multiplier
//!   `-k^2` at the Nyquist mode, which is unambiguous.
//! - [`heat_step`](SpectralSolver1d::heat_step) applies the real factor
//!   `exp(-nu * k^2 * dt)` at the Nyquist mode.
//! - [`advect`](SpectralSolver1d::advect) applies only the real part,
//!   `cos(k * a * dt)`, at the Nyquist mode, i.e. it projects the shifted
//!   Nyquist component onto the representable real grid mode.
//!
//! For smooth (well-resolved) fields the Nyquist coefficient is zero up to
//! round-off, so these choices do not affect accuracy; they only keep
//! results real and well-defined for arbitrary grid data.
//!
//! # Examples
//!
//! ```
//! use physis_discir::spectral::SpectralSolver1d;
//! use std::f64::consts::TAU;
//!
//! let solver = SpectralSolver1d::new(64, 1.0).unwrap();
//! let values: Vec<f64> = (0..64)
//!     .map(|j| (TAU * 3.0 * j as f64 / 64.0).sin())
//!     .collect();
//! let deriv = solver.derivative(&values).unwrap();
//! let exact_at_zero = TAU * 3.0;
//! assert!((deriv[0] - exact_at_zero).abs() < 1e-10);
//! ```

use std::error::Error;
use std::f64::consts::TAU;
use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A minimal complex number with `f64` real and imaginary parts.
///
/// Only the arithmetic needed by the FFT and the spectral multipliers is
/// provided. The default value is `0 + 0i`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    /// `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    /// `0 + 1i`.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Creates `re + im*i`.
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Creates the purely real value `re + 0i`.
    #[must_use]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Returns the complex conjugate `re - im*i`.
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns `re^2 + im^2`, the squared modulus.
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Returns the modulus of the complex number.
    #[must_use]
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
}

impl Add for C64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for C64 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for C64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for C64 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for C64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl MulAssign for C64 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<f64> for C64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Neg for C64 {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// Errors returned by the spectral FFT and solver routines.
#[derive(Clone, Debug, PartialEq)]
pub enum SpectralError {
    /// A required transform or grid length is not a nonzero power of two.
    NotPowerOfTwo,
    /// An input slice does not have the grid length of the solver.
    DimensionMismatch,
    /// A parameter (for example length, diffusivity or time step) is invalid.
    InvalidInput(String),
}

impl fmt::Display for SpectralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPowerOfTwo => write!(f, "spectral length must be a nonzero power of two"),
            Self::DimensionMismatch => write!(f, "input length does not match the spectral grid"),
            Self::InvalidInput(message) => write!(f, "invalid spectral input: {message}"),
        }
    }
}

impl Error for SpectralError {}

fn check_power_of_two(n: usize) -> Result<(), SpectralError> {
    if n.is_power_of_two() {
        Ok(())
    } else {
        Err(SpectralError::NotPowerOfTwo)
    }
}

/// Computes the forward discrete Fourier transform of `input`.
///
/// Uses `X_m = sum_j x_j * exp(-2 pi i * j * m / n)`, computed with an
/// iterative radix-2 Cooley-Tukey FFT. The length of `input` must be a
/// nonzero power of two, otherwise [`SpectralError::NotPowerOfTwo`] is
/// returned. The inverse is [`ifft`].
pub fn fft(input: &[C64]) -> Result<Vec<C64>, SpectralError> {
    fft_impl(input, false)
}

/// Computes the inverse discrete Fourier transform of `input`.
///
/// Uses `x_j = (1 / n) * sum_m X_m * exp(+2 pi i * j * m / n)`, so it undoes
/// [`fft`]. The length of `input` must be a nonzero power of two, otherwise
/// [`SpectralError::NotPowerOfTwo`] is returned.
pub fn ifft(input: &[C64]) -> Result<Vec<C64>, SpectralError> {
    fft_impl(input, true)
}

fn fft_impl(input: &[C64], inverse: bool) -> Result<Vec<C64>, SpectralError> {
    let n = input.len();
    check_power_of_two(n)?;
    if n == 1 {
        return Ok(input.to_vec());
    }

    let mut out = input.to_vec();

    // Bit-reversal permutation: `j` walks through the bit-reversed indices.
    let mut j: usize = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            out.swap(i, j);
        }
    }

    // Butterfly stages for sub-transform lengths 2, 4, ..., n.
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        let angle = sign * TAU / len as f64;
        let wlen = C64::new(angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0_usize;
        while start < n {
            let mut w = C64::ONE;
            for offset in 0..half {
                let u = out[start + offset];
                let v = out[start + offset + half] * w;
                out[start + offset] = u + v;
                out[start + offset + half] = u - v;
                w *= wlen;
            }
            start += len;
        }
        len *= 2;
    }

    if inverse {
        let scale = 1.0 / n as f64;
        for value in &mut out {
            *value = *value * scale;
        }
    }
    Ok(out)
}

/// Pseudosppectral solver on a periodic one-dimensional grid.
///
/// See the module documentation for the grid, sign conventions, and
/// Nyquist-mode treatment. The fields are public so a solver can also be
/// assembled literally; every method re-validates them, so an invalid grid
/// (for example a non-power-of-two `n`) yields an error rather than a panic.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralSolver1d {
    /// Number of grid points (a nonzero power of two).
    pub n: usize,
    /// Periodic domain length (finite and positive).
    pub length: f64,
}

impl SpectralSolver1d {
    /// Creates a solver for `n` grid points on a periodic domain of the
    /// given `length`.
    ///
    /// Returns [`SpectralError::NotPowerOfTwo`] if `n` is zero or not a
    /// power of two, and [`SpectralError::InvalidInput`] if `length` is not
    /// finite and positive.
    pub fn new(n: usize, length: f64) -> Result<Self, SpectralError> {
        check_power_of_two(n)?;
        if !length.is_finite() || length <= 0.0 {
            return Err(SpectralError::InvalidInput(format!(
                "length must be finite and positive, got {length}"
            )));
        }
        Ok(Self { n, length })
    }

    /// Grid spacing `dx = length / n`.
    #[must_use]
    pub fn dx(&self) -> f64 {
        self.length / self.n as f64
    }

    fn validate(&self) -> Result<(), SpectralError> {
        check_power_of_two(self.n)?;
        if !self.length.is_finite() || self.length <= 0.0 {
            return Err(SpectralError::InvalidInput(format!(
                "length must be finite and positive, got {}",
                self.length
            )));
        }
        Ok(())
    }

    fn check_values(&self, values: &[f64]) -> Result<(), SpectralError> {
        self.validate()?;
        if values.len() != self.n {
            return Err(SpectralError::DimensionMismatch);
        }
        Ok(())
    }

    /// Physical wavenumber `k = 2*pi*q/length` for FFT mode index `mode`.
    ///
    /// The Nyquist mode (`mode == n / 2`, even `n`) maps to `q = +n / 2`;
    /// its sign is ambiguous and each operator documents how it treats it.
    fn wavenumber(&self, mode: usize) -> f64 {
        let half = self.n / 2;
        let q = if mode < half {
            mode as f64
        } else if mode > half {
            mode as f64 - self.n as f64
        } else {
            half as f64
        };
        TAU * q / self.length
    }

    fn is_nyquist(&self, mode: usize) -> bool {
        self.n > 1 && mode == self.n / 2
    }

    fn real_to_complex(values: &[f64]) -> Vec<C64> {
        values.iter().map(|&value| C64::from_real(value)).collect()
    }

    fn complex_to_real(values: &[C64]) -> Vec<f64> {
        values.iter().map(|value| value.re).collect()
    }

    /// Spectral first derivative of a real periodic grid function.
    ///
    /// Transforms `values`, multiplies mode `m` by `i * k_m`, zeroes the
    /// Nyquist mode (see the module documentation), and transforms back,
    /// returning the real derivative at the grid points. For a band-limited
    /// (resolved) periodic function this is exact up to round-off, unlike a
    /// finite-difference derivative whose error is algebraic in `dx`.
    ///
    /// Returns [`SpectralError::DimensionMismatch`] if the length of
    /// `values` differs from `n`, and [`SpectralError::NotPowerOfTwo`] if
    /// the grid was built by hand with an invalid `n`.
    pub fn derivative(&self, values: &[f64]) -> Result<Vec<f64>, SpectralError> {
        self.check_values(values)?;
        let mut modes = fft(&Self::real_to_complex(values))?;
        for (mode_index, mode) in modes.iter_mut().enumerate() {
            if self.is_nyquist(mode_index) {
                *mode = C64::ZERO;
            } else {
                let k = self.wavenumber(mode_index);
                *mode *= C64::new(0.0, k);
            }
        }
        Ok(Self::complex_to_real(&ifft(&modes)?))
    }

    /// Spectral Laplacian (second derivative) of a real periodic function.
    ///
    /// Multiplies mode `m` by `-k_m^2` (including at the Nyquist mode,
    /// where the multiplier is real and unambiguous) and transforms back.
    /// See [`derivative`](Self::derivative) for the error conditions.
    pub fn laplacian(&self, values: &[f64]) -> Result<Vec<f64>, SpectralError> {
        self.check_values(values)?;
        let mut modes = fft(&Self::real_to_complex(values))?;
        for (mode_index, mode) in modes.iter_mut().enumerate() {
            let k = self.wavenumber(mode_index);
            *mode = *mode * (-k * k);
        }
        Ok(Self::complex_to_real(&ifft(&modes)?))
    }

    /// Advances the heat equation `u_t = diffusivity * u_xx` by one exact
    /// spectral step of size `dt`, in place.
    ///
    /// Each Fourier mode is multiplied by the exact integrating factor
    /// `exp(-diffusivity * k^2 * dt)` and transformed back, so a single mode
    /// `sin(k x)` decays by exactly that factor (up to round-off) regardless
    /// of step size: there is no stability restriction. Repeated calls with
    /// step `dt` compose to the exact factor for the total time.
    ///
    /// `diffusivity` and `dt` must be finite and nonnegative (a negative
    /// product would be the ill-posed backward heat equation). Violations
    /// return [`SpectralError::InvalidInput`] and leave `values` unchanged,
    /// as does a length mismatch ([`SpectralError::DimensionMismatch`]).
    pub fn heat_step(
        &self,
        values: &mut Vec<f64>,
        diffusivity: f64,
        dt: f64,
    ) -> Result<(), SpectralError> {
        self.check_values(values)?;
        validate_nonnegative("diffusivity", diffusivity)?;
        validate_nonnegative("dt", dt)?;
        let mut modes = fft(&Self::real_to_complex(values))?;
        for (mode_index, mode) in modes.iter_mut().enumerate() {
            let k = self.wavenumber(mode_index);
            let factor = (-diffusivity * k * k * dt).exp();
            *mode = *mode * factor;
        }
        *values = Self::complex_to_real(&ifft(&modes)?);
        Ok(())
    }

    /// Advects `values` by the constant `speed` for `steps` steps of size
    /// `dt`, in place: the exact solution of `u_t + speed * u_x = 0`.
    ///
    /// The exact solution is the shift `u(x, t) = u0(x - speed * t)`. Each
    /// step applies the Fourier multiplier `exp(-i * k * speed * dt)`,
    /// transforms back, and repeats, so after `steps` steps every resolved
    /// mode carries the factor `exp(-i * k * speed * dt * steps)`: repeating
    /// the per-step shift is identical to one shift by the total
    /// displacement `speed * dt * steps` (exact spectral semi-Lagrangian
    /// advection for constant speed, with no interpolation error for
    /// band-limited data). At the Nyquist mode only the real part
    /// `cos(k * speed * dt)` is representable on a real grid and is applied
    /// (see the module documentation).
    ///
    /// `speed` and `dt` must be finite. Violations return
    /// [`SpectralError::InvalidInput`] and leave `values` unchanged, as does
    /// a length mismatch ([`SpectralError::DimensionMismatch`]). A zero
    /// step count is a validated no-op.
    pub fn advect(
        &self,
        values: &mut Vec<f64>,
        speed: f64,
        dt: f64,
        steps: usize,
    ) -> Result<(), SpectralError> {
        self.check_values(values)?;
        validate_finite("speed", speed)?;
        validate_finite("dt", dt)?;
        let shift = speed * dt;
        if steps == 0 || shift == 0.0 {
            return Ok(());
        }
        for _ in 0..steps {
            let mut modes = fft(&Self::real_to_complex(values))?;
            for (mode_index, mode) in modes.iter_mut().enumerate() {
                let k = self.wavenumber(mode_index);
                if self.is_nyquist(mode_index) {
                    *mode = *mode * (k * shift).cos();
                } else {
                    let angle = -k * shift;
                    *mode *= C64::new(angle.cos(), angle.sin());
                }
            }
            *values = Self::complex_to_real(&ifft(&modes)?);
        }
        Ok(())
    }
}

fn validate_finite(name: &str, value: f64) -> Result<(), SpectralError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SpectralError::InvalidInput(format!(
            "{name} must be finite, got {value}"
        )))
    }
}

fn validate_nonnegative(name: &str, value: f64) -> Result<(), SpectralError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(SpectralError::InvalidInput(format!(
            "{name} must be finite and nonnegative, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solver(n: usize, length: f64) -> SpectralSolver1d {
        SpectralSolver1d::new(n, length).unwrap()
    }

    fn max_abs_error(actual: &[f64], expected: impl Fn(usize) -> f64) -> f64 {
        actual
            .iter()
            .enumerate()
            .map(|(j, &value)| (value - expected(j)).abs())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn test_fft_ifft_roundtrip_and_known_transform() {
        let input: Vec<C64> = (0..16)
            .map(|j| C64::new((j as f64 * 0.37).sin(), (j as f64 * 0.11).cos()))
            .collect();
        let roundtrip = ifft(&fft(&input).unwrap()).unwrap();
        for (got, want) in roundtrip.iter().zip(&input) {
            let err = (*got - *want).abs();
            assert!(err < 1e-12, "roundtrip error {err:e}");
        }
        assert_eq!(fft(&[C64::ONE]), Ok(vec![C64::ONE]));
        let delta = fft(&[C64::ONE, C64::ZERO, C64::ZERO, C64::ZERO]).unwrap();
        assert!(delta.iter().all(|&v| (v - C64::ONE).abs() < 1e-14));
    }

    #[test]
    fn test_non_power_of_two_errors() {
        assert_eq!(
            SpectralSolver1d::new(48, 1.0),
            Err(SpectralError::NotPowerOfTwo)
        );
        assert_eq!(
            SpectralSolver1d::new(0, 1.0),
            Err(SpectralError::NotPowerOfTwo)
        );
        assert_eq!(fft(&vec![C64::ZERO; 48]), Err(SpectralError::NotPowerOfTwo));
        assert_eq!(ifft(&[C64::ZERO; 3]), Err(SpectralError::NotPowerOfTwo));
        let bad = SpectralSolver1d { n: 48, length: 1.0 };
        assert_eq!(
            bad.derivative(&vec![0.0; 48]),
            Err(SpectralError::NotPowerOfTwo)
        );
    }

    #[test]
    fn test_derivative_of_sine_mode_is_spectrally_accurate() {
        let (n, length, mode) = (64_usize, 2.0_f64, 3.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let k = TAU * mode / length;
        let values: Vec<f64> = (0..n).map(|j| (k * j as f64 * dx).sin()).collect();
        let deriv = s.derivative(&values).unwrap();
        let exact = |j: usize| k * (k * j as f64 * dx).cos();
        let spectral_err = max_abs_error(&deriv, exact);
        assert!(
            spectral_err < 1e-10,
            "spectral derivative error {spectral_err:e}"
        );

        // Central finite difference on the same grid: algebraic error that
        // must be far larger than the spectral error.
        let fd: Vec<f64> = (0..n)
            .map(|j| (values[(j + 1) % n] - values[(j + n - 1) % n]) / (2.0 * dx))
            .collect();
        let fd_err = max_abs_error(&fd, exact);
        assert!(fd_err > 0.0, "finite-difference error unexpectedly zero");
        assert!(
            spectral_err < fd_err / 100.0,
            "spectral {spectral_err:e} not 100x below FD {fd_err:e}"
        );
    }

    #[test]
    fn test_laplacian_of_mode() {
        let (n, length, mode) = (64_usize, 2.0_f64, 3.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let k = TAU * mode / length;
        let values: Vec<f64> = (0..n).map(|j| (k * j as f64 * dx).sin()).collect();
        let lap = s.laplacian(&values).unwrap();
        let err = max_abs_error(&lap, |j| -k * k * (k * j as f64 * dx).sin());
        assert!(err < 1e-10, "laplacian error {err:e}");
    }

    #[test]
    fn test_derivative_of_constant_is_zero() {
        let s = solver(32, 1.5);
        let deriv = s.derivative(&vec![2.75; 32]).unwrap();
        assert!(deriv.iter().all(|v| v.abs() < 1e-12));
        let lap = s.laplacian(&vec![2.75; 32]).unwrap();
        assert!(lap.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn test_heat_mode_decay_is_exact() {
        let (n, length, mode) = (64_usize, 1.0_f64, 2.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let k = TAU * mode / length;
        let mut values: Vec<f64> = (0..n).map(|j| (k * j as f64 * dx).sin()).collect();
        let (nu, dt, steps) = (0.05_f64, 0.003_f64, 10_usize);
        for _ in 0..steps {
            s.heat_step(&mut values, nu, dt).unwrap();
        }
        let amplitude = (-nu * k * k * dt * steps as f64).exp();
        let err = max_abs_error(&values, |j| amplitude * (k * j as f64 * dx).sin());
        let rel = err / amplitude;
        assert!(rel < 1e-10, "heat decay relative error {rel:e}");
    }

    #[test]
    fn test_advection_by_whole_cells_recovers_permutation() {
        let (n, length) = (64_usize, 2.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let initial: Vec<f64> = (0..n)
            .map(|j| {
                let x = j as f64 * dx;
                (TAU * x / length).sin() + 0.5 * (TAU * 2.0 * x / length).cos()
                    - 0.25 * (TAU * 5.0 * x / length).sin()
            })
            .collect();
        let mut values = initial.clone();
        let speed = 1.5_f64;
        let dt = 3.0 * dx / speed;
        s.advect(&mut values, speed, dt, 1).unwrap();
        let expected: Vec<f64> = (0..n).map(|j| initial[(j + n - 3) % n]).collect();
        let err = max_abs_error(&values, |j| expected[j]);
        assert!(err < 1e-12, "whole-cell advection error {err:e}");
    }

    #[test]
    fn test_advection_by_half_cell_matches_analytic_shift() {
        let (n, length, mode) = (128_usize, 1.0_f64, 4.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let k = TAU * mode / length;
        let mut values: Vec<f64> = (0..n).map(|j| (k * j as f64 * dx).sin()).collect();
        let speed = 0.7_f64;
        let dt = 0.5 * dx / speed;
        s.advect(&mut values, speed, dt, 1).unwrap();
        let shift = speed * dt;
        let l2_err = (values
            .iter()
            .enumerate()
            .map(|(j, &v)| {
                let exact = (k * (j as f64 * dx - shift)).sin();
                (v - exact) * (v - exact)
            })
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(l2_err < 1e-8, "half-cell advection L2 error {l2_err:e}");
    }

    #[test]
    fn test_repeated_advection_equals_single_shift() {
        let (n, length) = (64_usize, 1.0_f64);
        let s = solver(n, length);
        let dx = s.dx();
        let initial: Vec<f64> = (0..n)
            .map(|j| (TAU * 3.0 * j as f64 * dx / length).sin())
            .collect();
        let mut repeated = initial.clone();
        let mut single = initial;
        s.advect(&mut repeated, 1.3, 0.25 * dx / 1.3, 4).unwrap();
        s.advect(&mut single, 1.3, dx / 1.3, 1).unwrap();
        let err = max_abs_error(&repeated, |j| single[j]);
        assert!(err < 1e-12, "repeated vs single shift {err:e}");
    }

    #[test]
    fn test_dimension_mismatch_and_invalid_input() {
        let s = solver(16, 1.0);
        assert_eq!(
            s.derivative(&[0.0; 8]),
            Err(SpectralError::DimensionMismatch)
        );
        assert_eq!(
            s.laplacian(&vec![0.0; 32]),
            Err(SpectralError::DimensionMismatch)
        );
        let mut values = vec![0.0; 16];
        assert!(matches!(
            s.heat_step(&mut values, -1.0, 0.1),
            Err(SpectralError::InvalidInput(_))
        ));
        assert!(matches!(
            s.heat_step(&mut values, 0.1, f64::NAN),
            Err(SpectralError::InvalidInput(_))
        ));
        assert!(matches!(
            s.advect(&mut values, f64::INFINITY, 0.1, 1),
            Err(SpectralError::InvalidInput(_))
        ));
        let zero_length = SpectralSolver1d::new(16, 0.0).unwrap_err();
        assert!(matches!(zero_length, SpectralError::InvalidInput(_)));
        assert!(values.iter().all(|&v| v == 0.0));
    }
}
