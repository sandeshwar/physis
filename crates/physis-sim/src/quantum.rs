//! One-dimensional time-dependent Schrodinger equation by the split-step
//! Fourier (Strang) method, plus exact spectra for the particle in a box
//! and the harmonic oscillator. Standard library only.
//!
//! Grid convention: sample j sits at x_j = (j - n/2) dx for j in 0..n on a
//! periodic domain of length L = n dx. The FFT acts on samples in index
//! order, so the negative-frequency modes wrap to the second half.

use std::error::Error;
use std::f64::consts::PI;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub};

/// Complex number with f64 parts, sufficient for wave functions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    pub fn exp_i(theta: f64) -> Self {
        Self {
            re: theta.cos(),
            im: theta.sin(),
        }
    }

    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl From<f64> for C64 {
    fn from(re: f64) -> Self {
        Self::from_real(re)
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

impl MulAssign<f64> for C64 {
    fn mul_assign(&mut self, rhs: f64) {
        *self = *self * rhs;
    }
}

impl Div<f64> for C64 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl DivAssign<f64> for C64 {
    fn div_assign(&mut self, rhs: f64) {
        *self = *self / rhs;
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

/// Errors from the quantum module.
#[derive(Clone, Debug, PartialEq)]
pub enum QuantumError {
    NotPowerOfTwo,
    DimensionMismatch,
    InvalidInput(String),
}

impl fmt::Display for QuantumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPowerOfTwo => write!(f, "grid size must be a power of two"),
            Self::DimensionMismatch => write!(f, "array length does not match grid size"),
            Self::InvalidInput(msg) => write!(f, "{msg}"),
        }
    }
}

impl Error for QuantumError {}

pub type QuantumResult<T> = Result<T, QuantumError>;

fn check_power_of_two(n: usize) -> QuantumResult<()> {
    if n == 0 || n & (n - 1) != 0 {
        Err(QuantumError::NotPowerOfTwo)
    } else {
        Ok(())
    }
}

fn check_positive(name: &str, value: f64) -> QuantumResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(QuantumError::InvalidInput(format!(
            "{name} must be positive and finite"
        )))
    }
}

fn coordinate(j: usize, n: usize, dx: f64) -> f64 {
    (j as f64 - n as f64 * 0.5) * dx
}

/// Centered coordinates x_j = (j - n/2) dx for j in 0..n.
pub fn centered_coordinates(n: usize, dx: f64) -> Vec<f64> {
    (0..n).map(|j| coordinate(j, n, dx)).collect()
}

fn wave_number(mode: usize, n: usize, dx: f64) -> f64 {
    let m = if mode * 2 < n {
        mode as i64
    } else {
        mode as i64 - n as i64
    };
    2.0 * PI * m as f64 / (n as f64 * dx)
}

fn transform(input: &[C64], inverse: bool) -> QuantumResult<Vec<C64>> {
    let n = input.len();
    check_power_of_two(n)?;
    if n == 1 {
        return Ok(input.to_vec());
    }
    let mut a = input.to_vec();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let sign = if inverse { 1.0 } else { -1.0 };
        let wlen = C64::exp_i(sign * 2.0 * PI / len as f64);
        let half = len / 2;
        for chunk in a.chunks_mut(len) {
            let mut w = C64::ONE;
            for k in 0..half {
                let u = chunk[k];
                let v = chunk[k + half] * w;
                chunk[k] = u + v;
                chunk[k + half] = u - v;
                w *= wlen;
            }
        }
        len *= 2;
    }
    if inverse {
        let scale = 1.0 / n as f64;
        for v in &mut a {
            *v *= scale;
        }
    }
    Ok(a)
}

/// Forward iterative radix-2 FFT: F_m = sum_j a_j exp(-2 pi i j m / n).
/// Only power-of-two lengths are accepted.
pub fn fft(input: &[C64]) -> QuantumResult<Vec<C64>> {
    transform(input, false)
}

/// Inverse FFT, including the 1/n factor, so ifft(fft(a)) == a.
pub fn ifft(input: &[C64]) -> QuantumResult<Vec<C64>> {
    transform(input, true)
}

/// Gaussian packet psi(x) proportional to exp(-(x-x0)^2/(4 sigma^2))
/// times exp(i k0 (x-x0)), normalized so norm2(psi, dx) is 1. Here sigma
/// is the standard deviation of |psi|^2 and hbar*k0 is the mean momentum
/// once hbar is supplied to expectation_p.
pub fn gaussian_packet(n: usize, dx: f64, x0: f64, sigma: f64, k0: f64) -> QuantumResult<Vec<C64>> {
    check_power_of_two(n)?;
    check_positive("dx", dx)?;
    check_positive("sigma", sigma)?;
    if !x0.is_finite() || !k0.is_finite() {
        return Err(QuantumError::InvalidInput(
            "x0 and k0 must be finite".to_string(),
        ));
    }
    let mut psi = Vec::with_capacity(n);
    for j in 0..n {
        let d = coordinate(j, n, dx) - x0;
        let envelope = (-d * d / (4.0 * sigma * sigma)).exp();
        psi.push(C64::exp_i(k0 * d) * envelope);
    }
    let norm = norm2(&psi, dx).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(QuantumError::InvalidInput(
            "gaussian packet has zero norm".to_string(),
        ));
    }
    for v in &mut psi {
        *v /= norm;
    }
    Ok(psi)
}

/// Discrete norm: sum_j |psi_j|^2 dx.
pub fn norm2(psi: &[C64], dx: f64) -> f64 {
    psi.iter().map(|v| v.norm_sqr()).sum::<f64>() * dx
}

/// Mean position on the centered grid, normalized by norm2. A zero state
/// returns 0.
pub fn expectation_x(psi: &[C64], dx: f64) -> f64 {
    let total = norm2(psi, dx);
    if total == 0.0 || !total.is_finite() {
        return 0.0;
    }
    let n = psi.len();
    let weighted: f64 = psi
        .iter()
        .enumerate()
        .map(|(j, v)| coordinate(j, n, dx) * v.norm_sqr())
        .sum();
    weighted * dx / total
}

/// Variance of position: <x^2> - <x>^2 on the centered grid.
pub fn position_variance(psi: &[C64], dx: f64) -> f64 {
    let total = norm2(psi, dx);
    if total == 0.0 || !total.is_finite() {
        return 0.0;
    }
    let mean = expectation_x(psi, dx);
    let n = psi.len();
    let weighted: f64 = psi
        .iter()
        .enumerate()
        .map(|(j, v)| {
            let d = coordinate(j, n, dx) - mean;
            d * d * v.norm_sqr()
        })
        .sum();
    weighted * dx / total
}

/// Mean momentum hbar*k via the FFT: the spectral-power weighted average
/// of hbar*k_m over wrapped modes m. Errors on non-power-of-two input or
/// a zero state.
pub fn expectation_p(psi: &[C64], dx: f64, hbar: f64) -> QuantumResult<f64> {
    check_positive("dx", dx)?;
    check_positive("hbar", hbar)?;
    let hat = fft(psi)?;
    let power: f64 = hat.iter().map(|v| v.norm_sqr()).sum();
    if power == 0.0 || !power.is_finite() {
        return Err(QuantumError::InvalidInput("zero wave function".to_string()));
    }
    let n = psi.len();
    let weighted: f64 = hat
        .iter()
        .enumerate()
        .map(|(mode, v)| hbar * wave_number(mode, n, dx) * v.norm_sqr())
        .sum();
    Ok(weighted / power)
}

/// Harmonic potential 0.5 * mass * omega^2 * x^2 on the centered grid.
pub fn harmonic_potential(n: usize, dx: f64, mass: f64, omega: f64) -> Vec<f64> {
    let coeff = 0.5 * mass * omega * omega;
    centered_coordinates(n, dx)
        .iter()
        .map(|x| coeff * x * x)
        .collect()
}

/// Particle in a box: E_n = hbar^2 pi^2 n^2 / (2 mass L^2) for n = 1..=count.
/// Returns an empty vector for a zero count or non-positive parameters.
pub fn particle_in_box_energies(count: usize, length: f64, mass: f64, hbar: f64) -> Vec<f64> {
    if count == 0
        || [length, mass, hbar]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Vec::new();
    }
    let prefactor = hbar * hbar * PI * PI / (2.0 * mass * length * length);
    (1..=count)
        .map(|n| prefactor * n as f64 * n as f64)
        .collect()
}

/// Harmonic oscillator: E_n = hbar*omega*(n + 1/2) for n = 0..count.
/// Returns an empty vector for a zero count or non-positive parameters.
pub fn harmonic_oscillator_energies(count: usize, hbar: f64, omega: f64) -> Vec<f64> {
    if count == 0 || [hbar, omega].iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Vec::new();
    }
    (0..count)
        .map(|n| hbar * omega * (n as f64 + 0.5))
        .collect()
}

/// Parameters and state for the 1D split-step Fourier solver.
#[derive(Clone, Debug, PartialEq)]
pub struct WavePacket1d {
    pub n: usize,
    pub dx: f64,
    pub potential: Vec<f64>,
    pub mass: f64,
    pub hbar: f64,
    pub psi: Vec<C64>,
}

fn apply_split_step(
    n: usize,
    dx: f64,
    potential: &[f64],
    mass: f64,
    hbar: f64,
    psi: &mut [C64],
    dt: f64,
) -> QuantumResult<()> {
    check_power_of_two(n)?;
    if psi.len() != n || potential.len() != n {
        return Err(QuantumError::DimensionMismatch);
    }
    if !dt.is_finite() {
        return Err(QuantumError::InvalidInput("dt must be finite".to_string()));
    }
    if dt == 0.0 {
        return Ok(());
    }
    let half_phase = -dt / (2.0 * hbar);
    for (value, &site_potential) in psi.iter_mut().zip(potential.iter()) {
        *value *= C64::exp_i(half_phase * site_potential);
    }
    let mut hat = fft(psi)?;
    for (mode, value) in hat.iter_mut().enumerate() {
        let k = wave_number(mode, n, dx);
        *value *= C64::exp_i(-hbar * k * k * dt / (2.0 * mass));
    }
    let back = ifft(&hat)?;
    psi.copy_from_slice(&back);
    for (value, &site_potential) in psi.iter_mut().zip(potential.iter()) {
        *value *= C64::exp_i(half_phase * site_potential);
    }
    Ok(())
}

impl WavePacket1d {
    /// Build a packet. n must be a power of two and potential and psi must
    /// both have length n; dx, mass and hbar must be positive and finite.
    pub fn new(
        n: usize,
        dx: f64,
        potential: Vec<f64>,
        mass: f64,
        hbar: f64,
        psi: Vec<C64>,
    ) -> QuantumResult<Self> {
        check_power_of_two(n)?;
        if potential.len() != n || psi.len() != n {
            return Err(QuantumError::DimensionMismatch);
        }
        check_positive("dx", dx)?;
        check_positive("mass", mass)?;
        check_positive("hbar", hbar)?;
        if potential.iter().any(|v| !v.is_finite()) || psi.iter().any(|v| !v.is_finite()) {
            return Err(QuantumError::InvalidInput(
                "potential and psi must be finite".to_string(),
            ));
        }
        Ok(Self {
            n,
            dx,
            potential,
            mass,
            hbar,
            psi,
        })
    }

    /// Packet with zero potential.
    pub fn zero_potential(
        n: usize,
        dx: f64,
        mass: f64,
        hbar: f64,
        psi: Vec<C64>,
    ) -> QuantumResult<Self> {
        Self::new(n, dx, vec![0.0; n], mass, hbar, psi)
    }

    /// One Strang-split step of size dt on the stored state: potential
    /// half-step, FFT kinetic step, potential half-step.
    pub fn split_step(&mut self, dt: f64) -> QuantumResult<()> {
        apply_split_step(
            self.n,
            self.dx,
            &self.potential,
            self.mass,
            self.hbar,
            &mut self.psi,
            dt,
        )
    }

    /// One Strang-split step on an external slice of length n, leaving the
    /// stored state untouched.
    pub fn split_step_slice(&self, psi: &mut [C64], dt: f64) -> QuantumResult<()> {
        apply_split_step(
            self.n,
            self.dx,
            &self.potential,
            self.mass,
            self.hbar,
            psi,
            dt,
        )
    }

    /// Advance the stored state by steps steps of size dt.
    pub fn evolve(&mut self, dt: f64, steps: usize) -> QuantumResult<()> {
        if !dt.is_finite() {
            return Err(QuantumError::InvalidInput("dt must be finite".to_string()));
        }
        for _ in 0..steps {
            self.split_step(dt)?;
        }
        Ok(())
    }

    pub fn norm2(&self) -> f64 {
        norm2(&self.psi, self.dx)
    }

    pub fn expectation_x(&self) -> f64 {
        expectation_x(&self.psi, self.dx)
    }

    pub fn expectation_p(&self) -> QuantumResult<f64> {
        expectation_p(&self.psi, self.dx, self.hbar)
    }

    pub fn position_variance(&self) -> f64 {
        position_variance(&self.psi, self.dx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c64_arithmetic() {
        let a = C64::new(1.0, 2.0);
        let b = C64::new(3.0, 4.0);
        assert_eq!(a * b, C64::new(-5.0, 10.0));
        assert_eq!(a + b, C64::new(4.0, 6.0));
        assert_eq!(a - b, C64::new(-2.0, -2.0));
        assert_eq!(-a, C64::new(-1.0, -2.0));
        assert_eq!(a.conj(), C64::new(1.0, -2.0));
        assert_eq!(a.norm_sqr(), 5.0);
        assert_eq!(a * 2.0, C64::new(2.0, 4.0));
        assert_eq!(a / 2.0, C64::new(0.5, 1.0));
    }

    #[test]
    fn fft_roundtrip_identity() {
        let input: Vec<C64> = (0..64)
            .map(|j| {
                let t = j as f64;
                C64::new(
                    (0.37 * t).sin() + (0.11 * t).cos(),
                    (0.19 * t).cos() - (0.07 * t).sin(),
                )
            })
            .collect();
        let back = ifft(&fft(&input).unwrap()).unwrap();
        let max_err = input
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0f64, f64::max);
        println!("fft roundtrip max error {max_err:e}");
        assert!(max_err < 1e-12);
    }

    #[test]
    fn fft_of_delta_is_all_ones() {
        let mut delta = vec![C64::ZERO; 16];
        delta[0] = C64::ONE;
        let spectrum = fft(&delta).unwrap();
        let max_err = spectrum
            .iter()
            .map(|v| (*v - C64::ONE).abs())
            .fold(0.0f64, f64::max);
        println!("fft delta max error {max_err:e}");
        assert!(max_err < 1e-12);
    }

    #[test]
    fn rejects_non_power_of_two_and_bad_lengths() {
        assert_eq!(fft(&[C64::ONE; 3]), Err(QuantumError::NotPowerOfTwo));
        assert_eq!(ifft(&[C64::ONE; 6]), Err(QuantumError::NotPowerOfTwo));
        assert_eq!(
            gaussian_packet(48, 0.1, 0.0, 1.0, 0.0),
            Err(QuantumError::NotPowerOfTwo)
        );
        let bad = WavePacket1d::new(3, 0.1, vec![0.0; 3], 1.0, 1.0, vec![C64::ZERO; 3]);
        assert_eq!(bad, Err(QuantumError::NotPowerOfTwo));
        let short = WavePacket1d::new(4, 0.1, vec![0.0; 3], 1.0, 1.0, vec![C64::ZERO; 4]);
        assert_eq!(short, Err(QuantumError::DimensionMismatch));
    }

    #[test]
    fn gaussian_packet_is_normalized() {
        let psi = gaussian_packet(256, 0.1, -2.0, 1.5, 0.5).unwrap();
        let value = norm2(&psi, 0.1);
        println!("gaussian norm2 {value:.15}");
        assert!((value - 1.0).abs() < 1e-12);
        let p = expectation_p(&psi, 0.1, 1.0).unwrap();
        println!("gaussian expectation_p {p:.12} expected 0.5");
        assert!((p - 0.5).abs() < 1e-6);
    }

    #[test]
    fn free_gaussian_moves_and_spreads() {
        let (n, dx) = (512, 0.1);
        let psi = gaussian_packet(n, dx, 0.0, 1.0, 2.0).unwrap();
        let mut packet = WavePacket1d::zero_potential(n, dx, 1.0, 1.0, psi).unwrap();
        let x0 = packet.expectation_x();
        let var0 = packet.position_variance();
        packet.evolve(0.01, 100).unwrap();
        let x1 = packet.expectation_x();
        let var1 = packet.position_variance();
        let norm = packet.norm2();
        println!(
            "free packet x0 {x0:.10} x1 {x1:.10} dx_expected 2 var0 {var0:.10} var1 {var1:.10} norm2 {norm:.15}"
        );
        assert!(((x1 - x0) - 2.0).abs() < 0.04);
        assert!((norm - 1.0).abs() < 1e-10);
        assert!(var1 > var0);
    }

    #[test]
    fn harmonic_packet_flips_sign_at_half_period() {
        let (n, dx) = (512, 0.05);
        let sigma = (0.5f64).sqrt();
        let psi = gaussian_packet(n, dx, 2.0, sigma, 0.0).unwrap();
        let potential = harmonic_potential(n, dx, 1.0, 1.0);
        let mut packet = WavePacket1d::new(n, dx, potential, 1.0, 1.0, psi).unwrap();
        let x0 = packet.expectation_x();
        packet.evolve(0.01, 157).unwrap();
        let x_quarter = packet.expectation_x();
        packet.evolve(0.01, 157).unwrap();
        let x_half = packet.expectation_x();
        println!(
            "harmonic x0 {x0:.10} x_quarter_pi {x_quarter:.10} x_half_period {x_half:.10} expected -2"
        );
        assert!(x_quarter.abs() < 0.2);
        assert!(x_half < 0.0);
        assert!(((x_half + 2.0) / 2.0).abs() < 0.10);
        assert!((packet.norm2() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn box_energies_ratio_is_four() {
        let energies = particle_in_box_energies(3, 2.0, 3.0, 1.0);
        let ratio = energies[1] / energies[0];
        println!("box energies {:?} E2/E1 {ratio:.15}", energies);
        assert!((ratio - 4.0).abs() < 1e-12);
        assert!(((energies[2] / energies[0]) - 9.0).abs() < 1e-12);
    }

    #[test]
    fn harmonic_oscillator_spacing_is_exact() {
        let energies = harmonic_oscillator_energies(4, 1.0, 2.0);
        println!("ho energies {:?}", energies);
        assert_eq!(energies, vec![1.0, 3.0, 5.0, 7.0]);
        assert_eq!(energies[1] - energies[0], 2.0);
        assert_eq!(energies[2] - energies[1], 2.0);
        assert_eq!(energies[3] - energies[2], 2.0);
    }
}
