//! A radix-2 complex FFT and the real even-symmetric (cosine) transform.
//!
//! [`Fft`] is an in-place iterative Cooley–Tukey transform of a power-of-two
//! length with precomputed bit-reversal and twiddle tables.
//!
//! [`Dct`] is the even-symmetric Fourier transform of a real signal: the
//! discrete cosine transform of type II (forward) and III (inverse). It is the
//! transform the Neumann walls live in — reflecting a field about the wall
//! turns its cosine modes into the cosine basis, which is exactly the
//! eigenbasis of the cell-centred five-point Laplacian with mirror ghosts. The
//! transform is evaluated with a length-`n/2` complex FFT and the standard
//! even/odd split, so it costs a quarter of what a naive DFT would.

use std::f64::consts::PI;

/// A complex number in the plain `f64` pair the transform works with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// The additive identity.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Builds a complex number from its parts.
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `e^{i theta}`.
    pub fn cis(theta: f64) -> Self {
        Self {
            re: theta.cos(),
            im: theta.sin(),
        }
    }

    /// Scales by a real factor.
    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    /// The complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// `|self|²`.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl std::ops::Add for Complex {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

/// In-place radix-2 FFT of a fixed power-of-two length.
#[derive(Clone, Debug)]
pub struct Fft {
    n: usize,
    reverse: Vec<usize>,
    twiddle: Vec<Complex>,
}

impl Fft {
    /// Builds a transform for length `n`, which must be a power of two.
    ///
    /// # Panics
    ///
    /// Panics when `n` is zero or not a power of two.
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "FFT length must be a power of two");
        let bits = n.trailing_zeros();
        let shift = usize::BITS - bits;
        let reverse = (0..n)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> shift
                }
            })
            .collect();
        let twiddle = (0..n / 2)
            .map(|k| Complex::cis(-2.0 * PI * k as f64 / n as f64))
            .collect();
        Self {
            n,
            reverse,
            twiddle,
        }
    }

    /// The transform length.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the transform is empty (never: length is at least one).
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Forward transform in place, unnormalised.
    pub fn forward(&self, data: &mut [Complex]) {
        assert_eq!(data.len(), self.n, "FFT buffer length does not match");
        for (i, &j) in self.reverse.iter().enumerate() {
            if j > i {
                data.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= self.n {
            let half = len / 2;
            let stride = self.n / len;
            for chunk in data.chunks_exact_mut(len) {
                let (low, high) = chunk.split_at_mut(half);
                for (k, slot) in low.iter_mut().enumerate() {
                    let w = self.twiddle[k * stride];
                    let even = *slot;
                    let odd = high[k] * w;
                    *slot = even + odd;
                    high[k] = even - odd;
                }
            }
            len *= 2;
        }
    }

    /// Inverse transform in place, normalised by `1 / n`.
    pub fn inverse(&self, data: &mut [Complex]) {
        for value in data.iter_mut() {
            *value = value.conj();
        }
        self.forward(data);
        let scale = 1.0 / self.n as f64;
        for value in data.iter_mut() {
            *value = Complex::new(value.re * scale, -value.im * scale);
        }
    }
}

/// Real even-symmetric transform: DCT-II forward, DCT-III inverse.
///
/// Both directions run as one complex FFT of twice the length over the
/// field's mirror image about the wall. The forward transform is unnormalised,
/// `c[k] = sum_j x[j] cos(pi k (j + 1/2) / n)`, and [`Dct::inverse`] is its
/// exact inverse, `x[j] = (c[0]/2 + sum_{k>0} c[k] cos(...)) / n`.
#[derive(Clone, Debug)]
pub struct Dct {
    n: usize,
    doubled: Fft,
}

impl Dct {
    /// Builds transforms for length `n`, a power of two.
    ///
    /// # Panics
    ///
    /// Panics when `n` is zero or not a power of two.
    pub fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two() && n > 0,
            "DCT length must be a power of two"
        );
        Self {
            n,
            doubled: Fft::new(2 * n),
        }
    }

    /// The transform length.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the transform is empty (never: length is at least two).
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// DCT-II of a real slice of length `n`.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n, "DCT buffer length does not match");
        let n = self.n;
        let mut mirrored = vec![Complex::ZERO; 2 * n];
        for (j, &value) in x.iter().enumerate() {
            mirrored[j] = Complex::new(value, 0.0);
            mirrored[2 * n - 1 - j] = Complex::new(value, 0.0);
        }
        self.doubled.forward(&mut mirrored);
        (0..n)
            .map(|k| {
                let theta = PI * k as f64 / (2.0 * n as f64);
                0.5 * (mirrored[k].re * theta.cos() + mirrored[k].im * theta.sin())
            })
            .collect()
    }

    /// DCT-III, the exact inverse of [`Dct::forward`].
    pub fn inverse(&self, c: &[f64]) -> Vec<f64> {
        assert_eq!(c.len(), self.n, "DCT buffer length does not match");
        let n = self.n;
        let mut spectrum = vec![Complex::ZERO; 2 * n];
        for (k, &value) in c.iter().enumerate() {
            spectrum[k] = Complex::cis(PI * k as f64 / (2.0 * n as f64)).scale(2.0 * value);
        }
        for k in 1..n {
            spectrum[2 * n - k] = spectrum[k].conj();
        }
        self.doubled.inverse(&mut spectrum);
        spectrum[..n].iter().map(|z| z.re).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Complex, Dct, Fft};
    use std::f64::consts::PI;

    fn naive_dct(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        (0..n)
            .map(|k| {
                x.iter()
                    .enumerate()
                    .map(|(j, v)| v * (PI * k as f64 * (j as f64 + 0.5) / n as f64).cos())
                    .sum()
            })
            .collect()
    }

    #[test]
    fn fft_matches_a_naive_dft() {
        let n = 16;
        let signal: Vec<Complex> = (0..n)
            .map(|i| Complex::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
            .collect();
        let fft = Fft::new(n);
        let mut fast = signal.clone();
        fft.forward(&mut fast);
        for (k, value) in fast.iter().enumerate() {
            let expected: Complex = signal
                .iter()
                .enumerate()
                .fold(Complex::ZERO, |acc, (j, v)| {
                    acc + *v * Complex::cis(-2.0 * PI * k as f64 * j as f64 / n as f64)
                });
            assert!((value.re - expected.re).abs() < 1e-12);
            assert!((value.im - expected.im).abs() < 1e-12);
        }
    }

    #[test]
    fn dct_matches_a_naive_cosine_transform() {
        let n = 32;
        let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.4).exp() / 3.0).collect();
        let dct = Dct::new(n);
        let fast = dct.forward(&signal);
        let slow = naive_dct(&signal);
        let scale = slow.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        for (a, b) in fast.iter().zip(&slow) {
            assert!((a - b).abs() <= 1e-12 * scale, "{a} vs {b}");
        }
    }

    #[test]
    fn dct_round_trips() {
        let n = 32;
        let signal: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
        let dct = Dct::new(n);
        let back = dct.inverse(&dct.forward(&signal));
        for (a, b) in signal.iter().zip(&back) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn dct_diagonalises_the_neumann_laplacian() {
        // cos(pi p (j + 1/2) / n) is an eigenvector of the mirror-ghost
        // five-point Laplacian with eigenvalue 4 sin^2(pi p / 2n) / dx^2.
        let n = 16;
        let p = 3;
        let dx = 1.0 / n as f64;
        let field: Vec<f64> = (0..n)
            .map(|j| (PI * p as f64 * (j as f64 + 0.5) / n as f64).cos())
            .collect();
        let mut laplacian = vec![0.0; n];
        for j in 0..n {
            let left = if j == 0 { field[0] } else { field[j - 1] };
            let right = if j == n - 1 {
                field[n - 1]
            } else {
                field[j + 1]
            };
            laplacian[j] = (left - 2.0 * field[j] + right) / (dx * dx);
        }
        let lambda = 4.0 * (PI * p as f64 / (2.0 * n as f64)).sin().powi(2) / (dx * dx);
        for (l, f) in laplacian.iter().zip(&field) {
            assert!((l + lambda * f).abs() < 1e-9, "{l} vs {}", -lambda * f);
        }
    }
}
