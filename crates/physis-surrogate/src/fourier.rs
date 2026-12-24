//! A periodic complex Fourier basis: the transform uniform advection lives in.
//!
//! The Neumann cosine basis of [`crate::spectral`] is the eigenbasis of the
//! five-point Laplacian with mirror ghosts, but a uniform translation is not
//! diagonal in it: `cos(pi p x)` shifted by `u dt` picks up a `sin(pi p x)`
//! component, and with Neumann walls a uniform velocity also carries flux
//! through the wall. On a periodic lattice, by contrast, a uniform velocity is
//! a circulant operator and every complex Fourier mode is an eigenfunction,
//! with eigenvalue `exp(-i k · u dt)` for advection and `exp(-alpha |k|² dt)`
//! for diffusion.
//!
//! [`FourierBasis`] is the orthonormal 2D DFT on the cell-centred lattice,
//! truncated at signed wavenumbers `|p|, |q| <= k_band`. The analysis and
//! synthesis are exact inverses, so multipliers are the only approximation.

use crate::fft::{Complex, Fft};
use crate::field::Field;
use crate::regime::Truncation;
use crate::spectral::BasisError;

/// Orthonormal periodic Fourier basis on an `nx * ny` lattice, truncated at
/// signed wavenumbers `|p|, |q| <= k_band`.
#[derive(Clone, Debug)]
pub struct FourierBasis {
    nx: usize,
    ny: usize,
    k_band: usize,
    row: Fft,
    column: Fft,
    analysis_scale: f64,
    synthesis_scale: f64,
}

impl FourierBasis {
    /// Builds the basis for an `nx * ny` lattice and a `k_band` truncation.
    ///
    /// # Errors
    ///
    /// Returns [`BasisError`] when an axis is empty, not a power of two, or
    /// when `k_band >= min(nx, ny) / 2`.
    pub fn new(nx: usize, ny: usize, k_band: usize) -> Result<Self, BasisError> {
        if nx == 0 || ny == 0 {
            return Err(BasisError::Empty);
        }
        if !nx.is_power_of_two() || !ny.is_power_of_two() {
            return Err(BasisError::NotPowerOfTwo);
        }
        if k_band >= nx.min(ny) / 2 {
            return Err(BasisError::BandTooWide);
        }
        let cells = (nx * ny) as f64;
        Ok(Self {
            nx,
            ny,
            k_band,
            row: Fft::new(nx),
            column: Fft::new(ny),
            analysis_scale: 1.0 / cells.sqrt(),
            synthesis_scale: cells.sqrt(),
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

    /// Highest retained signed wavenumber along either axis.
    pub fn k_band(&self) -> usize {
        self.k_band
    }

    /// Number of retained modes, `(2 k_band + 1)²`.
    pub fn mode_count(&self) -> usize {
        (2 * self.k_band + 1) * (2 * self.k_band + 1)
    }

    /// Position of signed mode `(p, q)` in the parameter vector, if retained.
    pub fn mode_index(&self, p: isize, q: isize) -> Option<usize> {
        let k = self.k_band as isize;
        if p.abs() <= k && q.abs() <= k {
            Some(((p + k) as usize) * (2 * self.k_band + 1) + (q + k) as usize)
        } else {
            None
        }
    }

    /// Signed wavenumber pair of retained mode `index`.
    pub fn mode_of(&self, index: usize) -> (isize, isize) {
        let width = 2 * self.k_band + 1;
        let k = self.k_band as isize;
        ((index / width) as isize - k, (index % width) as isize - k)
    }

    /// Number of independent complex multipliers: one per conjugate pair.
    ///
    /// A real field has `X(-k) = conj(X(k))`, so a real multiplier must satisfy
    /// `m(-k) = conj(m(k))`. Storing one multiplier per pair halves the
    /// parameters and makes the field loss and the coefficient loss identical.
    pub fn independent_count(&self) -> usize {
        self.mode_count().div_ceil(2)
    }

    /// Whether `(p, q)` is the canonical representative of its conjugate pair.
    pub fn is_canonical(p: isize, q: isize) -> bool {
        p > 0 || (p == 0 && q >= 0)
    }

    /// The canonical signed mode of independent parameter `index`.
    pub fn independent_mode(&self, index: usize) -> (isize, isize) {
        let k = self.k_band as isize;
        let mut count = 0usize;
        for p in 0..=k {
            let q_start = if p == 0 { 0 } else { -k };
            let width = (k - q_start + 1) as usize;
            if index < count + width {
                return (p, q_start + (index - count) as isize);
            }
            count += width;
        }
        unreachable!("independent index is out of range")
    }

    /// Independent parameter index of signed mode `(p, q)`, if retained.
    pub fn independent_index(&self, p: isize, q: isize) -> Option<usize> {
        self.mode_index(p, q)?;
        let (cp, cq) = if Self::is_canonical(p, q) {
            (p, q)
        } else {
            (-p, -q)
        };
        let k = self.k_band as isize;
        let mut index = 0usize;
        for pp in 0..cp {
            index += if pp == 0 {
                (k + 1) as usize
            } else {
                (2 * k + 1) as usize
            };
        }
        let q_start = if cp == 0 { 0 } else { -k };
        index += (cq - q_start) as usize;
        Some(index)
    }

    /// Slot of signed mode `(p, q)` in the full `nx * ny` coefficient vector.
    pub fn slot(&self, p: isize, q: isize) -> usize {
        p.rem_euclid(self.nx as isize) as usize
            + (q.rem_euclid(self.ny as isize) as usize) * self.nx
    }

    /// Signed wavenumber of an unsigned DFT index along an axis of length `n`.
    pub fn signed(index: usize, n: usize) -> isize {
        if index <= n / 2 {
            index as isize
        } else {
            index as isize - n as isize
        }
    }

    /// Orthonormal 2D Fourier analysis, `nx * ny` coefficients in `[p + q nx]`.
    pub fn analysis(&self, field: &Field) -> Vec<Complex> {
        assert_eq!(
            (field.nx(), field.ny()),
            (self.nx, self.ny),
            "field shape does not match the Fourier basis"
        );
        let mut grid: Vec<Complex> = field
            .values()
            .iter()
            .map(|&value| Complex::new(value, 0.0))
            .collect();
        let mut column = vec![Complex::ZERO; self.ny];
        for j in 0..self.ny {
            self.row.forward(&mut grid[j * self.nx..(j + 1) * self.nx]);
        }
        for p in 0..self.nx {
            for (j, slot) in column.iter_mut().enumerate() {
                *slot = grid[p + j * self.nx];
            }
            self.column.forward(&mut column);
            for (j, &value) in column.iter().enumerate() {
                grid[p + j * self.nx] = value.scale(self.analysis_scale);
            }
        }
        grid
    }

    /// Inverse of [`FourierBasis::analysis`], taking the real part.
    pub fn synthesis(&self, coefs: &[Complex]) -> Field {
        assert_eq!(coefs.len(), self.nx * self.ny, "wrong coefficient count");
        let mut grid = coefs.to_vec();
        let mut column = vec![Complex::ZERO; self.ny];
        for p in 0..self.nx {
            for (j, slot) in column.iter_mut().enumerate() {
                *slot = grid[p + j * self.nx];
            }
            self.column.inverse(&mut column);
            for (j, &value) in column.iter().enumerate() {
                grid[p + j * self.nx] = value;
            }
        }
        let mut values = vec![0.0; self.nx * self.ny];
        for j in 0..self.ny {
            let mut row: Vec<Complex> = grid[j * self.nx..(j + 1) * self.nx].to_vec();
            self.row.inverse(&mut row);
            for (i, value) in row.iter().enumerate() {
                values[i + j * self.nx] = value.re * self.synthesis_scale;
            }
        }
        Field::from_values(self.nx, self.ny, values).expect("shape is non-empty by construction")
    }

    /// Fraction of the coefficient energy outside the retained band.
    pub fn tail_fraction(&self, coefs: &[Complex]) -> f64 {
        let mut total = 0.0;
        let mut outside = 0.0;
        for q in 0..self.ny {
            let qs = Self::signed(q, self.ny);
            for p in 0..self.nx {
                let ps = Self::signed(p, self.nx);
                let energy = coefs[p + q * self.nx].norm_sqr();
                total += energy;
                if self.mode_index(ps, qs).is_none() {
                    outside += energy;
                }
            }
        }
        if total == 0.0 { 0.0 } else { outside / total }
    }
}

impl Truncation for FourierBasis {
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
