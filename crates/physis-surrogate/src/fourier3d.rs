//! A periodic complex Fourier basis in three dimensions.
//!
//! [`FourierBasis3D`] is the orthonormal 3D DFT on a cell-centred cube lattice,
//! truncated at signed wavenumbers `|p|, |q|, |r| <= k_band`. The transform is
//! separable, so the analysis applies one length-`n` FFT per lattice line along
//! `x`, then `y`, then `z`, and the synthesis runs the three inverse passes in
//! reverse. Because it is orthonormal, a real field satisfies
//! `X(-k) = conj(X(k))` and one complex multiplier per conjugate pair is
//! enough to describe a real operator.

use crate::fft::{Complex, Fft};
use crate::field3d::Field3D;
use crate::regime3d::Truncation3D;
use crate::spectral::BasisError;

/// Orthonormal periodic Fourier basis on an `nx * ny * nz` lattice, truncated
/// at signed wavenumbers `|p|, |q|, |r| <= k_band`.
#[derive(Clone, Debug)]
pub struct FourierBasis3D {
    nx: usize,
    ny: usize,
    nz: usize,
    k_band: usize,
    x: Fft,
    y: Fft,
    z: Fft,
    analysis_scale: f64,
    synthesis_scale: f64,
}

impl FourierBasis3D {
    /// Builds the basis for an `nx * ny * nz` lattice and a `k_band`
    /// truncation.
    ///
    /// # Errors
    ///
    /// Returns [`BasisError`] when an axis is empty, not a power of two, or
    /// when `k_band >= min(nx, ny, nz) / 2`.
    pub fn new(nx: usize, ny: usize, nz: usize, k_band: usize) -> Result<Self, BasisError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(BasisError::Empty);
        }
        if !nx.is_power_of_two() || !ny.is_power_of_two() || !nz.is_power_of_two() {
            return Err(BasisError::NotPowerOfTwo);
        }
        if k_band >= nx.min(ny).min(nz) / 2 {
            return Err(BasisError::BandTooWide);
        }
        let cells = (nx * ny * nz) as f64;
        Ok(Self {
            nx,
            ny,
            nz,
            k_band,
            x: Fft::new(nx),
            y: Fft::new(ny),
            z: Fft::new(nz),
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

    /// Cells along `z`.
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Highest retained signed wavenumber along any axis.
    pub fn k_band(&self) -> usize {
        self.k_band
    }

    /// Number of retained modes, `(2 k_band + 1)³`.
    pub fn mode_count(&self) -> usize {
        let width = 2 * self.k_band + 1;
        width * width * width
    }

    /// Number of independent complex multipliers: one per conjugate pair.
    pub fn independent_count(&self) -> usize {
        self.mode_count().div_ceil(2)
    }

    /// Position of signed mode `(p, q, r)` in the full retained cube, if
    /// retained.
    pub fn mode_index(&self, p: isize, q: isize, r: isize) -> Option<usize> {
        let k = self.k_band as isize;
        if p.abs() <= k && q.abs() <= k && r.abs() <= k {
            let width = (2 * self.k_band + 1) as isize;
            Some((((p + k) * width + (q + k)) * width + (r + k)) as usize)
        } else {
            None
        }
    }

    /// Signed wavenumber triple of retained mode `index`.
    pub fn mode_of(&self, index: usize) -> (isize, isize, isize) {
        let width = 2 * self.k_band + 1;
        let k = self.k_band as isize;
        let r = (index % width) as isize - k;
        let q = ((index / width) % width) as isize - k;
        let p = (index / (width * width)) as isize - k;
        (p, q, r)
    }

    /// Whether `(p, q, r)` is the canonical representative of its conjugate
    /// pair: the first nonzero coordinate is positive, and the DC mode is its
    /// own representative.
    pub fn is_canonical(p: isize, q: isize, r: isize) -> bool {
        p > 0 || (p == 0 && (q > 0 || (q == 0 && r >= 0)))
    }

    /// Number of independent modes in the `p = 0` block of the enumeration.
    fn canonical_p0(&self) -> isize {
        let k = self.k_band as isize;
        let width = 2 * k + 1;
        (k + 1) + k * width
    }

    /// The canonical signed mode of independent parameter `index`.
    pub fn independent_mode(&self, index: usize) -> (isize, isize, isize) {
        let k = self.k_band as isize;
        let width = 2 * k + 1;
        let p0 = self.canonical_p0();
        let index = index as isize;
        assert!(index >= 0 && index < self.independent_count() as isize);
        if index < p0 {
            if index < k + 1 {
                (0, 0, index)
            } else {
                let offset = index - (k + 1);
                (0, 1 + offset / width, -k + offset % width)
            }
        } else {
            let offset = index - p0;
            let block = width * width;
            (
                1 + offset / block,
                -k + (offset % block) / width,
                -k + offset % width,
            )
        }
    }

    /// Independent parameter index of signed mode `(p, q, r)`, if retained.
    pub fn independent_index(&self, p: isize, q: isize, r: isize) -> Option<usize> {
        self.mode_index(p, q, r)?;
        let (p, q, r) = if Self::is_canonical(p, q, r) {
            (p, q, r)
        } else {
            (-p, -q, -r)
        };
        let k = self.k_band as isize;
        let width = 2 * k + 1;
        let index = if p > 0 {
            self.canonical_p0() + (p - 1) * width * width + (q + k) * width + (r + k)
        } else if q > 0 {
            (k + 1) + (q - 1) * width + (r + k)
        } else {
            r
        };
        Some(index as usize)
    }

    /// Slot of signed mode `(p, q, r)` in the full coefficient vector, in
    /// `i + nx * (j + ny * k)` order.
    pub fn slot(&self, p: isize, q: isize, r: isize) -> usize {
        p.rem_euclid(self.nx as isize) as usize
            + self.nx
                * (q.rem_euclid(self.ny as isize) as usize
                    + self.ny * r.rem_euclid(self.nz as isize) as usize)
    }

    /// Signed wavenumber of an unsigned DFT index along an axis of length `n`.
    pub fn signed(index: usize, n: usize) -> isize {
        if index <= n / 2 {
            index as isize
        } else {
            index as isize - n as isize
        }
    }

    /// Orthonormal 3D Fourier analysis, `nx * ny * nz` coefficients in
    /// `i + nx * (j + ny * k)` order.
    pub fn analysis(&self, field: &Field3D) -> Vec<Complex> {
        assert_eq!(
            (field.nx(), field.ny(), field.nz()),
            (self.nx, self.ny, self.nz),
            "field shape does not match the 3D Fourier basis"
        );
        let mut grid: Vec<Complex> = field
            .values()
            .iter()
            .map(|&value| Complex::new(value, 0.0))
            .collect();
        for k in 0..self.nz {
            for j in 0..self.ny {
                let start = j * self.nx + k * self.nx * self.ny;
                self.x.forward(&mut grid[start..start + self.nx]);
            }
        }
        let mut line = vec![Complex::ZERO; self.ny.max(self.nz)];
        for k in 0..self.nz {
            for i in 0..self.nx {
                for (j, slot) in line.iter_mut().take(self.ny).enumerate() {
                    *slot = grid[i + self.nx * (j + self.ny * k)];
                }
                self.y.forward(&mut line[..self.ny]);
                for (j, &value) in line.iter().take(self.ny).enumerate() {
                    grid[i + self.nx * (j + self.ny * k)] = value;
                }
            }
        }
        for j in 0..self.ny {
            for i in 0..self.nx {
                for (k, slot) in line.iter_mut().take(self.nz).enumerate() {
                    *slot = grid[i + self.nx * (j + self.ny * k)];
                }
                self.z.forward(&mut line[..self.nz]);
                for (k, &value) in line.iter().take(self.nz).enumerate() {
                    grid[i + self.nx * (j + self.ny * k)] = value.scale(self.analysis_scale);
                }
            }
        }
        grid
    }

    /// Inverse of [`FourierBasis3D::analysis`], taking the real part.
    pub fn synthesis(&self, coefs: &[Complex]) -> Field3D {
        assert_eq!(
            coefs.len(),
            self.nx * self.ny * self.nz,
            "wrong coefficient count"
        );
        let mut grid = coefs.to_vec();
        let mut line = vec![Complex::ZERO; self.ny.max(self.nz)];
        for j in 0..self.ny {
            for i in 0..self.nx {
                for (k, slot) in line.iter_mut().take(self.nz).enumerate() {
                    *slot = grid[i + self.nx * (j + self.ny * k)];
                }
                self.z.inverse(&mut line[..self.nz]);
                for (k, &value) in line.iter().take(self.nz).enumerate() {
                    grid[i + self.nx * (j + self.ny * k)] = value;
                }
            }
        }
        for k in 0..self.nz {
            for i in 0..self.nx {
                for (j, slot) in line.iter_mut().take(self.ny).enumerate() {
                    *slot = grid[i + self.nx * (j + self.ny * k)];
                }
                self.y.inverse(&mut line[..self.ny]);
                for (j, &value) in line.iter().take(self.ny).enumerate() {
                    grid[i + self.nx * (j + self.ny * k)] = value;
                }
            }
        }
        let mut values = vec![0.0; self.nx * self.ny * self.nz];
        for k in 0..self.nz {
            for j in 0..self.ny {
                let start = j * self.nx + k * self.nx * self.ny;
                self.x.inverse(&mut grid[start..start + self.nx]);
                for i in 0..self.nx {
                    values[start + i] = grid[start + i].re * self.synthesis_scale;
                }
            }
        }
        Field3D::from_values(self.nx, self.ny, self.nz, values)
            .expect("shape is non-empty by construction")
    }

    /// Fraction of the coefficient energy outside the retained band.
    pub fn tail_fraction(&self, coefs: &[Complex]) -> f64 {
        let mut total = 0.0;
        let mut outside = 0.0;
        for k in 0..self.nz {
            let rs = Self::signed(k, self.nz);
            for j in 0..self.ny {
                let qs = Self::signed(j, self.ny);
                for i in 0..self.nx {
                    let ps = Self::signed(i, self.nx);
                    let energy = coefs[i + self.nx * (j + self.ny * k)].norm_sqr();
                    total += energy;
                    if self.mode_index(ps, qs, rs).is_none() {
                        outside += energy;
                    }
                }
            }
        }
        if total == 0.0 { 0.0 } else { outside / total }
    }
}

impl Truncation3D for FourierBasis3D {
    fn nx(&self) -> usize {
        self.nx
    }

    fn ny(&self) -> usize {
        self.ny
    }

    fn nz(&self) -> usize {
        self.nz
    }

    fn k_band(&self) -> usize {
        self.k_band
    }

    fn tail_fraction_of(&self, field: &Field3D) -> f64 {
        let coefs = self.analysis(field);
        self.tail_fraction(&coefs)
    }
}
