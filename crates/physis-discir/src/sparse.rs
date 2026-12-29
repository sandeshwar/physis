//! Compressed sparse row (CSR) sparse linear algebra.
//!
//! This module provides a small, dependency-free CSR matrix type with
//! matrix-vector products, Jacobi and SSOR preconditioners, a
//! preconditioned conjugate gradient (PCG) solver, and conditioning
//! diagnostics (Gershgorin discs, diagonal dominance, symmetry, and the
//! Frobenius norm). It is the sparse counterpart of the dense
//! prototyping code elsewhere in this crate: every operation here is
//! checked against the dense definition in the tests.
//!
//! # Storage invariants
//!
//! A valid [`CsrMatrix`] satisfies:
//!
//! - `row_ptr` has length `nrows + 1`, starts at 0, is non-decreasing,
//!   and ends at `data.len()` (which equals `cols.len()`).
//! - Row `i` stores entries `cols[row_ptr[i]..row_ptr[i + 1]]` with
//!   values `data[row_ptr[i]..row_ptr[i + 1]]`.
//! - Every column index is smaller than `ncols`.
//!
//! Column indices within a row are expected to be unique, as produced
//! by [`CsrMatrix::from_dense`] and [`poisson2d`]. The dense-based
//! helpers sum duplicate entries in the same row and column if a
//! caller constructs them by hand.

use std::error::Error;
use std::fmt;

/// A matrix in compressed sparse row (CSR) format.
///
/// See the module documentation for the storage invariants.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointers, of length `nrows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column index of each stored entry.
    pub cols: Vec<usize>,
    /// Value of each stored entry, parallel to `cols`.
    pub data: Vec<f64>,
}

/// Errors returned by the sparse linear algebra operations.
#[derive(Clone, Debug, PartialEq)]
pub enum SparseError {
    /// Matrix and vector dimensions do not agree, or CSR storage is
    /// structurally inconsistent.
    DimensionMismatch(String),
    /// A required diagonal entry is zero; the payload is its index.
    ZeroDiagonal(usize),
    /// PCG stopped without reaching the requested tolerance.
    NonConverged {
        /// Iterations performed when the solver gave up.
        iterations: usize,
        /// Relative residual `||r|| / ||b||` at that point.
        rel_residual: f64,
    },
}

impl fmt::Display for SparseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(message) => {
                write!(f, "dimension mismatch: {message}")
            }
            Self::ZeroDiagonal(index) => {
                write!(f, "zero diagonal entry at index {index}")
            }
            Self::NonConverged {
                iterations,
                rel_residual,
            } => write!(
                f,
                "PCG did not converge after {iterations} iterations (relative residual {rel_residual})"
            ),
        }
    }
}

impl Error for SparseError {}

impl CsrMatrix {
    /// Builds a CSR matrix, validating the storage invariants.
    ///
    /// Returns [`SparseError::DimensionMismatch`] if `row_ptr` does
    /// not have length `nrows + 1`, does not start at zero, is not
    /// non-decreasing, does not end at the number of stored entries,
    /// if `cols` and `data` differ in length, or if any column index
    /// is at least `ncols`.
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: Vec<usize>,
        cols: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, SparseError> {
        let mismatch = |message: String| SparseError::DimensionMismatch(message);
        if row_ptr.len() != nrows + 1 {
            return Err(mismatch(format!(
                "row_ptr has length {} but nrows + 1 is {}",
                row_ptr.len(),
                nrows + 1
            )));
        }
        if row_ptr.first() != Some(&0) {
            return Err(mismatch("row_ptr must start at 0".to_string()));
        }
        if cols.len() != data.len() {
            return Err(mismatch(format!(
                "cols has length {} but data has length {}",
                cols.len(),
                data.len()
            )));
        }
        if row_ptr.last() != Some(&data.len()) {
            return Err(mismatch(format!(
                "row_ptr ends at {:?} but {} entries are stored",
                row_ptr.last(),
                data.len()
            )));
        }
        if row_ptr.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(mismatch("row_ptr must be non-decreasing".to_string()));
        }
        if cols.iter().any(|&col| col >= ncols) {
            return Err(mismatch(format!(
                "column index out of bounds for {ncols} columns"
            )));
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            cols,
            data,
        })
    }

    /// Builds a CSR matrix from dense rows, skipping exact zeros.
    ///
    /// The column count is the length of the longest row; shorter
    /// rows are treated as zero-padded on the right. An empty input
    /// gives a 0 by 0 matrix. Entries that are exactly zero
    /// (including negative zero) are not stored, so the result is
    /// the canonical sparse form of the dense input.
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        let nrows = dense.len();
        let ncols = dense.iter().map(Vec::len).max().unwrap_or(0);
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0);
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for row in dense {
            for (col, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    cols.push(col);
                    data.push(value);
                }
            }
            row_ptr.push(cols.len());
        }
        Self {
            nrows,
            ncols,
            row_ptr,
            cols,
            data,
        }
    }

    /// Expands the matrix to dense row-major form.
    ///
    /// Duplicate stored entries in the same row and column are
    /// summed, matching the mathematical matrix the CSR form
    /// describes.
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut dense = vec![vec![0.0; self.ncols]; self.nrows];
        let stored = self.cols.len().min(self.data.len());
        for (row, pair) in self.row_ptr.windows(2).enumerate() {
            if row >= self.nrows {
                break;
            }
            let start = pair[0].min(stored);
            let end = pair[1].min(stored).max(start);
            if let (Some(cols), Some(data)) = (self.cols.get(start..end), self.data.get(start..end))
            {
                for (&col, &value) in cols.iter().zip(data) {
                    if col < self.ncols {
                        dense[row][col] += value;
                    }
                }
            }
        }
        dense
    }

    /// The `n` by `n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let row_ptr: Vec<usize> = (0..=n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let data = vec![1.0; n];
        Self {
            nrows: n,
            ncols: n,
            row_ptr,
            cols,
            data,
        }
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// The diagonal entries, one per row.
    ///
    /// A missing diagonal entry reads as zero. Duplicate diagonal
    /// entries in a row are summed.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut diagonal = vec![0.0; self.nrows];
        let stored = self.cols.len().min(self.data.len());
        for (row, pair) in self.row_ptr.windows(2).enumerate() {
            if row >= self.nrows {
                break;
            }
            let start = pair[0].min(stored);
            let end = pair[1].min(stored).max(start);
            if let (Some(cols), Some(data)) = (self.cols.get(start..end), self.data.get(start..end))
            {
                for (&col, &value) in cols.iter().zip(data) {
                    if col == row {
                        diagonal[row] += value;
                    }
                }
            }
        }
        diagonal
    }

    /// Computes `self * x`, returning an error on a length mismatch.
    ///
    /// `x` must have length `ncols`; the result has length `nrows`.
    pub fn try_matvec(&self, x: &[f64]) -> Result<Vec<f64>, SparseError> {
        if x.len() != self.ncols {
            return Err(SparseError::DimensionMismatch(format!(
                "matvec expects a vector of length {} for {} columns, got {}",
                self.ncols,
                self.ncols,
                x.len()
            )));
        }
        let mut result = vec![0.0; self.nrows];
        let stored = self.cols.len().min(self.data.len());
        for (row, pair) in self.row_ptr.windows(2).enumerate() {
            if row >= self.nrows {
                break;
            }
            let start = pair[0].min(stored);
            let end = pair[1].min(stored).max(start);
            if let (Some(cols), Some(data)) = (self.cols.get(start..end), self.data.get(start..end))
            {
                let mut sum = 0.0;
                for (&col, &value) in cols.iter().zip(data) {
                    if let Some(&component) = x.get(col) {
                        sum += value * component;
                    }
                }
                result[row] = sum;
            }
        }
        Ok(result)
    }

    /// Computes `self * x`.
    ///
    /// # Panics
    ///
    /// Panics if `x` does not have length `ncols`. Use
    /// [`CsrMatrix::try_matvec`] for the checked version.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        self.try_matvec(x).expect("matvec dimension mismatch")
    }

    /// Inverse diagonal entries for Jacobi preconditioning.
    ///
    /// Returns [`SparseError::ZeroDiagonal`] at the first zero
    /// diagonal entry, and [`SparseError::DimensionMismatch`] if
    /// the matrix is not square.
    pub fn jacobi_preconditioner(&self) -> Result<Vec<f64>, SparseError> {
        if self.nrows != self.ncols {
            return Err(SparseError::DimensionMismatch(format!(
                "Jacobi preconditioner needs a square matrix, got {} by {}",
                self.nrows, self.ncols
            )));
        }
        let mut diag_inv = Vec::with_capacity(self.nrows);
        for (index, &entry) in self.diagonal().iter().enumerate() {
            if entry == 0.0 {
                return Err(SparseError::ZeroDiagonal(index));
            }
            diag_inv.push(1.0 / entry);
        }
        Ok(diag_inv)
    }

    /// Gershgorin eigenvalue enclosure `(low, high)`.
    ///
    /// Every eigenvalue of a square matrix lies in the union of the
    /// row discs centred on the diagonal entries with radii equal
    /// to the sums of the absolute off-diagonal entries in the row.
    /// This returns the smallest and largest ends over all discs,
    /// which therefore enclose all eigenvalues (real parts, for a
    /// nonsymmetric matrix) in the interval `[low, high]`. For an
    /// empty matrix the result is `(0.0, 0.0)`.
    pub fn gershgorin_bounds(&self) -> (f64, f64) {
        if self.nrows == 0 {
            return (0.0, 0.0);
        }
        let diagonal = self.diagonal();
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let stored = self.cols.len().min(self.data.len());
        for (row, pair) in self.row_ptr.windows(2).enumerate() {
            if row >= self.nrows {
                break;
            }
            let start = pair[0].min(stored);
            let end = pair[1].min(stored).max(start);
            let radius = self
                .cols
                .get(start..end)
                .into_iter()
                .flatten()
                .zip(self.data.get(start..end).into_iter().flatten())
                .filter(|&(&col, _)| col != row)
                .map(|(_, &value)| value.abs())
                .sum::<f64>();
            let centre = diagonal[row];
            low = low.min(centre - radius);
            high = high.max(centre + radius);
        }
        (low, high)
    }

    /// Whether the matrix is diagonally dominant row by row.
    ///
    /// Dominance here means `|a_ii| >= sum_{j != i} |a_ij|` in
    /// every row, with strict inequality in at least one row.
    /// Weakly dominant matrices with no strict row (such as a
    /// pure Neumann Laplacian) therefore return false, which is
    /// the case in which diagonal dominance alone guarantees
    /// nonsingularity.
    pub fn is_diagonally_dominant(&self) -> bool {
        let diagonal = self.diagonal();
        let mut any_strict = false;
        let stored = self.cols.len().min(self.data.len());
        for (row, pair) in self.row_ptr.windows(2).enumerate() {
            if row >= self.nrows {
                break;
            }
            let start = pair[0].min(stored);
            let end = pair[1].min(stored).max(start);
            let off_sum = self
                .cols
                .get(start..end)
                .into_iter()
                .flatten()
                .zip(self.data.get(start..end).into_iter().flatten())
                .filter(|&(&col, _)| col != row)
                .map(|(_, &value)| value.abs())
                .sum::<f64>();
            let magnitude = diagonal[row].abs();
            if magnitude < off_sum {
                return false;
            }
            if magnitude > off_sum {
                any_strict = true;
            }
        }
        any_strict
    }

    /// Whether the matrix is square and symmetric within `tol`.
    ///
    /// Non-square matrices return false. Comparison is entrywise
    /// on the dense expansion: `|a_ij - a_ji| <= tol` for all pairs.
    pub fn is_symmetric(&self, tol: f64) -> bool {
        if self.nrows != self.ncols {
            return false;
        }
        let dense = self.to_dense();
        dense.iter().enumerate().all(|(i, row)| {
            row.iter()
                .enumerate()
                .all(|(j, &value)| (value - dense[j][i]).abs() <= tol)
        })
    }

    /// Frobenius norm: the square root of the sum of squares of
    /// the stored entries.
    pub fn frobenius_norm(&self) -> f64 {
        self.data
            .iter()
            .map(|&value| value * value)
            .sum::<f64>()
            .sqrt()
    }
}

/// Jacobi (diagonal) preconditioner: multiplication by the inverse
/// of the diagonal of a matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct JacobiPreconditioner {
    /// Inverse diagonal entries, one per row.
    pub diag_inv: Vec<f64>,
}

impl JacobiPreconditioner {
    /// Builds the Jacobi preconditioner of a square matrix.
    ///
    /// Returns [`SparseError::ZeroDiagonal`] if a diagonal entry
    /// is zero. See [`CsrMatrix::jacobi_preconditioner`].
    pub fn new(matrix: &CsrMatrix) -> Result<Self, SparseError> {
        Ok(Self {
            diag_inv: matrix.jacobi_preconditioner()?,
        })
    }

    /// Builds a preconditioner from existing inverse diagonal
    /// entries, without validation against a matrix.
    pub fn from_diag_inv(diag_inv: Vec<f64>) -> Self {
        Self { diag_inv }
    }

    /// Applies the preconditioner: `diag_inv[i] * r[i]` per entry.
    ///
    /// # Panics
    ///
    /// Panics if `r` does not have the same length as `diag_inv`.
    pub fn apply(&self, r: &[f64]) -> Vec<f64> {
        apply_jacobi(&self.diag_inv, r)
    }
}

/// Applies a diagonal preconditioner given by inverse diagonal
/// entries: `result[i] = diag_inv[i] * r[i]`.
///
/// # Panics
///
/// Panics if `diag_inv` and `r` differ in length.
pub fn apply_jacobi(diag_inv: &[f64], r: &[f64]) -> Vec<f64> {
    assert_eq!(
        diag_inv.len(),
        r.len(),
        "Jacobi preconditioner length mismatch"
    );
    diag_inv
        .iter()
        .zip(r)
        .map(|(&d, &value)| d * value)
        .collect()
}

/// Applies one symmetric successive over-relaxation (SSOR) sweep
/// with relaxation parameter `omega` to a residual vector.
///
/// Writing `A = D + L + U` with strictly lower `L` and strictly
/// upper `U`, the sweep solves with the SSOR splitting
/// `(D + omega L) D^-1 (D + omega U)`: a forward sweep
/// `w_i = (r_i - omega * sum_{j<i} a_ij w_j) / a_ii` followed by a
/// backward sweep `z_i = w_i - (omega / a_ii) * sum_{j>i} a_ij z_j`.
/// The usual scalar factor `1 / (omega (2 - omega))` in front of
/// the splitting matrix is omitted: PCG iterates are invariant
/// under a positive scalar rescaling of the preconditioner, so
/// the omission changes nothing for [`pcg`]. With `omega = 1` the
/// sweep is symmetric Gauss-Seidel; with `omega = 0` it reduces
/// to Jacobi preconditioning.
///
/// # Complexity limitation
///
/// This is a reference helper for test-scale systems: it
/// materializes the dense matrix with [`CsrMatrix::to_dense`] on
/// every call, so each application costs O(n^2) time and memory
/// in the matrix dimension regardless of the number of stored
/// nonzeros. Large systems should sweep the CSR rows directly.
///
/// Returns [`SparseError::ZeroDiagonal`] if a diagonal entry is
/// zero, and [`SparseError::DimensionMismatch`] if the matrix is
/// not square or `r` has the wrong length.
pub fn ssor_apply(mat: &CsrMatrix, omega: f64, r: &[f64]) -> Result<Vec<f64>, SparseError> {
    if mat.nrows != mat.ncols {
        return Err(SparseError::DimensionMismatch(format!(
            "SSOR needs a square matrix, got {} by {}",
            mat.nrows, mat.ncols
        )));
    }
    if r.len() != mat.nrows {
        return Err(SparseError::DimensionMismatch(format!(
            "SSOR apply expects a vector of length {}, got {}",
            mat.nrows,
            r.len()
        )));
    }
    let dense = mat.to_dense();
    let n = mat.nrows;
    let mut forward = vec![0.0; n];
    for i in 0..n {
        let diagonal_entry = dense[i][i];
        if diagonal_entry == 0.0 {
            return Err(SparseError::ZeroDiagonal(i));
        }
        let lower_sum: f64 = dense[i][..i]
            .iter()
            .zip(&forward[..i])
            .map(|(&a, &w)| a * w)
            .sum();
        forward[i] = (r[i] - omega * lower_sum) / diagonal_entry;
    }
    let mut result = vec![0.0; n];
    for i in (0..n).rev() {
        let diagonal_entry = dense[i][i];
        let upper_sum: f64 = dense[i][i + 1..]
            .iter()
            .zip(&result[i + 1..])
            .map(|(&a, &z)| a * z)
            .sum();
        result[i] = forward[i] - omega * upper_sum / diagonal_entry;
    }
    Ok(result)
}

/// Result of a successful PCG solve.
#[derive(Clone, Debug, PartialEq)]
pub struct PcgResult {
    /// The solution vector.
    pub x: Vec<f64>,
    /// Number of PCG iterations performed.
    pub iterations: usize,
    /// Final relative residual `||r|| / ||b||` (true residual,
    /// not the preconditioned residual norm).
    pub rel_residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Solves `mat * x = rhs` by preconditioned conjugate gradients.
///
/// `apply_precond` maps a residual vector to its preconditioned
/// form; pass `|r| r.to_vec()` for no preconditioning, a
/// [`JacobiPreconditioner`] closure, or a closure calling
/// [`ssor_apply`]. Iteration starts at `x = 0` and stops when
/// the true relative residual `||rhs - mat * x|| / ||rhs||` is at
/// most `tol`, or after `max_iter` iterations. A zero right-hand
/// side returns the zero vector with zero iterations.
///
/// Returns [`SparseError::NonConverged`] when `max_iter` is
/// exhausted first, and also on breakdown (a non-positive
/// curvature or preconditioned inner product), which signals
/// that the matrix or preconditioner is not positive definite.
/// Returns [`SparseError::DimensionMismatch`] if the matrix is
/// not square, if `rhs` has the wrong length, or if the
/// preconditioner returns a vector of the wrong length.
pub fn pcg<F: Fn(&[f64]) -> Vec<f64>>(
    mat: &CsrMatrix,
    rhs: &[f64],
    apply_precond: F,
    tol: f64,
    max_iter: usize,
) -> Result<PcgResult, SparseError> {
    if mat.nrows != mat.ncols {
        return Err(SparseError::DimensionMismatch(format!(
            "PCG needs a square matrix, got {} by {}",
            mat.nrows, mat.ncols
        )));
    }
    if rhs.len() != mat.nrows {
        return Err(SparseError::DimensionMismatch(format!(
            "PCG expects a right-hand side of length {}, got {}",
            mat.nrows,
            rhs.len()
        )));
    }
    let size = mat.nrows;
    let rhs_norm = norm(rhs);
    if rhs_norm == 0.0 {
        return Ok(PcgResult {
            x: vec![0.0; size],
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let check_precond = |z: &[f64]| -> Result<(), SparseError> {
        if z.len() != size {
            Err(SparseError::DimensionMismatch(format!(
                "preconditioner returned a vector of length {}, expected {size}",
                z.len()
            )))
        } else {
            Ok(())
        }
    };
    let mut x = vec![0.0; size];
    let mut r = rhs.to_vec();
    let mut rel_residual = 1.0;
    let mut z = apply_precond(&r);
    check_precond(&z)?;
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    if rz <= 0.0 || rz.is_nan() {
        return Err(SparseError::NonConverged {
            iterations: 0,
            rel_residual,
        });
    }
    for iteration in 1..=max_iter {
        let ap = mat.try_matvec(&p)?;
        let pap = dot(&p, &ap);
        if pap <= 0.0 || pap.is_nan() {
            return Err(SparseError::NonConverged {
                iterations: iteration,
                rel_residual,
            });
        }
        let alpha = rz / pap;
        for (xi, &pi) in x.iter_mut().zip(&p) {
            *xi += alpha * pi;
        }
        for (ri, &api) in r.iter_mut().zip(&ap) {
            *ri -= alpha * api;
        }
        rel_residual = norm(&r) / rhs_norm;
        if rel_residual <= tol {
            return Ok(PcgResult {
                x,
                iterations: iteration,
                rel_residual,
            });
        }
        z = apply_precond(&r);
        check_precond(&z)?;
        let rz_new = dot(&r, &z);
        if rz_new <= 0.0 || rz_new.is_nan() {
            return Err(SparseError::NonConverged {
                iterations: iteration,
                rel_residual,
            });
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }
    Err(SparseError::NonConverged {
        iterations: max_iter,
        rel_residual,
    })
}

/// Two-dimensional Dirichlet Laplacian on an `n` by `n` interior
/// grid with unit spacing and the standard 5-point stencil.
///
/// Unknowns are numbered row-major over the `n * n` interior
/// points. Each row has diagonal entry 4 and entry -1 for each
/// neighbour inside the grid; neighbours falling on the Dirichlet
/// boundary contribute no entry (the boundary value is zero) but
/// the diagonal stays 4, so corner rows are strictly diagonally
/// dominant and interior rows are weakly dominant with equality.
/// `poisson2d(0)` is the empty matrix.
pub fn poisson2d(n: usize) -> CsrMatrix {
    if n == 0 {
        return CsrMatrix {
            nrows: 0,
            ncols: 0,
            row_ptr: vec![0],
            cols: Vec::new(),
            data: Vec::new(),
        };
    }
    let size = n * n;
    let mut row_ptr = Vec::with_capacity(size + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut data = Vec::new();
    for iy in 0..n {
        for ix in 0..n {
            let index = iy * n + ix;
            if iy > 0 {
                cols.push(index - n);
                data.push(-1.0);
            }
            if ix > 0 {
                cols.push(index - 1);
                data.push(-1.0);
            }
            cols.push(index);
            data.push(4.0);
            if ix + 1 < n {
                cols.push(index + 1);
                data.push(-1.0);
            }
            if iy + 1 < n {
                cols.push(index + n);
                data.push(-1.0);
            }
            row_ptr.push(cols.len());
        }
    }
    CsrMatrix {
        nrows: size,
        ncols: size,
        row_ptr,
        cols,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CsrMatrix, JacobiPreconditioner, SparseError, apply_jacobi, poisson2d, ssor_apply,
    };

    /// Deterministic 64-bit linear congruential generator.
    ///
    /// Produces values in `[-1, 1)` from a fixed seed so that
    /// every test run exercises exactly the same matrices.
    struct Lcg(u64);

    impl Lcg {
        fn next_in_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }

        fn next_signed(&mut self) -> f64 {
            2.0 * self.next_in_unit() - 1.0
        }

        fn vec(&mut self, len: usize) -> Vec<f64> {
            (0..len).map(|_| self.next_signed()).collect()
        }

        fn matrix(&mut self, rows: usize, cols: usize) -> Vec<Vec<f64>> {
            (0..rows).map(|_| self.vec(cols)).collect()
        }
    }

    fn dense_matvec(dense: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        dense
            .iter()
            .map(|row| row.iter().zip(x).map(|(&a, &b)| a * b).sum())
            .collect()
    }

    fn assert_close(actual: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len(), "vector length mismatch");
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= tol,
                "values {a} and {e} differ by more than {tol}"
            );
        }
    }

    fn sin_mode(n: usize) -> Vec<f64> {
        let denom = (n + 1) as f64;
        (0..n * n)
            .map(|index| {
                let iy = index / n;
                let ix = index % n;
                (std::f64::consts::PI * (ix + 1) as f64 / denom).sin()
                    * (std::f64::consts::PI * (iy + 1) as f64 / denom).sin()
            })
            .collect()
    }

    #[test]
    fn matvec_matches_dense_on_random_rectangular_matrix() {
        let mut rng = Lcg(0x2545_F491_4F6C_DD1D);
        let dense = rng.matrix(4, 5);
        let x = rng.vec(5);
        let matrix = CsrMatrix::from_dense(&dense);
        let expected = dense_matvec(&dense, &x);
        assert_close(&matrix.try_matvec(&x).unwrap(), &expected, 1e-12);
        assert_close(&matrix.matvec(&x), &expected, 1e-12);
    }

    #[test]
    fn from_dense_to_dense_roundtrip_skips_exact_zeros() {
        let dense = vec![
            vec![1.0, 0.0, -2.0],
            vec![0.0, 0.0, 0.0],
            vec![3.5, 0.0, 4.0],
        ];
        let matrix = CsrMatrix::from_dense(&dense);
        assert_eq!(matrix.nrows, 3);
        assert_eq!(matrix.ncols, 3);
        assert_eq!(matrix.nnz(), 4);
        assert_eq!(matrix.row_ptr, vec![0, 2, 2, 4]);
        assert_eq!(matrix.cols, vec![0, 2, 0, 2]);
        assert_eq!(matrix.data, vec![1.0, -2.0, 3.5, 4.0]);
        assert_eq!(matrix.to_dense(), dense);
    }

    #[test]
    fn identity_matvec_is_identity() {
        let mut rng = Lcg(42);
        let x = rng.vec(6);
        let matrix = CsrMatrix::identity(6);
        assert_eq!(matrix.try_matvec(&x).unwrap(), x);
        assert_eq!(matrix.diagonal(), vec![1.0; 6]);
    }

    #[test]
    fn try_matvec_reports_dimension_mismatch() {
        let matrix = CsrMatrix::identity(3);
        let err = matrix.try_matvec(&[1.0, 2.0]).unwrap_err();
        assert!(
            matches!(err, SparseError::DimensionMismatch(_)),
            "unexpected error {err:?}"
        );
        let display = format!("{err}");
        assert!(
            display.contains("dimension mismatch"),
            "unexpected message {display}"
        );
    }

    #[test]
    fn new_rejects_inconsistent_storage() {
        let bad_ptr = CsrMatrix::new(2, 2, vec![0, 1], vec![0], vec![1.0]);
        assert!(matches!(
            bad_ptr.unwrap_err(),
            SparseError::DimensionMismatch(_)
        ));
        let bad_col = CsrMatrix::new(1, 2, vec![0, 1], vec![2], vec![1.0]);
        assert!(matches!(
            bad_col.unwrap_err(),
            SparseError::DimensionMismatch(_)
        ));
        let good = CsrMatrix::new(1, 2, vec![0, 1], vec![1], vec![5.0]).unwrap();
        assert_eq!(good.to_dense(), vec![vec![0.0, 5.0]]);
    }

    #[test]
    fn poisson2d_structure() {
        let matrix = poisson2d(3);
        assert_eq!(matrix.nrows, 9);
        assert_eq!(matrix.ncols, 9);
        assert_eq!(matrix.diagonal(), vec![4.0; 9]);
        // Corners store 3 entries, edge centres 4, the centre 5.
        assert_eq!(matrix.nnz(), 4 * 3 + 4 * 4 + 5);
        assert!(matrix.is_symmetric(0.0));
        let dense = matrix.to_dense();
        assert_eq!(
            dense[0],
            vec![4.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            dense[4],
            vec![0.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 0.0]
        );
    }

    #[test]
    fn gershgorin_bounds_contain_known_eigenvalues() {
        // Eigenvalues of [[2, 1], [1, 2]] are 1 and 3. Each Gershgorin
        // disc is [1, 3], so the enclosure is exactly [1, 3], which
        // contains both eigenvalues (and sits inside [0, 4]).
        let matrix = CsrMatrix::from_dense(&[vec![2.0, 1.0], vec![1.0, 2.0]]);
        let (low, high) = matrix.gershgorin_bounds();
        assert_eq!((low, high), (1.0, 3.0));
        assert!(
            low <= 1.0 && 3.0 <= high,
            "eigenvalues escape [{low}, {high}]"
        );
        assert!(
            low >= 0.0 && high <= 4.0,
            "bounds [{low}, {high}] escape [0, 4]"
        );
    }

    #[test]
    fn diagonal_dominance_cases() {
        // poisson2d(4): boundary rows are strict (3 or 2 neighbours
        // against a diagonal of 4) and interior rows tie (4 against
        // 4), so dominance holds in the documented weak sense.
        assert!(poisson2d(4).is_diagonally_dominant());
        let bad = CsrMatrix::from_dense(&[vec![1.0, 5.0], vec![5.0, 1.0]]);
        assert!(!bad.is_diagonally_dominant());
        // Weak dominance everywhere with no strict row is false here.
        let weak = CsrMatrix::from_dense(&[vec![1.0, 1.0], vec![1.0, 1.0]]);
        assert!(!weak.is_diagonally_dominant());
    }

    #[test]
    fn symmetry_and_frobenius_norm() {
        let matrix = CsrMatrix::from_dense(&[vec![1.0, 2.0], vec![2.0, 1.0]]);
        assert!(matrix.is_symmetric(1e-12));
        let nonsym = CsrMatrix::from_dense(&[vec![1.0, 2.0], vec![0.0, 1.0]]);
        assert!(!nonsym.is_symmetric(1e-12));
        let rect = CsrMatrix::from_dense(&[vec![1.0, 2.0, 3.0]]);
        assert!(!rect.is_symmetric(1e-12));
        let expected = (1.0f64 + 4.0 + 4.0 + 1.0).sqrt();
        assert!((matrix.frobenius_norm() - expected).abs() <= 1e-12);
    }

    #[test]
    fn jacobi_preconditioner_and_apply() {
        let matrix = CsrMatrix::from_dense(&[vec![2.0, 1.0], vec![1.0, 4.0]]);
        let diag_inv = matrix.jacobi_preconditioner().unwrap();
        assert_eq!(diag_inv, vec![0.5, 0.25]);
        assert_eq!(apply_jacobi(&diag_inv, &[2.0, 8.0]), vec![1.0, 2.0]);
        let structured = JacobiPreconditioner::new(&matrix).unwrap();
        assert_eq!(structured.diag_inv, diag_inv);
        assert_eq!(structured.apply(&[2.0, 8.0]), vec![1.0, 2.0]);
    }

    #[test]
    fn jacobi_reports_zero_diagonal() {
        let matrix = CsrMatrix::from_dense(&[vec![0.0, 1.0], vec![1.0, 1.0]]);
        assert_eq!(
            matrix.jacobi_preconditioner().unwrap_err(),
            SparseError::ZeroDiagonal(0)
        );
        assert_eq!(
            JacobiPreconditioner::new(&matrix).unwrap_err(),
            SparseError::ZeroDiagonal(0)
        );
    }

    #[test]
    fn ssor_with_zero_omega_reduces_to_jacobi() {
        let matrix = poisson2d(4);
        let r: Vec<f64> = (0..16).map(|i| (i + 1) as f64).collect();
        let pre = JacobiPreconditioner::new(&matrix).unwrap();
        let via_ssor = ssor_apply(&matrix, 0.0, &r).unwrap();
        assert_close(&via_ssor, &pre.apply(&r), 1e-12);
    }

    #[test]
    fn ssor_reports_zero_diagonal_and_mismatch() {
        let matrix = CsrMatrix::from_dense(&[vec![0.0, 1.0], vec![1.0, 1.0]]);
        assert_eq!(
            ssor_apply(&matrix, 1.0, &[1.0, 1.0]).unwrap_err(),
            SparseError::ZeroDiagonal(0)
        );
        let rect = CsrMatrix::from_dense(&[vec![1.0, 2.0]]);
        assert!(matches!(
            ssor_apply(&rect, 1.0, &[1.0]).unwrap_err(),
            SparseError::DimensionMismatch(_)
        ));
    }

    #[test]
    fn pcg_with_jacobi_recovers_poisson_solution() {
        use super::pcg;
        let n = 12;
        let matrix = poisson2d(n);
        let exact = sin_mode(n);
        let rhs = matrix.try_matvec(&exact).unwrap();
        let pre = JacobiPreconditioner::new(&matrix).unwrap();
        let result = pcg(&matrix, &rhs, |r| pre.apply(r), 1e-12, 1000).unwrap();
        let max_err = result
            .x
            .iter()
            .zip(&exact)
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-9,
            "max error {max_err} with {} iterations",
            result.iterations
        );
        assert!(
            result.rel_residual <= 1e-12,
            "relative residual {}",
            result.rel_residual
        );
        println!("poisson2d(12) PCG+Jacobi iterations: {}", result.iterations);
    }

    #[test]
    fn pcg_iteration_counts_ssor_beats_jacobi_and_identity() {
        use super::pcg;
        let n = 16;
        let matrix = poisson2d(n);
        // A pseudo-random right-hand side excites the full spectrum,
        // unlike a single eigenmode, which CG would settle in one step.
        let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);
        let rhs = rng.vec(n * n);
        let tol = 1e-10;
        let max_iter = 1000;
        let identity_run = pcg(&matrix, &rhs, |r: &[f64]| r.to_vec(), tol, max_iter).unwrap();
        let jacobi_pre = JacobiPreconditioner::new(&matrix).unwrap();
        let jacobi_run = pcg(
            &matrix,
            &rhs,
            |r: &[f64]| jacobi_pre.apply(r),
            tol,
            max_iter,
        )
        .unwrap();
        let ssor_run = pcg(
            &matrix,
            &rhs,
            |r: &[f64]| ssor_apply(&matrix, 1.3, r).expect("SSOR apply failed"),
            tol,
            max_iter,
        )
        .unwrap();
        println!(
            "poisson2d(16) PCG iterations at tol {tol}: SSOR {} < Jacobi {} and identity {}",
            ssor_run.iterations, jacobi_run.iterations, identity_run.iterations
        );
        // The 2D Poisson diagonal is the constant 4, so the Jacobi
        // preconditioner there is the scalar matrix (1/4) I. PCG
        // iterates are invariant under positive scalar rescaling of
        // the preconditioner (and 1/4 is a power of two, so the
        // rescaling is exact in floating point): on this matrix
        // Jacobi and identity therefore take the same count, and a
        // strict Jacobi < identity assertion would be false.
        // SSOR, which mixes neighbouring unknowns, must still win.
        assert!(
            ssor_run.iterations < jacobi_run.iterations,
            "SSOR {} not below Jacobi {}",
            ssor_run.iterations,
            jacobi_run.iterations
        );
        assert_eq!(
            jacobi_run.iterations, identity_run.iterations,
            "Jacobi {} vs identity {} on a constant-diagonal matrix",
            jacobi_run.iterations, identity_run.iterations
        );
        assert!(
            ssor_run.rel_residual <= tol
                && jacobi_run.rel_residual <= tol
                && identity_run.rel_residual <= tol
        );
    }

    #[test]
    fn pcg_reports_nonconvergence() {
        use super::pcg;
        let matrix = poisson2d(16);
        let rhs = vec![1.0; 16 * 16];
        let err = pcg(&matrix, &rhs, |r: &[f64]| r.to_vec(), 1e-10, 1).unwrap_err();
        match err {
            SparseError::NonConverged {
                iterations,
                rel_residual,
            } => {
                assert_eq!(iterations, 1);
                assert!(rel_residual > 1e-10, "relative residual {rel_residual}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn pcg_zero_right_hand_side_is_zero_solution() {
        use super::pcg;
        let matrix = poisson2d(4);
        let result = pcg(&matrix, &[0.0; 16], |r: &[f64]| r.to_vec(), 1e-10, 10).unwrap();
        assert_eq!(result.x, vec![0.0; 16]);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.rel_residual, 0.0);
    }

    #[test]
    fn pcg_reports_dimension_mismatch() {
        use super::pcg;
        let matrix = poisson2d(3);
        let err = pcg(&matrix, &[1.0, 2.0], |r: &[f64]| r.to_vec(), 1e-10, 10).unwrap_err();
        assert!(
            matches!(err, SparseError::DimensionMismatch(_)),
            "unexpected error {err:?}"
        );
    }
}
