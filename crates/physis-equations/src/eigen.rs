//! Dense symmetric eigensolver by cyclic Jacobi rotations.
//!
//! Matrices are dense row-major 'Vec<Vec<f64>>' values. Eigenvectors are
//! returned as columns: entry (i, j) is component i of eigenvector j, and
//! the eigenvalues are sorted in ascending order.

use std::f64;
use std::fmt;

/// Errors returned by the symmetric eigensolver and its helpers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EigenError {
    /// The input matrix is not square.
    NonSquare,
    /// The input matrix is not symmetric within the relative tolerance.
    NonSymmetric,
    /// Jacobi iteration did not converge within the sweep limit.
    NonConverged,
    /// Argument dimensions are inconsistent with one another.
    DimensionMismatch,
}

impl fmt::Display for EigenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::NonSquare => "matrix is not square",
            Self::NonSymmetric => "matrix is not symmetric",
            Self::NonConverged => "Jacobi iteration did not converge",
            Self::DimensionMismatch => "argument dimensions do not match",
        };
        f.write_str(message)
    }
}

impl std::error::Error for EigenError {}

/// Relative tolerance used when validating symmetry of the input.
const SYMMETRY_TOL: f64 = 1e-10;
/// Convergence factor for the off-diagonal Frobenius norm.
const OFF_DIAGONAL_TOL: f64 = 1e-13;
/// Maximum number of cyclic Jacobi sweeps.
const MAX_SWEEPS: usize = 100;

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix.
///
/// Uses cyclic Jacobi rotations until the off-diagonal Frobenius norm is
/// below 1e-13 times the norm of the matrix, with at most 100 sweeps. Returns
/// eigenvalues in ascending order together with an orthonormal eigenvector
/// matrix whose columns are the corresponding eigenvectors: entry (i, j)
/// of the second return value is component i of eigenvector j.
///
/// # Errors
///
/// * 'EigenError::NonSquare' if any row length differs from the row count.
/// * 'EigenError::NonSymmetric' if a[i][j] and a[j][i] differ by more than
///   1e-10 times the largest entry.
/// * 'EigenError::NonConverged' if the iteration does not converge, or if
///   any entry is non-finite.
pub fn symmetric_eigen(a: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), EigenError> {
    let n = a.len();
    if a.iter().any(|row| row.len() != n) {
        return Err(EigenError::NonSquare);
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if a.iter().flatten().any(|value| !value.is_finite()) {
        return Err(EigenError::NonConverged);
    }
    // All tolerances are relative to the matrix, so that scaling it scales the
    // eigenvalues and changes nothing else.
    let scale = a.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (i, row_i) in a.iter().enumerate() {
        for (j, &aij) in row_i.iter().enumerate().skip(i + 1) {
            let aji = a[j][i];
            if (aij - aji).abs() > SYMMETRY_TOL * scale {
                return Err(EigenError::NonSymmetric);
            }
        }
    }

    // Working copy, explicitly symmetrised so the rotations see a matrix
    // that is symmetric to machine precision.
    let mut work: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            work[i][j] = if i == j {
                a[i][j]
            } else {
                0.5 * (a[i][j] + a[j][i])
            };
        }
    }
    let mut vecs: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    for (i, row) in vecs.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    // Work on entries of order one: squaring very small ones would underflow.
    if scale > 0.0 {
        for value in work.iter_mut().flatten() {
            *value /= scale;
        }
    }
    let norm = work.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    let threshold = OFF_DIAGONAL_TOL * norm;

    let mut converged = false;
    for _sweep in 0..MAX_SWEEPS {
        if off_diagonal_norm(&work) <= threshold {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                jacobi_rotate(&mut work, &mut vecs, p, q);
            }
        }
    }
    if !converged && off_diagonal_norm(&work) > threshold {
        return Err(EigenError::NonConverged);
    }

    // Sort eigenvalues ascending, permuting eigenvector columns to match.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        work[i][i]
            .partial_cmp(&work[j][j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values: Vec<f64> = order.iter().map(|&j| scale * work[j][j]).collect();
    let mut sorted_vecs: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for i in 0..n {
            sorted_vecs[i][new_col] = vecs[i][old_col];
        }
    }
    Ok((values, sorted_vecs))
}

/// Applies one Jacobi rotation annihilating the (p, q) entry.
///
/// Uses the Numerical Recipes formulation, which is stable for both small
/// and large off-diagonal entries relative to the diagonal gap.
fn jacobi_rotate(work: &mut [Vec<f64>], vecs: &mut [Vec<f64>], p: usize, q: usize) {
    let apq = work[p][q];
    if apq == 0.0 {
        return;
    }
    let app = work[p][p];
    let aqq = work[q][q];
    let theta = (aqq - app) / (2.0 * apq);
    let t = if theta >= 0.0 {
        1.0 / (theta + (1.0 + theta * theta).sqrt())
    } else {
        -1.0 / (-theta + (1.0 + theta * theta).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;
    let tau = s / (1.0 + c);

    work[p][p] = app - t * apq;
    work[q][q] = aqq + t * apq;
    work[p][q] = 0.0;
    work[q][p] = 0.0;

    // Compute every updated entry before applying any of them.
    let updates: Vec<(usize, f64, f64)> = work
        .iter()
        .enumerate()
        .filter(|(r, _row)| *r != p && *r != q)
        .map(|(r, row)| {
            let arp = row[p];
            let arq = row[q];
            (r, arp - s * (arq + tau * arp), arq + s * (arp - tau * arq))
        })
        .collect();
    for (r, new_arp, new_arq) in updates {
        work[r][p] = new_arp;
        work[p][r] = new_arp;
        work[r][q] = new_arq;
        work[q][r] = new_arq;
    }
    for row in vecs.iter_mut() {
        let vrp = row[p];
        let vrq = row[q];
        row[p] = vrp - s * (vrq + tau * vrp);
        row[q] = vrq + s * (vrp - tau * vrq);
    }
}

/// Frobenius norm of the strict upper triangle, mirrored: the square root
/// of the sum of squares of every off-diagonal entry.
fn off_diagonal_norm(work: &[Vec<f64>]) -> f64 {
    let mut sum = 0.0;
    for (i, row) in work.iter().enumerate() {
        for &value in row.iter().skip(i + 1) {
            sum += 2.0 * value * value;
        }
    }
    sum.sqrt()
}

/// Analytic eigenvalues of the 1D Dirichlet Laplacian with unit spacing:
///
/// 2 - 2*cos(k*pi/(n+1)) for k = 1..=n, in ascending order.
///
/// This is the modal reference for the tridiagonal matrix with 2 on the
/// diagonal and -1 on the off-diagonals.
#[must_use]
pub fn laplacian1d_modes(n: usize) -> Vec<f64> {
    (1..=n)
        .map(|k| {
            let theta = f64::consts::PI * k as f64 / (n + 1) as f64;
            2.0 - 2.0 * theta.cos()
        })
        .collect()
}

/// Largest column residual max_j ||A v_j - lambda_j v_j||_inf over the
/// eigenpairs (values[j], column j of vecs).
///
/// Returns f64::INFINITY if the dimensions of a, values and vecs are
/// inconsistent (a must be square, values must have length n, and vecs
/// must be n by n).
#[must_use]
pub fn residual(a: &[Vec<f64>], vals: &[f64], vecs: &[Vec<f64>]) -> f64 {
    let n = a.len();
    if vals.len() != n
        || vecs.len() != n
        || a.iter().any(|row| row.len() != n)
        || vecs.iter().any(|row| row.len() != n)
    {
        return f64::INFINITY;
    }
    let mut worst = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let av: f64 = (0..n).map(|k| a[i][k] * vecs[k][j]).sum();
            let entry = (av - vals[j] * vecs[i][j]).abs();
            if entry > worst {
                worst = entry;
            }
        }
    }
    worst
}

/// Reconstructs V * diag(vals) * V^T from eigenvalues and column
/// eigenvectors. Returns an empty matrix if vecs is not square or vals
/// does not have one entry per column.
#[must_use]
pub fn reconstruct(vals: &[f64], vecs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = vecs.len();
    if vals.len() != n || vecs.iter().any(|row| row.len() != n) {
        return Vec::new();
    }
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += vecs[i][k] * vals[k] * vecs[j][k];
            }
            out[i][j] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{EigenError, laplacian1d_modes, reconstruct, residual, symmetric_eigen};

    fn close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() < tol,
            "expected {actual} close to {expected} within {tol}"
        );
    }

    #[test]
    fn two_by_two_known_eigenvalues() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let (vals, vecs) = symmetric_eigen(&a).unwrap();
        close(vals[0], 1.0, 1e-12);
        close(vals[1], 3.0, 1e-12);
        assert!(residual(&a, &vals, &vecs) < 1e-12);
    }

    #[test]
    fn scaling_the_matrix_scales_the_eigenvalues() {
        let base = [[2.0, 1.0, 0.5], [1.0, 2.0, -0.3], [0.5, -0.3, 1.0]];
        let solve = |factor: f64| {
            let a: Vec<Vec<f64>> = base
                .iter()
                .map(|row| row.iter().map(|v| v * factor).collect())
                .collect();
            symmetric_eigen(&a).unwrap()
        };
        let (values, vectors) = solve(1.0);
        for factor in [1e-200, 1e-14, 1e-6, 1e9, 1e200] {
            let (scaled, turned) = solve(factor);
            for j in 0..3 {
                close(scaled[j] / factor, values[j], 1e-12);
                let cosine: f64 = (0..3).map(|i| vectors[i][j] * turned[i][j]).sum();
                close(cosine.abs(), 1.0, 1e-12);
            }
        }
        let skew = [[0.0, 1e-14], [2e-14, 0.0]].map(|row| row.to_vec());
        assert_eq!(symmetric_eigen(&skew), Err(EigenError::NonSymmetric));
        let zero = vec![vec![0.0; 2]; 2];
        assert_eq!(symmetric_eigen(&zero).unwrap().0, [0.0, 0.0]);
    }

    #[test]
    fn diagonal_matrix_values_are_sorted() {
        let a = vec![
            vec![3.0, 0.0, 0.0],
            vec![0.0, -1.0, 0.0],
            vec![0.0, 0.0, 2.0],
        ];
        let (vals, vecs) = symmetric_eigen(&a).unwrap();
        close(vals[0], -1.0, 1e-14);
        close(vals[1], 2.0, 1e-14);
        close(vals[2], 3.0, 1e-14);
        // Column 0 belongs to eigenvalue -1, i.e. it is +/- e_2.
        close(vecs[1][0].abs(), 1.0, 1e-14);
        close(vecs[0][0].abs(), 0.0, 1e-14);
        close(vecs[2][0].abs(), 0.0, 1e-14);
        assert!(residual(&a, &vals, &vecs) < 1e-13);
    }

    #[test]
    fn three_by_three_spd_reconstruction_and_orthonormality() {
        let a = vec![
            vec![4.0, 1.0, 2.0],
            vec![1.0, 5.0, 3.0],
            vec![2.0, 3.0, 6.0],
        ];
        let (vals, vecs) = symmetric_eigen(&a).unwrap();
        assert!(residual(&a, &vals, &vecs) < 1e-11);
        let rebuilt = reconstruct(&vals, &vecs);
        for i in 0..3 {
            for j in 0..3 {
                close(rebuilt[i][j], a[i][j], 1e-11);
            }
        }
        // V^T V = I.
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| vecs[k][i] * vecs[k][j]).sum();
                close(dot, if i == j { 1.0 } else { 0.0 }, 1e-12);
            }
        }
    }

    #[test]
    fn laplacian_modes_match_jacobi() {
        let n = 5;
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            a[i][i] = 2.0;
            if i > 0 {
                a[i][i - 1] = -1.0;
            }
            if i + 1 < n {
                a[i][i + 1] = -1.0;
            }
        }
        let (vals, _vecs) = symmetric_eigen(&a).unwrap();
        let modes = laplacian1d_modes(n);
        assert_eq!(modes.len(), n);
        for (actual, expected) in vals.iter().zip(modes.iter()) {
            close(*actual, *expected, 1e-12);
        }
        // First mode is the smallest: 2 - 2 cos(pi/6) = 2 - sqrt(3).
        close(modes[0], 2.0 - 3.0_f64.sqrt(), 1e-14);
    }

    #[test]
    fn non_symmetric_is_rejected() {
        let a = vec![vec![1.0, 2.0], vec![0.0, 1.0]];
        assert_eq!(symmetric_eigen(&a), Err(EigenError::NonSymmetric));
    }

    #[test]
    fn non_square_is_rejected() {
        let a = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        assert_eq!(symmetric_eigen(&a), Err(EigenError::NonSquare));
        let ragged = vec![vec![1.0, 0.0], vec![0.0]];
        assert_eq!(symmetric_eigen(&ragged), Err(EigenError::NonSquare));
    }

    #[test]
    fn empty_matrix_gives_empty_result() {
        let (vals, vecs) = symmetric_eigen(&[]).unwrap();
        assert!(vals.is_empty());
        assert!(vecs.is_empty());
        assert!(laplacian1d_modes(0).is_empty());
    }
}
