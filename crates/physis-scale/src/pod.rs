//! Proper orthogonal decomposition (POD) of a snapshot ensemble.
//!
//! Given snapshots `s_j` in R^n (the columns of a snapshot matrix `S`), POD
//! finds the orthonormal spatial modes that carry the ensemble energy. The
//! method of snapshots keeps the algebra in snapshot space: with the
//! covariance `C = (1/m) S^T S` (an `m x m` matrix, `m` the snapshot count),
//! the eigendecomposition `C v_i = lambda_i v_i` gives singular values
//! `sigma_i = sqrt(m lambda_i)` and modes `phi_i = S v_i / sigma_i`; the
//! formula already has unit norm, and each stored mode is renormalised and
//! sign-fixed so the result does not depend on an eigensolver sign choice.
//!
//! The eigendecomposition is reused from
//! `physis_equations::eigen::symmetric_eigen` (cyclic Jacobi); the equations
//! crate does not depend on this crate, so there is no cycle.
//!
//! A snapshot is represented in the retained modes by [`project`] (one dot
//! product per mode) and rebuilt by [`reconstruct`]. Dropping modes past
//! `rank` is exactly the energy truncation in [`pod_snapshots`]:
//! `energy_captured` is the fraction of the total snapshot energy the
//! retained modes carry.

use crate::homogenization::ScaleError;
use physis_equations::eigen::symmetric_eigen;

/// Relative eigenvalue floor for a mode to count as present: eigenvalues at
/// or below `1e-12` of the total energy are numerical zero (the Jacobi
/// solver stops at a comparable relative residual) and never produce a mode
/// of their own, so an exactly rank-1 ensemble reports rank 1 even when an
/// energy fraction of exactly 1 is requested.
const RELATIVE_EIGENVALUE_FLOOR: f64 = 1e-12;

/// A truncated POD basis for one snapshot ensemble.
#[derive(Debug, Clone, PartialEq)]
pub struct PodModel {
    /// Orthonormal spatial modes, one vector per retained mode, ordered by
    /// decreasing singular value. Each mode has the snapshot dimension.
    pub modes: Vec<Vec<f64>>,
    /// Singular values of the retained modes (`sqrt(m lambda_i)`), in the
    /// same decreasing order as `modes`; `singular_values.len() == rank`.
    pub singular_values: Vec<f64>,
    /// Number of retained modes; equals `modes.len()`.
    pub rank: usize,
    /// Fraction of the total snapshot energy carried by the retained modes,
    /// in (0, 1].
    pub energy_captured: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Builds a POD model from `snapshots`, retaining the smallest number of
/// modes whose cumulative energy fraction reaches `energy_fraction`.
///
/// Snapshots are the rows of the slice: `snapshots[j]` is one state of
/// dimension `n`, and every snapshot must have that same `n`.
///
/// # Errors
///
/// Returns [`ScaleError::InvalidInput`] when there are no snapshots, when a
/// snapshot is empty, ragged, or non-finite, when the snapshots carry zero
/// total energy, or when `energy_fraction` is not in (0, 1].
pub fn pod_snapshots(snapshots: &[Vec<f64>], energy_fraction: f64) -> Result<PodModel, ScaleError> {
    if snapshots.is_empty() {
        return Err(ScaleError::InvalidInput(
            "POD needs at least one snapshot".to_string(),
        ));
    }
    if !energy_fraction.is_finite() || energy_fraction <= 0.0 || energy_fraction > 1.0 {
        return Err(ScaleError::InvalidInput(format!(
            "energy fraction must lie in (0, 1], got {energy_fraction}",
        )));
    }
    let m = snapshots.len();
    let n = snapshots[0].len();
    if n == 0 {
        return Err(ScaleError::InvalidInput(
            "snapshots must have positive dimension".to_string(),
        ));
    }
    for snapshot in snapshots {
        if snapshot.len() != n {
            return Err(ScaleError::InvalidInput(
                "snapshots are ragged: every snapshot must have the same length".to_string(),
            ));
        }
        if snapshot.iter().any(|value| !value.is_finite()) {
            return Err(ScaleError::InvalidInput(
                "snapshots contain a non-finite value".to_string(),
            ));
        }
    }

    // Covariance C = (1/m) S^T S in snapshot space; fill one triangle and
    // mirror it so the matrix handed to the eigensolver is exactly symmetric.
    let mut covariance = vec![vec![0.0; m]; m];
    for a in 0..m {
        for b in a..m {
            let value = dot(&snapshots[a], &snapshots[b]) / m as f64;
            covariance[a][b] = value;
            covariance[b][a] = value;
        }
    }
    let (values, vectors) = symmetric_eigen(&covariance).map_err(|error| {
        ScaleError::InvalidInput(format!("covariance eigendecomposition failed: {error}",))
    })?;

    // Descending order; eigenvectors are columns of `vectors`, so entry
    // (row, col) is component `row` of eigenvector `col`.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        values[j]
            .partial_cmp(&values[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let lambdas: Vec<f64> = order.iter().map(|&j| values[j].max(0.0)).collect();
    let total: f64 = lambdas.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(ScaleError::InvalidInput(
            "the snapshots have zero total energy".to_string(),
        ));
    }

    // Modes below the relative floor are numerical zero; the rank never
    // exceeds the number of eigenvalues above it, even at fraction 1.
    let present = lambdas
        .iter()
        .filter(|&&lambda| lambda > total * RELATIVE_EIGENVALUE_FLOOR)
        .count();
    // Smallest r whose cumulative energy reaches the requested fraction,
    // capped at the number of present modes.
    let mut rank = present;
    let mut cumulative = 0.0;
    for (index, &lambda) in lambdas.iter().take(present).enumerate() {
        cumulative += lambda;
        if cumulative / total >= energy_fraction {
            rank = index + 1;
            break;
        }
    }
    let energy_captured: f64 = lambdas.iter().take(rank).sum::<f64>() / total;

    let mut modes = Vec::with_capacity(rank);
    let mut singular_values = Vec::with_capacity(rank);
    for (position, &column) in order.iter().take(rank).enumerate() {
        let lambda = lambdas[position];
        let sigma = (m as f64 * lambda).sqrt();
        // phi = S v / sigma, component by component over snapshot space.
        let mut mode = vec![0.0; n];
        for component in 0..n {
            let mut sum = 0.0;
            for (j, snapshot) in snapshots.iter().enumerate() {
                sum += snapshot[component] * vectors[j][column];
            }
            mode[component] = sum / sigma;
        }
        let norm = mode.iter().map(|value| value * value).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(ScaleError::InvalidInput(
                "a POD mode has zero norm".to_string(),
            ));
        }
        for value in &mut mode {
            *value /= norm;
        }
        // Deterministic sign: the largest component is positive.
        let pivot = mode
            .iter()
            .enumerate()
            .max_by(|&(_, a), &(_, b)| {
                a.abs()
                    .partial_cmp(&b.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index);
        if let Some(index) = pivot
            && mode[index] < 0.0
        {
            for value in &mut mode {
                *value = -*value;
            }
        }
        modes.push(mode);
        singular_values.push(sigma);
    }

    Ok(PodModel {
        modes,
        singular_values,
        rank,
        energy_captured,
    })
}

/// Coefficients of `snapshot` in the model modes: one dot product per mode.
///
/// # Panics
///
/// Panics when `snapshot` does not have the dimension of the model modes.
/// A model with no modes projects everything to an empty coefficient vector.
pub fn project(model: &PodModel, snapshot: &[f64]) -> Vec<f64> {
    if model.modes.is_empty() {
        return Vec::new();
    }
    assert_eq!(
        snapshot.len(),
        model.modes[0].len(),
        "snapshot length must match the POD mode dimension",
    );
    model.modes.iter().map(|mode| dot(mode, snapshot)).collect()
}

/// Rebuilds a snapshot from `coeffs` (as produced by [`project`]) and the
/// model modes.
///
/// # Panics
///
/// Panics when `coeffs.len()` differs from the number of modes.
pub fn reconstruct(model: &PodModel, coeffs: &[f64]) -> Vec<f64> {
    assert_eq!(
        coeffs.len(),
        model.modes.len(),
        "coefficient count must match the number of POD modes",
    );
    if model.modes.is_empty() {
        return Vec::new();
    }
    let mut rebuilt = vec![0.0; model.modes[0].len()];
    for (mode, &coeff) in model.modes.iter().zip(coeffs) {
        for (value, &mode_value) in rebuilt.iter_mut().zip(mode) {
            *value += coeff * mode_value;
        }
    }
    rebuilt
}

#[cfg(test)]
mod tests {
    use super::{PodModel, pod_snapshots, project, reconstruct};

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn reconstruction_error(model: &PodModel, snapshot: &[f64]) -> f64 {
        let rebuilt = reconstruct(model, &project(model, snapshot));
        snapshot
            .iter()
            .zip(&rebuilt)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn rank_one_data_is_captured_by_one_mode() {
        // Snapshots are scalar multiples of one unit spatial pattern.
        let pattern = [0.6, 0.8];
        let amps = [2.0, -1.0, 0.5];
        let snapshots: Vec<Vec<f64>> = amps
            .iter()
            .map(|&a| vec![a * pattern[0], a * pattern[1]])
            .collect();
        for fraction in [0.99, 1.0] {
            let model = pod_snapshots(&snapshots, fraction).unwrap();
            assert_eq!(model.rank, 1, "fraction {fraction}");
            assert_eq!(model.modes.len(), 1);
            assert_eq!(model.singular_values.len(), 1);
            assert!(
                model.energy_captured > 1.0 - 1e-12,
                "energy {}",
                model.energy_captured
            );
            // True singular value: norm of the amplitude vector is sqrt(5.25).
            assert!(
                (model.singular_values[0] - 5.25f64.sqrt()).abs() < 1e-12,
                "sigma {}",
                model.singular_values[0]
            );
            let norm = dot(&model.modes[0], &model.modes[0]).sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "mode norm {norm}");
            for snapshot in &snapshots {
                let error = reconstruction_error(&model, snapshot);
                assert!(error < 1e-12, "reconstruction error {error}");
            }
        }
    }

    #[test]
    fn two_mode_data_rank_matches_cumulative_energy() {
        // Orthonormal spatial patterns and orthogonal snapshot sequences
        // with energies 16 and 4 (fractions 0.8 and 0.2).
        let u1 = [0.5, 0.5, 0.5, 0.5];
        let u2 = [0.5, 0.5, -0.5, -0.5];
        let c1 = [2.0, -2.0, 2.0, -2.0];
        let c2 = [1.0, 1.0, -1.0, -1.0];
        let snapshots: Vec<Vec<f64>> = (0..4)
            .map(|j| (0..4).map(|k| c1[j] * u1[k] + c2[j] * u2[k]).collect())
            .collect();

        let model = pod_snapshots(&snapshots, 0.75).unwrap();
        assert_eq!(model.rank, 1);
        assert!(
            (model.energy_captured - 0.8).abs() < 1e-12,
            "energy {}",
            model.energy_captured
        );

        let model = pod_snapshots(&snapshots, 0.9).unwrap();
        assert_eq!(model.rank, 2);
        assert!((model.energy_captured - 1.0).abs() < 1e-12);
        // Rank choice matches the cumulative energy of the singular values.
        let energies: Vec<f64> = model.singular_values.iter().map(|s| s * s).collect();
        let total: f64 = energies.iter().sum();
        assert!((energies[0] / total - 0.8).abs() < 1e-12);
        assert!(energies[0] / total < 0.9 && (energies[0] + energies[1]) / total >= 0.9);
        assert!(
            (model.singular_values[0] - 4.0).abs() < 1e-10,
            "sigma0 {}",
            model.singular_values[0]
        );
        assert!(
            (model.singular_values[1] - 2.0).abs() < 1e-10,
            "sigma1 {}",
            model.singular_values[1]
        );
        // Modes are orthonormal to 1e-10.
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                let value = dot(&model.modes[i], &model.modes[j]);
                assert!((value - expected).abs() < 1e-10, "Gram ({i},{j}) = {value}");
            }
        }
        for snapshot in &snapshots {
            assert!(reconstruction_error(&model, snapshot) < 1e-12);
        }
    }

    #[test]
    fn zero_and_invalid_snapshots_are_rejected() {
        assert!(pod_snapshots(&[], 0.9).is_err());
        assert!(pod_snapshots(&[vec![0.0, 0.0], vec![0.0, 0.0]], 0.9).is_err());
        assert!(pod_snapshots(&[vec![], vec![]], 0.9).is_err());
        assert!(pod_snapshots(&[vec![1.0, 2.0], vec![1.0]], 0.9).is_err());
        assert!(pod_snapshots(&[vec![f64::NAN, 1.0]], 0.9).is_err());
        assert!(pod_snapshots(&[vec![1.0, 2.0]], 0.0).is_err());
        assert!(pod_snapshots(&[vec![1.0, 2.0]], 1.5).is_err());
        assert!(pod_snapshots(&[vec![1.0, 2.0]], f64::NAN).is_err());
    }

    #[test]
    #[should_panic]
    fn project_rejects_wrong_dimension() {
        let model = pod_snapshots(&[vec![1.0, 0.0], vec![0.0, 2.0]], 0.9).unwrap();
        let _ = project(&model, &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic]
    fn reconstruct_rejects_wrong_coefficient_count() {
        let model = pod_snapshots(&[vec![1.0, 0.0], vec![0.0, 2.0]], 0.9).unwrap();
        let _ = reconstruct(&model, &[1.0]);
    }
}
