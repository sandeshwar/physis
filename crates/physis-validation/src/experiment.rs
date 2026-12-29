//! Comparison of model predictions against experimental measurements.
//!
//! [`compare`] takes one prediction per [`Measurement`] and reports the
//! bias and RMSE of `prediction - measurement`, the fraction of
//! measurements covered by the prediction's `2 * uncertainty` band, and
//! the chi-squared per degree of freedom.

use crate::{ValidationError, require_finite};

/// A single experimental measurement with its (1-sigma) uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    /// Human-readable label identifying the measurement (used in error
    /// messages; may be empty).
    pub label: String,
    /// Measured value.
    pub value: f64,
    /// Uncertainty attached to `value`. Must be finite and `>= 0`; see
    /// [`compare`] for the exact treatment of zero uncertainties.
    pub uncertainty: f64,
}

/// Aggregate agreement between predictions and measurements.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationReport {
    /// Root-mean-square of `prediction - measurement` over all entries.
    pub rmse: f64,
    /// Mean of `prediction - measurement` (signed; positive means the
    /// model over-predicts on average).
    pub bias: f64,
    /// Fraction of entries with `|prediction - measurement| <=
    /// 2 * uncertainty`. Zero-uncertainty entries count as covered only
    /// on an exact match (see [`compare`]).
    pub coverage: f64,
    /// `sum(((prediction - measurement) / uncertainty)^2) / n` over the
    /// entries with positive uncertainty, where `n` is the total number
    /// of entries. Zero-uncertainty entries contribute 0 to the sum.
    pub chi2_per_dof: f64,
    /// Number of compared entries.
    pub n: usize,
}

/// Compares predictions against measurements.
///
/// Differences are `prediction - measurement`. The report contains the
/// RMSE and bias of those differences, the coverage fraction at
/// `2 * uncertainty`, and the chi-squared per degree of freedom with
/// `n` (the total entry count) as the divisor.
///
/// Zero uncertainties need care because they admit no band at all. The
/// rule used here is:
///
/// - a zero-uncertainty entry whose difference is exactly `0` is an
///   exact match: it counts as covered and contributes `0` to the
///   chi-squared sum (its term is excluded from the sum, but it still
///   counts in `n`);
/// - a zero-uncertainty entry with a nonzero difference is rejected with
///   [`ValidationError::InvalidInput`], because its normalised residual
///   would be infinite and no finite report could describe it. This
///   applies whether or not the other entries carry positive
///   uncertainties. Consequently, when *all* uncertainties are zero the
///   comparison only succeeds for an exactly matching prediction set,
///   yielding coverage `1.0` and chi-squared `0.0`.
///
/// # Errors
///
/// - [`ValidationError::InvalidInput`] if `predictions` and
///   `measurements` differ in length, if any uncertainty is negative,
///   or per the zero-uncertainty rule above;
/// - [`ValidationError::InsufficientData`] if both slices are empty;
/// - [`ValidationError::NonFinite`] if any prediction, measurement
///   value, uncertainty, difference, or accumulated statistic is
///   non-finite.
pub fn compare(
    predictions: &[f64],
    measurements: &[Measurement],
) -> Result<ValidationReport, ValidationError> {
    if predictions.len() != measurements.len() {
        return Err(ValidationError::InvalidInput(format!(
            "predictions ({} values) and measurements ({} values) must have the same length",
            predictions.len(),
            measurements.len()
        )));
    }
    if predictions.is_empty() {
        return Err(ValidationError::InsufficientData);
    }

    let n = predictions.len();
    let mut sum_diff = 0.0;
    let mut sum_sq = 0.0;
    let mut chi2_sum = 0.0;
    let mut covered = 0usize;
    for (index, (&prediction, measurement)) in
        predictions.iter().zip(measurements.iter()).enumerate()
    {
        require_finite(prediction, &format!("predictions[{index}]"))?;
        require_finite(
            measurement.value,
            &format!("measurement '{}' value", measurement.label),
        )?;
        require_finite(
            measurement.uncertainty,
            &format!("measurement '{}' uncertainty", measurement.label),
        )?;
        if measurement.uncertainty < 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "measurement '{}' uncertainty must be non-negative, got {}",
                measurement.label, measurement.uncertainty
            )));
        }
        let diff = prediction - measurement.value;
        require_finite(
            diff,
            &format!("prediction - measurement for '{}'", measurement.label),
        )?;
        if measurement.uncertainty == 0.0 && diff != 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "measurement '{}' has zero uncertainty but a nonzero difference of {diff}; its normalised residual would be infinite",
                measurement.label
            )));
        }
        sum_diff += diff;
        sum_sq += diff * diff;
        if diff.abs() <= 2.0 * measurement.uncertainty {
            covered += 1;
        }
        if measurement.uncertainty > 0.0 {
            let normalised = diff / measurement.uncertainty;
            chi2_sum += normalised * normalised;
        }
        // Zero-uncertainty entries land here only on an exact match and
        // contribute 0 to the chi-squared sum, as documented above.
    }

    let count = n as f64;
    let bias = sum_diff / count;
    let mean_sq = sum_sq / count;
    require_finite(mean_sq, "mean squared difference")?;
    let rmse = mean_sq.sqrt();
    let chi2_per_dof = chi2_sum / count;
    require_finite(bias, "bias")?;
    require_finite(chi2_per_dof, "chi-squared per degree of freedom")?;
    Ok(ValidationReport {
        rmse,
        bias,
        coverage: covered as f64 / count,
        chi2_per_dof,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measurement(label: &str, value: f64, uncertainty: f64) -> Measurement {
        Measurement {
            label: label.to_string(),
            value,
            uncertainty,
        }
    }

    #[test]
    fn compare_hand_computed_report() {
        let predictions = [1.0, 2.0, 4.0, 5.0];
        let measurements = [
            measurement("a", 1.5, 0.5),
            measurement("b", 2.0, 0.5),
            measurement("c", 3.0, 1.0),
            measurement("d", 5.5, 0.1),
        ];
        // Diffs (prediction - measurement): -0.5, 0, 1.0, -0.5.
        // bias  = 0 / 4 = 0
        // rmse  = sqrt((0.25 + 0 + 1 + 0.25) / 4) = sqrt(0.375)
        // cover = |diff| <= 2*unc: [0.5<=1, 0<=1, 1<=2, 0.5<=0.2] -> 3/4
        // chi2  = ((-0.5/0.5)^2 + 0 + (1/1)^2 + (-0.5/0.1)^2) / 4
        //       = (1 + 0 + 1 + 25) / 4 = 6.75
        let report = compare(&predictions, &measurements).unwrap();
        assert_eq!(report.n, 4);
        assert_eq!(report.bias, 0.0);
        assert!(
            (report.rmse - 0.375f64.sqrt()).abs() < 1e-15,
            "rmse={}",
            report.rmse
        );
        assert_eq!(report.coverage, 0.75);
        assert_eq!(report.chi2_per_dof, 6.75);
    }

    #[test]
    fn compare_exact_match_with_zero_uncertainties() {
        // All uncertainties zero and predictions exact: coverage 1,
        // chi2 0, per the documented zero-uncertainty rule.
        let measurements = [measurement("a", 1.0, 0.0), measurement("b", -2.0, 0.0)];
        let report = compare(&[1.0, -2.0], &measurements).unwrap();
        assert_eq!(report.bias, 0.0);
        assert_eq!(report.rmse, 0.0);
        assert_eq!(report.coverage, 1.0);
        assert_eq!(report.chi2_per_dof, 0.0);
    }

    #[test]
    fn compare_zero_uncertainty_exact_entry_among_positive() {
        // Diffs: 0 (unc 0, exact - excluded from chi2 sum), -1 (unc 1).
        // chi2 = 1 / n = 1/2; coverage: exact counts, |-1| <= 2 counts.
        let measurements = [measurement("a", 1.0, 0.0), measurement("b", 3.0, 1.0)];
        let report = compare(&[1.0, 2.0], &measurements).unwrap();
        assert_eq!(report.n, 2);
        assert_eq!(report.bias, -0.5);
        assert!((report.rmse - 0.5f64.sqrt()).abs() < 1e-15);
        assert_eq!(report.coverage, 1.0);
        assert_eq!(report.chi2_per_dof, 0.5);
    }

    #[test]
    fn compare_rejects_bad_inputs() {
        let one = [measurement("a", 1.0, 0.5)];
        // Mismatched lengths.
        assert!(matches!(
            compare(&[1.0, 2.0], &one),
            Err(ValidationError::InvalidInput(_))
        ));
        // Empty.
        assert!(matches!(
            compare(&[], &[]),
            Err(ValidationError::InsufficientData)
        ));
        // Negative uncertainty.
        assert!(matches!(
            compare(&[1.0], &[measurement("a", 1.0, -0.5)]),
            Err(ValidationError::InvalidInput(_))
        ));
        // Zero uncertainty with a nonzero difference.
        assert!(matches!(
            compare(&[1.5], &[measurement("a", 1.0, 0.0)]),
            Err(ValidationError::InvalidInput(_))
        ));
        // ... including when other entries have positive uncertainty.
        assert!(matches!(
            compare(
                &[1.5, 2.0],
                &[measurement("a", 1.0, 0.0), measurement("b", 2.0, 1.0)]
            ),
            Err(ValidationError::InvalidInput(_))
        ));
        // Non-finite values.
        assert!(matches!(
            compare(&[f64::NAN], &one),
            Err(ValidationError::NonFinite(_))
        ));
        assert!(matches!(
            compare(&[1.0], &[measurement("a", f64::INFINITY, 0.5)]),
            Err(ValidationError::NonFinite(_))
        ));
        assert!(matches!(
            compare(&[1.0], &[measurement("a", 1.0, f64::NAN)]),
            Err(ValidationError::NonFinite(_))
        ));
    }
}
