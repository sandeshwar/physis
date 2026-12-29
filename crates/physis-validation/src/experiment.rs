//! Comparison of model predictions against experimental measurements.
//!
//! [`compare`] takes one prediction per [`Measurement`] and reports the
//! bias and RMSE of `prediction - measurement`, the fraction of
//! observations whose `|prediction - measurement|` lies inside the stated
//! `2 * uncertainty` tolerance band, and the sum of squared normalised
//! residuals per observation.
//!
//! The naming is deliberate. A measurement's `uncertainty` is treated as a
//! descriptive tolerance half-width, not as a calibrated standard
//! deviation: the band fraction is [`ValidationReport::tolerance_coverage`]
//! (not a 1-sigma/2-sigma statistical coverage probability), and
//! [`ValidationReport::chi2_per_observation`] divides by the observation
//! count, not by degrees of freedom. A caller that knows the number of
//! fitted model parameters can obtain a reduced chi-square from
//! [`ValidationReport::reduced_chi2`].

use crate::{ValidationError, require_finite};

/// A single experimental measurement with its stated uncertainty or
/// tolerance half-width.
#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    /// Human-readable label identifying the measurement (used in error
    /// messages; may be empty).
    pub label: String,
    /// Measured value.
    pub value: f64,
    /// Stated uncertainty or tolerance half-width attached to `value`.
    /// Must be finite and `>= 0`; see [`compare`] for the exact treatment
    /// of zero uncertainties. Treated as a descriptive band, not a
    /// calibrated standard deviation.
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
    /// Fraction of observations with `|prediction - measurement| <=
    /// 2 * uncertainty` (an inclusive tolerance band). Zero-uncertainty
    /// entries count as covered only on an exact match (see [`compare`]).
    ///
    /// This is a descriptive tolerance-band fraction, not a statistical
    /// 1-sigma or 2-sigma coverage probability: the measurement
    /// uncertainties are stated bands, not calibrated standard deviations.
    pub tolerance_coverage: f64,
    /// Sum of squared normalised residuals `((prediction - measurement) /
    /// uncertainty)^2` over observations with positive uncertainty.
    /// Zero-uncertainty exact matches have zero residual and contribute 0.
    pub chi2: f64,
    /// `chi2 / n`, where `n` is the total number of compared observations
    /// (including zero-uncertainty exact matches, whose residual is zero).
    ///
    /// This is **not** a reduced chi-square: no model-parameter count is
    /// known to [`compare`], so the divisor is the observation count rather
    /// than a degree-of-freedom count. Use [`Self::reduced_chi2`] with an
    /// explicit parameter count for a reduced chi-square.
    pub chi2_per_observation: f64,
    /// Number of compared observations.
    pub n: usize,
    /// Number of observations with strictly positive uncertainty; these are
    /// the observations that contribute to [`Self::chi2`]. Zero-uncertainty
    /// exact matches are counted in [`Self::n`] but not here.
    pub n_with_uncertainty: usize,
}

impl ValidationReport {
    /// Reduced chi-square with an explicit fitted-parameter count:
    /// `chi2 / (n_with_uncertainty - n_parameters)`.
    ///
    /// Only observations with positive uncertainty carry a finite normalised
    /// residual, so the degree-of-freedom count uses `n_with_uncertainty`
    /// rather than the total observation count `n`. The parameter count is
    /// not known to [`compare`] and must be supplied by the caller;
    /// [`Self::chi2_per_observation`] is deliberately not a reduced
    /// chi-square.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::StatisticsError`] when
    /// `n_parameters >= n_with_uncertainty`, leaving no positive degrees of
    /// freedom.
    pub fn reduced_chi2(&self, n_parameters: usize) -> Result<f64, ValidationError> {
        if n_parameters >= self.n_with_uncertainty {
            return Err(ValidationError::StatisticsError(format!(
                "reduced chi-square needs more observations with positive uncertainty than fitted parameters, got {} observations with uncertainty and {n_parameters} parameters",
                self.n_with_uncertainty
            )));
        }
        let degrees_of_freedom = self.n_with_uncertainty - n_parameters;
        let value = self.chi2 / degrees_of_freedom as f64;
        require_finite(value, "reduced chi-square")?;
        Ok(value)
    }
}

/// Compares predictions against measurements.
///
/// Differences are `prediction - measurement`. The report contains the
/// RMSE and bias of those differences, the tolerance-band fraction at
/// `2 * uncertainty`, the raw chi-squared sum, and `chi2 / n` with `n`
/// (the total observation count) as the divisor. It also reports
/// `n_with_uncertainty`, the number of observations with positive
/// uncertainty, so callers can compute a per-scored-observation statistic or
/// a reduced chi-square with an explicit parameter count.
///
/// Zero uncertainties need care because they admit no band at all. The
/// rule used here is:
///
/// - a zero-uncertainty entry whose difference is exactly `0` is an
///   exact match: it counts as covered and contributes `0` to the
///   chi-squared sum. Its residual is exactly zero, so including it in
///   the numerator as 0 and in the denominator `n` is consistent;
///   `n_with_uncertainty` does not count it;
/// - a zero-uncertainty entry with a nonzero difference is rejected with
///   [`ValidationError::InvalidInput`], because its normalised residual
///   would be infinite and no finite report could describe it. This
///   applies whether or not the other entries carry positive
///   uncertainties. Consequently, when *all* uncertainties are zero the
///   comparison only succeeds for an exactly matching prediction set,
///   yielding tolerance-band coverage `1.0`, `chi2 = 0.0`,
///   `chi2_per_observation = 0.0` and `n_with_uncertainty = 0`.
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
    let mut n_with_uncertainty = 0usize;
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
            n_with_uncertainty += 1;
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
    require_finite(chi2_sum, "chi-squared sum")?;
    let chi2_per_observation = chi2_sum / count;
    require_finite(bias, "bias")?;
    require_finite(chi2_per_observation, "chi-squared per observation")?;
    Ok(ValidationReport {
        rmse,
        bias,
        tolerance_coverage: covered as f64 / count,
        chi2: chi2_sum,
        chi2_per_observation,
        n,
        n_with_uncertainty,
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
        // tolerance band = |diff| <= 2*unc: [0.5<=1, 0<=1, 1<=2, 0.5<=0.2] -> 3/4
        // chi2  = (-0.5/0.5)^2 + 0 + (1/1)^2 + (-0.5/0.1)^2
        //       = 1 + 0 + 1 + 25 = 27
        // chi2_per_observation = 27 / 4 = 6.75
        let report = compare(&predictions, &measurements).unwrap();
        assert_eq!(report.n, 4);
        assert_eq!(report.n_with_uncertainty, 4);
        assert_eq!(report.bias, 0.0);
        assert!(
            (report.rmse - 0.375f64.sqrt()).abs() < 1e-15,
            "rmse={}",
            report.rmse
        );
        assert_eq!(report.tolerance_coverage, 0.75);
        assert_eq!(report.chi2, 27.0);
        assert_eq!(report.chi2_per_observation, 6.75);
        // With every observation carrying an uncertainty, n_with_uncertainty
        // equals n (6.75), while the reduced chi-square uses n - p (13.5).
        assert_eq!(report.reduced_chi2(2).unwrap(), 13.5);
    }

    #[test]
    fn compare_exact_match_with_zero_uncertainties() {
        // All uncertainties zero and predictions exact: tolerance-band
        // coverage 1, chi2 0 and no observations with uncertainty.
        let measurements = [measurement("a", 1.0, 0.0), measurement("b", -2.0, 0.0)];
        let report = compare(&[1.0, -2.0], &measurements).unwrap();
        assert_eq!(report.n, 2);
        assert_eq!(report.n_with_uncertainty, 0);
        assert_eq!(report.bias, 0.0);
        assert_eq!(report.rmse, 0.0);
        assert_eq!(report.tolerance_coverage, 1.0);
        assert_eq!(report.chi2, 0.0);
        assert_eq!(report.chi2_per_observation, 0.0);
        assert!(matches!(
            report.reduced_chi2(0),
            Err(ValidationError::StatisticsError(_))
        ));
    }

    #[test]
    fn compare_zero_uncertainty_exact_entry_among_positive() {
        // Diffs: 0 (unc 0, exact - contributes zero residual), -1 (unc 1).
        // chi2 = 1, chi2_per_observation = 1 / n = 1/2; tolerance band:
        // exact counts, |-1| <= 2 counts. Only one observation carries an
        // uncertainty, so reduced_chi2(0) = 1 and reduced_chi2(1) is invalid.
        let measurements = [measurement("a", 1.0, 0.0), measurement("b", 3.0, 1.0)];
        let report = compare(&[1.0, 2.0], &measurements).unwrap();
        assert_eq!(report.n, 2);
        assert_eq!(report.n_with_uncertainty, 1);
        assert_eq!(report.bias, -0.5);
        assert!((report.rmse - 0.5f64.sqrt()).abs() < 1e-15);
        assert_eq!(report.tolerance_coverage, 1.0);
        assert_eq!(report.chi2, 1.0);
        assert_eq!(report.chi2_per_observation, 0.5);
        assert_eq!(report.reduced_chi2(0).unwrap(), 1.0);
        assert!(matches!(
            report.reduced_chi2(1),
            Err(ValidationError::StatisticsError(_))
        ));
    }

    #[test]
    fn tolerance_band_boundary_is_inclusive_and_reported_as_a_band_fraction() {
        let measurements = [measurement("a", 10.0, 0.5), measurement("b", 10.0, 0.5)];
        // |diff| == 2 * uncertainty is inside the inclusive tolerance band;
        // 1.001 > 1.0 is outside.
        let inside = compare(&[11.0, 9.0], &measurements).unwrap();
        assert_eq!(inside.tolerance_coverage, 1.0);
        let outside = compare(&[11.0, 8.999], &measurements).unwrap();
        assert_eq!(outside.tolerance_coverage, 0.5);
        let expected_chi2 = 4.0 + (1.001 / 0.5) * (1.001 / 0.5);
        assert!((outside.chi2 - expected_chi2).abs() < 1e-12);
        assert!((outside.chi2_per_observation - expected_chi2 / 2.0).abs() < 1e-12);
        assert!((outside.reduced_chi2(0).unwrap() - expected_chi2 / 2.0).abs() < 1e-12);
        assert_eq!(outside.n, 2);
        assert_eq!(outside.n_with_uncertainty, 2);
        // Just past the boundary on the negative side is outside too.
        let negative_boundary = compare(&[9.0, 11.0000001], &measurements).unwrap();
        assert_eq!(negative_boundary.tolerance_coverage, 0.5);
    }

    #[test]
    fn chi2_and_reduced_chi2_report_explicit_observation_and_parameter_counts() {
        // Three observations with positive uncertainty (z = 1, -2, 0.5) and
        // one exact zero-uncertainty observation.
        let predictions = [2.0, 8.0, 3.25, 5.0];
        let measurements = [
            measurement("a", 1.0, 1.0),
            measurement("b", 10.0, 1.0),
            measurement("c", 3.0, 0.5),
            measurement("d", 5.0, 0.0),
        ];
        let report = compare(&predictions, &measurements).unwrap();
        assert_eq!(report.n, 4);
        assert_eq!(report.n_with_uncertainty, 3);
        assert!((report.chi2 - (1.0 + 4.0 + 0.25)).abs() < 1e-12);
        assert!((report.chi2_per_observation - 5.25 / 4.0).abs() < 1e-12);
        assert_eq!(report.tolerance_coverage, 1.0);
        // reduced_chi2 uses n_with_uncertainty - p, not n - p.
        assert!((report.reduced_chi2(0).unwrap() - 5.25 / 3.0).abs() < 1e-12);
        assert!((report.reduced_chi2(1).unwrap() - 5.25 / 2.0).abs() < 1e-12);
        assert!((report.reduced_chi2(2).unwrap() - 5.25).abs() < 1e-12);
        assert!(matches!(
            report.reduced_chi2(3),
            Err(ValidationError::StatisticsError(_))
        ));
        assert!(matches!(
            report.reduced_chi2(4),
            Err(ValidationError::StatisticsError(_))
        ));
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
