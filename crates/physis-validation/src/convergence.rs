//! Observed-order-of-accuracy fits from refinement studies.
//!
//! Given step sizes `h_i` and the errors `e_i` measured at those step
//! sizes, a method of order `p` shows `e ~ C * h^p`, i.e. a straight line
//! of slope `p` in log-log coordinates. [`fit_order`] recovers `p` by
//! ordinary least squares of `log(e)` against `log(h)`; [`study`] drives
//! the same fit while obtaining each error from a caller-supplied
//! measurement closure. When no exact value is known, [`observed_order`]
//! takes the order from the results themselves.

use crate::{ValidationError, require_finite};

/// The outcome of a refinement study: the step sizes that were run, the
/// error measured at each one, and the order fitted to them.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvergenceStudy {
    /// Step sizes, in the order supplied by the caller.
    pub step_sizes: Vec<f64>,
    /// Error measured at each corresponding step size.
    pub errors: Vec<f64>,
    /// Least-squares slope of `log(error)` versus `log(step_size)`.
    pub fitted_order: f64,
}

/// Fits the observed order of accuracy from step sizes and errors.
///
/// The fit is the ordinary least-squares slope of `log(errors)` against
/// `log(step_sizes)`:
/// `cov(log h, log e) / var(log h)` (the intercept, `log C`, is not
/// reported). Errors need not be monotone in `h`; any positive finite
/// pairs define a fit.
///
/// # Errors
///
/// - [`ValidationError::InvalidInput`] if the slices differ in length, or
///   any step size or error is `<= 0` (logarithms require positive values);
/// - [`ValidationError::InsufficientData`] if fewer than two points are
///   supplied;
/// - [`ValidationError::NonFinite`] if any value is NaN/infinite, or the
///   fitted slope itself is not finite;
/// - [`ValidationError::StatisticsError`] if every step size is identical,
///   so `log(h)` has zero variance and no slope is defined.
pub fn fit_order(step_sizes: &[f64], errors: &[f64]) -> Result<f64, ValidationError> {
    if step_sizes.len() != errors.len() {
        return Err(ValidationError::InvalidInput(format!(
            "step_sizes ({} values) and errors ({} values) must have the same length",
            step_sizes.len(),
            errors.len()
        )));
    }
    if step_sizes.len() < 2 {
        return Err(ValidationError::InsufficientData);
    }
    for (index, (&h, &e)) in step_sizes.iter().zip(errors.iter()).enumerate() {
        require_finite(h, &format!("step_sizes[{index}]"))?;
        require_finite(e, &format!("errors[{index}]"))?;
        if h <= 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "step_sizes[{index}] must be positive, got {h}"
            )));
        }
        if e <= 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "errors[{index}] must be positive, got {e}"
            )));
        }
    }

    let n = step_sizes.len() as f64;
    let log_h: Vec<f64> = step_sizes.iter().map(|h| h.ln()).collect();
    let log_e: Vec<f64> = errors.iter().map(|e| e.ln()).collect();
    let mean_h = log_h.iter().sum::<f64>() / n;
    let mean_e = log_e.iter().sum::<f64>() / n;
    let mut s_xy = 0.0;
    let mut s_xx = 0.0;
    for (&lh, &le) in log_h.iter().zip(log_e.iter()) {
        s_xy += (lh - mean_h) * (le - mean_e);
        s_xx += (lh - mean_h) * (lh - mean_h);
    }
    if s_xx == 0.0 {
        return Err(ValidationError::StatisticsError(
            "all step sizes are identical, so log(step size) has zero variance and no order can be fitted"
                .to_string(),
        ));
    }
    let slope = s_xy / s_xx;
    require_finite(slope, "fitted order")?;
    Ok(slope)
}

/// Observed order of accuracy from three or more results whose exact value is
/// unknown.
///
/// With `value(h) = limit + C h^p` the three smallest steps `h1 > h2 > h3`
/// give `(v1 - v2) / (v2 - v3) = (h1^p - h2^p) / (h2^p - h3^p)`, which fixes
/// `p` without the limit. Measuring errors against the finest result instead
/// overstates the order: for steps halved twice it reads 1.58 for a
/// first-order method and 2.32 for a second-order one.
///
/// The steps may come in any order; only the three smallest are used.
///
/// # Errors
///
/// - [`ValidationError::InvalidInput`] if the slices differ in length or a
///   step size is not positive, or two steps are equal;
/// - [`ValidationError::InsufficientData`] for fewer than three results;
/// - [`ValidationError::NonFinite`] for a NaN or infinite input;
/// - [`ValidationError::StatisticsError`] if the three results do not
///   approach a limit: the changes vanish, alternate in sign or do not shrink.
pub fn observed_order(step_sizes: &[f64], values: &[f64]) -> Result<f64, ValidationError> {
    if step_sizes.len() != values.len() {
        return Err(ValidationError::InvalidInput(format!(
            "step_sizes ({} values) and values ({} values) must have the same length",
            step_sizes.len(),
            values.len()
        )));
    }
    if step_sizes.len() < 3 {
        return Err(ValidationError::InsufficientData);
    }
    let mut runs = Vec::with_capacity(values.len());
    for (index, (&h, &value)) in step_sizes.iter().zip(values).enumerate() {
        require_finite(h, &format!("step_sizes[{index}]"))?;
        require_finite(value, &format!("values[{index}]"))?;
        if h <= 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "step_sizes[{index}] must be positive, got {h}"
            )));
        }
        runs.push((h, value));
    }
    runs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if runs.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(ValidationError::InvalidInput(
            "step sizes must be distinct".to_string(),
        ));
    }
    let [(fine, v3), (middle, v2), (coarse, v1)] = [runs[0], runs[1], runs[2]];
    let (first, second) = (v1 - v2, v2 - v3);
    if first == 0.0 || second == 0.0 || (first > 0.0) != (second > 0.0) {
        return Err(ValidationError::StatisticsError(
            "the three finest results do not approach a limit from one side".to_string(),
        ));
    }
    // Steps relative to the middle one, so powers stay in range.
    let (wide, narrow) = ((coarse / middle).ln(), (fine / middle).ln());
    let change = |p: f64| (p * wide).exp_m1() / -(p * narrow).exp_m1();
    let ratio = first / second;
    // `change` rises with p from this value at p = 0.
    if ratio <= wide / -narrow {
        return Err(ValidationError::StatisticsError(
            "the three finest results do not settle as the step shrinks".to_string(),
        ));
    }
    let (mut low, mut high) = (0.0, 1.0);
    while change(high) < ratio {
        low = high;
        high *= 2.0;
        if high > 64.0 {
            return Err(ValidationError::StatisticsError(
                "the change between the two finest results is too small to give an order"
                    .to_string(),
            ));
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if mid <= low || mid >= high {
            break;
        }
        if change(mid) < ratio {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(0.5 * (low + high))
}

/// Runs a refinement study, measuring the error at each step size.
///
/// `measure(h)` must return the error observed at step size `h` (against
/// whatever exact/manufactured solution the caller has); an `Err` from
/// the closure aborts the study and is propagated unchanged. The measured
/// errors are then classified with [`fit_order`], so all of its input
/// requirements (at least two distinct positive step sizes, positive
/// finite errors) apply to the study as well. Step sizes are validated
/// before the closure is first called, so an invalid refinement sequence
/// never triggers a measurement.
///
/// # Errors
///
/// Propagates any error returned by `measure`, and otherwise returns the
/// same errors as [`fit_order`].
pub fn study<F: Fn(f64) -> Result<f64, ValidationError>>(
    refinement: &[f64],
    measure: F,
) -> Result<ConvergenceStudy, ValidationError> {
    if refinement.len() < 2 {
        return Err(ValidationError::InsufficientData);
    }
    for (index, &h) in refinement.iter().enumerate() {
        require_finite(h, &format!("refinement[{index}]"))?;
        if h <= 0.0 {
            return Err(ValidationError::InvalidInput(format!(
                "refinement[{index}] must be positive, got {h}"
            )));
        }
    }
    let mut errors = Vec::with_capacity(refinement.len());
    for &h in refinement {
        errors.push(measure(h)?);
    }
    let fitted_order = fit_order(refinement, &errors)?;
    Ok(ConvergenceStudy {
        step_sizes: refinement.to_vec(),
        errors,
        fitted_order,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_order_needs_no_exact_value() {
        for p in [0.5, 1.0, 2.0, 4.0] {
            for hs in [
                vec![0.25, 0.125, 0.0625],
                vec![0.05, 0.2, 0.08],
                vec![1.0, 0.1, 0.25, 0.05],
            ] {
                for sign in [-3.0, 3.0] {
                    let values: Vec<f64> =
                        hs.iter().map(|h: &f64| 7.0 + sign * h.powf(p)).collect();
                    let order = observed_order(&hs, &values).unwrap();
                    assert!((order - p).abs() < 1e-6, "{hs:?}: {order} should be {p}");
                }
            }
        }
    }

    #[test]
    fn observed_order_rejects_results_without_a_limit() {
        let hs = [0.4, 0.2, 0.1];
        for values in [
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 1.5],
            [1.0, 2.0, 3.0],
            [1.0, 1.1, 1.3],
            [1.0, 2.0, 2.0],
        ] {
            assert!(
                matches!(
                    observed_order(&hs, &values),
                    Err(ValidationError::StatisticsError(_))
                ),
                "{values:?}"
            );
        }
        assert!(matches!(
            observed_order(&hs[..2], &[1.0, 2.0]),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            observed_order(&[0.1, 0.1, 0.2], &[1.0, 2.0, 3.0]),
            Err(ValidationError::InvalidInput(_))
        ));
    }

    #[test]
    fn fit_order_recovers_quadratic() {
        let hs = [0.4, 0.2, 0.1, 0.05];
        let errors: Vec<f64> = hs.iter().map(|h| 3.0 * h * h).collect();
        let order = fit_order(&hs, &errors).unwrap();
        assert!(
            (order - 2.0).abs() < 1e-9,
            "fitted order {order} should be 2"
        );
    }

    #[test]
    fn fit_order_recovers_first_and_third_order() {
        let hs = [0.5, 0.25, 0.125, 0.0625];
        let linear: Vec<f64> = hs.iter().map(|h| 0.7 * h).collect();
        assert!((fit_order(&hs, &linear).unwrap() - 1.0).abs() < 1e-9);
        let cubic: Vec<f64> = hs.iter().map(|h| 2.5 * h * h * h).collect();
        assert!((fit_order(&hs, &cubic).unwrap() - 3.0).abs() < 1e-9);
    }

    #[test]
    fn fit_order_tolerates_non_monotone_errors() {
        // e = h^2 with one measurement perturbed; a fit must still exist.
        let hs = [0.4, 0.2, 0.1, 0.05];
        let errors = [0.16, 0.05, 0.01, 0.0025];
        let order = fit_order(&hs, &errors).unwrap();
        assert!(
            order.is_finite() && order > 1.5 && order < 2.5,
            "order={order}"
        );
    }

    #[test]
    fn study_measures_each_step_and_fits() {
        let refinement = [0.2, 0.1, 0.05, 0.025];
        let result = study(&refinement, |h| Ok(2.0 * h * h)).unwrap();
        assert_eq!(result.step_sizes, refinement.to_vec());
        assert_eq!(result.errors.len(), refinement.len());
        for (h, e) in refinement.iter().zip(result.errors.iter()) {
            assert_eq!(*e, 2.0 * h * h);
        }
        assert!(
            (result.fitted_order - 2.0).abs() < 1e-9,
            "fitted order {}",
            result.fitted_order
        );
    }

    #[test]
    fn study_propagates_measure_errors() {
        let err = study(&[0.2, 0.1], |_| {
            Err(ValidationError::StatisticsError("boom".to_string()))
        })
        .unwrap_err();
        assert_eq!(err, ValidationError::StatisticsError("boom".to_string()));
    }

    #[test]
    fn fit_order_rejects_bad_inputs() {
        // Mismatched lengths.
        assert!(matches!(
            fit_order(&[0.2, 0.1], &[0.04]),
            Err(ValidationError::InvalidInput(_))
        ));
        // Fewer than two points.
        assert!(matches!(
            fit_order(&[0.1], &[0.01]),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            fit_order(&[], &[]),
            Err(ValidationError::InsufficientData)
        ));
        // Nonpositive step size / error.
        assert!(matches!(
            fit_order(&[0.2, 0.0], &[0.04, 0.01]),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            fit_order(&[0.2, -0.1], &[0.04, 0.01]),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            fit_order(&[0.2, 0.1], &[0.04, 0.0]),
            Err(ValidationError::InvalidInput(_))
        ));
        // Non-finite values.
        assert!(matches!(
            fit_order(&[0.2, f64::NAN], &[0.04, 0.01]),
            Err(ValidationError::NonFinite(_))
        ));
        assert!(matches!(
            fit_order(&[0.2, 0.1], &[0.04, f64::INFINITY]),
            Err(ValidationError::NonFinite(_))
        ));
        // Identical step sizes: zero variance in log(h).
        assert!(matches!(
            fit_order(&[0.1, 0.1, 0.1], &[0.03, 0.01, 0.02]),
            Err(ValidationError::StatisticsError(_))
        ));
    }

    #[test]
    fn study_rejects_bad_refinement_without_measuring() {
        use std::cell::Cell;
        let calls = Cell::new(0usize);
        let err = study(&[0.2, -0.1], |h| {
            calls.set(calls.get() + 1);
            Ok(h)
        })
        .unwrap_err();
        assert!(matches!(err, ValidationError::InvalidInput(_)));
        assert_eq!(calls.get(), 0);
        assert!(matches!(
            study(&[0.1], Ok),
            Err(ValidationError::InsufficientData)
        ));
        // A zero error from the closure is rejected by the fit.
        assert!(matches!(
            study(&[0.2, 0.1], |_| Ok(0.0)),
            Err(ValidationError::InvalidInput(_))
        ));
    }
}
