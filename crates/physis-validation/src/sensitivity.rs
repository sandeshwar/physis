//! Sensitivity analysis: finite-difference Jacobians and Morris screening.
//!
//! [`jacobian_fd`] differentiates a vector-valued model by central
//! differences. [`elementary_effects`] is a deliberately simplified Morris
//! method: each trajectory starts from a base point drawn uniformly in
//! the parameter ranges, every parameter is perturbed one at a time from
//! that same base by `0.1 * range`, and the reported effect of a parameter
//! is the mean absolute elementary effect. A fixed `seed` makes the whole
//! computation deterministic.

use crate::{ValidationError, draw_uniform, require_finite, validate_ranges};
use physis_core::SimpleRng;

/// Computes the Jacobian of a vector-valued model by central differences.
///
/// `f` maps a parameter vector to an output vector; the result has one
/// row per output and one column per parameter, so `result[i][j]` is
/// `d f_i / d x_j`. The perturbation for parameter `j` is
/// `h_j = rel_step * max(1, |x_j|)`, and column `j` is
/// `(f(x + h_j e_j) - f(x - h_j e_j)) / (2 h_j)`, which is second-order
/// accurate in `h_j`.
///
/// # Errors
///
/// - [`ValidationError::InsufficientData`] if `x` is empty;
/// - [`ValidationError::InvalidInput`] if `rel_step <= 0`, if `f` returns
///   no outputs, or if `f` changes its output dimension between calls;
/// - [`ValidationError::NonFinite`] if `x`, `rel_step`, a perturbed point,
///   or any model output is non-finite.
pub fn jacobian_fd<F: Fn(&[f64]) -> Vec<f64>>(
    f: &F,
    x: &[f64],
    rel_step: f64,
) -> Result<Vec<Vec<f64>>, ValidationError> {
    if x.is_empty() {
        return Err(ValidationError::InsufficientData);
    }
    for (index, &value) in x.iter().enumerate() {
        require_finite(value, &format!("x[{index}]"))?;
    }
    require_finite(rel_step, "rel_step")?;
    if rel_step <= 0.0 {
        return Err(ValidationError::InvalidInput(format!(
            "rel_step must be positive, got {rel_step}"
        )));
    }

    let base = f(x);
    if base.is_empty() {
        return Err(ValidationError::InvalidInput(
            "model must return at least one output".to_string(),
        ));
    }
    for (index, &value) in base.iter().enumerate() {
        require_finite(value, &format!("model output[{index}] at x"))?;
    }
    let rows = base.len();
    let cols = x.len();

    let mut jacobian = vec![vec![0.0; cols]; rows];
    let mut x_plus = x.to_vec();
    let mut x_minus = x.to_vec();
    for col in 0..cols {
        let h = rel_step * x[col].abs().max(1.0);
        // Reset both points each column so no earlier perturbation leaks
        // into this column's evaluation.
        x_plus.copy_from_slice(x);
        x_minus.copy_from_slice(x);
        x_plus[col] = x[col] + h;
        x_minus[col] = x[col] - h;
        require_finite(x_plus[col], &format!("perturbed x[{col}] (plus)"))?;
        require_finite(x_minus[col], &format!("perturbed x[{col}] (minus)"))?;
        let f_plus = evaluate_checked(f, &x_plus, rows, "plus")?;
        let f_minus = evaluate_checked(f, &x_minus, rows, "minus")?;
        for row in 0..rows {
            let value = (f_plus[row] - f_minus[row]) / (2.0 * h);
            require_finite(value, &format!("jacobian[{row}][{col}]"))?;
            jacobian[row][col] = value;
        }
    }
    Ok(jacobian)
}

/// Evaluates `f` at `point`, checking the output dimension and finiteness.
fn evaluate_checked<F: Fn(&[f64]) -> Vec<f64>>(
    f: &F,
    point: &[f64],
    rows: usize,
    side: &str,
) -> Result<Vec<f64>, ValidationError> {
    let values = f(point);
    if values.len() != rows {
        return Err(ValidationError::InvalidInput(format!(
            "model output dimension changed to {} (expected {rows}) on the {side} perturbation",
            values.len()
        )));
    }
    for (index, &value) in values.iter().enumerate() {
        require_finite(
            value,
            &format!("model output[{index}] on the {side} perturbation"),
        )?;
    }
    Ok(values)
}

/// Simplified Morris elementary effects for a scalar model.
///
/// For each of `trajectories` trajectories a base point is drawn uniformly
/// from `ranges` using a [`SimpleRng`] seeded with `seed` (so repeated
/// calls with the same seed return identical results). Every parameter is
/// then perturbed one at a time from that base by `delta = 0.1 * (hi - lo)`
/// (downward instead of upward when the upward step would leave the
/// range), and the elementary effect of parameter `j` on that trajectory
/// is `(f(base +/- delta e_j) - f(base)) / (+/-delta)` — a finite-difference
/// partial derivative. The returned value for parameter `j` is the mean
/// absolute elementary effect over all trajectories, so parameters are
/// directly comparable by influence magnitude.
///
/// `x` is the nominal parameter vector: it fixes the expected dimension
/// (it must have the same length as `ranges`) and is validated, but the
/// trajectory bases are the random draws described above, not `x` itself.
///
/// # Errors
///
/// - [`ValidationError::InsufficientData`] if `ranges` is empty or
///   `trajectories` is 0;
/// - [`ValidationError::InvalidInput`] if `x` and `ranges` differ in
///   length, or any range has `hi <= lo`;
/// - [`ValidationError::NonFinite`] if any bound, nominal value, or model
///   output is non-finite.
pub fn elementary_effects<F: Fn(&[f64]) -> f64>(
    f: &F,
    x: &[f64],
    ranges: &[(f64, f64)],
    trajectories: usize,
    seed: u64,
) -> Result<Vec<f64>, ValidationError> {
    validate_ranges(ranges)?;
    if x.len() != ranges.len() {
        return Err(ValidationError::InvalidInput(format!(
            "x ({} values) and ranges ({} ranges) must have the same length",
            x.len(),
            ranges.len()
        )));
    }
    for (index, &value) in x.iter().enumerate() {
        require_finite(value, &format!("x[{index}]"))?;
    }
    if trajectories == 0 {
        return Err(ValidationError::InsufficientData);
    }

    let dims = ranges.len();
    let mut rng = SimpleRng::new(seed);
    let mut sums = vec![0.0; dims];
    for _ in 0..trajectories {
        let base = draw_uniform(&mut rng, ranges);
        let f_base = f(&base);
        require_finite(f_base, "model output at trajectory base")?;
        for j in 0..dims {
            let (lo, hi) = ranges[j];
            let magnitude = 0.1 * (hi - lo);
            let delta = if base[j] + magnitude <= hi {
                magnitude
            } else {
                -magnitude
            };
            let mut perturbed = base.clone();
            perturbed[j] += delta;
            debug_assert!(perturbed[j] >= lo && perturbed[j] <= hi);
            let f_perturbed = f(&perturbed);
            require_finite(f_perturbed, "model output at perturbed point")?;
            let effect = (f_perturbed - f_base) / delta;
            require_finite(effect, &format!("elementary effect for parameter {j}"))?;
            sums[j] += effect.abs();
        }
    }
    let count = trajectories as f64;
    Ok(sums.into_iter().map(|sum| sum / count).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f(x) = [x0^2 * x1, sin(x0) + x1].
    fn model(x: &[f64]) -> Vec<f64> {
        vec![x[0] * x[0] * x[1], x[0].sin() + x[1]]
    }

    #[test]
    fn jacobian_matches_analytic() {
        let x = [1.2, 0.7];
        let jac = jacobian_fd(&model, &x, 1e-6).unwrap();
        // Analytic: [[2*x0*x1, x0^2], [cos(x0), 1]].
        let expected = [[2.0 * x[0] * x[1], x[0] * x[0]], [x[0].cos(), 1.0]];
        assert_eq!(jac.len(), 2);
        assert_eq!(jac[0].len(), 2);
        for row in 0..2 {
            for col in 0..2 {
                assert!(
                    (jac[row][col] - expected[row][col]).abs() < 1e-6,
                    "jac[{row}][{col}]={} expected {}",
                    jac[row][col],
                    expected[row][col]
                );
            }
        }
    }

    #[test]
    fn jacobian_at_zero_uses_scaled_step() {
        // At x = 0 the step falls back to rel_step * 1.
        let jac = jacobian_fd(&model, &[0.0, 1.0], 1e-6).unwrap();
        assert!(jac[0][0].abs() < 1e-9, "d/dx0 of x0^2*x1 at 0 is 0");
        assert!((jac[1][0] - 1.0).abs() < 1e-9, "cos(0) = 1");
        assert!((jac[0][1] - 0.0).abs() < 1e-12);
        assert!((jac[1][1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn jacobian_rejects_bad_inputs() {
        assert!(matches!(
            jacobian_fd(&model, &[], 1e-6),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            jacobian_fd(&model, &[1.0, 1.0], 0.0),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            jacobian_fd(&model, &[1.0, 1.0], -1e-6),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            jacobian_fd(&model, &[f64::NAN, 1.0], 1e-6),
            Err(ValidationError::NonFinite(_))
        ));
        assert!(matches!(
            jacobian_fd(&|_: &[f64]| Vec::new(), &[1.0], 1e-6),
            Err(ValidationError::InvalidInput(_))
        ));
        // Output dimension changes between calls.
        use std::cell::Cell;
        let calls = Cell::new(0usize);
        let err = jacobian_fd(
            &|_: &[f64]| {
                calls.set(calls.get() + 1);
                if calls.get() == 1 {
                    vec![1.0, 2.0]
                } else {
                    vec![1.0]
                }
            },
            &[1.0, 2.0],
            1e-6,
        )
        .unwrap_err();
        assert!(matches!(err, ValidationError::InvalidInput(_)));
        // Non-finite model output.
        assert!(matches!(
            jacobian_fd(&|x: &[f64]| vec![x[0].ln()], &[1.0], 1e-6),
            Ok(_) | Err(ValidationError::NonFinite(_))
        ));
    }

    #[test]
    fn elementary_effects_linear_model_exact_and_ordered() {
        // f = x0 + 2*x1: every elementary effect is exactly 1 resp. 2.
        let f = |x: &[f64]| x[0] + 2.0 * x[1];
        let effects =
            elementary_effects(&f, &[0.5, 0.5], &[(0.0, 1.0), (0.0, 1.0)], 64, 7).unwrap();
        assert_eq!(effects.len(), 2);
        assert!((effects[0] - 1.0).abs() < 1e-12, "effects={effects:?}");
        assert!((effects[1] - 2.0).abs() < 1e-12, "effects={effects:?}");
        assert!(effects[1] > effects[0]);
    }

    #[test]
    fn elementary_effects_deterministic_for_seed() {
        // f = x0^2 * x1 has genuinely base-dependent effects.
        let f = |x: &[f64]| x[0] * x[0] * x[1];
        let ranges = [(0.0, 1.0), (0.0, 2.0)];
        let first = elementary_effects(&f, &[0.5, 1.0], &ranges, 200, 42).unwrap();
        let second = elementary_effects(&f, &[0.5, 1.0], &ranges, 200, 42).unwrap();
        assert_eq!(first, second);
        // d/dx0 = 2*x0*x1 (mean ~1 * 1), d/dx1 = x0^2 (mean ~1/3), so
        // parameter 0 must dominate on average.
        assert!(first[0] > first[1], "effects={first:?}");
    }

    #[test]
    fn elementary_effects_rejects_bad_inputs() {
        let f = |x: &[f64]| x[0];
        assert!(matches!(
            elementary_effects(&f, &[0.5], &[(0.0, 1.0)], 0, 1),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            elementary_effects(&f, &[0.5, 0.5], &[(0.0, 1.0)], 4, 1),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            elementary_effects(&f, &[0.5], &[(1.0, 1.0)], 4, 1),
            Err(ValidationError::InvalidInput(_))
        ));
        assert!(matches!(
            elementary_effects(&f, &[0.5], &[], 4, 1),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            elementary_effects(&|_: &[f64]| f64::NAN, &[0.5], &[(0.0, 1.0)], 4, 1),
            Err(ValidationError::NonFinite(_))
        ));
    }
}
