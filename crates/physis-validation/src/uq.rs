//! Uncertainty quantification: sample summaries, Monte Carlo, Sobol indices.
//!
//! [`summarize`] reduces a sample set to mean, (sample) standard
//! deviation, extrema and quantiles. [`monte_carlo`] drives a caller
//! supplied draw function with a seeded [`SimpleRng`] and summarizes the
//! draws. [`sobol_first_order`] estimates first-order Sobol sensitivity
//! indices by the Saltelli pick-freeze scheme.

use crate::{ValidationError, draw_uniform, require_finite, validate_ranges};
use physis_core::SimpleRng;

/// Quantile levels reported by [`summarize`], in order.
const QUANTILE_LEVELS: [f64; 5] = [0.05, 0.25, 0.5, 0.75, 0.95];

/// Descriptive statistics of a sample set.
#[derive(Debug, Clone, PartialEq)]
pub struct UqStats {
    /// Arithmetic mean of the samples.
    pub mean: f64,
    /// Sample standard deviation (Bessel divisor `n - 1`); `0.0` for a
    /// single sample.
    pub std: f64,
    /// Smallest sample.
    pub min: f64,
    /// Largest sample.
    pub max: f64,
    /// `(level, value)` pairs at levels 0.05, 0.25, 0.5, 0.75 and 0.95,
    /// computed by linear interpolation between closest ranks (the same
    /// scheme as NumPy's default `linear` method: position
    /// `level * (n - 1)` in the sorted samples).
    pub quantiles: Vec<(f64, f64)>,
}

/// Summarizes a sample set.
///
/// # Errors
///
/// - [`ValidationError::InsufficientData`] if `samples` is empty;
/// - [`ValidationError::NonFinite`] if any sample is NaN/infinite, or the
///   mean/variance accumulation overflows to a non-finite value.
pub fn summarize(samples: &[f64]) -> Result<UqStats, ValidationError> {
    if samples.is_empty() {
        return Err(ValidationError::InsufficientData);
    }
    for (index, &value) in samples.iter().enumerate() {
        require_finite(value, &format!("samples[{index}]"))?;
    }

    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    require_finite(mean, "sample mean")?;
    let std = if sorted.len() > 1 {
        let ss: f64 = sorted
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum();
        let variance = ss / (n - 1.0);
        require_finite(variance, "sample variance")?;
        variance.sqrt()
    } else {
        0.0
    };
    let quantiles = QUANTILE_LEVELS
        .iter()
        .map(|&level| (level, interpolate_quantile(&sorted, level)))
        .collect();
    Ok(UqStats {
        mean,
        std,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
        quantiles,
    })
}

/// Linear-interpolated quantile of an already-sorted, non-empty slice.
fn interpolate_quantile(sorted: &[f64], level: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = level * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let fraction = position - lower as f64;
        sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction
    }
}

/// Draws `samples` values from `draw` and summarizes them.
///
/// `draw` receives the generator (a [`SimpleRng`] seeded with `seed`,
/// with seed 0 remapped by `SimpleRng` itself) each time it needs a draw,
/// so callers can build any distribution from `next_f64`/`next_u64` while
/// keeping the run reproducible for a fixed seed. Every drawn value must
/// be finite; this is checked by [`summarize`] before any statistic is
/// returned.
///
/// # Errors
///
/// [`ValidationError::InsufficientData`] if `samples` is 0, otherwise the
/// errors of [`summarize`].
pub fn monte_carlo<F: Fn(&mut SimpleRng) -> f64>(
    draw: F,
    samples: usize,
    seed: u64,
) -> Result<UqStats, ValidationError> {
    if samples == 0 {
        return Err(ValidationError::InsufficientData);
    }
    let mut rng = SimpleRng::new(seed);
    let mut values = Vec::with_capacity(samples);
    for _ in 0..samples {
        values.push(draw(&mut rng));
    }
    summarize(&values)
}

/// Estimates first-order Sobol indices by Saltelli pick-freeze sampling.
///
/// Two independent uniform sample matrices `A` and `B` (`samples` rows
/// each, drawn from `ranges` with a seeded [`SimpleRng`]) are evaluated.
/// For parameter `i`, matrix `C_i` is `A` with column `i` replaced by
/// column `i` of `B`, so `B` and `C_i` share exactly parameter `i` and
/// differ in every other parameter. The estimator is the squared-
/// difference pick-freeze form
///
/// ```text
/// S_i = 1 - mean((f(B) - f(C_i))^2) / (2 * Var)
/// ```
///
/// where `Var` is the pooled variance estimate `mean(f^2) - f0^2` over
/// `A` and `B`, with `f0` the pooled mean of `f(A)` and `f(B)`. Since
/// `E[f(B) f(C_i)] = f0^2 + Var(E[f | X_i])` for this construction,
/// `E[(f(B) - f(C_i))^2] = 2 * (Var - Var(E[f | X_i]))`, so the ratio
/// above estimates the first-order index `Var(E[f | X_i]) / Var(f)`. (The
/// algebraically equivalent product form `(mean(f(B) * f(C_i)) - f0^2) /
/// Var` — Saltelli (2010) — has noticeably higher Monte Carlo variance
/// for this construction, which is why the squared-difference form is
/// used.)
///
/// Indices are returned **raw, without clamping**: sampling noise can
/// legitimately push an estimate slightly below 0 or above 1, and the
/// first-order indices need not sum to 1 when interactions are present.
/// Increase `samples` to reduce that noise.
///
/// # Errors
///
/// - [`ValidationError::InsufficientData`] if `ranges` is empty or
///   `samples < 2`;
/// - [`ValidationError::InvalidInput`] if any range has `hi <= lo`;
/// - [`ValidationError::NonFinite`] if any bound or model output is
///   non-finite;
/// - [`ValidationError::StatisticsError`] if the estimated total variance
///   is zero (a constant model has no defined Sobol indices).
pub fn sobol_first_order<F: Fn(&[f64]) -> f64>(
    f: &F,
    ranges: &[(f64, f64)],
    samples: usize,
    seed: u64,
) -> Result<Vec<f64>, ValidationError> {
    validate_ranges(ranges)?;
    if samples < 2 {
        return Err(ValidationError::InsufficientData);
    }
    let dims = ranges.len();
    let mut rng = SimpleRng::new(seed);
    let mut a = Vec::with_capacity(samples);
    let mut b = Vec::with_capacity(samples);
    for _ in 0..samples {
        a.push(draw_uniform(&mut rng, ranges));
    }
    for _ in 0..samples {
        b.push(draw_uniform(&mut rng, ranges));
    }
    let f_a = evaluate_all(f, &a)?;
    let f_b = evaluate_all(f, &b)?;

    let n = samples as f64;
    let mean_a = f_a.iter().sum::<f64>() / n;
    let mean_b = f_b.iter().sum::<f64>() / n;
    let f0 = 0.5 * (mean_a + mean_b);
    let f0_sq = f0 * f0;
    let mean_sq = (f_a.iter().map(|v| v * v).sum::<f64>() + f_b.iter().map(|v| v * v).sum::<f64>())
        / (2.0 * n);
    require_finite(mean_sq, "pooled mean of squared model outputs")?;
    let variance = mean_sq - f0_sq;
    require_finite(variance, "estimated total variance")?;
    if variance <= 0.0 {
        return Err(ValidationError::StatisticsError(
            "estimated total variance is zero; Sobol indices are undefined for a constant model"
                .to_string(),
        ));
    }

    let mut indices = Vec::with_capacity(dims);
    for col in 0..dims {
        // C_i: A with column i replaced by column i of B. B and C_i then
        // share exactly parameter i, so E[(f(B) - f(C_i))^2] equals
        // 2 * (Var - Var(E[f | X_i])) and the index follows (see docs).
        let mut c = a.clone();
        for row in 0..samples {
            c[row][col] = b[row][col];
        }
        let f_c = evaluate_all(f, &c)?;
        let mean_sq_diff: f64 = f_b
            .iter()
            .zip(f_c.iter())
            .map(|(&fb, &fc)| (fb - fc) * (fb - fc))
            .sum::<f64>()
            / n;
        require_finite(
            mean_sq_diff,
            &format!("mean squared pick-freeze difference for parameter {col}"),
        )?;
        let index = 1.0 - mean_sq_diff / (2.0 * variance);
        require_finite(
            index,
            &format!("Sobol first-order index for parameter {col}"),
        )?;
        // Raw, unclamped: sampling noise may take the estimate outside
        // [0, 1]; see the estimator documentation above.
        indices.push(index);
    }
    Ok(indices)
}

/// Evaluates `f` on every row of `matrix`, rejecting non-finite outputs.
fn evaluate_all<F: Fn(&[f64]) -> f64>(
    f: &F,
    matrix: &[Vec<f64>],
) -> Result<Vec<f64>, ValidationError> {
    let mut values = Vec::with_capacity(matrix.len());
    for (row_index, row) in matrix.iter().enumerate() {
        let value = f(row);
        require_finite(value, &format!("model output at sample row {row_index}"))?;
        values.push(value);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantile_at(stats: &UqStats, level: f64) -> f64 {
        stats
            .quantiles
            .iter()
            .find(|(checked, _)| (*checked - level).abs() < 1e-15)
            .map(|(_, value)| *value)
            .expect("quantile level must be reported")
    }

    #[test]
    fn summarize_uniform_1_to_101() {
        let samples: Vec<f64> = (1..=101).map(f64::from).collect();
        let stats = summarize(&samples).unwrap();
        assert_eq!(stats.mean, 51.0);
        assert_eq!(stats.min, 1.0);
        assert_eq!(stats.max, 101.0);
        assert_eq!(quantile_at(&stats, 0.5), 51.0);
        assert_eq!(quantile_at(&stats, 0.05), 6.0);
        assert_eq!(quantile_at(&stats, 0.25), 26.0);
        assert_eq!(quantile_at(&stats, 0.75), 76.0);
        assert_eq!(quantile_at(&stats, 0.95), 96.0);
        // Sample variance of 1..=101: population variance (n^2-1)/12 = 850,
        // scaled by n/(n-1) for Bessel's correction.
        let expected_std = 858.5f64.sqrt();
        assert!(
            (stats.std - expected_std).abs() < 1e-12,
            "std={} expected {expected_std}",
            stats.std
        );
        assert_eq!(stats.quantiles.len(), 5);
    }

    #[test]
    fn summarize_interpolates_quantiles() {
        let stats = summarize(&[10.0, 0.0]).unwrap();
        assert!((quantile_at(&stats, 0.05) - 0.5).abs() < 1e-15);
        assert!((quantile_at(&stats, 0.5) - 5.0).abs() < 1e-15);
        assert!((quantile_at(&stats, 0.95) - 9.5).abs() < 1e-15);
        // Single sample: everything collapses to that value, std is 0.
        let single = summarize(&[42.0]).unwrap();
        assert_eq!(single.mean, 42.0);
        assert_eq!(single.std, 0.0);
        assert_eq!(quantile_at(&single, 0.5), 42.0);
    }

    #[test]
    fn summarize_rejects_bad_inputs() {
        assert!(matches!(
            summarize(&[]),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            summarize(&[1.0, f64::NAN]),
            Err(ValidationError::NonFinite(_))
        ));
        assert!(matches!(
            summarize(&[1.0, f64::INFINITY]),
            Err(ValidationError::NonFinite(_))
        ));
    }

    #[test]
    fn monte_carlo_uniform_mean_converges_and_is_reproducible() {
        let draw = |rng: &mut SimpleRng| rng.next_f64();
        let stats = monte_carlo(draw, 20_000, 12_345).unwrap();
        // Standard error of the mean is sqrt(1/(12*20000)) ~= 0.002. The
        // deterministic mean for seed 12_345 is 0.50155235963226552
        // (verified by running this draw); the asserted band keeps a
        // wide margin around that value.
        assert!((0.49..=0.51).contains(&stats.mean), "mean={}", stats.mean);
        assert!(stats.min >= 0.0 && stats.max < 1.0);
        assert!((stats.std - (1.0 / 12.0f64).sqrt()).abs() < 0.01);
        let again = monte_carlo(|rng: &mut SimpleRng| rng.next_f64(), 20_000, 12_345).unwrap();
        assert_eq!(stats, again);
    }

    #[test]
    fn monte_carlo_rejects_bad_inputs() {
        assert!(matches!(
            monte_carlo(|rng: &mut SimpleRng| rng.next_f64(), 0, 1),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            monte_carlo(|_: &mut SimpleRng| f64::NAN, 4, 1),
            Err(ValidationError::NonFinite(_))
        ));
    }

    #[test]
    fn sobol_linear_model_recovers_analytic_indices() {
        // f = x0 + 2*x1 on the unit square: Var(x0) = 1/12, Var(2*x1) =
        // 4/12, so the first-order indices are exactly [0.2, 0.8]. The
        // deterministic estimates for seed 42 at 4096 samples are
        // approximately [0.224, 0.801] (verified by running), well inside
        // the 0.12 tolerance asserted below.
        let f = |x: &[f64]| x[0] + 2.0 * x[1];
        let indices = sobol_first_order(&f, &[(0.0, 1.0), (0.0, 1.0)], 4096, 42).unwrap();
        assert_eq!(indices.len(), 2);
        assert!(
            (indices[0] - 0.2).abs() < 0.12,
            "S0={} expected ~0.2",
            indices[0]
        );
        assert!(
            (indices[1] - 0.8).abs() < 0.12,
            "S1={} expected ~0.8",
            indices[1]
        );
    }

    #[test]
    fn sobol_rejects_bad_inputs() {
        let f = |x: &[f64]| x[0];
        assert!(matches!(
            sobol_first_order(&f, &[(0.0, 1.0)], 1, 1),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            sobol_first_order(&f, &[], 16, 1),
            Err(ValidationError::InsufficientData)
        ));
        assert!(matches!(
            sobol_first_order(&f, &[(1.0, 0.0)], 16, 1),
            Err(ValidationError::InvalidInput(_))
        ));
        // Constant model: zero total variance, indices undefined.
        assert!(matches!(
            sobol_first_order(&|_: &[f64]| 3.0, &[(0.0, 1.0)], 16, 1),
            Err(ValidationError::StatisticsError(_))
        ));
        assert!(matches!(
            sobol_first_order(&|_: &[f64]| f64::INFINITY, &[(0.0, 1.0)], 16, 1),
            Err(ValidationError::NonFinite(_))
        ));
    }
}
