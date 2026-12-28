//! Sampling helpers for the stochastic solvers.
//!
//! Poisson and binomial deviates come in two regimes: exact inversion for small
//! means (Knuth's product method, Bernoulli sums) and a normal approximation
//! above a cut-off. The approximation keeps the exact mean and variance but
//! rounds to integers, so the tails are slightly thinner than the true
//! distribution; the cut-off is placed well outside the range where tau-leaping
//! accuracy is claimed.

use crate::rng::Rng;

/// Threshold below which Poisson sampling is exact (Knuth's method).
const POISSON_EXACT_LIMIT: f64 = 64.0;
/// Threshold below which binomial sampling is exact (Bernoulli sums).
const BINOMIAL_EXACT_LIMIT: u64 = 64;

/// Exponential waiting time with the given rate, in time units.
///
/// Returns `f64::INFINITY` for a non-positive rate, i.e. no event ever happens.
#[must_use]
pub fn exponential(rng: &mut Rng, rate: f64) -> f64 {
    if !(rate.is_finite() && rate > 0.0) {
        return f64::INFINITY;
    }
    let u = 1.0 - rng.next_f64();
    -u.ln() / rate
}

/// Poisson deviate with mean `lambda`.
///
/// Exact for `lambda < 64`; otherwise the rounded normal approximation
/// `N(lambda, lambda)` is used.
#[must_use]
pub fn poisson(rng: &mut Rng, lambda: f64) -> u64 {
    if !(lambda.is_finite() && lambda > 0.0) {
        return 0;
    }
    if lambda < POISSON_EXACT_LIMIT {
        let limit = (-lambda).exp();
        let mut product = 1.0;
        let mut k = 0_u64;
        loop {
            product *= rng.next_f64();
            if product <= limit {
                return k;
            }
            k += 1;
        }
    }
    let sample = lambda + lambda.sqrt() * rng.next_normal();
    sample.round().max(0.0) as u64
}

/// Threshold on `min(np, n(1-p))` above which the binomial normal
/// approximation is used.
const BINOMIAL_NORMAL_MIN_MEAN: f64 = 25.0;

/// Binomial deviate: number of successes in `trials` Bernoulli(`p`) trials.
///
/// Exact for `trials ≤ 64` (Bernoulli sums) and when
/// `min(np, n(1−p)) < 25` (exact geometric waiting-time skips); otherwise the
/// rounded normal approximation `N(np, np(1−p))` clamped to `[0, trials]` is
/// used.
#[must_use]
pub fn binomial(rng: &mut Rng, trials: u64, p: f64) -> u64 {
    if trials == 0 || !(p.is_finite() && p > 0.0) {
        return 0;
    }
    if p >= 1.0 {
        return trials;
    }
    if trials <= BINOMIAL_EXACT_LIMIT {
        return (0..trials).filter(|_| rng.next_f64() < p).count() as u64;
    }
    let mean = trials as f64 * p;
    let q_mean = trials as f64 * (1.0 - p);
    if mean.min(q_mean) >= BINOMIAL_NORMAL_MIN_MEAN {
        let sd = (mean * (1.0 - p)).sqrt();
        let sample = mean + sd * rng.next_normal();
        return (sample.round().clamp(0.0, trials as f64)) as u64;
    }
    // Exact geometric skip sampling in O(min(np, n(1-p))) draws for rare events.
    let (small_p, flip) = if p <= 0.5 {
        (p, false)
    } else {
        (1.0 - p, true)
    };
    let log_q = (-small_p).ln_1p();
    let mut pos = 0_u64;
    let mut count = 0_u64;
    loop {
        let u = 1.0 - rng.next_f64();
        let ratio = u.ln() / log_q;
        if !ratio.is_finite() || ratio >= trials as f64 {
            break;
        }
        let skip = ratio.floor() as u64;
        let Some(next_pos) = pos.checked_add(skip).and_then(|v| v.checked_add(1)) else {
            break;
        };
        if next_pos > trials {
            break;
        }
        pos = next_pos;
        count += 1;
    }
    if flip { trials - count } else { count }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moments<F: FnMut(&mut Rng) -> f64>(mut draw: F, n: usize) -> (f64, f64) {
        let mut rng = Rng::from_seed(2024);
        let mut sum = 0.0;
        let mut sq = 0.0;
        for _ in 0..n {
            let x = draw(&mut rng);
            sum += x;
            sq += x * x;
        }
        let mean = sum / n as f64;
        (mean, sq / n as f64 - mean * mean)
    }

    #[test]
    fn poisson_mean_and_variance_match_lambda() {
        for lambda in [0.7, 4.0, 30.0, 400.0] {
            let (mean, var) = moments(|r| poisson(r, lambda) as f64, 100_000);
            let rel_mean = (mean - lambda).abs() / lambda;
            let rel_var = (var - lambda).abs() / lambda;
            assert!(
                rel_mean < 0.02 && rel_var < 0.05,
                "lambda={lambda}: mean={mean} variance={var}"
            );
        }
    }

    #[test]
    fn binomial_mean_and_variance_match_np() {
        for (trials, p) in [(10_u64, 0.3), (20, 0.95), (1000, 0.5)] {
            let n = trials as f64 * p;
            let expected_var = n * (1.0 - p);
            let (mean, var) = moments(|r| binomial(r, trials, p) as f64, 100_000);
            assert!(
                (mean - n).abs() < 0.02 * n.max(1.0),
                "trials={trials} p={p}: mean={mean} expected={n}"
            );
            assert!(
                (var - expected_var).abs() < 0.05 * expected_var.max(1.0),
                "trials={trials} p={p}: variance={var} expected={expected_var}"
            );
        }
        assert_eq!(binomial(&mut Rng::from_seed(1), 10, 0.0), 0);
        assert_eq!(binomial(&mut Rng::from_seed(1), 10, 1.0), 10);

        // Rare-event regime (trials > 64, min(np, n(1-p)) < 25) uses exact geometric skips.
        for (trials, p) in [(1_000_u64, 0.002), (10_000, 0.9995)] {
            let expected_mean = trials as f64 * p;
            let expected_var = expected_mean * (1.0 - p);
            let (mean, var) = moments(|r| binomial(r, trials, p) as f64, 50_000);
            assert!(
                (mean - expected_mean).abs() < 0.05 * expected_mean.max(1.0),
                "trials={trials} p={p}: mean={mean} expected={expected_mean}"
            );
            assert!(
                (var - expected_var).abs() < 0.08 * expected_var.max(1.0),
                "trials={trials} p={p}: variance={var} expected={expected_var}"
            );
        }
    }

    #[test]
    fn exponential_mean_is_inverse_rate() {
        let (mean, _) = moments(|r| exponential(r, 2.5), 200_000);
        assert!((mean - 0.4).abs() < 0.01, "mean={mean}");
        assert!(exponential(&mut Rng::from_seed(1), 0.0).is_infinite());
    }
}
