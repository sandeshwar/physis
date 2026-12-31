//! Validation studies for Physis models.
//!
//! This crate collects the small, model-agnostic numerical-analysis tools
//! used to check that a Physis simulation is solving the equations it
//! claims to solve, and to say something honest about how sensitive its
//! outputs are and how well they agree with measurements:
//!
//! - [`convergence`]: fit an observed order of accuracy from a refinement
//!   study (log-log least squares) and run a study by supplying, for each
//!   step size, the error measured by the caller;
//! - [`sensitivity`]: finite-difference Jacobians and a simplified Morris
//!   elementary-effects screening, both deterministic given a `SimpleRng`
//!   seed where randomness is involved;
//! - [`uq`]: summary statistics with interpolated quantiles, a seeded
//!   Monte Carlo driver, and Saltelli pick-freeze first-order Sobol indices;
//! - [`experiment`]: compare predictions against labelled measurements
//!   with stated uncertainty/tolerance bands (RMSE, bias, tolerance-band
//!   coverage fraction, chi-squared per observation, and an explicit-count
//!   reduced chi-square).
//!
//! Every fallible entry point returns [`ValidationError`]; nothing in this
//! crate panics on bad user input, and non-finite values are rejected
//! explicitly rather than propagating silently through a statistic.
//!
//! ```
//! use physis_validation::{Measurement, compare};
//!
//! let report = compare(
//!     &[1.0, 2.0],
//!     &[
//!         Measurement { label: "a".to_string(), value: 1.0, uncertainty: 0.5 },
//!         Measurement { label: "b".to_string(), value: 2.5, uncertainty: 0.5 },
//!     ],
//! )
//! .unwrap();
//! assert_eq!(report.n, 2);
//! assert_eq!(report.bias, -0.25);
//! assert_eq!(report.n_with_uncertainty, 2);
//! assert_eq!(report.tolerance_coverage, 1.0);
//! assert!(report.chi2_per_observation >= 0.0);
//! ```

pub mod convergence;
pub mod experiment;
pub mod experiments_data;
pub mod sensitivity;
pub mod uq;

pub use convergence::{ConvergenceStudy, fit_order, observed_order, study};
pub use experiment::{Measurement, ValidationReport, compare};
pub use sensitivity::{elementary_effects, jacobian_fd};
pub use uq::{UqStats, monte_carlo, sobol_first_order, summarize};

use std::fmt;

/// Error type shared by every fallible function in this crate.
///
/// The variants distinguish *why* a call failed so callers can react
/// appropriately: structurally invalid arguments ([`ValidationError::InvalidInput`]),
/// non-finite numeric values ([`ValidationError::NonFinite`]), degenerate
/// statistics such as a zero-variance regression or Sobol denominator
/// ([`ValidationError::StatisticsError`]), and calls that simply did not
/// supply enough observations ([`ValidationError::InsufficientData`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    /// An argument is structurally invalid (mismatched lengths, nonpositive
    /// step size or uncertainty, an empty range, ...).
    InvalidInput(String),
    /// A value that had to be finite was NaN or infinite, either in the
    /// inputs or produced by a caller-supplied model/draw function.
    NonFinite(String),
    /// The inputs were well-formed but the requested statistic is
    /// undefined for them (for example all step sizes identical, so a
    /// log-log slope has no variation to fit, or a constant model in a
    /// Sobol study, whose total variance is zero).
    StatisticsError(String),
    /// Too few observations were supplied for the statistic to be defined
    /// (fewer than two points/sample rows, or none at all).
    InsufficientData,
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Self::NonFinite(message) => write!(f, "non-finite value: {message}"),
            Self::StatisticsError(message) => write!(f, "statistics error: {message}"),
            Self::InsufficientData => write!(f, "insufficient data"),
        }
    }
}

impl std::error::Error for ValidationError {}

/// Rejects a non-finite `value`, naming it by `context` in the message.
pub(crate) fn require_finite(value: f64, context: &str) -> Result<(), ValidationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ValidationError::NonFinite(format!(
            "{context} must be finite, got {value}"
        )))
    }
}

/// Validates a slice of `(lo, hi)` parameter ranges: non-empty, every bound
/// finite, and `lo < hi` for each range.
pub(crate) fn validate_ranges(ranges: &[(f64, f64)]) -> Result<(), ValidationError> {
    if ranges.is_empty() {
        return Err(ValidationError::InsufficientData);
    }
    for (index, &(lo, hi)) in ranges.iter().enumerate() {
        require_finite(lo, &format!("ranges[{index}] lower bound"))?;
        require_finite(hi, &format!("ranges[{index}] upper bound"))?;
        if hi <= lo {
            return Err(ValidationError::InvalidInput(format!(
                "ranges[{index}] must satisfy lo < hi, got ({lo}, {hi})"
            )));
        }
    }
    Ok(())
}

/// Draws one uniform sample per range from `rng`, in range order.
pub(crate) fn draw_uniform(rng: &mut physis_core::SimpleRng, ranges: &[(f64, f64)]) -> Vec<f64> {
    ranges
        .iter()
        .map(|&(lo, hi)| lo + rng.next_f64() * (hi - lo))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_covers_every_variant() {
        assert_eq!(
            ValidationError::InvalidInput("bad".to_string()).to_string(),
            "invalid input: bad"
        );
        assert_eq!(
            ValidationError::NonFinite("x".to_string()).to_string(),
            "non-finite value: x"
        );
        assert_eq!(
            ValidationError::StatisticsError("flat".to_string()).to_string(),
            "statistics error: flat"
        );
        assert_eq!(
            ValidationError::InsufficientData.to_string(),
            "insufficient data"
        );
    }

    #[test]
    fn error_implements_std_error() {
        fn assert_error<E: std::error::Error>() {}
        assert_error::<ValidationError>();
    }
}
