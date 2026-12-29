//! Dynamic choice between the learned surrogate and the reference solver.
//!
//! The surrogate in this crate is only claimed inside the regime checked by
//! [`crate::regime::Regime`] (its `check` returns `Ok` there) and only while
//! its audited error stays inside the caller's error bound. This module is
//! the pure policy that turns those three observations into the next step's
//! fidelity; it owns no state, so the runtime feeds it one observation per
//! step and acts on the answer.
//!
//! # Rules, in priority order
//!
//! 1. Out of regime always falls back: `!in_regime` selects
//!    [`Fidelity::Fvm`], whatever the last error was. Outside the regime the
//!    surrogate has no error bound at all, so there is nothing to compare.
//! 2. Inside the regime and inside the bound stays learned: when
//!    `last_step_rel_error <= error_bound` the policy selects
//!    [`Fidelity::Surrogate`]. The comparison is inclusive, matching
//!    [`should_fallback`].
//! 3. Inside the regime but past the bound, hysteresis decides: only after
//!    `consecutive_fallbacks >= 3` does the policy select
//!    [`Fidelity::Fvm`]; below that count a single over-bound step is
//!    tolerated and the policy still selects [`Fidelity::Surrogate`].
//!    Requiring three consecutive over-bound observations before switching
//!    keeps one noisy step from oscillating the runtime between fidelities.
//!
//! `in_regime` is the caller's `Regime::check(...)` outcome:
//! `regime.check(&field, &basis).is_ok()`. `consecutive_fallbacks` counts
//! how many successive steps have already had to fall back (error past the
//! bound); the caller resets it to zero on an in-bound step.
//!
//! Non-finite observations are not special-cased: comparisons with NaN are
//! false, so a NaN `last_step_rel_error` is treated as over the bound (rule
//! 3) rather than as in-bound, while [`should_fallback`] reports false for
//! a NaN relative error because `>` is false. Callers that audit non-finite
//! steps should express that through `in_regime` (rule 1).

/// Which solver advances the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fidelity {
    /// The learned surrogate operator.
    Surrogate,
    /// The reference finite-volume solver.
    Fvm,
}

/// Observations the selection policy reads for one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionInputs {
    /// Whether the current state is inside the accepted regime
    /// ([`crate::regime::Regime::check`] succeeded).
    pub in_regime: bool,
    /// Largest admissible relative error of one surrogate step.
    pub error_bound: f64,
    /// Relative error audited on the last surrogate step.
    pub last_step_rel_error: f64,
    /// Successive steps that have already fallen back past `error_bound`.
    pub consecutive_fallbacks: usize,
}

/// Number of consecutive over-bound steps after which rule 3 switches to
/// the reference solver.
const FALLBACK_LIMIT: usize = 3;

/// Whether a step with relative error `rel_error` must fall back, given the
/// admissible `error_bound`: exactly `rel_error > error_bound`.
pub fn should_fallback(rel_error: f64, error_bound: f64) -> bool {
    rel_error > error_bound
}

/// Selects the fidelity for the next step from `inputs`.
///
/// The rules in the module documentation apply in order: out of regime
/// selects [`Fidelity::Fvm`]; otherwise an in-bound last step selects
/// [`Fidelity::Surrogate`]; otherwise [`Fidelity::Fvm`] only once
/// `consecutive_fallbacks >= 3`, and [`Fidelity::Surrogate`] below that.
pub fn select_fidelity(inputs: &SelectionInputs) -> Fidelity {
    if !inputs.in_regime {
        return Fidelity::Fvm;
    }
    // A NaN error fails this comparison and is treated as over the bound
    // (rule 3), unlike `!should_fallback(..)`, which would call it in-bound.
    if inputs.last_step_rel_error <= inputs.error_bound {
        return Fidelity::Surrogate;
    }
    if inputs.consecutive_fallbacks >= FALLBACK_LIMIT {
        Fidelity::Fvm
    } else {
        Fidelity::Surrogate
    }
}

#[cfg(test)]
mod tests {
    use super::{Fidelity, SelectionInputs, select_fidelity, should_fallback};

    fn inputs(
        in_regime: bool,
        error_bound: f64,
        last_step_rel_error: f64,
        consecutive_fallbacks: usize,
    ) -> SelectionInputs {
        SelectionInputs {
            in_regime,
            error_bound,
            last_step_rel_error,
            consecutive_fallbacks,
        }
    }

    #[test]
    fn should_fallback_is_strictly_past_the_bound() {
        assert!(!should_fallback(0.0, 0.01));
        assert!(!should_fallback(0.01, 0.01));
        assert!(!should_fallback(0.009, 0.01));
        assert!(should_fallback(0.010_001, 0.01));
        assert!(should_fallback(1.0, 0.01));
    }

    #[test]
    fn out_of_regime_always_selects_fvm() {
        // Rule 1 dominates every other observation, including an in-bound
        // last step and a long fallback history in either direction.
        assert_eq!(select_fidelity(&inputs(false, 0.01, 0.0, 0)), Fidelity::Fvm);
        assert_eq!(select_fidelity(&inputs(false, 0.01, 1.0, 0)), Fidelity::Fvm);
        assert_eq!(select_fidelity(&inputs(false, 0.01, 0.0, 7)), Fidelity::Fvm);
        assert_eq!(select_fidelity(&inputs(false, 0.01, 1.0, 7)), Fidelity::Fvm);
    }

    #[test]
    fn in_bound_last_step_selects_surrogate() {
        // Rule 2: at or below the bound the surrogate keeps running, even
        // after a long fallback history (the error has recovered).
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.0, 0)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.01, 0)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.005, 2)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.005, 3)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.005, 100)),
            Fidelity::Surrogate
        );
    }

    #[test]
    fn over_bound_step_below_hysteresis_still_selects_surrogate() {
        // Rule 3, tolerated side: one or two consecutive over-bound steps
        // do not switch fidelity yet.
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.02, 0)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.02, 1)),
            Fidelity::Surrogate
        );
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 0.02, 2)),
            Fidelity::Surrogate
        );
    }

    #[test]
    fn over_bound_step_at_hysteresis_selects_fvm() {
        // Rule 3, switched side: three or more consecutive over-bound
        // steps fall back to the reference solver.
        assert_eq!(select_fidelity(&inputs(true, 0.01, 0.02, 3)), Fidelity::Fvm);
        assert_eq!(select_fidelity(&inputs(true, 0.01, 0.02, 4)), Fidelity::Fvm);
        assert_eq!(
            select_fidelity(&inputs(true, 0.01, 1.0, 100)),
            Fidelity::Fvm
        );
    }

    #[test]
    fn truth_table_covers_every_branch() {
        // in_regime x in_bound x fallbacks>=3, all eight combinations, with
        // the expected fidelity of the ordered rules.
        let cases = [
            // (in_regime, rel_error, fallbacks, expected)
            (false, 0.005, 0, Fidelity::Fvm),
            (false, 0.005, 3, Fidelity::Fvm),
            (false, 0.02, 0, Fidelity::Fvm),
            (false, 0.02, 3, Fidelity::Fvm),
            (true, 0.005, 0, Fidelity::Surrogate),
            (true, 0.005, 3, Fidelity::Surrogate),
            (true, 0.02, 0, Fidelity::Surrogate),
            (true, 0.02, 3, Fidelity::Fvm),
        ];
        for (in_regime, rel_error, fallbacks, expected) in cases {
            let selected = select_fidelity(&inputs(in_regime, 0.01, rel_error, fallbacks));
            assert_eq!(
                selected, expected,
                "in_regime={in_regime} rel_error={rel_error} fallbacks={fallbacks}",
            );
        }
    }
}
