//! The composable interface and the conservation-audited runtime.
//!
//! Anything that maps one state to the next implements [`Surrogate`]. That is
//! the seam a later CLI or kernel binding plugs into; nothing here knows that
//! the current implementation is spectral.
//!
//! [`SurrogateRuntime`] is the part that may not be skipped. It runs the
//! operator, passes the prediction through the [`ConservationGuard`], and
//! audits every step: the total is compared exactly before and after, the
//! correction magnitude is reported as a fraction of the field's range, and the
//! run summary tracks the largest field excursion so a blow-up cannot go
//! unnoticed.

use crate::conservation::{ConservationGuard, Correction};
use crate::field::Field;

/// One step of a coarse-step surrogate.
pub trait Surrogate {
    /// Why a step could not be taken (outside the accepted regime, for example).
    type Error: std::error::Error;

    /// Predicts the next state from `state`.
    fn step(&self, state: &Field) -> Result<Field, Self::Error>;
}

/// Audit of one runtime step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepAudit {
    /// Zero-based step index within the run.
    pub index: usize,
    /// The conservation correction applied.
    pub correction: Correction,
    /// `max |field|` after the corrected step.
    pub max_abs: f64,
}

/// Summary of a multi-step run.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    /// Steps taken.
    pub steps: usize,
    /// Largest `max |field|` over the run, relative to the initial one.
    pub max_abs_ratio: f64,
    /// Largest correction as a percentage of the field's range.
    pub max_shift_percent_of_range: f64,
    /// Largest exact distance between a naive re-sum and the target.
    pub max_field_residual: f64,
    /// Largest conservation drift; exact, so it must be `0.0`.
    pub max_drift: f64,
    /// Per-step audits.
    pub audits: Vec<StepAudit>,
}

/// Runs a [`Surrogate`] and enforces conservation on every step.
#[derive(Clone, Debug)]
pub struct SurrogateRuntime<S> {
    surrogate: S,
    guard: ConservationGuard,
}

impl<S: Surrogate> SurrogateRuntime<S> {
    /// Wraps a surrogate.
    pub fn new(surrogate: S) -> Self {
        Self {
            surrogate,
            guard: ConservationGuard::new(),
        }
    }

    /// The wrapped surrogate.
    pub fn surrogate(&self) -> &S {
        &self.surrogate
    }

    /// Number of steps taken so far.
    pub fn steps(&self) -> usize {
        self.guard.passes()
    }

    /// Takes one conserved step, returning the next state and its audit.
    ///
    /// # Errors
    ///
    /// Propagates the surrogate's own error (e.g. [`crate::regime::RegimeError`])
    /// unchanged; a rejected state never reaches the correction pass.
    pub fn step(&mut self, index: usize, state: &Field) -> Result<(Field, StepAudit), S::Error> {
        let mut predicted = self.surrogate.step(state)?;
        let correction = self.guard.correct(state, &mut predicted);
        let audit = StepAudit {
            index,
            correction,
            max_abs: predicted.max_abs(),
        };
        Ok((predicted, audit))
    }

    /// Runs `steps` conserved steps from `state`, reporting the summary.
    ///
    /// # Errors
    ///
    /// Propagates the surrogate's error from the first rejected state.
    pub fn run(&mut self, state: &Field, steps: usize) -> Result<RunReport, S::Error> {
        let initial = state.max_abs().max(f64::MIN_POSITIVE);
        let mut current = state.clone();
        let mut audits = Vec::with_capacity(steps);
        let mut max_abs_ratio = 0.0_f64;
        for index in 0..steps {
            let (predicted, audit) = self.step(index, &current)?;
            max_abs_ratio = max_abs_ratio.max(audit.max_abs / initial);
            audits.push(audit);
            current = predicted;
        }
        Ok(RunReport {
            steps,
            max_abs_ratio,
            max_shift_percent_of_range: audits
                .iter()
                .map(|a| a.correction.shift_percent_of_range)
                .fold(0.0_f64, f64::max),
            max_field_residual: audits
                .iter()
                .map(|a| a.correction.field_residual.abs())
                .fold(0.0_f64, f64::max),
            max_drift: audits
                .iter()
                .map(|a| a.correction.drift.abs())
                .fold(0.0, f64::max),
            audits,
        })
    }

    /// The state after `steps`, without the report.
    ///
    /// # Errors
    ///
    /// Propagates the surrogate's error from the first rejected state.
    pub fn advance(&mut self, state: &Field, steps: usize) -> Result<Field, S::Error> {
        let mut current = state.clone();
        for index in 0..steps {
            current = self.step(index, &current)?.0;
        }
        Ok(current)
    }
}
