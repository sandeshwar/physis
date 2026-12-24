//! The composable 3D interface and the conservation-audited runtime.
//!
//! This mirrors [`crate::runtime`] for [`Field3D`]: a [`Surrogate3D`] maps one
//! 3D state to the next, and [`SurrogateRuntime3D`] wraps it with the same
//! [`ConservationGuard`] ledger and per-step audit. On a periodic cube nothing
//! crosses the boundary, so the conserved total is unchanged and the guard's
//! exact expansion closes every step to bitwise zero.

use crate::conservation::ConservationGuard;
use crate::field3d::Field3D;
use crate::runtime::{RunReport, StepAudit};

/// One step of a coarse-step 3D surrogate.
pub trait Surrogate3D {
    /// Why a step could not be taken (outside the accepted regime, for example).
    type Error: std::error::Error;

    /// Predicts the next state from `state`.
    fn step(&self, state: &Field3D) -> Result<Field3D, Self::Error>;
}

/// Runs a [`Surrogate3D`] and enforces conservation on every step.
#[derive(Clone, Debug)]
pub struct SurrogateRuntime3D<S> {
    surrogate: S,
    guard: ConservationGuard,
}

impl<S: Surrogate3D> SurrogateRuntime3D<S> {
    /// Wraps a 3D surrogate.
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
    /// Propagates the surrogate's own error (e.g. [`crate::regime3d::RegimeError3D`])
    /// unchanged; a rejected state never reaches the correction pass.
    pub fn step(
        &mut self,
        index: usize,
        state: &Field3D,
    ) -> Result<(Field3D, StepAudit), S::Error> {
        let mut predicted = self.surrogate.step(state)?;
        let correction = self.guard.correct_3d(state, &mut predicted);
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
    pub fn run(&mut self, state: &Field3D, steps: usize) -> Result<RunReport, S::Error> {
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
            max_shift_percent_of_range: largest(&audits, |audit| {
                audit.correction.shift_percent_of_range
            }),
            max_field_residual: largest(&audits, |audit| audit.correction.field_residual.abs()),
            max_drift: largest(&audits, |audit| audit.correction.drift.abs()),
            audits,
        })
    }

    /// The state after `steps`, without the report.
    ///
    /// # Errors
    ///
    /// Propagates the surrogate's error from the first rejected state.
    pub fn advance(&mut self, state: &Field3D, steps: usize) -> Result<Field3D, S::Error> {
        let mut current = state.clone();
        for index in 0..steps {
            current = self.step(index, &current)?.0;
        }
        Ok(current)
    }
}

fn largest(audits: &[StepAudit], value: impl Fn(&StepAudit) -> f64) -> f64 {
    audits.iter().map(value).fold(0.0, f64::max)
}
