//! Simulation session lifecycle: a [`Session`] owns the accepted state,
//! the step clock, a deterministic RNG stream and pending events, and
//! drives a [`Stepper`] one step at a time.
//!
//! # Rollback guarantee
//!
//! [`Session::step`] never mutates the accepted state in place. It clones
//! the accepted state into a candidate, snapshots the RNG state, and lets
//! the stepper advance the candidate. Only on success are the candidate,
//! the incremented step count and the advanced clock committed. If the
//! stepper rejects the step (returns [`StepError`]), the candidate is
//! dropped, the RNG is restored from the snapshot (even if the stepper
//! consumed random numbers before failing), and the accepted state, step
//! count, time and pending events are exactly as they were before the
//! call. A rejected step therefore leaves the session fully usable: the
//! caller may retry with a smaller `dt` and observe the same RNG stream
//! as if the failed attempt had never happened.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

use crate::checkpoint::{Checkpoint, CheckpointError, PendingEvent};

/// The shared deterministic generator. Defined in `physis-core` and
/// re-exported here so `physis_runtime::SimpleRng` (and
/// `physis_runtime::session::SimpleRng`) remain the identical type used
/// across crates; state bytes are unchanged by the move.
pub use physis_core::SimpleRng;

/// Why a single step was rejected. A rejection never partially applies:
/// see the module-level rollback guarantee on [`Session::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// The stepper refused this step (for example `dt` exceeds its
    /// stability limit). Carries a human-readable reason.
    Rejected(String),
    /// The stepper detected a non-finite value (NaN or infinite) in the
    /// state it was asked to advance or produced.
    NonFiniteState,
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::Rejected(reason) => write!(f, "step rejected: {reason}"),
            StepError::NonFiniteState => write!(f, "non-finite state"),
        }
    }
}

impl Error for StepError {}

/// A solver that can advance a state `S` by one step.
///
/// Implementations must be pure with respect to `state` on failure: the
/// [`Session`] already protects the accepted state by advancing a clone
/// and discarding it on error, but a stepper should still report failure
/// via [`StepError`] rather than silently accepting an invalid step.
pub trait Stepper<S> {
    /// Stable identifier for this solver, recorded in checkpoints and
    /// checked on restore so a checkpoint is never resumed by a
    /// different solver than the one that produced it.
    fn solver_id(&self) -> &str;

    /// The largest step size this solver considers stable for `state`.
    /// This is advisory: [`Session::step`] takes an explicit `dt` and
    /// leaves enforcement to the stepper's `advance`.
    fn stable_dt(&self, state: &S) -> f64;

    /// Advances `state` by `dt`, consuming randomness from `rng` as
    /// needed. On `Err` the session discards `state` and restores `rng`,
    /// so partial mutation before returning the error is harmless.
    fn advance(&self, state: &mut S, dt: f64, rng: &mut SimpleRng) -> Result<(), StepError>;
}

/// One simulation session: accepted state plus step clock, RNG stream
/// and pending events.
///
/// The session is deliberately solver-agnostic. A [`Stepper`] is passed
/// to each [`step`](Self::step) / [`restore`](Self::restore) call, and
/// solver identity is only bound at checkpoint time (via the
/// `solver_id` handed to [`checkpoint`](Self::checkpoint)) and checked
/// again on [`restore`](Self::restore).
pub struct Session<S> {
    accepted: S,
    step: u64,
    time: f64,
    rng: SimpleRng,
    pending: Vec<PendingEvent>,
}

impl<S: Clone> Session<S> {
    /// Starts a new session at step 0 and time 0 with `initial` as the
    /// accepted state and an RNG seeded from `rng_seed` (0 is remapped;
    /// see [`SimpleRng::new`]).
    pub fn new(initial: S, rng_seed: u64) -> Self {
        Self {
            accepted: initial,
            step: 0,
            time: 0.0,
            rng: SimpleRng::new(rng_seed),
            pending: Vec::new(),
        }
    }

    /// The last accepted state. This is never a partially advanced
    /// candidate from a rejected step.
    pub fn state(&self) -> &S {
        &self.accepted
    }

    /// Number of successfully committed steps.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Simulated time: the sum of the `dt` of every committed step.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Reconciles the session clock with a time carried by the committed
    /// state itself.
    ///
    /// [`step`](Self::step) advances this clock by the caller-supplied
    /// `dt`, which is the right model for steppers whose step size is
    /// chosen by the caller. Steppers that choose their own internal
    /// step size (and carry the authoritative clock in the state, as
    /// `physis_runtime::equations::EquationState` does) instead advance
    /// the state by the size they actually took, so the naive
    /// `time += dt` mirror can differ from the state clock by rounding
    /// (the equations runtime advances its clock with compensated
    /// summation). Drivers for such steppers call `sync_clock` with the
    /// committed state's time immediately after each successful step,
    /// keeping checkpoint times and due-event checks exact. The
    /// supplied time must come from the last committed state; syncing
    /// to any other value breaks the session invariants.
    pub fn sync_clock(&mut self, time: f64) {
        self.time = time;
    }

    /// Current RNG state, as stored in checkpoints.
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    /// Attempts one step of size `dt` with `stepper`.
    ///
    /// Rollback guarantee: the accepted state is cloned into a candidate
    /// and only that candidate is advanced. On success the candidate is
    /// committed, the step count increments by one and the clock advances
    /// by `dt`. On failure (`Err` from the stepper) the candidate is
    /// dropped, the RNG stream is restored to its pre-step snapshot, and
    /// the accepted state, step count, time and pending events are left
    /// completely unchanged, so the session stays usable for a retry.
    pub fn step(&mut self, stepper: &dyn Stepper<S>, dt: f64) -> Result<(), StepError> {
        let rng_snapshot = self.rng;
        let mut candidate = self.accepted.clone();
        match stepper.advance(&mut candidate, dt, &mut self.rng) {
            Ok(()) => {
                self.accepted = candidate;
                self.step += 1;
                self.time += dt;
                Ok(())
            }
            Err(err) => {
                self.rng = rng_snapshot;
                Err(err)
            }
        }
    }

    /// Schedules `event` for [`take_due_events`](Self::take_due_events).
    /// Events are stored in insertion order until taken.
    pub fn schedule(&mut self, event: PendingEvent) {
        self.pending.push(event);
    }

    /// All pending (not yet taken) events, in insertion order.
    pub fn pending_events(&self) -> &[PendingEvent] {
        &self.pending
    }

    /// Removes and returns every pending event whose `time` is less than
    /// or equal to the session clock, sorted ascending by `time`
    /// (insertion order is preserved between events at equal times).
    /// Events in the future stay pending.
    pub fn take_due_events(&mut self) -> Vec<PendingEvent> {
        let mut due = Vec::new();
        let mut remaining = Vec::with_capacity(self.pending.len());
        for event in std::mem::take(&mut self.pending) {
            if event.time <= self.time {
                due.push(event);
            } else {
                remaining.push(event);
            }
        }
        self.pending = remaining;
        due.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(Ordering::Equal));
        due
    }

    /// Captures a [`Checkpoint`] of this session: current step, time, RNG
    /// state and a clone of the pending events, plus the caller-supplied
    /// solver `fields` and `solver_id`. The session itself is borrowing,
    /// not consuming: stepping may continue after checkpointing.
    pub fn checkpoint(&self, solver_id: &str, fields: Vec<(String, Vec<f64>)>) -> Checkpoint {
        Checkpoint::new(
            solver_id.to_owned(),
            self.step,
            self.time,
            fields,
            self.rng.state(),
            self.pending.clone(),
        )
    }

    /// Rebuilds a session from a checkpoint previously produced by
    /// [`checkpoint`](Self::checkpoint).
    ///
    /// Compatibility is checked first: if `cp` was not produced by
    /// `stepper`'s solver (or uses an unsupported format version), this
    /// returns the [`CheckpointError`] from
    /// [`Checkpoint::check_compatible`] *without* calling `rebuild`. Only
    /// then is `rebuild` invoked to reconstruct the solver state from
    /// the checkpoint fields. The restored session resumes at the
    /// checkpointed step/time with the RNG restored from `rng_state`
    /// (so the random stream continues exactly where it left off) and
    /// the pending events cloned from the checkpoint.
    pub fn restore(
        stepper: &dyn Stepper<S>,
        cp: &Checkpoint,
        rebuild: impl FnOnce(&Checkpoint) -> Result<S, CheckpointError>,
    ) -> Result<Self, CheckpointError> {
        cp.check_compatible(stepper.solver_id())?;
        let state = rebuild(cp)?;
        Ok(Self {
            accepted: state,
            step: cp.step,
            time: cp.time,
            rng: SimpleRng::from_state(cp.rng_state),
            pending: cp.pending_events.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Tiny test solver: exponential decay `y *= exp(-dt)` on a vector,
    /// rejecting any `dt` above `max_dt` *after* consuming an RNG draw,
    /// so tests can prove a failed step rolls the RNG back too.
    struct DecayStepper {
        max_dt: f64,
    }

    impl Stepper<Vec<f64>> for DecayStepper {
        fn solver_id(&self) -> &str {
            "decay-test"
        }

        fn stable_dt(&self, _state: &Vec<f64>) -> f64 {
            self.max_dt
        }

        fn advance(
            &self,
            state: &mut Vec<f64>,
            dt: f64,
            rng: &mut SimpleRng,
        ) -> Result<(), StepError> {
            // Always consume randomness first: a rejection after this
            // point must not leak the consumption into the session RNG.
            let _ = rng.next_u64();
            if dt > self.max_dt {
                state.iter_mut().for_each(|v| *v = f64::NAN);
                return Err(StepError::Rejected(format!(
                    "dt {dt} exceeds stability limit {}",
                    self.max_dt
                )));
            }
            let decay = (-dt).exp();
            for value in state.iter_mut() {
                *value *= decay;
            }
            Ok(())
        }
    }

    fn event(time: f64) -> PendingEvent {
        PendingEvent {
            time,
            kind: "test".to_owned(),
        }
    }

    #[test]
    fn successful_step_commits_and_advances_clock() {
        let stepper = DecayStepper { max_dt: 1.0 };
        let mut session = Session::new(vec![1.0, 2.0], 42);

        session.step(&stepper, 0.5).expect("step should succeed");

        let decay = (-0.5f64).exp();
        assert_eq!(session.state(), &vec![decay, 2.0 * decay]);
        assert_eq!(session.step_count(), 1);
        assert_eq!(session.time(), 0.5);
    }

    #[test]
    fn failed_step_leaves_state_step_time_and_rng_unchanged() {
        let stepper = DecayStepper { max_dt: 1.0 };
        // Control: two good steps, no failure in between.
        let mut control = Session::new(vec![1.0], 7);
        control.step(&stepper, 0.25).unwrap();
        control.step(&stepper, 0.25).unwrap();

        // Subject: one good step, a rejected oversized step, then the
        // same second good step. The rejection must be invisible.
        let mut subject = Session::new(vec![1.0], 7);
        subject.step(&stepper, 0.25).unwrap();
        let state_before = subject.state().clone();
        let step_before = subject.step_count();
        let time_before = subject.time();
        let rng_before = subject.rng_state();

        let err = subject
            .step(&stepper, 2.0)
            .expect_err("oversized dt must be rejected");
        assert!(matches!(err, StepError::Rejected(_)), "got {err:?}");
        assert_eq!(subject.state(), &state_before);
        assert_eq!(subject.step_count(), step_before);
        assert_eq!(subject.time(), time_before);
        assert_eq!(subject.rng_state(), rng_before);

        // The session is still usable, and the retried step lands exactly
        // where the control (which never failed) lands: state, clock and
        // RNG stream all match.
        subject.step(&stepper, 0.25).unwrap();
        assert_eq!(subject.state(), control.state());
        assert_eq!(subject.step_count(), control.step_count());
        assert_eq!(subject.time(), control.time());
        assert_eq!(subject.rng_state(), control.rng_state());
    }

    #[test]
    fn step_error_display_and_error() {
        let rejected = StepError::Rejected("dt too large".to_owned());
        assert!(rejected.to_string().contains("dt too large"));
        assert_eq!(StepError::NonFiniteState.to_string(), "non-finite state");
        let _: &dyn Error = &rejected;
    }

    #[test]
    fn take_due_events_returns_due_sorted_and_keeps_future() {
        let stepper = DecayStepper { max_dt: 1.0 };
        let mut session = Session::new(vec![1.0], 3);
        session.step(&stepper, 0.25).unwrap(); // clock now 0.25

        for t in [0.2, 0.3, 0.05, 0.25, 0.1] {
            session.schedule(event(t));
        }

        let due = session.take_due_events();
        let due_times: Vec<f64> = due.iter().map(|e| e.time).collect();
        assert_eq!(due_times, vec![0.05, 0.1, 0.2, 0.25]);

        let remaining: Vec<f64> = session.pending_events().iter().map(|e| e.time).collect();
        assert_eq!(remaining, vec![0.3]);

        // Nothing else is due at the same clock without new events.
        assert!(session.take_due_events().is_empty());
    }

    #[test]
    fn rng_same_seed_same_sequence() {
        let mut a = SimpleRng::new(42);
        let mut b = SimpleRng::new(42);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);

        let mut c = SimpleRng::new(43);
        let seq_c: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn rng_zero_seed_is_remapped() {
        assert_eq!(SimpleRng::new(0).state(), 0x9E37_79B9_7F4A_7C15);
        assert_eq!(SimpleRng::from_state(0).state(), 0x9E37_79B9_7F4A_7C15);
        // And the remapped generator is not stuck at a constant.
        let mut rng = SimpleRng::new(0);
        assert_ne!(rng.next_u64(), rng.next_u64());
    }

    #[test]
    fn rng_state_restore_continues_identically() {
        let mut rng = SimpleRng::new(1234);
        for _ in 0..3 {
            let _ = rng.next_u64();
        }
        let snapshot = rng.state();
        let expected: Vec<u64> = (0..5).map(|_| rng.next_u64()).collect();

        let mut restored = SimpleRng::from_state(snapshot);
        let replayed: Vec<u64> = (0..5).map(|_| restored.next_u64()).collect();
        assert_eq!(restored.state(), rng.state());
        assert_eq!(expected, replayed);
    }

    #[test]
    fn rng_next_f64_stays_in_unit_interval() {
        let mut rng = SimpleRng::new(99);
        for _ in 0..10_000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "next_f64 out of [0,1): {v}");
        }
    }

    #[test]
    fn restore_rejects_solver_mismatch_before_rebuild() {
        let stepper = DecayStepper { max_dt: 1.0 };
        let other = Session::new(vec![1.0], 5);
        let cp = other.checkpoint("some-other-solver", vec![("y".to_owned(), vec![1.0])]);

        let rebuild_called = Cell::new(false);
        let result = Session::restore(&stepper, &cp, |cp| {
            rebuild_called.set(true);
            Ok(cp.fields[0].1.clone())
        });
        assert!(result.is_err(), "mismatched solver must be rejected");
        assert!(!rebuild_called.get(), "rebuild must not run on mismatch");
    }

    #[test]
    fn restore_round_trip_preserves_session() {
        let stepper = DecayStepper { max_dt: 1.0 };
        let mut session = Session::new(vec![1.0, 2.0], 11);
        session.step(&stepper, 0.5).unwrap();
        session.schedule(event(10.0));
        let cp = session.checkpoint(
            "decay-test",
            vec![("y".to_owned(), session.state().clone())],
        );

        let mut restored = Session::restore(&stepper, &cp, |cp| Ok(cp.fields[0].1.clone()))
            .expect("matching solver restores");

        assert_eq!(restored.state(), session.state());
        assert_eq!(restored.step_count(), cp.step);
        assert_eq!(restored.time(), cp.time);
        assert_eq!(restored.rng_state(), cp.rng_state);
        assert_eq!(restored.pending_events().len(), 1);
        assert_eq!(restored.pending_events()[0].time, 10.0);

        // Both sessions continue identically from the checkpoint point.
        session.step(&stepper, 0.25).unwrap();
        restored.step(&stepper, 0.25).unwrap();
        assert_eq!(restored.state(), session.state());
        assert_eq!(restored.rng_state(), session.rng_state());
        assert_eq!(restored.time(), session.time());
    }
}
