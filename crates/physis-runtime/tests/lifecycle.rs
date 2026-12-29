//! Phase 1 lifecycle acceptance tests for `physis_runtime`.
//!
//! These tests exercise the public session and checkpoint API end to end:
//! a run interrupted by a checkpoint and restart must continue exactly
//! like the same run uninterrupted, a rejected step must leave the
//! accepted session untouched and still usable, and an incompatible
//! checkpoint must be rejected explicitly rather than resumed silently.

use physis_runtime::{
    Checkpoint, CheckpointError, FORMAT_VERSION, PendingEvent, Session, SimpleRng, StepError,
    Stepper,
};

/// Name of the single field under which the `Vec<f64>` state is stored.
const STATE_FIELD: &str = "state";

fn state_fields(state: &[f64]) -> Vec<(String, Vec<f64>)> {
    vec![(STATE_FIELD.to_string(), state.to_vec())]
}

fn rebuild_state(cp: &Checkpoint) -> Result<Vec<f64>, CheckpointError> {
    cp.fields
        .iter()
        .find(|(name, _)| name == STATE_FIELD)
        .map(|(_, values)| values.clone())
        .ok_or_else(|| CheckpointError::Malformed(format!("missing {STATE_FIELD} field")))
}

fn round_trip(cp: &Checkpoint) -> Checkpoint {
    let parsed = Checkpoint::from_json(&cp.to_json()).expect("checkpoint JSON must round-trip");
    assert_eq!(parsed, *cp);
    parsed
}

fn assert_total(state: &[f64], expected: f64) {
    let total: f64 = state.iter().sum();
    assert!(
        (total - expected).abs() < 1e-12,
        "total {total} differs from {expected} by more than 1e-12"
    );
}

/// Exponential decay `y *= exp(-dt)`, applied to every component.
struct DecayStepper;

impl Stepper<Vec<f64>> for DecayStepper {
    fn solver_id(&self) -> &str {
        "decay"
    }

    fn stable_dt(&self, _state: &Vec<f64>) -> f64 {
        0.1
    }

    fn advance(
        &self,
        state: &mut Vec<f64>,
        dt: f64,
        _rng: &mut SimpleRng,
    ) -> Result<(), StepError> {
        let factor = (-dt).exp();
        for value in state.iter_mut() {
            *value *= factor;
        }
        Ok(())
    }
}

/// Two-box exchange: `flow = 3 * dt * (b - a)` moves mass from the
/// richer box to the poorer one, so `a + b` is conserved.
struct ExchangeStepper;

impl Stepper<Vec<f64>> for ExchangeStepper {
    fn solver_id(&self) -> &str {
        "two-box-exchange"
    }

    fn stable_dt(&self, _state: &Vec<f64>) -> f64 {
        0.1
    }

    fn advance(
        &self,
        state: &mut Vec<f64>,
        dt: f64,
        _rng: &mut SimpleRng,
    ) -> Result<(), StepError> {
        assert_eq!(state.len(), 2, "exchange state must hold exactly two boxes");
        let flow = 3.0 * dt * (state[1] - state[0]);
        state[0] += flow;
        state[1] -= flow;
        Ok(())
    }
}

/// Stepper that draws from the RNG first and then rejects any `dt`
/// above 0.05, after mutating the trial state. A correct session must
/// discard both the mutation and the RNG draw.
struct RejectingStepper;

impl Stepper<Vec<f64>> for RejectingStepper {
    fn solver_id(&self) -> &str {
        "rejecting-stepper"
    }

    fn stable_dt(&self, _state: &Vec<f64>) -> f64 {
        0.05
    }

    fn advance(&self, state: &mut Vec<f64>, dt: f64, rng: &mut SimpleRng) -> Result<(), StepError> {
        let _drawn = rng.next_f64();
        if dt > 0.05 {
            state[0] += 999.0;
            return Err(StepError::Rejected(format!("dt {dt} exceeds limit 0.05")));
        }
        state[0] += dt;
        Ok(())
    }
}

/// Stochastic stepper: every step consumes one RNG draw.
struct StochasticStepper;

impl Stepper<Vec<f64>> for StochasticStepper {
    fn solver_id(&self) -> &str {
        "stochastic"
    }

    fn stable_dt(&self, _state: &Vec<f64>) -> f64 {
        0.1
    }

    fn advance(&self, state: &mut Vec<f64>, dt: f64, rng: &mut SimpleRng) -> Result<(), StepError> {
        state[0] += rng.next_f64() * dt;
        Ok(())
    }
}

#[test]
fn interrupted_equals_uninterrupted_decay() {
    let stepper = DecayStepper;

    let mut uninterrupted = Session::new(vec![1.0], 42);
    for _ in 0..10 {
        uninterrupted
            .step(&stepper, 0.1)
            .expect("uninterrupted decay step must succeed");
    }

    let mut interrupted = Session::new(vec![1.0], 42);
    for _ in 0..5 {
        interrupted
            .step(&stepper, 0.1)
            .expect("interrupted decay step must succeed");
    }
    let cp = interrupted.checkpoint(stepper.solver_id(), state_fields(interrupted.state()));
    assert_eq!(cp.step, 5);
    assert_eq!(cp.solver_id, "decay");
    let restored_cp = round_trip(&cp);

    let mut restored = Session::restore(&stepper, &restored_cp, rebuild_state)
        .expect("decay checkpoint must restore");
    assert_eq!(restored.step_count(), 5);
    assert_eq!(restored.state(), interrupted.state());
    assert_eq!(restored.time(), interrupted.time());
    assert_eq!(restored.rng_state(), interrupted.rng_state());

    for _ in 0..5 {
        restored
            .step(&stepper, 0.1)
            .expect("restored decay step must succeed");
    }

    assert_eq!(restored.state(), uninterrupted.state());
    assert_eq!(restored.step_count(), uninterrupted.step_count());
    assert_eq!(restored.step_count(), 10);
    assert_eq!(restored.time(), uninterrupted.time());
    assert_eq!(restored.rng_state(), uninterrupted.rng_state());

    let analytic = (-1.0f64).exp();
    let value = restored.state()[0];
    assert!(
        (value - analytic).abs() < 1e-12,
        "decay after 10 steps of 0.1 is {value}, analytic exp(-1) is {analytic}"
    );
}

#[test]
fn restart_at_exchange_boundary_conserves_total() {
    let stepper = ExchangeStepper;
    let initial = vec![0.0, 4.0];
    let total = 4.0;

    let mut uninterrupted = Session::new(initial.clone(), 42);
    for _ in 0..20 {
        uninterrupted
            .step(&stepper, 0.1)
            .expect("uninterrupted exchange step must succeed");
        assert_total(uninterrupted.state(), total);
    }

    let mut interrupted = Session::new(initial.clone(), 42);
    for _ in 0..7 {
        interrupted
            .step(&stepper, 0.1)
            .expect("interrupted exchange step must succeed");
        assert_total(interrupted.state(), total);
    }
    let cp = interrupted.checkpoint(stepper.solver_id(), state_fields(interrupted.state()));
    assert_eq!(cp.step, 7);
    let restored_cp = round_trip(&cp);

    let mut restored = Session::restore(&stepper, &restored_cp, rebuild_state)
        .expect("exchange checkpoint must restore");
    assert_eq!(restored.step_count(), 7);
    assert_total(restored.state(), total);

    for _ in 0..13 {
        restored
            .step(&stepper, 0.1)
            .expect("restored exchange step must succeed");
        assert_total(restored.state(), total);
    }

    assert_eq!(restored.state(), uninterrupted.state());
    assert_eq!(restored.step_count(), uninterrupted.step_count());
    assert_eq!(restored.step_count(), 20);
    assert_eq!(restored.time(), uninterrupted.time());
    assert_eq!(restored.rng_state(), uninterrupted.rng_state());
    assert_total(restored.state(), total);
}

#[test]
fn rejected_step_leaves_accepted_state_usable() {
    let stepper = RejectingStepper;
    let mut session = Session::new(vec![1.0], 7);
    session
        .step(&stepper, 0.02)
        .expect("first valid step must succeed");
    session
        .step(&stepper, 0.02)
        .expect("second valid step must succeed");

    let state_before = session.state().clone();
    let step_before = session.step_count();
    let time_before = session.time();
    let rng_before = session.rng_state();

    let err = session
        .step(&stepper, 0.1)
        .expect_err("dt 0.1 above the 0.05 limit must be rejected");
    assert!(matches!(err, StepError::Rejected(_)), "got {err:?}");
    assert_eq!(session.state(), &state_before);
    assert_eq!(session.step_count(), step_before);
    assert_eq!(session.time(), time_before);
    assert_eq!(session.rng_state(), rng_before);

    session
        .step(&stepper, 0.05)
        .expect("valid step after rejection must succeed");
    assert_eq!(session.step_count(), step_before + 1);
    assert_eq!(session.state()[0], state_before[0] + 0.05);
    assert_eq!(session.time(), time_before + 0.05);
    assert_ne!(session.rng_state(), rng_before);
}

#[test]
fn rng_stream_survives_restart() {
    let stepper = StochasticStepper;
    let seed = 2024;

    let mut uninterrupted = Session::new(vec![0.0], seed);
    for _ in 0..9 {
        uninterrupted
            .step(&stepper, 0.1)
            .expect("uninterrupted stochastic step must succeed");
    }

    let mut interrupted = Session::new(vec![0.0], seed);
    for _ in 0..4 {
        interrupted
            .step(&stepper, 0.1)
            .expect("interrupted stochastic step must succeed");
    }
    let cp = interrupted.checkpoint(stepper.solver_id(), state_fields(interrupted.state()));
    assert_eq!(cp.step, 4);
    let restored_cp = round_trip(&cp);

    let mut restored = Session::restore(&stepper, &restored_cp, rebuild_state)
        .expect("stochastic checkpoint must restore");
    assert_eq!(restored.step_count(), 4);
    assert_eq!(restored.rng_state(), restored_cp.rng_state);
    assert_eq!(restored.rng_state(), interrupted.rng_state());

    for _ in 0..5 {
        restored
            .step(&stepper, 0.1)
            .expect("restored stochastic step must succeed");
    }

    assert_eq!(restored.state(), uninterrupted.state());
    assert_eq!(restored.step_count(), uninterrupted.step_count());
    assert_eq!(restored.step_count(), 9);
    assert_eq!(restored.time(), uninterrupted.time());
    assert_eq!(restored.rng_state(), uninterrupted.rng_state());
    assert_ne!(restored.rng_state(), SimpleRng::new(seed).state());
}

#[test]
fn incompatible_restart_rejected() {
    let cp = Checkpoint::new(
        "decay",
        3,
        0.3,
        vec![(STATE_FIELD.to_string(), vec![0.74])],
        42,
        Vec::new(),
    );
    assert_eq!(cp.format_version, FORMAT_VERSION);
    assert_eq!(cp.check_compatible("decay"), Ok(()));

    assert_eq!(
        cp.check_compatible("other-solver"),
        Err(CheckpointError::SolverMismatch {
            expected: "other-solver".to_string(),
            found: "decay".to_string(),
        })
    );

    let wrong_stepper = ExchangeStepper;
    let restore_err = Session::restore(&wrong_stepper, &cp, rebuild_state)
        .err()
        .expect("restore with the wrong solver must fail");
    assert_eq!(
        restore_err,
        CheckpointError::SolverMismatch {
            expected: "two-box-exchange".to_string(),
            found: "decay".to_string(),
        }
    );

    let mut future = cp.clone();
    future.format_version = 99;
    let future_json = future.to_json();
    assert!(
        future_json.contains(":99,"),
        "expected format_version 99 in JSON: {future_json}"
    );
    assert_eq!(
        Checkpoint::from_json(&future_json),
        Err(CheckpointError::UnsupportedVersion(99))
    );

    let garbage_err =
        Checkpoint::from_json("this is not a checkpoint").expect_err("garbage input must fail");
    assert!(
        matches!(garbage_err, CheckpointError::Malformed(_)),
        "got {garbage_err:?}"
    );
}

#[test]
fn pending_events_survive_checkpoint() {
    let stepper = DecayStepper;
    let mut session = Session::new(vec![1.0], 5);
    let event = PendingEvent {
        time: 0.25,
        kind: "swap".to_string(),
    };
    session.schedule(event.clone());
    session
        .step(&stepper, 0.1)
        .expect("decay step before checkpoint must succeed");
    assert!(session.pending_events().contains(&event));

    let cp = session.checkpoint(stepper.solver_id(), state_fields(session.state()));
    assert_eq!(cp.pending_events, vec![event.clone()]);
    let restored_cp = round_trip(&cp);
    assert_eq!(restored_cp.pending_events, vec![event.clone()]);

    let restored = Session::restore(&stepper, &restored_cp, rebuild_state)
        .expect("checkpoint with pending event must restore");
    assert_eq!(restored.step_count(), session.step_count());
    assert_eq!(restored.time(), session.time());
    assert_eq!(
        restored.pending_events(),
        restored_cp.pending_events.as_slice()
    );
    assert!(
        restored.pending_events().contains(&event),
        "restored pending events {:?} must contain {event:?}",
        restored.pending_events()
    );
}
