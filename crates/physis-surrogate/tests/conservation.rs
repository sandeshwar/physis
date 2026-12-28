//! The conservation bound: the audited residual must be bitwise zero, not small.

use physis_surrogate::data::{Rng, smooth_field};
use physis_surrogate::runtime::SurrogateRuntime;
use physis_surrogate::train::{TrainConfig, standard_setup};
use physis_surrogate::{ConservationGuard, ExactSum, Field};

fn field(seed: u64, nx: usize, ny: usize) -> Field {
    let mut rng = Rng::new(seed);
    smooth_field(nx, ny, 4, &mut rng)
}

#[test]
fn exact_sum_recovers_cancelled_terms() {
    let mut sum = ExactSum::new();
    sum.add(1.0e16);
    sum.add(1.0);
    sum.add(-1.0e16);
    assert_eq!(sum.value(), 1.0);

    // 1024 copies of a value whose naive sum drifts.
    let mut drifting = 0.0;
    let mut exact = ExactSum::new();
    for _ in 0..1024 {
        drifting += 0.1;
        exact.add(0.1);
    }
    assert_ne!(drifting, 102.4);
    assert_eq!(exact.value(), 102.4);
}

#[test]
fn the_ledger_closes_to_the_last_bit() {
    let before = field(21, 32, 32);
    let mut predicted = field(22, 32, 32);
    predicted.shift(-3.0e-6);
    let mut guard = ConservationGuard::new();
    let correction = guard.correct(&before, &mut predicted);

    assert_eq!(correction.drift, 0.0);
    assert_eq!(correction.drift.to_bits(), 0.0_f64.to_bits());
    assert!(correction.defect.abs() > 0.0);
    // The fix-up is a rounding-scale change, not a physical one.
    assert!(correction.shift_percent_of_range < 1.0e-2);
    // A naive re-sum is not zero, which is exactly why the ledger exists.
    assert!(correction.field_residual.abs() < 1.0e-12);

    let after = ExactSum::of_field(&predicted);
    let difference = after.difference(&ExactSum::of_field(&before));
    assert_eq!(difference.value(), -correction.field_residual);
}

#[test]
fn a_uniform_shift_corrects_a_uniform_defect() {
    let before = field(23, 32, 32);
    let mut predicted = before.clone();
    predicted.shift(1.0e-4);
    let mut guard = ConservationGuard::new();
    let correction = guard.correct(&before, &mut predicted);
    assert!((correction.shift + 1.0e-4).abs() < 1.0e-12);
    assert_eq!(correction.drift, 0.0);
    assert!(predicted.distance(&before) < 1.0e-12);
}

#[test]
fn two_hundred_runtime_steps_keep_drift_at_zero() {
    let setup = standard_setup(&TrainConfig::default()).unwrap();
    let state = setup.dataset.held_out[0].input.clone();
    let mut runtime = SurrogateRuntime::new(setup.operator.clone());
    let report = runtime.run(&state, 200).unwrap();

    assert_eq!(report.steps, 200);
    assert_eq!(report.max_drift, 0.0);
    assert!(report.audits.iter().all(|a| a.correction.drift == 0.0));
    assert!(report.max_field_residual < 1.0e-12);
    assert!(report.max_shift_percent_of_range < 0.01);
    // The stored field's own exact sum stays within the fix-up's rounding
    // residue (a few ulps per cell); the ledger is what closes it to zero.
    let first = ExactSum::of_field(&state).value();
    let mut last = state.clone();
    for _ in 0..200 {
        last = runtime.step(0, &last).unwrap().0;
    }
    let drift = (ExactSum::of_field(&last).value() - first).abs();
    assert!(
        drift < 1.0e-12,
        "field re-sum drift after 200 steps: {drift:e}"
    );
}

#[test]
fn uniform_field_shift_percent_is_zero() {
    let before = Field::from_values(4, 4, vec![1.0; 16]).unwrap();
    let mut predicted = Field::from_values(4, 4, vec![2.0; 16]).unwrap();
    let mut guard = ConservationGuard::new();
    let correction = guard.correct(&before, &mut predicted);
    assert_eq!(correction.shift_percent_of_range, 0.0);
    assert_eq!(correction.drift, 0.0);
}
