//! The precondition check is the "speed of sound" of the claim: outside the
//! training regime the operator returns an error instead of a prediction.

use physis_surrogate::data::{Rng, smooth_field};
use physis_surrogate::regime::RegimeError;
use physis_surrogate::spectral::{SpectralBasis, SpectralOperator};
use physis_surrogate::{Field, Regime, Surrogate};

fn operator() -> SpectralOperator {
    let basis = SpectralBasis::new(16, 16, 4).unwrap();
    SpectralOperator::new(basis, Regime::standard(16, 16, 4))
}

#[test]
fn a_smooth_in_band_field_is_accepted() {
    let operator = operator();
    let mut rng = Rng::new(31);
    let field = smooth_field(16, 16, 4, &mut rng);
    assert!(operator.step(&field).is_ok());
}

#[test]
fn the_wrong_lattice_is_rejected() {
    let operator = operator();
    let mut rng = Rng::new(32);
    let field = smooth_field(8, 8, 3, &mut rng);
    match operator.step(&field) {
        Err(RegimeError::GridMismatch { expected, found }) => {
            assert_eq!(expected, (16, 16));
            assert_eq!(found, (8, 8));
        }
        other => panic!("expected a grid mismatch, got {other:?}"),
    }
}

#[test]
fn non_finite_values_are_rejected() {
    let operator = operator();
    let mut rng = Rng::new(33);
    let mut field = smooth_field(16, 16, 4, &mut rng);
    field.set(3, 4, f64::NAN);
    assert_eq!(operator.step(&field), Err(RegimeError::NonFinite));
}

#[test]
fn amplitudes_outside_the_training_band_are_rejected() {
    let operator = operator();
    let mut rng = Rng::new(34);
    let mut field = smooth_field(16, 16, 4, &mut rng);
    for value in field.values_mut() {
        *value *= 3.0;
    }
    match operator.step(&field) {
        Err(RegimeError::OutOfAmplitude { band, .. }) => assert_eq!(band, (0.5, 1.5)),
        other => panic!("expected an amplitude rejection, got {other:?}"),
    }
}

#[test]
fn rough_fields_are_rejected() {
    let operator = operator();
    let mut rng = Rng::new(35);
    let base = smooth_field(16, 16, 4, &mut rng);
    let mut rough = base.clone();
    // A checkerboard is the roughest thing the lattice can carry and is entirely
    // above the retained band.
    for j in 0..16 {
        for i in 0..16 {
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            rough.set(i, j, 1.0 + 0.2 * sign);
        }
    }
    match operator.step(&rough) {
        Err(RegimeError::TooRough {
            tail_fraction,
            limit,
        }) => {
            assert!(tail_fraction > limit, "{tail_fraction} vs {limit}");
            assert!(tail_fraction > 0.01);
        }
        other => panic!("expected a smoothness rejection, got {other:?}"),
    }
}

#[test]
fn the_regime_is_wide_enough_for_every_training_field() {
    let operator = operator();
    let mut rng = Rng::new(36);
    for _ in 0..16 {
        let field: Field = smooth_field(16, 16, 4, &mut rng);
        assert!(operator.step(&field).is_ok());
    }
}
