//! The precondition check is the "speed of sound" of the claim: outside the
//! training regime the operator returns an error instead of a prediction.

use physis_surrogate::data::{Rng, smooth_field};
use physis_surrogate::regime::RegimeError;
use physis_surrogate::spectral::{SpectralBasis, SpectralOperator};
use physis_surrogate::{
    AdvectionTrainConfig, Dataset, Dataset3D, Field, Field3D, FourierBasis3D, Regime, Regime3D,
    Solver, Solver3D, Surrogate, advection_setup, advection_setup_3d,
};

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

#[test]
fn regime_rejects_a_basis_on_the_wrong_grid_before_transforming() {
    let mut field = Field::zeros(16, 16);
    field.values_mut().fill(1.0);
    let basis = SpectralBasis::new(8, 8, 3).unwrap();
    assert!(Regime::standard(16, 16, 3).check(&field, &basis).is_err());
}

#[test]
fn a_wider_basis_cannot_hide_out_of_band_modes() {
    let mut field = Field::zeros(16, 16);
    for j in 0..16 {
        for i in 0..16 {
            let x = (i as f64 + 0.5) / 16.0;
            field.set(i, j, 1.0 + 0.4 * (3.0 * std::f64::consts::PI * x).cos());
        }
    }
    let regime = Regime::standard(16, 16, 2);
    assert!(matches!(
        regime.check(&field, &SpectralBasis::new(16, 16, 2).unwrap()),
        Err(RegimeError::TooRough { .. })
    ));
    assert!(
        regime
            .check(&field, &SpectralBasis::new(16, 16, 4).unwrap())
            .is_err()
    );
}

#[test]
fn the_3d_regime_rejects_incompatible_lattices_and_bands() {
    let mut field = Field3D::zeros(8, 8, 8);
    field.values_mut().fill(1.);
    let regime = Regime3D::periodic(8, 8, 8, 2, 1.);
    for basis in [
        FourierBasis3D::new(8, 8, 8, 3).unwrap(),
        FourierBasis3D::new(8, 8, 16, 2).unwrap(),
    ] {
        assert!(regime.check(&field, &basis).is_err());
    }
}

#[test]
fn datasets_reject_unsupported_grid_and_generator_sizes() {
    let solver = Solver::diffusion(6, 6, 1., 0.01);
    let regime = Regime::standard(6, 6, 1);
    assert!(Dataset::generate(&solver, &regime, 1, 1, 0, 42).is_err());
    let solver = Solver3D::advection_diffusion(8, 1., [0.; 3], 0.01);
    let regime = Regime3D::periodic(8, 8, 8, 2, 1.);
    assert!(Dataset3D::generate(&solver, &regime, 4, 1, 0, 42).is_err());
}

#[test]
fn training_rejects_invalid_inputs_before_building_the_solver() {
    let config = AdvectionTrainConfig::default();
    assert!(advection_setup([f64::NAN, 0.], &config).is_err());
    assert!(advection_setup_3d(16, [f64::INFINITY; 3], &config, 1, 0).is_err());
    for n in [0, 8, 12] {
        assert!(advection_setup_3d(n, [0.; 3], &config, 1, 0).is_err());
    }
    assert!(advection_setup_3d(16, [0.; 3], &config, 0, 1).is_err());
}
