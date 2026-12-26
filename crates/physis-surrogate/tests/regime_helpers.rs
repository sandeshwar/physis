//! The regime guard's contract: accessors, basis matching, velocity bounds,
//! error precedence and the constructor preconditions.

use physis_surrogate::fourier::FourierBasis;
use physis_surrogate::fourier3d::FourierBasis3D;
use physis_surrogate::regime::{Regime, RegimeError};
use physis_surrogate::regime3d::{Regime3D, RegimeError3D};
use physis_surrogate::spectral::SpectralBasis;
use physis_surrogate::{Field, Field3D};

#[test]
fn regime_matches_requires_both_lattice_and_band() {
    let regime = Regime::standard(16, 16, 4);
    assert!(regime.matches(&FourierBasis::new(16, 16, 4).unwrap()));
    assert!(regime.matches(&SpectralBasis::new(16, 16, 4).unwrap()));
    assert!(
        !regime.matches(&FourierBasis::new(16, 16, 3).unwrap()),
        "a narrower band is a different basis"
    );
    assert!(!regime.matches(&FourierBasis::new(16, 32, 4).unwrap()));
    assert!(!regime.matches(&FourierBasis::new(32, 16, 4).unwrap()));

    let regime3 = Regime3D::periodic(8, 8, 8, 2, 0.5);
    assert!(regime3.matches(&FourierBasis3D::new(8, 8, 8, 2).unwrap()));
    assert!(!regime3.matches(&FourierBasis3D::new(8, 8, 8, 1).unwrap()));
    assert!(!regime3.matches(&FourierBasis3D::new(16, 8, 8, 2).unwrap()));
    assert!(!regime3.matches(&FourierBasis3D::new(8, 8, 16, 2).unwrap()));
}

#[test]
fn regime_accessors_report_the_documented_bounds() {
    let diffusion = Regime::standard(16, 16, 4);
    assert_eq!(diffusion.amplitude(), (0.5, 1.5));
    assert_eq!(diffusion.max_tail_fraction(), 0.01);
    assert_eq!(diffusion.k_band(), 4);
    assert_eq!(diffusion.max_speed(), 0.0);

    let advective = Regime::advection(16, 16, 4, 0.5);
    assert_eq!(advective.max_speed(), 0.5);
    assert_eq!(advective.amplitude(), diffusion.amplitude());
    assert_eq!(advective.max_tail_fraction(), diffusion.max_tail_fraction());
    assert_eq!(advective.k_band(), diffusion.k_band());

    let regime3 = Regime3D::periodic(8, 8, 8, 2, 0.75);
    assert_eq!(regime3.amplitude(), (0.5, 1.5));
    assert_eq!(regime3.max_tail_fraction(), 0.01);
    assert_eq!(regime3.k_band(), 2);
    assert_eq!(regime3.max_speed(), 0.75);
}

#[test]
fn velocity_check_accepts_the_exact_limit_and_rejects_non_finite() {
    let regime = Regime::advection(16, 16, 4, 0.5);
    // A 3-4-5 velocity has speed exactly 0.5, which is inside the closed band.
    assert!(regime.check_velocity([0.3, 0.4]).is_ok());
    assert!(regime.check_velocity([-0.3, -0.4]).is_ok());
    match regime.check_velocity([0.500_001, 0.0]) {
        Err(RegimeError::OutOfVelocity { velocity, limit }) => {
            assert_eq!(velocity, [0.500_001, 0.0]);
            assert_eq!(limit, 0.5);
        }
        other => panic!("expected an out-of-velocity error, got {other:?}"),
    }
    assert!(matches!(
        regime.check_velocity([f64::NAN, 0.0]),
        Err(RegimeError::OutOfVelocity { .. })
    ));
    assert!(matches!(
        regime.check_velocity([0.0, f64::INFINITY]),
        Err(RegimeError::OutOfVelocity { .. })
    ));

    let regime3 = Regime3D::periodic(8, 8, 8, 2, 0.5);
    assert!(regime3.check_velocity([0.3, 0.4, 0.0]).is_ok());
    assert!(regime3.check_velocity([0.0, 0.0, -0.5]).is_ok());
    assert!(matches!(
        regime3.check_velocity([0.3, 0.4, 0.000_001]),
        Err(RegimeError3D::OutOfVelocity { limit, .. }) if limit == 0.5
    ));
    assert!(matches!(
        regime3.check_velocity([f64::NAN, 0.0, 0.0]),
        Err(RegimeError3D::OutOfVelocity { .. })
    ));
    assert!(regime3.check_speed(0.5).is_ok());
    assert!(matches!(
        regime3.check_speed(0.500_001),
        Err(RegimeError3D::OutOfVelocity { .. })
    ));
    assert!(matches!(
        regime3.check_speed(f64::NAN),
        Err(RegimeError3D::OutOfVelocity { .. })
    ));
}

#[test]
fn regime_check_reports_the_first_violated_condition() {
    let regime = Regime::standard(16, 16, 4);
    let basis = SpectralBasis::new(16, 16, 4).unwrap();

    // Wrong lattice wins over the NaN inside it.
    let mut nan_small = Field::zeros(8, 8);
    nan_small.set(0, 0, f64::NAN);
    assert!(matches!(
        regime.check(&nan_small, &basis),
        Err(RegimeError::GridMismatch {
            expected: (16, 16),
            found: (8, 8)
        })
    ));

    // Non-finite wins over amplitude and smoothness.
    let mut nan = Field::zeros(16, 16);
    nan.set(3, 4, f64::NAN);
    assert_eq!(regime.check(&nan, &basis), Err(RegimeError::NonFinite));

    // Amplitude wins over smoothness: a rough checkerboard shifted out of band.
    let mut both = Field::zeros(16, 16);
    for j in 0..16 {
        for i in 0..16 {
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            both.set(i, j, 2.0 + 0.4 * sign);
        }
    }
    match regime.check(&both, &basis) {
        Err(RegimeError::OutOfAmplitude { min, max, band }) => {
            assert_eq!(band, (0.5, 1.5));
            assert!(max > band.1, "min {min}, max {max}");
        }
        other => panic!("expected an amplitude rejection, got {other:?}"),
    }

    let regime3 = Regime3D::periodic(8, 8, 8, 2, 0.5);
    let basis3 = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    let mut nan_small3 = Field3D::zeros(4, 4, 4);
    nan_small3.set(0, 0, 0, f64::NAN);
    assert!(matches!(
        regime3.check(&nan_small3, &basis3),
        Err(RegimeError3D::OutOfSize { .. })
    ));
    let mut nan3 = Field3D::zeros(8, 8, 8);
    nan3.set(3, 4, 5, f64::NAN);
    assert_eq!(regime3.check(&nan3, &basis3), Err(RegimeError3D::NonFinite));
    let mut both3 = Field3D::zeros(8, 8, 8);
    for k in 0..8 {
        for j in 0..8 {
            for i in 0..8 {
                let sign = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
                both3.set(i, j, k, 2.0 + 0.4 * sign);
            }
        }
    }
    assert!(matches!(
        regime3.check(&both3, &basis3),
        Err(RegimeError3D::OutOfAmplitude { .. })
    ));
}

#[test]
#[should_panic(expected = "non-empty lattice")]
fn a_two_dimensional_regime_rejects_an_empty_lattice() {
    let _ = Regime::standard(0, 8, 2);
}

#[test]
#[should_panic(expected = "positive finite speed limit")]
fn an_advection_regime_rejects_a_zero_speed_limit() {
    let _ = Regime::advection(8, 8, 2, 0.0);
}

#[test]
#[should_panic(expected = "non-empty lattice")]
fn a_three_dimensional_regime_rejects_an_empty_axis() {
    let _ = Regime3D::periodic(8, 8, 0, 2, 0.5);
}

#[test]
#[should_panic(expected = "positive finite speed limit")]
fn a_three_dimensional_regime_rejects_an_infinite_speed_limit() {
    let _ = Regime3D::periodic(8, 8, 8, 2, f64::INFINITY);
}
