//! 3D Taylor–Green acceptance: the non-uniform velocity is divergence-free and
//! in band, the learned banded operator matches the periodic finite-volume
//! step on held-out fields, its 200-step trajectory stays bounded with bitwise
//! zero conservation drift, and the regime rejects the outside.

use physis_discir::{Bounds3D, FaceVector3D, Grid3D, TaylorGreen3D};
use physis_surrogate::Field3D;
use physis_surrogate::Rng;
use physis_surrogate::data3d::periodic_field_3d;
use physis_surrogate::nonuniform3d::{COUPLING_RADIUS_3D, NonUniformTrainConfig};
use physis_surrogate::regime3d::{Regime3D, RegimeError3D};
use physis_surrogate::runtime3d::SurrogateRuntime3D;
use physis_surrogate::train3d::{
    K_BAND_3D, LATTICE_3D, MAX_SPEED_3D, MAX_TAYLOR_GREEN_AMPLITUDE_3D, TAYLOR_GREEN_AMPLITUDE_3D,
    TAYLOR_GREEN_K_DATA_3D, standard_taylor_green_setup, taylor_green_setup_3d,
};
use physis_surrogate::{ExactSum, Surrogate3D};

#[test]
fn taylor_green_velocity_is_divergence_free_and_inside_the_band() {
    let velocity = TaylorGreen3D::new(TAYLOR_GREEN_AMPLITUDE_3D);
    for index in 0..25 {
        let x = index as f64 / 25.0;
        let y = (index * 7 % 25) as f64 / 25.0;
        let z = (index * 13 % 25) as f64 / 25.0;
        let [u, v, w] = velocity.velocity_at(x, y, z);
        let k = std::f64::consts::TAU;
        let divergence = TAYLOR_GREEN_AMPLITUDE_3D
            * k
            * ((k * x).cos() * (k * y).cos() * (k * z).cos()
                - (k * x).cos() * (k * y).cos() * (k * z).cos());
        assert!(divergence.abs() < 1e-12, "divergence {divergence:e}");
        assert!(w == 0.0);
        assert!(u.hypot(v) <= TAYLOR_GREEN_AMPLITUDE_3D + 1e-12);
    }

    let grid = Grid3D::cube(1.0, LATTICE_3D).unwrap();
    let mut face = velocity.face_velocity(&grid);
    face.set_bounds(Bounds3D::periodic());
    assert!(face.max_speed() <= MAX_SPEED_3D);
    assert!(face.max_speed() > 0.9 * TAYLOR_GREEN_AMPLITUDE_3D);
    let discrete_divergence = face.divergence();
    assert!(
        discrete_divergence.max_abs() < 0.05,
        "max |div u| too large"
    );
}

#[test]
fn taylor_green_operator_matches_the_periodic_fvm_to_tolerance() {
    let setup = standard_taylor_green_setup(&NonUniformTrainConfig::default()).unwrap();
    println!(
        "Taylor–Green parameters {}, loss {:e} -> {:e}, max speed {:.4} m/s",
        setup.operator.parameter_count(),
        setup.training.initial_loss,
        setup.training.final_loss,
        setup.operator.max_speed()
    );
    assert!(setup.training.final_loss < 0.05 * setup.training.initial_loss);
    assert!(
        setup
            .operator
            .rows()
            .iter()
            .all(|row| row.terms.len() <= 27)
    );

    let mut runtime = SurrogateRuntime3D::new(setup.operator.clone());
    let mut worst = 0.0_f64;
    let mut total = 0.0_f64;
    let mut identity = 0.0_f64;
    for sample in &setup.dataset.held_out {
        let (predicted, audit) = runtime.step(0, &sample.input).unwrap();
        assert_eq!(audit.correction.drift, 0.0);
        let error = predicted.relative_error(&sample.output);
        worst = worst.max(error);
        total += error;
        identity = identity.max(sample.input.relative_error(&sample.output));
    }
    let mean = total / setup.dataset.held_out.len() as f64;
    println!(
        "Taylor–Green held-out mean {mean:.3e} worst {worst:.3e}, identity worst {identity:.3e}"
    );
    assert!(worst < 5.0e-3, "held-out error {worst:e}");
    assert!(
        worst < identity,
        "surrogate {worst:e} must beat identity {identity:e}"
    );
    assert_eq!(COUPLING_RADIUS_3D, 1);
}

#[test]
fn taylor_green_operator_stays_accurate_and_conservative_over_200_steps() {
    let setup = standard_taylor_green_setup(&NonUniformTrainConfig::default()).unwrap();
    let state = setup.dataset.held_out[0].input.clone();
    let initial_total = ExactSum::of_values(state.values()).value();
    let mut runtime = SurrogateRuntime3D::new(setup.operator.clone());
    let report = runtime.run(&state, 200).unwrap();

    assert_eq!(report.steps, 200);
    assert_eq!(report.max_drift, 0.0);
    assert_eq!(report.max_drift.to_bits(), 0.0_f64.to_bits());
    assert!(report.audits.iter().all(|a| a.correction.drift == 0.0));
    assert!(report.max_field_residual < 1.0e-12);
    assert!(report.max_abs_ratio < 1.001);

    let mut last = state.clone();
    for _ in 0..200 {
        last = runtime.step(0, &last).unwrap().0;
    }
    let drift = (ExactSum::of_values(last.values()).value() - initial_total).abs();
    assert!(
        drift < 1.0e-10,
        "field re-sum drift after 200 steps: {drift:e}"
    );

    let reference = setup.solver.run(&state, 200);
    let trajectory = last.relative_error(&reference);
    println!(
        "Taylor–Green 200 steps: max abs ratio {:.6}, worst fix-up {:.3e} % of range, \
         trajectory vs solver {trajectory:.3e}",
        report.max_abs_ratio, report.max_shift_percent_of_range
    );
    assert!(trajectory < 2.0e-3, "trajectory error {trajectory:e}");
}

#[test]
fn taylor_green_regime_rejects_out_of_band_inputs() {
    let regime = Regime3D::periodic(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D, MAX_SPEED_3D);

    // A vortex faster than the speed band is a typed rejection at construction.
    match taylor_green_setup_3d(
        MAX_TAYLOR_GREEN_AMPLITUDE_3D * 1.5,
        &NonUniformTrainConfig::default(),
        2,
        1,
    ) {
        Err(RegimeError3D::OutOfVelocity { limit, .. }) => assert_eq!(limit, MAX_SPEED_3D),
        other => panic!("expected an out-of-velocity error, got {other:?}"),
    }

    let setup = taylor_green_setup_3d(
        TAYLOR_GREEN_AMPLITUDE_3D,
        &NonUniformTrainConfig::default(),
        4,
        2,
    )
    .unwrap();
    let operator = setup.operator;

    let mut rng = Rng::new(77);
    let good = periodic_field_3d(LATTICE_3D, TAYLOR_GREEN_K_DATA_3D, &mut rng);
    assert!(operator.step(&good).is_ok());

    let small = periodic_field_3d(8, 2, &mut rng);
    assert!(matches!(
        operator.step(&small),
        Err(RegimeError3D::OutOfSize {
            expected: (LATTICE_3D, LATTICE_3D, LATTICE_3D),
            found: (8, 8, 8)
        })
    ));

    let mut nan = good.clone();
    nan.set(3, 4, 5, f64::NAN);
    assert_eq!(operator.step(&nan), Err(RegimeError3D::NonFinite));

    let mut hot = good.clone();
    for value in hot.values_mut() {
        *value *= 3.0;
    }
    assert!(matches!(
        operator.step(&hot),
        Err(RegimeError3D::OutOfAmplitude { .. })
    ));

    let mut rough = Field3D::zeros(LATTICE_3D, LATTICE_3D, LATTICE_3D);
    for k in 0..LATTICE_3D {
        for j in 0..LATTICE_3D {
            for i in 0..LATTICE_3D {
                let sign = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
                rough.set(i, j, k, 1.0 + 0.2 * sign);
            }
        }
    }
    assert!(matches!(
        operator.step(&rough),
        Err(RegimeError3D::TooRough { .. })
    ));

    // The regime's speed check is independent of the operator's own sampled
    // maximum.
    assert!(regime.check_speed(MAX_SPEED_3D).is_ok());
    assert!(regime.check_speed(MAX_SPEED_3D * 1.01).is_err());
    assert!(regime.check_speed(-0.01).is_err());

    // A face velocity with the same peak speed is accepted.
    let mut face = FaceVector3D::uniform(&Grid3D::cube(1.0, LATTICE_3D).unwrap(), [0.01, 0.0, 0.0]);
    face.set_bounds(Bounds3D::periodic());
    assert!(regime.check_speed(face.max_speed()).is_ok());
}

#[test]
fn nonuniform_training_validates_ridge_and_supports_non_cubic_basis() {
    use physis_surrogate::FourierBasis3D;
    use physis_surrogate::nonuniform3d::{
        NonUniformOperator3D, NonUniformTrainError, try_train_nonuniform_3d,
    };

    let basis = FourierBasis3D::new(8, 16, 8, 1).unwrap();
    let regime = Regime3D::periodic(8, 16, 8, 1, 1.0);
    let velocity = TaylorGreen3D::new(0.01);
    let mut op = NonUniformOperator3D::new(basis, regime, velocity).unwrap();

    let empty = try_train_nonuniform_3d(&mut op, &[], &NonUniformTrainConfig::default());
    assert_eq!(empty.err(), Some(NonUniformTrainError::EmptySamples));

    let sample = physis_surrogate::data3d::Sample3D {
        input: Field3D::from_values(8, 16, 8, vec![1.0; 8 * 16 * 8]).unwrap(),
        output: Field3D::from_values(8, 16, 8, vec![1.0; 8 * 16 * 8]).unwrap(),
    };
    for ridge in [0.0, -1.0e-9, f64::INFINITY] {
        let err = try_train_nonuniform_3d(
            &mut op,
            std::slice::from_ref(&sample),
            &NonUniformTrainConfig { ridge },
        )
        .err();
        assert_eq!(err, Some(NonUniformTrainError::InvalidRidge(ridge)));
    }
    let nan_err = try_train_nonuniform_3d(
        &mut op,
        std::slice::from_ref(&sample),
        &NonUniformTrainConfig { ridge: f64::NAN },
    )
    .err();
    assert!(matches!(
        nan_err,
        Some(NonUniformTrainError::InvalidRidge(v)) if v.is_nan()
    ));
}
