//! 3D periodic advection–diffusion acceptance: basis round trip, analytic
//! gradient, held-out error across velocities, bitwise conservation over 200
//! steps, typed regime rejections, and speed at 16³ and 32³.

use std::time::Instant;

use physis_surrogate::advection::AdvectionTrainConfig;
use physis_surrogate::advection3d::{AdvectionOperator3D, train_advection_3d};
use physis_surrogate::data3d::{Dataset3D, Solver3D, periodic_field_3d};
use physis_surrogate::fft::Complex;
use physis_surrogate::fourier3d::FourierBasis3D;
use physis_surrogate::regime3d::{Regime3D, RegimeError3D};
use physis_surrogate::runtime3d::SurrogateRuntime3D;
use physis_surrogate::train3d::{
    ALPHA_3D, HELD_OUT_SAMPLES_3D, K_BAND_3D, K_DATA_3D, LATTICE_3D, MAX_SPEED_3D, SEED_3D,
    TRAIN_SAMPLES_3D, advection_setup_3d, standard3d_setup,
};
use physis_surrogate::{ExactSum, Field3D, Rng, Surrogate3D};

/// Velocities across the trained ball `|u| <= MAX_SPEED_3D`.
fn sweep() -> Vec<[f64; 3]> {
    [
        [0.0, 0.0, 0.0],
        [0.03, 0.0, 0.0],
        [0.0, 0.03, 0.0],
        [0.0, 0.0, 0.03],
        [0.03, 0.03, 0.03],
        [0.04, 0.0, 0.0],
        [0.0, 0.04, 0.0],
        [0.0, 0.0, 0.04],
        [0.03, 0.03, 0.0],
        [0.06, 0.0, 0.0],
    ]
    .to_vec()
}

fn analytic_multiplier(
    p: isize,
    q: isize,
    r: isize,
    velocity: [f64; 3],
    alpha: f64,
    dt: f64,
) -> Complex {
    let kx = 2.0 * std::f64::consts::PI * p as f64;
    let ky = 2.0 * std::f64::consts::PI * q as f64;
    let kz = 2.0 * std::f64::consts::PI * r as f64;
    let decay = -(kx * kx + ky * ky + kz * kz) * alpha * dt;
    let phase = -(kx * velocity[0] + ky * velocity[1] + kz * velocity[2]) * dt;
    Complex::new(decay.exp() * phase.cos(), decay.exp() * phase.sin())
}

#[test]
fn fourier_basis_3d_round_trips_and_parses() {
    let basis = FourierBasis3D::new(16, 16, 16, 4).unwrap();
    let mut rng = Rng::new(71);
    let field = periodic_field_3d(16, 4, &mut rng);
    let coefs = basis.analysis(&field);
    let back = basis.synthesis(&coefs);
    assert!(back.distance(&field) < 1e-12);
    let field_norm = field.l2();
    let coef_norm = coefs.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    assert!((field_norm - coef_norm).abs() < 1e-10 * field_norm);
    assert!(basis.tail_fraction(&coefs) < 1e-20);
    assert_eq!(basis.independent_count(), basis.mode_count().div_ceil(2));
    for index in 0..basis.independent_count() {
        let (p, q, r) = basis.independent_mode(index);
        assert_eq!(basis.independent_index(p, q, r), Some(index));
        assert!(FourierBasis3D::is_canonical(p, q, r));
    }
}

#[test]
fn the_analytic_gradient_matches_central_differences_3d() {
    let solver = Solver3D::advection_diffusion(8, 1.0, [0.03, 0.02, 0.01], ALPHA_3D);
    let regime = Regime3D::periodic(8, 8, 8, 2, MAX_SPEED_3D);
    let dataset = Dataset3D::generate(&solver, &regime, 2, 6, 3, 7).unwrap();
    let basis = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    let mut operator = AdvectionOperator3D::new(basis, regime, [0.03, 0.02, 0.01]).unwrap();
    // Start away from the optimum so every residual is non-trivial.
    operator.set_params(vec![Complex::new(0.5, 0.5); operator.params().len()]);
    let pairs = operator.prepare(&dataset.train);
    let (_, analytic) = operator.measure(&pairs);

    let step = 1e-4;
    let mut finite = Vec::with_capacity(analytic.len());
    for index in 0..analytic.len() {
        let mut params = operator.params().to_vec();
        params[index].re += step;
        operator.set_params(params.clone());
        let plus = operator.loss(&dataset.train);
        params[index].re -= 2.0 * step;
        operator.set_params(params.clone());
        let minus = operator.loss(&dataset.train);
        params[index].re += step;
        params[index].im += step;
        operator.set_params(params.clone());
        let plus_im = operator.loss(&dataset.train);
        params[index].im -= 2.0 * step;
        operator.set_params(params);
        let minus_im = operator.loss(&dataset.train);
        finite.push(Complex::new(
            (plus - minus) / (2.0 * step),
            (plus_im - minus_im) / (2.0 * step),
        ));
    }

    for (index, (&fast, &slow)) in analytic.iter().zip(&finite).enumerate() {
        for (fast, slow) in [(fast.re, slow.re), (fast.im, slow.im)] {
            let scale = fast.abs().max(slow.abs()).max(1e-12);
            assert!(
                (fast - slow).abs() <= 2e-4 * scale,
                "mode {index}: analytic {fast:e} vs finite {slow:e}"
            );
        }
    }
}

#[test]
fn held_out_error_across_3d_velocities() {
    let mut worst_overall = 0.0_f64;
    for velocity in sweep() {
        let setup = standard3d_setup(velocity, &AdvectionTrainConfig::default()).unwrap();
        let mut runtime = SurrogateRuntime3D::new(setup.operator.clone());
        let mut worst = 0.0_f64;
        let mut total = 0.0;
        let mut identity = 0.0_f64;
        for sample in &setup.dataset.held_out {
            let (corrected, audit) = runtime.step(0, &sample.input).unwrap();
            assert_eq!(audit.correction.drift, 0.0);
            let error = corrected.relative_error(&sample.output);
            worst = worst.max(error);
            total += error;
            identity = identity.max(sample.input.relative_error(&sample.output));
        }
        let mean = total / setup.dataset.held_out.len() as f64;
        let mut gap = 0.0_f64;
        for index in 0..setup.operator.basis().independent_count() {
            let (p, q, r) = setup.operator.basis().independent_mode(index);
            let learned = setup.operator.multiplier(p, q, r).unwrap();
            let analytic =
                analytic_multiplier(p, q, r, velocity, setup.solver.alpha(), setup.solver.dt());
            gap = gap.max((learned - analytic).norm_sqr().sqrt());
        }
        println!(
            "velocity [{:+.2}, {:+.2}, {:+.2}]: held-out mean {:.2e} worst {:.2e}, \
             identity worst {:.2e}, loss {:.2e} -> {:.2e}, max |m - analytic| {:.2e}",
            velocity[0],
            velocity[1],
            velocity[2],
            mean,
            worst,
            identity,
            setup.training.initial_loss,
            setup.training.final_loss,
            gap
        );
        assert!(worst < 0.02, "held-out error {worst:e} at {velocity:?}");
        assert!(
            worst < identity,
            "surrogate {worst:e} must beat identity {identity:e} at {velocity:?}"
        );
        worst_overall = worst_overall.max(worst);
    }
    println!("worst 3D held-out error over the sweep: {worst_overall:.3e}");
    assert!(worst_overall < 0.02);
}

#[test]
fn conservation_is_bitwise_zero_for_200_steps_3d() {
    let velocity = [0.04, 0.02, 0.01];
    let setup = standard3d_setup(velocity, &AdvectionTrainConfig::default()).unwrap();
    let state = setup.dataset.held_out[0].input.clone();
    let initial_total = ExactSum::of_values(state.values()).value();
    let mut runtime = SurrogateRuntime3D::new(setup.operator.clone());
    let report = runtime.run(&state, 200).unwrap();

    assert_eq!(report.steps, 200);
    assert_eq!(report.max_drift, 0.0);
    assert_eq!(report.max_drift.to_bits(), 0.0_f64.to_bits());
    assert!(report.audits.iter().all(|a| a.correction.drift == 0.0));
    assert!(report.max_field_residual < 1.0e-12);

    let mut last = state.clone();
    for _ in 0..200 {
        last = runtime.step(0, &last).unwrap().0;
    }
    let drift = (ExactSum::of_values(last.values()).value() - initial_total).abs();
    assert!(
        drift < 1.0e-12,
        "field re-sum drift after 200 steps: {drift:e}"
    );

    let reference = setup.solver.run(&state, 200);
    let trajectory = last.relative_error(&reference);
    println!(
        "3D 200 steps at [{}, {}, {}]: max drift {:?}, max abs ratio {:.6}, \
         worst fix-up {:.3e} % of range, trajectory vs solver {:.3e}",
        velocity[0],
        velocity[1],
        velocity[2],
        report.max_drift,
        report.max_abs_ratio,
        report.max_shift_percent_of_range,
        trajectory
    );
    assert!(trajectory < 0.02, "trajectory error {trajectory:e}");
    assert!(report.max_abs_ratio < 1.001);
}

#[test]
fn regime_rejects_out_of_size_and_out_of_velocity_3d() {
    let regime = Regime3D::periodic(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D, MAX_SPEED_3D);
    let basis = FourierBasis3D::new(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D).unwrap();
    let operator = AdvectionOperator3D::new(basis, regime, [0.02, 0.01, 0.0]).unwrap();

    let mut rng = Rng::new(9_001);
    let good = periodic_field_3d(LATTICE_3D, K_DATA_3D, &mut rng);
    assert!(operator.step(&good).is_ok());

    // Velocity above the trained speed band is a typed error at construction.
    match AdvectionOperator3D::new(
        FourierBasis3D::new(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D).unwrap(),
        regime,
        [MAX_SPEED_3D * 2.0, 0.0, 0.0],
    ) {
        Err(RegimeError3D::OutOfVelocity { velocity, limit }) => {
            assert_eq!(velocity, [MAX_SPEED_3D * 2.0, 0.0, 0.0]);
            assert_eq!(limit, MAX_SPEED_3D);
        }
        other => panic!("expected an out-of-velocity error, got {other:?}"),
    }

    // A different cube size is a typed OutOfSize rejection.
    let small = periodic_field_3d(8, 2, &mut rng);
    assert!(matches!(
        operator.step(&small),
        Err(RegimeError3D::OutOfSize {
            expected: (LATTICE_3D, LATTICE_3D, LATTICE_3D),
            found: (8, 8, 8)
        })
    ));

    // NaN.
    let mut nan = good.clone();
    nan.set(3, 4, 5, f64::NAN);
    assert_eq!(operator.step(&nan), Err(RegimeError3D::NonFinite));

    // Out of amplitude.
    let mut hot = good.clone();
    for value in hot.values_mut() {
        *value *= 3.0;
    }
    assert!(matches!(
        operator.step(&hot),
        Err(RegimeError3D::OutOfAmplitude { .. })
    ));

    // Rough: a 3D checkerboard is entirely above the retained band.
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
}

#[test]
fn speed_at_16_and_32_3d() {
    for &size in &[16_usize, 32] {
        let velocity = [0.04, 0.02, 0.01];
        let config = AdvectionTrainConfig::default();
        let train = if size <= 16 { TRAIN_SAMPLES_3D } else { 8 };
        let held_out = if size <= 16 { HELD_OUT_SAMPLES_3D } else { 4 };
        let setup = advection_setup_3d(size, velocity, &config, train, held_out).unwrap();
        let reps = if size <= 16 { 50 } else { 10 };
        let started = Instant::now();
        for index in 0..reps {
            let sample = &setup.dataset.held_out[index % setup.dataset.held_out.len()];
            std::hint::black_box(setup.solver.step(&sample.input));
        }
        let fvm = started.elapsed().as_secs_f64() / reps as f64;
        let started = Instant::now();
        for index in 0..reps {
            let sample = &setup.dataset.held_out[index % setup.dataset.held_out.len()];
            std::hint::black_box(setup.operator.step(&sample.input).unwrap());
        }
        let surrogate = started.elapsed().as_secs_f64() / reps as f64;
        println!(
            "3D speed ({}³): FVM {:.1} us/step, surrogate {:.1} us/step, ratio {:.3}",
            size,
            fvm * 1e6,
            surrogate * 1e6,
            surrogate / fvm
        );
        assert!(surrogate > 0.0 && fvm > 0.0);
        assert!(
            surrogate < 20.0 * fvm,
            "surrogate {:.1} us vs FVM {:.1} us at {size}³",
            surrogate * 1e6,
            fvm * 1e6
        );
    }
}

#[test]
fn training_reduces_the_loss_3d() {
    let solver = Solver3D::advection_diffusion(8, 1.0, [0.02, 0.01, 0.0], ALPHA_3D);
    let regime = Regime3D::periodic(8, 8, 8, 2, MAX_SPEED_3D);
    let dataset = Dataset3D::generate(&solver, &regime, 2, 6, 3, SEED_3D).unwrap();
    let basis = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    let mut operator = AdvectionOperator3D::new(basis, regime, [0.02, 0.01, 0.0]).unwrap();
    let report = train_advection_3d(
        &mut operator,
        &dataset.train,
        &AdvectionTrainConfig {
            iterations: 20,
            learning_rate: 0.5,
        },
    );
    println!(
        "3D training loss {:e} -> {:e}, last |grad| {:e}",
        report.initial_loss, report.final_loss, report.final_gradient_norm
    );
    assert!(report.final_loss < 0.5 * report.initial_loss);
    assert!(report.final_gradient_norm < 1.0e-3);
    let worst = dataset
        .held_out
        .iter()
        .map(|sample| operator.apply(&sample.input).relative_error(&sample.output))
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 0.02,
        "held-out error on the small 3D setup: {worst:e}"
    );
}
