//! Advection–diffusion acceptance: held-out error across velocities, exact
//! conservation over 200 steps, regime rejection, and speed at 64² and 256².

use std::f64::consts::PI;
use std::time::Instant;

use physis_surrogate::advection::{AdvectionOperator, AdvectionTrainConfig, train_advection};
use physis_surrogate::data::{Dataset, Rng, Solver, smooth_field};
use physis_surrogate::fft::Complex;
use physis_surrogate::fourier::FourierBasis;
use physis_surrogate::regime::{Regime, RegimeError};
use physis_surrogate::runtime::SurrogateRuntime;
use physis_surrogate::train::{
    ALPHA, HELD_OUT_SAMPLES, K_BAND, K_DATA, LATTICE, MAX_SPEED, SEED, TRAIN_SAMPLES,
    advection_setup,
};
use physis_surrogate::{ExactSum, Field, Surrogate};

/// Velocities across the trained disk `|u| <= MAX_SPEED`, in both directions.
fn sweep() -> Vec<[f64; 2]> {
    [
        [0.0, 0.0],
        [0.03, 0.0],
        [0.0, 0.03],
        [0.03, 0.03],
        [0.06, 0.0],
        [0.0, -0.06],
        [0.05, 0.05],
        [0.10, 0.05],
        [-0.06, 0.06],
        [0.12, 0.0],
    ]
    .to_vec()
}

fn analytic_multiplier(p: isize, q: isize, velocity: [f64; 2], alpha: f64, dt: f64) -> Complex {
    let kx = 2.0 * PI * p as f64;
    let ky = 2.0 * PI * q as f64;
    let decay = -(kx * kx + ky * ky) * alpha * dt;
    let phase = -(kx * velocity[0] + ky * velocity[1]) * dt;
    Complex::new(decay.exp() * phase.cos(), decay.exp() * phase.sin())
}

#[test]
fn fourier_basis_round_trips_and_parses() {
    let basis = FourierBasis::new(32, 32, 6).unwrap();
    let mut rng = Rng::new(71);
    let field = physis_surrogate::periodic_field(32, 32, 6, &mut rng);
    let coefs = basis.analysis(&field);
    let back = basis.synthesis(&coefs);
    assert!(back.distance(&field) < 1e-12);
    let field_norm = field.l2();
    let coef_norm = coefs.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    assert!((field_norm - coef_norm).abs() < 1e-10 * field_norm);
    assert!(basis.tail_fraction(&coefs) < 1e-20);
}

#[test]
fn the_analytic_gradient_matches_central_differences() {
    let solver = Solver::advection_diffusion(16, 16, 1.0, [0.06, 0.03], 1.0e-3);
    let regime = Regime::advection(16, 16, 4, MAX_SPEED);
    let dataset = Dataset::generate(&solver, &regime, 4, 6, 3, 7).unwrap();
    let basis = FourierBasis::new(16, 16, 4).unwrap();
    let mut operator = AdvectionOperator::new(basis, regime, [0.06, 0.03]).unwrap();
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
fn held_out_error_across_velocities() {
    let mut worst_overall = 0.0_f64;
    for velocity in sweep() {
        let setup = advection_setup(velocity, &AdvectionTrainConfig::default()).unwrap();
        let mut runtime = SurrogateRuntime::new(setup.operator.clone());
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
            let (p, q) = setup.operator.basis().independent_mode(index);
            let learned = setup.operator.multiplier(p, q).unwrap();
            let analytic =
                analytic_multiplier(p, q, velocity, setup.solver.alpha(), setup.solver.dt());
            gap = gap.max((learned - analytic).norm_sqr().sqrt());
        }
        println!(
            "velocity [{:+.2}, {:+.2}]: held-out mean {:.2e} worst {:.2e}, identity worst {:.2e}, \
             loss {:.2e} -> {:.2e}, max |m - analytic| {:.2e}",
            velocity[0],
            velocity[1],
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
    println!("worst held-out error over the sweep: {worst_overall:.3e}");
    assert!(worst_overall < 0.02);
}

#[test]
fn conservation_is_bitwise_zero_for_200_steps() {
    let setup = advection_setup([0.08, 0.04], &AdvectionTrainConfig::default()).unwrap();
    let state = setup.dataset.held_out[0].input.clone();
    let initial_total = ExactSum::of_field(&state).value();
    let mut runtime = SurrogateRuntime::new(setup.operator.clone());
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
    let drift = (ExactSum::of_field(&last).value() - initial_total).abs();
    assert!(
        drift < 1.0e-12,
        "field re-sum drift after 200 steps: {drift:e}"
    );

    // The same 200 steps through the solver: the trajectory must track.
    let mut reference = state.clone();
    for _ in 0..200 {
        reference = setup.solver.step(&reference);
    }
    let trajectory = last.relative_error(&reference);
    println!(
        "200 steps at [{}, {}]: max drift {:?}, max abs ratio {:.6}, \
         worst fix-up {:.3e} % of range, trajectory vs solver {:.3e}",
        setup.solver.velocity()[0],
        setup.solver.velocity()[1],
        report.max_drift,
        report.max_abs_ratio,
        report.max_shift_percent_of_range,
        trajectory
    );
    assert!(trajectory < 0.02, "trajectory error {trajectory:e}");
    assert!(report.max_abs_ratio < 1.001);
}

#[test]
fn regime_rejects_out_of_range_inputs_and_velocities() {
    let regime = Regime::advection(LATTICE, LATTICE, K_BAND, MAX_SPEED);
    let basis = FourierBasis::new(LATTICE, LATTICE, K_BAND).unwrap();
    let operator = AdvectionOperator::new(basis, regime, [0.05, 0.0]).unwrap();
    let mut rng = Rng::new(9_001);
    let good = physis_surrogate::periodic_field(LATTICE, LATTICE, K_DATA, &mut rng);
    assert!(operator.step(&good).is_ok());

    // Velocity above the trained speed band is a typed error at construction.
    match AdvectionOperator::new(
        FourierBasis::new(LATTICE, LATTICE, K_BAND).unwrap(),
        regime,
        [MAX_SPEED * 2.0, 0.0],
    ) {
        Err(RegimeError::OutOfVelocity { velocity, limit }) => {
            assert_eq!(velocity, [MAX_SPEED * 2.0, 0.0]);
            assert_eq!(limit, MAX_SPEED);
        }
        other => panic!("expected an out-of-velocity error, got {other:?}"),
    }

    // Wrong lattice.
    let small = physis_surrogate::periodic_field(16, 16, 3, &mut rng);
    assert!(matches!(
        operator.step(&small),
        Err(RegimeError::GridMismatch {
            expected: (LATTICE, LATTICE),
            found: (16, 16)
        })
    ));

    // NaN.
    let mut nan = good.clone();
    nan.set(3, 4, f64::NAN);
    assert_eq!(operator.step(&nan), Err(RegimeError::NonFinite));

    // Out of amplitude.
    let mut hot = good.clone();
    for value in hot.values_mut() {
        *value *= 3.0;
    }
    assert!(matches!(
        operator.step(&hot),
        Err(RegimeError::OutOfAmplitude { .. })
    ));

    // Rough: a checkerboard is entirely above the retained band.
    let mut rough = Field::zeros(LATTICE, LATTICE);
    for j in 0..LATTICE {
        for i in 0..LATTICE {
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            rough.set(i, j, 1.0 + 0.2 * sign);
        }
    }
    assert!(matches!(
        operator.step(&rough),
        Err(RegimeError::TooRough { .. })
    ));
}

#[test]
fn speed_at_64_and_256() {
    for &size in &[64_usize, 256] {
        let velocity = [0.08, 0.04];
        let solver = Solver::advection_diffusion(size, size, 1.0, velocity, ALPHA);
        let regime = Regime::advection(size, size, K_BAND, MAX_SPEED);
        let dataset = Dataset::generate(
            &solver,
            &regime,
            K_DATA,
            8.min(TRAIN_SAMPLES),
            4.min(HELD_OUT_SAMPLES),
            SEED,
        )
        .unwrap();
        let basis = FourierBasis::new(size, size, K_BAND).unwrap();
        let mut operator = AdvectionOperator::new(basis, regime, velocity).unwrap();
        let _ = train_advection(
            &mut operator,
            &dataset.train,
            &AdvectionTrainConfig::default(),
        );

        let reps = if size <= 64 { 40 } else { 8 };
        let started = Instant::now();
        for index in 0..reps {
            let sample = &dataset.held_out[index % dataset.held_out.len()];
            std::hint::black_box(solver.step(&sample.input));
        }
        let fvm = started.elapsed().as_secs_f64() / reps as f64;
        let started = Instant::now();
        for index in 0..reps {
            let sample = &dataset.held_out[index % dataset.held_out.len()];
            std::hint::black_box(operator.step(&sample.input).unwrap());
        }
        let surrogate = started.elapsed().as_secs_f64() / reps as f64;
        println!(
            "speed ({}x{}): FVM {:.1} us/step, surrogate {:.1} us/step, ratio {:.3}",
            size,
            size,
            fvm * 1e6,
            surrogate * 1e6,
            surrogate / fvm
        );
        assert!(surrogate > 0.0 && fvm > 0.0);
        assert!(
            surrogate < 5.0 * fvm,
            "surrogate {:.1} us vs FVM {:.1} us at {size}",
            surrogate * 1e6,
            fvm * 1e6
        );
    }
}

#[test]
fn standard_diffusion_regime_still_rejects_advection() {
    let basis = physis_surrogate::SpectralBasis::new(16, 16, 4).unwrap();
    let regime = Regime::standard(16, 16, 4);
    assert_eq!(regime.max_speed(), 0.0);
    assert!(regime.check_velocity([0.0, 0.0]).is_ok());
    assert!(matches!(
        regime.check_velocity([0.01, 0.0]),
        Err(RegimeError::OutOfVelocity { .. })
    ));
    let mut rng = Rng::new(37);
    let field: Field = smooth_field(16, 16, 4, &mut rng);
    assert!(regime.check(&field, &basis).is_ok());
}
