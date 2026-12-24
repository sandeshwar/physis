//! The measured acceptance table, printed with `cargo test -p physis-surrogate
//! --test acceptance -- --nocapture` and quoted in `docs/adr/0014`.

use std::time::Instant;

use physis_surrogate::runtime::SurrogateRuntime;
use physis_surrogate::spectral::diffusion_symbol;
use physis_surrogate::train::{TrainConfig, standard_setup};
use physis_surrogate::{ExactSum, Field, Surrogate};

fn identity_error(held_out: &[physis_surrogate::Sample]) -> f64 {
    held_out
        .iter()
        .map(|sample| sample.input.relative_error(&sample.output))
        .fold(0.0_f64, f64::max)
}

#[test]
fn measured_acceptance() {
    let started = Instant::now();
    let setup = standard_setup(&TrainConfig::default()).unwrap();
    let training_time = started.elapsed();
    println!(
        "training: {} iterations, loss {:.6e} -> {:.3e}, last |grad| {:.2e}, {:.2?}",
        setup.training.iterations,
        setup.training.initial_loss,
        setup.training.final_loss,
        setup.training.final_gradient_norm,
        training_time
    );

    // Held-out error against the true solver, with and without the fix-up.
    let mut worst = 0.0_f64;
    let mut total = 0.0;
    let mut worst_increment = 0.0_f64;
    let mut runtime = SurrogateRuntime::new(setup.operator.clone());
    for sample in &setup.dataset.held_out {
        let (corrected, audit) = runtime.step(0, &sample.input).unwrap();
        assert_eq!(audit.correction.drift, 0.0);
        let error = corrected.relative_error(&sample.output);
        worst = worst.max(error);
        total += error;
        worst_increment = worst_increment
            .max(corrected.distance(&sample.output) / sample.output.distance(&sample.input));
    }
    let mean = total / setup.dataset.held_out.len() as f64;
    println!(
        "held-out ({}) per step: mean {:.3e} worst {:.3e} (relative to the step: worst {:.3e}); identity baseline worst {:.3e}",
        setup.dataset.held_out.len(),
        mean,
        worst,
        worst_increment,
        identity_error(&setup.dataset.held_out)
    );
    assert!(worst < 0.02, "held-out relative error {worst:e}");

    // What the multipliers learned: compare with the analytic diffusion symbol.
    let symbol = diffusion_symbol(
        setup.operator.basis(),
        setup.solver.alpha(),
        setup.solver.dt(),
        1.0 / setup.solver.nx() as f64,
        1.0 / setup.solver.ny() as f64,
    );
    let mut multiplier_gap = 0.0_f64;
    for (index, expected) in symbol.iter().enumerate() {
        let (p, q) = setup.operator.basis().mode_of(index);
        let learned = setup.operator.multiplier(p, q).unwrap();
        multiplier_gap = multiplier_gap.max((learned - expected).abs());
    }
    println!("learned multipliers vs analytic symbol: max |gap| {multiplier_gap:.3e}");

    // Long run from a held-out state, and the same run through the solver.
    let state = setup.dataset.held_out[0].input.clone();
    let initial_max = state.max_abs();
    let initial_total = ExactSum::of_field(&state).value();
    let mut runtime = SurrogateRuntime::new(setup.operator.clone());
    let report = runtime.run(&state, 200).unwrap();
    let mut reference = state.clone();
    for _ in 0..200 {
        reference = setup.solver.step(&reference);
    }
    let mut surrogate: Field = state.clone();
    for _ in 0..200 {
        surrogate = runtime.step(0, &surrogate).unwrap().0;
    }
    println!(
        "200 steps: max|T| ratio {:.6} (final max|T| {:.6}, initial {:.6}), exact drift {:?}, \
         worst fix-up {:.3e} % of range, worst field re-sum residue {:.3e}, \
         trajectory vs solver rel L2 {:.3e}, total before {:.17} after {:.17}",
        report.max_abs_ratio,
        surrogate.max_abs(),
        initial_max,
        report.max_drift,
        report.max_shift_percent_of_range,
        report.max_field_residual,
        surrogate.relative_error(&reference),
        initial_total,
        ExactSum::of_field(&surrogate).value()
    );
    println!(
        "first-step conservation defect: {:.3e}",
        report.audits[0].correction.defect
    );
    assert_eq!(report.max_drift, 0.0);
    assert_eq!(report.max_drift.to_bits(), 0.0_f64.to_bits());
    assert!(report.audits.iter().all(|a| a.correction.drift == 0.0));
    assert!(
        report.max_abs_ratio < 1.001,
        "field grew: {}",
        report.max_abs_ratio
    );
    assert!(surrogate.is_finite());

    // Speed on the same lattice, same one-step task.
    let reps = 200;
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
    let surrogate_step = started.elapsed().as_secs_f64() / reps as f64;
    println!(
        "speed ({}x{}): FVM {:.1} us/step, surrogate {:.1} us/step, ratio {:.3}",
        setup.solver.nx(),
        setup.solver.ny(),
        fvm * 1e6,
        surrogate_step * 1e6,
        surrogate_step / fvm
    );
    assert!(surrogate_step > 0.0 && fvm > 0.0);
    assert!(
        surrogate_step < 5.0 * fvm,
        "surrogate {:.1} us vs FVM {:.1} us",
        surrogate_step * 1e6,
        fvm * 1e6
    );

    // Error envelope: one step as the input's highest mode moves out of the band.
    let mut envelope = String::new();
    for modes in [2_usize, 4, 6, 7, 8, 10, 12] {
        let mut rng = physis_surrogate::data::Rng::new(9_000 + modes as u64);
        let input = physis_surrogate::data::smooth_field(32, 32, modes, &mut rng);
        let truth = setup.solver.step(&input);
        match setup.operator.step(&input) {
            Ok(predicted) => envelope.push_str(&format!(
                "\n  modes <= {modes:2}: accepted, rel L2 {:.2e}",
                predicted.relative_error(&truth)
            )),
            Err(error) => envelope.push_str(&format!("\n  modes <= {modes:2}: rejected ({error})")),
        }
    }
    println!("error envelope:{envelope}");

    // The regime must reject what it never saw.
    let mut rough = state.clone();
    for j in 0..rough.ny() {
        for i in 0..rough.nx() {
            let checker = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            rough.set(i, j, 1.0 + 0.2 * checker);
        }
    }
    assert!(setup.operator.step(&rough).is_err());
}
