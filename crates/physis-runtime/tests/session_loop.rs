//! The CPU equation run path executes through `physis_runtime::Session`
//! (one internal equations step per committed session step) and must
//! produce outcomes identical to a direct uninterrupted
//! `physis_equations::run`: same steps, simulated time, max Courant and
//! bitwise-equal final field values. Programs outside the session
//! eligibility bounds (see `physis_runtime::equations`) keep the direct
//! path and therefore also match, without a session checkpoint.
use physis_runtime::lower::{self, Config, EquationConfig};
use physis_runtime::simulate::{self, Outcome};

fn config_from(source: &str, grid: Option<usize>) -> EquationConfig {
    let items = physis_syntax::parse(source).expect("test source parses");
    match lower::lower_with_grid(&items, grid).expect("test source lowers") {
        Config::Equations(config) => *config,
        _ => panic!("test source must lower to equations"),
    }
}

fn direct_outcome(config: &EquationConfig) -> Outcome {
    let solution =
        physis_equations::run(&config.program, None, |_, _, _| Ok(())).expect("direct run");
    simulate::equations::summarize(config, solution, "cpu".into()).expect("direct summary")
}

fn assert_identical(label: &str, actual: &Outcome, expected: &Outcome) {
    assert_eq!(actual.steps, expected.steps, "{label}: steps");
    assert_eq!(
        actual.simulated_seconds, expected.simulated_seconds,
        "{label}: simulated seconds"
    );
    assert_eq!(
        actual.max_courant, expected.max_courant,
        "{label}: max courant"
    );
    let actual_fields = actual
        .equations
        .as_ref()
        .expect("equations report")
        .checkpoint_fields();
    let expected_fields = expected
        .equations
        .as_ref()
        .expect("equations report")
        .checkpoint_fields();
    assert_eq!(
        actual_fields, expected_fields,
        "{label}: final field values must be bitwise identical"
    );
}

fn session_matches_direct(label: &str, source: &str, grid: Option<usize>) {
    let config = config_from(source, grid);
    let expected = direct_outcome(&config);
    let actual =
        simulate::execute(&Config::Equations(Box::new(config)), None).expect("session execute");
    assert_identical(label, &actual, &expected);
    let report = actual.equations.as_ref().expect("equations report");
    let checkpoint = report
        .session_checkpoint()
        .expect("eligible program must carry a session checkpoint");
    assert_eq!(checkpoint.solver_id, "physis-equations");
    assert_eq!(checkpoint.step, expected.steps as u64);
    assert_eq!(checkpoint.time, expected.simulated_seconds);
    assert_eq!(checkpoint.rng_state, 0);
    assert_eq!(checkpoint.fields, *report.checkpoint_fields());
}

#[test]
fn oscillator_fixed_step_session_loop_matches_direct() {
    session_matches_direct(
        "oscillator",
        include_str!("../../../examples/equations/oscillator.phys"),
        None,
    );
}

#[test]
fn heat_stability_limited_session_loop_matches_direct() {
    // Tighten the Courant target so the run takes many
    // stability-limited internal steps on a small grid.
    let source = include_str!("../../../examples/equations/heat_3d.phys")
        .replace("max_courant: 0.5", "max_courant: 0.001");
    session_matches_direct("heat", &source, Some(6));
}

#[test]
fn stiff_exchange_auto_imex_session_loop_matches_direct() {
    session_matches_direct(
        "stiff_exchange",
        include_str!("../../../examples/equations/stiff_exchange.phys"),
        None,
    );
}

#[test]
fn global_newton_session_loop_matches_direct() {
    session_matches_direct(
        "global_newton",
        include_str!("../../../examples/equations/global_newton.phys"),
        None,
    );
}

#[test]
fn ineligible_program_keeps_direct_path_without_session_checkpoint() {
    // Automatic selection with a state-dependent self-diffusion
    // coefficient is outside the session eligibility bounds, so the
    // run stays on the direct path (identical outcome, no session
    // checkpoint attached).
    let source = concat!(
        "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
        "field temp : Scalar<K> @Cell over P = 300<K> + 10<K> * cos(3.141592653589793 * x[0] / 1<m>)\n",
        "law Heat() over P { \u{2202}temp/\u{2202}t == div((0.01<m\u{00B2}/s> * (1 + temp / 1<K>)) * grad(temp)) }\n",
        "solve Relax for 0.05<s> { integrator: auto }",
    );
    let config = config_from(source, Some(4));
    let expected = direct_outcome(&config);
    let actual = simulate::execute(&Config::Equations(Box::new(config)), None).expect("execute");
    assert_identical("ineligible", &actual, &expected);
    assert!(
        actual
            .equations
            .as_ref()
            .expect("report")
            .session_checkpoint()
            .is_none()
    );
}

#[test]
fn split_resume_leg_matches_uninterrupted_run() {
    let config = config_from(
        include_str!("../../../examples/equations/oscillator.phys"),
        None,
    );
    let full = {
        let solution =
            physis_equations::run(&config.program, None, |_, _, _| Ok(())).expect("direct run");
        simulate::equations::summarize(&config, solution, "cpu".into()).expect("summary")
    };
    // First leg through the session driver with a step cap,
    // checkpointed exactly as `run --checkpoint-out` writes it.
    let partial =
        simulate::equations::execute_from_state(&config, &[], 0.0, Some(3)).expect("partial leg");
    assert_eq!(partial.steps, 3);
    let report = partial.equations.as_ref().expect("report");
    let checkpoint = report
        .session_checkpoint()
        .expect("partial session checkpoint")
        .clone();
    assert_eq!((checkpoint.step, checkpoint.rng_state), (3, 0));
    let per_field: Vec<(String, Vec<f64>)> = checkpoint
        .fields
        .iter()
        .filter(|(name, _)| name != "values")
        .cloned()
        .collect();
    // Continuation leg through the same session driver.
    let resumed = simulate::equations::execute_from_state(
        &config,
        &per_field,
        checkpoint.time,
        Some(full.steps - 3),
    )
    .expect("resume leg");
    assert_eq!(resumed.steps, full.steps - 3);
    assert_eq!(resumed.simulated_seconds, full.simulated_seconds);
    let resumed_fields = resumed
        .equations
        .as_ref()
        .expect("report")
        .checkpoint_fields();
    let full_fields = full.equations.as_ref().expect("report").checkpoint_fields();
    let mut max_drift = 0.0f64;
    for ((_, a), (_, b)) in resumed_fields.iter().zip(full_fields) {
        for (x, y) in a.iter().zip(b) {
            max_drift = max_drift.max((x - y).abs());
        }
    }
    assert!(max_drift < 1e-12, "split-run drift {max_drift:e}");
}
