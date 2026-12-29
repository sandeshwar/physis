//! The CPU equation run path executes through `physis_runtime::Session`
//! (one internal equations step per committed session step) and must
//! produce outcomes identical to a direct uninterrupted
//! `physis_equations::run`: same steps, simulated time, max Courant and
//! bitwise-equal final field values. Programs outside the session
//! eligibility bounds (non-dispatchable tensor laws; see
//! `physis_runtime::equations`) keep the direct path and therefore
//! also match, without a session checkpoint.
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
    physis_runtime::equations::summarize(config, solution, "cpu".into()).expect("direct summary")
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
    session_matches_direct_config(label, config);
}

fn session_matches_direct_config(label: &str, config: EquationConfig) {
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

/// Compile-API config for programs the runtime `lower` path does not
/// yet route to equations (tensor classifications have no scalar
/// evolution equation to pick as output): build the program with
/// `physis_equations::compile` directly, as the classification tests
/// do.
fn compiled_config(source: &str, cells: usize, output: usize) -> EquationConfig {
    let items = physis_syntax::parse(source).expect("test source parses");
    let program = physis_equations::compile(&items, Some(cells)).expect("test source compiles");
    EquationConfig { program, output }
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
fn auto_nonconstant_diffusion_session_loop_matches_direct() {
    // Automatic selection with a state-dependent self-diffusion
    // coefficient: the selection made at leg initialization is
    // pinned across chunks, so the session path stays bitwise
    // identical to the direct run's single selection.
    let source = concat!(
        "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
        "field temp : Scalar<K> @Cell over P = 300<K> + 10<K> * cos(3.141592653589793 * x[0] / 1<m>)\n",
        "law Heat() over P { \u{2202}temp/\u{2202}t == div((0.01<m\u{00B2}/s> * (1 + temp / 1<K>)) * grad(temp)) }\n",
        "solve Relax for 0.05<s> { integrator: auto }",
    );
    session_matches_direct("auto_nonconstant_diffusion", source, Some(4));
}

#[test]
fn time_dependent_source_session_loop_matches_direct() {
    // Explicit time forcing: the seeded compensated clock makes
    // every chunk's stage times (including the second stage at the
    // predicted time) match the direct run bit-for-bit.
    let source = concat!(
        "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
        "field y : Scalar<1> @Cell over P = 1<1>\n",
        "law Decay() over P { \u{2202}y/\u{2202}t == -y / 1<s> + sin(t / 1<s>) / 1<s> }\n",
        "solve Run for 1<s> { timestep: fixed(dt: 1<ms>) }",
    );
    session_matches_direct("time_dependent", source, Some(2));
}

#[test]
fn pointwise_dae_session_loop_matches_direct() {
    // Nonlinear pointwise algebraic law `z * z == y` (from the
    // equations classification tests): algebraic fields ride in the
    // carried state and the per-chunk Newton re-projection is
    // idempotent on the accepted manifold state. Equivalence is to
    // the Newton tolerance, not bitwise: the direct run's persistent
    // stage workspace guesses the algebraic solve from the previous
    // accepted state, while a fresh chunk workspace guesses from
    // the current one, and the 1e-12-scaled Newton termination makes
    // the converged iterates differ at that level (measured drift
    // < 2e-13 here; asserted < 1e-12). Steps, time and max Courant
    // still match exactly.
    let source = r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 3<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z * z == y }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#;
    let config = config_from(source, Some(2));
    let expected = direct_outcome(&config);
    let actual =
        simulate::execute(&Config::Equations(Box::new(config)), None).expect("session execute");
    assert_eq!(actual.steps, expected.steps, "pointwise_dae: steps");
    assert_eq!(
        actual.simulated_seconds, expected.simulated_seconds,
        "pointwise_dae: simulated seconds"
    );
    assert_eq!(
        actual.max_courant, expected.max_courant,
        "pointwise_dae: max courant"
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
    let mut max_drift = 0.0f64;
    for ((_, a), (_, b)) in actual_fields.iter().zip(expected_fields) {
        for (x, y) in a.iter().zip(b) {
            max_drift = max_drift.max((x - y).abs());
        }
    }
    assert!(
        max_drift < 1e-12,
        "pointwise_dae: drift {max_drift:e} exceeds the documented 1e-12 tolerance"
    );
    assert!(
        actual
            .equations
            .as_ref()
            .expect("report")
            .session_checkpoint()
            .is_some(),
        "pointwise_dae: eligible program must carry a session checkpoint"
    );
}

#[test]
fn time_dependent_stability_limited_session_loop_matches_direct() {
    // Stability-limited steps (including second-stage step-size
    // retries) with a time-dependent diffusion coefficient: the
    // seeded clock replica keeps every internal step size and
    // stage time identical to the direct run.
    let source = concat!(
        "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
        "field temp : Scalar<K> @Cell over P = 300<K> + 10<K> * cos(3.141592653589793 * x[0] / 1<m>)\n",
        "law Heat() over P { \u{2202}temp/\u{2202}t == div((0.01<m\u{00B2}/s> * (1 + 0.5 * sin(t / 1<s>))) * grad(temp)) }\n",
        "solve Run for 0.05<s> { timestep: local_cfl(max_courant: 0.4) }",
    );
    session_matches_direct("time_dependent_stability_limited", source, Some(4));
}

#[test]
fn isotropic_elasticity_session_loop_matches_direct() {
    // Isotropic elasticity (from the equations classification tests):
    // the stepper advances `tensor::Elasticity2d` directly from the
    // carried displacement/velocity/stress state, one library step
    // per session step.
    let source = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³> }
field u : Vector<m> @Edge over Sheet = (0.1, -0.05)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;
    session_matches_direct_config("isotropic_elasticity", compiled_config(source, 4, 0));
}

#[test]
fn thermoelastic_session_loop_matches_direct() {
    // Thermoelastic dispatch: the temperature field is carried in
    // the state and re-seeded frozen into the tensor simulator on
    // every chunk, exactly as the direct dispatch holds it.
    let source = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³>, alpha: 12e-6<1/K>, t_ref: 293.15<K> }
field u : Vector<m> @Edge over Sheet = (0, 0)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field temp : Scalar<K> @Cell over Sheet = 313.15<K>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    let thermal_stress : SymTensor<Pa> = -2 * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;
    session_matches_direct_config("thermoelastic", compiled_config(source, 4, 0));
}

#[test]
fn tensor_law_program_stays_direct_and_errors() {
    // Non-dispatchable tensor law: eligibility keeps the direct
    // path, whose explicit not-executed error surfaces verbatim
    // (the session loop must not mask it).
    let source = r#"
domain Chamber : Volume2D<m> [box: (0..1, 0..1)]
material Air { rho0: 1.204<kg/m³>, mu: 1.825e-5<Pa*s> }
field v : Vector<m/s> @Edge over Chamber = (0, 0)<m/s>
field p : Scalar<Pa> @Cell over Chamber = 101325<Pa>
field sigma : SymTensor<Pa> over Chamber
law FluidMomentum(m: Air) over Chamber {
    let tau : SymTensor<Pa> = -p * I + m.mu * (grad(v) + transpose(grad(v)))
    d/dt(v) == div(sigma) / m.rho0
}
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#;
    let config = compiled_config(source, 2, 0);
    let error = simulate::execute(&Config::Equations(Box::new(config)), None)
        .expect_err("tensor-law program must error on the direct path");
    assert!(error.contains("TensorLaw"), "{error}");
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
        physis_runtime::equations::summarize(&config, solution, "cpu".into()).expect("summary")
    };
    // First leg through the session driver with a step cap,
    // checkpointed exactly as `run --checkpoint-out` writes it.
    let partial = physis_runtime::equations::execute_from_state(&config, &[], 0.0, Some(3))
        .expect("partial leg");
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
    let resumed = physis_runtime::equations::execute_from_state(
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

#[test]
fn isotropic_elasticity_split_resume_matches_uninterrupted_run() {
    // Continuation legs for elasticity dispatch programs build the
    // carried state directly from checkpoint fields (the runtime
    // rejects overrides for these programs) and step the tensor
    // library from it; the split run matches the uninterrupted
    // direct run bit-for-bit.
    let source = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³> }
field u : Vector<m> @Edge over Sheet = (0.1, -0.05)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;
    let config = compiled_config(source, 4, 0);
    let full = direct_outcome(&config);
    let partial = physis_runtime::equations::execute_from_state(&config, &[], 0.0, Some(3))
        .expect("partial leg");
    assert_eq!(partial.steps, 3);
    let checkpoint = partial
        .equations
        .as_ref()
        .expect("report")
        .session_checkpoint()
        .expect("partial session checkpoint")
        .clone();
    let per_field: Vec<(String, Vec<f64>)> = checkpoint
        .fields
        .iter()
        .filter(|(name, _)| name != "values")
        .cloned()
        .collect();
    let resumed = physis_runtime::equations::execute_from_state(
        &config,
        &per_field,
        checkpoint.time,
        Some(full.steps - 3),
    )
    .expect("resume leg");
    assert_eq!(resumed.steps, full.steps - 3);
    assert_eq!(resumed.simulated_seconds, full.simulated_seconds);
    assert_eq!(
        resumed
            .equations
            .as_ref()
            .expect("report")
            .checkpoint_fields(),
        full.equations.as_ref().expect("report").checkpoint_fields(),
        "split-run elasticity fields must be bitwise identical"
    );
}
