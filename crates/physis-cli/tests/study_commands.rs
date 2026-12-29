//! End-to-end tests for the study commands: verify, converge,
//! uncertainty, validate, benchmark, inspect and compile --explain.
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fs, path::PathBuf};

fn temp_path(tag: &str, extension: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "physis-study-{tag}-{}-{nanos}.{extension}",
        std::process::id()
    ))
}

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/equations")
        .join(name)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(args)
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn arg_of(path: &std::path::Path) -> String {
    path.to_str().expect("temp path is UTF-8").to_owned()
}

#[test]
fn verify_oscillator_reports_counts() {
    let file = example("oscillator.phys");
    let out = invoke(&["verify", &arg_of(&file)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    for needle in [
        "fields: 2",
        "laws: 1",
        "solve_clauses: 1",
        "compiled_fields: 2",
    ] {
        assert!(
            report.contains(needle),
            "verify report missing {needle:?}: {report}"
        );
    }
}

#[test]
fn verify_broken_module_fails() {
    let file = temp_path("broken", "phys");
    fs::write(&file, "field broken").unwrap();
    let out = invoke(&["verify", &arg_of(&file)]);
    assert!(!out.status.success(), "broken module unexpectedly verified");
    assert!(stderr(&out).contains("error"), "{}", stderr(&out));
    let _ = fs::remove_file(&file);
}

#[test]
fn compile_explain_adds_lines_without_changing_default() {
    let file = example("oscillator.phys");
    let plain = invoke(&["compile", &arg_of(&file)]);
    assert!(plain.status.success(), "{}", stderr(&plain));
    let plain_out = stdout(&plain);
    assert!(!plain_out.contains("explain:"), "{plain_out}");
    let explained = invoke(&["compile", &arg_of(&file), "--explain"]);
    assert!(explained.status.success(), "{}", stderr(&explained));
    let explained_out = stdout(&explained);
    assert!(
        explained_out.starts_with(&plain_out),
        "explain output must extend the default plan: {explained_out}"
    );
    for needle in [
        "explain:",
        "field displacement: unit m, operators: source",
        "field speed: unit m/s, operators: source",
        "law Motion: 2 statement(s)",
        "solve Swing: timestep=fixed",
    ] {
        assert!(
            explained_out.contains(needle),
            "explain output missing {needle:?}: {explained_out}"
        );
    }
}

#[test]
fn converge_heat3d_fits_an_order() {
    let file = example("heat_3d.phys");
    let out = invoke(&[
        "converge",
        &arg_of(&file),
        "--grids",
        "4,8,16",
        "--observable",
        "temp",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("observable: temp"), "{report}");
    assert!(report.contains("(finest)"), "{report}");
    assert!(report.contains("fitted_order: "), "{report}");
    assert!(!report.contains("unavailable"), "{report}");
}

#[test]
fn converge_two_grids_reports_unavailable_order() {
    let file = example("oscillator.phys");
    let out = invoke(&["converge", &arg_of(&file), "--grids", "4,8"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("observable: displacement"), "{report}");
    assert!(report.contains("fitted_order: unavailable"), "{report}");
}

#[test]
fn converge_rejects_a_single_grid() {
    let file = example("oscillator.phys");
    let out = invoke(&["converge", &arg_of(&file), "--grids", "4"]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
}

#[test]
fn uncertainty_oscillator_prints_stats() {
    let file = example("oscillator.phys");
    let out = invoke(&[
        "uncertainty",
        &arg_of(&file),
        "--param",
        "displacement=1±0.01",
        "--samples",
        "8",
        "--seed",
        "42",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    for needle in [
        "observable: displacement",
        "samples: 8",
        "mean:",
        "std:",
        "q0.5:",
    ] {
        assert!(
            report.contains(needle),
            "uncertainty report missing {needle:?}: {report}"
        );
    }
}

#[test]
fn uncertainty_rejects_compound_initial_value() {
    let file = example("heat_3d.phys");
    let out = invoke(&[
        "uncertainty",
        &arg_of(&file),
        "--param",
        "temp=300±1",
        "--samples",
        "2",
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("plain numeric literal"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn validate_with_temp_csv_prints_tolerance_and_chi2_report() {
    let file = example("oscillator.phys");
    let csv = temp_path("dataset", "csv");
    fs::write(
        &csv,
        "field,value,uncertainty
displacement,0.0,0.001
",
    )
    .unwrap();
    let out = invoke(&["validate", &arg_of(&file), "--dataset", &arg_of(&csv)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("n: 1"), "{report}");
    assert!(report.contains("n_with_uncertainty: 1"), "{report}");
    for key in [
        "bias: ",
        "rmse: ",
        "tolerance_coverage: ",
        "chi2: ",
        "chi2_per_observation: ",
    ] {
        assert!(report.contains(key), "report missing {key:?}: {report}");
    }
    // The old statistical-sounding names must be gone.
    assert!(!report.contains("chi2_per_dof"), "{report}");
    assert!(
        !report.lines().any(|line| line.starts_with("coverage:")),
        "old coverage key still printed: {report}"
    );
    // With one observation, chi2_per_observation equals the raw chi2 sum.
    let field = |key: &str| -> f64 {
        report
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{key}: ")))
            .unwrap_or_else(|| panic!("missing {key:?} in {report}"))
            .parse()
            .unwrap_or_else(|_| panic!("unparseable {key:?} in {report}"))
    };
    let chi2 = field("chi2");
    let chi2_per_observation = field("chi2_per_observation");
    assert!((chi2 - chi2_per_observation).abs() < 1e-15);
    let _ = fs::remove_file(&csv);
}

#[test]
fn validate_zero_uncertainty_exact_match_reports_zero_chi2() {
    let file = example("oscillator.phys");
    let csv = temp_path("dataset-zero", "csv");
    fs::write(&csv, "field,value,uncertainty\ndisplacement,0.0,1.0\n").unwrap();
    let out = invoke(&["validate", &arg_of(&file), "--dataset", &arg_of(&csv)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    let bias: f64 = report
        .lines()
        .find_map(|line| line.strip_prefix("bias: "))
        .expect("bias line")
        .parse()
        .expect("numeric bias");
    // bias = prediction - 0.0, so substituting bias as the measurement gives
    // an exact match whose zero uncertainty is handled by the zero-residual
    // rule: covered, no observations with uncertainty, zero chi2.
    let exact = temp_path("dataset-exact", "csv");
    fs::write(
        &exact,
        format!("field,value,uncertainty\ndisplacement,{bias},0\n"),
    )
    .unwrap();
    let out = invoke(&["validate", &arg_of(&file), "--dataset", &arg_of(&exact)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("n: 1"), "{report}");
    assert!(report.contains("n_with_uncertainty: 0"), "{report}");
    assert!(report.contains("tolerance_coverage: 1"), "{report}");
    assert!(report.contains("chi2: 0"), "{report}");
    assert!(report.contains("chi2_per_observation: 0"), "{report}");
    let _ = fs::remove_file(&csv);
    let _ = fs::remove_file(&exact);
}

#[test]
fn validate_rejects_bad_csv() {
    let file = example("oscillator.phys");
    let csv = temp_path("bad-dataset", "csv");
    fs::write(&csv, "nope\n").unwrap();
    let out = invoke(&["validate", &arg_of(&file), "--dataset", &arg_of(&csv)]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("field,value,uncertainty"),
        "{}",
        stderr(&out)
    );
    let _ = fs::remove_file(&csv);
}

#[test]
fn inspect_checkpoint_report_and_garbage() {
    let file = example("oscillator.phys");
    let checkpoint = temp_path("inspect-checkpoint", "json");
    let _ = fs::remove_file(&checkpoint);
    let out = invoke(&[
        "run",
        &arg_of(&file),
        "--steps",
        "3",
        "--checkpoint-out",
        &arg_of(&checkpoint),
    ]);
    assert!(out.status.success(), "run failed: {}", stderr(&out));
    let out = invoke(&["inspect", &arg_of(&checkpoint)]);
    assert!(
        out.status.success(),
        "inspect checkpoint failed: {}",
        stderr(&out)
    );
    assert!(
        stdout(&out).contains("solver_id: physis-equations"),
        "{}",
        stdout(&out)
    );
    let _ = fs::remove_file(&checkpoint);

    let out = invoke(&["run", &arg_of(&file), "--steps", "3", "--json"]);
    assert!(out.status.success(), "run --json failed: {}", stderr(&out));
    let report_file = temp_path("inspect-report", "json");
    fs::write(&report_file, stdout(&out)).unwrap();
    let out = invoke(&["inspect", &arg_of(&report_file)]);
    assert!(
        out.status.success(),
        "inspect report failed: {}",
        stderr(&out)
    );
    let report = stdout(&out);
    assert!(report.contains("backend: "), "{report}");
    assert!(report.contains("grid: "), "{report}");
    let _ = fs::remove_file(&report_file);

    let garbage = temp_path("inspect-garbage", "txt");
    fs::write(&garbage, "hello").unwrap();
    let out = invoke(&["inspect", &arg_of(&garbage)]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("unsupported inspect target"),
        "{}",
        stderr(&out)
    );
    let _ = fs::remove_file(&garbage);
}

#[test]
fn inspect_zarr_directory_lists_arrays() {
    let dir = temp_path("inspect-zarr", "zarr");
    let array_dir = dir.join("temperature");
    fs::create_dir_all(&array_dir).unwrap();
    fs::write(dir.join("zarr.json"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(
        array_dir.join(".zarray"),
        r#"{"shape":[2, 3],"dtype":"<f8","chunks":[2, 3]}"#,
    )
    .unwrap();
    let out = invoke(&["inspect", &arg_of(&dir)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("arrays: 1"), "{report}");
    assert!(
        report.contains("array temperature: shape [2, 3]"),
        "{report}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn benchmark_scientific_from_repo_root() {
    let out = Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(["benchmark", "--suite", "scientific"])
        .current_dir(repo_root())
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("metrics: "), "{report}");
    assert!(report.contains("metric advection_2d_order: "), "{report}");
}

#[test]
fn benchmark_rejects_unknown_suite() {
    let out = invoke(&["benchmark", "--suite", "bogus"]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
}

#[test]
fn help_and_completions_document_study_commands() {
    let out = invoke(&["--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let help = stdout(&out);
    for needle in [
        "verify",
        "converge",
        "uncertainty",
        "validate",
        "benchmark",
        "inspect",
    ] {
        assert!(
            help.contains(needle),
            "top-level help missing {needle:?}: {help}"
        );
    }
    let out = invoke(&["uncertainty", "--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("plain numeric literal"),
        "{}",
        stdout(&out)
    );
    let out = invoke(&["validate", "--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("field,value,uncertainty"),
        "{}",
        stdout(&out)
    );
    let out = invoke(&["completions", "bash"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("converge"), "{}", stdout(&out));
    assert!(stdout(&out).contains("uncertainty"), "{}", stdout(&out));
}
fn sweep_means(report: &str, param: &str) -> Vec<f64> {
    let prefix = format!("{param}=");
    report
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .map(|line| {
            line.split("observable=")
                .nth(1)
                .unwrap_or_else(|| panic!("missing observable= in {line}"))
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("observable is not a number in {line}"))
        })
        .collect()
}

fn report_value(report: &str, prefix: &str) -> f64 {
    report
        .lines()
        .find_map(|line| line.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("missing {prefix} line in {report}"))
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("value after {prefix} is not a number in {report}"))
}

#[test]
fn sweep_oscillator_speed_means_increase() {
    let file = example("oscillator.phys");
    let out = invoke(&[
        "sweep",
        &arg_of(&file),
        "--param",
        "speed=0,0.5,1",
        "--observable",
        "displacement",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("observable: displacement"), "{report}");
    let means = sweep_means(&report, "speed");
    assert_eq!(means.len(), 3, "{report}");
    assert!(
        means.windows(2).all(|pair| pair[0] < pair[1]),
        "sweep means should strictly increase: {means:?} in {report}"
    );
}

#[test]
fn sweep_unknown_param_and_observable_exit_2() {
    let file = example("oscillator.phys");
    let out = invoke(&["sweep", &arg_of(&file), "--param", "nope=1,2"]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("nope"), "{}", stderr(&out));
    let out = invoke(&[
        "sweep",
        &arg_of(&file),
        "--param",
        "displacement=1",
        "--observable",
        "nope",
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("nope"), "{}", stderr(&out));
}

#[test]
fn optimize_oscillator_within_bounds_improves_objective() {
    let file = example("oscillator.phys");
    // Objective at the initial guess, via sweep on the same param.
    let out = invoke(&[
        "sweep",
        &arg_of(&file),
        "--param",
        "displacement=0.5",
        "--observable",
        "speed",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let initial_objective = sweep_means(&stdout(&out), "displacement")[0];
    let out = invoke(&[
        "optimize",
        &arg_of(&file),
        "--param",
        "displacement=0.5",
        "--objective",
        "speed",
        "--mode",
        "minimize",
        "--bounds",
        "0:2",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    let param = report_value(&report, "displacement=");
    let objective = report_value(&report, "objective_value: ");
    assert!(
        (0.0..=2.0).contains(&param),
        "result param {param} outside bounds [0, 2]: {report}"
    );
    assert!(
        param >= 1.9,
        "minimising speed should move displacement to the upper bound: {report}"
    );
    assert!(
        objective <= initial_objective,
        "objective {objective} worse than initial {initial_objective}: {report}"
    );
    assert!(report.contains("iterations: "), "{report}");
}

#[test]
fn optimize_without_initial_exits_2() {
    let file = example("oscillator.phys");
    let out = invoke(&[
        "optimize",
        &arg_of(&file),
        "--param",
        "displacement",
        "--objective",
        "speed",
        "--mode",
        "minimize",
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("--initial"), "{}", stderr(&out));
}

#[test]
fn optimize_two_params_with_initial_flags() {
    // Tolerance 2 exceeds the initial gradient norm (about 1), so BFGS
    // stops at the guess: this covers repeated --param/--initial/--bounds
    // plumbing without depending on bound-seeking iterations.
    let file = example("oscillator.phys");
    let out = invoke(&[
        "optimize",
        &arg_of(&file),
        "--param",
        "displacement",
        "--param",
        "speed",
        "--initial",
        "0.5",
        "--initial",
        "0",
        "--objective",
        "speed",
        "--mode",
        "minimize",
        "--bounds",
        "0:2",
        "--bounds",
        "-1:1",
        "--tolerance",
        "2",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    let displacement = report_value(&report, "displacement=");
    let speed = report_value(&report, "speed=");
    assert!((0.0..=2.0).contains(&displacement), "{report}");
    assert!((-1.0..=1.0).contains(&speed), "{report}");
    let objective = report_value(&report, "objective_value: ");
    assert!(objective < -0.49 && objective > -0.51, "{report}");
    assert!(report.contains("iterations: 0"), "{report}");
}

#[test]
fn sweep_and_optimize_help_document_restrictions() {
    let out = invoke(&["--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let help = stdout(&out);
    for needle in ["sweep", "optimize"] {
        assert!(
            help.contains(needle),
            "top-level help missing {needle:?}: {help}"
        );
    }
    for command in ["sweep", "optimize"] {
        let out = invoke(&[command, "--help"]);
        assert!(out.status.success(), "{}", stderr(&out));
        let help = stdout(&out);
        for needle in [
            "plain numeric literal",
            "Equation programs only",
            "CPU in-process runs",
        ] {
            assert!(
                help.contains(needle),
                "{command} help missing {needle:?}: {help}"
            );
        }
    }
    let out = invoke(&["completions", "bash"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("sweep"), "{}", stdout(&out));
    assert!(stdout(&out).contains("optimize"), "{}", stdout(&out));
}
