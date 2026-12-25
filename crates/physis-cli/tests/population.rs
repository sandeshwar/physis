//! End-to-end analytic comparison for a stochastic `population` run.
//!
//! The example declares a linear birth–death process with `b = 0.5 /s`,
//! `d = 0.1 /s`, `N0 = 100` over 5 s. The chemical master equation has
//! `E[N(t)] = N0 exp((b - d) t)` and
//! `Var[N(t)] = N0 (b + d)/(b - d) exp((b - d) t) (exp((b - d) t) - 1)`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/population_growth.phys")
}

fn physis(arguments: &[&str]) -> Output {
    Command::new(EXE)
        .args(arguments)
        .output()
        .expect("the physis binary runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Parses the first number after `key:` in a text report.
fn value_after(text: &str, key: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let (_, value) = line.split_once(':').expect("report lines are `key: value`");
    value
        .split_whitespace()
        .next()
        .expect("a value follows the colon")
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not a number in {line:?}: {error}"))
}

/// Parses a numeric JSON field by name.
fn json_number(text: &str, key: &str) -> f64 {
    let needle = format!("\"{key}\": ");
    let start = text
        .find(&needle)
        .unwrap_or_else(|| panic!("JSON has no `{key}`:\n{text}"))
        + needle.len();
    let rest = &text[start..];
    let end = rest.find([',', '}', '\n']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not a number: {error}"))
}

fn analytic() -> (f64, f64) {
    let (initial, birth, death, time) = (100.0_f64, 0.5_f64, 0.1_f64, 5.0_f64);
    let growth = birth - death;
    let exp = (growth * time).exp();
    let mean = initial * exp;
    let variance = initial * (birth + death) / growth * exp * (exp - 1.0);
    (mean, variance.sqrt())
}

#[test]
fn growth_matches_the_analytic_birth_death_mean_and_std() {
    let file = example();
    let path = file.to_str().expect("utf-8 path");
    let output = physis(&["run", path, "--backend", "cpu"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "population run failed:\n{}\n{}",
        stdout(&output),
        stderr(&output)
    );
    let report = stdout(&output);

    let mean = value_after(&report, "mean final count");
    let std = value_after(&report, "std final count");
    let (analytic_mean, analytic_std) = analytic();

    let mean_error = (mean - analytic_mean).abs() / analytic_mean;
    let std_error = (std - analytic_std).abs() / analytic_std;
    assert!(
        mean_error < 0.05,
        "mean final count {mean} vs analytic {analytic_mean} (relative error {mean_error:.3})"
    );
    assert!(
        std_error < 0.15,
        "std final count {std} vs analytic {analytic_std} (relative error {std_error:.3})"
    );
    assert!(
        report.contains("ledger: initial") && report.contains("(exact: true, residual 0)"),
        "the integer ledger must close exactly:\n{report}"
    );
}

#[test]
fn the_json_report_carries_the_same_statistics_and_ledger() {
    let file = example();
    let path = file.to_str().expect("utf-8 path");
    let output = physis(&["run", path, "--backend", "cpu", "--json"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "population JSON run failed:\n{}\n{}",
        stdout(&output),
        stderr(&output)
    );
    let report = stdout(&output);
    let (analytic_mean, analytic_std) = analytic();

    let mean = json_number(&report, "mean_final_count");
    let std = json_number(&report, "std_final_count");
    assert!((mean - analytic_mean).abs() / analytic_mean < 0.05);
    assert!((std - analytic_std).abs() / analytic_std < 0.15);
    assert!(report.contains("\"population\": {"));
    assert!(report.contains("\"ledger\": {"));
    assert!(report.contains("\"exact\": true"));
    assert_eq!(json_number(&report, "initial_count"), 100.0);
    assert_eq!(json_number(&report, "replicates"), 400.0);
}
