//! Acceptance tests for `physis run --upscale K`: the 2D conduction steady
//! solve is upscaled through `physis-scale`, its effective tensors pass the
//! arithmetic/harmonic bounds check, the optional zoom is counted, and the
//! coarse and zoomed errors are compared with the dense fine reference.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

fn example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(name)
}

fn physis(arguments: &[&str]) -> Output {
    Command::new(EXE)
        .args(arguments)
        .output()
        .expect("the physis binary runs")
}

fn run_conduction(extra: &[&str]) -> Output {
    let file = example("conduction_2d.phys");
    let mut arguments = vec!["run", file.to_str().expect("utf-8 path")];
    arguments.extend_from_slice(extra);
    physis(&arguments)
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Parses a `key: value` report line.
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

/// Reads `"key": <number>` from a JSON object.
fn json_number(body: &str, key: &str) -> f64 {
    let marker = format!("\"{key}\":");
    let start = body
        .find(&marker)
        .unwrap_or_else(|| panic!("JSON has no `{key}`:\n{body}"))
        + marker.len();
    let value: String = body[start..]
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E'))
        .collect();
    value
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not a JSON number {value:?}: {error}"))
}

#[test]
fn upscale_reports_bounds_zoom_and_l2_errors() {
    let output = run_conduction(&["--upscale", "8", "--grid", "64"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "--upscale 8 must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let text = stdout(&output);
    assert!(text.contains("upscale ratio: 8"), "{text}");
    assert!(text.contains("coarse grid: 8 x 8 cells"), "{text}");
    assert!(
        text.contains("effective tensors: 64 cells, bounds check: ok"),
        "{text}"
    );

    let coarse = value_after(&text, "L2 error (coarse):");
    let zoomed = value_after(&text, "L2 error (zoomed):");
    assert!(
        coarse > 0.0 && coarse < 0.05,
        "coarse L2 error {coarse} is not in range"
    );
    assert!(
        zoomed.is_finite() && zoomed >= 0.0,
        "zoomed L2 error {zoomed} is not finite"
    );

    let cells = value_after(&text, "zoom cells:") as usize;
    let steps = value_after(&text, "zoom steps:") as usize;
    let rounds = value_after(&text, "zoom rounds:") as usize;
    assert!(
        cells > 0,
        "the default threshold must demand cells:\n{text}"
    );
    assert!(steps >= cells, "each demanded cell needs at least one step");
    assert!(rounds >= 1);
    assert!(text.contains("zoom converged: true"), "{text}");
}

#[test]
fn zoom_threshold_controls_demand_and_keeps_the_coarse_error() {
    let default = run_conduction(&["--upscale", "8", "--grid", "64"]);
    let low = run_conduction(&["--upscale", "8", "--grid", "64", "--zoom-threshold", "0.01"]);
    let none = run_conduction(&["--upscale", "8", "--grid", "64", "--zoom-threshold", "1e9"]);
    assert_eq!(default.status.code(), Some(0), "{}", stderr(&default));
    assert_eq!(low.status.code(), Some(0), "{}", stderr(&low));
    assert_eq!(none.status.code(), Some(0), "{}", stderr(&none));

    let default_cells = value_after(&stdout(&default), "zoom cells:") as usize;
    let low_cells = value_after(&stdout(&low), "zoom cells:") as usize;
    let none_cells = value_after(&stdout(&none), "zoom cells:") as usize;
    assert!(
        low_cells > default_cells,
        "a lower threshold must zoom more cells ({low_cells} vs {default_cells})"
    );
    assert_eq!(none_cells, 0, "an unreachable threshold zooms nothing");
    assert!(stdout(&none).contains("L2 error (zoomed): none"));

    let coarse_default = value_after(&stdout(&default), "L2 error (coarse):");
    let coarse_none = value_after(&stdout(&none), "L2 error (coarse):");
    assert!(
        (coarse_default - coarse_none).abs() < 1e-12,
        "zoom must not change the coarse-only error"
    );
}

#[test]
fn upscale_json_matches_the_text_report() {
    let text_output = run_conduction(&["--upscale", "8", "--grid", "64"]);
    let json_output = run_conduction(&["--upscale", "8", "--grid", "64", "--json"]);
    assert_eq!(
        text_output.status.code(),
        Some(0),
        "{}",
        stderr(&text_output)
    );
    assert_eq!(
        json_output.status.code(),
        Some(0),
        "{}",
        stderr(&json_output)
    );
    let text = stdout(&text_output);
    let body = stdout(&json_output);

    assert!(body.contains("\"bounds_check\": \"ok\""), "{body}");
    assert_eq!(json_number(&body, "upscale_ratio"), 8.0);
    assert_eq!(json_number(&body, "cells_checked"), 64.0);
    assert!(
        body.contains("\"coarse_grid\": {\"nx\": 8, \"ny\": 8}"),
        "{body}"
    );
    assert_eq!(
        json_number(&body, "l2_error_coarse"),
        value_after(&text, "L2 error (coarse):")
    );
    assert_eq!(
        json_number(&body, "l2_error_zoomed"),
        value_after(&text, "L2 error (zoomed):")
    );
    assert_eq!(
        json_number(&body, "cells"),
        value_after(&text, "zoom cells:")
    );
    assert_eq!(
        json_number(&body, "steps"),
        value_after(&text, "zoom steps:")
    );
}

#[test]
fn upscale_rejects_unsupported_inputs() {
    let bad_ratio = run_conduction(&["--upscale", "7"]);
    assert_eq!(bad_ratio.status.code(), Some(2), "{}", stderr(&bad_ratio));
    assert!(
        stderr(&bad_ratio).contains("divisible by 7"),
        "{}",
        stderr(&bad_ratio)
    );

    let zero = run_conduction(&["--upscale", "0"]);
    assert_eq!(zero.status.code(), Some(2), "{}", stderr(&zero));
    assert!(
        stderr(&zero).contains("positive factor"),
        "{}",
        stderr(&zero)
    );

    let sphere = example("hot_sphere_3d.phys");
    let non_thermal = physis(&[
        "run",
        sphere.to_str().expect("utf-8 path"),
        "--upscale",
        "8",
    ]);
    assert_eq!(
        non_thermal.status.code(),
        Some(2),
        "{}",
        stderr(&non_thermal)
    );
    assert!(
        stderr(&non_thermal).contains("only supports the 2D conduction thermal path"),
        "{}",
        stderr(&non_thermal)
    );

    let missing = run_conduction(&["--zoom-threshold", "1.0"]);
    assert_eq!(missing.status.code(), Some(2), "{}", stderr(&missing));

    let conflict = run_conduction(&["--upscale", "8", "--tiles", "2", "2"]);
    assert_eq!(conflict.status.code(), Some(2), "{}", stderr(&conflict));

    let export = run_conduction(&[
        "--upscale",
        "8",
        "--grid",
        "64",
        "--png",
        "/tmp/physis-upscale.png",
    ]);
    assert_eq!(export.status.code(), Some(2), "{}", stderr(&export));
    assert!(
        stderr(&export).contains("export flags are not supported with --upscale"),
        "{}",
        stderr(&export)
    );
}

#[test]
fn single_coarse_cell_has_no_resolved_gradient() {
    let output = run_conduction(&[
        "--grid",
        "32",
        "--upscale",
        "32",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(!stdout(&output).contains("NaN"));
}
