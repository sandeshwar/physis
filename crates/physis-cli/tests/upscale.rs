//! Acceptance tests for `physis run --upscale K` on the 2D and 3D conduction
//! steady solves: the fields are upscaled through `physis-scale`, the effective
//! tensors pass the arithmetic/harmonic bounds check, the optional zoom is
//! counted, and the coarse and zoomed errors are compared with the dense fine
//! reference.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

/// A small 3D conduction module with a steel sphere in water: no momentum law,
/// so the run stays on the 3D conduction path.
const CONDUCTION_3D: &str = r"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 2mm..10cm]

material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 25<cm>), pos: (0.5, 0.5, 0.5)<m>,
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}

law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇Sphere.T_s · n_out)|_S
}

solve ThermalDrop for 0.1<s> {
    timestep : local_cfl(max_courant: 0.5)
}
";

/// A uniquely named `.phys` file that removes itself.
struct TempPhys {
    path: PathBuf,
}

impl TempPhys {
    fn new(source: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "physis-cli-upscale-{}-{id}.phys",
            std::process::id()
        ));
        fs::write(&path, source).expect("the fixture is writable");
        Self { path }
    }

    fn run_with(&self, extra: &[&str]) -> Output {
        let mut arguments = vec!["run", self.path.to_str().expect("utf-8 path")];
        arguments.extend_from_slice(extra);
        physis(&arguments)
    }
}

impl Drop for TempPhys {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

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

    let sphere = example("hot_sphere_2d.phys");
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
        stderr(&non_thermal).contains("only supports the 2D and 3D conduction thermal paths"),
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

fn run_conduction_3d(extra: &[&str]) -> Output {
    let module = TempPhys::new(CONDUCTION_3D);
    module.run_with(extra)
}

#[test]
fn upscale_3d_reports_bounds_zoom_and_l2_errors() {
    let output = run_conduction_3d(&["--upscale", "8", "--grid", "16"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "--upscale 8 must succeed on the 3D conduction path:\nstderr:\n{}",
        stderr(&output)
    );
    let text = stdout(&output);
    assert!(text.contains("grid: 16 x 16 x 16 cells"), "{text}");
    assert!(text.contains("upscale ratio: 8"), "{text}");
    assert!(text.contains("coarse grid: 2 x 2 x 2 cells"), "{text}");
    assert!(
        text.contains("effective tensors: 8 cells, bounds check: ok"),
        "{text}"
    );

    let coarse = value_after(&text, "L2 error (coarse):");
    let zoomed = value_after(&text, "L2 error (zoomed):");
    assert!(
        coarse.is_finite() && coarse > 0.0,
        "coarse L2 error {coarse} is not positive and finite"
    );
    assert!(
        zoomed.is_finite() && zoomed >= 0.0,
        "zoomed L2 error {zoomed} is not finite"
    );

    let cells = value_after(&text, "zoom cells:") as usize;
    let rounds = value_after(&text, "zoom rounds:") as usize;
    let steps = value_after(&text, "zoom steps:") as usize;
    assert!(
        cells > 0,
        "the default threshold must demand cells:\n{text}"
    );
    assert!(steps >= cells, "each demanded cell needs at least one step");
    assert!(rounds >= 1);
    assert!(text.contains("zoom converged: true"), "{text}");
}

#[test]
fn upscale_3d_json_matches_the_text_report() {
    let text_output = run_conduction_3d(&["--upscale", "8", "--grid", "16"]);
    let json_output = run_conduction_3d(&["--upscale", "8", "--grid", "16", "--json"]);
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
    assert_eq!(json_number(&body, "cells_checked"), 8.0);
    assert!(
        body.contains("\"coarse_grid\": {\"nx\": 2, \"ny\": 2, \"nz\": 2}"),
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
fn upscale_3d_rejects_unsupported_inputs() {
    let indivisible = run_conduction_3d(&["--upscale", "8", "--grid", "12"]);
    assert_eq!(
        indivisible.status.code(),
        Some(2),
        "{}",
        stderr(&indivisible)
    );
    assert!(
        stderr(&indivisible).contains("divisible by 8"),
        "{}",
        stderr(&indivisible)
    );

    let coupled = example("hot_sphere_3d.phys");
    let flow = physis(&[
        "run",
        coupled.to_str().expect("utf-8 path"),
        "--grid",
        "32",
        "--upscale",
        "8",
    ]);
    assert_eq!(flow.status.code(), Some(2), "{}", stderr(&flow));
    assert!(
        stderr(&flow).contains("only supports the 2D and 3D conduction thermal paths"),
        "{}",
        stderr(&flow)
    );
}

/// A small 3D conduction module whose hot sphere sits off-centre so the
/// 2x2x2 coarse grid carries a macro gradient and the runtime spawns patches.
const CONDUCTION_3D_OFFSET: &str = r"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 2mm..10cm]

material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 25<cm>), pos: (0.25, 0.25, 0.25)<m>,
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}

law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇Sphere.T_s · n_out)|_S
}

solve ThermalDrop for 0.1<s> {
    timestep : local_cfl(max_courant: 0.5)
}
";

#[test]
fn zoom_runtime_2d_reports_rounds_steps_retired_and_l2() {
    let output = run_conduction(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "64",
        "--steps",
        "4",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "--zoom-runtime must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let text = stdout(&output);
    assert!(text.contains("backend: cpu (upscale runtime)"), "{text}");
    assert!(text.contains("upscale ratio: 8"), "{text}");
    assert!(text.contains("coarse grid: 8 x 8 cells"), "{text}");
    assert_eq!(value_after(&text, "zoom steps:"), 4.0);
    let rounds = value_after(&text, "zoom rounds:");
    assert!(rounds >= 4.0, "each step takes at least one round:\n{text}");
    let created = value_after(&text, "zoom created:") as usize;
    assert!(created > 0, "the hot sphere must spawn patches:\n{text}");
    let coarse = value_after(&text, "L2 error (coarse):");
    let zoomed = value_after(&text, "L2 error (zoomed):");
    assert!(
        coarse.is_finite() && coarse >= 0.0,
        "coarse L2 error {coarse} is not finite"
    );
    assert!(
        zoomed.is_finite() && zoomed >= 0.0,
        "zoomed L2 error {zoomed} is not finite"
    );
}

/// Runs `source` through the unsteady zoom and returns its two L2 errors and
/// the number of retired patches.
fn zoom_runtime_result(source: &str, grid: &str) -> [f64; 3] {
    let module = TempPhys::new(source);
    let options = ["--upscale", "8", "--zoom-runtime", "--steps", "4", "--grid"];
    let output = module.run_with(&[&options[..], &[grid, "--json"]].concat());
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let body = stdout(&output);
    ["l2_error_coarse", "l2_error_zoomed", "retired"].map(|key| json_number(&body, key))
}

fn replaced(source: &str, edits: &[(&str, &str)]) -> String {
    edits.iter().fold(source.to_string(), |text, (from, to)| {
        assert!(text.contains(from), "`{from}` is missing");
        text.replace(from, to)
    })
}

fn assert_same_result(name: &str, a: [f64; 3], b: [f64; 3]) {
    for (a, b) in a.into_iter().zip(b) {
        assert!((a - b).abs() <= 1e-6 * a.abs(), "{name}: {a} vs {b}");
    }
}

/// Patches retire once the heat has spread, after about `rho cp L^2 / k`.
#[test]
fn zoom_runtime_retires_patches_once_the_heat_has_spread() {
    let source = fs::read_to_string(example("conduction_2d.phys")).unwrap();
    let long = replaced(&source, &[("for 5.0<s>", "for 5.0e7<s>")]);
    let [_, _, early] = zoom_runtime_result(&source, "64");
    let [_, _, late] = zoom_runtime_result(&long, "64");
    assert_eq!(early, 0.0, "five seconds cannot equalise a 1.6 m tank");
    assert!(late > 0.0, "the tank is nearly uniform after a year");
}

/// Conduction depends on `k / (rho cp)` and on `t / L^2`, not on `k` and `t`.
#[test]
fn zoom_runtime_depends_on_diffusivity_and_box_size() {
    let source = fs::read_to_string(example("conduction_2d.phys")).unwrap();
    let source = replaced(&source, &[("for 5.0<s>", "for 20000.0<s>")]);
    let base = zoom_runtime_result(&source, "64");
    let conductive = [("k: 0.60", "k: 6.0"), ("k: 45.0", "k: 450.0")];
    let heavy = [("cp: 4184.0", "cp: 41840.0"), ("cp: 490.0", "cp: 4900.0")];
    let scaled = replaced(&replaced(&source, &conductive), &heavy);
    assert_same_result("2D material", base, zoom_runtime_result(&scaled, "64"));
    let faster = zoom_runtime_result(&replaced(&source, &conductive), "64");
    assert!((faster[0] - base[0]).abs() > 1e-3 * base[0]);

    let source = replaced(CONDUCTION_3D_OFFSET, &[("for 0.1<s>", "for 20000.0<s>")]);
    let base = zoom_runtime_result(&source, "16");
    let scaled = replaced(&replaced(&source, &conductive), &heavy);
    assert_same_result("3D material", base, zoom_runtime_result(&scaled, "16"));
    let doubled = replaced(
        &source,
        &[
            ("(0..1, 0..1, 0..1)", "(0..2, 0..2, 0..2)"),
            ("radius: 25<cm>", "radius: 50<cm>"),
            ("(0.25, 0.25, 0.25)", "(0.5, 0.5, 0.5)"),
            ("for 20000.0<s>", "for 80000.0<s>"),
        ],
    );
    // The zoom threshold is a gradient, which halves in the doubled box.
    let [coarse, ..] = zoom_runtime_result(&doubled, "16");
    assert!((coarse - base[0]).abs() <= 1e-6 * base[0]);
}

#[test]
fn zoom_runtime_2d_json_matches_the_text_report() {
    let text_output = run_conduction(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "64",
        "--steps",
        "4",
    ]);
    let json_output = run_conduction(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "64",
        "--steps",
        "4",
        "--json",
    ]);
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

    assert!(
        body.contains("\"backend\": \"cpu (upscale runtime)\""),
        "{body}"
    );
    assert_eq!(json_number(&body, "upscale_ratio"), 8.0);
    assert_eq!(
        json_number(&body, "steps"),
        value_after(&text, "zoom steps:")
    );
    assert_eq!(
        json_number(&body, "rounds"),
        value_after(&text, "zoom rounds:")
    );
    assert_eq!(
        json_number(&body, "retired"),
        value_after(&text, "zoom retired:")
    );
    assert_eq!(
        json_number(&body, "l2_error_coarse"),
        value_after(&text, "L2 error (coarse):")
    );
    assert_eq!(
        json_number(&body, "l2_error_zoomed"),
        value_after(&text, "L2 error (zoomed):")
    );
}

#[test]
fn zoom_runtime_3d_reports_rounds_steps_retired_and_l2() {
    let module = TempPhys::new(CONDUCTION_3D_OFFSET);
    let output = module.run_with(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "16",
        "--steps",
        "3",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "--zoom-runtime must succeed on the 3D conduction path:\nstderr:\n{}",
        stderr(&output)
    );
    let text = stdout(&output);
    assert!(text.contains("grid: 16 x 16 x 16 cells"), "{text}");
    assert!(text.contains("backend: cpu (upscale runtime)"), "{text}");
    assert!(text.contains("coarse grid: 2 x 2 x 2 cells"), "{text}");
    assert_eq!(value_after(&text, "zoom steps:"), 3.0);
    let rounds = value_after(&text, "zoom rounds:");
    assert!(rounds >= 3.0, "each step takes at least one round:\n{text}");
    let created = value_after(&text, "zoom created:") as usize;
    assert!(created > 0, "the hot sphere must spawn patches:\n{text}");
    let coarse = value_after(&text, "L2 error (coarse):");
    let zoomed = value_after(&text, "L2 error (zoomed):");
    assert!(
        coarse.is_finite() && coarse >= 0.0,
        "coarse L2 error {coarse} is not finite"
    );
    assert!(
        zoomed.is_finite() && zoomed >= 0.0,
        "zoomed L2 error {zoomed} is not finite"
    );
}

#[test]
fn zoom_runtime_3d_json_matches_the_text_report() {
    let module = TempPhys::new(CONDUCTION_3D_OFFSET);
    let text_output = module.run_with(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "16",
        "--steps",
        "3",
    ]);
    let json_output = module.run_with(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "16",
        "--steps",
        "3",
        "--json",
    ]);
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

    assert!(
        body.contains("\"coarse_grid\": {\"nx\": 2, \"ny\": 2, \"nz\": 2}"),
        "{body}"
    );
    assert_eq!(
        json_number(&body, "steps"),
        value_after(&text, "zoom steps:")
    );
    assert_eq!(
        json_number(&body, "rounds"),
        value_after(&text, "zoom rounds:")
    );
    assert_eq!(
        json_number(&body, "created"),
        value_after(&text, "zoom created:")
    );
    assert_eq!(
        json_number(&body, "l2_error_coarse"),
        value_after(&text, "L2 error (coarse):")
    );
    assert_eq!(
        json_number(&body, "l2_error_zoomed"),
        value_after(&text, "L2 error (zoomed):")
    );
}

#[test]
fn zoom_runtime_rejects_unsupported_inputs() {
    let coupled = example("hot_sphere_2d.phys");
    let flow = physis(&[
        "run",
        coupled.to_str().expect("utf-8 path"),
        "--grid",
        "32",
        "--upscale",
        "8",
        "--zoom-runtime",
    ]);
    assert_eq!(flow.status.code(), Some(2), "{}", stderr(&flow));
    assert!(
        stderr(&flow)
            .contains("--zoom-runtime only supports the 2D and 3D conduction thermal paths"),
        "{}",
        stderr(&flow)
    );

    let missing = run_conduction(&["--zoom-runtime"]);
    assert_eq!(missing.status.code(), Some(2), "{}", stderr(&missing));

    let ratio = run_conduction(&["--upscale", "4", "--zoom-runtime", "--grid", "64"]);
    assert_eq!(ratio.status.code(), Some(2), "{}", stderr(&ratio));
    assert!(
        stderr(&ratio).contains("not one physis-space tile"),
        "{}",
        stderr(&ratio)
    );

    let zero = run_conduction(&[
        "--upscale",
        "8",
        "--zoom-runtime",
        "--grid",
        "64",
        "--steps",
        "0",
    ]);
    assert_eq!(zero.status.code(), Some(2), "{}", stderr(&zero));
    assert!(
        stderr(&zero).contains("at least one step"),
        "{}",
        stderr(&zero)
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
