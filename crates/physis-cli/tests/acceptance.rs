//! Acceptance tests for `physis run`: the reference hot-sphere program must
//! lower to the finite-volume solver and report its conservation, checked
//! modules that fail before stepping must exit without a run report, and the
//! JSON report must carry the same numbers as the text report.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/hot_sphere_2d.phys")
}

fn physis(arguments: &[&str]) -> Output {
    Command::new(EXE)
        .args(arguments)
        .output()
        .expect("the physis binary runs")
}

fn run_example(extra: &[&str]) -> Output {
    let file = example();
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

/// Parses `key: value` from a report line, ignoring any parenthesised suffix.
fn number_after(text: &str, key: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let value = line
        .split_once(':')
        .expect("report lines are `key: value`")
        .1
        .split('(')
        .next()
        .expect("value before the suffix")
        .trim();
    value
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not a number in {line:?}: {error}"))
}

/// Parses the first token after `key:` when the value carries a unit suffix.
fn quantity_after(text: &str, key: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let value = line
        .split_once(':')
        .expect("report lines are `key: value`")
        .1
        .split_whitespace()
        .next()
        .expect("a value");
    value
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not a number in {line:?}: {error}"))
}

/// Parses the first whitespace-delimited number after `key`, so lines with a
/// trailing unit such as `… 598.16 K` work.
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

/// Parses the number that precedes `unit` inside the parenthesised note of a
/// report line, e.g. `… m/s (0.75 R off the axis)`.
fn parenthetical_number(text: &str, key: &str, unit: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let (_, note) = line
        .split_once('(')
        .unwrap_or_else(|| panic!("`{key}` line carries no note: {line}"));
    let (value, _) = note
        .split_once(unit)
        .unwrap_or_else(|| panic!("`{key}` note has no `{unit}`: {line}"));
    value
        .split_whitespace()
        .next()
        .expect("a number before the unit")
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` note is not a number in {line:?}: {error}"))
}

fn relative_after(text: &str, key: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let (_, suffix) = line
        .split_once("(relative ")
        .unwrap_or_else(|| panic!("`{key}` line has no relative drift: {line}"));
    suffix
        .trim_end_matches(')')
        .trim()
        .parse()
        .unwrap_or_else(|error| panic!("relative drift is not a number in {line:?}: {error}"))
}

/// Parses the two-component tuple after `key:`, e.g.
/// `body velocity: (0.0, -0.25) m/s`.
fn tuple_after(text: &str, key: &str) -> [f64; 2] {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let inside = line
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(tuple, _)| tuple)
        .unwrap_or_else(|| panic!("`{key}` line has no tuple: {line}"));
    let mut parts = inside.split(',');
    let first: f64 = parts
        .next()
        .expect("a first component")
        .trim()
        .parse()
        .unwrap_or_else(|error| {
            panic!("`{key}` first component is not a number in {line:?}: {error}")
        });
    let second: f64 = parts
        .next()
        .expect("a second component")
        .trim()
        .parse()
        .unwrap_or_else(|error| {
            panic!("`{key}` second component is not a number in {line:?}: {error}")
        });
    [first, second]
}

/// Parses the three-component tuple after `key:`, e.g.
/// `body velocity: (0.0, -0.25, 0.0) m/s`.
fn tuple3_after(text: &str, key: &str) -> [f64; 3] {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    let inside = line
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(tuple, _)| tuple)
        .unwrap_or_else(|| panic!("`{key}` line has no tuple: {line}"));
    let parts: Vec<f64> = inside
        .split(',')
        .map(|part| {
            part.trim().parse().unwrap_or_else(|error| {
                panic!("`{key}` component is not a number in {line:?}: {error}")
            })
        })
        .collect();
    assert_eq!(parts.len(), 3, "`{key}` needs three components: {line}");
    [parts[0], parts[1], parts[2]]
}

/// A uniquely named `.phys` file that removes itself.
struct TempPhys {
    path: PathBuf,
}

impl TempPhys {
    fn new(source: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "physis-cli-acceptance-{}-{id}.phys",
            std::process::id()
        ));
        fs::write(&path, source).expect("the fixture is writable");
        Self { path }
    }

    fn run(&self) -> Output {
        physis(&["run", self.path.to_str().expect("utf-8 path")])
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

#[test]
fn ascii_integral_law_checks_like_unicode_and_survives_fmt() {
    let unicode = "\
domain D : Volume2D<m>
field p : Scalar<Pa> @Cell over D = 1<Pa>
law L over D { ∫_S p dA == 0<Pa*m²> }
";
    let ascii = "\
domain D : Volume2D<m>
field p : Scalar<Pa> @Cell over D = 1<Pa>
law L over D { integral_S p dA == 0<Pa*m²> }
";
    let unicode_fixture = TempPhys::new(unicode);
    let ascii_fixture = TempPhys::new(ascii);

    let unicode_output = physis(&["check", unicode_fixture.path.to_str().expect("utf-8 path")]);
    let ascii_output = physis(&["check", ascii_fixture.path.to_str().expect("utf-8 path")]);
    assert_eq!(
        unicode_output.status.code(),
        Some(0),
        "the Unicode law must check:\nstderr:\n{}",
        stderr(&unicode_output)
    );
    assert_eq!(
        ascii_output.status.code(),
        Some(0),
        "the ASCII law must check:\nstderr:\n{}",
        stderr(&ascii_output)
    );
    assert_eq!(stdout(&ascii_output), stdout(&unicode_output));
    assert_eq!(stdout(&ascii_output).trim(), "ok: 3 items");

    let formatted = physis(&["fmt", ascii_fixture.path.to_str().expect("utf-8 path")]);
    assert_eq!(
        formatted.status.code(),
        Some(0),
        "physis fmt must accept the ASCII integral:\nstderr:\n{}",
        stderr(&formatted)
    );
    assert!(stdout(&formatted).contains('∫'));
    let formatted_fixture = TempPhys::new(&stdout(&formatted));
    let reparsed = physis(&[
        "check",
        formatted_fixture.path.to_str().expect("utf-8 path"),
    ]);
    assert_eq!(
        reparsed.status.code(),
        Some(0),
        "formatted output must re-check:\nstderr:\n{}",
        stderr(&reparsed)
    );
    assert_eq!(stdout(&reparsed).trim(), "ok: 3 items");
}

#[test]
fn hot_sphere_example_runs_and_conserves_energy() {
    let output = run_example(&[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);

    let simulated = number_after(&report, "simulated seconds:");
    assert!(
        (simulated - 5.0).abs() < 1e-9,
        "the solve horizon is 5.0 s, got {simulated}\n{report}"
    );
    let energy = relative_after(&report, "energy drift:");
    assert!(
        energy < 1e-6,
        "relative energy drift {energy} must stay below 1e-6\n{report}"
    );

    assert!(
        report.lines().any(|line| line.starts_with("steps:")),
        "the report names the step count:\n{report}"
    );
    assert!(
        report.contains("sphere mean temperature:"),
        "the report names the sphere mean:\n{report}"
    );
    assert!(
        report.contains("water mean temperature:"),
        "the report names the water mean:\n{report}"
    );
}

#[test]
fn a_declared_open_channel_reproduces_poiseuille() {
    let case = TempPhys::new(
        r#"domain Channel : Volume2D<m> [box: (0..2, 0..1), adaptive: 1cm..5cm, inflow: 0.1<m/s>]

material Water {
    rho0: 1000.0<kg/m³>, mu: 10.0<Pa*s>
}

field v : Vector<m/s> @Edge over Channel = (0.1, 0)<m/s>
field p : Scalar<Pa> @Cell over Channel = 0<Pa>

law ChannelMomentum(m: Water) over Channel conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

solve ChannelFlow for 30.0<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#,
    );
    let output = case.run_with(&["--steps", "300"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the open channel must run:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let error = value_after(&report, "Poiseuille L2 error:");
    assert!(
        error < 1.0,
        "the open-boundary outlet profile must match Poiseuille within 1%, got {error}%:\n{report}"
    );
    let inlet = value_after(&report, "inlet flux:");
    let outlet = value_after(&report, "outlet flux:");
    let mismatch = (outlet - inlet).abs() / inlet.abs();
    assert!(
        mismatch < 1e-9,
        "the outlet flux must match the inlet flux, relative mismatch {mismatch:e}:\n{report}"
    );
    let divergence = value_after(&report, "max |div v| after projection:");
    assert!(
        divergence < 1e-9,
        "post-projection divergence {divergence:e} 1/s must stay below 1e-9:\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("open boundary: left side inflow 0.1 m/s, right side zero-gradient outflow"),
        "the report must name the declared open boundary:\n{notes}"
    );
}

#[test]
fn the_hot_sphere_run_integrates_buoyant_flow() {
    let output = run_example(&["--backend", "cpu"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);

    let plume = value_after(&report, "mean upward velocity above sphere:");
    assert!(
        plume > 0.0,
        "the buoyant plume above the sphere must rise. The column mean spans the rising core \
         and the return flow that closes the circulation, so it understates the plume; a \
         negative value here means the column is sinking, not that the sample is too wide. \
         mean upward velocity {plume:e} m/s\n{report}"
    );
    // The column is four body radii wide, so the mean mixes the rising core
    // with the return flow beside it. The plume itself is the fastest upward
    // sample in that column, and incompressibility puts the return flow down
    // at the column's outer edge on the same row.
    let peak_up = value_after(&report, "peak upward velocity above sphere:");
    assert!(
        peak_up > 0.0 && peak_up >= 2.0 * plume,
        "the plume core must rise faster than the column average it is diluted in: peak \
         {peak_up:e} m/s vs mean {plume:e} m/s\n{report}"
    );
    let peak_offset = parenthetical_number(&report, "peak upward velocity above sphere:", "R");
    assert!(
        peak_offset < 1.0,
        "the fastest upwelling must sit over the body, within one radius of its axis, not in \
         a side lobe: peak at {peak_offset:.2} R off the axis\n{report}"
    );
    let edge = value_after(&report, "return flow at the column edge:");
    assert!(
        edge < 0.0,
        "a rising core has to be fed from somewhere: the outer band of the column at the \
         peak's height must carry downward return flow, got {edge:e} m/s\n{report}"
    );
    let peak = value_after(&report, "max velocity:");
    assert!(
        peak > 0.0,
        "the sphere's wake must show in the peak velocity, got {peak:e} m/s\n{report}"
    );
    let divergence = value_after(&report, "max |div v| after projection:");
    assert!(
        divergence < 1e-10,
        "post-projection divergence {divergence:e} 1/s must stay below 1e-10\n{report}"
    );
    let drift = relative_after(&report, "energy drift:");
    assert!(
        drift < 1e-9,
        "energy drift {drift:e} with buoyancy on must stay below 1e-9\n{report}"
    );
    assert!(
        report.contains("pressure CG iterations per step:"),
        "the report names the pressure iterations per step:\n{report}"
    );
    assert!(
        report.contains("operator split: momentum prediction"),
        "the report states the split order:\n{report}"
    );
    println!(
        "plume mean {plume:e} m/s, peak {peak_up:e} m/s at {peak_offset:.2} R, edge {edge:e} m/s, \
         max {peak:e} m/s, div {divergence:e} 1/s, energy drift {drift:e}"
    );

    let notes = stderr(&output);
    assert!(
        !notes.contains("momentum is held fixed"),
        "momentum is integrated, so the advisory must be gone:\n{notes}"
    );
    assert!(
        !notes.contains("is held fixed"),
        "the body is no longer described as held fixed:\n{notes}"
    );
    assert!(
        notes.contains("held at its initial position"),
        "the held-body advisory must stay:\n{notes}"
    );
    assert!(
        !notes.contains("rotation is not integrated"),
        "rotation is integrated, so its advisory must be gone:\n{notes}"
    );
}

/// A two-dimensional steel ball in a quiescent viscous tank. `velocity` is the
/// `vel` tuple text (for example `(0.01, 0)`) and `gravity` is the body
/// property text (`gravity: (0, -9.81)<m/s^2>,` or empty for a gravity-free
/// body).
fn settling_source(
    solid_density: f64,
    velocity: &str,
    gravity: &str,
    height: f64,
    start_y: f64,
    viscosity: f64,
) -> String {
    format!(
        "domain Tank : Volume2D<m> [box: (0..0.06, 0..{height}), adaptive: 1mm..5mm]\n\
         material Water {{\n\
             rho0: 998.0<kg/m³>, mu: {viscosity}<Pa*s>, cp: 4184.0<J/(kg*K)>,\n\
             k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>\n\
         }}\n\
         material Solid {{ rho: {solid_density}<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)> }}\n\
         field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>\n\
         field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>\n\
         field T : Scalar<K> @Cell over Tank = 293.15<K>\n\
         body Ball : RigidBody<Solid> {{\n\
             shape: Circle2D(radius: 5<mm>), pos: (0.03, {start_y})<m>,\n\
             vel: {velocity}<m/s>, omega: 0<rad/s>, {gravity}\n\
             field T_s : Scalar<K> @Cell over self = 293.15<K>\n\
         }}\n\
         law FluidMomentum(m: Water) over Tank \\ Ball conserves momentum {{\n\
             let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)\n\
             m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma\n\
             ∇ · v == 0<1/s>\n\
         }}\n\
         law FluidThermal(m: Water) over Tank \\ Ball conserves energy {{\n\
             m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)\n\
         }}\n\
         law SolidThermal(m: Solid) over Ball conserves energy {{\n\
             m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)\n\
         }}\n\
         couple FluidSolid on S = ∂(Tank ∩ Ball) {{\n\
             v|_S == Ball.vel + Ball.omega × (x - Ball.pos)\n\
             let traction : Vector<Pa> = sigma · n_out\n\
             Ball.ext_force += ∫_S traction dA\n\
             T|_S == Ball.T_s|_S\n\
         }}\n\
         solve Settle for 5.0<s> {{\n\
             timestep : local_cfl(max_courant: 0.5)\n\
         }}\n"
    )
}

const BALL_RADIUS: f64 = 0.005;

#[test]
fn a_settling_sphere_approaches_its_terminal_velocity() {
    let fixture = TempPhys::new(&settling_source(
        7850.0,
        "(0, 0)",
        "gravity: (0, -9.81)<m/s^2>,",
        0.6,
        0.55,
        0.05,
    ));
    let output = fixture.run_with(&["--steps", "300"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the settling run must succeed:\nstderr:\n{}\nstdout:\n{}",
        stderr(&output),
        stdout(&output)
    );
    let report = stdout(&output);
    let velocity = tuple_after(&report, "body velocity:")[1];
    let travelled = value_after(&report, "body distance travelled:");
    assert!(
        velocity < -0.1,
        "the denser sphere must settle downward, got {velocity} m/s\n{report}"
    );
    assert!(
        travelled > 0.05,
        "the sphere must translate through the grid, travelled {travelled} m\n{report}"
    );

    let (rho_s, rho_f, mu) = (7850.0, 998.0, 0.05);
    let stokes = 2.0 * (rho_s - rho_f) * 9.81 * BALL_RADIUS * BALL_RADIUS / (9.0 * mu);
    let reynolds = rho_f * velocity.abs() * 2.0 * BALL_RADIUS / mu;
    let corrected = if reynolds > 0.1 {
        stokes / (1.0 + 0.15 * reynolds.powf(0.687))
    } else {
        stokes
    };
    let percent = 100.0 * (velocity.abs() - corrected).abs() / corrected;
    println!(
        "measured settling speed {:.4e} m/s vs 3D Stokes {:.4e} m/s, Re {:.3e}, \
         Schiller-Naumann {:.4e} m/s ({:.0}% off; the reference body is a 2D disk, not a 3D sphere)",
        velocity.abs(),
        stokes,
        reynolds,
        corrected,
        percent
    );
    assert!(
        velocity.is_finite() && velocity.abs() > 1.0e-3,
        "a measured settling speed is required, got {velocity}"
    );
}

#[test]
fn the_settling_body_and_fluid_momentum_budget_closes() {
    let fixture = TempPhys::new(&settling_source(
        7850.0,
        "(0, 0)",
        "gravity: (0, -9.81)<m/s^2>,",
        0.6,
        0.55,
        0.05,
    ));
    let output = fixture.run_with(&["--steps", "200"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = stdout(&output);
    let residual = value_after(&report, "momentum residual:");
    assert!(
        residual < 1.0e-10,
        "the body + fluid momentum residual {residual:e} must stay below 1e-10\n{report}"
    );
}

#[test]
fn a_neutrally_buoyant_sphere_stays_within_one_cell() {
    let fixture = TempPhys::new(&settling_source(
        998.0,
        "(0, 0)",
        "gravity: (0, -9.81)<m/s^2>,",
        0.12,
        0.06,
        0.05,
    ));
    let output = fixture.run_with(&["--steps", "200"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = stdout(&output);
    let centre = tuple_after(&report, "body centre:");
    let velocity = tuple_after(&report, "body velocity:");
    let excursion = (centre[1] - 0.06).abs();
    let cell = 0.06 / 24.0;
    println!("neutral-buoyancy excursion {excursion:e} m over 200 steps (one cell {cell:e} m)");
    assert!(
        excursion <= cell,
        "a matched-density sphere must stay within one cell ({cell:e} m), moved {excursion:e} m\n{report}"
    );
    assert!(
        velocity[1].abs() < 1.0e-9,
        "it must not drift: {velocity:?}\n{report}"
    );
}

#[test]
fn a_body_without_gravity_or_velocity_does_not_drift() {
    let fixture = TempPhys::new(&settling_source(7850.0, "(0, 0)", "", 0.12, 0.06, 0.05));
    let output = fixture.run_with(&["--steps", "200"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = stdout(&output);
    let centre = tuple_after(&report, "body centre:");
    let velocity = tuple_after(&report, "body velocity:");
    let travelled = value_after(&report, "body distance travelled:");
    let omega = value_after(&report, "body angular velocity:");
    println!(
        "zero-gravity drift: centre ({:.6}, {:.6}) m, velocity {:?}, travelled {travelled:e} m, \
         omega {omega:e} rad/s",
        centre[0], centre[1], velocity
    );
    assert!(
        omega.abs() < 1.0e-14,
        "a torque-free body in still fluid must not spin, got {omega:e} rad/s\n{report}"
    );
    assert!(
        travelled < 1.0e-12,
        "the body must not move: {travelled:e} m\n{report}"
    );
    assert!(velocity[1].abs() < 1.0e-12, "{velocity:?}\n{report}");
    assert!((centre[1] - 0.06).abs() < 1.0e-12, "{centre:?}\n{report}");
}

/// A body that declares a constant `traction` in the couple is pushed in the
/// traction direction; the integrated surface force is reported.
#[test]
fn a_body_with_a_declared_traction_accelerates_and_reports_the_force() {
    let source = settling_source(7850.0, "(0, 0)", "", 0.12, 0.06, 0.05).replace(
        "let traction : Vector<Pa> = sigma · n_out",
        "let traction : Vector<Pa> = (100, 0)<Pa>",
    );
    let fixture = TempPhys::new(&source);
    let output = fixture.run_with(&["--steps", "1"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the traction run must succeed:\nstderr:\n{}\nstdout:\n{}",
        stderr(&output),
        stdout(&output)
    );
    let report = stdout(&output);
    let centre = tuple_after(&report, "body centre:");
    let velocity = tuple_after(&report, "body velocity:");
    let force = tuple_after(&report, "body net force:");
    let traction = tuple_after(&report, "declared interface traction:");
    let traction_force = tuple_after(&report, "declared interface traction force:");
    let travelled = value_after(&report, "body distance travelled:");
    let residual = value_after(&report, "momentum residual:");

    let expected_force = 100.0 * std::f64::consts::TAU * BALL_RADIUS;
    assert!(
        velocity[0] > 0.0,
        "the declared +x traction must accelerate the body, got {velocity:?} m/s\n{report}"
    );
    assert!(
        centre[0] > 0.03 && travelled > 0.0,
        "the body must move along +x from 0.03 m, centre {centre:?} m, travelled {travelled:e} m\n{report}"
    );
    assert!(
        (traction[0] - 100.0).abs() < 1.0e-12 && traction[1].abs() < 1.0e-12,
        "the report must repeat the declared traction (100, 0) Pa, got {traction:?}\n{report}"
    );
    assert!(
        (traction_force[0] - expected_force).abs() < 1.0e-12 * expected_force
            && traction_force[1].abs() < 1.0e-12,
        "the integrated traction force must be traction × 2πR = {expected_force:e} N, got \
         {traction_force:?}\n{report}"
    );
    assert!(
        (force[0] - expected_force).abs() < 1.0e-9 * expected_force && force[1].abs() < 1.0e-9,
        "at the first step the net force must equal the declared {expected_force:e} N, got \
         {force:?}\n{report}"
    );
    assert!(
        residual < 1.0e-10,
        "the declared traction must enter the body+fluid momentum budget, residual {residual:e}\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("declared uniform interface traction"),
        "the couple note must state the declared traction:\n{notes}"
    );
    assert!(
        !notes.contains("held at its initial position"),
        "a declared traction must release the body:\n{notes}"
    );
}

/// A body that declares a velocity and no gravity must translate through the
/// grid instead of being held, re-rasterising its region as it goes.
#[test]
fn a_body_with_a_declared_velocity_moves_without_gravity() {
    let fixture = TempPhys::new(&settling_source(7850.0, "(0.01, 0)", "", 0.12, 0.06, 0.05));
    let output = fixture.run_with(&["--steps", "40"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the moving run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let centre = tuple_after(&report, "body centre:");
    let velocity = tuple_after(&report, "body velocity:");
    let travelled = value_after(&report, "body distance travelled:");
    let seconds = value_after(&report, "simulated seconds:");
    let energy_drift = relative_after(&report, "energy drift:");
    let mass_drift = relative_after(&report, "mass drift:");
    let residual = value_after(&report, "momentum residual:");
    println!(
        "declared-velocity motion: centre x {:.6} m (from 0.03), velocity x {:.6} m/s, \
         travelled {:.6} m over {:.4} s, energy drift {energy_drift:e}, momentum residual \
         {residual:e}",
        centre[0], velocity[0], travelled, seconds
    );
    let expected = 0.01 * seconds;
    assert!(
        centre[0] > 0.03 + 0.5 * expected,
        "the body must move along +x at its declared velocity; centre is {:?} m after {:?} s\n{report}",
        centre,
        seconds
    );
    assert!(
        travelled > 0.5 * expected,
        "the body must travel close to its declared displacement {expected:e} m, travelled \
         {travelled:e} m\n{report}"
    );
    // Viscous drag takes about a second to stop this disk, so half a second
    // in it keeps a good share of its speed.
    assert!(
        velocity[0] > 0.3 * 0.01 && velocity[0] < 0.01,
        "the body must start at its declared velocity and decelerate against the fluid, got \
         {:?} m/s\n{report}",
        velocity
    );
    assert!(
        energy_drift < 1.0e-9,
        "energy drift {energy_drift:e} must stay below 1e-9\n{report}"
    );
    assert!(
        mass_drift < 1.0e-12,
        "mass drift {mass_drift:e} must stay at round-off\n{report}"
    );
    assert!(
        residual < 1.0e-10,
        "the body + fluid momentum residual {residual:e} must stay below 1e-10\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("release translation and rotation"),
        "the body note must say the declared velocity releases the body:\n{notes}"
    );
}

/// The 3D twin: a body that declares a velocity and no gravity must translate
/// through the grid instead of being held.
#[test]
fn a_3d_body_with_a_declared_velocity_moves_without_gravity() {
    let source = SETTLING_3D_SOURCE
        .replace("vel: (0, 0, 0)<m/s>", "vel: (0.01, 0, 0)<m/s>")
        .replace("gravity: (0, -9.81, 0)<m/s^2>,", "");
    let fixture = TempPhys::new(&source);
    let output = fixture.run_with(&["--backend", "cpu", "--grid", "20", "--steps", "20"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D moving run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let centre = tuple3_after(&report, "body centre:")[0];
    let velocity = tuple3_after(&report, "body velocity:")[0];
    let residual = value_after(&report, "body + fluid momentum residual:");
    assert!(
        centre > 0.05,
        "the body must move along +x from 0.05 m, got {centre} m\n{report}"
    );
    assert!(
        velocity > 0.0,
        "the body must keep an +x velocity, got {velocity} m/s\n{report}"
    );
    assert!(
        !report.contains("(held;"),
        "the body must not be reported as held:\n{report}"
    );
    assert!(
        residual < 1.0e-10,
        "the body + fluid momentum residual {residual:e} must stay below 1e-10\n{report}"
    );
}

#[test]
fn a_dimensional_error_stops_before_any_stepping() {
    let fixture = TempPhys::new(
        "domain Tank : Volume2D<m> [box: (0..2, 0..2), adaptive: 2mm..5cm]\n\
         field T : Scalar<K> @Cell over Tank = 293.15<K>\n\
         law Broken over Tank { 1<m> == 1<s> }\n",
    );
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(1),
        "a checker error exits 1:\nstdout:\n{}\nstderr:\n{}",
        stdout(&output),
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("error:"),
        "the checker explains the failure:\n{}",
        stderr(&output)
    );
    assert!(
        !stdout(&output).contains("elapsed"),
        "no stepping happened, so no elapsed time is printed:\n{}",
        stdout(&output)
    );
}

#[test]
fn json_report_carries_the_same_drift_numbers() {
    let text = run_example(&[]);
    assert_eq!(text.status.code(), Some(0));
    let report = stdout(&text);

    let json = run_example(&["--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "--json must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.trim_start().starts_with('{'),
        "one JSON object:\n{body}"
    );
    assert!(body.trim_end().ends_with('}'), "one JSON object:\n{body}");

    for (key, text_key) in [
        ("energy_drift", "energy drift:"),
        ("mass_drift", "mass drift:"),
    ] {
        let value = json_number(&body, key);
        let expected = number_after(&report, text_key);
        assert_eq!(value, expected, "`{key}` disagrees with the text report");
    }
    for (key, text_key) in [
        ("energy_drift_relative", "energy drift:"),
        ("mass_drift_relative", "mass drift:"),
    ] {
        let value = json_number(&body, key);
        let expected = relative_after(&report, text_key);
        assert_eq!(value, expected, "`{key}` disagrees with the text report");
    }
    assert_eq!(
        json_number(&body, "simulated_seconds"),
        number_after(&report, "simulated seconds:")
    );
}

/// Reads `"key": <number>` from a flat JSON object.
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

fn json_tuple3(body: &str, key: &str) -> [f64; 3] {
    let marker = format!("\"{key}\":");
    let start = body
        .find(&marker)
        .unwrap_or_else(|| panic!("JSON has no `{key}`:\n{body}"))
        + marker.len();
    let inside = body[start..]
        .trim_start()
        .strip_prefix('[')
        .and_then(|rest| rest.split_once(']'))
        .map(|(tuple, _)| tuple)
        .unwrap_or_else(|| panic!("`{key}` is not a JSON array:\n{body}"));
    let parts: Vec<f64> = inside
        .split(',')
        .map(|part| {
            part.trim()
                .parse()
                .unwrap_or_else(|error| panic!("`{key}` component is not a number: {error}"))
        })
        .collect();
    assert_eq!(parts.len(), 3, "`{key}` needs three components:\n{body}");
    [parts[0], parts[1], parts[2]]
}

#[test]
fn an_unknown_timestep_method_is_rejected_with_its_declaration() {
    let source = fs::read_to_string(example()).expect("the example is readable");
    let unsupported = source.replace(
        "timestep : local_cfl(max_courant: 0.5)",
        "timestep : global_dt(max_courant: 0.5)",
    );
    assert_ne!(source, unsupported, "the fixture changed the timestep line");
    let fixture = TempPhys::new(&unsupported);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unknown timestep method fails the check:\nstdout:\n{}\nstderr:\n{}",
        stdout(&output),
        stderr(&output)
    );
    let message = stderr(&output);
    assert!(
        message.contains("error: ThermalDrop:")
            && message.contains("global_dt")
            && message.contains("local_cfl"),
        "the error names the declaration, the method and the supported one:\n{message}"
    );
    assert!(
        !stdout(&output).contains("elapsed"),
        "nothing ran:\n{}",
        stdout(&output)
    );
}

#[test]
fn steps_flag_limits_the_run() {
    let output = run_example(&["--steps", "1"]);
    assert_eq!(output.status.code(), Some(0));
    let report = stdout(&output);
    assert_eq!(number_after(&report, "steps:"), 1.0, "{report}");
    assert!(
        number_after(&report, "simulated seconds:") < 5.0,
        "one step is shorter than the horizon:\n{report}"
    );
}

fn tissue_example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tissue_oxygen_2d.phys")
}

fn run_tissue(extra: &[&str]) -> Output {
    let file = tissue_example();
    let mut arguments = vec!["run", file.to_str().expect("utf-8 path")];
    arguments.extend_from_slice(extra);
    physis(&arguments)
}

#[test]
fn tissue_oxygen_example_checks() {
    let file = tissue_example();
    let output = physis(&["check", file.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "`physis check` must pass:\nstderr:\n{}",
        stderr(&output)
    );
}

#[test]
fn tissue_oxygen_penetration_matches_lambda_and_conserves_oxygen() {
    let output = run_tissue(&[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the tissue oxygen example must run:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);

    let line = report
        .lines()
        .find(|line| line.starts_with("penetration depth:"))
        .unwrap_or_else(|| panic!("the report has no penetration depth:\n{report}"));
    let body = line.split_once(':').expect("`key: value`").1;
    let depth: f64 = body
        .split_whitespace()
        .next()
        .expect("a depth")
        .parse()
        .unwrap_or_else(|error| panic!("depth is not a number in {line:?}: {error}"));
    let lambda: f64 = body
        .split("analytic lambda ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .expect("the analytic lambda")
        .parse()
        .unwrap_or_else(|error| panic!("lambda is not a number in {line:?}: {error}"));
    let error = (depth - lambda).abs() / lambda;
    assert!(
        error < 0.15,
        "penetration depth {depth:e} m vs analytic lambda {lambda:e} m is {:.1}% off (limit 15%)",
        100.0 * error
    );

    let supplied = quantity_after(&report, "O2 supplied through wall:");
    let consumed = quantity_after(&report, "O2 consumed by respiration:");
    let conservation = (supplied - consumed).abs() / supplied.abs();
    assert!(
        conservation < 1e-6,
        "supplied {supplied:e} mol and consumed {consumed:e} mol differ by {conservation:e} (limit 1e-6)"
    );
    assert!(
        report.contains("O2 total before:") && report.contains("O2 total after:"),
        "the report carries the before/after totals:\n{report}"
    );
    assert!(
        quantity_after(&report, "min tissue O2:") < quantity_after(&report, "mean tissue O2:"),
        "the tissue oxygen profile must fall away from the vessel:\n{report}"
    );
}

#[test]
fn tissue_oxygen_json_carries_depth_and_conservation() {
    let text = run_tissue(&[]);
    assert_eq!(text.status.code(), Some(0), "{}", stderr(&text));
    let report = stdout(&text);

    let json = run_tissue(&["--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "--json must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    let depth = json_number(&body, "penetration_depth");
    let lambda = json_number(&body, "analytic_lambda");
    assert!(
        (depth - lambda).abs() / lambda < 0.15,
        "JSON depth {depth:e} vs lambda {lambda:e}"
    );
    assert_eq!(
        depth,
        quantity_after(&report, "penetration depth:"),
        "JSON and text depths agree"
    );
    let relative = json_number(&body, "o2_conservation_relative");
    assert!(
        relative < 1e-6,
        "JSON conservation relative {relative:e} must stay below 1e-6"
    );
    assert!(
        json_number(&body, "o2_supplied") > 0.0 && json_number(&body, "o2_consumed") > 0.0,
        "JSON carries supplied and consumed oxygen:\n{body}"
    );
    let wall_flux = json_number(&body, "o2_wall_flux");
    assert_eq!(
        wall_flux,
        quantity_after(&report, "O2 wall flux:"),
        "JSON and text wall fluxes agree"
    );
    assert!(wall_flux > 0.0, "the wall flux must be positive:\n{body}");
}

fn tissue_with_declaration(declaration: &str) -> String {
    let source = fs::read_to_string(tissue_example()).expect("the example is readable");
    let declared = "let permeability : Scalar<m/s> = 5.0e-3<m/s>";
    assert!(
        source.contains(declared),
        "the example's permeability changed"
    );
    source.replace(declared, declaration)
}

fn run_tissue_source(source: &str, extra: &[&str]) -> Output {
    let fixture = TempPhys::new(source);
    fixture.run_with(extra)
}

#[test]
fn tissue_oxygen_wall_flux_responds_to_permeability_and_keeps_the_limit() {
    let base = run_tissue_source(
        &tissue_with_declaration("let permeability : Scalar<m/s> = 5.0e-3<m/s>"),
        &["--json"],
    );
    assert_eq!(base.status.code(), Some(0), "{}", stderr(&base));
    let base_body = stdout(&base);
    let base_flux = json_number(&base_body, "o2_wall_flux");

    let low = run_tissue_source(
        &tissue_with_declaration("let permeability : Scalar<m/s> = 5.0e-4<m/s>"),
        &["--json"],
    );
    assert_eq!(low.status.code(), Some(0), "{}", stderr(&low));
    let low_flux = json_number(&stdout(&low), "o2_wall_flux");

    let high = run_tissue_source(
        &tissue_with_declaration("let permeability : Scalar<m/s> = 5.0e-2<m/s>"),
        &["--json"],
    );
    assert_eq!(high.status.code(), Some(0), "{}", stderr(&high));
    let high_flux = json_number(&stdout(&high), "o2_wall_flux");

    assert!(
        low_flux < base_flux && base_flux < high_flux,
        "wall flux must increase monotonically with permeability: \
         0.1x={low_flux:e}, 1x={base_flux:e}, 10x={high_flux:e}"
    );
    eprintln!("wall flux: p*0.1={low_flux:e}, p={base_flux:e}, p*10={high_flux:e} mol/(m² s)");

    let large = run_tissue_source(
        &tissue_with_declaration("let permeability : Scalar<m/s> = 1.0e3<m/s>"),
        &["--json"],
    );
    assert_eq!(large.status.code(), Some(0), "{}", stderr(&large));
    let large_depth = json_number(&stdout(&large), "penetration_depth");

    // The `p -> infinity` limit is today's fixed-concentration face condition:
    // omit the permeability so the couple falls back to the Dirichlet reservoir.
    let fixed = fs::read_to_string(tissue_example()).expect("the example is readable");
    let fixed_source = fixed.replace("    let permeability : Scalar<m/s> = 5.0e-3<m/s>\n", "");
    assert_ne!(
        fixed_source, fixed,
        "the example no longer declares `permeability`"
    );
    let fixed_run = run_tissue_source(&fixed_source, &["--json"]);
    assert_eq!(fixed_run.status.code(), Some(0), "{}", stderr(&fixed_run));
    let fixed_json = stdout(&fixed_run);
    let fixed_depth = json_number(&fixed_json, "penetration_depth");

    let gap = (large_depth - fixed_depth).abs() / fixed_depth;
    eprintln!(
        "large-permeability depth {large_depth:e} m vs fixed-concentration {fixed_depth:e} m \
         (gap {:.3}%)",
        100.0 * gap
    );
    assert!(
        gap < 0.01,
        "large permeability must recover the fixed-concentration depth within 1%: \
         {large_depth:e} m vs {fixed_depth:e} m ({:.3}%)",
        100.0 * gap
    );
}

#[test]
fn tissue_oxygen_3d_example_checks() {
    let file = tissue3d_example();
    let output = physis(&["check", file.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "`physis check` must pass:\nstderr:\n{}",
        stderr(&output)
    );
    assert_eq!(stdout(&output).trim(), "ok: 9 items");
}

fn tissue3d_example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tissue_oxygen_3d.phys")
}

fn run_tissue3d(extra: &[&str]) -> Output {
    let file = tissue3d_example();
    let mut arguments = vec!["run", file.to_str().expect("utf-8 path")];
    arguments.extend_from_slice(extra);
    physis(&arguments)
}

/// Parses a report line whose first token after the colon is an integer.
fn integer_after(text: &str, key: &str) -> i128 {
    let line = text
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{text}"));
    line.split_once(':')
        .expect("report lines are `key: value`")
        .1
        .split_whitespace()
        .next()
        .expect("an integer value")
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` is not an integer in {line:?}: {error}"))
}

#[test]
fn tissue_oxygen_3d_spatial_matches_lambda_and_closes_the_integer_ledger() {
    let output = run_tissue3d(&[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D tissue oxygen example must run:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("spatial3d continuum bridge"),
        "the report names the spatial solver:\n{report}"
    );
    assert!(
        report.contains("grid: 16 x 8 x 8 cells"),
        "the example lowers to the 3D slab grid:\n{report}"
    );

    let depth = quantity_after(&report, "diffusion length:");
    let lambda: f64 = report
        .lines()
        .find(|line| line.starts_with("diffusion length:"))
        .expect("a diffusion length line")
        .split("analytic lambda ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .expect("the analytic lambda")
        .parse()
        .expect("lambda is a number");
    let error = (depth - lambda).abs() / lambda;
    assert!(
        error < 0.15,
        "diffusion length {depth:e} m vs analytic lambda {lambda:e} m is {:.1}% off (limit 15%)",
        100.0 * error
    );

    let before = integer_after(&report, "O2 molecules before:");
    let inflow = integer_after(&report, "O2 inflow through wall:");
    let outflow = integer_after(&report, "O2 outflow through wall:");
    let consumed = integer_after(&report, "O2 consumed by respiration:");
    let after = integer_after(&report, "O2 molecules after:");
    assert_eq!(
        before + inflow - outflow - consumed,
        after,
        "the integer oxygen ledger must close exactly: before {before} + inflow {inflow} \
         - outflow {outflow} - consumed {consumed} != after {after}"
    );
    assert!(
        report.contains("= 0 (exact: true)"),
        "the report states the exact integer balance:\n{report}"
    );
    assert!(
        consumption_positive(&report),
        "respiration must consume oxygen:\n{report}"
    );
    assert!(
        inflow_positive(&report),
        "the capillary wall must supply oxygen:\n{report}"
    );
    assert!(
        quantity_after(&report, "min tissue O2:") < quantity_after(&report, "mean tissue O2:"),
        "the tissue oxygen profile must fall away from the vessel:\n{report}"
    );
    eprintln!(
        "3D tissue: diffusion length {depth:e} m vs analytic {lambda:e} m ({:.2}% off), \
         before={before} inflow={inflow} outflow={outflow} consumed={consumed} after={after}",
        100.0 * error
    );
}

fn inflow_positive(report: &str) -> bool {
    integer_after(report, "O2 inflow through wall:") > 0
}

fn consumption_positive(report: &str) -> bool {
    integer_after(report, "O2 consumed by respiration:") > 0
}

#[test]
fn tissue_oxygen_3d_json_carries_the_spatial_ledger_and_depth() {
    let json = run_tissue3d(&["--spatial", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "`--spatial --json` must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    let depth = json_number(&body, "diffusion_length");
    let lambda = json_number(&body, "analytic_lambda");
    let error = (depth - lambda).abs() / lambda;
    assert!(
        error < 0.15,
        "JSON depth {depth:e} vs lambda {lambda:e} is {:.1}% off",
        100.0 * error
    );
    assert!(
        body.contains("\"integer_ledger_exact\": true"),
        "the JSON report states the exact ledger:\n{body}"
    );
    let before = json_number(&body, "o2_before");
    let inflow = json_number(&body, "o2_inflow");
    let outflow = json_number(&body, "o2_outflow");
    let consumed = json_number(&body, "o2_consumed");
    let after = json_number(&body, "o2_after");
    assert_eq!(
        before + inflow - outflow - consumed,
        after,
        "the JSON integer ledger must close exactly"
    );
    assert!(
        json_number(&body, "mean_tissue_o2") > json_number(&body, "min_tissue_o2"),
        "the JSON profile must fall away from the vessel:\n{body}"
    );
    assert!(
        json_number(&body, "o2_wall_flux") > 0.0,
        "the JSON wall flux must be positive:\n{body}"
    );
}

#[test]
fn spatial_and_3d_reaction_unsupported_combinations_exit_two() {
    let two_d = tissue_example();
    let output = physis(&["run", two_d.to_str().expect("utf-8 path"), "--spatial"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "--spatial on a 2D reaction module must exit 2:\nstdout:\n{}\nstderr:\n{}",
        stdout(&output),
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("--spatial") && stderr(&output).contains("reaction–diffusion run"),
        "the error explains what `--spatial` supports:\n{}",
        stderr(&output)
    );
    assert!(!stdout(&output).contains("elapsed"));

    let three_d = tissue3d_example();
    for extra in [vec!["--tiles", "2", "2"], vec!["--amr"]] {
        let mut arguments = vec!["run", three_d.to_str().expect("utf-8 path")];
        arguments.extend_from_slice(&extra);
        let output = physis(&arguments);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{extra:?} on a 3D reaction module must exit 2:\nstdout:\n{}\nstderr:\n{}",
            stdout(&output),
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("3D spatial reaction"),
            "the error names the lowering:\n{}",
            stderr(&output)
        );
        assert!(!stdout(&output).contains("elapsed"));
    }
}

#[test]
fn an_unsupported_reaction_law_is_rejected_by_the_checker() {
    let source = fs::read_to_string(tissue_example()).expect("the example is readable");
    let unsupported = source.replace(
        "michaelis_menten(Vmax: 5.0e-4<mol/(m³*s)>, Km: 0.1<mol/m³>, substrate: O2_tissue)",
        "arrhenius(A: 1.0<(m³/mol)^6/s>, Ea: 40.0<kJ/mol>)",
    );
    assert_ne!(source, unsupported, "the fixture changed the rate law");
    let fixture = TempPhys::new(&unsupported);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unsupported rate law is rejected by the checker:\nstdout:\n{}\nstderr:\n{}",
        stdout(&output),
        stderr(&output)
    );
    let message = format!("{}{}", stdout(&output), stderr(&output));
    assert!(
        message.contains("AerobicRespiration")
            && message.contains("arrhenius")
            && message.contains("not supported"),
        "the diagnostic names the reaction, the unsupported law and the gap:\n{message}"
    );
    assert!(
        !stdout(&output).contains("elapsed"),
        "nothing ran:\n{}",
        stdout(&output)
    );
}

#[test]
fn gpu_reaction_diffusion_matches_the_cpu() {
    if !has_adapter() {
        eprintln!("skipping gpu_reaction_diffusion_matches_the_cpu: no adapter");
        return;
    }
    let cpu = run_tissue(&["--backend", "cpu", "--json"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU reference run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let file = tissue_example();
    let gpu = Command::new(EXE)
        .args([
            "run",
            file.to_str().expect("utf-8 path"),
            "--backend",
            "gpu",
            "--json",
        ])
        .env("PHYSIS_GPU_DIFFUSION_MIN_CELLS", "1")
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the device reaction run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains(
            "the reaction diffusion step, capillary wall exchange and Michaelis–Menten uptake"
        ),
        "the forced device run must name the diffusion path:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("reads the field back only at census"),
        "the note must say what stays on the host:\n{}",
        stderr(&gpu)
    );

    let cpu_body = stdout(&cpu);
    let gpu_body = stdout(&gpu);
    assert!(
        gpu_body.contains("\"backend\": \"gpu ("),
        "the forced device run reports its GPU backend:\n{gpu_body}"
    );
    for key in [
        "penetration_depth",
        "o2_supplied",
        "o2_consumed",
        "o2_wall_flux",
        "o2_final",
    ] {
        let cpu_value = json_number(&cpu_body, key);
        let gpu_value = json_number(&gpu_body, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-12);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }
    let cpu_residual = json_number(&cpu_body, "o2_conservation_relative");
    let gpu_residual = json_number(&gpu_body, "o2_conservation_relative");
    assert!(
        gpu_residual < 1e-6 && (gpu_residual - cpu_residual).abs() < 1e-6,
        "the conservation residual must stay tiny: GPU {gpu_residual:e}, CPU {cpu_residual:e}"
    );
}

#[test]
fn gpu_reaction_dirichlet_wall_matches_the_cpu() {
    if !has_adapter() {
        eprintln!("skipping gpu_reaction_dirichlet_wall_matches_the_cpu: no adapter");
        return;
    }
    let source = fs::read_to_string(tissue_example()).expect("the example is readable");
    let fixed = source.replace("    let permeability : Scalar<m/s> = 5.0e-3<m/s>\n", "");
    assert_ne!(
        fixed, source,
        "the example no longer declares `permeability`"
    );
    let fixture = TempPhys::new(&fixed);

    let cpu = fixture.run_with(&["--backend", "cpu", "--json"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU reference run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let gpu = Command::new(EXE)
        .args([
            "run",
            fixture.path.to_str().expect("utf-8 path"),
            "--backend",
            "gpu",
            "--json",
        ])
        .env("PHYSIS_GPU_DIFFUSION_MIN_CELLS", "1")
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the device fixed-concentration run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("fixed-concentration vessel wall"),
        "the device note must name the fixed-concentration wall:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("reads the field back only at census"),
        "the note must say what stays on the host:\n{}",
        stderr(&gpu)
    );

    let cpu_body = stdout(&cpu);
    let gpu_body = stdout(&gpu);
    assert!(
        gpu_body.contains("\"backend\": \"gpu ("),
        "the forced device run reports its GPU backend:\n{gpu_body}"
    );
    for key in [
        "penetration_depth",
        "o2_supplied",
        "o2_consumed",
        "o2_wall_flux",
        "o2_final",
    ] {
        let cpu_value = json_number(&cpu_body, key);
        let gpu_value = json_number(&gpu_body, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-12);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }
    let cpu_residual = json_number(&cpu_body, "o2_conservation_relative");
    let gpu_residual = json_number(&gpu_body, "o2_conservation_relative");
    assert!(
        gpu_residual < 1e-6 && (gpu_residual - cpu_residual).abs() < 1e-6,
        "the conservation residual must stay tiny: GPU {gpu_residual:e}, CPU {cpu_residual:e}"
    );
}

#[test]
fn gpu_spatial_3d_diffusion_matches_the_cpu() {
    if !has_adapter() {
        eprintln!("skipping gpu_spatial_3d_diffusion_matches_the_cpu: no adapter");
        return;
    }
    let cpu = run_tissue3d(&["--backend", "cpu", "--json"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU reference run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let gpu = Command::new(EXE)
        .args([
            "run",
            tissue3d_example().to_str().expect("utf-8 path"),
            "--backend",
            "gpu",
            "--json",
        ])
        .env("PHYSIS_GPU_SPATIAL3D_MIN_CELLS", "1")
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the device spatial 3D run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("the 3D spatial continuum diffusion step runs on the device"),
        "the forced device run must name the diffusion path:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu)
            .contains("the reactions, wall exchange and stochastic SSA step stay on the host"),
        "the note must say what stays on the host:\n{}",
        stderr(&gpu)
    );

    let cpu_body = stdout(&cpu);
    let gpu_body = stdout(&gpu);
    assert!(
        gpu_body.contains("\"backend\": \"gpu (") && gpu_body.contains("(spatial 3d)"),
        "the forced device run reports its GPU backend:\n{gpu_body}"
    );
    assert!(
        gpu_body.contains("\"integer_ledger_exact\": true"),
        "the device run keeps the integer ledger exact:\n{gpu_body}"
    );
    // The device updates every face from the pre-step counts while the host
    // sweep visits slots in order, so the integer-residual limit cycles differ
    // slightly; the steady tissue figures agree to a percent.
    for (key, tolerance) in [
        ("o2_before", 2.0e-2),
        ("o2_after", 2.0e-2),
        ("o2_inflow", 2.0e-2),
        ("o2_consumed", 2.0e-2),
        ("mean_tissue_o2", 2.0e-2),
        ("o2_wall_flux", 2.0e-2),
        ("diffusion_length", 5.0e-2),
    ] {
        let cpu_value = json_number(&cpu_body, key);
        let gpu_value = json_number(&gpu_body, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-12);
        assert!(
            relative < tolerance,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }
    assert!(
        json_number(&gpu_body, "min_tissue_o2") < json_number(&gpu_body, "mean_tissue_o2"),
        "the device tissue profile must fall away from the vessel:\n{gpu_body}"
    );
}

fn has_adapter() -> bool {
    physis_gpu::Device::new().is_ok()
}

#[test]
fn gpu_device_projection_matches_the_cpu_at_256() {
    let Ok(device) = physis_gpu::Device::new() else {
        return;
    };
    if physis_gpu::PressureProjection::check_limits(&device).is_err() {
        let explicit = run_example(&["--backend", "gpu", "--grid", "256", "--steps", "1"]);
        assert_eq!(explicit.status.code(), Some(3), "{}", stderr(&explicit));
        let auto = run_example(&["--backend", "auto", "--grid", "256", "--steps", "1"]);
        assert!(auto.status.success(), "{}", stderr(&auto));
        assert!(stderr(&auto).contains("falling back to the CPU"));
        assert!(stdout(&auto).contains("backend: cpu"));
        return;
    }

    // Above the threshold the coupled run projects on the device.
    let gpu = run_example(&["--backend", "gpu", "--grid", "256", "--steps", "2"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the 256x256 device run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("pressure projection runs on the device"),
        "the 256x256 run must name the device projection:\n{}",
        stderr(&gpu)
    );

    let cpu = run_example(&["--backend", "cpu", "--grid", "256", "--steps", "2"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU reference run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let gpu_report = stdout(&gpu);
    let cpu_report = stdout(&cpu);
    for key in [
        "sphere mean temperature:",
        "water mean temperature:",
        "mean upward velocity above sphere:",
        "peak upward velocity above sphere:",
        "return flow at the column edge:",
    ] {
        let gpu_value = value_after(&gpu_report, key);
        let cpu_value = value_after(&cpu_report, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }

    // The 80x80 example stays on the host projection and says so.
    let small = run_example(&["--backend", "gpu", "--steps", "1"]);
    assert_eq!(
        small.status.code(),
        Some(0),
        "the small GPU run must succeed:\nstderr:\n{}",
        stderr(&small)
    );
    assert!(
        stderr(&small).contains("keeps the pressure projection on the host"),
        "the 80x80 run must explain why it stays on the host:\n{}",
        stderr(&small)
    );
}

#[test]
fn gpu_backend_runs_the_example_and_agrees_with_the_cpu() {
    if !has_adapter() {
        eprintln!("skipping gpu_backend_runs_the_example_and_agrees_with_the_cpu: no adapter");
        return;
    }

    let cpu = run_example(&["--backend", "cpu"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU reference run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let cpu_report = stdout(&cpu);
    assert!(
        cpu_report.lines().any(|line| line == "backend: cpu"),
        "the CPU report names its backend:\n{cpu_report}"
    );

    // The coupled thermal–flow run uses the GPU energy step; momentum and the
    // pressure projection stay on the CPU reference solver.
    let gpu = run_example(&["--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "--backend gpu must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let report = stdout(&gpu);
    assert!(
        report
            .lines()
            .any(|line| line.starts_with("backend: gpu (")),
        "the coupled run reports its GPU backend:\n{report}"
    );
    assert!(
        !stderr(&gpu).contains("continues on the CPU backend"),
        "the coupled run must not fall back to the CPU:\n{}",
        stderr(&gpu)
    );
    assert!(
        number_after(&report, "simulated seconds:") == 5.0,
        "{report}"
    );
    assert_eq!(number_after(&report, "steps:"), 51.0, "\n{report}");

    let drift = relative_after(&report, "energy drift:");
    println!("GPU energy drift relative: {drift:.3e}");
    assert!(
        drift < 1e-9,
        "GPU energy drift {drift:e} must stay below 1e-9\n{report}"
    );

    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let gpu_value = value_after(&report, key);
        let cpu_value = value_after(&cpu_report, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }
    for key in [
        "mean upward velocity above sphere:",
        "peak upward velocity above sphere:",
        "return flow at the column edge:",
    ] {
        let gpu_value = value_after(&report, key);
        let cpu_value = value_after(&cpu_report, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-4,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }
    assert_eq!(
        parenthetical_number(&report, "peak upward velocity above sphere:", "R"),
        parenthetical_number(&cpu_report, "peak upward velocity above sphere:", "R"),
        "the plume peak sits at the same offset from the axis"
    );

    // `auto` prefers the GPU for the coupled run too.
    let auto = run_example(&["--backend", "auto", "--steps", "1"]);
    assert_eq!(
        auto.status.code(),
        Some(0),
        "--backend auto must succeed:\nstderr:\n{}",
        stderr(&auto)
    );
    let auto_report = stdout(&auto);
    assert!(
        auto_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (")),
        "auto must prefer the GPU when an adapter exists:\n{auto_report}"
    );
    assert!(
        !stderr(&auto).contains("falling back to the CPU backend"),
        "auto must not fall back when an adapter exists:\n{}",
        stderr(&auto)
    );

    // The GPU thermal step still runs, and still agrees with the CPU, for the
    // same case with the momentum law removed: a pure thermal drop.
    let thermal = thermal_fixture();
    let gpu = thermal.run_with(&["--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "--backend gpu must succeed on a thermal drop:\nstderr:\n{}",
        stderr(&gpu)
    );
    let report = stdout(&gpu);
    assert!(
        report
            .lines()
            .any(|line| line.starts_with("backend: gpu (")),
        "the report names the GPU backend:\n{report}"
    );
    let drift = relative_after(&report, "energy drift:");
    assert!(
        drift < 1e-6,
        "GPU energy drift {drift:e} must stay below 1e-6\n{report}"
    );

    let cpu = thermal.run_with(&["--backend", "cpu"]);
    assert_eq!(cpu.status.code(), Some(0));
    let cpu_report = stdout(&cpu);
    assert!(
        cpu_report.lines().any(|line| line == "backend: cpu"),
        "the CPU report names its backend:\n{cpu_report}"
    );
    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let gpu_value = value_after(&report, key);
        let cpu_value = value_after(&cpu_report, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-3,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
        );
    }

    let json = thermal.run_with(&["--backend", "gpu", "--json"]);
    assert_eq!(json.status.code(), Some(0));
    let body = stdout(&json);
    assert!(
        body.contains("\"backend\": \"gpu ("),
        "the JSON report names the GPU backend:\n{body}"
    );
}

/// The hot-sphere example with its momentum law removed, so it lowers to the
/// pure thermal path the GPU backend implements.
fn thermal_fixture() -> TempPhys {
    let source = fs::read_to_string(example()).expect("the example is readable");
    let start = source
        .find("law FluidMomentum")
        .expect("the example has the law");
    let end = start
        + source[start..]
            .find("\n}")
            .expect("the law has a closing brace")
        + "\n}".len();
    let mut thermal = String::from(&source[..start]);
    thermal.push_str(&source[end..]);
    let thermal: String = thermal
        .lines()
        .filter(|line| {
            !line.contains("traction")
                && !line.contains("Sphere.ext_force")
                && !line.contains("Sphere.ext_torque")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!thermal.contains("FluidMomentum"));
    TempPhys::new(&thermal)
}

/// The 3D conduction thermal solve on the device must match the CPU reference
/// at the example grid and at `--grid 96`, with a tight energy ledger, and the
/// 2D GPU thermal path must keep its behaviour.
#[test]
fn gpu_3d_thermal_matches_the_cpu() {
    if !has_adapter() {
        eprintln!("skipping gpu_3d_thermal_matches_the_cpu: no adapter");
        return;
    }

    for grid in [None, Some("96")] {
        let mut cpu_args = vec!["--backend", "cpu"];
        let mut gpu_args = vec!["--backend", "gpu"];
        if let Some(grid) = grid {
            cpu_args.extend(["--grid", grid]);
            gpu_args.extend(["--grid", grid]);
        }

        let cpu = run_example_3d(&cpu_args);
        assert_eq!(
            cpu.status.code(),
            Some(0),
            "the 3D CPU reference run must succeed:\nstderr:\n{}",
            stderr(&cpu)
        );
        let gpu = run_example_3d(&gpu_args);
        assert_eq!(
            gpu.status.code(),
            Some(0),
            "the 3D GPU run must succeed:\nstderr:\n{}",
            stderr(&gpu)
        );

        let gpu_report = stdout(&gpu);
        assert!(
            gpu_report
                .lines()
                .any(|line| line.starts_with("backend: gpu (")),
            "the 3D thermal run reports its GPU backend:\n{gpu_report}"
        );
        assert!(
            stderr(&gpu).contains("the 3D thermal step runs on the device"),
            "the 3D GPU run must name the device transport:\n{}",
            stderr(&gpu)
        );
        let drift = relative_after(&gpu_report, "energy drift:");
        assert!(
            drift < 1e-9,
            "3D GPU energy drift {drift:e} must stay below 1e-9\n{gpu_report}"
        );

        let cpu_report = stdout(&cpu);
        for key in ["sphere mean temperature:", "water mean temperature:"] {
            let gpu_value = value_after(&gpu_report, key);
            let cpu_value = value_after(&cpu_report, key);
            let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
            assert!(
                relative < 1e-6,
                "`{key}` disagrees by {relative:e} (GPU {gpu_value}, CPU {cpu_value})"
            );
        }
    }

    // The 2D GPU thermal path is unchanged.
    let two_d = thermal_fixture();
    let cpu = two_d.run_with(&["--backend", "cpu"]);
    let gpu = two_d.run_with(&["--backend", "gpu"]);
    assert_eq!(cpu.status.code(), Some(0), "{}", stderr(&cpu));
    assert_eq!(gpu.status.code(), Some(0), "{}", stderr(&gpu));
    let gpu_report = stdout(&gpu);
    assert!(
        gpu_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (")),
        "the 2D thermal path still reports its GPU backend:\n{gpu_report}"
    );
    let cpu_report = stdout(&cpu);
    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let relative = (value_after(&gpu_report, key) - value_after(&cpu_report, key)).abs()
            / value_after(&cpu_report, key).abs().max(1.0e-6);
        assert!(relative < 1e-3, "2D `{key}` disagrees by {relative:e}");
    }
}

/// A small pure-conduction 3D run stays on the host and says why, without
/// requiring an adapter.
#[test]
fn a_small_3d_thermal_run_stays_on_the_host_with_a_note() {
    let fixture = thermal_3d_fixture();
    let output = fixture.run_with(&["--backend", "gpu", "--grid", "16"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the small 3D thermal run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains(
            "keeps the thermal step on the host because 4096 cells is below the 65536 cell \
             threshold"
        ),
        "the small 3D run must explain the host fallback:\n{}",
        stderr(&output)
    );
    assert!(
        stdout(&output).lines().any(|line| line == "backend: cpu"),
        "the small 3D run reports the CPU backend:\n{}",
        stdout(&output)
    );
}

/// The hot-sphere 3D example with its momentum law removed, so it lowers to
/// the 3D conduction path the device transport implements.
fn thermal_3d_fixture() -> TempPhys {
    let start = COUPLED_3D_SOURCE
        .find("law FluidMomentum")
        .expect("the example has the law");
    let end = start
        + COUPLED_3D_SOURCE[start..]
            .find("\n}")
            .expect("the law has a closing brace")
        + "\n}".len();
    let mut thermal = String::from(&COUPLED_3D_SOURCE[..start]);
    thermal.push_str(&COUPLED_3D_SOURCE[end..]);
    let thermal: String = thermal
        .lines()
        .filter(|line| {
            !line.contains("traction")
                && !line.contains("Sphere.ext_force")
                && !line.contains("Sphere.ext_torque")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!thermal.contains("FluidMomentum"));
    TempPhys::new(&thermal)
}

#[test]
fn auto_falls_back_to_the_cpu_and_explicit_gpu_requires_an_adapter() {
    if has_adapter() {
        eprintln!(
            "skipping auto_falls_back_to_the_cpu_and_explicit_gpu_requires_an_adapter: \
             an adapter exists on this machine"
        );
        return;
    }

    let auto = run_example(&["--backend", "auto"]);
    assert_eq!(auto.status.code(), Some(0));
    assert!(
        stderr(&auto).contains("falling back to the CPU backend"),
        "auto must print the fallback note:\n{}",
        stderr(&auto)
    );
    assert!(
        stdout(&auto).lines().any(|line| line == "backend: cpu"),
        "auto ran on the CPU:\n{}",
        stdout(&auto)
    );

    let gpu = run_example(&["--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(3),
        "an explicit gpu run without an adapter exits 3:\nstdout:\n{}\nstderr:\n{}",
        stdout(&gpu),
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("no usable GPU adapter"),
        "the failure explains the missing adapter:\n{}",
        stderr(&gpu)
    );
    assert!(
        !stdout(&gpu).contains("elapsed"),
        "nothing ran:\n{}",
        stdout(&gpu)
    );
}

#[test]
fn grid_flag_overrides_the_adaptive_grid() {
    let output = run_example(&["--grid", "48", "--backend", "cpu"]);
    assert_eq!(output.status.code(), Some(0));
    let report = stdout(&output);
    assert!(
        report
            .lines()
            .any(|line| line.starts_with("grid: 48 x 48 cells")),
        "`--grid 48` selects a 48x48 grid:\n{report}"
    );
}

fn example_3d() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/hot_sphere_3d.phys")
}

fn example_reaction() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tissue_oxygen_2d.phys")
}

fn run_example_3d(extra: &[&str]) -> Output {
    let file = example_3d();
    let mut arguments = vec!["run", file.to_str().expect("utf-8 path")];
    arguments.extend_from_slice(extra);
    physis(&arguments)
}

/// The 3D grid dimensions on the report's `grid:` line.
fn grid_dimensions(report: &str) -> Vec<usize> {
    let line = report
        .lines()
        .find(|line| line.starts_with("grid:"))
        .unwrap_or_else(|| panic!("report has no `grid:` line:\n{report}"));
    line.split_whitespace()
        .filter_map(|token| token.parse().ok())
        .collect()
}

#[test]
fn the_3d_hot_sphere_example_runs_conduction_only() {
    let output = run_example_3d(&["--backend", "cpu"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);

    assert!(
        report.lines().any(|line| line == "backend: cpu"),
        "the explicit CPU run must report the CPU backend:\n{report}"
    );
    let dimensions = grid_dimensions(&report);
    assert_eq!(
        dimensions.len(),
        3,
        "a 3D grid has three extents:\n{report}"
    );
    assert!(
        dimensions.iter().all(|&cells| cells > 1),
        "the 3D grid spans every axis, got {dimensions:?}:\n{report}"
    );

    let simulated = number_after(&report, "simulated seconds:");
    assert!(
        (simulated - 5.0).abs() < 1e-9,
        "the solve horizon is 5.0 s, got {simulated}\n{report}"
    );
    assert_eq!(
        number_after(&report, "mass drift:"),
        0.0,
        "the conduction solve transports no mass:\n{report}"
    );
    let energy = relative_after(&report, "energy drift:");
    assert!(
        energy < 1e-9,
        "relative energy drift {energy} must stay below 1e-9\n{report}"
    );
    assert!(
        stderr(&output).contains("beyond the coupled 3D reference solver's budget"),
        "the 3D example explains why it stays conduction only:\n{}",
        stderr(&output)
    );
}

/// A small `Volume3D` tank with the hot-sphere laws, scaled down so the coupled
/// reference solve fits in the test time on a coarse grid.
const COUPLED_3D_SOURCE: &str = r"
domain Tank : Volume3D<m> [box: (0..0.6, 0..0.6, 0..0.6), adaptive: 1mm..5cm]

material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0, 0)<m/s>
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field T : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 8<cm>), pos: (0.3, 0.3, 0.3)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}

law FluidMomentum(m: Water) over Tank \ Sphere {
    let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)
    let f_buoy : Vector<N/m³> = m.rho0 * g * (1.0 - m.beta * (T - m.T_ref))
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma + f_buoy
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    v|_S == Sphere.vel + Sphere.omega × (x - Sphere.pos)
    let traction : Vector<Pa> = sigma · n_out
    Sphere.ext_force += ∫_S traction dA
    Sphere.ext_torque += ∫_S ((x - Sphere.pos) × traction) dA
    T|_S == Sphere.T_s|_S
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇Sphere.T_s · n_out)|_S
}

solve ThermalDrop for 0.5<s> {
    timestep : local_cfl(max_courant: 0.5)
}
";

#[test]
fn the_3d_coupled_run_raises_a_plume_and_conserves_energy() {
    let fixture = TempPhys::new(COUPLED_3D_SOURCE);
    let output = fixture.run_with(&["--backend", "cpu", "--grid", "16"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D coupled run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert_eq!(grid_dimensions(&report), [16, 16, 16], "\n{report}");

    let mean = value_after(&report, "mean upward velocity above sphere:");
    assert!(
        mean > 0.0,
        "the 3D buoyant plume must rise, got mean upward velocity {mean:e} m/s\n{report}"
    );
    let peak = value_after(&report, "peak upward velocity above sphere:");
    assert!(
        peak > 0.0,
        "the 3D plume core must rise, got peak upward velocity {peak:e} m/s\n{report}"
    );
    let divergence = value_after(&report, "max |div v| after projection:");
    assert!(
        divergence < 1e-10,
        "post-projection divergence {divergence:e} 1/s must stay below 1e-10\n{report}"
    );
    let drift = relative_after(&report, "energy drift:");
    assert!(
        drift < 1e-9,
        "3D coupled energy drift {drift:e} must stay below 1e-9\n{report}"
    );
    assert!(
        report.contains("pressure CG iterations per step: mean"),
        "the report names the 3D pressure iterations:\n{report}"
    );
    assert!(
        report.contains("operator split: momentum prediction"),
        "the report states the 3D split order:\n{report}"
    );
    assert!(
        report.contains("max slip speed on body:"),
        "the report names the 3D body slip:\n{report}"
    );

    // An explicit GPU request on the coupled path stays on the host below the
    // device threshold and says why.
    let gpu = fixture.run_with(&["--backend", "gpu", "--grid", "16"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the 3D coupled GPU request must still run on the CPU:\nstderr:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("keeps the pressure projection and thermal step on the host"),
        "the 3D coupled GPU request must explain the host fallback:\n{}",
        stderr(&gpu)
    );
    assert!(
        stdout(&gpu).lines().any(|line| line == "backend: cpu"),
        "the 3D GPU request reports the CPU backend:\n{}",
        stdout(&gpu)
    );

    // The 2D coupled reference does not move when the 3D path is added.
    let reference = physis(&[
        "run",
        example().to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        reference.status.code(),
        Some(0),
        "the 2D coupled run failed:\n{}",
        stderr(&reference)
    );
    let two_d = stdout(&reference);
    assert_eq!(number_after(&two_d, "steps:"), 51.0, "\n{two_d}");
    assert!(
        (value_after(&two_d, "max velocity:") - 0.0019743470570060713).abs() < 1e-15,
        "2D max velocity moved:\n{two_d}"
    );
    assert!(
        (value_after(&two_d, "mean upward velocity above sphere:") - 0.00015403032286221945).abs()
            < 1e-15,
        "2D plume mean moved:\n{two_d}"
    );
}

/// A dense sphere settling in a quiescent 3D box, matching the
/// `physis-discir` `flow3d_body_settling` test.
const SETTLING_3D_SOURCE: &str = r"
domain Tank : Volume3D<m> [box: (0..0.1, 0..0.1, 0..0.1), adaptive: 1mm..5mm]

material Water {
    rho0: 998.0<kg/m³>, mu: 0.5<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 1003.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0, 0)<m/s>
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field Theta : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 10<mm>), pos: (0.05, 0.05, 0.05)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    gravity: (0, -9.81, 0)<m/s^2>,
    field Theta_s : Scalar<K> @Cell over self = 293.15<K>
}

law FluidMomentum(m: Water) over Tank \ Sphere conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂Theta/∂t + v · ∇Theta) == ∇ · (m.k * ∇Theta)
}

law SolidThermal(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DTheta_s/Dt) == ∇ · (m.k * ∇Theta_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    v|_S == Sphere.vel + Sphere.omega × (x - Sphere.pos)
    let traction : Vector<Pa> = sigma · n_out
    Sphere.ext_force += ∫_S traction dA
    Sphere.ext_torque += ∫_S ((x - Sphere.pos) × traction) dA
    Theta|_S == Sphere.Theta_s|_S
    (-Water.k * ∇Theta · n_out)|_S == (-Steel.k * ∇Sphere.Theta_s · n_out)|_S
}

solve Settle for 0.8<s> {
    timestep : local_cfl(max_courant: 1.0)
}
";

#[test]
fn a_3d_gravity_declared_body_settles_like_the_library() {
    let fixture = TempPhys::new(SETTLING_3D_SOURCE);
    let output = fixture.run_with(&["--backend", "cpu", "--grid", "20", "--steps", "120"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D settling run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let velocity = tuple3_after(&report, "body velocity:")[1];
    let centre = tuple3_after(&report, "body centre:")[1];
    let travelled = value_after(&report, "body distance travelled:");
    let residual = value_after(&report, "body + fluid momentum residual:");

    let stokes = 2.0 * (1003.0 - 998.0) * 9.81 * 0.01 * 0.01 / (9.0 * 0.5);
    let reynolds = 998.0 * velocity.abs() * 2.0 * 0.01 / 0.5;
    let corrected = if reynolds > 0.1 {
        stokes / (1.0 + 0.15 * reynolds.powf(0.687))
    } else {
        stokes
    };
    let error = (velocity.abs() - corrected).abs() / corrected;
    println!(
        "measured 3D settling speed {:.4e} m/s vs Stokes {:.4e} m/s (Re {:.3e}), \
         {:.2}% off; momentum residual {:.3e}",
        velocity.abs(),
        stokes,
        reynolds,
        100.0 * error,
        residual
    );

    assert!(
        velocity < 0.0,
        "the dense sphere must settle: {velocity} m/s\n{report}"
    );
    assert!(
        centre < 0.05,
        "the centre must move down: {centre} m\n{report}"
    );
    assert!(
        travelled > 0.0,
        "the body must travel: {travelled} m\n{report}"
    );
    // Coarse 20^3 grid with four cells across the sphere diameter: the
    // pressure-inclusive transient settles at 1.4839e-3 m/s, about 32% below
    // the Stokes value (2.18e-3 m/s). The bounded test checks the order of
    // magnitude and the momentum ledger; the finer-grid Stokes comparison is
    // in `flow3d_body_settling.rs`. See docs/numerics.md.
    assert!(
        error < 0.45,
        "settling speed {velocity:e} is {:.2}% off Stokes {corrected:e}",
        100.0 * error
    );
    assert!(
        reynolds < 0.1,
        "Re = {reynolds:e} must stay in the Stokes regime"
    );
    assert!(
        residual < 1e-10,
        "body + fluid momentum residual {residual:e} must stay below 1e-10"
    );
    assert!(
        report.contains("body torque:"),
        "the report names the body torque:\n{report}"
    );
    assert!(
        report.contains("body angular velocity:"),
        "the report names the angular velocity:\n{report}"
    );
}

/// A 3D body with a constant declared couple traction is pushed along the
/// traction direction; the integrated surface force joins the momentum ledger
/// and is reported in text and JSON.
#[test]
fn a_3d_body_with_a_declared_traction_accelerates_and_reports_the_force() {
    let source = SETTLING_3D_SOURCE
        .replace("gravity: (0, -9.81, 0)<m/s^2>,", "")
        .replace(
            "let traction : Vector<Pa> = sigma · n_out",
            "let traction : Vector<Pa> = (100, 0, 0)<Pa>",
        );
    assert_ne!(
        source, SETTLING_3D_SOURCE,
        "the fixture changed the traction"
    );
    let fixture = TempPhys::new(&source);
    let output = fixture.run_with(&["--backend", "cpu", "--grid", "20", "--steps", "1"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D traction run must succeed:\nstderr:\n{}\nstdout:\n{}",
        stderr(&output),
        stdout(&output)
    );
    let report = stdout(&output);
    let centre = tuple3_after(&report, "body centre:");
    let velocity = tuple3_after(&report, "body velocity:");
    let force = tuple3_after(&report, "body net force:");
    let traction = tuple3_after(&report, "declared interface traction:");
    let traction_force = tuple3_after(&report, "declared interface traction force:");
    let travelled = value_after(&report, "body distance travelled:");
    let residual = value_after(&report, "body + fluid momentum residual:");

    let expected_force = 100.0 * 4.0 * std::f64::consts::PI * 0.01 * 0.01;
    assert!(
        velocity[0] > 0.0,
        "the declared +x traction must accelerate the sphere, got {velocity:?} m/s\n{report}"
    );
    assert!(
        centre[0] > 0.05 && travelled > 0.0,
        "the sphere must move along +x from 0.05 m, centre {centre:?} m, travelled {travelled:e} m\n{report}"
    );
    assert!(
        (traction[0] - 100.0).abs() < 1e-12
            && traction[1].abs() < 1e-12
            && traction[2].abs() < 1e-12,
        "the report must repeat the declared traction (100, 0, 0) Pa, got {traction:?}\n{report}"
    );
    assert!(
        (traction_force[0] - expected_force).abs() < 1e-12 * expected_force
            && traction_force[1].abs() < 1e-12
            && traction_force[2].abs() < 1e-12,
        "the integrated traction force must be traction × 4πR² = {expected_force:e} N, got \
         {traction_force:?}\n{report}"
    );
    assert!(
        (force[0] - expected_force).abs() < 1e-9 * expected_force
            && force[1].abs() < 1e-9
            && force[2].abs() < 1e-9,
        "at the first step the net force must equal the declared {expected_force:e} N, got \
         {force:?}\n{report}"
    );
    assert!(
        residual < 1e-10,
        "the declared traction must enter the body+fluid momentum budget, residual {residual:e}\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("declared uniform interface traction"),
        "the couple note must state the declared traction:\n{notes}"
    );
    assert!(
        !notes.contains("held at its initial position"),
        "a declared traction must release the body:\n{notes}"
    );

    let json = fixture.run_with(&["--backend", "cpu", "--grid", "20", "--steps", "1", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the 3D traction JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    let json_traction = json_tuple3(&body, "body_traction");
    let json_force = json_tuple3(&body, "body_traction_force");
    assert!(
        (json_traction[0] - 100.0).abs() < 1e-12
            && json_traction[1].abs() < 1e-12
            && json_traction[2].abs() < 1e-12,
        "the JSON report must carry the declared traction (100, 0, 0) Pa, got {json_traction:?}\n{body}"
    );
    assert!(
        (json_force[0] - expected_force).abs() < 1e-12 * expected_force
            && json_force[1].abs() < 1e-12
            && json_force[2].abs() < 1e-12,
        "the JSON report must carry the integrated force {expected_force:e} N, got {json_force:?}\n{body}"
    );
    assert!(
        !body.contains("\"body_traction\": null"),
        "the JSON report must not null the declared traction:\n{body}"
    );
}

/// A 3D coupled run at `--grid 96` puts the projection and coupled thermal
/// advection–diffusion on the device and agrees with the CPU reference.
#[test]
fn a_3d_coupled_grid_96_run_uses_device_projection_and_gpu_thermal() {
    let Ok(device) = physis_gpu::Device::new() else {
        return;
    };
    if let Err(err) = physis_gpu::PressureProjection3D::check_limits(&device) {
        eprintln!("skipping 3D device projection: {err}");
        return;
    }
    let expected_backend = format!("backend: gpu ({})", device.info().backend).to_lowercase();
    let source = SETTLING_3D_SOURCE.replace(
        "field v : Vector<m/s> @Edge over Tank = (0, 0, 0)",
        "field v : Vector<m/s> @Edge over Tank = (0.01, 0, 0)",
    );
    let fixture = TempPhys::new(&source);
    let cpu = fixture.run_with(&["--backend", "cpu", "--grid", "96", "--steps", "1"]);
    let gpu = fixture.run_with(&["--backend", "gpu", "--grid", "96", "--steps", "1"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the 3D CPU run failed:\nstderr:\n{}",
        stderr(&cpu)
    );
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the 3D GPU run failed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let cpu_report = stdout(&cpu);
    let gpu_report = stdout(&gpu);
    assert!(
        gpu_report.lines().any(|line| line == expected_backend),
        "the 3D GPU run must report the selected backend:\n{gpu_report}"
    );
    assert!(
        stderr(&gpu).contains("the 3D coupled pressure projection runs on the device"),
        "the 3D GPU run must name the device projection:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu)
            .contains("the 3D momentum prediction and Brinkman penalization run on the device"),
        "the 3D GPU run must name the device momentum prediction:\n{}",
        stderr(&gpu)
    );
    assert!(
        stderr(&gpu).contains("the 3D thermal advection-diffusion step runs on the device"),
        "the 3D GPU run must name the device thermal step:\n{}",
        stderr(&gpu)
    );

    for key in ["body centre:", "body velocity:"] {
        let cpu_tuple = tuple3_after(&cpu_report, key);
        let gpu_tuple = tuple3_after(&gpu_report, key);
        for index in 0..3 {
            let relative =
                (gpu_tuple[index] - cpu_tuple[index]).abs() / cpu_tuple[index].abs().max(1.0e-6);
            assert!(
                relative < 1e-6,
                "`{key}` component {index} disagrees by {relative:e}: CPU {cpu_tuple:?}, GPU {gpu_tuple:?}"
            );
        }
    }
    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let cpu_value = value_after(&cpu_report, key);
        let gpu_value = value_after(&gpu_report, key);
        let relative = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e}: CPU {cpu_value}, GPU {gpu_value}"
        );
    }
}

#[test]
fn the_3d_json_report_carries_the_grid_and_drift() {
    let output = run_example_3d(&["--json"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D JSON run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let body = stdout(&output);
    assert!(
        body.contains("\"grid\": {\"nx\":") && body.contains("\"ny\":") && body.contains("\"nz\":"),
        "the JSON report carries the 3D grid:\n{body}"
    );
    assert_eq!(json_number(&body, "mass_drift"), 0.0);
    assert!(
        json_number(&body, "energy_drift_relative") < 1e-9,
        "the JSON energy drift must stay below 1e-9:\n{body}"
    );
    assert_eq!(
        json_number(&body, "simulated_seconds"),
        number_after(&stdout(&run_example_3d(&[])), "simulated seconds:")
    );
}

/// The 2D reference runs keep the numbers they had before the 3D lowering
/// landed, so adding `Volume3D` support cannot move a 2D baseline.
#[test]
fn the_2d_examples_keep_their_reference_numbers() {
    let thermal = physis(&[
        "run",
        example().to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        thermal.status.code(),
        Some(0),
        "the 2D thermal run failed:\n{}",
        stderr(&thermal)
    );
    let report = stdout(&thermal);
    assert_eq!(grid_dimensions(&report), [80, 80], "\n{report}");
    assert_eq!(number_after(&report, "steps:"), 51.0, "\n{report}");
    assert!(
        (value_after(&report, "sphere mean temperature:") - 598.9964179614548).abs() < 1e-9,
        "\n{report}"
    );
    assert!(
        (value_after(&report, "water mean temperature:") - 293.15173665174956).abs() < 1e-9,
        "\n{report}"
    );

    let reaction = physis(&[
        "run",
        example_reaction().to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        reaction.status.code(),
        Some(0),
        "the 2D reaction run failed:\n{}",
        stderr(&reaction)
    );
    let report = stdout(&reaction);
    assert_eq!(grid_dimensions(&report), [31, 31], "\n{report}");
    assert_eq!(number_after(&report, "steps:"), 171.0, "\n{report}");
    assert_eq!(number_after(&report, "max CFL:"), 0.9, "\n{report}");
}

fn relative_element_drift(report: &str, element: &str) -> f64 {
    let key = format!("element {element}:");
    let line = report
        .lines()
        .find(|line| line.starts_with(&key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{report}"));
    let (_, tail) = line
        .split_once("relative drift ")
        .expect("the element line carries a relative drift");
    tail.trim_end_matches(')')
        .trim()
        .parse()
        .unwrap_or_else(|error| panic!("`{key}` drift is not a number in {line:?}: {error}"))
}

#[test]
fn tissue_example_reports_products_and_conserves_elements() {
    let output = physis(&[
        "run",
        example_reaction().to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 2D reaction run failed:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(report.contains("Glucose total:"), "\n{report}");
    for product in ["CO2 total:", "H2O total:"] {
        assert!(
            report.contains(product),
            "missing `{product}` in:\n{report}"
        );
    }
    assert!(
        !report.contains("ATP total:"),
        "the balanced respiration reaction has no ATP product:\n{report}"
    );
    assert!(
        report.contains("stoichiometry: atoms balance"),
        "missing the stoichiometry check in:\n{report}"
    );
    for element in ["C", "H", "O"] {
        let drift = relative_element_drift(&report, element);
        assert!(
            drift < 1e-12,
            "element {element} relative drift {drift:e} exceeds 1e-12:\n{report}"
        );
    }
}

#[test]
fn multiple_reactions_share_species_products_and_conserve_elements() {
    let source = r#"
domain Tissue : Volume2D<mm> [box: (0..1, 0..1), adaptive: 5um..40um]
domain Vessel : Volume2D<mm> [box: (-0.1..0, 0..1), adaptive: 5um..40um]

species A in Tissue { formula: C2H4, D: 2.0e-9<m²/s> }
species B in Tissue { formula: C2H4, D: 2.0e-9<m²/s> }
species Carbon in Tissue { formula: C }
species O2_tissue in Tissue { formula: O2, D: 2.0e-9<m²/s> }
species O2_blood in Vessel { formula: O2 }

field O2_blood : Scalar<mol/m³> @Cell over Vessel = 0.01<mol/m³>
field A : Scalar<mol/m³> @Cell over Tissue = 1.0<mol/m³>
field B : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>
field Carbon : Scalar<mol/m³> @Cell over Tissue = 1.0<mol/m³>
field O2_tissue : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>

reaction Isomerise over Tissue conserves atoms {
    A -> B
    rate : mass_action(k: 1.0<1/s>)
}
reaction Reverse over Tissue conserves atoms {
    B -> A
    rate : mass_action(k: 0.5<1/s>)
}
reaction Respire over Tissue conserves atoms {
    Carbon + O2_tissue -> CO2
    rate : michaelis_menten(Vmax: 5.0e-4<mol/(m³*s)>, Km: 0.1<mol/m³>, substrate: O2_tissue)
}

couple CapillaryWall on M = ∂(Vessel ∩ Tissue) {
    let permeability : Scalar<m/s> = 5.0e-3<m/s>
    flux(O2_tissue)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}

solve TissueMetabolism for 0.5<s> {
    timestep : local_cfl(max_courant: 0.9)
}
"#;
    let fixture = TempPhys::new(source);
    let output = fixture.run_with(&["--backend", "cpu", "--grid", "4"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the multi-reaction run failed:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("CO2 total:"),
        "products are tracked:\n{report}"
    );
    assert!(
        report.contains("stoichiometry: atoms balance across 3 reaction(s)"),
        "all three reactions are in the network:\n{report}"
    );
    let a = value_after(&report, "A total:");
    let b = value_after(&report, "B total:");
    let ratio = b / a;
    let analytic = 1.0 / 0.5;
    let relative = (ratio - analytic).abs() / analytic;
    assert!(
        relative < 1e-3,
        "B/A={ratio} analytic={analytic} relative error={relative:e}:\n{report}"
    );
    for element in ["C", "H", "O"] {
        let drift = relative_element_drift(&report, element);
        assert!(
            drift < 1e-12,
            "element {element} relative drift {drift:e} exceeds 1e-12:\n{report}"
        );
    }
}

#[test]
fn a_two_to_one_ellipse_tumbles_in_simple_shear() {
    use physis_discir::flow::{
        Brinkman, Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow, RigidBody2D,
    };
    use physis_discir::{CflControl, Grid2D, Scalar2D};

    // A steady sinusoidal shear u = U sin(k y), maintained by a fixed
    // temperature field whose buoyancy force balances viscosity (a Kolmogorov
    // shear). At its zero crossing y = Ly/2 the local flow is simple shear
    // u ~= -gamma (y - Ly/2) with gamma = U k = 1, and the 2:1 ellipse centred
    // there sees no mean flow.
    let gamma = 1.0;
    let (lx, ly) = (8.0, 20.0);
    let (nx, ny) = (20, 50);
    let grid = Grid2D::new(0.0, 0.0, lx, ly, nx, ny).unwrap();
    let rho = 1.0;
    let nu = 1.0;
    let k = std::f64::consts::TAU / ly;
    let amplitude = gamma / k;
    let buoyancy = Buoyancy::new([1.0, 0.0], 1.0, 0.0);
    let config = FlowConfig::new(nu)
        .with_density(rho)
        .with_buoyancy(buoyancy)
        .with_bounds(FlowBounds::periodic())
        .with_brinkman(Brinkman::new(1.0e-4))
        .with_pressure_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, y| [amplitude * (k * y).sin(), 0.0]);
    let mut temperature = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let y = grid.cell_center(i, j)[1];
        temperature.set_value(i, j, -nu * amplitude * k * k * (k * y).sin());
    }
    let mut body = RigidBody2D::new_ellipse(
        [lx / 2.0, ly / 2.0],
        [0.0, 0.0],
        0.0,
        0.0,
        [1.0, 0.5],
        rho,
        rho,
        [0.0, 0.0],
    )
    .unwrap();
    let mut region = body.region(&grid);
    let cfl = CflControl::default();

    let analytic = 2.0 * std::f64::consts::PI / gamma * (2.0 + 0.5);
    let target_turns = 3.0;
    let max_steps = 6000;
    let mut time = 0.0;
    let mut previous_angle = body.angle;
    let mut crossings: Vec<f64> = Vec::new();
    let mut worst_angular_residual: f64 = 0.0;
    let mut steps_taken = 0;
    for _ in 0..max_steps {
        let added_inertia = body.rotational_added_inertia(rho, &region, &grid);
        flow.set_body_velocity([0.0, 0.0]);
        flow.set_body_angular_velocity(body.angular_velocity);
        flow.set_body_pivot(body.centre);
        let fluid_l_before = flow.angular_momentum();
        let carried_inertia = body.carried_inertia(added_inertia);
        let body_l_before = carried_inertia * body.angular_velocity;
        let flow_step = flow
            .step(&cfl, 1.0, Some(&temperature), Some(&region))
            .unwrap();
        let motion = body
            .advance(
                flow_step.dt,
                [0.0, 0.0],
                flow_step.penalty_torque,
                0.0,
                added_inertia,
                None,
            )
            .unwrap();
        region = body.region(&grid);
        let fluid_l_after = flow.angular_momentum();
        let body_l_after = carried_inertia * body.angular_velocity;
        let angular = flow_step.angular_impulse;
        let expected = angular.advective
            + angular.viscous
            + angular.pressure
            + angular.body
            + angular.buoyancy
            + angular.inflow
            - angular.outflow
            + angular.enforcement
            + motion.lagged_angular_impulse;
        let before = fluid_l_before + body_l_before;
        let after = fluid_l_after + body_l_after;
        let scale = before.abs().max(after.abs()).max(expected.abs());
        if scale > 1.0e-14 {
            worst_angular_residual =
                worst_angular_residual.max((after - before - expected).abs() / scale);
        }
        time += flow_step.dt;
        for turn in 1..=8 {
            let level = turn as f64 * std::f64::consts::TAU;
            if previous_angle < level && body.angle >= level {
                let fraction = (level - previous_angle) / (body.angle - previous_angle);
                crossings.push(time - flow_step.dt + fraction * flow_step.dt);
            }
        }
        previous_angle = body.angle;
        steps_taken += 1;
        if steps_taken % 1000 == 0 {
            println!(
                "  step {steps_taken}: t={time:.3} angle={:.4} omega={:.4} turns={} residual={worst_angular_residual:.2e}",
                body.angle,
                body.angular_velocity,
                crossings.len()
            );
        }
        if body.angle.abs() >= target_turns * std::f64::consts::TAU {
            break;
        }
    }

    let measured = if crossings.len() >= 2 {
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    } else {
        f64::NAN
    };
    let percent = 100.0 * (measured - analytic).abs() / analytic;
    println!(
        "Jeffery orbit: {} steps, {} turn(s), measured period {:.5} s vs analytic {:.5} s \
         ({:.2}% off); worst angular-momentum residual {:.3e}",
        steps_taken,
        crossings.len(),
        measured,
        analytic,
        percent,
        worst_angular_residual
    );
    assert!(
        worst_angular_residual < 1.0e-10,
        "angular momentum residual {worst_angular_residual:e} must stay below 1e-10"
    );
    assert!(
        crossings.len() >= 2,
        "expected at least two turns, got {} crossings:\n{crossings:?}",
        crossings.len()
    );
    assert!(
        percent < 5.0,
        "measured Jeffery period {measured:.5} s is {percent:.2}% off the analytic {analytic:.5} s"
    );
}

/// The hot-sphere case without the momentum law: a 2D conduction thermal run
/// that both the dense CPU path and `--tiles` support.
const THERMAL_SOURCE: &str = r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 5mm..5cm]

material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field T : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Circle2D(radius: 5<cm>), pos: (0.5, 0.5)<m>,
    vel: (0, 0)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}

law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇Sphere.T_s · n_out)|_S
}

solve ThermalDrop for 0.2<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#;

#[test]
fn tiled_thermal_run_matches_the_dense_drift_and_reports_the_decomposition() {
    let fixture = TempPhys::new(THERMAL_SOURCE);
    let dense = fixture.run_with(&["--backend", "cpu", "--grid", "64", "--steps", "3"]);
    assert_eq!(
        dense.status.code(),
        Some(0),
        "the dense thermal run must succeed:\nstderr:\n{}",
        stderr(&dense)
    );
    let tiled = fixture.run_with(&["--grid", "64", "--tiles", "4", "4", "--steps", "3"]);
    assert_eq!(
        tiled.status.code(),
        Some(0),
        "the tiled thermal run must succeed:\nstderr:\n{}",
        stderr(&tiled)
    );

    let dense_report = stdout(&dense);
    let tiled_report = stdout(&tiled);
    let dense_drift = number_after(&dense_report, "energy drift:");
    let tiled_drift = number_after(&tiled_report, "energy drift:");
    assert!(
        (tiled_drift - dense_drift).abs() < 1e-9,
        "tiled energy drift {tiled_drift:e} must match dense {dense_drift:e}\n\
         dense:\n{dense_report}\ntiled:\n{tiled_report}"
    );
    let dense_relative = relative_after(&dense_report, "energy drift:");
    let tiled_relative = relative_after(&tiled_report, "energy drift:");
    assert!(
        (tiled_relative - dense_relative).abs() < 1e-9,
        "tiled relative drift {tiled_relative:e} must match dense {dense_relative:e}"
    );
    assert_eq!(
        number_after(&dense_report, "steps:"),
        number_after(&tiled_report, "steps:"),
        "both paths must take the same number of steps"
    );

    assert!(
        tiled_report.contains("bricks: 16 (4 x 4 of 16 x 16 cells, level 1)"),
        "the report names the brick decomposition:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("level distribution:"),
        "the report carries the level distribution:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("skipped brick-steps:"),
        "the report counts skipped brick-steps:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("not a speedup"),
        "the report must not imply a speedup:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("backend: cpu (tiled)"),
        "the tiled path names itself:\n{tiled_report}"
    );
}

#[test]
fn tiled_json_carries_the_same_tiling_fields() {
    let fixture = TempPhys::new(THERMAL_SOURCE);
    let output = fixture.run_with(&[
        "--grid", "64", "--tiles", "4", "4", "--steps", "2", "--json",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the tiled JSON run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    for expected in [
        "\"backend\": \"cpu (tiled)\"",
        "\"bricks\": 16",
        "\"level_distribution\"",
        "\"skipped_brick_steps\"",
        "\"energy_drift\"",
        "\"note\": \"a brick decomposition for adaptivity, not a speedup",
    ] {
        assert!(
            report.contains(expected),
            "the tiled JSON report is missing {expected}:\n{report}"
        );
    }
}

#[test]
fn tiled_rejects_unsupported_combinations_with_exit_two() {
    let coupled = run_example(&["--tiles", "2", "2", "--steps", "1"]);
    assert_eq!(
        coupled.status.code(),
        Some(2),
        "a coupled thermal–flow run must be rejected:\nstderr:\n{}",
        stderr(&coupled)
    );
    let message = stderr(&coupled);
    assert!(
        message.contains("--tiles only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("coupled thermal–flow"), "{message}");

    let three_d = {
        let file = example_3d();
        physis(&[
            "run",
            file.to_str().expect("utf-8 path"),
            "--grid",
            "32",
            "--tiles",
            "2",
            "2",
            "--steps",
            "1",
        ])
    };
    assert_eq!(
        three_d.status.code(),
        Some(2),
        "a 3D run must be rejected:\nstderr:\n{}",
        stderr(&three_d)
    );
    assert!(stderr(&three_d).contains("3D"), "{}", stderr(&three_d));

    let fixture = TempPhys::new(THERMAL_SOURCE);
    let uneven = fixture.run_with(&["--grid", "64", "--tiles", "3", "3", "--steps", "1"]);
    assert_eq!(
        uneven.status.code(),
        Some(2),
        "an uneven decomposition must be rejected:\nstderr:\n{}",
        stderr(&uneven)
    );
    assert!(
        stderr(&uneven).contains("do not tile a"),
        "{}",
        stderr(&uneven)
    );
}

fn example_conduction() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/conduction_2d.phys")
}

fn run_conduction(extra: &[&str]) -> Output {
    let file = example_conduction();
    let mut arguments = vec![
        "run",
        file.to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ];
    arguments.extend_from_slice(extra);
    physis(&arguments)
}

#[test]
fn the_conduction_example_tiles_match_the_dense_drift() {
    let dense = run_conduction(&[]);
    assert_eq!(
        dense.status.code(),
        Some(0),
        "the dense conduction run must succeed:\nstderr:\n{}",
        stderr(&dense)
    );
    let tiled = run_conduction(&["--tiles", "4", "4"]);
    assert_eq!(
        tiled.status.code(),
        Some(0),
        "the tiled conduction run must succeed:\nstderr:\n{}",
        stderr(&tiled)
    );

    let dense_report = stdout(&dense);
    let tiled_report = stdout(&tiled);
    assert!(
        !dense_report.contains("operator split:"),
        "the example must stay on the conduction path:\n{dense_report}"
    );
    assert!(
        tiled_report.contains("backend: cpu (tiled)"),
        "the tiled path names itself:\n{tiled_report}"
    );
    assert_eq!(
        number_after(&dense_report, "steps:"),
        number_after(&tiled_report, "steps:"),
        "both paths must take the same number of steps"
    );
    let dense_drift = relative_after(&dense_report, "energy drift:");
    let tiled_drift = relative_after(&tiled_report, "energy drift:");
    assert!(
        (tiled_drift - dense_drift).abs() <= 1e-9 * dense_drift.abs().max(tiled_drift.abs()),
        "tiled relative drift {tiled_drift:e} must match dense {dense_drift:e}\n\
         dense:\n{dense_report}\ntiled:\n{tiled_report}"
    );
    for expected in [
        "bricks: 16 (4 x 4 of 32 x 32 cells, level 2)",
        "level distribution:",
        "skipped brick-steps:",
    ] {
        assert!(
            tiled_report.contains(expected),
            "the tiled report is missing `{expected}`:\n{tiled_report}"
        );
    }

    let json = run_conduction(&["--tiles", "4", "4", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the tiled JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let report = stdout(&json);
    for expected in [
        "\"backend\": \"cpu (tiled)\"",
        "\"bricks\": 16",
        "\"bricks_xy\": [4, 4]",
        "\"brick_side\": 32",
        "\"level_distribution\"",
        "\"skipped_brick_steps\"",
        "\"energy_drift\"",
    ] {
        assert!(
            report.contains(expected),
            "the tiled JSON report is missing {expected}:\n{report}"
        );
    }
}

/// The 2D tiled conduction path steps its bricks on the device when the GPU
/// backend is requested, and its final field agrees with the dense CPU
/// reference.
#[test]
fn tiled_gpu_conduction_matches_the_dense_cpu_and_reports_the_device() {
    if !has_adapter() {
        eprintln!(
            "skipping tiled_gpu_conduction_matches_the_dense_cpu_and_reports_the_device: no adapter"
        );
        return;
    }
    let file = example_conduction();
    let run = |extra: &[&str]| {
        let mut arguments = vec!["run", file.to_str().expect("utf-8 path")];
        arguments.extend_from_slice(extra);
        physis(&arguments)
    };

    let dense = run(&["--backend", "cpu"]);
    assert_eq!(
        dense.status.code(),
        Some(0),
        "the dense conduction run must succeed:\nstderr:\n{}",
        stderr(&dense)
    );
    let dense_report = stdout(&dense);

    let gpu = run(&["--tiles", "4", "4", "--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the tiled GPU conduction run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let gpu_report = stdout(&gpu);
    let notes = stderr(&gpu);
    assert!(
        notes.contains("the 2D tiled conduction schedule steps on the device"),
        "the tiled GPU run must name the device schedule:\n{notes}"
    );
    assert!(
        gpu_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (") && line.ends_with("(tiled)")),
        "the tiled GPU run must report the device backend:\n{gpu_report}"
    );
    assert!(
        gpu_report.contains("bricks: 16 (4 x 4 of 32 x 32 cells)"),
        "the tiled GPU report names the brick decomposition:\n{gpu_report}"
    );
    assert!(
        gpu_report.contains("cell buckets: fine"),
        "the tiled GPU report names the cell buckets:\n{gpu_report}"
    );
    assert_eq!(
        number_after(&gpu_report, "steps:"),
        3.0,
        "the tiled GPU run matches the dense step count:\n{gpu_report}"
    );

    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let dense_value = value_after(&dense_report, key);
        let gpu_value = value_after(&gpu_report, key);
        let relative = (gpu_value - dense_value).abs() / dense_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, dense CPU {dense_value})"
        );
    }
    let dense_drift = relative_after(&dense_report, "energy drift:");
    let gpu_drift = relative_after(&gpu_report, "energy drift:");
    assert!(
        gpu_drift < 1e-12 && (gpu_drift - dense_drift).abs() < 1e-12,
        "tiled GPU relative energy drift {gpu_drift:e} must match dense {dense_drift:e}\n\
         dense:\n{dense_report}\ntiled GPU:\n{gpu_report}"
    );

    let json = run(&["--tiles", "4", "4", "--backend", "gpu", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the tiled GPU JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"gpu (",
        "\"bricks\": 16",
        "\"brick_extents\": [32, 32]",
        "\"fine_cells\":",
        "\"coarse_cells\":",
        "\"energy_drift_relative\":",
    ] {
        assert!(
            body.contains(expected),
            "the tiled GPU JSON report is missing {expected}:\n{body}"
        );
    }
}

/// The tiled thermal report keeps physical mass at zero (the solve transports
/// no mass) and reports the changing unweighted temperature integral under
/// its own name. The integral moves because heat crosses the steel/water
/// capacity interface; the capacity-weighted energy stays conserved.
#[test]
fn tiled_conduction_separates_mass_drift_from_the_temperature_integral() {
    let output = run_conduction(&["--tiles", "4", "4"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the tiled conduction run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("mass drift: 0.0 (relative 0.0)"),
        "{report}"
    );
    assert!(
        report.contains("energy drift: 0.0 (relative 0.0)"),
        "{report}"
    );
    assert!(report.contains("skipped brick-steps: 30"), "{report}");

    let integral = number_after(&report, "temperature integral drift:");
    assert!(
        (integral - -0.0011770705896196887).abs() < 1e-15,
        "temperature integral drift {integral:e} moved:\n{report}"
    );
    assert!(
        report.contains("thermal transport moves no mass"),
        "the report states why mass drift is zero:\n{report}"
    );

    let json = run_conduction(&["--tiles", "4", "4", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the tiled JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert_eq!(json_number(&body, "mass_drift"), 0.0);
    assert_eq!(json_number(&body, "mass_drift_relative"), 0.0);
    assert!(
        (json_number(&body, "temperature_integral_drift") - -0.0011770705896196887).abs() < 1e-15,
        "JSON temperature integral drift moved:\n{body}"
    );
    assert!(
        json_number(&body, "temperature_integral_drift_relative") > 0.0,
        "the JSON report carries the relative integral drift:\n{body}"
    );
}

/// The adaptive conduction run reports the splits, merges, cell layout and
/// every ledger entry the AMR driver measured.
#[test]
fn amr_conduction_run_reports_splits_merges_and_conservation() {
    let output = run_conduction(&["--amr"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the adaptive conduction run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("backend: cpu (amr)"),
        "the adaptive path names itself:\n{report}"
    );
    assert_eq!(number_after(&report, "steps:"), 3.0);
    assert!((number_after(&report, "simulated seconds:") - 5.0).abs() < 1e-9);
    assert_eq!(number_after(&report, "amr splits:"), 4.0);
    assert_eq!(number_after(&report, "amr merges:"), 0.0);
    assert!(
        report.contains("amr bricks: 268 (16 x 16 base bricks, up to level 1)"),
        "the report names the adaptive layout:\n{report}"
    );
    assert!(
        report.contains("amr cells per level: [16128, 1024]"),
        "the report carries the cells per level:\n{report}"
    );
    assert!(
        report.contains("amr register residual: 0.0 (relative 0.0)"),
        "the closing flush left no register mass:\n{report}"
    );
    assert_eq!(number_after(&report, "amr register traffic:"), 0.0);
    assert!(
        number_after(&report, "temperature integral drift:") < 0.0,
        "heat flowing into higher-capacity water reduces the temperature integral:\n{report}"
    );
    assert!(
        relative_after(&report, "energy drift:") < 1e-12,
        "the capacity-weighted energy drift must stay below 1e-12:\n{report}"
    );
    assert!(
        report.contains("does not estimate speedup")
            && report.contains("local heat capacities and conductivities"),
        "the report must not imply a speedup:\n{report}"
    );
}

/// `--amr-max-level` lets the driver split finer than the default level.
#[test]
fn amr_max_level_controls_how_far_bricks_split() {
    let output = run_conduction(&["--amr", "--amr-max-level", "2"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the deeper adaptive run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert_eq!(number_after(&report, "amr splits:"), 16.0);
    assert_eq!(number_after(&report, "amr merges:"), 0.0);
    assert!(
        report.contains("amr cells per level: [16128, 256, 3072]"),
        "the deeper run reports three levels:\n{report}"
    );
    assert!(
        relative_after(&report, "energy drift:") < 1e-12,
        "the deeper run conserves energy:\n{report}"
    );

    let json = run_conduction(&["--amr", "--amr-max-level", "2", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the adaptive JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"cpu (amr)\"",
        "\"splits\": 16",
        "\"merges\": 0",
        "\"cells_per_level\": [16128, 256, 3072]",
        "\"register_residual\": 0.0",
        "\"max_level\": 2",
    ] {
        assert!(
            body.contains(expected),
            "the adaptive JSON report is missing {expected}:\n{body}"
        );
    }
}

/// The 2D adaptive conduction path steps its bricks on the device when the GPU
/// backend is requested; the split/merge layout and conservation numbers agree
/// with the CPU adaptive run.
#[test]
fn amr_gpu_conduction_matches_the_cpu_and_reports_the_device() {
    if !has_adapter() {
        eprintln!("skipping amr_gpu_conduction_matches_the_cpu_and_reports_the_device: no adapter");
        return;
    }
    let file = example_conduction();
    let run = |backend: &str, extra: &[&str]| {
        let mut arguments = vec![
            "run",
            file.to_str().expect("utf-8 path"),
            "--backend",
            backend,
        ];
        arguments.extend_from_slice(extra);
        physis(&arguments)
    };
    let cpu = run("cpu", &["--amr"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU adaptive 2D run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let gpu = run("gpu", &["--amr"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the GPU adaptive 2D run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let cpu_report = stdout(&cpu);
    let gpu_report = stdout(&gpu);
    let notes = stderr(&gpu);
    assert!(
        notes.contains("the 2D adaptive bricks step on the device"),
        "the adaptive GPU run must name the device stepping:\n{notes}"
    );
    assert!(
        gpu_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (") && line.ends_with("(amr)")),
        "the adaptive GPU run must report the device backend:\n{gpu_report}"
    );
    for key in [
        "amr bricks:",
        "amr splits:",
        "amr merges:",
        "amr cells per level:",
    ] {
        let cpu_line = cpu_report
            .lines()
            .find(|line| line.starts_with(key))
            .unwrap_or_else(|| panic!("CPU report has no `{key}`:\n{cpu_report}"));
        let gpu_line = gpu_report
            .lines()
            .find(|line| line.starts_with(key))
            .unwrap_or_else(|| panic!("GPU report has no `{key}`:\n{gpu_report}"));
        assert_eq!(cpu_line, gpu_line, "`{key}` must match between CPU and GPU");
    }
    for key in ["temperature integral drift:", "energy drift:"] {
        let cpu_relative = relative_after(&cpu_report, key);
        let gpu_relative = relative_after(&gpu_report, key);
        assert!(
            (if key == "energy drift:" {
                gpu_relative.abs() < 1e-12
            } else {
                number_after(&gpu_report, key) < 0.0
            }),
            "the adaptive GPU run must match heat transfer on `{key}`:\n{gpu_report}"
        );
        assert!(
            (gpu_relative - cpu_relative).abs() < 1e-12,
            "`{key}` disagrees by {:e} (GPU {gpu_relative:e}, CPU {cpu_relative:e})",
            (gpu_relative - cpu_relative).abs()
        );
    }

    let json = run("gpu", &["--amr", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the adaptive GPU JSON 2D run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"gpu (",
        "(amr)",
        "\"bricks\": 268",
        "\"splits\": 4",
        "\"merges\": 0",
        "\"cells_per_level\": [16128, 1024]",
        "\"register_residual\": 0.0",
    ] {
        assert!(
            body.contains(expected),
            "the adaptive GPU JSON 2D report is missing {expected}:\n{body}"
        );
    }
}

/// `--amr` only carries the 2D conduction path; the coupled, 3D and reaction
/// lowerings are rejected with exit code 2 and the path they lower to.
#[test]
fn amr_rejects_unsupported_paths_with_exit_two() {
    let coupled = run_example(&["--amr", "--steps", "1"]);
    assert_eq!(
        coupled.status.code(),
        Some(2),
        "a coupled thermal–flow run must be rejected:\nstderr:\n{}",
        stderr(&coupled)
    );
    let message = stderr(&coupled);
    assert!(
        message.contains("--amr only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("2D coupled thermal–flow run"), "{message}");

    let three_d = run_example_3d(&["--amr", "--grid", "32", "--steps", "1"]);
    assert_eq!(
        three_d.status.code(),
        Some(2),
        "a 3D run must be rejected:\nstderr:\n{}",
        stderr(&three_d)
    );
    let message = stderr(&three_d);
    assert!(
        message.contains("--amr only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("3D coupled thermal–flow run"), "{message}");

    let reaction = run_tissue(&["--amr", "--steps", "1"]);
    assert_eq!(
        reaction.status.code(),
        Some(2),
        "a reaction–diffusion run must be rejected:\nstderr:\n{}",
        stderr(&reaction)
    );
    let message = stderr(&reaction);
    assert!(
        message.contains("--amr only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("reaction–diffusion run"), "{message}");
}

/// A 3D conduction-only thermal run that the dense, tiled and adaptive paths
/// all share.
const THERMAL_3D_SOURCE: &str = r"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 5mm..5cm]

material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}

material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 293.15<K>

body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 20<cm>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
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

solve ThermalDrop for 60<s> {
    timestep : local_cfl(max_courant: 0.5)
}
";

#[test]
fn tiled_3d_conduction_matches_the_dense_drift_and_reports_the_decomposition() {
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let dense = fixture.run_with(&["--backend", "cpu", "--grid", "16"]);
    assert_eq!(
        dense.status.code(),
        Some(0),
        "the dense 3D thermal run must succeed:\nstderr:\n{}",
        stderr(&dense)
    );
    let tiled = fixture.run_with(&["--grid", "16", "--tiles", "2", "2", "2"]);
    assert_eq!(
        tiled.status.code(),
        Some(0),
        "the tiled 3D thermal run must succeed:\nstderr:\n{}",
        stderr(&tiled)
    );

    let dense_report = stdout(&dense);
    let tiled_report = stdout(&tiled);
    let dense_drift = relative_after(&dense_report, "energy drift:");
    let tiled_drift = relative_after(&tiled_report, "energy drift:");
    assert!(
        (tiled_drift - dense_drift).abs() < 1e-9,
        "tiled relative energy drift {tiled_drift:e} must match dense {dense_drift:e}\n\
         dense:\n{dense_report}\ntiled:\n{tiled_report}"
    );
    assert_eq!(
        number_after(&dense_report, "steps:"),
        number_after(&tiled_report, "steps:"),
        "both paths must take the same number of steps"
    );
    assert!(
        tiled_report.contains("grid: 16 x 16 x 16 cells"),
        "the report names the 3D grid:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("bricks: 8 (2 x 2 x 2 of 8 x 8 x 8 cells, level 0)"),
        "the report names the brick decomposition:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("level distribution:"),
        "the report carries the level distribution:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("skipped brick-steps:"),
        "the report counts skipped brick-steps:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("not a speedup"),
        "the report must not imply a speedup:\n{tiled_report}"
    );
    assert!(
        tiled_report.contains("backend: cpu (tiled)"),
        "the tiled path names itself:\n{tiled_report}"
    );
}

#[test]
fn tiled_3d_json_carries_the_same_tiling_fields() {
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let output = fixture.run_with(&[
        "--grid", "16", "--tiles", "2", "2", "2", "--steps", "2", "--json",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D tiled JSON run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    for expected in [
        "\"backend\": \"cpu (tiled)\"",
        "\"nz\": 16",
        "\"bricks\": 8",
        "\"bricks_xyz\": [2, 2, 2]",
        "\"level_distribution\"",
        "\"skipped_brick_steps\"",
        "\"energy_drift\"",
        "\"note\": \"a brick decomposition for adaptivity, not a speedup",
    ] {
        assert!(
            report.contains(expected),
            "the 3D tiled JSON report is missing {expected}:\n{report}"
        );
    }
}

/// The 3D tiled conduction path steps its bricks on the device when the GPU
/// backend is requested, and its final field agrees with the dense CPU
/// reference.
#[test]
fn tiled_3d_gpu_conduction_matches_the_dense_cpu_and_reports_the_device() {
    if !has_adapter() {
        eprintln!(
            "skipping tiled_3d_gpu_conduction_matches_the_dense_cpu_and_reports_the_device: \
             no adapter"
        );
        return;
    }
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let dense = fixture.run_with(&["--backend", "cpu", "--grid", "16"]);
    assert_eq!(
        dense.status.code(),
        Some(0),
        "the dense 3D conduction run must succeed:\nstderr:\n{}",
        stderr(&dense)
    );
    let dense_report = stdout(&dense);

    let gpu = fixture.run_with(&["--grid", "16", "--tiles", "2", "2", "2", "--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the 3D tiled GPU conduction run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let gpu_report = stdout(&gpu);
    let notes = stderr(&gpu);
    assert!(
        notes.contains("the 3D tiled conduction schedule steps on the device"),
        "the 3D tiled GPU run must name the device schedule:\n{notes}"
    );
    assert!(
        gpu_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (") && line.ends_with("(tiled)")),
        "the 3D tiled GPU run must report the device backend:\n{gpu_report}"
    );
    assert!(
        gpu_report.contains("bricks: 8 (2 x 2 x 2 of 8 x 8 x 8 cells)"),
        "the 3D tiled GPU report names the brick decomposition:\n{gpu_report}"
    );
    assert!(
        gpu_report.contains("dispatches per step: 5"),
        "the 3D tiled GPU report names the dispatch count:\n{gpu_report}"
    );
    assert_eq!(
        number_after(&gpu_report, "steps:"),
        number_after(&dense_report, "steps:"),
        "the 3D tiled GPU run matches the dense step count:\n{gpu_report}"
    );
    for key in ["sphere mean temperature:", "water mean temperature:"] {
        let dense_value = value_after(&dense_report, key);
        let gpu_value = value_after(&gpu_report, key);
        let relative = (gpu_value - dense_value).abs() / dense_value.abs().max(1.0e-6);
        assert!(
            relative < 1e-6,
            "`{key}` disagrees by {relative:e} (GPU {gpu_value}, dense CPU {dense_value})"
        );
    }
    let dense_drift = relative_after(&dense_report, "energy drift:");
    let gpu_drift = relative_after(&gpu_report, "energy drift:");
    assert!(
        gpu_drift < 1e-12 && (gpu_drift - dense_drift).abs() < 1e-12,
        "3D tiled GPU relative energy drift {gpu_drift:e} must match dense {dense_drift:e}\n\
         dense:\n{dense_report}\ntiled GPU:\n{gpu_report}"
    );

    let json = fixture.run_with(&[
        "--grid",
        "16",
        "--tiles",
        "2",
        "2",
        "2",
        "--backend",
        "gpu",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the 3D tiled GPU JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"gpu (",
        "\"bricks\": 8",
        "\"bricks_xyz\": [2, 2, 2]",
        "\"brick_extents\": [8, 8, 8]",
        "\"dispatches_per_step\": 5",
        "\"energy_drift_relative\":",
    ] {
        assert!(
            body.contains(expected),
            "the 3D tiled GPU JSON report is missing {expected}:\n{body}"
        );
    }
}

#[test]
fn amr_3d_conduction_run_reports_splits_merges_and_conservation() {
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let output = fixture.run_with(&["--grid", "16", "--amr"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the adaptive 3D conduction run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("backend: cpu (amr)"),
        "the adaptive path names itself:\n{report}"
    );
    assert!(
        report.contains("grid: 16 x 16 x 16 cells"),
        "the report names the 3D grid:\n{report}"
    );
    assert_eq!(number_after(&report, "steps:"), 3.0);
    assert!((number_after(&report, "simulated seconds:") - 60.0).abs() < 1e-9);
    assert!(
        report.contains("amr bricks: 64 (2 x 2 x 2 base bricks, up to level 1)"),
        "the report names the adaptive layout:\n{report}"
    );
    assert_eq!(number_after(&report, "amr splits:"), 8.0);
    assert_eq!(number_after(&report, "amr merges:"), 0.0);
    assert!(
        report.contains("amr cells per level: [0, 32768]"),
        "the report carries the cells per level:\n{report}"
    );
    assert!(
        report.contains("amr register residual: 0.0 (relative 0.0)"),
        "the closing flush left no register mass:\n{report}"
    );
    assert_eq!(number_after(&report, "amr register traffic:"), 0.0);
    assert!(
        number_after(&report, "temperature integral drift:") < 0.0,
        "heat flowing into higher-capacity water reduces the temperature integral:\n{report}"
    );
    assert!(
        relative_after(&report, "energy drift:") < 1e-12,
        "the capacity-weighted energy drift must stay below 1e-12:\n{report}"
    );
    assert!(
        report.contains("does not estimate speedup")
            && report.contains("local heat capacities and conductivities"),
        "the report must not imply a speedup:\n{report}"
    );
}

#[test]
fn amr_3d_max_level_controls_how_far_bricks_split() {
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let output = fixture.run_with(&["--grid", "16", "--amr", "--amr-max-level", "2"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the deeper adaptive 3D run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert_eq!(number_after(&report, "amr splits:"), 16.0);
    assert_eq!(number_after(&report, "amr merges:"), 0.0);
    assert!(
        report.contains("amr cells per level: [0, 28672, 32768]"),
        "the deeper run reports three levels:\n{report}"
    );
    assert!(
        relative_after(&report, "energy drift:") < 1e-12,
        "the deeper run conserves energy:\n{report}"
    );

    let json = fixture.run_with(&["--grid", "16", "--amr", "--amr-max-level", "2", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the adaptive 3D JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"cpu (amr)\"",
        "\"nz\": 16",
        "\"splits\": 16",
        "\"merges\": 0",
        "\"cells_per_level\": [0, 28672, 32768]",
        "\"register_residual\": 0.0",
        "\"max_level\": 2",
    ] {
        assert!(
            body.contains(expected),
            "the adaptive 3D JSON report is missing {expected}:\n{body}"
        );
    }
}

/// The 3D adaptive conduction path steps its bricks on the device when the GPU
/// backend is requested; the split/merge layout and conservation numbers agree
/// with the CPU adaptive run.
#[test]
fn amr_3d_gpu_conduction_matches_the_cpu_and_reports_the_device() {
    if !has_adapter() {
        eprintln!(
            "skipping amr_3d_gpu_conduction_matches_the_cpu_and_reports_the_device: no adapter"
        );
        return;
    }
    let cpu = run_example_3d(&["--amr", "--steps", "1", "--backend", "cpu"]);
    assert_eq!(
        cpu.status.code(),
        Some(0),
        "the CPU adaptive 3D run must succeed:\nstderr:\n{}",
        stderr(&cpu)
    );
    let gpu = run_example_3d(&["--amr", "--steps", "1", "--backend", "gpu"]);
    assert_eq!(
        gpu.status.code(),
        Some(0),
        "the GPU adaptive 3D run must succeed:\nstderr:\n{}",
        stderr(&gpu)
    );
    let cpu_report = stdout(&cpu);
    let gpu_report = stdout(&gpu);
    let notes = stderr(&gpu);
    assert!(
        notes.contains("the 3D adaptive bricks step on the device"),
        "the adaptive GPU run must name the device stepping:\n{notes}"
    );
    assert!(
        gpu_report
            .lines()
            .any(|line| line.starts_with("backend: gpu (") && line.ends_with("(amr)")),
        "the adaptive GPU run must report the device backend:\n{gpu_report}"
    );
    for key in [
        "amr bricks:",
        "amr splits:",
        "amr merges:",
        "amr cells per level:",
    ] {
        let cpu_line = cpu_report
            .lines()
            .find(|line| line.starts_with(key))
            .unwrap_or_else(|| panic!("CPU report has no `{key}`:\n{cpu_report}"));
        let gpu_line = gpu_report
            .lines()
            .find(|line| line.starts_with(key))
            .unwrap_or_else(|| panic!("GPU report has no `{key}`:\n{gpu_report}"));
        assert_eq!(cpu_line, gpu_line, "`{key}` must match between CPU and GPU");
    }
    for key in ["temperature integral drift:", "energy drift:"] {
        let cpu_relative = relative_after(&cpu_report, key);
        let gpu_relative = relative_after(&gpu_report, key);
        assert!(
            (if key == "energy drift:" {
                gpu_relative.abs() < 1e-12
            } else {
                number_after(&gpu_report, key) < 0.0
            }),
            "the adaptive GPU run must match heat transfer on `{key}`:\n{gpu_report}"
        );
        assert!(
            (gpu_relative - cpu_relative).abs() < 1e-12,
            "`{key}` disagrees by {:e} (GPU {gpu_relative:e}, CPU {cpu_relative:e})",
            (gpu_relative - cpu_relative).abs()
        );
    }

    let json = run_example_3d(&["--amr", "--steps", "1", "--backend", "gpu", "--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the adaptive GPU JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    for expected in [
        "\"backend\": \"gpu (",
        "(amr)",
        "\"bricks\": 1056",
        "\"splits\": 8",
        "\"merges\": 0",
        "\"cells_per_level\": [507904, 32768]",
        "\"register_residual\": 0.0",
    ] {
        assert!(
            body.contains(expected),
            "the adaptive GPU JSON report is missing {expected}:\n{body}"
        );
    }
}

#[test]
fn tiled_and_amr_3d_reject_wrong_arity_and_coupled_3d() {
    let fixture = TempPhys::new(THERMAL_3D_SOURCE);
    let two_bricks = fixture.run_with(&["--grid", "16", "--tiles", "2", "2"]);
    assert_eq!(
        two_bricks.status.code(),
        Some(2),
        "two brick counts on a 3D run must be rejected:\nstderr:\n{}",
        stderr(&two_bricks)
    );
    assert!(
        stderr(&two_bricks).contains("--tiles takes three brick counts"),
        "{}",
        stderr(&two_bricks)
    );

    let coupled = run_example_3d(&["--grid", "32", "--tiles", "2", "2", "2", "--steps", "1"]);
    assert_eq!(
        coupled.status.code(),
        Some(2),
        "a 3D coupled run must be rejected by --tiles:\nstderr:\n{}",
        stderr(&coupled)
    );
    let message = stderr(&coupled);
    assert!(
        message.contains("--tiles only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("3D coupled thermal–flow run"), "{message}");

    let coupled = run_example_3d(&["--grid", "32", "--amr", "--steps", "1"]);
    assert_eq!(
        coupled.status.code(),
        Some(2),
        "a 3D coupled run must be rejected by --amr:\nstderr:\n{}",
        stderr(&coupled)
    );
    let message = stderr(&coupled);
    assert!(
        message.contains("--amr only supports the 2D and 3D conduction thermal paths"),
        "{message}"
    );
    assert!(message.contains("3D coupled thermal–flow run"), "{message}");
}

fn example_soft_block() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/soft_block_2d.phys")
}

#[test]
fn soft_block_free_falls_within_the_analytic_parabola() {
    let file = example_soft_block();
    let output = physis(&["run", file.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the soft-block run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let initial = value_after(&report, "initial centre of mass height:");
    let height = value_after(&report, "centre of mass height:");
    let time = number_after(&report, "simulated seconds:");
    let gravity = 9.81;
    let analytic = -0.5 * gravity * time * time;
    let numeric = height - initial;
    let relative = (numeric - analytic).abs() / analytic.abs();
    assert!(
        relative < 1e-6,
        "centre of mass {numeric:e} m disagrees with free fall {analytic:e} m \
         (relative {relative:e})\n{report}"
    );
    assert!(
        report.contains("body: Block (material Steel)"),
        "the report names the body and material:\n{report}"
    );
    for key in [
        "centre of mass velocity:",
        "max |v|:",
        "total mechanical energy:",
        "mass:",
        "mass drift:",
        "not coupled: fluid flow",
    ] {
        assert!(
            report.contains(key),
            "the MPM report is missing `{key}`:\n{report}"
        );
    }
}

#[test]
fn soft_block_mass_is_conserved_to_machine_precision() {
    let file = example_soft_block();
    let output = physis(&["run", file.to_str().expect("utf-8 path"), "--steps", "25"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the soft-block run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let drift = relative_after(&report, "mass drift:");
    assert!(
        drift < 1e-12,
        "relative mass drift {drift:e} must stay at machine precision\n{report}"
    );
    let transfer_gap = value_after(&report, "mass transfer gap:");
    assert_eq!(
        transfer_gap, 0.0,
        "particle and node mass totals must match exactly\n{report}"
    );
}

fn example_soft_bar_yield() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/soft_bar_yield_3d.phys")
}

fn example_soft_block_fluid() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/soft_block_fluid_3d.phys")
}

#[test]
fn coupled_soft_block_settles_at_schiller_naumann_terminal_velocity() {
    let file = example_soft_block_fluid();
    let output = physis(&[
        "run",
        file.to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the coupled MPM run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let measured = value_after(&report, "terminal velocity:");
    let corrected = value_after(&report, "Schiller-Naumann terminal velocity:");
    let relative = (measured - corrected).abs() / corrected;
    assert!(
        relative < 0.02,
        "terminal velocity {measured:e} m/s disagrees with Schiller-Naumann {corrected:e} m/s \
         by {:.3}%\n{report}",
        100.0 * relative
    );
    let residual = value_after(&report, "momentum residual:");
    assert!(
        residual < 1e-10,
        "momentum residual {residual:e} must close the pair ledger\n{report}"
    );
    let drift = relative_after(&report, "mass drift:");
    assert!(
        drift < 1e-12,
        "relative mass drift {drift:e} must stay at machine precision\n{report}"
    );
    for key in [
        "fluid coupling: Water",
        "Stokes terminal velocity:",
        "Reynolds number:",
        "mass transfer gap:",
    ] {
        assert!(
            report.contains(key),
            "the coupled MPM report is missing `{key}`:\n{report}"
        );
    }

    let json = physis(&[
        "run",
        file.to_str().expect("utf-8 path"),
        "--backend",
        "cpu",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the coupled MPM JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let json = stdout(&json);
    assert!(
        json.contains("\"coupling\":") && json.contains("\"terminal_velocity\":"),
        "the JSON report must carry the coupling figures:\n{json}"
    );
}

/// The settling block with a J2 plasticity declaration: the body is coupled to
/// the fluid and yields through the same exchange.
const MPM_COUPLED_PLASTIC_BLOCK: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1.2), adaptive: 5cm..5cm]

material Water {
    rho: 1000.0<kg/m³>,
    mu: 0.5<Pa*s>
}

material Rubber {
    rho: 2000.0<kg/m³>, E: 1.0e5<Pa>, nu: 0.3
}

body Block : SoftBody<Rubber> {
    shape: Box3D(size: (1.612e-3, 1.612e-3, 1.612e-3)<m>),
    pos: (0.5, 0.5, 0.6)<m>,
    gravity: (0, -9.81, 0)<m/s^2>,
    yield_stress: 500<Pa>,
    fluid: Water
}

solve Settle for 0.1<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#;

/// The same block with a scalar damage declaration instead of plasticity.
const MPM_COUPLED_DAMAGE_BLOCK: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1.2), adaptive: 5cm..5cm]

material Water {
    rho: 1000.0<kg/m³>,
    mu: 0.5<Pa*s>
}

material Rubber {
    rho: 2000.0<kg/m³>, E: 1.0e5<Pa>, nu: 0.3
}

body Block : SoftBody<Rubber> {
    shape: Box3D(size: (1.612e-3, 1.612e-3, 1.612e-3)<m>),
    pos: (0.5, 0.5, 0.6)<m>,
    gravity: (0, -9.81, 0)<m/s^2>,
    fracture_strength: 200<Pa>,
    fracture_energy: 1.6<J/m^2>,
    fluid: Water
}

solve Settle for 0.1<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#;

#[test]
fn mpm_coupled_plastic_block_settles_in_water() {
    let fixture = TempPhys::new(MPM_COUPLED_PLASTIC_BLOCK);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "the coupled plastic block run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let measured = value_after(&report, "terminal velocity:");
    let corrected = value_after(&report, "Schiller-Naumann terminal velocity:");
    let relative = (measured - corrected).abs() / corrected;
    assert!(
        relative < 0.02,
        "terminal velocity {measured:e} m/s disagrees with Schiller-Naumann {corrected:e} m/s \
         by {:.3}%\n{report}",
        100.0 * relative
    );
    let residual = value_after(&report, "momentum residual:");
    assert!(
        residual < 1e-10,
        "momentum residual {residual:e} must close the pair ledger\n{report}"
    );
    let drift = relative_after(&report, "mass drift:");
    assert!(
        drift < 1e-12,
        "relative mass drift {drift:e} must stay at machine precision\n{report}"
    );
    for key in [
        "plasticity: J2 yield stress 500.0 Pa, hardening 0.0 Pa",
        "peak mean von Mises stress:",
        "max plastic strain:",
        "fluid coupling: Water",
    ] {
        assert!(
            report.contains(key),
            "the coupled plastic report is missing `{key}`:\n{report}"
        );
    }
    let notes = stderr(&output);
    assert!(
        notes.contains("plasticity: J2 yield with sigma_y"),
        "the lowering notes name the plastic model:\n{notes}"
    );
    assert!(
        notes.contains("coupled: body `Block`"),
        "the lowering notes name the fluid coupling:\n{notes}"
    );
}

#[test]
fn mpm_coupled_damage_block_settles_in_water() {
    let fixture = TempPhys::new(MPM_COUPLED_DAMAGE_BLOCK);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "the coupled damaging block run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let measured = value_after(&report, "terminal velocity:");
    let corrected = value_after(&report, "Schiller-Naumann terminal velocity:");
    let relative = (measured - corrected).abs() / corrected;
    assert!(
        relative < 0.02,
        "terminal velocity {measured:e} m/s disagrees with Schiller-Naumann {corrected:e} m/s \
         by {:.3}%\n{report}",
        100.0 * relative
    );
    let residual = value_after(&report, "momentum residual:");
    assert!(
        residual < 1e-10,
        "momentum residual {residual:e} must close the pair ledger\n{report}"
    );
    let drift = relative_after(&report, "mass drift:");
    assert!(
        drift < 1e-12,
        "relative mass drift {drift:e} must stay at machine precision\n{report}"
    );
    for key in [
        "damage: scalar tensile strength 200.0 Pa, fracture energy 1.6 J/m^2",
        "mean damage:",
        "dissipated energy:",
        "fluid coupling: Water",
    ] {
        assert!(
            report.contains(key),
            "the coupled damage report is missing `{key}`:\n{report}"
        );
    }
    assert!(
        !report.contains("not coupled"),
        "a coupled damaging run must not report itself as uncoupled:\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("damage: scalar tensile damage with f_t = 2e2 Pa"),
        "the lowering notes name the damage model:\n{notes}"
    );
    assert!(
        notes.contains("coupled: body `Block`"),
        "the lowering notes name the fluid coupling:\n{notes}"
    );
}

#[test]
fn mpm_plastic_damage_body_lowers_and_runs() {
    let fixture = TempPhys::new(
        r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Tissue { rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }
body Bar : SoftBody<Tissue> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    spacing: 0.02<m>,
    yield_stress: 1000<Pa>,
    hardening: 50<Pa>,
    fracture_strength: 200<Pa>,
    fracture_energy: 1.6<J/m^2>,
    fracture_band: 0.05<m>,
    grip_velocity: 0.05<m/s>
}
solve Tension for 0.28<s> { timestep : local_cfl(max_courant: 0.1) }
"#,
    );
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "a body declaring both plastic and damage properties must lower and run:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    for key in [
        "plastic-damage: J2 yield stress 1000.0 Pa, hardening 50.0 Pa, scalar tensile strength 200.0 Pa",
        "mean plastic strain:",
        "max plastic strain:",
        "mean damage:",
        "plastic dissipation:",
        "damage dissipation:",
        "dissipated energy:",
    ] {
        assert!(
            report.contains(key),
            "the combined plastic-damage report is missing `{key}`:\n{report}"
        );
    }
    assert!(
        value_after(&report, "max plastic strain:") > 0.0,
        "the combined bar must yield:\n{report}"
    );
    assert!(
        value_after(&report, "mean damage:") > 0.0,
        "the combined bar must damage:\n{report}"
    );
    let dissipated = value_after(&report, "dissipated energy:");
    let plastic = value_after(&report, "plastic dissipation:");
    let damage = value_after(&report, "damage dissipation:");
    assert!(
        (dissipated - plastic - damage).abs() <= 1e-12 * dissipated.max(1.0),
        "combined dissipation {dissipated:e} must be the sum of {plastic:e} + {damage:e}\n{report}"
    );
    let notes = stderr(&output);
    assert!(
        notes.contains("plastic-damage: J2 yield with sigma_y"),
        "the lowering notes name the combined model:\n{notes}"
    );

    let json = fixture.run_with(&["--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the combined JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(body.contains("\"plastic_damage\": {"), "{body}");
    assert!(body.contains("\"plastic_dissipation\":"), "{body}");
    assert!(body.contains("\"damage_dissipation\":"), "{body}");
}

/// The same block with both a J2 yield stress and scalar damage.
const MPM_COUPLED_PLASTIC_DAMAGE_BLOCK: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1.2), adaptive: 5cm..5cm]

material Water {
    rho: 1000.0<kg/m³>,
    mu: 0.5<Pa*s>
}

material Rubber {
    rho: 2000.0<kg/m³>, E: 1.0e5<Pa>, nu: 0.3
}

body Block : SoftBody<Rubber> {
    shape: Box3D(size: (1.612e-3, 1.612e-3, 1.612e-3)<m>),
    pos: (0.5, 0.5, 0.6)<m>,
    gravity: (0, -9.81, 0)<m/s^2>,
    yield_stress: 500<Pa>,
    fracture_strength: 200<Pa>,
    fracture_energy: 1.6<J/m^2>,
    fluid: Water
}

solve Settle for 0.1<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#;

#[test]
fn mpm_coupled_plastic_damage_block_settles_in_water() {
    let fixture = TempPhys::new(MPM_COUPLED_PLASTIC_DAMAGE_BLOCK);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "the coupled plastic-damage block run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let measured = value_after(&report, "terminal velocity:");
    let corrected = value_after(&report, "Schiller-Naumann terminal velocity:");
    let relative = (measured - corrected).abs() / corrected;
    assert!(
        relative < 0.02,
        "terminal velocity {measured:e} m/s disagrees with Schiller-Naumann {corrected:e} m/s \
         by {:.3}%\n{report}",
        100.0 * relative
    );
    let residual = value_after(&report, "momentum residual:");
    assert!(
        residual < 1e-10,
        "momentum residual {residual:e} must close the pair ledger\n{report}"
    );
    for key in [
        "plastic-damage: J2 yield stress 500.0 Pa, hardening 0.0 Pa, scalar tensile strength 200.0 Pa",
        "dissipated energy:",
        "fluid coupling: Water",
    ] {
        assert!(
            report.contains(key),
            "the coupled plastic-damage report is missing `{key}`:\n{report}"
        );
    }
    let notes = stderr(&output);
    assert!(
        notes.contains("plastic-damage: J2 yield with sigma_y"),
        "the lowering notes name the combined model:\n{notes}"
    );
    assert!(
        notes.contains("coupled: body `Block`"),
        "the lowering notes name the fluid coupling:\n{notes}"
    );
}

/// A 3D bar pulled along `z` with a scalar damage declaration. The section is
/// `0.06 × 0.06 m`, so the fracture budget is `G_c × A = 5.76e-3 J`.
const MPM_DAMAGE_BAR: &str = r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]

material Tissue {
    rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3
}

body Bar : SoftBody<Tissue> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    spacing: 0.02<m>,
    fracture_strength: 200<Pa>,
    fracture_energy: 1.6<J/m^2>,
    fracture_band: 0.05<m>,
    grip_velocity: 0.05<m/s>
}

solve Tension for 0.28<s> {
    timestep : local_cfl(max_courant: 0.1)
}
"#;

#[test]
fn soft_bar_yields_near_its_declared_yield_stress() {
    let file = example_soft_bar_yield();
    let output = physis(&["run", file.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the yielding soft-bar run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("plasticity: J2 yield stress 1000.0 Pa, hardening 50.0 Pa"),
        "the report names the declared yield stress and hardening:\n{report}"
    );
    let peak = value_after(&report, "peak mean von Mises stress:");
    let declared = 1000.0;
    let relative = (peak - declared).abs() / declared;
    assert!(
        relative < 0.02,
        "peak mean von Mises stress {peak} Pa is {:.2}% from sigma_y = {declared} Pa\n{report}",
        100.0 * relative
    );
    assert!(
        value_after(&report, "max plastic strain:") > 0.005,
        "the bar must accumulate plastic strain:\n{report}"
    );
    assert!(
        value_after(&report, "plastic dissipation:") > 0.0,
        "the bar must dissipate plastic work:\n{report}"
    );
    assert!(
        stderr(&output).contains("plasticity: J2 yield with sigma_y"),
        "the lowering notes name the plastic model:\n{}",
        stderr(&output)
    );
}

#[test]
fn soft_bar_with_damage_dissipates_near_the_fracture_budget() {
    let fixture = TempPhys::new(MPM_DAMAGE_BAR);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "the damaging soft-bar run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    let budget = 1.6 * 0.06 * 0.06;
    let dissipated = value_after(&report, "dissipated energy:");
    let relative = (dissipated - budget).abs() / budget;
    assert!(
        relative < 0.1,
        "dissipated energy {dissipated:e} J differs from G_c*A = {budget:e} J by {:.2}%\n{report}",
        100.0 * relative
    );
    let mean_damage = value_after(&report, "mean damage:");
    assert!(
        (0.25..=1.0).contains(&mean_damage),
        "mean damage {mean_damage} must be reported in [0.25, 1]\n{report}"
    );
    let peak = value_after(&report, "peak mean axial stress:");
    assert!(
        (peak - 200.0).abs() / 200.0 < 0.05,
        "peak mean axial stress {peak} Pa must reach f_t = 200 Pa\n{report}"
    );
    assert!(
        report.contains(
            "damage: scalar tensile strength 200.0 Pa, fracture energy 1.6 J/m^2, band width 0.05 m"
        ),
        "the report names the damage model:\n{report}"
    );
    assert!(
        report.contains("not coupled: fluid flow; scalar damage integrated"),
        "the report states that damage is integrated:\n{report}"
    );
    assert!(
        !report.contains("damage is off"),
        "the damaging run must not say damage is off:\n{report}"
    );

    let json = fixture.run_with(&["--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the damaging JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(body.contains("\"damage\": {"), "{body}");
    assert!(body.contains("\"mean_damage\":"), "{body}");
    assert!(body.contains("\"dissipated\":"), "{body}");
}

#[test]
fn mpm_plasticity_and_damage_declarations_validate_their_companions() {
    let missing_energy = TempPhys::new(
        r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Tissue { rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }
body Bar : SoftBody<Tissue> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    fracture_strength: 200<Pa>
}
solve Tension for 0.01<s> { timestep : local_cfl(max_courant: 0.1) }
"#,
    );
    let output = missing_energy.run();
    assert_eq!(
        output.status.code(),
        Some(2),
        "fracture strength without an energy must fail lowering:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output)
            .contains("`fracture_strength` and `fracture_energy` must be declared together"),
        "{}",
        stderr(&output)
    );

    let loading_only = TempPhys::new(
        r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Tissue { rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }
body Bar : SoftBody<Tissue> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    grip_velocity: 0.05<m/s>
}
solve Tension for 0.01<s> { timestep : local_cfl(max_courant: 0.1) }
"#,
    );
    let output = loading_only.run();
    assert_eq!(
        output.status.code(),
        Some(2),
        "grips without a plastic or damaging model must fail lowering:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("`grip_velocity` needs a plasticity"),
        "{}",
        stderr(&output)
    );
}

/// An elastic block that declares `max_stretch`. Falling under gravity is a
/// rigid translation, so the bound is reported with zero splits here; the
/// splitting path itself is exercised by the in-crate stretched-bar fixture.
const MPM_RESAMPLED_BLOCK: &str = r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]

material Rubber {
    rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3
}

body Block : SoftBody<Rubber> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    spacing: 0.02<m>,
    gravity: (0.0, 0.0, -9.81)<m/s^2>,
    max_stretch: 1.25
}

solve Fall for 0.05<s> {
    timestep : local_cfl(max_courant: 0.1)
}
"#;

#[test]
fn mpm_max_stretch_lowers_and_reports_resampling() {
    let fixture = TempPhys::new(MPM_RESAMPLED_BLOCK);
    let output = fixture.run();
    assert_eq!(
        output.status.code(),
        Some(0),
        "the resampled soft-body run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("resampling threshold: 1.25 x spacing (0.025 m)"),
        "the report states the resampling threshold in units of spacing:\n{report}"
    );
    assert!(
        value_after(&report, "resampling stretch bound:") <= 1.25 + 1e-12,
        "the largest particle axis must stay under the threshold:\n{report}"
    );
    assert!(
        report.contains("resampling mass exact: true"),
        "the resampling passes must conserve mass exactly:\n{report}"
    );
    let drift = relative_after(&report, "mass drift:");
    assert!(
        drift < 1e-12,
        "relative mass drift {drift:e} must stay at machine precision\n{report}"
    );
    assert!(
        stderr(&output).contains("resampling: particles split when their current axis"),
        "the lowering notes describe resampling:\n{}",
        stderr(&output)
    );

    let json = fixture.run_with(&["--json"]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the resampled JSON run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"resample\": {") && body.contains("\"mass_exact\": true"),
        "the JSON report must carry the resampling figures:\n{body}"
    );
}

#[test]
fn max_stretch_requires_an_elastic_body_and_a_threshold_above_one() {
    let plastic = TempPhys::new(
        r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Steel { rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }
body Bar : SoftBody<Steel> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    yield_stress: 1000<Pa>,
    max_stretch: 1.25
}
solve Tension for 0.01<s> { timestep : local_cfl(max_courant: 0.1) }
"#,
    );
    let output = plastic.run();
    assert_eq!(
        output.status.code(),
        Some(2),
        "resampling a plastic body must fail lowering:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("`max_stretch` resampling is only supported for an elastic"),
        "{}",
        stderr(&output)
    );

    let below_one = TempPhys::new(
        r#"
domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Rubber { rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }
body Block : SoftBody<Rubber> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    max_stretch: 1.0
}
solve Fall for 0.01<s> { timestep : local_cfl(max_courant: 0.1) }
"#,
    );
    let output = below_one.run();
    assert_eq!(
        output.status.code(),
        Some(2),
        "a threshold at or below one spacing must fail lowering:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("`max_stretch` must be a finite ratio greater than 1"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn a_soft_body_missing_its_material_or_shape_is_a_checker_error() {
    let missing_material = TempPhys::new(
        r#"
domain Air : Volume2D<m> [box: (0..1, 0..1), adaptive: 1mm..5cm]
body Block : SoftBody {
    shape: Box2D(size: (0.2, 0.2)<m>), pos: (0.5, 0.5)<m>
}
"#,
    );
    let output = physis(&["check", missing_material.path.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a missing material must fail the check:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("needs a material argument"),
        "{}",
        stderr(&output)
    );

    let missing_shape = TempPhys::new(
        r#"
domain Air : Volume2D<m> [box: (0..1, 0..1), adaptive: 1mm..5cm]
material Steel { rho: 7850.0<kg/m³>, E: 200.0<GPa>, nu: 0.3 }
body Block : SoftBody<Steel> {
    pos: (0.5, 0.5)<m>
}
"#,
    );
    let output = physis(&["check", missing_shape.path.to_str().expect("utf-8 path")]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a missing shape must fail the check:\nstderr:\n{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("needs a `shape` property"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn mpm_on_a_rigid_body_exits_two_with_a_clear_message() {
    let output = run_example(&["--mpm"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "--mpm on a RigidBody must exit 2:\nstderr:\n{}",
        stderr(&output)
    );
    let message = stderr(&output);
    assert!(
        message.contains("--mpm only applies to a `SoftBody`"),
        "{message}"
    );
    assert!(message.contains("RigidBody"), "{message}");
}

/// A 32x32 conduction case whose initial field lies inside the learned
/// operator's accepted regime, with the coarse step the operator was trained
/// for (`max_courant: 0.8` at `dx = 1/32`, `alpha = 1e-3`).
const SURROGATE_CONDUCTION: &str = r#"domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Circle2D(radius: 0.125<m>), pos: (0.5, 0.5)<m>,
    vel: (0, 0)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateConduction for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.8)
}
"#;

#[cfg(feature = "surrogate")]
fn report_line(report: &str, prefix: &str) -> String {
    report
        .lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("report has no `{prefix}` line:\n{report}"))
        .to_owned()
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_inside_regime_runs_and_reports_every_step() {
    let case = TempPhys::new(SURROGATE_CONDUCTION);
    let output = case.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "200"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the surrogate run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("solver: surrogate (learned_operator)"),
        "the report must name the solver that ran:\n{report}"
    );
    assert!(
        report.contains("surrogate conservation: 200/200 steps audited, max drift 0.0 (bitwise)"),
        "the report must carry the per-step conservation audit:\n{report}"
    );
    assert!(report.contains("steps: 200"), "{report}");

    let json = case.run_with(&[
        "--grid",
        "32",
        "--backend",
        "cpu",
        "--steps",
        "200",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the JSON surrogate run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"solver\": \"surrogate (learned_operator)\""),
        "{body}"
    );
    assert!(body.contains("\"max_drift\": 0.0"), "{body}");
    assert!(body.contains("\"max_drift_bits\": 0"), "{body}");
    assert!(body.contains("\"zero_drift_steps\": 200"), "{body}");
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_outside_regime_falls_back_to_the_fvm_numbers() {
    let case = TempPhys::new(SURROGATE_CONDUCTION);
    let fallback = case.run_with(&["--grid", "64", "--backend", "cpu", "--steps", "25"]);
    assert_eq!(
        fallback.status.code(),
        Some(0),
        "the fallback run must succeed:\nstderr:\n{}",
        stderr(&fallback)
    );
    assert!(
        stderr(&fallback).contains(
            "note: surrogate `FluidThermal`: state is 64x64 but the surrogate was trained on 32x32"
        ),
        "the fallback must say why:\n{}",
        stderr(&fallback)
    );
    let report = stdout(&fallback);
    assert!(
        report.contains("solver: fvm (reference finite-volume)"),
        "the report must name the FVM:\n{report}"
    );
    assert!(!report.contains("solver: surrogate"), "{report}");

    let plain_source = SURROGATE_CONDUCTION.replace(
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)\n",
        "",
    );
    let plain = TempPhys::new(&plain_source);
    let plain_output = plain.run_with(&["--grid", "64", "--backend", "cpu", "--steps", "25"]);
    assert_eq!(
        plain_output.status.code(),
        Some(0),
        "the plain run must succeed:\nstderr:\n{}",
        stderr(&plain_output)
    );
    let plain_report = stdout(&plain_output);
    for key in [
        "steps:",
        "simulated seconds:",
        "max CFL:",
        "mass drift:",
        "energy drift:",
        "sphere mean temperature:",
        "water mean temperature:",
    ] {
        assert_eq!(
            report_line(&report, key),
            report_line(&plain_report, key),
            "the fallback must produce the FVM numbers for `{key}`"
        );
    }

    let moving_source = SURROGATE_CONDUCTION.replace("= (0, 0)<m/s>", "= (0.5, 0)<m/s>");
    let moving = TempPhys::new(&moving_source);
    let moving_output = moving.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(moving_output.status.code(), Some(0));
    assert!(
        stderr(&moving_output).contains("above the trained limit"),
        "a solve above the trained speed band must fall back:\n{}",
        stderr(&moving_output)
    );
    assert!(
        stdout(&moving_output).contains("solver: fvm (reference finite-volume)"),
        "{}",
        stdout(&moving_output)
    );
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_advection_inside_regime_runs_with_the_periodic_operator() {
    let source = SURROGATE_CONDUCTION
        .replace("= (0, 0)<m/s>", "= (0.032, 0)<m/s>")
        .replace("max_courant: 0.8", "max_courant: 0.3");
    let case = TempPhys::new(&source);
    let output = case.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "200"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the advection surrogate run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("solver: surrogate (learned_operator)"),
        "the report must name the solver that ran:\n{report}"
    );
    assert!(
        report.contains("surrogate regime: advection–diffusion (32x32 periodic)"),
        "the report must name the advection regime:\n{report}"
    );
    assert!(
        report.contains("surrogate conservation: 200/200 steps audited, max drift 0.0 (bitwise)"),
        "the report must carry the per-step conservation audit:\n{report}"
    );
    assert!(
        report.contains("surrogate agreement vs FVM:"),
        "the report must carry the FVM agreement:\n{report}"
    );
    assert!(report.contains("steps: 200"), "{report}");

    let json = case.run_with(&[
        "--grid",
        "32",
        "--backend",
        "cpu",
        "--steps",
        "200",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the JSON advection surrogate run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"solver\": \"surrogate (learned_operator)\""),
        "{body}"
    );
    assert!(
        body.contains("\"surrogate_regime\": \"advection\""),
        "{body}"
    );
    assert!(body.contains("\"max_drift\": 0.0"), "{body}");
    assert!(body.contains("\"max_drift_bits\": 0"), "{body}");
    assert!(body.contains("\"zero_drift_steps\": 200"), "{body}");
    assert!(body.contains("\"surrogate_agreement\":"), "{body}");
}

/// A 16x16x16 unit-cube conduction case whose uniform material, smooth initial
/// field and coarse step (`max_courant: 0.3` at `dx = 1/16`, `alpha = 1e-3`)
/// lie inside the learned 3D periodic regime.
const SURROGATE_CONDUCTION_3D: &str = r#"domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Sphere3D(radius: 0.125<m>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateConduction for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.3)
}
"#;

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_inside_regime_runs_with_the_periodic_operator() {
    let case = TempPhys::new(SURROGATE_CONDUCTION_3D);
    let output = case.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "200"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D surrogate run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("solver: surrogate (learned_operator)"),
        "the report must name the solver that ran:\n{report}"
    );
    assert!(
        report.contains("surrogate regime: advection–diffusion (16x16x16 periodic)"),
        "the report must name the 3D regime:\n{report}"
    );
    assert!(
        report.contains("surrogate conservation: 200/200 steps audited, max drift 0.0 (bitwise)"),
        "the report must carry the per-step conservation audit:\n{report}"
    );
    assert!(
        report.contains("surrogate agreement vs FVM:"),
        "the report must carry the FVM agreement:\n{report}"
    );
    assert!(report.contains("steps: 200"), "{report}");

    let json = case.run_with(&[
        "--grid",
        "16",
        "--backend",
        "cpu",
        "--steps",
        "200",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the JSON 3D surrogate run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"solver\": \"surrogate (learned_operator)\""),
        "{body}"
    );
    assert!(
        body.contains("\"surrogate_regime\": \"advection3d\""),
        "{body}"
    );
    assert!(body.contains("\"max_drift\": 0.0"), "{body}");
    assert!(body.contains("\"max_drift_bits\": 0"), "{body}");
    assert!(body.contains("\"zero_drift_steps\": 200"), "{body}");
    assert!(body.contains("\"surrogate_agreement\":"), "{body}");
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_outside_regime_falls_back_to_the_fvm_numbers() {
    let case = TempPhys::new(SURROGATE_CONDUCTION_3D);
    let fallback = case.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "25"]);
    assert_eq!(
        fallback.status.code(),
        Some(0),
        "the 3D fallback run must succeed:\nstderr:\n{}",
        stderr(&fallback)
    );
    assert!(
        stderr(&fallback).contains(
            "note: surrogate `FluidThermal`: state is 32x32x32 but the 3D surrogate was trained \
             on 16x16x16"
        ),
        "the fallback must say why:\n{}",
        stderr(&fallback)
    );
    let report = stdout(&fallback);
    assert!(
        report.contains("solver: fvm (reference finite-volume)"),
        "the report must name the FVM:\n{report}"
    );
    assert!(!report.contains("solver: surrogate"), "{report}");

    let plain_source = SURROGATE_CONDUCTION_3D.replace(
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)\n",
        "",
    );
    let plain = TempPhys::new(&plain_source);
    let plain_output = plain.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "25"]);
    assert_eq!(
        plain_output.status.code(),
        Some(0),
        "the plain 3D run must succeed:\nstderr:\n{}",
        stderr(&plain_output)
    );
    let plain_report = stdout(&plain_output);
    for key in [
        "steps:",
        "simulated seconds:",
        "max CFL:",
        "mass drift:",
        "energy drift:",
        "sphere mean temperature:",
        "water mean temperature:",
    ] {
        assert_eq!(
            report_line(&report, key),
            report_line(&plain_report, key),
            "the 3D fallback must produce the FVM numbers for `{key}`"
        );
    }

    let wrong_diffusivity = SURROGATE_CONDUCTION_3D.replace("k: 1.0e-3", "k: 2.0e-3");
    let wrong = TempPhys::new(&wrong_diffusivity);
    let wrong_output = wrong.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(wrong_output.status.code(), Some(0));
    assert!(
        stderr(&wrong_output).contains("was trained at diffusivity 0.001 m²/s"),
        "a solve outside the trained diffusivity must fall back:\n{}",
        stderr(&wrong_output)
    );
    assert!(
        stdout(&wrong_output).contains("solver: fvm (reference finite-volume)"),
        "{}",
        stdout(&wrong_output)
    );
}

/// A 16³ unit-cube coupled thermal–flow case whose held body, zero velocity
/// and uniform material put its energy step inside the learned 3D periodic
/// regime.
const SURROGATE_COUPLED_3D: &str = r#"domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0, 0)<m/s>
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Sphere3D(radius: 0.125<m>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidMomentum(m: Fluid) over Tank \ Sphere conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * ∇v
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateCoupled for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.3)
}
"#;

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_coupled_inside_regime_runs_with_the_periodic_operator() {
    let case = TempPhys::new(SURROGATE_COUPLED_3D);
    let output = case.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "200"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D coupled surrogate run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("solver: surrogate (learned_operator)"),
        "the report must name the solver that ran:\n{report}"
    );
    assert!(
        report.contains("surrogate regime: advection–diffusion (16x16x16 periodic)"),
        "the report must name the 3D regime:\n{report}"
    );
    assert!(
        report.contains("surrogate conservation: 200/200 steps audited, max drift 0.0 (bitwise)"),
        "the report must carry the per-step conservation audit:\n{report}"
    );
    assert!(
        report.contains("surrogate agreement vs FVM:"),
        "the report must carry the FVM agreement:\n{report}"
    );
    assert!(
        report.contains("operator split: momentum prediction"),
        "the coupled momentum step must still run:\n{report}"
    );
    assert!(report.contains("steps: 200"), "{report}");

    let json = case.run_with(&[
        "--grid",
        "16",
        "--backend",
        "cpu",
        "--steps",
        "200",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the JSON 3D coupled surrogate run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"solver\": \"surrogate (learned_operator)\""),
        "{body}"
    );
    assert!(
        body.contains("\"surrogate_regime\": \"advection3d\""),
        "{body}"
    );
    assert!(body.contains("\"max_drift\": 0.0"), "{body}");
    assert!(body.contains("\"max_drift_bits\": 0"), "{body}");
    assert!(body.contains("\"zero_drift_steps\": 200"), "{body}");
    assert!(body.contains("\"surrogate_agreement\":"), "{body}");
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_coupled_outside_regime_falls_back_to_the_fvm_numbers() {
    let case = TempPhys::new(SURROGATE_COUPLED_3D);
    let fallback = case.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(
        fallback.status.code(),
        Some(0),
        "the 3D coupled fallback run must succeed:\nstderr:\n{}",
        stderr(&fallback)
    );
    assert!(
        stderr(&fallback).contains(
            "note: surrogate `FluidThermal`: state is 32x32x32 but the 3D surrogate was trained \
             on 16x16x16"
        ),
        "the fallback must say why:\n{}",
        stderr(&fallback)
    );
    let report = stdout(&fallback);
    assert!(
        report.contains("solver: fvm (reference finite-volume)"),
        "the report must name the FVM:\n{report}"
    );
    assert!(!report.contains("solver: surrogate"), "{report}");

    let plain_source = SURROGATE_COUPLED_3D.replace(
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)\n",
        "",
    );
    let plain = TempPhys::new(&plain_source);
    let plain_output = plain.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(
        plain_output.status.code(),
        Some(0),
        "the plain 3D coupled run must succeed:\nstderr:\n{}",
        stderr(&plain_output)
    );
    let plain_report = stdout(&plain_output);
    for key in [
        "steps:",
        "simulated seconds:",
        "max CFL:",
        "mass drift:",
        "energy drift:",
        "sphere mean temperature:",
        "water mean temperature:",
    ] {
        assert_eq!(
            report_line(&report, key),
            report_line(&plain_report, key),
            "the 3D coupled fallback must produce the FVM numbers for `{key}`"
        );
    }
}

/// A 16³ unit-cube coupled thermal–flow case whose Taylor–Green velocity,
/// held body and uniform material put its energy step inside the learned
/// non-uniform 3D regime.
const SURROGATE_COUPLED_TAYLOR_GREEN_3D: &str = r#"domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = taylor_green(0.05<m/s>)
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Sphere3D(radius: 0.125<m>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidMomentum(m: Fluid) over Tank \ Sphere conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * ∇v
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateCoupled for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.6006061769548886)
}
"#;

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_coupled_taylor_green_inside_regime_runs_with_the_nonuniform_operator() {
    let case = TempPhys::new(SURROGATE_COUPLED_TAYLOR_GREEN_3D);
    let output = case.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "10"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D Taylor–Green surrogate run must succeed:\nstderr:\n{}",
        stderr(&output)
    );
    let report = stdout(&output);
    assert!(
        report.contains("solver: surrogate (learned_operator)"),
        "the report must name the solver that ran:\n{report}"
    );
    assert!(
        report.contains("surrogate regime: Taylor–Green advection–diffusion (16x16x16 periodic)"),
        "the report must name the non-uniform regime:\n{report}"
    );
    assert!(
        report.contains("surrogate conservation: 10/10 steps audited, max drift 0.0 (bitwise)"),
        "the report must carry the per-step conservation audit:\n{report}"
    );
    assert!(
        report.contains("surrogate agreement vs FVM:"),
        "the report must carry the FVM agreement:\n{report}"
    );
    assert!(
        report.contains("operator split: momentum prediction"),
        "the coupled momentum step must still run:\n{report}"
    );
    assert!(report.contains("steps: 10"), "{report}");

    let json = case.run_with(&[
        "--grid",
        "16",
        "--backend",
        "cpu",
        "--steps",
        "10",
        "--json",
    ]);
    assert_eq!(
        json.status.code(),
        Some(0),
        "the JSON 3D Taylor–Green surrogate run must succeed:\nstderr:\n{}",
        stderr(&json)
    );
    let body = stdout(&json);
    assert!(
        body.contains("\"solver\": \"surrogate (learned_operator)\""),
        "{body}"
    );
    assert!(
        body.contains("\"surrogate_regime\": \"taylor_green3d\""),
        "{body}"
    );
    assert!(body.contains("\"max_drift\": 0.0"), "{body}");
    assert!(body.contains("\"zero_drift_steps\": 10"), "{body}");
    assert!(body.contains("\"surrogate_agreement\":"), "{body}");
}

#[cfg(feature = "surrogate")]
#[test]
fn surrogate_3d_coupled_taylor_green_outside_regime_falls_back_to_the_fvm_numbers() {
    let too_fast = SURROGATE_COUPLED_TAYLOR_GREEN_3D.replace("0.05<m/s>", "0.1<m/s>");
    let case = TempPhys::new(&too_fast);
    let fallback = case.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(
        fallback.status.code(),
        Some(0),
        "the 3D Taylor–Green fallback run must succeed:\nstderr:\n{}",
        stderr(&fallback)
    );
    assert!(
        stderr(&fallback).contains(
            "note: surrogate `FluidThermal`: the learned 3D Taylor–Green operator was trained \
             for amplitudes up to 0.06 m/s, but this solve declares 0.1 m/s"
        ),
        "the fallback must say why:\n{}",
        stderr(&fallback)
    );
    let report = stdout(&fallback);
    assert!(
        report.contains("solver: fvm (reference finite-volume)"),
        "the report must name the FVM:\n{report}"
    );
    assert!(!report.contains("solver: surrogate"), "{report}");

    let plain_source = too_fast.replace(
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)\n",
        "",
    );
    let plain = TempPhys::new(&plain_source);
    let plain_output = plain.run_with(&["--grid", "16", "--backend", "cpu", "--steps", "5"]);
    assert_eq!(
        plain_output.status.code(),
        Some(0),
        "the plain 3D Taylor–Green run must succeed:\nstderr:\n{}",
        stderr(&plain_output)
    );
    let plain_report = stdout(&plain_output);
    for key in [
        "steps:",
        "simulated seconds:",
        "max CFL:",
        "mass drift:",
        "energy drift:",
        "sphere mean temperature:",
        "water mean temperature:",
    ] {
        assert_eq!(
            report_line(&report, key),
            report_line(&plain_report, key),
            "the 3D Taylor–Green fallback must produce the FVM numbers for `{key}`"
        );
    }
}

#[cfg(not(feature = "surrogate"))]
#[test]
fn surrogate_disabled_build_reports_why_it_used_fvm() {
    for source in [
        SURROGATE_CONDUCTION,
        SURROGATE_CONDUCTION_3D,
        SURROGATE_COUPLED_3D,
        SURROGATE_COUPLED_TAYLOR_GREEN_3D,
    ] {
        let case = TempPhys::new(source);
        let output = case.run_with(&["--grid", "32", "--backend", "cpu", "--steps", "1", "--json"]);
        assert!(output.status.success(), "{}", stderr(&output));
        let body = stdout(&output);
        assert!(body.contains("fvm (reference finite-volume)"), "{body}");
        assert!(body.contains("surrogate feature disabled"), "{body}");
    }
}
