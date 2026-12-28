//! Exercise the new CLI and verify numerical samples through the public surface.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

fn run(args: &[&str], csv: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .arg("simulate")
        .args(args)
        .arg("--csv")
        .arg(csv)
        .output()
        .unwrap()
}

fn path() -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "physis-sim-{}-{}.csv",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

fn samples(args: &[&str]) -> (String, String) {
    let csv = path();
    let output = run(args, &csv);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = String::from_utf8(output.stdout).unwrap();
    let values = fs::read_to_string(&csv).unwrap();
    fs::remove_file(csv).unwrap();
    let mut lines = values.lines();
    let count = lines.next().unwrap().split(',').count();
    for row in lines {
        assert_eq!(row.split(',').count(), count);
        for value in row.split(',') {
            assert!(
                matches!(value, "true" | "false") || value.parse::<f64>().is_ok_and(f64::is_finite),
                "{value}"
            );
        }
    }
    (report, values)
}
const PRISM: &str = "examples/simulation/prism.obj";

#[test]
fn import_voxelize_and_trace_the_same_prism() {
    let (report, rows) = samples(&["mesh", PRISM, "--grid", "10"]);
    assert!(report.contains("8 triangles") && report.contains("1.500000000e0"));
    assert_eq!(rows.lines().count(), 501);
    let (report, hits) = samples(&["optics", "--mesh", PRISM]);
    assert_eq!(hits.lines().count(), 4);
    assert!(report.contains("escaped"));
    let (report, mirror) = samples(&["optics", "--mesh", PRISM, "--mirror"]);
    assert_eq!(mirror.lines().count(), 2);
    assert!(report.contains("power fraction 1.000000000"));
}

#[test]
fn custom_spheres_exchange_velocities() {
    let (_, rows) = samples(&[
        "collide",
        "--gravity",
        "0",
        "--restitution",
        "1",
        "--sphere=-1,0,0,0.5,1,1,0,0",
        "--sphere=1,0,0,0.5,1,-1,0,0",
        "--duration",
        "1",
        "--frames",
        "20",
    ]);
    assert_eq!(rows.lines().count(), 43);
    let x_speeds: Vec<_> = rows
        .lines()
        .skip(41)
        .map(|row| row.split(',').nth(5).unwrap().parse::<f64>().unwrap())
        .collect();
    assert_eq!(x_speeds, [-1., 1.]);
}

#[test]
fn weather_blast_and_splash_export_initial_and_final_frames() {
    let (_, air) = samples(&[
        "weather",
        "--grid",
        "8",
        "--duration",
        "1",
        "--frames",
        "1",
        "--dry",
    ]);
    assert_eq!(air.lines().count(), 129);
    assert!(air.lines().skip(1).all(|r| r.ends_with(",0,0,0")));
    let (_, blast) = samples(&[
        "blast",
        "--grid",
        "8",
        "--duration",
        "0.00001",
        "--frames",
        "1",
    ]);
    assert_eq!(blast.lines().count(), 1025);
    let (_, liquid) = samples(&["splash", "--duration", "0.00001", "--frames", "1"]);
    assert_eq!(liquid.lines().count(), 1 + 2099 * 2);
}

#[test]
fn voltage_and_wave_output_use_si_units() {
    let (report, rows) = samples(&["plates", "--grid", "5", "--volts", "4", "--gap", "0.02"]);
    assert_eq!(rows.lines().count(), 126);
    assert!(report.contains("200.000000000"));
    let (_, wave) = samples(&["wave", "--grid", "32", "--steps", "3"]);
    assert_eq!(wave.lines().count(), 129);
    let first: Vec<_> = wave
        .lines()
        .nth(1)
        .unwrap()
        .split(',')
        .map(|v| v.parse::<f64>().unwrap())
        .collect();
    assert!(first[4] < 0. && first[1] == 0.);
    assert_eq!(first[5], 0.5 / 32.);
}

#[test]
fn failures_neither_overwrite_inputs_nor_leave_partial_samples() {
    let csv = path();
    fs::write(&csv, "keep me").unwrap();
    assert!(!run(&["wave"], &csv).status.success());
    assert_eq!(fs::read_to_string(&csv).unwrap(), "keep me");
    fs::remove_file(&csv).unwrap();
    for args in [
        &["blast", "--duration", "NaN"][..],
        &["blast", "--finite-rate", "--combustion"],
        &["blast", "--finite-rate", "--fuel", "NaN"],
        &["blast", "--finite-rate", "--oxidizer", "0.7"],
        &["blast", "--fuel", "0.5"],
        &["weather", "--dry", "--surface-latent", "1"],
        &["weather", "--humidity", "1.1"],
        &["weather", "--lapse-rate", "0.1"],
        &["collide", "--mesh", PRISM, "--mesh-orientation=0,0,0,0"],
        &["collide", "--sphere=1,2,3"],
        &["wave", "--index", "0"],
        &["weather", "--frames", "0"],
    ] {
        assert!(!run(args, &csv).status.success());
        assert!(!csv.exists());
    }
}

#[test]
fn inert_and_reactive_modes_share_the_same_initial_energy() {
    let args = [
        "blast",
        "--grid",
        "8",
        "--ratio",
        "4",
        "--frames",
        "1",
        "--duration",
        "0.00008",
    ];
    let (_, inert) = samples(&args);
    for options in [
        &["--combustion"][..],
        &["--finite-rate", "--fuel", "0"],
        &["--finite-rate", "--oxidizer", "0"],
    ] {
        let (_, reactive) = samples(&[args.as_slice(), options].concat());
        // The premixed case reacts. With either reactant missing, the
        // finite-rate case must still agree after transport.
        let n = if options[0] == "--combustion" {
            512
        } else {
            1024
        };
        for (a, b) in inert.lines().zip(reactive.lines()).skip(1).take(n) {
            assert_eq!(a, b.split(',').take(9).collect::<Vec<_>>().join(","));
        }
    }
}
