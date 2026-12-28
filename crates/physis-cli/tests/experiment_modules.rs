//! End-to-end coverage of experiment files through the language driver.
use physis_syntax::{format, parse};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn example(model: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/simulation")
        .join(format!("{model}.phys"))
}

fn invoke(command: &str, path: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(std::env::temp_dir())
        .arg(command)
        .arg(path)
        .args(options)
        .output()
        .unwrap()
}

fn ok(command: &str, path: &Path, options: &[&str]) -> String {
    let out = invoke(command, path, options);
    assert!(
        out.status.success(),
        "{command} {path:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn temp(suffix: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "physis-module-{}-{}.{suffix}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

#[test]
fn all_eight_declarations_roundtrip_and_compile() {
    for model in [
        "mesh", "collide", "weather", "blast", "splash", "optics", "wave", "plates",
    ] {
        let path = example(model);
        let source = fs::read_to_string(&path).unwrap();
        let ast = parse(&source).unwrap();
        assert_eq!(parse(&format(&ast)).unwrap(), ast);
        assert_eq!(format(&ast), source);
        ok("fmt", &path, &["--check"]);
        assert!(ok("check", &path, &["--json"]).contains("\"ok\":true"));
        assert!(ok("compile", &path, &[]).contains(&format!("solver: experiment {model}")));
    }
}

#[test]
fn quantities_and_constants_are_converted_before_execution() {
    let p = example("plates");
    let plan = ok("compile", &p, &["--grid", "9"]);
    assert!(plan.contains("grid: 9") && plan.contains("volts: 5") && plan.contains("gap: 0.01"));
    let out = ok("run", &p, &["--grid", "9", "--json"]);
    assert!(out.contains("\"solver\":\"plates\"") && out.contains("500.000000000"));
    assert!(ok("compile", &example("splash"), &[]).contains("viscosity: 0.000001"));
}

#[test]
fn paths_resolve_from_module_and_moving_meshes_bounce() {
    let out = ok("run", &example("collide"), &[]);
    assert!(out.contains("velocity [0.000000, 0.000000, -1.000000]"));
    assert!(out.contains("velocity [0.000000, 0.000000, 1.000000]"));
    assert!(ok("run", &example("mesh"), &[]).contains("4000 occupied"));
    assert!(ok("run", &example("optics"), &[]).contains("escaped"));
}

#[test]
fn csv_and_overrides_are_checked() {
    let p = example("wave");
    let out = temp("csv");
    let args = [
        "--backend",
        "cpu",
        "--steps",
        "3",
        "--grid",
        "32",
        "--csv",
        out.to_str().unwrap(),
    ];
    let report = ok("run", &p, &args);
    assert!(report.contains("3 steps"));
    let csv = fs::read_to_string(&out).unwrap();
    assert_eq!(csv.lines().count(), 1 + 4 * 32);
    assert!(!invoke("run", &p, &args).status.success());
    assert_eq!(fs::read_to_string(&out).unwrap(), csv);
    fs::remove_file(out).unwrap();
    for (name, args) in [
        ("wave", vec!["--grid", "1"]),
        ("wave", vec!["--mpm"]),
        ("wave", vec!["--steps", "0"]),
        ("wave", vec!["--field", "foo"]),
        ("weather", vec!["--grid", "65"]),
        ("splash", vec!["--grid", "8"]),
        ("plates", vec!["--steps", "1"]),
        ("plates", vec!["--backend", "gpu"]),
    ] {
        assert!(!invoke("run", &example(name), &args).status.success());
    }
}

#[test]
fn invalid_experiments_have_source_diagnostics() {
    for source in [
        "experiment mystery {}",
        "experiment wave { grid: 32, grid: 64 }",
        "experiment wave { grid: 1/0 }",
        "experiment plates { gap: 9<s> }",
        "experiment plates { volts: 4<V> + 3<kg> }",
        "experiment mesh {}",
        "experiment optics { direction: (0,0,0) }",
        "experiment optics { mirror: true }",
        "experiment splash { csv: \"oops.csv\" }",
        "experiment collide { mesh: \"a.obj\", mesh_velocity: (1,2,3)<m/s> }",
        "experiment collide { sphere: (1,2,3) }",
        "experiment weather { volume: 1 }",
        "experiment weather { humidity: 1.01 }",
        "experiment weather { lapse_rate: 0.016<K/m> }",
        "experiment weather { surface_heat: 12<W> }",
        "experiment weather { mixing_length: -1<m> }",
        "experiment weather { mixing: -1<m²/s> }",
        "experiment weather { dry: true, surface_latent: 1<W/m²> }",
        "experiment blast { combustion: true, finite_rate: true }",
        "experiment blast { fuel: 0.1 }",
        "experiment blast { finite_rate: true, fuel: 0.61 }",
        "experiment blast { finite_rate: true, oxidizer: -0.1 }",
        "experiment collide { mesh: \"a.obj\", mesh_orientation: (1,1,0,0) }",
        "experiment collide { mesh: \"a.obj\", mesh: \"b.obj\", mesh_orientation: (1,0,0,0) }",
        "experiment wave {} experiment mesh {}",
        "experiment blast {} material M { x: 1 }",
    ] {
        let p = temp("phys");
        fs::write(&p, source).unwrap();
        let result = invoke("check", &p, &["--json"]);
        let msg = String::from_utf8(result.stdout).unwrap();
        assert_eq!(result.status.code(), Some(1), "{source} {msg}");
        assert!(
            msg.contains("\"ok\":false") && msg.contains("\"line\":1"),
            "{msg}"
        );
        assert!(!invoke("compile", &p, &[]).status.success());
        fs::remove_file(p).unwrap();
    }
}

#[test]
fn small_volumes_and_reactive_gas_run_from_source() {
    let p = temp("phys");
    for (model, params, expected) in [
        (
            "weather",
            "volume: true, grid: 6, duration: 1<s>, wind: -2<m/s>, rain_evaporation: 10<s>, frames: 1",
            "6³",
        ),
        (
            "blast",
            "combustion: true, grid: 8, ratio: 1.73, duration: 20<us>, frames: 1",
            "heat released",
        ),
        ("splash", "duration: 0.01<ms>, frames: 1", "2099 particles"),
        (
            "collide",
            "sphere: (0<m>, 0<m>, 1<m>, 2<cm>, 1<kg>, 0<m/s>, 0<m/s>, 0<m/s>), floor: 0<m>, frames: 2, duration: 1<ms>",
            "2 bodies",
        ),
    ] {
        fs::write(&p, format!("experiment {model} {{ {params} }}")).unwrap();
        let result = ok("run", &p, &["--backend", "cpu"]);
        assert!(result.contains(expected), "{result}");
    }
    fs::remove_file(p).unwrap();
}

#[test]
fn optical_indices_and_wave_speed_limits_are_distinct() {
    let p = temp("phys");
    fs::write(&p, "experiment optics { index: 0.95 }").unwrap();
    assert!(ok("run", &p, &[]).contains("escaped"));
    fs::write(&p, "experiment wave { index: 0.95 }").unwrap();
    assert!(!invoke("check", &p, &[]).status.success());
    fs::remove_file(p).unwrap();
}

#[test]
fn gpu_module_samples_match_cpu_or_report_an_unavailable_device() {
    let p = example("wave");
    let cpu = temp("csv");
    let gpu = temp("csv");
    let args = |device: &str, path: &Path| {
        invoke(
            "run",
            &p,
            &[
                "--grid",
                "40",
                "--steps",
                "8",
                "--json",
                "--backend",
                device,
                "--csv",
                path.to_str().unwrap(),
            ],
        )
    };
    let result = args("gpu", &gpu);
    if result.status.code() == Some(3) {
        assert!(String::from_utf8_lossy(&result.stderr).contains("no usable GPU adapter"));
        assert!(!gpu.exists());
        return;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("\"backend\":\"gpu\""));
    assert!(args("cpu", &cpu).status.success());
    let read = |p: &Path| {
        let text = fs::read_to_string(p).unwrap();
        fs::remove_file(p).unwrap();
        assert_eq!(text.lines().count(), 1 + 40 * 9);
        text.lines()
            .skip(1)
            .flat_map(|row| row.split(','))
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>()
    };
    let reference = read(&cpu);
    let measured = read(&gpu);
    assert_eq!(reference.len(), measured.len());
    for (i, (a, b)) in reference.iter().zip(&measured).enumerate() {
        let scale = if i % 7 == 6 { 299792458. } else { 1. };
        assert!((a - b).abs() * scale < 1e-9, "sample {i}: {a} vs {b}");
    }
}

#[test]
fn new_experiments_check_format_and_compile_to_si() {
    for (name, expected) in [
        ("rotors", "mesh_inertia: 0.248"),
        ("cloud", "surface_latent: 250"),
        ("reaction", "duration: 0.0006"),
    ] {
        let p = example(name);
        ok("fmt", &p, &["--check"]);
        ok("check", &p, &[]);
        let plan = ok("compile", &p, &[]);
        assert!(plan.contains(expected), "{plan}");
    }
}

fn samples(name: &str, options: &[&str], header: &str) -> (String, Vec<Vec<f64>>) {
    let p = temp("csv");
    let mut args = options.to_vec();
    args.extend(["--csv", p.to_str().unwrap()]);
    let report = ok("run", &example(name), &args);
    let csv = fs::read_to_string(&p).unwrap();
    fs::remove_file(p).unwrap();
    let mut lines = csv.lines();
    assert!(lines.next().unwrap().ends_with(header));
    let rows = lines
        .map(|line| line.split(',').map(|x| x.parse::<f64>().unwrap()).collect())
        .collect();
    (report, rows)
}

#[test]
fn spinning_concave_solids_bounce_and_exchange_spin() {
    let (_, rows) = samples("rotors", &[], ",qw,qx,qy,qz");
    assert_eq!(rows.len(), 2 * 91);
    assert!((rows[1][14] + 0.25881904510252074).abs() < 1e-12);
    let mut changed = false;
    for pair in rows.chunks_exact(2) {
        for b in pair {
            let norm = b[11..15].iter().map(|x| x * x).sum::<f64>();
            assert!((norm - 1.).abs() < 1e-11);
        }
        for (u, v) in pair[0][5..8].iter().zip(&pair[1][5..8]) {
            assert!((u + v).abs() < 1e-10);
        }
        changed |= (pair[0][10] - 1.5).abs() > 1e-4;
    }
    assert!(changed);
    assert!(rows.last().unwrap()[5] > 0.);
}

#[test]
fn finite_rate_csv_accounts_for_both_reactants_and_products() {
    let (report, rows) = samples(
        "reaction",
        &["--grid", "8"],
        ",fuel_kg_m3,oxidizer_kg_m3,products_kg_m3,temperature_K",
    );
    assert!(report.contains("heat released"));
    assert_eq!(rows.len(), 25 * 512);
    for row in &rows {
        let rho = row[4];
        assert!((row[9] + 0.5 * row[11] - 0.35 * rho).abs() < 1e-10);
        assert!((row[10] + 0.5 * row[11] - 0.45 * rho).abs() < 1e-10);
        assert!(row[9..].iter().all(|q| q.is_finite() && *q >= 0.));
        assert!((row[12] * rho * 287. - row[5]).abs() < 1e-8);
    }
    assert!(rows.iter().any(|row| row[11] > 1e-5));
}

#[test]
fn heated_surface_supplies_vapour_in_slice_and_volume() {
    let p = temp("phys");
    for volume in [true, false] {
        fs::write(&p,format!("experiment weather {{ volume: {volume}, grid: 6, frames: 1, humidity: 0, surface_heat: -10<W/m²>, surface_latent: 250<W/m²>, lapse_rate: -0.005<K/m>, warm_rain: true, mixing_length: 8<m>, duration: 1<s> }}")).unwrap();
        let report = ok("run", &p, &[]);
        let added = if volume { 100. } else { 0.1 };
        let water = report
            .split("surface vapour ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert!((water - added).abs() < 1e-8, "{report}");
    }
    fs::remove_file(p).unwrap();
}
