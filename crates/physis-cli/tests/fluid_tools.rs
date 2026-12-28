//! Check the experiment files, CLI diagnostics, profiles and streamed CSV.
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn reports_go_to_stderr_and_preserve_json() {
    let output = run(&[
        "run",
        "examples/simulation/flood.phys",
        "--grid",
        "16",
        "--json",
        "--profile-run",
    ]);
    assert!(output.status.success(), "{:?}", output);
    let report = String::from_utf8(output.stderr).unwrap();
    assert!(report.contains("\"wall_seconds\":"), "{report}");
    #[cfg(target_os = "linux")]
    if Path::new("/proc/self/status").exists() {
        for k in ["peak_rss_kib", "median_rss_kib", "rss_samples"] {
            assert!(report.contains(k), "{report}");
        }
    }
    let out = String::from_utf8(output.stdout).unwrap();
    assert_eq!(out.lines().count(), 1);
    assert!(out.contains("\"solver\":\"flood\"") && out.contains("16x8"));
    assert!(!out.contains("wall_seconds"));
}

#[test]
fn flood_csv_conserves_water_and_wets_the_bed() {
    let path = std::env::temp_dir().join(format!("flood-{}.csv", std::process::id()));
    let out = run(&[
        "simulate",
        "flood",
        "--grid",
        "20",
        "--frames",
        "2",
        "--csv",
        path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{:?}", out);
    let text = fs::read_to_string(&path).unwrap();
    fs::remove_file(path).unwrap();
    let mut rows = text.lines();
    assert_eq!(
        rows.next(),
        Some("time_s,x_m,y_m,bed_m,depth_m,vx_m_s,vy_m_s")
    );
    for f in 0..3 {
        let mut volume = 0.;
        let mut wet = 0;
        for _ in 0..200 {
            let row: Vec<f64> = rows
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(row[0], f as f64 * 0.3);
            assert!(row.iter().all(|x| x.is_finite()) && row[4] >= 0.);
            volume += 0.25 * row[4];
            wet += usize::from(row[4] > 0.01);
        }
        assert!((volume - 20.).abs() < 1e-11);
        if f == 0 {
            assert_eq!(wet, 80);
        } else {
            assert!(wet > 80);
        }
    }
    assert!(rows.next().is_none());
}

#[test]
fn viscosity_and_reconstruction_run_from_source() {
    let out = run(&["run", "examples/simulation/viscous.phys", "--grid", "8"]);
    assert!(out.status.success(), "{:?}", out);
    assert!(String::from_utf8_lossy(&out.stdout).contains("relative energy change"));
    for args in [
        ["simulate", "blast", "--smagorinsky=1.1"],
        ["simulate", "blast", "--viscosity=-0.5"],
        ["simulate", "flood", "--island=-1.0"],
    ] {
        assert!(!run(&args).status.success());
    }
}
