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
fn source_and_direct_commands_export_the_same_3d_trajectory() {
    let path = std::env::temp_dir().join(format!("flood3d-{}.csv", std::process::id()));
    let source = run(&[
        "run",
        "examples/simulation/flood3d.phys",
        "--grid",
        "20",
        "--csv",
        path.to_str().unwrap(),
    ]);
    assert!(source.status.success(), "{source:?}");
    let csv = fs::read_to_string(&path).unwrap();
    fs::remove_file(&path).unwrap();
    let direct = run(&[
        "simulate",
        "flood",
        "--volume",
        "--grid",
        "20",
        "--island",
        "0.5",
        "--duration",
        "1.1",
        "--frames",
        "11",
        "--csv",
        path.to_str().unwrap(),
    ]);
    assert!(direct.status.success(), "{direct:?}");
    let summary = String::from_utf8(direct.stdout).unwrap();
    assert!(
        summary.contains("flood 3D | 20x10x4 | 1280 particles"),
        "{summary}"
    );
    assert!(summary.contains("mass 20000.000000000 kg"));
    assert_eq!(csv, fs::read_to_string(&path).unwrap());
    fs::remove_file(path).unwrap();
    let mut rows = csv.lines();
    assert_eq!(
        rows.next(),
        Some("time_s,particle,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s")
    );
    let mut max_w: f64 = 0.;
    for f in 0..=11 {
        for i in 0..1280 {
            let values: Vec<f64> = rows
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(values.len(), 8);
            assert!((values[0] - f as f64 * 0.1).abs() < 1e-14);
            assert_eq!(values[1], i as f64);
            assert!(values.iter().all(|x| x.is_finite()));
            max_w = max_w.max(values[7].abs());
        }
    }
    assert!(rows.next().is_none());
    assert!(max_w > 0.5);
}

#[test]
fn rejects_unresolved_or_oversized_domains() {
    for (key, value) in [
        ("--grid", "9"),
        ("--grid", "1024"),
        ("--upstream", "0.0001"),
        ("--upstream", "1e250"),
    ] {
        let result = run(&["simulate", "flood", "--volume", key, value]);
        assert!(!result.status.success(), "{result:?}");
        let err = String::from_utf8(result.stderr).unwrap();
        assert!(err.contains("3D") && !err.contains("panic"), "{err}");
    }
}
