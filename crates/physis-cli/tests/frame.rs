use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

const FILE: &str = "examples/simulation/frame.phys";

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn frame_declaration_checks_and_exports_the_first_mode() {
    for args in [
        vec!["fmt", FILE, "--check"],
        vec!["check", FILE],
        vec!["compile", FILE],
    ] {
        let result = run(&args);
        assert!(result.status.success(), "{result:?}");
    }
    let path = std::env::temp_dir().join(format!("frame-{}.csv", std::process::id()));
    let output = run(&["run", FILE, "--json", "--csv", path.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("\"solver\":\"frame\"")
    );
    let text = fs::read_to_string(&path).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(text.lines().count(), 17);
    let row: Vec<f64> = text
        .lines()
        .last()
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(row.len(), 34);
    assert!((row[4] + 1. / 150.).abs() < 1e-11);
    assert!((row[15] + 100000.).abs() < 1e-6);
    assert_eq!(row[22].abs(), 1.);
    assert!(row[29] < row[4]);
    assert!((row[27] - std::f64::consts::PI.powi(2) / 2.).abs() < 1.1e-5);
}

#[test]
fn direct_loads_add_and_invalid_restraints_or_beams_fail() {
    let mut args = [
        "simulate",
        "frame",
        "--node=0,0,0,1,1,1,1,1,1",
        "--node=4,0,0,0,0,0,0,0,0",
        "--beam=0,1,0.01,0.000032,0.000016,0.00004,0,1,0",
        "--load=1,100,0,0,0,0,0",
        "--load=1,100,0,0,0,0,0",
    ];
    let result = run(&args);
    assert!(result.status.success(), "{result:?}");
    let report = String::from_utf8(result.stdout).unwrap();
    assert!(
        report.contains("4.00000000e-7 m") && report.contains("no elastic buckling"),
        "{report}"
    );
    for bad in ["--node=0,0,0,2,1,1,1,1,1", "--node=0,0,0,0,0,0,0,0,0"] {
        args[2] = bad;
        assert!(!run(&args).status.success());
    }
    args[2] = "--node=0,0,0,1,1,1,1,1,1";
    args[4] = "--beam=0,1,0.01,0.000032,0.000016,0.00004,1,0,0";
    assert!(!run(&args).status.success());
}

#[test]
fn frame_source_rejects_invalid_units_ids_and_flags_before_running() {
    let source = include_str!("../../../examples/simulation/frame.phys");
    let bad = std::env::temp_dir().join(format!("frame-bad-{}.phys", std::process::id()));
    for (key, value) in [
        ("0.000032<m⁴>", "0.000032<m²>"),
        ("load: (8", "load: (9"),
        ("beam: (0", "beam: (-1"),
        ("1, 1, 1, 1, 1, 1", "2, 1, 1, 1, 1, 1"),
        ("max_factor: 1000", "max_factor: 0"),
    ] {
        fs::write(&bad, source.replacen(key, value, 1)).unwrap();
        let result = run(&["check", bad.to_str().unwrap()]);
        assert!(!result.status.success(), "{value} should fail");
    }
    fs::remove_file(bad).unwrap();
}
