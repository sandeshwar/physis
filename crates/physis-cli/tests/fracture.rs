//! Ensure the same prescribed failure is available to modules and direct commands.
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulation"))
        .args(args)
        .output()
        .unwrap()
}

fn run(args: &[&str]) -> String {
    let result = invoke(args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

#[test]
fn impact_matches_between_module_and_cli_and_reports_fragments_in_csv() {
    run(&["fmt", "fracture.phys", "--check"]);
    let dest = std::env::temp_dir().join(format!("physis-fracture-{}.csv", std::process::id()));
    let module = run(&["run", "fracture.phys", "--csv", dest.to_str().unwrap()]);
    let csv = fs::read_to_string(&dest).unwrap();
    fs::remove_file(&dest).unwrap();
    let direct = run(&[
        "simulate",
        "collide",
        "--mesh",
        "bar.obj",
        "--mesh-mass",
        "3",
        "--auto-inertia",
        "--sphere=0.45,0,0.7,0.1,1,0,0,-5",
        "--fracture=1,1,0,0,0,2",
        "--gravity",
        "0",
        "--friction",
        "0",
        "--duration",
        "0.35",
        "--frames",
        "210",
    ]);
    assert_eq!(direct, module);
    assert!(module.contains("fracture | body 1 -> bodies 1 and 2"));
    let mut lines = csv.lines();
    assert!(
        lines
            .next()
            .unwrap()
            .ends_with(",mass_kg,fragment_of,fracture_impulse_Ns")
    );
    let mut event_ids = Vec::new();
    let mut count = 0;
    for line in lines {
        let row = line
            .split(',')
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(row.len(), 18);
        if row[16] == 1. {
            assert!((row[15] - 1.5).abs() < 1e-11);
            assert!(row[0] >= 0.1 - 1e-12);
            count += 1;
        } else {
            assert_eq!(row[16], -1.);
        }
        if row[17] != 0. {
            assert!((row[0] - 0.1).abs() < 1e-12);
            assert!((row[17] - 4.785629).abs() < 1e-6);
            event_ids.push(row[1]);
        }
    }
    assert_eq!(event_ids, [1., 2.]);
    assert_eq!(count, 151 * 2);
}

#[test]
fn other_contacts_during_free_fall_do_not_break_the_bar() {
    let report = run(&[
        "simulate",
        "collide",
        "--mesh",
        "bar.obj",
        "--mesh-mass",
        "3",
        "--auto-inertia",
        "--mesh-position=0,0,10",
        "--sphere=5,0,0.1,0.1,1,0,0,0",
        "--floor",
        "0",
        "--fracture=2,1,0,0,0,0.01",
        "--duration",
        "0.5",
    ]);
    assert!(report.contains("fracture | body 2 intact"));
}

#[test]
fn check_rejects_inconsistent_cut_settings_and_run_rejects_missed_geometry() {
    let source = include_str!("../../../examples/simulation/fracture.phys");
    let path = std::env::temp_dir().join(format!("physis-fracture-{}.phys", std::process::id()));
    for invalid in [
        source.replace("auto_inertia: true", "auto_inertia: false"),
        source.replace("2<N*s>", "0<N*s>"),
        source.replace("2<N*s>", "1<N>"),
        source.replace("(1, 1, 0, 0,", "(1, 0, 0, 0,"),
        source.replace("(1, 1, 0, 0,", "(0, 1, 0, 0,"),
        source.replace("frames: 210", "link: (0, 1, 1<m>, 0<N*s>)"),
    ] {
        fs::write(&path, &invalid).unwrap();
        assert!(
            !invoke(&["check", path.to_str().unwrap()]).status.success(),
            "{invalid}"
        );
    }
    fs::remove_file(path).unwrap();
    let out = invoke(&[
        "simulate",
        "collide",
        "--mesh",
        "bar.obj",
        "--mesh-mass",
        "3",
        "--auto-inertia",
        "--fracture=0,1,0,0,4,2",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cut plane"));
}
