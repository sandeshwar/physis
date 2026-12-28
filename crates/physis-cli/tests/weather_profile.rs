//! Resolve profiles from their parent module even when run outside the repo.
use std::{fs, path::Path, process::Command};

#[test]
fn sounding_is_relative_to_the_module_and_initializes_both_geometries() {
    let dir = std::env::temp_dir().join(format!("physis-sounding-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = env!("CARGO_BIN_EXE_physis");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulation/sounding.phys");
    let csv = dir.join("slice.csv");
    for action in ["fmt", "check", "compile", "run"] {
        let mut cmd = Command::new(exe);
        cmd.current_dir(&dir).arg(action).arg(&source);
        if action == "fmt" {
            cmd.arg("--check");
        }
        if action == "run" {
            cmd.args(["--grid", "4", "--csv"]).arg(&csv);
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        if action == "run" {
            let text = String::from_utf8(result.stdout).unwrap();
            assert!(text.contains("no smoke") && !text.contains("NaN"));
        }
    }
    let rows = fs::read_to_string(&csv).unwrap();
    assert_eq!(rows.lines().count(), 1 + 16 * 13);
    let first = rows.lines().nth(1).unwrap().split(',').collect::<Vec<_>>();
    assert_eq!(&first[..5], &["0", "125", "125", "294.75", "0"]);
    let file = dir.join("case.phys");
    fs::write(&file,"experiment weather { profile: \"input.csv\", volume: true, grid: 4, duration: 1<s>, frames: 1 }").unwrap();
    let run = || Command::new(exe).arg("run").arg(&file).output().unwrap();
    assert!(!run().status.success());
    fs::write(
        dir.join("input.csv"),
        "height_m,temperature_K,humidity_fraction\n0,290,1\n1000,290,2",
    )
    .unwrap();
    let bad = run();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("input.csv"));
    fs::copy(source.with_file_name("sounding.csv"), dir.join("input.csv")).unwrap();
    let result = run();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for conflict in [
        "dry: true",
        "temperature: 300<K>",
        "lapse_rate: 0<K/m>",
        "humidity: 0.9",
    ] {
        fs::write(
            &file,
            format!("experiment weather {{ profile: \"input.csv\", {conflict} }}"),
        )
        .unwrap();
        assert!(
            !Command::new(exe)
                .arg("check")
                .arg(&file)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    for name in ["input.csv", "case.phys", "slice.csv"] {
        fs::remove_file(dir.join(name)).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}
