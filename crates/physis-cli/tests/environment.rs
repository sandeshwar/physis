use std::{fs, process::Command};

#[test]
fn environment_cli_exports_synchronized_frames_and_protects_existing_data() {
    let path = std::env::temp_dir().join(format!("physis-environment-{}.csv", std::process::id()));
    let invoke = |seconds: &str| {
        Command::new(env!("CARGO_BIN_EXE_physis"))
            .args([
                "environment",
                "--seconds",
                seconds,
                "--wind",
                "-2",
                "--quake",
                "0",
                "--csv",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    let invalid = invoke("0");
    assert_eq!(invalid.status.code(), Some(2));
    assert!(!path.exists());
    let output = invoke("1");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("\"peak_roof_m\":0,")
    );
    let csv = fs::read_to_string(&path).unwrap();
    for (name, count) in [
        ("terrain", 4225),
        ("aircraft", 11),
        ("fish", 528),
        ("floor", 88),
        ("rock", 132),
        ("orbit", 33),
    ] {
        assert_eq!(
            csv.lines()
                .filter(|l| l.split(',').nth(1) == Some(name))
                .count(),
            count
        );
    }
    assert!(csv.lines().any(|l| l.starts_with("1,cloud,")));
    assert_eq!(invoke("1").status.code(), Some(2));
    assert_eq!(csv, fs::read_to_string(&path).unwrap());
    fs::remove_file(path).unwrap();
}

#[test]
fn accepts_site_inputs_and_rejects_incompatible_records() {
    let dir = std::env::temp_dir().join(format!("physis-site-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let heights = dir.join("terrain.csv");
    let motion = dir.join("samples.txt");
    let row = (0..65)
        .map(|i| if i < 12 { "-15" } else { "20" })
        .collect::<Vec<_>>()
        .join(",");
    fs::write(&heights, format!("{row}\n").repeat(65)).unwrap();
    fs::write(&motion, "# 100 Hz\n0\n1\n0\n").unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_physis"));
    cmd.args(["environment", "--seconds", "1", "--terrain"])
        .arg(&heights)
        .arg("--record")
        .arg(&motion);
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !String::from_utf8(out.stdout)
            .unwrap()
            .contains("\"peak_roof_m\":0,")
    );
    fs::write(&motion, "0\nNaN\n").unwrap();
    assert!(!cmd.output().unwrap().status.success());
    fs::write(&motion, "0\n0\n").unwrap();
    fs::write(&heights, "1,2,3\n").unwrap();
    assert!(!cmd.output().unwrap().status.success());
    fs::remove_dir_all(dir).unwrap();
}
