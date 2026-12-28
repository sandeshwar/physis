use std::{fs, path::Path, process::Command};
fn solve(mesh: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_physis"));
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(["solid", "examples/equations/mesh_heat.phys", mesh]);
    cmd
}

#[test]
fn tetrahedra_preserve_solid_volume_and_forcing_on_refinement() {
    for (file, volume, mean) in [
        ("examples/simulation/wedge.msh", 0.036, 304.2),
        ("examples/simulation/cross.obj", 0.448, 300.2),
    ] {
        for level in ["0", "1", "2"] {
            let out = solve(file).args(["--refine", level]).output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let text = String::from_utf8(out.stdout).unwrap();
            let read = |key: &str| {
                text.split_once(key)
                    .unwrap()
                    .1
                    .split([',', '}'])
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            };
            assert!((read("\"volume_m3\":") - volume).abs() < 1e-13);
            assert!((read("\"mean_si\":") - mean).abs() < 1e-10);
        }
    }
}

#[test]
fn invalid_mesh_is_rejected_before_output_and_existing_files_are_protected() {
    let path = std::env::temp_dir().join(format!("physis-solid-{}.msh", std::process::id()));
    let csv = path.with_extension("csv");
    fs::write(
        &path,
        include_str!("../../../examples/simulation/wedge.msh").replace("3 4 2", "3 5 2"),
    )
    .unwrap();
    let out = solve(path.to_str().unwrap())
        .arg("--csv")
        .arg(&csv)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!csv.exists());
    for success in [true, false] {
        let result = solve("examples/simulation/wedge.msh")
            .arg("--csv")
            .arg(&csv)
            .output()
            .unwrap();
        assert_eq!(result.status.success(), success);
        assert_eq!(fs::read_to_string(&csv).unwrap().lines().count(), 7);
    }
    fs::remove_file(csv).unwrap();
    fs::remove_file(path).unwrap();
}

#[test]
fn nested_shells_cannot_be_meshed_by_a_single_fan() {
    let path = std::env::temp_dir().join(format!("physis-nested-{}.obj", std::process::id()));
    fs::write(
        &path,
        "v .5 .5 .5
v -.5 -.5 .5
v -.5 .5 -.5
v .5 -.5 -.5
v .25 .25 .25
v -.25 -.25 .25
v -.25 .25 -.25
v .25 -.25 -.25
f 1 2 3
f 1 4 2
f 1 3 4
f 2 4 3
f 5 6 7
f 5 8 6
f 5 7 8
f 6 8 7",
    )
    .unwrap();
    let out = solve(path.to_str().unwrap()).output().unwrap();
    fs::remove_file(path).unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("one closed shell"));
}
