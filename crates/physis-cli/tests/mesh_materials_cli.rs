//! End-to-end `mesh` inspection and `materials list/show` commands.
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fs, path::PathBuf};

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(args)
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The bar example, falling back to the prism/cross solids in the same
/// directory if it is ever moved.
fn simulation_obj() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulation");
    for name in ["bar.obj", "prism.obj", "cross.obj"] {
        let path = dir.join(name);
        if path.is_file() {
            return path;
        }
    }
    panic!("no example OBJ under {}", dir.display());
}

#[test]
fn mesh_reports_triangles_for_obj() {
    let obj = simulation_obj();
    let out = invoke(&["mesh", obj.to_str().expect("example path is UTF-8")]);
    assert!(out.status.success(), "mesh failed: {}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("triangles"), "{report}");
    assert!(report.contains("nodes:"), "{report}");
    assert!(report.contains("signed_volume:"), "{report}");
}

#[test]
fn mesh_rejects_garbage_obj() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "physis-mesh-garbage-{}-{nanos}.obj",
        std::process::id()
    ));
    fs::write(&path, "this is not an obj file\n").unwrap();
    let out = invoke(&["mesh", path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    assert!(!out.status.success(), "garbage OBJ unexpectedly accepted");
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(!stderr(&out).is_empty(), "expected an error on stderr");
}

#[test]
fn materials_list_contains_structural_steel_sorted() {
    let out = invoke(&["materials", "list"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("structural_steel"), "{report}");
    let ids: Vec<&str> = report
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split_whitespace().next().unwrap_or_default())
        .collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted, "materials list is not sorted by id:\n{report}");
}

#[test]
fn materials_show_reports_density() {
    let out = invoke(&["materials", "show", "structural_steel"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("density"), "{report}");
    assert!(report.contains("7850"), "{report}");
}

#[test]
fn materials_show_temperature_out_of_range_errors() {
    // 10000 K is outside every builtin applicable range (steel: 800 K max).
    let out = invoke(&[
        "materials",
        "show",
        "structural_steel",
        "--temperature",
        "10000",
    ]);
    assert!(!out.status.success(), "10000 K unexpectedly accepted");
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("structural_steel"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn materials_show_names_values_not_known_at_a_temperature() {
    let out = invoke(&[
        "materials",
        "show",
        "structural_steel",
        "--temperature",
        "600",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("density: 7850 kg/m^3"), "{report}");
    assert!(report.contains("yield_strength: not known"), "{report}");

    let out = invoke(&["materials", "show", "structural_steel"]);
    let report = stdout(&out);
    assert!(
        report.contains("yield_strength: 355000000 Pa\n  spread: 60000000 Pa"),
        "{report}"
    );
    assert!(report.contains("EN 10025-2"), "{report}");
}

#[test]
fn materials_pair_reports_values_and_names_missing_ones() {
    let out = invoke(&["materials", "pair", "structural_steel", "oak_along_grain"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(
        report.contains("static_friction: 0.4\n  spread: 0.2"),
        "{report}"
    );
    assert!(report.contains("restitution: missing"), "{report}");

    let out = invoke(&["materials", "pair", "structural_steel", "no_such_material"]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("no_such_material"));
}

#[test]
fn materials_show_unknown_id_errors() {
    let out = invoke(&["materials", "show", "no_such_material"]);
    assert!(!out.status.success(), "unknown id unexpectedly accepted");
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
}

#[test]
fn help_and_completions_document_mesh_and_materials() {
    let out = invoke(&["--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let help = stdout(&out);
    assert!(help.contains("mesh"), "{help}");
    assert!(help.contains("materials"), "{help}");

    let out = invoke(&["completions", "bash"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let completions = stdout(&out);
    assert!(completions.contains("mesh"), "bash completions miss mesh");
    assert!(
        completions.contains("materials"),
        "bash completions miss materials"
    );
}
