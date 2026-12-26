//! End-to-end rendering of semantic diagnostics with real source spans.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

static NEXT: AtomicU64 = AtomicU64::new(0);

fn scratch(name: &str) -> PathBuf {
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "physis-diagnostics-{name}-{}-{serial}.phys",
        std::process::id()
    ))
}

fn check(path: &PathBuf) -> String {
    let output = Command::new(EXE)
        .arg("check")
        .arg(path)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(1), "expected a failed check");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn checker_diagnostics_print_the_offending_line_and_column() {
    let path = scratch("dimension");
    fs::write(
        &path,
        "domain Tank : Volume3D<m>\nlaw Broken over Tank {\n    1<m> == 1<s>\n}\n",
    )
    .expect("write the module");
    let stderr = check(&path);
    let _ = fs::remove_file(&path);
    let expected = format!(
        "{}:3:5: error: Broken: equation `1<m> == 1<s>` is dimensionally unbalanced",
        path.display()
    );
    assert_eq!(stderr.trim_end(), expected);
}

#[test]
fn a_mismatch_inside_an_expression_points_at_the_offending_term() {
    let path = scratch("expression");
    fs::write(
        &path,
        "material Water {\n    rho0: 1.0<kg/m^3> + 2.0<s>\n}\n",
    )
    .expect("write the module");
    let stderr = check(&path);
    let _ = fs::remove_file(&path);
    let expected = format!(
        "{}:2:11: error: Water: binding `rho0` is dimensionally invalid: cannot combine `kg·m^-3` and `s`",
        path.display()
    );
    assert_eq!(stderr.trim_end(), expected);
}

#[test]
fn a_mismatch_inside_an_equation_points_at_the_offending_term() {
    let path = scratch("equation");
    fs::write(
        &path,
        "domain Tank : Volume3D<m>\nfield T : Scalar<K> @Cell over Tank = 293.15<K>\nlaw Bad over Tank {\n    T == 1<K> + 1<s>\n}\n",
    )
    .expect("write the module");
    let stderr = check(&path);
    let _ = fs::remove_file(&path);
    let expected = format!(
        "{}:4:10: error: Bad: cannot add quantities with dimensions `K` and `s`",
        path.display()
    );
    assert_eq!(stderr.trim_end(), expected);
}

#[test]
fn syntax_errors_keep_their_line_and_column_rendering() {
    let path = scratch("syntax");
    fs::write(&path, "domain Tank : Volume2D<m> [box: (0..1,\n")
        .expect("write the malformed module");
    let stderr = check(&path);
    let _ = fs::remove_file(&path);
    assert!(
        stderr.starts_with(&format!("{}:1:", path.display())),
        "syntax error lost its line:column prefix:\n{stderr}"
    );
    assert!(stderr.contains(": error: "), "{stderr}");
}
