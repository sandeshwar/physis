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
