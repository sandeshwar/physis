//! End-to-end rendering of semantic diagnostics with real source spans.

use std::fs;
use std::path::{Path, PathBuf};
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

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

/// Extracts the variant names declared in `DiagnosticKind`.
fn diagnostic_kind_variants(source: &str) -> Vec<String> {
    let mut variants = Vec::new();
    let mut inside = false;
    for line in source.lines() {
        if line.trim_end() == "pub enum DiagnosticKind {" {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if line == "}" {
            break;
        }
        let Some(rest) = line.strip_prefix("    ") else {
            continue;
        };
        let Some(first) = rest.chars().next() else {
            continue;
        };
        if !first.is_ascii_uppercase() {
            continue;
        }
        let name: String = rest
            .chars()
            .take_while(|character| character.is_ascii_alphanumeric() || *character == '_')
            .collect();
        if !name.is_empty() {
            variants.push(name);
        }
    }
    variants
}

#[test]
fn every_diagnostic_kind_is_catalogued() {
    let root = workspace_root();
    let source = fs::read_to_string(root.join("crates/physis-physir/src/check/mod.rs"))
        .expect("read the checker source");
    let variants = diagnostic_kind_variants(&source);
    assert!(
        variants.len() >= 40,
        "expected to find the DiagnosticKind variants, found {variants:?}"
    );

    let doc = fs::read_to_string(root.join("docs/reference/diagnostics.md"))
        .expect("read docs/reference/diagnostics.md");
    let missing: Vec<&String> = variants
        .iter()
        .filter(|variant| !doc.contains(&format!("| `{variant}` |")))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/reference/diagnostics.md is missing DiagnosticKind rows for: {missing:?}"
    );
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
fn check_json_reports_an_example_and_a_seeded_bad_module() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");
    let output = Command::new(EXE)
        .args(["check", "examples/hot_sphere_2d.phys", "--json"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim_end(),
        r#"{"ok":true,"items":12,"diagnostics":[]}"#
    );

    let path = scratch("json");
    fs::write(
        &path,
        "domain Tank : Volume3D<m>\nlaw Broken over Tank {\n    1<m> == 1<s>\n}\n",
    )
    .expect("write the module");
    let output = Command::new(EXE)
        .args(["check", "--json"])
        .arg(&path)
        .output()
        .expect("the physis binary runs");
    let _ = fs::remove_file(&path);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let expected = format!(
        "{{\"ok\":false,\"items\":2,\"diagnostics\":[{{\"severity\":\"error\",\"file\":\"{}\",\"line\":3,\"column\":5,\"message\":\"equation `1<m> == 1<s>` is dimensionally unbalanced\",\"declaration\":\"Broken\"}}]}}",
        path.display()
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim_end(), expected);

    let path = scratch("json-syntax");
    fs::write(&path, "domain Tank : Volume2D<m> [box: (0..1,\n")
        .expect("write the malformed module");
    let output = Command::new(EXE)
        .args(["check", "--json"])
        .arg(&path)
        .output()
        .expect("the physis binary runs");
    let _ = fs::remove_file(&path);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("\"ok\":false,\"items\":0,\"diagnostics\":["),
        "{stdout}"
    );
    assert!(stdout.contains("\"severity\":\"error\""), "{stdout}");
    assert!(stdout.contains("\"declaration\":null"), "{stdout}");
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
