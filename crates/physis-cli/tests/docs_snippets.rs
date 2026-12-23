//! Parses every ` ```phys ` block in the docs and every example program.
//!
//! Paths are resolved from `CARGO_MANIFEST_DIR` rather than the process working
//! directory so the test behaves the same under `cargo test --workspace` and
//! `cargo test -p physis-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use physis_physir::check::check as check_items;
use physis_syntax::parse;

const EXE: &str = env!("CARGO_BIN_EXE_physis");

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

/// Returns `(line number, source)` for each fenced block tagged `phys`.
fn phys_blocks(path: &Path) -> Vec<(usize, String)> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut blocks = Vec::new();
    let mut open: Option<(usize, String)> = None;

    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim_start();
        if let Some(info) = trimmed.strip_prefix("```") {
            match open.take() {
                Some((start, source)) => {
                    blocks.push((start, source));
                }
                None => {
                    let language = info.split_whitespace().next().unwrap_or_default();
                    if language == "phys" {
                        open = Some((line_number, String::new()));
                    }
                }
            }
            continue;
        }
        if let Some((_, source)) = open.as_mut() {
            source.push_str(line);
            source.push('\n');
        }
    }

    assert!(open.is_none(), "{}: unclosed ```phys fence", path.display());
    blocks
}

fn collect_files(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) {
    let entries =
        fs::read_dir(dir).unwrap_or_else(|error| panic!("read {}: {error}", dir.display()));
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            collect_files(&path, extension, out);
        } else if path.extension().is_some_and(|value| value == extension) {
            out.push(path);
        }
    }
}

fn display_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn parse_snippet(path: &Path, line: usize, source: &str) {
    match parse(source) {
        Ok(_) => {}
        Err(errors) => {
            let details: Vec<String> = errors
                .iter()
                .map(|error| {
                    format!(
                        "  bytes {}..{}: {}",
                        error.span.start, error.span.end, error.message
                    )
                })
                .collect();
            panic!(
                "{}:{line}: ```phys block does not parse:\n{}\n--- source ---\n{source}",
                path.display(),
                details.join("\n")
            );
        }
    }
}

#[test]
fn documented_phys_blocks_parse() {
    let root = workspace_root();
    let mut documents = vec![
        root.join("docs/language-reference.md"),
        root.join("docs/grammar.md"),
        root.join("docs/quickstart.md"),
    ];
    collect_files(&root.join("examples"), "md", &mut documents);

    let mut checked = 0;
    for path in documents {
        for (line, source) in phys_blocks(&path) {
            assert!(
                !source.trim().is_empty(),
                "{}:{line}: empty ```phys block",
                path.display()
            );
            parse_snippet(&path, line, &source);
            checked += 1;
        }
    }
    assert!(
        checked >= 10,
        "expected at least 10 documented ```phys blocks, found {checked}"
    );
}

#[test]
fn example_programs_parse() {
    let root = workspace_root();
    let mut examples = Vec::new();
    collect_files(&root.join("examples"), "phys", &mut examples);
    examples.sort();

    assert!(
        examples.len() >= 2,
        "expected the reference examples under examples/, found {}",
        examples.len()
    );

    for path in examples {
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        if let Err(errors) = parse(&source) {
            let details: Vec<String> = errors
                .iter()
                .map(|error| format!("  {}: {}", error.span.start, error.message))
                .collect();
            panic!(
                "{}: example does not parse:\n{}",
                display_path(&root, &path),
                details.join("\n")
            );
        }
    }
}

/// Parses and checks every reference example that the docs claim checks clean.
#[test]
fn example_programs_check_clean() {
    let root = workspace_root();
    for relative in ["examples/hot_sphere_2d.phys", "examples/capillary_o2.phys"] {
        let path = root.join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let items = parse(&source).unwrap_or_else(|errors| {
            panic!("{relative}: parse failed with {} error(s)", errors.len())
        });
        let diagnostics = check_items(&items);
        assert!(
            diagnostics.is_empty(),
            "{relative}: the checker reported {diagnostics:#?}"
        );
    }
}

/// The first ` ```phys ` block in the quickstart must pass the checker, not
/// just the parser.
#[test]
fn quickstart_minimal_program_checks_clean() {
    let path = workspace_root().join("docs/quickstart.md");
    let (line, source) = phys_blocks(&path)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("{}: no ```phys block", path.display()));
    let items = parse(&source)
        .unwrap_or_else(|errors| panic!("{}:{line}: parse failed: {errors:#?}", path.display()));
    let diagnostics = check_items(&items);
    assert!(
        diagnostics.is_empty(),
        "{}:{line}: the checker rejected the quickstart program: {diagnostics:#?}",
        path.display()
    );
}

/// The quickstart's check summaries must match the CLI item counts.
#[test]
fn quickstart_check_summaries_match_cli() {
    let root = workspace_root();
    let quickstart = root.join("docs/quickstart.md");
    let expected = text_block_after(&quickstart, "<!-- quickstart-check-output");
    let expected: Vec<&str> = expected
        .lines()
        .filter(|line| line.starts_with("ok:"))
        .collect();
    let mut actual = Vec::new();
    for relative in ["examples/hot_sphere_2d.phys", "examples/capillary_o2.phys"] {
        let output = Command::new(EXE)
            .args(["check", relative])
            .current_dir(&root)
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{relative}: check failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        actual.push(String::from_utf8_lossy(&output.stdout).trim().to_string());
    }
    assert_eq!(
        actual,
        expected,
        "{}: the quickstart check summaries drifted from the CLI",
        quickstart.display()
    );
}

/// The quickstart's run report must match the CLI, apart from wall-clock time.
#[test]
fn quickstart_run_report_matches_cli() {
    let root = workspace_root();
    let quickstart = root.join("docs/quickstart.md");
    let expected = text_block_after(&quickstart, "<!-- quickstart-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_2d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = format!("{}\n{}", stderr.trim_end(), stdout.trim_end());
    assert_eq!(
        without_elapsed(&actual),
        without_elapsed(&expected),
        "{}: the quickstart report drifted from the CLI",
        quickstart.display()
    );
}

/// Returns the text of the first ` ```text ` block after `marker`.
fn text_block_after(path: &Path, marker: &str) -> String {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let start = text
        .find(marker)
        .unwrap_or_else(|| panic!("{}: missing marker {marker}", path.display()));
    let rest = &text[start..];
    let body = rest
        .find("```text\n")
        .map(|offset| &rest[offset + "```text\n".len()..])
        .unwrap_or_else(|| panic!("{}: no ```text block after {marker}", path.display()));
    let end = body
        .find("\n```")
        .unwrap_or_else(|| panic!("{}: unclosed ```text block", path.display()));
    body[..end].to_string()
}

fn without_elapsed(text: &str) -> String {
    text.lines()
        .filter(|line| !line.starts_with("elapsed:"))
        .collect::<Vec<_>>()
        .join("\n")
}
