//! Parses every ` ```phys ` block in the docs and every example program.
//!
//! Paths are resolved from `CARGO_MANIFEST_DIR` rather than the process working
//! directory so the test behaves the same under `cargo test --workspace` and
//! `cargo test -p physis-cli`.

use std::fs;
use std::path::{Path, PathBuf};

use physis_syntax::parse;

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
