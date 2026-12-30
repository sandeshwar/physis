//! Parses and checks every ` ```phys ` block in the reference guides and
//! every example program. The guides include README, language reference,
//! grammar, quickstart, architecture, `docs/equations.md` and
//! `docs/simulations.md`; every block in the two equation/simulation guides
//! is also passed through the static checker.
//!
//! Paths are resolved from `CARGO_MANIFEST_DIR` rather than the process working
//! directory so the test behaves the same under `cargo test --workspace` and
//! `cargo test -p physis-cli`.

use std::collections::BTreeSet;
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
        root.join("README.md"),
        root.join("docs/language-reference.md"),
        root.join("docs/grammar.md"),
        root.join("docs/quickstart.md"),
        root.join("docs/architecture.md"),
        root.join("docs/equations.md"),
        root.join("docs/simulations.md"),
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

/// The guide uses a cosine mode on an insulated plate with constant heating.
#[test]
fn equation_guide_heating_converges_to_the_analytic_profile() {
    let blocks = phys_blocks(&workspace_root().join("docs/equations.md"));
    let items = parse(&blocks[0].1).unwrap();
    let max_error = |n| {
        let program = physis_equations::compile(&items, Some(n)).unwrap();
        let result = physis_equations::run(&program, None, |_, _, _| Ok(())).unwrap();
        assert_eq!((result.steps, result.time), (300, 3.0));
        let temperature = &result.values[0];
        let mean = temperature.iter().sum::<f64>() / temperature.len() as f64;
        assert!((mean - 296.0).abs() < 1e-10);
        let pi = std::f64::consts::PI;
        let amplitude = 2.0 * (-0.03 * pi * pi).exp();
        temperature
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let x = ((i % n) as f64 + 0.5) / n as f64;
                (value - 296.0 - amplitude * (pi * x).cos()).abs()
            })
            .fold(0.0_f64, f64::max)
    };
    let coarse = max_error(8);
    let fine = max_error(16);
    assert!(fine < 0.002 && coarse / fine > 3.8, "{coarse} -> {fine}");
}

/// Every ` ```phys ` block in docs/equations.md and docs/simulations.md
/// must pass the static checker, not merely parse. Keep this loop dynamic so
/// a newly added block is covered automatically.
#[test]
fn equation_and_simulation_guide_blocks_check_clean() {
    let root = workspace_root();
    let mut checked = 0;
    for (relative, minimum_blocks) in [("docs/equations.md", 2), ("docs/simulations.md", 1)] {
        let path = root.join(relative);
        let blocks = phys_blocks(&path);
        assert!(
            blocks.len() >= minimum_blocks,
            "{}: expected at least {minimum_blocks} ```phys blocks, found {}",
            path.display(),
            blocks.len()
        );
        for (line, source) in blocks {
            let items = parse(&source)
                .unwrap_or_else(|errors| panic!("{relative}:{line}: parse failed: {errors:#?}"));
            let diagnostics = check_items(&items);
            assert!(
                diagnostics.is_empty(),
                "{relative}:{line}: the checker rejected the illustrated program: {diagnostics:#?}"
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 3,
        "expected at least 3 checked blocks in equations/simulations guides, found {checked}"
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
    for relative in [
        "examples/hot_sphere_2d.phys",
        "examples/tissue_oxygen_2d.phys",
        "examples/capillary_o2.phys",
        "examples/hot_sphere_3d.phys",
        "examples/conduction_2d.phys",
        "examples/soft_block_2d.phys",
        "examples/tissue_oxygen_3d.phys",
        "examples/soft_bar_yield_3d.phys",
        "examples/soft_block_fluid_3d.phys",
        "examples/thermal_phases_2d.phys",
        "examples/thermal_phases_3d.phys",
        "examples/population_growth.phys",
        "examples/equations/exchange_2d.phys",
        "examples/equations/heat_3d.phys",
        "examples/equations/oscillator.phys",
        "examples/equations/scroll_wave_3d.phys",
    ] {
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
    assert_eq!(
        items.len(),
        4,
        "{}:{line}: the quickstart says `ok: 4 items`",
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
    for relative in [
        "examples/hot_sphere_2d.phys",
        "examples/tissue_oxygen_2d.phys",
        "examples/capillary_o2.phys",
        "examples/hot_sphere_3d.phys",
        "examples/conduction_2d.phys",
        "examples/soft_block_2d.phys",
        "examples/tissue_oxygen_3d.phys",
        "examples/soft_bar_yield_3d.phys",
        "examples/soft_block_fluid_3d.phys",
        "examples/thermal_phases_2d.phys",
        "examples/thermal_phases_3d.phys",
    ] {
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

/// The quickstart's 3D stable lines must match the 3D conduction run.
#[test]
fn quickstart_3d_run_report_matches_cli() {
    let root = workspace_root();
    let quickstart = root.join("docs/quickstart.md");
    let expected = text_block_after(&quickstart, "<!-- quickstart-3d-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/quickstart.md 3D run");

    let expected = text_block_after(&quickstart, "<!-- quickstart-3d-coupled-run-output");
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_3d.phys",
            "--grid",
            "32",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D coupled run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/quickstart.md 3D coupled run");

    let expected = text_block_after(&quickstart, "<!-- quickstart-3d-tissue-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D tissue run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/quickstart.md 3D tissue run");

    let expected = text_block_after(&quickstart, "<!-- quickstart-amr-run-output");
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--amr",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "AMR run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/quickstart.md AMR run");
}

/// Every documented `check <path>` command must print the `ok:` line below it.
#[test]
fn documented_check_commands_match_cli() {
    let root = workspace_root();
    let documents = [
        root.join("README.md"),
        root.join("docs/language-reference.md"),
        root.join("docs/quickstart.md"),
        root.join("docs/architecture.md"),
        root.join("examples/README.md"),
    ];
    let mut verified = 0;

    for path in documents {
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let Some(relative) = check_command_path(line) else {
                continue;
            };
            // Illustrative error snippets point at files that do not exist, and
            // `minimal.phys` is created by the reader. The real examples are
            // the ones this test can run.
            if !root.join(relative).is_file() {
                continue;
            }
            let expected = lines[index + 1..]
                .iter()
                .map(|candidate| candidate.trim())
                .find(|candidate| !candidate.is_empty() && !candidate.starts_with("```"))
                .unwrap_or_else(|| {
                    panic!(
                        "{}:{}: no `ok:` line after `check {relative}`",
                        path.display(),
                        index + 1
                    )
                });
            assert!(
                expected.starts_with("ok:"),
                "{}:{}: expected an `ok:` line after `check {relative}`, found `{expected}`",
                path.display(),
                index + 1
            );

            let output = Command::new(EXE)
                .args(["check", relative])
                .current_dir(&root)
                .output()
                .expect("the physis binary runs");
            assert_eq!(
                output.status.code(),
                Some(0),
                "{}:{}: `check {relative}` failed:\n{}",
                path.display(),
                index + 1,
                String::from_utf8_lossy(&output.stderr)
            );
            let actual = String::from_utf8_lossy(&output.stdout).trim().to_string();
            assert_eq!(
                actual,
                expected,
                "{}:{}: the documented check output for {relative} drifted",
                path.display(),
                index + 1
            );
            verified += 1;
        }
    }

    assert!(
        verified >= 9,
        "expected the docs to document at least 9 runnable example checks, found {verified}"
    );
}

/// The examples README pins the stable lines of the runnable programs and
/// the status of the 3D program that only checks.
#[test]
fn examples_readme_run_outputs_match_cli() {
    let root = workspace_root();
    let readme = root.join("examples/README.md");

    let expected = text_block_after(&readme, "<!-- examples-thermal-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_2d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "thermal run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "examples/README.md thermal run");

    let expected = text_block_after(&readme, "<!-- examples-reaction-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_2d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "reaction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "examples/README.md reaction run");

    let expected = text_block_after(&readme, "<!-- examples-3d-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "examples/README.md 3D run");

    let expected = text_block_after(&readme, "<!-- examples-3d-capillary-run-output");
    let error_line = expected
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("error:"))
        .expect("examples/README.md: the capillary block documents an error line");
    let output = Command::new(EXE)
        .args(["run", "examples/capillary_o2.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "the SoftVolume3D example should be rejected by lowering"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(error_line),
        "examples/README.md: documented error `{error_line}` is missing from:\n{stderr}"
    );

    let expected = text_block_after(&readme, "<!-- examples-3d-tissue-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D tissue run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "examples/README.md 3D tissue run");

    let expected = text_block_after(&readme, "<!-- examples-amr-run-output");
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--amr",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "AMR run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "examples/README.md AMR run");
}

/// The architecture page pins the coupled, reaction and 3D reports, and the
/// `SoftVolume3D` lowering error.
#[test]
fn architecture_outputs_match_cli() {
    let root = workspace_root();
    let page = root.join("docs/architecture.md");

    let expected = text_block_after(&page, "<!-- architecture-flow-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_2d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "coupled run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md coupled run");

    let expected = text_block_after(&page, "<!-- architecture-reaction-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_2d.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "reaction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md reaction run");

    let expected = text_block_after(&page, "<!-- architecture-3d-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md 3D run");

    let expected = text_block_after(&page, "<!-- architecture-3d-coupled-run-output");
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_3d.phys",
            "--grid",
            "32",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D coupled run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md 3D coupled run");

    let expected = text_block_after(&page, "<!-- architecture-3d-tissue-run-output");
    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D tissue run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md 3D tissue run");

    let expected = text_block_after(&page, "<!-- architecture-amr-run-output");
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--amr",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "AMR run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert_lines_present(&actual, &expected, "docs/architecture.md AMR run");

    let output = Command::new(EXE)
        .args(["run", "examples/capillary_o2.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "the SoftVolume3D example should be rejected by lowering"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("domain type `SoftVolume3D` is not supported yet (only `Volume2D`)"),
        "docs/architecture.md: the SoftVolume3D error changed:\n{stderr}"
    );
}

/// The quickstart claims about `--steps`, `--grid`, `--json`, and an explicit
/// GPU request on a reaction module.
#[test]
fn documented_run_flags_match_cli() {
    let root = workspace_root();

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_2d.phys",
            "--backend",
            "cpu",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("steps: 1"),
        "--steps 1 should report one step"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_2d.phys",
            "--backend",
            "cpu",
            "--grid",
            "48",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("grid: 48 x 48 cells"),
        "--grid 48 should override the adaptive grid"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_2d.phys",
            "--backend",
            "cpu",
            "--steps",
            "1",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    let json = String::from_utf8_lossy(&output.stdout);
    assert!(
        json.starts_with("{\n"),
        "--json should print one JSON object"
    );
    assert!(json.contains("\"backend\": \"cpu\""));
    assert!(json.contains("\"grid\": {\"nx\": 80, \"ny\": 80, \"dx\": 0.025}"));
    assert!(
        json.contains("\"operator_split\":"),
        "the coupled JSON report should carry the operator split"
    );

    let output = Command::new(EXE)
        .args(["run", "examples/tissue_oxygen_2d.phys", "--backend", "gpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let quickstart = root.join("docs/quickstart.md");
    let expected = text_block_after(&quickstart, "<!-- quickstart-reaction-gpu-note");
    assert_lines_present(
        &stderr,
        &expected,
        "docs/quickstart.md small-grid reaction GPU note",
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_2d.phys",
            "--backend",
            "cpu",
            "--grid",
            "32",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("grid: 32 x 32 cells"),
        "--grid 32 should override the reaction path's adaptive grid"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_2d.phys",
            "--spatial",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "--spatial must reject a 2D reaction module"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--spatial only supports the 3D spatial reaction solver"),
        "--spatial should name the supported path"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_3d.phys",
            "--spatial",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D tissue example should run with --spatial:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("backend: cpu (spatial 3D)"),
        "--spatial should report the spatial 3D backend"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_2d.phys",
            "--spatial-tau",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "--spatial-tau must reject a 2D reaction module"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--spatial-tau only supports the 3D spatial reaction solver"),
        "--spatial-tau should name the supported path"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_2d.phys",
            "--spatial-exact",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "--spatial-exact must reject a 2D reaction module"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--spatial-exact only supports the 3D spatial reaction solver"),
        "--spatial-exact should name the flag the user passed"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_3d.phys",
            "--amr",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D conduction path should run with --amr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("backend: cpu (amr)"),
        "--amr should report the adaptive backend on the 3D conduction path"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_3d.phys",
            "--grid",
            "32",
            "--amr",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "--amr must reject a 3D coupled module"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--amr only supports the 2D and 3D conduction thermal paths"),
        "--amr should name the supported path"
    );

    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--tiles",
            "4",
            "4",
            "4",
            "--steps",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(2),
        "--tiles must reject three counts on a 2D module"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--tiles takes two brick counts"),
        "--tiles should state the 2D arity"
    );
}

// Keep the published Metal snapshot exact. Other adapters may contract
// floating-point operations differently, so check the same physical observables
// with tolerances while keeping grid, time, backend and notes exact.
fn assert_gpu_lines(device: &physis_gpu::Device, actual: &str, expected: &str, context: &str) {
    let backend = format!("backend: gpu ({})", device.info().backend).to_lowercase();
    if backend == "backend: gpu (metal)" {
        return assert_lines_present(actual, expected, context);
    }
    for line in expected.lines().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(suffix) = line.strip_prefix("backend: gpu (metal)") {
            assert_lines_present(actual, &format!("{backend}{suffix}"), context);
            continue;
        }
        let (key, reference) = line.split_once(": ").expect("labelled GPU report line");
        let prefix = format!("{key}: ");
        let value = actual
            .lines()
            .find_map(|s| s.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("{context}: missing {key} in {actual}"));
        let first = |s: &str| s.split_whitespace().next().unwrap().parse::<f64>().unwrap();
        match key {
            "energy drift" => {
                let relative = value
                    .split_once("(relative ")
                    .unwrap()
                    .1
                    .trim_end_matches(')')
                    .parse::<f64>()
                    .unwrap();
                assert!(
                    first(value).is_finite() && relative.abs() < 1e-9,
                    "{context}: {line}, got {value}"
                );
            }
            "pressure CG iterations per step" => {
                let (mean, max) = value
                    .strip_prefix("mean ")
                    .unwrap()
                    .split_once(", max ")
                    .unwrap();
                assert!(
                    first(mean) > 0.0 && first(mean) <= first(max) && first(max) <= 24.0,
                    "{context}: {value}"
                );
            }
            "max |div v| after projection" => {
                assert!(first(value).abs() < 1e-10, "{context}: {value}")
            }
            "max CFL"
            | "max velocity"
            | "mean upward velocity above sphere"
            | "peak upward velocity above sphere"
            | "return flow at the column edge"
            | "sphere mean temperature"
            | "water mean temperature" => {
                let target = first(reference);
                assert!(
                    (first(value) - target).abs() <= 1e-6 * target.abs(),
                    "{context}: {line}, got {value}"
                );
            }
            _ => assert_lines_present(actual, line, context),
        }
    }
}

/// The GPU coupled run's pinned lines in README, quickstart, examples and
/// architecture. Adapter-dependent numbers skip cleanly when no adaptor exists.
#[test]
fn gpu_coupled_run_outputs_match_cli() {
    let Ok(device) = physis_gpu::Device::new() else {
        eprintln!("skipping gpu_coupled_run_outputs_match_cli: no GPU adapter");
        return;
    };

    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_2d.phys", "--backend", "gpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "GPU coupled run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("continues on the CPU backend"),
        "the coupled run must not fall back to the CPU:\n{stderr}"
    );
    let actual = format!(
        "{}\n{}",
        stderr.trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("README.md", "<!-- readme-gpu-run-output"),
        ("docs/quickstart.md", "<!-- quickstart-gpu-run-output"),
        ("examples/README.md", "<!-- examples-gpu-run-output"),
        ("docs/architecture.md", "<!-- architecture-gpu-run-output"),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_gpu_lines(&device, &actual, &expected, path);
    }
}

/// The 3D GPU thermal run's pinned lines in README, quickstart, examples and
/// architecture. Adapter-dependent numbers skip cleanly when no adapter exists.
#[test]
fn gpu_3d_thermal_run_outputs_match_cli() {
    let Ok(device) = physis_gpu::Device::new() else {
        eprintln!("skipping gpu_3d_thermal_run_outputs_match_cli: no GPU adapter");
        return;
    };

    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/hot_sphere_3d.phys", "--backend", "gpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D GPU run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("the 3D thermal step runs on the device"),
        "the 3D GPU run must name the device transport:\n{stderr}"
    );
    let actual = format!(
        "{}\n{}",
        stderr.trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("README.md", "<!-- readme-3d-gpu-run-output"),
        ("docs/quickstart.md", "<!-- quickstart-3d-gpu-run-output"),
        ("examples/README.md", "<!-- examples-3d-gpu-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-3d-gpu-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_gpu_lines(&device, &actual, &expected, path);
    }

    if let Err(err) = physis_gpu::PressureProjection3D::check_limits(&device) {
        eprintln!("skipping 3D projection snapshot: {err}");
        return;
    }
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/hot_sphere_3d.phys",
            "--grid",
            "32",
            "--backend",
            "gpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D coupled GPU run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );
    let expected = text_block_after(
        &root.join("docs/quickstart.md"),
        "<!-- quickstart-3d-coupled-gpu-run-output",
    );
    assert_gpu_lines(
        &device,
        &actual,
        &expected,
        "docs/quickstart.md 3D coupled GPU run",
    );
}

/// The tiled conduction run's stable lines, pinned in the quickstart, the
/// examples README and the architecture page.
#[test]
fn tiled_conduction_run_matches_cli() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--tiles",
            "4",
            "4",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "tiled conduction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("docs/quickstart.md", "<!-- quickstart-tiled-run-output"),
        ("examples/README.md", "<!-- examples-tiled-run-output"),
        ("docs/architecture.md", "<!-- architecture-tiled-run-output"),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_lines_present(&actual, &expected, path);
    }
}

/// The 2D tiled GPU conduction run's stable lines, pinned in the quickstart
/// and the architecture page. Adapter-dependent, so it skips cleanly when no
/// adaptor exists.
#[test]
fn tiled_gpu_conduction_run_matches_cli() {
    let Ok(device) = physis_gpu::Device::new() else {
        eprintln!("skipping tiled_gpu_conduction_run_matches_cli: no GPU adapter");
        return;
    };
    let root = workspace_root();
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/conduction_2d.phys",
            "--tiles",
            "4",
            "4",
            "--backend",
            "gpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "tiled GPU conduction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("docs/quickstart.md", "<!-- quickstart-tiled-gpu-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-tiled-gpu-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_gpu_lines(&device, &actual, &expected, path);
    }
}

/// The tiled and adaptive benchmark layouts at the documented sizes, pinned in
/// `docs/benchmarks.md`. Adapter-dependent, so it skips cleanly when no adapter
/// exists.
#[test]
fn gpu_tiled_and_adaptive_benchmark_layouts_match_cli() {
    if physis_gpu::Device::new().is_err() {
        eprintln!("skipping gpu_tiled_and_adaptive_benchmark_layouts_match_cli: no GPU adapter");
        return;
    }
    let root = workspace_root();
    let run = |args: &[&str]| {
        let output = Command::new(EXE)
            .args(args)
            .current_dir(&root)
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            output.status.code(),
            Some(0),
            "`physis {}` failed:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stderr).trim_end(),
            String::from_utf8_lossy(&output.stdout).trim_end()
        )
    };

    let report = run(&[
        "run",
        "examples/conduction_2d.phys",
        "--grid",
        "512",
        "--steps",
        "3",
        "--tiles",
        "4",
        "4",
        "--backend",
        "gpu",
    ]);
    for expected in [
        "grid: 512 x 512 cells (0.003125 m per cell)",
        "backend: gpu (",
        "steps: 3",
        "bricks: 16 (4 x 4 of 128 x 128 cells)",
        "dispatches per step: 6",
    ] {
        assert!(
            report.contains(expected),
            "the 2D tiled GPU benchmark report is missing `{expected}`:\n{report}"
        );
    }
    assert!(
        report.lines().any(|line| line.ends_with("(tiled)")),
        "the 2D tiled GPU benchmark must report the tiled backend:\n{report}"
    );

    let report = run(&[
        "run",
        "examples/conduction_2d.phys",
        "--grid",
        "512",
        "--steps",
        "3",
        "--amr",
        "--backend",
        "gpu",
    ]);
    for expected in [
        "grid: 512 x 512 cells (0.003125 m per cell)",
        "backend: gpu (",
        "steps: 3",
        "amr bricks: 4156 (64 x 64 base bricks, up to level 1)",
        "amr splits: 20",
        "amr merges: 0",
        "amr cells per level: [260864, 5120]",
    ] {
        assert!(
            report.contains(expected),
            "the 2D adaptive GPU benchmark report is missing `{expected}`:\n{report}"
        );
    }
    assert!(
        report.lines().any(|line| line.ends_with("(amr)")),
        "the 2D adaptive GPU benchmark must report the adaptive backend:\n{report}"
    );

    let report = run(&[
        "run",
        "examples/hot_sphere_3d.phys",
        "--steps",
        "2",
        "--tiles",
        "2",
        "2",
        "2",
        "--backend",
        "gpu",
    ]);
    for expected in [
        "grid: 80 x 80 x 80 cells (0.025 m per cell)",
        "backend: gpu (",
        "steps: 2",
        "bricks: 8 (2 x 2 x 2 of 40 x 40 x 40 cells)",
        "dispatches per step: 5",
    ] {
        assert!(
            report.contains(expected),
            "the 3D tiled GPU benchmark report is missing `{expected}`:\n{report}"
        );
    }
    assert!(
        report.lines().any(|line| line.ends_with("(tiled)")),
        "the 3D tiled GPU benchmark must report the tiled backend:\n{report}"
    );

    let report = run(&[
        "run",
        "examples/hot_sphere_3d.phys",
        "--steps",
        "2",
        "--amr",
        "--backend",
        "gpu",
    ]);
    for expected in [
        "grid: 80 x 80 x 80 cells (0.025 m per cell)",
        "backend: gpu (",
        "steps: 2",
        "amr bricks: 1056 (10 x 10 x 10 base bricks, up to level 1)",
        "amr splits: 8",
        "amr merges: 0",
        "amr cells per level: [507904, 32768]",
    ] {
        assert!(
            report.contains(expected),
            "the 3D adaptive GPU benchmark report is missing `{expected}`:\n{report}"
        );
    }
    assert!(
        report.lines().any(|line| line.ends_with("(amr)")),
        "the 3D adaptive GPU benchmark must report the adaptive backend:\n{report}"
    );
}

/// The MPM soft-body run's stable lines, pinned in the quickstart, the
/// examples README and the architecture page.
#[test]
fn mpm_soft_block_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/soft_block_2d.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "MPM run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("docs/quickstart.md", "<!-- quickstart-mpm-run-output"),
        ("examples/README.md", "<!-- examples-mpm-run-output"),
        ("docs/architecture.md", "<!-- architecture-mpm-run-output"),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_mpm_lines(&actual, &expected, path);
    }
}

/// The MPM soft-bar run's stable lines, pinned in the quickstart, the examples
/// README and the architecture page.
#[test]
fn mpm_soft_bar_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/soft_bar_yield_3d.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "MPM soft-bar run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("docs/quickstart.md", "<!-- quickstart-mpm-bar-run-output"),
        ("examples/README.md", "<!-- examples-mpm-bar-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-mpm-bar-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_mpm_lines(&actual, &expected, path);
    }
}

/// The coupled MPM soft-block run's stable lines, pinned in the quickstart,
/// the examples README and the architecture page.
#[test]
fn mpm_soft_block_fluid_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/soft_block_fluid_3d.phys"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "coupled MPM run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("docs/quickstart.md", "<!-- quickstart-mpm-fluid-run-output"),
        ("examples/README.md", "<!-- examples-mpm-fluid-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-mpm-fluid-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_mpm_lines(&actual, &expected, path);
    }
}

/// The language-feature conduction run's stable lines, pinned in the README,
/// the quickstart, the examples README and the architecture page.
#[test]
fn phases_conduction_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/thermal_phases_2d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "language-feature conduction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("README.md", "<!-- readme-phases-run-output"),
        ("docs/quickstart.md", "<!-- quickstart-phases-run-output"),
        ("examples/README.md", "<!-- examples-phases-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-phases-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_lines_present(&actual, &expected, path);
    }
}

/// The 3D language-feature conduction run's stable lines, pinned in the
/// README, the quickstart, the examples README and the architecture page.
#[test]
fn phases_conduction_3d_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args(["run", "examples/thermal_phases_3d.phys", "--backend", "cpu"])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D language-feature conduction run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        ("README.md", "<!-- readme-phases-3d-run-output"),
        ("docs/quickstart.md", "<!-- quickstart-phases-3d-run-output"),
        ("examples/README.md", "<!-- examples-phases-3d-run-output"),
        (
            "docs/architecture.md",
            "<!-- architecture-phases-3d-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_lines_present(&actual, &expected, path);
    }
}

/// The 3D tissue `--spatial-tau` run's stable lines, pinned in the quickstart,
/// the examples README and the architecture page.
#[test]
fn spatial_tau_run_matches_docs() {
    let root = workspace_root();
    let output = Command::new(EXE)
        .args([
            "run",
            "examples/tissue_oxygen_3d.phys",
            "--spatial-tau",
            "--backend",
            "cpu",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "3D tau-leap run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr).trim_end(),
        String::from_utf8_lossy(&output.stdout).trim_end()
    );

    for (path, marker) in [
        (
            "docs/quickstart.md",
            "<!-- quickstart-3d-tissue-tau-run-output",
        ),
        (
            "examples/README.md",
            "<!-- examples-3d-tissue-tau-run-output",
        ),
        (
            "docs/architecture.md",
            "<!-- architecture-3d-tissue-tau-run-output",
        ),
    ] {
        let expected = text_block_after(&root.join(path), marker);
        assert_lines_present(&actual, &expected, path);
    }
}

/// `--tiles` rejects coupled and reaction modules with the error lines
/// pinned in the architecture page.
#[test]
fn tiled_rejections_match_docs() {
    let root = workspace_root();
    let expected = text_block_after(
        &root.join("docs/architecture.md"),
        "<!-- architecture-tiled-rejection-output",
    );
    let lines: Vec<&str> = expected
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("error:"))
        .collect();
    assert_eq!(
        lines.len(),
        3,
        "the architecture page pins three --tiles rejections:\n{expected}"
    );

    for (relative, arguments, expected_line) in [
        (
            "examples/hot_sphere_2d.phys",
            vec!["--tiles", "2", "2", "--steps", "1"],
            lines[0],
        ),
        (
            "examples/hot_sphere_3d.phys",
            vec!["--grid", "32", "--tiles", "2", "2", "2", "--steps", "1"],
            lines[1],
        ),
        (
            "examples/tissue_oxygen_2d.phys",
            vec!["--tiles", "2", "2", "--steps", "1"],
            lines[2],
        ),
    ] {
        let output = Command::new(EXE)
            .args(["run", relative])
            .args(&arguments)
            .current_dir(&root)
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            output.status.code(),
            Some(2),
            "{relative}: --tiles must reject the module:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_line),
            "{relative}: documented error `{expected_line}` is missing from:\n{stderr}"
        );
    }
}

const SURROGATE_ADVECTION_2D: &str = r#"domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0.032, 0)<m/s>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Circle2D(radius: 0.125<m>), pos: (0.5, 0.5)<m>,
    vel: (0, 0)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateAdvection for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.3)
}
"#;

const SURROGATE_TAYLOR_GREEN_3D: &str = r#"domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = taylor_green(0.05<m/s>)
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Sphere3D(radius: 0.125<m>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidMomentum(m: Fluid) over Tank \ Sphere conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * ∇v
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateCoupled for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.6006061769548886)
}
"#;

/// The surrogate reference pins the report lines of a 2D advection run and a
/// 3D Taylor–Green run.
#[test]
fn surrogate_reference_reports_match_cli() {
    let root = workspace_root();
    let page = root.join("docs/reference/surrogate.md");

    let advection = temp_phys(
        &root,
        "surrogate-reference-advection-2d",
        SURROGATE_ADVECTION_2D,
    );
    let output = Command::new(EXE)
        .args([
            "run",
            advection.to_str().expect("utf-8 temp path"),
            "--grid",
            "32",
            "--backend",
            "cpu",
            "--steps",
            "200",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 2D advection surrogate run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let expected = text_block_after(&page, "<!-- surrogate-advection-output");
    assert_lines_present(
        &actual,
        &expected,
        "docs/reference/surrogate.md 2D advection",
    );

    let taylor_green = temp_phys(
        &root,
        "surrogate-reference-taylor-green-3d",
        SURROGATE_TAYLOR_GREEN_3D,
    );
    let output = Command::new(EXE)
        .args([
            "run",
            taylor_green.to_str().expect("utf-8 temp path"),
            "--grid",
            "16",
            "--backend",
            "cpu",
            "--steps",
            "10",
        ])
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the 3D Taylor–Green surrogate run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let expected = text_block_after(&page, "<!-- surrogate-taylor-green-output");
    assert_lines_present(
        &actual,
        &expected,
        "docs/reference/surrogate.md 3D Taylor–Green",
    );
}

fn check_command_path(line: &str) -> Option<&str> {
    let command = line.trim().strip_prefix("$ ").unwrap_or(line.trim());
    let mut after_check = false;
    for token in command.split_whitespace() {
        if after_check {
            return token.ends_with(".phys").then_some(token);
        }
        if token == "check" {
            after_check = true;
        }
    }
    None
}

// Different targets round the final digits of MPM stresses and centre-of-mass
// velocities differently. Keep labels, units, integer counts and punctuation exact.
fn mpm_line_matches(actual: &str, expected: &str) -> bool {
    let parts = |c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | '%');
    let mut tokens = actual.split_inclusive(parts);
    for token in expected.split_inclusive(parts) {
        let Some(found) = tokens.next() else {
            return false;
        };
        if found == token {
            continue;
        }
        let a = found.trim_end_matches(parts);
        let b = token.trim_end_matches(parts);
        if !b.contains('.') || found[a.len()..] != token[b.len()..] {
            return false;
        }
        let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) else {
            return false;
        };
        if !x.is_finite() || (x - y).abs() > 1e-16 + 1e-12 * y.abs() {
            return false;
        }
    }
    tokens.next().is_none()
}

fn assert_mpm_lines(actual: &str, expected: &str, context: &str) {
    for line in expected.lines().map(str::trim).filter(|s| !s.is_empty()) {
        assert!(
            actual.lines().any(|s| mpm_line_matches(s.trim(), line)),
            "{context}: documented MPM line `{line}` is missing from:\n{actual}"
        );
    }
}

#[test]
fn mpm_snapshots_allow_only_roundoff() {
    assert!(mpm_line_matches(
        "v: (-1e-29, 0.09999999999999999) m/s",
        "v: (0.0, 0.1) m/s"
    ));
    for wrong in [
        "v: 1.000001 m/s",
        "v: NaN m/s",
        "v: 1.0 m",
        "v: 1.0 m/s extra",
    ] {
        assert!(!mpm_line_matches(wrong, "v: 1.0 m/s"));
    }
    assert!(!mpm_line_matches("steps: 31", "steps: 30"));
}

fn assert_lines_present(actual: &str, expected: &str, context: &str) {
    for line in expected
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        assert!(
            actual.lines().any(|candidate| candidate.trim() == line),
            "{context}: documented line `{line}` is missing from:\n{actual}"
        );
    }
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

/// Runs the examples with `--json`, parses the output and checks the keys
/// against the tables in `docs/reference/json.md`.
#[test]
fn json_reports_match_the_documented_shape() {
    let root = workspace_root();
    let docs = fs::read_to_string(root.join("docs/reference/json.md"))
        .expect("read docs/reference/json.md");

    let cases: [(&str, &[&str], &[&str]); 8] = [
        (
            "thermal",
            &[
                "run",
                "examples/conduction_2d.phys",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "thermal"],
        ),
        (
            "flow",
            &[
                "run",
                "examples/hot_sphere_2d.phys",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "flow"],
        ),
        (
            "thermal 3D",
            &[
                "run",
                "examples/hot_sphere_3d.phys",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "thermal3d"],
        ),
        (
            "flow 3D",
            &[
                "run",
                "examples/hot_sphere_3d.phys",
                "--grid",
                "32",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "flow3d"],
        ),
        (
            "reaction",
            &[
                "run",
                "examples/tissue_oxygen_2d.phys",
                "--grid",
                "16",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "reaction"],
        ),
        (
            "reaction 3D",
            &[
                "run",
                "examples/tissue_oxygen_3d.phys",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "reaction3d"],
        ),
        (
            "MPM",
            &[
                "run",
                "examples/soft_block_2d.phys",
                "--steps",
                "1",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "mpm"],
        ),
        (
            "population",
            &[
                "run",
                "examples/population_growth.phys",
                "--backend",
                "cpu",
                "--json",
            ],
            &["common", "population"],
        ),
    ];

    for (label, arguments, sections) in cases {
        check_json_report(&root, label, arguments, sections, &docs);
    }

    let channel = temp_phys(
        &root,
        "channel",
        r#"domain Channel : Volume2D<m> [box: (0..2, 0..1), adaptive: 1cm..5cm, inflow: 0.1<m/s>]

material Water {
    rho0: 1000.0<kg/m³>, mu: 10.0<Pa*s>
}

field v : Vector<m/s> @Edge over Channel = (0.1, 0)<m/s>
field p : Scalar<Pa> @Cell over Channel = 0<Pa>

law ChannelMomentum(m: Water) over Channel conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

solve ChannelFlow for 30.0<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#,
    );
    check_json_report(
        &root,
        "channel",
        &[
            "run",
            channel.to_str().expect("utf-8 temp path"),
            "--steps",
            "1",
            "--backend",
            "cpu",
            "--json",
        ],
        &["common", "channel"],
        &docs,
    );

    let surrogate = temp_phys(
        &root,
        "surrogate",
        r#"domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Circle2D(radius: 0.125<m>), pos: (0.5, 0.5)<m>,
    vel: (0, 0)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateConduction for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.8)
}
"#,
    );
    check_json_report(
        &root,
        "surrogate",
        &[
            "run",
            surrogate.to_str().expect("utf-8 temp path"),
            "--grid",
            "32",
            "--steps",
            "2",
            "--backend",
            "cpu",
            "--json",
        ],
        &["common", "thermal", "surrogate"],
        &docs,
    );

    let taylor_green = temp_phys(&root, "surrogate-taylor-green", TAYLOR_GREEN_SURROGATE);
    let report = check_json_report(
        &root,
        "taylor-green surrogate",
        &[
            "run",
            taylor_green.to_str().expect("utf-8 temp path"),
            "--grid",
            "16",
            "--steps",
            "1",
            "--backend",
            "cpu",
            "--json",
        ],
        &["common", "flow3d", "surrogate"],
        &docs,
    );
    let JsonValue::Object(map) = &report else {
        panic!("taylor-green surrogate: the JSON report is not an object");
    };
    assert_eq!(
        map.get("surrogate_regime"),
        Some(&JsonValue::String("taylor_green3d".to_owned())),
        "taylor-green surrogate: the report must carry the documented regime key"
    );

    let clean_check = ["check", "examples/hot_sphere_2d.phys", "--json"];
    check_json_report(&root, "check", &clean_check, &["check"], &docs);

    let broken_check = temp_phys(
        &root,
        "check-broken",
        "domain Tank : Volume3D<m>\nlaw Broken over Tank {\n    1<m> == 1<s>\n}\n",
    );
    let output = Command::new(EXE)
        .args(["check", "--json"])
        .arg(&broken_check)
        .current_dir(&root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(output.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report = parse_json(&stdout).unwrap_or_else(|error| {
        panic!("check: stdout is not valid JSON ({error}):\n{stdout}");
    });
    let JsonValue::Object(map) = &report else {
        panic!("check: the JSON report is not an object:\n{stdout}");
    };
    let (_, documented) = documented_json_keys(&docs, "check");
    for key in map.keys() {
        assert!(
            documented.contains(key),
            "check: JSON field `{key}` is not documented in docs/reference/json.md:\n{stdout}"
        );
    }
    let Some(JsonValue::Array(diagnostics)) = map.get("diagnostics") else {
        panic!("check: `diagnostics` is not an array:\n{stdout}");
    };
    let Some(JsonValue::Object(diagnostic)) = diagnostics.first() else {
        panic!("check: `diagnostics` is empty:\n{stdout}");
    };
    for key in [
        "severity",
        "file",
        "line",
        "column",
        "message",
        "declaration",
    ] {
        assert!(
            diagnostic.contains_key(key),
            "check: diagnostic field `{key}` is missing:\n{stdout}"
        );
    }
    for key in diagnostic.keys() {
        assert!(
            documented.contains(key),
            "check: diagnostic field `{key}` is not documented in docs/reference/json.md:\n{stdout}"
        );
    }
}

/// A 16³ coupled case whose Taylor–Green seed selects the non-uniform 3D
/// surrogate regime.
const TAYLOR_GREEN_SURROGATE: &str = r#"domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), adaptive: 1mm..1m]

material Fluid {
    rho0: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>,
    mu: 1.0e-3<Pa*s>, beta: 0.0<1/K>, T_ref: 1.0<K>
}

material Solid {
    rho: 1.0<kg/m³>, cp: 1.0<J/(kg*K)>, k: 1.0e-3<W/(m*K)>
}

field v : Vector<m/s> @Edge over Tank = taylor_green(0.05<m/s>)
field p : Scalar<Pa> @Cell over Tank = 101325.0<Pa>
field T : Scalar<K> @Cell over Tank = 1.0<K>

body Sphere : RigidBody<Solid> {
    shape: Sphere3D(radius: 0.125<m>), pos: (0.5, 0.5, 0.5)<m>,
    vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,
    field T_s : Scalar<K> @Cell over self = 1.0<K>
}

law FluidMomentum(m: Fluid) over Tank \ Sphere conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * ∇v
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

law FluidThermal(m: Fluid) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}

law SolidThermal(m: Solid) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}

couple FluidSolid on S = ∂(Tank ∩ Sphere) {
    T|_S == Sphere.T_s|_S
    (-Fluid.k * ∇T · n_out)|_S == (-Solid.k * ∇Sphere.T_s · n_out)|_S
}

solve SurrogateCoupled for 39.0625<s> {
    surrogate FluidThermal via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    timestep : local_cfl(max_courant: 0.6006061769548886)
}
"#;

fn temp_phys(root: &Path, name: &str, source: &str) -> PathBuf {
    let dir = root.join("target/tmp");
    fs::create_dir_all(&dir).expect("create target/tmp");
    let path = dir.join(format!("json-report-{name}-{}.phys", std::process::id()));
    fs::write(&path, source).expect("write the temporary module");
    path
}

fn check_json_report(
    root: &Path,
    label: &str,
    arguments: &[&str],
    sections: &[&str],
    docs: &str,
) -> JsonValue {
    let output = Command::new(EXE)
        .args(arguments)
        .current_dir(root)
        .output()
        .expect("the physis binary runs");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{label}: --json run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let value = parse_json(&stdout).unwrap_or_else(|error| {
        panic!("{label}: stdout is not valid JSON ({error}):\n{stdout}");
    });
    let JsonValue::Object(map) = &value else {
        panic!("{label}: the JSON report is not an object:\n{stdout}");
    };
    let actual: BTreeSet<&str> = map.keys().map(String::as_str).collect();

    let mut required = BTreeSet::new();
    let mut documented = BTreeSet::new();
    for section in sections {
        let (section_required, section_documented) = documented_json_keys(docs, section);
        required.extend(section_required);
        documented.extend(section_documented);
    }
    for key in &required {
        assert!(
            actual.contains(key.as_str()),
            "{label}: documented field `{key}` is missing from the JSON report:\n{stdout}"
        );
    }
    for key in &actual {
        assert!(
            documented.contains(*key),
            "{label}: JSON field `{key}` is not documented in docs/reference/json.md:\n{stdout}"
        );
    }
    value
}

/// Returns `(required, documented)` for one `json-report-keys` table.
fn documented_json_keys(docs: &str, section: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let start_marker = format!("<!-- json-report-keys: {section} -->");
    let end_marker = "<!-- /json-report-keys -->";
    let start = docs
        .find(&start_marker)
        .unwrap_or_else(|| panic!("docs/reference/json.md: missing `{start_marker}`"))
        + start_marker.len();
    let end = docs[start..]
        .find(end_marker)
        .unwrap_or_else(|| panic!("docs/reference/json.md: unclosed `{section}` table"))
        + start;

    let mut required = BTreeSet::new();
    let mut documented = BTreeSet::new();
    for line in docs[start..end].lines() {
        let line = line.trim();
        if !line.starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        if cells.len() != 4 || cells[0] == "Field" || cells[0].starts_with("---") {
            continue;
        }
        let key = cells[0].trim_matches('`');
        assert!(
            !key.is_empty()
                && key
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_'),
            "docs/reference/json.md: bad field cell `{}`",
            cells[0]
        );
        if cells[2] == "always" {
            required.insert(key.to_owned());
        }
        documented.insert(key.to_owned());
    }
    assert!(
        !documented.is_empty(),
        "docs/reference/json.md: `{section}` documents no fields"
    );
    (required, documented)
}

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(std::collections::BTreeMap<String, JsonValue>),
}

fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let value = parser.value()?;
    parser.skip_whitespace();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing input at byte {}", parser.pos));
    }
    Ok(value)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_whitespace(&mut self) {
        while let Some(b' ' | b'\n' | b'\r' | b'\t') = self.peek() {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected `{}` at byte {}", byte as char, self.pos))
        }
    }

    fn literal(&mut self, expected: &str) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(expected.as_bytes()) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("expected `{expected}` at byte {}", self.pos))
        }
    }

    fn value(&mut self) -> Result<JsonValue, String> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(JsonValue::String(self.string()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(other) => Err(format!(
                "unexpected `{}` at byte {}",
                other as char, self.pos
            )),
            None => Err("unexpected end of input".to_owned()),
        }
    }

    fn object(&mut self) -> Result<JsonValue, String> {
        self.expect(b'{')?;
        let mut map = std::collections::BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            let value = self.value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected `,` or `}}` at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn array(&mut self) -> Result<JsonValue, String> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(values));
        }
        loop {
            values.push(self.value()?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected `,` or `]` at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Array(values))
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err("unterminated string".to_owned());
            };
            self.pos += 1;
            match byte {
                b'"' => {
                    return String::from_utf8(out).map_err(|error| error.to_string());
                }
                b'\\' => {
                    let Some(escape) = self.peek() else {
                        return Err("unterminated escape".to_owned());
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("short \\u escape".to_owned());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|error| error.to_string())?;
                            let code =
                                u32::from_str_radix(hex, 16).map_err(|error| error.to_string())?;
                            self.pos += 4;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("bad \\u{code:04x} escape"))?;
                            let mut buffer = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                        }
                        other => return Err(format!("bad escape `\\{}`", other as char)),
                    }
                }
                byte if byte < 0x20 => {
                    return Err(format!("control byte in string at byte {}", self.pos - 1));
                }
                byte => out.push(byte),
            }
        }
    }

    fn number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() || matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text =
            std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|error| error.to_string())?;
        let value: f64 = text
            .parse()
            .map_err(|_| format!("invalid number `{text}` at byte {start}"))?;
        Ok(JsonValue::Number(value))
    }
}
