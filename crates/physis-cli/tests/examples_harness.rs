//! End-to-end acceptance harness for every example program.
//!
//! Enumerates `examples/*.phys`, checks each module, runs it for one step, and
//! asserts the result matches the documented expectation table. The table is
//! printed as a coverage matrix; run with `--nocapture` to see it.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// The module lowers and runs, so `physis run` exits 0.
    Runs,
    /// The module checks but does not lower, so `physis run` exits 2.
    CheckOnly,
}

/// What each example is documented to do. Every file discovered in
/// `examples/*.phys` must appear here, so a new example cannot be skipped
/// silently and a stale entry fails the coverage check.
const EXPECTATIONS: &[(&str, Expect)] = &[
    ("capillary_o2.phys", Expect::CheckOnly),
    ("conduction_2d.phys", Expect::Runs),
    ("hot_sphere_2d.phys", Expect::Runs),
    ("hot_sphere_3d.phys", Expect::Runs),
    ("population_growth.phys", Expect::Runs),
    ("soft_bar_yield_3d.phys", Expect::Runs),
    ("soft_block_2d.phys", Expect::Runs),
    ("soft_block_fluid_3d.phys", Expect::Runs),
    ("thermal_phases_2d.phys", Expect::Runs),
    ("thermal_phases_3d.phys", Expect::Runs),
    ("tissue_oxygen_2d.phys", Expect::Runs),
    ("tissue_oxygen_3d.phys", Expect::Runs),
];

fn examples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn discover() -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(examples_dir())
        .expect("the examples directory is readable")
        .map(|entry| {
            entry
                .expect("the examples directory has readable entries")
                .path()
        })
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some("phys"))
        .filter_map(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        })
        .collect();
    names.sort();
    names
}

fn physis(arguments: &[&str]) -> Output {
    Command::new(EXE)
        .args(arguments)
        .output()
        .expect("the physis binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn check(path: &Path) -> u32 {
    let file = path.to_str().expect("the example path is utf-8");
    let output = physis(&["check", file]);
    let stdout = text(&output.stdout);
    let stderr = text(&output.stderr);
    assert!(
        output.status.success(),
        "`physis check` failed for {file} with {}:\n{stdout}\n{stderr}",
        output.status
    );
    let line = stdout
        .lines()
        .find(|line| line.starts_with("ok:"))
        .unwrap_or_else(|| panic!("`physis check` printed no `ok:` line for {file}:\n{stdout}"));
    let items = line
        .strip_prefix("ok:")
        .and_then(|rest| rest.trim().strip_suffix("items"))
        .and_then(|count| count.trim().parse::<u32>().ok())
        .unwrap_or_else(|| panic!("malformed item count in {line:?} for {file}"));
    assert!(items > 0, "`physis check` reported zero items for {file}");
    items
}

fn run(path: &Path, expected: Expect) -> &'static str {
    let file = path.to_str().expect("the example path is utf-8");
    let output = physis(&["run", file, "--steps", "1", "--backend", "cpu"]);
    let code = output.status.code();
    match expected {
        Expect::Runs => {
            assert_eq!(
                code,
                Some(0),
                "`physis run` should exit 0 for {file}:\n{}\n{}",
                text(&output.stdout),
                text(&output.stderr)
            );
            assert!(
                !output.stdout.is_empty(),
                "`physis run` printed no report for {file}"
            );
            "exit 0 (ran)"
        }
        Expect::CheckOnly => {
            assert_eq!(
                code,
                Some(2),
                "`physis run` should exit 2 for {file}:\n{}\n{}",
                text(&output.stdout),
                text(&output.stderr)
            );
            let stderr = text(&output.stderr);
            assert!(
                stderr.contains("error:"),
                "`physis run` should explain why {file} does not lower:\n{stderr}"
            );
            "exit 2 (check-only)"
        }
    }
}

fn print_table(rows: &[(String, String, String)]) {
    let headers = ("name", "check", "run");
    let name_width = rows
        .iter()
        .map(|row| row.0.len())
        .chain(std::iter::once(headers.0.len()))
        .max()
        .expect("a table has at least a header");
    let check_width = rows
        .iter()
        .map(|row| row.1.len())
        .chain(std::iter::once(headers.1.len()))
        .max()
        .expect("a table has at least a header");
    println!(
        "{:<name_width$}  {:<check_width$}  {}",
        headers.0, headers.1, headers.2
    );
    println!(
        "{:-<name_width$}  {:-<check_width$}  {}",
        "",
        "",
        "-".repeat(headers.2.len())
    );
    for (name, check, run) in rows {
        println!("{name:<name_width$}  {check:<check_width$}  {run}");
    }
}

#[test]
fn every_example_checks_and_runs_as_documented() {
    let discovered: BTreeSet<String> = discover().into_iter().collect();
    let documented_names: Vec<&str> = EXPECTATIONS.iter().map(|(name, _)| *name).collect();
    let documented: BTreeSet<String> = documented_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(
        documented.len(),
        documented_names.len(),
        "the expectation table lists an example twice: {documented_names:?}"
    );
    let missing: Vec<&String> = discovered.difference(&documented).collect();
    let extra: Vec<&String> = documented.difference(&discovered).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "the expectation table must cover every `examples/*.phys` exactly once\n  \
         missing from the table: {missing:?}\n  stale table entries: {extra:?}"
    );

    let mut rows: Vec<(String, String, String)> = Vec::new();
    for (name, expected) in EXPECTATIONS {
        let path = examples_dir().join(name);
        let items = check(&path);
        let run_outcome = run(&path, *expected);
        rows.push((
            (*name).to_owned(),
            format!("ok, {items} items"),
            run_outcome.to_owned(),
        ));
    }
    print_table(&rows);
    assert_eq!(
        rows.len(),
        discovered.len(),
        "every discovered example must be reported in the table"
    );
}
