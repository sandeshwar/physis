//! Flag-matrix acceptance test for `physis run`.
//!
//! Runs every example under a representative set of flag combinations: single
//! flags, exports, backend overrides and pairings that look conflicting. Every
//! invocation must either run (exit 0) or reject the combination cleanly
//! (exit 2). A panic (101), a signal, or any other exit code fails the matrix.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const EXE: &str = env!("CARGO_BIN_EXE_physis");

/// Every example program this matrix runs.
const EXAMPLES: &[&str] = &[
    "capillary_o2.phys",
    "conduction_2d.phys",
    "hot_sphere_2d.phys",
    "hot_sphere_3d.phys",
    "population_growth.phys",
    "soft_bar_yield_3d.phys",
    "soft_block_2d.phys",
    "soft_block_fluid_3d.phys",
    "thermal_phases_2d.phys",
    "thermal_phases_3d.phys",
    "tissue_oxygen_2d.phys",
    "tissue_oxygen_3d.phys",
];

/// Examples with a lattice field that `--vti`, `--pvd` and `--json` can carry.
const FIELD_EXPORTS: &[&str] = &[
    "conduction_2d.phys",
    "hot_sphere_2d.phys",
    "hot_sphere_3d.phys",
    "thermal_phases_2d.phys",
    "thermal_phases_3d.phys",
    "tissue_oxygen_2d.phys",
    "tissue_oxygen_3d.phys",
];

/// Examples whose lowering produces the 2D scalar field `--png` needs.
const TWO_D_FIELDS: &[&str] = &[
    "conduction_2d.phys",
    "hot_sphere_2d.phys",
    "thermal_phases_2d.phys",
    "tissue_oxygen_2d.phys",
];

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// What an invocation is expected to do on a given example.
#[derive(Clone, Copy)]
enum Expect {
    /// Runs (exit 0) on every example that lowers; `capillary_o2` exits 2.
    Runs,
    /// Rejected (exit 2) on every example.
    Rejects,
    /// Runs only on the named example.
    RunsOnly(&'static str),
    /// Runs only on the named examples.
    RunsOn(&'static [&'static str]),
}

/// The output paths one invocation may write to.
struct OutputPaths {
    vti: PathBuf,
    png: PathBuf,
    pvd: PathBuf,
}

impl OutputPaths {
    fn new(root: &Path, index: usize) -> Self {
        let dir = root.join(format!("invocation-{index}"));
        Self {
            vti: dir.join("field.vti"),
            png: dir.join("field.png"),
            pvd: dir.join("series"),
        }
    }
}

type FlagBuilder = Box<dyn Fn(&OutputPaths) -> Vec<String>>;

struct Case {
    name: &'static str,
    expect: Expect,
    flags: FlagBuilder,
}

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn with_path(prefix: &[&str], path: &Path) -> Vec<String> {
    let mut flags = args(prefix);
    flags.push(path.to_str().expect("temp path is utf-8").to_owned());
    flags
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "baseline",
            expect: Expect::Runs,
            flags: Box::new(|_| Vec::new()),
        },
        Case {
            name: "backend-cpu",
            expect: Expect::Runs,
            flags: Box::new(|_| args(&["--backend", "cpu"])),
        },
        Case {
            name: "backend-auto",
            expect: Expect::Runs,
            flags: Box::new(|_| args(&["--backend", "auto"])),
        },
        Case {
            name: "json",
            expect: Expect::Runs,
            flags: Box::new(|_| args(&["--json"])),
        },
        Case {
            name: "tiles-2x2",
            expect: Expect::RunsOn(&["conduction_2d.phys", "thermal_phases_2d.phys"]),
            flags: Box::new(|_| args(&["--tiles", "2", "2"])),
        },
        Case {
            name: "tiles-2x2x2",
            expect: Expect::RunsOnly("thermal_phases_3d.phys"),
            flags: Box::new(|_| args(&["--tiles", "2", "2", "2"])),
        },
        Case {
            name: "tiles-zero",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--tiles", "0", "0"])),
        },
        Case {
            name: "tiles-json",
            expect: Expect::RunsOn(&["conduction_2d.phys", "thermal_phases_2d.phys"]),
            flags: Box::new(|_| args(&["--tiles", "2", "2", "--json"])),
        },
        Case {
            name: "amr",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--amr"])),
        },
        Case {
            name: "amr-level-2",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--amr", "--amr-max-level", "2"])),
        },
        Case {
            name: "amr-level-0",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--amr", "--amr-max-level", "0"])),
        },
        Case {
            name: "amr-json",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--amr", "--json"])),
        },
        Case {
            name: "upscale-8",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--upscale", "8"])),
        },
        Case {
            name: "upscale-zoom",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--upscale", "8", "--zoom-threshold", "0.5"])),
        },
        Case {
            name: "upscale-zero",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--upscale", "0"])),
        },
        Case {
            name: "zoom-without-upscale",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--zoom-threshold", "0.5"])),
        },
        Case {
            name: "upscale-json",
            expect: Expect::RunsOn(&[
                "conduction_2d.phys",
                "thermal_phases_2d.phys",
                "thermal_phases_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--upscale", "8", "--json"])),
        },
        Case {
            name: "spatial-exact",
            expect: Expect::RunsOnly("tissue_oxygen_3d.phys"),
            flags: Box::new(|_| args(&["--spatial-exact"])),
        },
        Case {
            name: "spatial-tau",
            expect: Expect::RunsOnly("tissue_oxygen_3d.phys"),
            flags: Box::new(|_| args(&["--spatial-tau"])),
        },
        Case {
            name: "spatial",
            expect: Expect::RunsOnly("tissue_oxygen_3d.phys"),
            flags: Box::new(|_| args(&["--spatial"])),
        },
        Case {
            name: "spatial-exact-tau",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--spatial-exact", "--spatial-tau"])),
        },
        Case {
            name: "spatial-tau-json",
            expect: Expect::RunsOnly("tissue_oxygen_3d.phys"),
            flags: Box::new(|_| args(&["--spatial-tau", "--json"])),
        },
        Case {
            name: "mpm",
            expect: Expect::RunsOn(&[
                "soft_bar_yield_3d.phys",
                "soft_block_2d.phys",
                "soft_block_fluid_3d.phys",
            ]),
            flags: Box::new(|_| args(&["--mpm"])),
        },
        Case {
            name: "tiles-plus-amr",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--tiles", "2", "2", "--amr"])),
        },
        Case {
            name: "upscale-plus-amr",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--upscale", "8", "--amr"])),
        },
        Case {
            name: "upscale-plus-tiles",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--upscale", "8", "--tiles", "2", "2"])),
        },
        Case {
            name: "vti",
            expect: Expect::RunsOn(FIELD_EXPORTS),
            flags: Box::new(|paths| with_path(&["--vti"], &paths.vti)),
        },
        Case {
            name: "png",
            expect: Expect::RunsOn(TWO_D_FIELDS),
            flags: Box::new(|paths| with_path(&["--png"], &paths.png)),
        },
        Case {
            name: "pvd",
            expect: Expect::RunsOn(FIELD_EXPORTS),
            flags: Box::new(|paths| with_path(&["--pvd"], &paths.pvd)),
        },
        Case {
            name: "vti-plus-pvd",
            expect: Expect::RunsOn(FIELD_EXPORTS),
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--vti"], &paths.vti);
                flags.extend(with_path(&["--pvd"], &paths.pvd));
                flags
            }),
        },
        Case {
            name: "png-sized",
            expect: Expect::RunsOn(TWO_D_FIELDS),
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--png"], &paths.png);
                flags.extend(args(&["--png-size", "16x16"]));
                flags
            }),
        },
        Case {
            name: "png-size-without-png",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--png-size", "16x16"])),
        },
        Case {
            name: "pvd-every-without-pvd",
            expect: Expect::Rejects,
            flags: Box::new(|_| args(&["--pvd-every", "1"])),
        },
        Case {
            name: "pvd-every-zero",
            expect: Expect::Rejects,
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--pvd"], &paths.pvd);
                flags.extend(args(&["--pvd-every", "0"]));
                flags
            }),
        },
        Case {
            name: "vti-plus-tiles",
            expect: Expect::Rejects,
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--vti"], &paths.vti);
                flags.extend(args(&["--tiles", "2", "2"]));
                flags
            }),
        },
        Case {
            name: "png-plus-amr",
            expect: Expect::Rejects,
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--png"], &paths.png);
                flags.push("--amr".to_owned());
                flags
            }),
        },
        Case {
            name: "vti-plus-upscale",
            expect: Expect::Rejects,
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--vti"], &paths.vti);
                flags.extend(args(&["--upscale", "8"]));
                flags
            }),
        },
        Case {
            name: "vti-plus-json",
            expect: Expect::RunsOn(FIELD_EXPORTS),
            flags: Box::new(|paths| {
                let mut flags = with_path(&["--vti"], &paths.vti);
                flags.push("--json".to_owned());
                flags
            }),
        },
    ]
}

/// `--steps 1` keeps every run short. The grid override trims the taller
/// examples (and the reaction warm-up) so the full matrix stays quick.
fn base_args(example: &str) -> Vec<String> {
    let grid = match example {
        "conduction_2d.phys"
        | "hot_sphere_2d.phys"
        | "hot_sphere_3d.phys"
        | "thermal_phases_2d.phys" => "32",
        "soft_block_2d.phys" | "thermal_phases_3d.phys" | "tissue_oxygen_2d.phys" => "16",
        "soft_bar_yield_3d.phys" | "soft_block_fluid_3d.phys" | "tissue_oxygen_3d.phys" => "8",
        _ => return args(&["--steps", "1"]),
    };
    args(&["--steps", "1", "--grid", grid])
}

fn expected_code(expect: Expect, example: &str) -> i32 {
    if example == "capillary_o2.phys" {
        return 2;
    }
    match expect {
        Expect::Runs => 0,
        Expect::Rejects => 2,
        Expect::RunsOnly(name) => i32::from(example != name) * 2,
        Expect::RunsOn(names) => {
            if names.contains(&example) {
                0
            } else {
                2
            }
        }
    }
}

fn short_example(example: &str) -> &str {
    example.strip_suffix(".phys").unwrap_or(example)
}

fn error_line(stderr: &str) -> String {
    stderr
        .lines()
        .find(|line| line.contains("error:"))
        .or_else(|| stderr.lines().rev().find(|line| !line.trim().is_empty()))
        .unwrap_or("")
        .trim()
        .to_owned()
}

fn temp_root() -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "physis-flag-matrix-{}-{nanos}-{id}",
        std::process::id()
    ))
}

struct Row {
    example: &'static str,
    case: &'static str,
    expected: i32,
    actual: Option<i32>,
    passed: bool,
    reason: String,
    panicked: bool,
    stderr: String,
}

#[test]
fn every_example_succeeds_or_rejects_every_flag_combination_cleanly() {
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let discovered: BTreeSet<String> = fs::read_dir(&examples_dir)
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
    let listed: BTreeSet<String> = EXAMPLES.iter().map(|name| (*name).to_owned()).collect();
    assert_eq!(
        listed, discovered,
        "the flag matrix must cover every example in `examples/` exactly once"
    );

    let cases = cases();
    let root = temp_root();
    fs::create_dir_all(&root).expect("the temp directory is writable");

    let mut rows = Vec::with_capacity(cases.len() * EXAMPLES.len());
    let mut index = 0usize;
    for case in &cases {
        for example in EXAMPLES {
            let invocation = OutputPaths::new(&root, index);
            index += 1;

            let file = examples_dir.join(example);
            let mut arguments = vec!["run".to_owned(), file.to_string_lossy().into_owned()];
            arguments.extend(base_args(example));
            arguments.extend((case.flags)(&invocation));

            let output = Command::new(EXE)
                .args(&arguments)
                .output()
                .expect("the physis binary runs");
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            let panicked = stderr.contains("panicked at");
            let expected = expected_code(case.expect, example);
            let actual = output.status.code();
            let passed = actual == Some(expected) && !panicked;
            rows.push(Row {
                example,
                case: case.name,
                expected,
                actual,
                passed,
                reason: error_line(&stderr),
                panicked,
                stderr,
            });
        }
    }

    let mut ran = 0usize;
    let mut rejected = 0usize;
    let mut unexpected = 0usize;
    for row in &rows {
        match (row.expected, row.actual) {
            (0, Some(0)) if !row.panicked => ran += 1,
            (2, Some(2)) if !row.panicked => rejected += 1,
            _ => unexpected += 1,
        }
    }

    println!(
        "\nFlag matrix: {} invocations across {} examples and {} flag combinations",
        rows.len(),
        EXAMPLES.len(),
        cases.len()
    );
    let case_width = cases.iter().map(|case| case.name.len()).max().unwrap_or(0);
    let column_width = EXAMPLES
        .iter()
        .map(|name| short_example(name).len())
        .max()
        .unwrap_or(0);
    println!(
        "columns: {}",
        EXAMPLES
            .iter()
            .map(|name| format!("{:<column_width$}", short_example(name)))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for case in &cases {
        let mut line = format!("{:<case_width$} ", case.name);
        for example in EXAMPLES {
            let row = rows
                .iter()
                .find(|row| row.case == case.name && row.example == *example)
                .expect("every case ran on every example");
            let cell = if row.passed {
                row.actual.unwrap_or_default().to_string()
            } else {
                match row.actual {
                    Some(code) => format!("!{code}"),
                    None => "!SIG".to_owned(),
                }
            };
            line.push_str(&format!("{cell:<column_width$} "));
        }
        println!("{line}");
    }

    println!("\nFailures (expected exit 2):");
    println!("{:<22} {:<26} reason", "example", "flag combination");
    for row in &rows {
        if row.expected == 2 && row.actual == Some(2) && !row.panicked {
            println!(
                "{:<22} {:<26} {}",
                short_example(row.example),
                row.case,
                row.reason
            );
        }
    }

    if unexpected > 0 {
        println!("\nUnexpected outcomes:");
        for row in &rows {
            if row.passed {
                continue;
            }
            println!(
                "  {} / {}: expected {}, got {:?}{}\n{}",
                short_example(row.example),
                row.case,
                row.expected,
                row.actual,
                if row.panicked { " (PANIC)" } else { "" },
                row.stderr
            );
        }
    }

    println!(
        "\nSummary: {} ran, {} rejected cleanly, {} unexpected",
        ran, rejected, unexpected
    );

    let _ = fs::remove_dir_all(&root);

    assert!(
        !rows.iter().any(|row| row.panicked),
        "a flag combination panicked; see the unexpected outcomes above"
    );
    assert!(
        rows.iter().all(|row| matches!(row.actual, Some(0..=2))),
        "a flag combination left the 0/1/2 exit-code range; see the unexpected outcomes above"
    );
    assert_eq!(
        unexpected, 0,
        "some flag combinations returned an unexpected exit code; see the table above"
    );
}

#[test]
fn fmt_check_passes_formatted_examples_and_fails_misformatted_copies() {
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let root = temp_root();
    fs::create_dir_all(&root).expect("the temp directory is writable");

    for example in EXAMPLES {
        let source_path = examples_dir.join(example);
        let formatted = Command::new(EXE)
            .args(["fmt", source_path.to_str().expect("utf-8 path")])
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            formatted.status.code(),
            Some(0),
            "{example}: fmt failed:\n{}",
            String::from_utf8_lossy(&formatted.stderr)
        );
        let canonical = String::from_utf8(formatted.stdout).expect("formatted output is utf-8");

        let canonical_path = root.join(example);
        fs::write(&canonical_path, &canonical).expect("the formatted copy is writable");

        let passed = Command::new(EXE)
            .args([
                "fmt",
                "--check",
                canonical_path.to_str().expect("utf-8 path"),
            ])
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            passed.status.code(),
            Some(0),
            "{example}: fmt --check rejected its formatted output:\n{}",
            String::from_utf8_lossy(&passed.stderr)
        );
        assert!(
            passed.stdout.is_empty() && passed.stderr.is_empty(),
            "{example}: fmt --check must print nothing when the file is formatted"
        );

        let misformatted_path = root.join(format!("misformatted-{example}"));
        fs::write(&misformatted_path, format!("  {canonical}"))
            .expect("the misformatted copy is writable");
        let failed = Command::new(EXE)
            .args([
                "fmt",
                "--check",
                misformatted_path.to_str().expect("utf-8 path"),
            ])
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            failed.status.code(),
            Some(1),
            "{example}: fmt --check accepted a misformatted copy"
        );
        assert!(
            failed.stdout.is_empty(),
            "{example}: fmt --check must not print the module on failure"
        );
        assert!(
            String::from_utf8_lossy(&failed.stderr).contains("misformatted-"),
            "{example}: fmt --check must name the misformatted file on stderr"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn completions_print_scripts_for_each_shell() {
    for shell in ["bash", "zsh", "fish"] {
        let output = Command::new(EXE)
            .args(["completions", shell])
            .output()
            .expect("the physis binary runs");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{shell}: completions failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let script = String::from_utf8(output.stdout).expect("completion script is utf-8");
        assert!(
            !script.trim().is_empty(),
            "{shell}: completion script is empty"
        );
        assert!(
            script.contains("--backend") || script.contains("-l backend"),
            "{shell}: completion script does not mention --backend"
        );
    }
}
