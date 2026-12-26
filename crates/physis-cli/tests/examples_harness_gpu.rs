//! Device-vs-host acceptance harness for every example program.
//!
//! Runs every `examples/*.phys` on both `--backend cpu` and `--backend gpu`,
//! reports the backend each backend used, and asserts that every example that
//! actually reaches the device agrees with its CPU reference on the reported
//! means (temperatures, plume, oxygen) and stays inside the CPU drift band.
//! Run with `--nocapture` to see the coverage matrix.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXE: &str = env!("CARGO_BIN_EXE_physis");
const TOLERANCE: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// The module lowers and runs, so `physis run` exits 0.
    Runs,
    /// The module checks but does not lower, so `physis run` exits 2.
    CheckOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DriftKind {
    Mass,
    Energy,
    Element(&'static str),
    OxygenResidual,
}

struct Example {
    name: &'static str,
    expect: Expect,
    /// Report keys whose leading numbers must agree between host and device.
    means: &'static [&'static str],
    /// Relative drift ledgers that must stay inside the CPU band.
    drifts: &'static [DriftKind],
}

/// What each example is expected to do. Every file discovered in
/// `examples/*.phys` must appear here, so a new example cannot be skipped
/// silently and a stale entry fails the coverage check.
const EXAMPLES: &[Example] = &[
    Example {
        name: "capillary_o2.phys",
        expect: Expect::CheckOnly,
        means: &[],
        drifts: &[],
    },
    Example {
        name: "conduction_2d.phys",
        expect: Expect::Runs,
        means: &["sphere mean temperature:", "water mean temperature:"],
        drifts: &[DriftKind::Mass, DriftKind::Energy],
    },
    Example {
        name: "hot_sphere_2d.phys",
        expect: Expect::Runs,
        means: &[
            "sphere mean temperature:",
            "water mean temperature:",
            "mean upward velocity above sphere:",
            "peak upward velocity above sphere:",
            "return flow at the column edge:",
        ],
        drifts: &[DriftKind::Mass, DriftKind::Energy],
    },
    Example {
        name: "hot_sphere_3d.phys",
        expect: Expect::Runs,
        means: &["sphere mean temperature:", "water mean temperature:"],
        drifts: &[DriftKind::Mass, DriftKind::Energy],
    },
    Example {
        name: "population_growth.phys",
        expect: Expect::Runs,
        means: &[],
        drifts: &[],
    },
    Example {
        name: "soft_bar_yield_3d.phys",
        expect: Expect::Runs,
        means: &[
            "total mechanical energy:",
            "centre of mass height:",
            "peak mean von Mises stress:",
        ],
        drifts: &[DriftKind::Mass],
    },
    Example {
        name: "soft_block_2d.phys",
        expect: Expect::Runs,
        means: &["total mechanical energy:", "centre of mass height:"],
        drifts: &[DriftKind::Mass],
    },
    Example {
        name: "soft_block_fluid_3d.phys",
        expect: Expect::Runs,
        means: &[
            "total mechanical energy:",
            "centre of mass height:",
            "terminal velocity:",
        ],
        drifts: &[DriftKind::Mass],
    },
    Example {
        name: "thermal_phases_2d.phys",
        expect: Expect::Runs,
        means: &["sphere mean temperature:", "water mean temperature:"],
        drifts: &[DriftKind::Mass, DriftKind::Energy],
    },
    Example {
        name: "thermal_phases_3d.phys",
        expect: Expect::Runs,
        means: &["sphere mean temperature:", "water mean temperature:"],
        drifts: &[DriftKind::Mass, DriftKind::Energy],
    },
    Example {
        name: "tissue_oxygen_2d.phys",
        expect: Expect::Runs,
        means: &[
            "mean tissue O2:",
            "min tissue O2:",
            "penetration depth:",
            "O2 wall flux:",
            "O2 supplied through wall:",
            "O2 consumed by respiration:",
        ],
        drifts: &[
            DriftKind::OxygenResidual,
            DriftKind::Element("C"),
            DriftKind::Element("H"),
            DriftKind::Element("O"),
        ],
    },
    Example {
        name: "tissue_oxygen_3d.phys",
        expect: Expect::Runs,
        means: &[
            "mean tissue O2:",
            "min tissue O2:",
            "O2 wall flux:",
            "O2 consumed by respiration:",
            "diffusion length:",
        ],
        drifts: &[
            DriftKind::Element("C"),
            DriftKind::Element("H"),
            DriftKind::Element("O"),
        ],
    },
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

fn has_adapter() -> bool {
    physis_gpu::Device::new().is_ok()
}

fn runner(path: &Path, backend: &str) -> Output {
    let file = path.to_str().expect("the example path is utf-8");
    physis(&["run", file, "--steps", "1", "--backend", backend])
}

fn backend_of(report: &str, backend: &str) -> String {
    match report
        .lines()
        .find_map(|line| line.strip_prefix("backend: "))
    {
        Some(name) => name.trim().to_owned(),
        None if backend == "gpu" => "host (not lowered to the device)".to_owned(),
        None => "host".to_owned(),
    }
}

fn number_after(report: &str, key: &str) -> f64 {
    let line = report
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{report}"));
    line.split_once(':')
        .and_then(|(_, value)| value.split_whitespace().next())
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("`{key}` is not a number in {line:?}"))
}

fn relative_parenthetical(report: &str, key: &str) -> f64 {
    let line = report
        .lines()
        .find(|line| line.starts_with(key))
        .unwrap_or_else(|| panic!("report has no `{key}` line:\n{report}"));
    line.split_once("(relative ")
        .and_then(|(_, rest)| rest.trim_end_matches(')').trim().parse::<f64>().ok())
        .unwrap_or_else(|| panic!("`{key}` line has no relative drift: {line}"))
}

fn relative_drift(report: &str, kind: DriftKind) -> f64 {
    match kind {
        DriftKind::Mass => relative_parenthetical(report, "mass drift:"),
        DriftKind::Energy => relative_parenthetical(report, "energy drift:"),
        DriftKind::OxygenResidual => relative_parenthetical(report, "O2 conservation residual:"),
        DriftKind::Element(element) => {
            let key = format!("element {element}:");
            let line = report
                .lines()
                .find(|line| line.starts_with(&key))
                .unwrap_or_else(|| panic!("report has no `{key}` line:\n{report}"));
            line.split_once("relative drift ")
                .and_then(|(_, rest)| rest.trim_end_matches(')').trim().parse::<f64>().ok())
                .unwrap_or_else(|| panic!("`{key}` line has no relative drift: {line}"))
        }
    }
}

fn drift_label(kind: DriftKind) -> String {
    match kind {
        DriftKind::Mass => "mass drift".to_owned(),
        DriftKind::Energy => "energy drift".to_owned(),
        DriftKind::OxygenResidual => "O2 conservation residual".to_owned(),
        DriftKind::Element(element) => format!("element {element} drift"),
    }
}

fn relative_error(gpu: f64, cpu: f64) -> f64 {
    (gpu - cpu).abs() / cpu.abs().max(1e-12)
}

/// Asserts every example agrees with the CPU reference on the reported means
/// and drift, and returns a table row: (name, cpu backend, gpu backend, max
/// mean error, drift summary).
fn compare(
    example: &Example,
    cpu_report: &str,
    gpu_report: &str,
) -> (String, String, String, String, String) {
    let cpu_backend = backend_of(cpu_report, "cpu");
    let gpu_backend = backend_of(gpu_report, "gpu");
    let on_device = gpu_backend.starts_with("gpu (");

    let mut max_error = 0.0_f64;
    for key in example.means {
        let cpu_value = number_after(cpu_report, key);
        let gpu_value = number_after(gpu_report, key);
        let error = relative_error(gpu_value, cpu_value);
        assert!(
            error < TOLERANCE,
            "{}: `{key}` disagrees by {error:e} (GPU {gpu_value}, CPU {cpu_value})",
            example.name
        );
        max_error = max_error.max(error);
    }

    let mut worst_drift: Option<(String, f64, f64)> = None;
    for kind in example.drifts {
        let cpu_drift = relative_drift(cpu_report, *kind);
        let gpu_drift = relative_drift(gpu_report, *kind);
        let band = cpu_drift.max(TOLERANCE);
        assert!(
            gpu_drift <= band && (gpu_drift - cpu_drift).abs() < TOLERANCE,
            "{}: {} drift {gpu_drift:e} is outside the CPU band {band:e} (CPU {cpu_drift:e})",
            example.name,
            drift_label(*kind)
        );
        let label = drift_label(*kind);
        let replace = worst_drift
            .as_ref()
            .is_none_or(|(_, _, worst)| gpu_drift > *worst);
        if replace {
            worst_drift = Some((label, gpu_drift, cpu_drift));
        }
    }

    let drift_summary = match worst_drift {
        Some((label, gpu_drift, cpu_drift)) => {
            format!("ok: {label} {gpu_drift:e} (CPU {cpu_drift:e})")
        }
        None => "-".to_owned(),
    };
    let agreement = if on_device {
        format!("{max_error:e}")
    } else {
        format!("host fallback, {max_error:e}")
    };
    (
        example.name.to_owned(),
        cpu_backend,
        gpu_backend,
        agreement,
        drift_summary,
    )
}

fn print_table(rows: &[(String, String, String, String, String)]) {
    let headers = (
        "name",
        "cpu backend",
        "gpu backend",
        "max mean rel err",
        "drift",
    );
    let width = |index: usize, heading: &str| {
        rows.iter()
            .map(|row| match index {
                0 => row.0.len(),
                1 => row.1.len(),
                2 => row.2.len(),
                3 => row.3.len(),
                _ => row.4.len(),
            })
            .chain(std::iter::once(heading.len()))
            .max()
            .expect("a table has at least a header")
    };
    let name_width = width(0, headers.0);
    let cpu_width = width(1, headers.1);
    let gpu_width = width(2, headers.2);
    let error_width = width(3, headers.3);
    println!(
        "{:<name_width$}  {:<cpu_width$}  {:<gpu_width$}  {:<error_width$}  {}",
        headers.0, headers.1, headers.2, headers.3, headers.4
    );
    println!(
        "{:-<name_width$}  {:-<cpu_width$}  {:-<gpu_width$}  {:-<error_width$}  {}",
        "",
        "",
        "",
        "",
        "-".repeat(headers.4.len())
    );
    for (name, cpu, gpu, error, drift) in rows {
        println!(
            "{name:<name_width$}  {cpu:<cpu_width$}  {gpu:<gpu_width$}  {error:<error_width$}  {drift}"
        );
    }
}

#[test]
fn every_example_runs_on_cpu_and_gpu_as_documented() {
    if !has_adapter() {
        eprintln!("skipping every_example_runs_on_cpu_and_gpu_as_documented: no adapter");
        return;
    }

    let discovered: BTreeSet<String> = discover().into_iter().collect();
    let documented_names: Vec<&str> = EXAMPLES.iter().map(|example| example.name).collect();
    let documented: BTreeSet<String> = documented_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(
        documented.len(),
        documented_names.len(),
        "the example table lists an example twice: {documented_names:?}"
    );
    let missing: Vec<&String> = discovered.difference(&documented).collect();
    let extra: Vec<&String> = documented.difference(&discovered).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "the example table must cover every `examples/*.phys` exactly once\n  \
         missing from the table: {missing:?}\n  stale table entries: {extra:?}"
    );

    let mut rows: Vec<(String, String, String, String, String)> = Vec::new();
    for example in EXAMPLES {
        let path = examples_dir().join(example.name);
        let cpu = runner(&path, "cpu");
        let gpu = runner(&path, "gpu");
        match example.expect {
            Expect::CheckOnly => {
                assert_eq!(
                    cpu.status.code(),
                    Some(2),
                    "{}: `physis run` on the CPU should exit 2:\n{}",
                    example.name,
                    text(&cpu.stderr)
                );
                assert_eq!(
                    gpu.status.code(),
                    Some(2),
                    "{}: `physis run` on the GPU should exit 2:\n{}",
                    example.name,
                    text(&gpu.stderr)
                );
                assert!(
                    text(&gpu.stderr).contains("error:"),
                    "{}: the device run must explain why it does not lower:\n{}",
                    example.name,
                    text(&gpu.stderr)
                );
                rows.push((
                    example.name.to_owned(),
                    "check-only (exit 2)".to_owned(),
                    "check-only (exit 2)".to_owned(),
                    "-".to_owned(),
                    "-".to_owned(),
                ));
            }
            Expect::Runs => {
                assert_eq!(
                    cpu.status.code(),
                    Some(0),
                    "{}: `physis run --backend cpu` must succeed:\n{}",
                    example.name,
                    text(&cpu.stderr)
                );
                assert_eq!(
                    gpu.status.code(),
                    Some(0),
                    "{}: `physis run --backend gpu` must succeed:\n{}",
                    example.name,
                    text(&gpu.stderr)
                );
                let cpu_report = text(&cpu.stdout);
                let gpu_report = text(&gpu.stdout);
                assert!(
                    !cpu_report
                        .lines()
                        .any(|line| line.starts_with("backend: gpu")),
                    "{}: the CPU run must not use the device backend:\n{cpu_report}",
                    example.name
                );
                let row = compare(example, &cpu_report, &gpu_report);
                rows.push(row);
            }
        }
    }

    print_table(&rows);
    assert_eq!(
        rows.len(),
        discovered.len(),
        "every discovered example must be reported in the table"
    );
}
