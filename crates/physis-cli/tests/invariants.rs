//! Invariant: a run conserves the same quantities on the CPU and on the GPU,
//! and the two agree on what is there. Each case is run on both backends, with
//! the device thresholds lowered so that the GPU does the work on small grids.
//! Every test skips on a machine with no GPU adapter.
use std::process::Command;

const EXE: &str = env!("CARGO_BIN_EXE_physis");

/// Largest relative drift that still counts as conserved: the project's target
/// for GPU runs (ADR 0009).
const DRIFT: f64 = 1e-9;

/// Relative drifts and residuals; a report carries the ones its solver keeps.
const CONSERVED: &[&str] = &[
    "mass_drift_relative",
    "energy_drift_relative",
    "momentum_residual",
    "angular_momentum_residual",
    "remap_energy_residual",
    "register_residual_relative",
    "o2_conservation_relative",
    "element_drift",
];

/// Amounts the two backends must agree on.
const AMOUNTS: &[&str] = &[
    "sphere_mean_temperature",
    "water_mean_temperature",
    "o2_before",
    "o2_consumed",
    "mean_tissue_o2",
];

/// Splitmix64, so that the sweep is varied and repeatable.
struct Random(u64);

impl Random {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        low + (high - low) * (z >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn has_adapter(test: &str) -> bool {
    let found = physis_gpu::Device::new().is_ok();
    if !found {
        eprintln!("skipping {test}: no adapter");
    }
    found
}

fn example(name: &str) -> String {
    let path = format!("{}/../../examples/{name}.phys", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path).expect("example exists")
}

fn replaced(source: &str, from: &str, to: &str) -> String {
    assert!(source.contains(from), "the example no longer has `{from}`");
    source.replace(from, to)
}

/// The JSON report of one run.
fn report(name: &str, source: &str, backend: &str, args: &[&str]) -> String {
    let file = format!("{}/invariant-{name}.phys", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&file, source).expect("temporary file");
    let output = Command::new(EXE)
        .args(["run", &file, "--json", "--backend", backend])
        .args(args)
        .env("PHYSIS_GPU_DIFFUSION_MIN_CELLS", "1")
        .env("PHYSIS_GPU_PROJECTION_MIN_CELLS", "1")
        .env("PHYSIS_GPU_SPATIAL3D_MIN_CELLS", "1")
        .output()
        .expect("the physis binary runs");
    assert!(
        output.status.success(),
        "{name} on {backend}:\n{}\n{source}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 report")
}

fn number(json: &str, key: &str) -> Option<f64> {
    let marker = format!("\"{key}\":");
    let rest = json[json.find(&marker)? + marker.len()..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || "-+.eE".contains(c)))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// What is wrong with a pair of runs: a drift on either backend, or a
/// disagreement between them.
fn conservation_and_agreement(name: &str, source: &str, args: &[&str]) -> [Vec<String>; 2] {
    let [cpu, gpu] = ["cpu", "gpu"].map(|backend| report(name, source, backend, args));
    assert!(
        gpu.contains("\"backend\": \"gpu"),
        "{name} fell back:\n{gpu}"
    );
    let (mut drifts, mut differences) = (Vec::new(), Vec::new());
    let mut checked = 0;
    for key in CONSERVED {
        let (on_cpu, on_gpu) = (number(&cpu, key), number(&gpu, key));
        assert_eq!(on_cpu.is_some(), on_gpu.is_some(), "{name}: {key}");
        for (backend, value) in [("cpu", on_cpu), ("gpu", on_gpu)] {
            let Some(value) = value else { continue };
            checked += 1;
            if value.abs() > DRIFT {
                drifts.push(format!("{name}: {key} = {value:e} on the {backend}"));
            }
        }
    }
    assert!(checked > 0, "{name} reports no conserved quantity:\n{cpu}");
    for key in AMOUNTS {
        if let (Some(a), Some(b)) = (number(&cpu, key), number(&gpu, key))
            && (a - b).abs() > 1e-6 * a.abs().max(b.abs())
        {
            differences.push(format!("{name}: {key} is {a} on the cpu, {b} on the gpu"));
        }
    }
    [drifts, differences]
}

/// A hot body of random size, place and temperature in an example's tank.
fn hot_body(example_name: &str, random: &mut Random) -> String {
    let source = example(example_name);
    let radius = format!("radius: {:.1}<cm>", random.between(11.0, 20.0));
    let source = replaced(&source, "radius: 5<cm>", &radius);
    let temperature = format!("= {:.1}<K>", random.between(350.0, 900.0));
    replaced(&source, "= 600.0<K>", &temperature)
}

#[test]
fn cpu_and_gpu_conserve_the_same_quantities() {
    if !has_adapter("cpu_and_gpu_conserve_the_same_quantities") {
        return;
    }
    let mut random = Random(5);
    let mut failures = Vec::new();
    let mut check = |name: &str, source: &str, args: &[&str]| {
        let [drifts, differences] = conservation_and_agreement(name, source, args);
        failures.extend(drifts);
        failures.extend(differences);
    };
    for (trial, grid) in ["32", "48", "64"].into_iter().enumerate() {
        let source = hot_body("conduction_2d", &mut random);
        let steps = ["3", "25", "60"][trial];
        let args = ["--grid", grid, "--steps", steps];
        check(&format!("conduction-{grid}"), &source, &args);
    }
    let source = hot_body("conduction_2d", &mut random);
    let args = ["--grid", "64", "--steps", "10", "--amr"];
    check("conduction-adaptive", &source, &args);
    for grid in ["48", "64"] {
        let source = hot_body("hot_sphere_2d", &mut random);
        let args = ["--grid", grid, "--steps", "10"];
        check(&format!("flow-{grid}"), &source, &args);
    }
    let source = hot_body("hot_sphere_3d", &mut random);
    check("flow-3d", &source, &["--grid", "32", "--steps", "3"]);
    for (grid, steps) in [("24", "5"), ("40", "20")] {
        let source = example("tissue_oxygen_2d");
        let args = ["--grid", grid, "--steps", steps];
        check(&format!("reaction-{grid}"), &source, &args);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn cpu_and_gpu_3d_reaction_both_conserve_elements() {
    if !has_adapter("cpu_and_gpu_3d_reaction_both_conserve_elements") {
        return;
    }
    let source = example("tissue_oxygen_3d");
    let args = ["--grid", "16", "--steps", "3"];
    let [drifts, _] = conservation_and_agreement("reaction-3d", &source, &args);
    assert!(drifts.is_empty(), "{}", drifts.join("\n"));
}

#[test]
#[ignore = "H9: the CPU 3D diffusion sweeps in place, the GPU does not"]
fn cpu_and_gpu_3d_reaction_hold_the_same_amounts() {
    if !has_adapter("cpu_and_gpu_3d_reaction_hold_the_same_amounts") {
        return;
    }
    let source = example("tissue_oxygen_3d");
    let args = ["--grid", "16", "--steps", "3"];
    let [_, differences] = conservation_and_agreement("reaction-3d-amounts", &source, &args);
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

/// Conservation must not wear off with the number of steps. About 60,000
/// steps; run it with `--release`.
#[test]
#[ignore = "M1: the GPU's ds_add stores a non-canonical pair, so energy drifts with step count"]
fn cpu_and_gpu_still_conserve_after_many_steps() {
    if !has_adapter("cpu_and_gpu_still_conserve_after_many_steps") {
        return;
    }
    let source = example("conduction_2d");
    let source = replaced(&source, "for 5.0<s>", "for 1600000<s>");
    let args = ["--grid", "32"];
    let [drifts, _] = conservation_and_agreement("conduction-long", &source, &args);
    assert!(drifts.is_empty(), "{}", drifts.join("\n"));
}
