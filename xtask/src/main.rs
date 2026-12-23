//! Repository tasks for Physis.
//!
//! `xtask bench` re-measures the numbers the project's claims rest on, prints
//! them as JSON, and compares them with the committed baseline in
//! `docs/benchmarks.json`. The measurements mirror the fixtures in the crate
//! test suites (each metric names its source test in `docs/benchmarks.md`), so
//! a regression shows up both as a failing test and as a failing baseline
//! check with an explicit tolerance band.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand};
use physis_discir::{
    AdvectionDiffusion, AdvectionDiffusion3D, Bounds, Bounds3D, CflControl, CflControl3D,
    ConservationLedger, ConservationLedger3D, DURATION, Grid2D, Grid3D, HotSphereCase, Location,
    Location3D, Scalar2D, Scalar3D,
};
use physis_gpu::{Device, Grid, StencilSolver, smooth_field};
use physis_mpm::{Mat3, Mpm, MpmConfig, NeoHookean, block};
use physis_reaction::spatial::{Diffusivity, SpatialGrid, SpatialSsa};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
use physis_space::Cell;
use serde_json::{Map, Value, json};

/// Version of the baseline file format.
const BASELINE_SCHEMA: u64 = 1;
/// Where `--save` writes and `--check` reads by default.
const DEFAULT_BASELINE: &str = "docs/benchmarks.json";

/// Tolerance on a measured convergence order, in orders of accuracy.
const ORDER_BAND: f64 = 0.2;
/// Drifts may grow to this multiple of the baseline before the check fails.
const DRIFT_FACTOR: f64 = 10.0;
/// Absolute drift floor, so a round-off-level baseline is still guarded.
const DRIFT_FLOOR: f64 = 1.0e-12;
/// Allowed relative change of the GPU throughput.
const THROUGHPUT_BAND: f64 = 0.30;
/// Allowed absolute change of the MPM wave-speed relative error.
const MPM_ERROR_BAND: f64 = 0.01;
/// Allowed relative change of the spatial-SSA fitted diffusion length.
const SSA_LENGTH_BAND: f64 = 0.10;

const METRIC_KEYS: [&str; 7] = [
    "advection_2d_order",
    "advection_3d_order",
    "hot_sphere_energy_drift",
    "tissue_oxygen_drift",
    "mpm_wave_speed_error",
    "ssa_diffusion_length",
    "gpu_f32_throughput",
];

#[derive(Parser)]
#[command(name = "xtask", about = "Physis repository tasks")]
struct Cli {
    #[command(subcommand)]
    command: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Measure the benchmark suite and print it as JSON
    Bench(BenchArgs),
}

#[derive(Args)]
struct BenchArgs {
    /// Compare with the baseline and exit non-zero on a breach
    #[arg(long)]
    check: bool,
    /// Regenerate the baseline file (requires --reason)
    #[arg(long)]
    save: bool,
    /// Why the baseline is being regenerated
    #[arg(long, value_name = "TEXT", requires = "save")]
    reason: Option<String>,
    /// Baseline file to compare with or write
    #[arg(long, value_name = "PATH", default_value = DEFAULT_BASELINE)]
    baseline: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Task::Bench(args) => bench(&args),
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("xtask: {error}");
            ExitCode::from(2)
        }
    }
}

fn bench(args: &BenchArgs) -> Result<ExitCode, String> {
    if args.check && args.save {
        return Err("--check and --save are mutually exclusive".into());
    }
    if args.save {
        match args.reason.as_deref() {
            Some(reason) if !reason.trim().is_empty() => {}
            _ => {
                return Err(
                    "--save needs a deliberate --reason \"…\" explaining the baseline change"
                        .into(),
                );
            }
        }
    }

    let measured = measure()?;
    let document = baseline_document(
        &measured,
        args.reason.as_deref().map(str::trim),
        args.save.then(unix_now),
    );

    if args.save {
        let path = &args.baseline;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
        }
        let mut text = serde_json::to_string_pretty(&document)
            .map_err(|error| format!("cannot serialise the baseline: {error}"))?;
        text.push('\n');
        std::fs::write(path, text)
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
        eprintln!("xtask bench: wrote baseline to {}", path.display());
        return Ok(ExitCode::SUCCESS);
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&document)
            .map_err(|error| format!("cannot serialise the measurements: {error}"))?
    );

    if args.check {
        let baseline = read_baseline(&args.baseline)?;
        return Ok(report_check(&baseline, &measured));
    }
    Ok(ExitCode::SUCCESS)
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

fn baseline_document(
    measured: &Measurements,
    reason: Option<&str>,
    timestamp: Option<u64>,
) -> Value {
    let mut object = Map::new();
    object.insert("schema".into(), json!(BASELINE_SCHEMA));
    object.insert("commit".into(), json!(git_commit()));
    if let Some(timestamp) = timestamp {
        object.insert("measured_at_unix".into(), json!(timestamp));
    }
    if let Some(reason) = reason {
        object.insert("reason".into(), json!(reason));
    }
    object.insert("environment".into(), measured.environment.to_json());
    object.insert("metrics".into(), measured.to_json());
    Value::Object(object)
}

fn git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

// ---------------------------------------------------------------------------
// Measurements
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Environment {
    gpu_adapter: Option<String>,
}

impl Environment {
    fn to_json(&self) -> Value {
        json!({ "gpu_adapter": self.gpu_adapter })
    }
}

#[derive(Clone, Debug)]
struct Measurements {
    advection_2d_order: f64,
    advection_3d_order: f64,
    hot_sphere_energy_drift: f64,
    tissue_oxygen_drift: f64,
    mpm_wave_speed_error: f64,
    ssa_diffusion_length: f64,
    gpu_f32_throughput: Option<f64>,
    environment: Environment,
}

impl Measurements {
    fn to_json(&self) -> Value {
        json!({
            "advection_2d_order": self.advection_2d_order,
            "advection_3d_order": self.advection_3d_order,
            "hot_sphere_energy_drift": self.hot_sphere_energy_drift,
            "tissue_oxygen_drift": self.tissue_oxygen_drift,
            "mpm_wave_speed_error": self.mpm_wave_speed_error,
            "ssa_diffusion_length": self.ssa_diffusion_length,
            "gpu_f32_throughput": self.gpu_f32_throughput,
        })
    }
}

fn measure() -> Result<Measurements, String> {
    eprintln!("xtask bench: advection refinement (2D)…");
    let advection_2d_order = advection_order_2d();

    eprintln!("xtask bench: advection refinement (3D)…");
    let advection_3d_order = advection_order_3d();

    eprintln!("xtask bench: hot-sphere energy drift (5 s)…");
    let hot_sphere_energy_drift = hot_sphere_drift();

    eprintln!("xtask bench: tissue oxygen balance…");
    let tissue_oxygen_drift = tissue_drift()?;

    eprintln!("xtask bench: MPM bar wave speed…");
    let mpm_wave_speed_error = mpm_wave_speed_error();

    eprintln!("xtask bench: spatial-SSA diffusion length…");
    let ssa_diffusion_length = ssa_diffusion_length();

    eprintln!("xtask bench: GPU stencil throughput…");
    let (gpu_f32_throughput, gpu_adapter) = gpu_throughput();

    Ok(Measurements {
        advection_2d_order,
        advection_3d_order,
        hot_sphere_energy_drift,
        tissue_oxygen_drift,
        mpm_wave_speed_error,
        ssa_diffusion_length,
        gpu_f32_throughput,
        environment: Environment { gpu_adapter },
    })
}

// --- advection -------------------------------------------------------------

const ADVECTION_SPEED_2D: [f64; 2] = [0.25, 0.125];
const ADVECTION_SPEED_3D: [f64; 3] = [0.25, 0.125, 0.05];
const ADVECTION_SIGMA: f64 = 0.08;
const ADVECTION_CENTRE_2D: [f64; 2] = [0.3, 0.3];
const ADVECTION_CENTRE_3D: [f64; 3] = [0.3, 0.3, 0.5];
const ADVECTION_FINAL_TIME: f64 = 0.2;

fn gaussian_2d(x: f64, y: f64) -> f64 {
    let dx = x - ADVECTION_CENTRE_2D[0];
    let dy = y - ADVECTION_CENTRE_2D[1];
    (-(dx * dx + dy * dy) / (2.0 * ADVECTION_SIGMA * ADVECTION_SIGMA)).exp()
}

fn gaussian_3d(x: f64, y: f64, z: f64) -> f64 {
    let dx = x - ADVECTION_CENTRE_3D[0];
    let dy = y - ADVECTION_CENTRE_3D[1];
    let dz = z - ADVECTION_CENTRE_3D[2];
    (-(dx * dx + dy * dy + dz * dz) / (2.0 * ADVECTION_SIGMA * ADVECTION_SIGMA)).exp()
}

fn advection_2d_error(n: usize) -> f64 {
    let grid = Grid2D::square(1.0, n).unwrap();
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, gaussian_2d);
    field.set_bounds(Bounds::periodic());
    let model =
        AdvectionDiffusion::uniform(&grid, ADVECTION_SPEED_2D, 0.0).with_bounds(Bounds::periodic());

    let dt = CflControl::new(0.5)
        .clamp_dt(ADVECTION_FINAL_TIME, &model)
        .expect("uniform flow has a finite CFL limit");
    let steps = (ADVECTION_FINAL_TIME / dt).round() as usize;

    let mut ledger = ConservationLedger::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    if report.mass_drift_relative() > 1.0e-12 {
        eprintln!(
            "xtask bench: warning: 2D advection n={n} mass drift {:e}",
            report.mass_drift_relative()
        );
    }

    let time = dt * steps as f64;
    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let target = gaussian_2d(
            x - ADVECTION_SPEED_2D[0] * time,
            y - ADVECTION_SPEED_2D[1] * time,
        );
        let difference = state.value(i as isize, j as isize) - target;
        error += difference * difference;
        norm += target * target;
    }
    (error / norm).sqrt()
}

fn advection_3d_error(n: usize) -> f64 {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, gaussian_3d);
    field.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, ADVECTION_SPEED_3D, 0.0)
        .with_bounds(Bounds3D::periodic());

    let dt = CflControl3D::new(0.5)
        .clamp_dt(ADVECTION_FINAL_TIME, &model)
        .expect("uniform flow has a finite CFL limit");
    let steps = (ADVECTION_FINAL_TIME / dt).round() as usize;

    let mut ledger = ConservationLedger3D::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    if report.mass_drift_relative() > 1.0e-12 {
        eprintln!(
            "xtask bench: warning: 3D advection n={n} mass drift {:e}",
            report.mass_drift_relative()
        );
    }

    let time = dt * steps as f64;
    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let target = gaussian_3d(
            x - ADVECTION_SPEED_3D[0] * time,
            y - ADVECTION_SPEED_3D[1] * time,
            z - ADVECTION_SPEED_3D[2] * time,
        );
        let difference = state.value(i as isize, j as isize, k as isize) - target;
        error += difference * difference;
        norm += target * target;
    }
    (error / norm).sqrt()
}

/// Mean observed order of accuracy across a refinement study.
fn refinement_order(mut error_of: impl FnMut(usize) -> f64, sizes: &[usize]) -> f64 {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for &n in sizes {
        let error = error_of(n);
        if let Some(previous) = previous {
            orders.push((previous / error).log2());
        }
        eprintln!("xtask bench:   n={n:3} relative L2 = {error:e}");
        previous = Some(error);
    }
    orders.iter().sum::<f64>() / orders.len() as f64
}

fn advection_order_2d() -> f64 {
    refinement_order(advection_2d_error, &[32, 64, 128, 256])
}

fn advection_order_3d() -> f64 {
    refinement_order(advection_3d_error, &[24, 48, 96])
}

// --- hot sphere ------------------------------------------------------------

fn hot_sphere_drift() -> f64 {
    let mut case = HotSphereCase::standard();
    let run = case
        .run(DURATION, &CflControl::new(0.5), 0.02)
        .expect("the reference hot-sphere run is valid");
    eprintln!(
        "xtask bench:   {} steps, simulated {:.3} s, energy drift {:e}",
        run.steps,
        run.simulated_time,
        run.conservation.energy_drift_relative()
    );
    run.conservation.energy_drift_relative()
}

// --- tissue ----------------------------------------------------------------

/// Runs the tissue example through the `physis` binary (the same fixture the
/// CLI acceptance test uses) and returns the oxygen mass-balance residual.
fn tissue_drift() -> Result<f64, String> {
    let binary = physis_binary()?;
    let root = workspace_root();
    let output = Command::new(&binary)
        .args(["run", "examples/tissue_oxygen_2d.phys", "--json"])
        .current_dir(&root)
        .output()
        .map_err(|error| format!("cannot run {}: {error}", binary.display()))?;
    if !output.status.success() {
        return Err(format!(
            "`physis run examples/tissue_oxygen_2d.phys --json` failed with {}:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let body = String::from_utf8(output.stdout)
        .map_err(|error| format!("the tissue report is not UTF-8: {error}"))?;
    let document: Value = serde_json::from_str(&body)
        .map_err(|error| format!("cannot parse the tissue JSON report: {error}\n{body}"))?;
    let drift = document
        .get("o2_conservation_relative")
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("the tissue report has no o2_conservation_relative:\n{body}"))?;
    let depth = document
        .get("penetration_depth")
        .and_then(Value::as_f64)
        .unwrap_or(f64::NAN);
    eprintln!(
        "xtask bench:   oxygen drift {:e}, penetration depth {depth:e} m",
        drift
    );
    Ok(drift)
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives inside the workspace")
        .to_path_buf()
}

/// Locates the `physis` binary, building the CLI if no binary exists yet.
fn physis_binary() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("PHYSIS_BIN").map(PathBuf::from) {
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!("PHYSIS_BIN={} is not a file", path.display()));
    }

    let exe = if cfg!(windows) {
        "physis.exe"
    } else {
        "physis"
    };
    let root = workspace_root();
    let mut candidates = Vec::new();
    if let Ok(current) = std::env::current_exe()
        && let Some(directory) = current.parent()
    {
        candidates.push(directory.join(exe));
    }
    for profile in ["release", "debug"] {
        candidates.push(root.join("target").join(profile).join(exe));
    }
    if let Some(path) = candidates.into_iter().find(|path| path.is_file()) {
        return Ok(path);
    }

    eprintln!("xtask bench: building physis-cli so the tissue example can run");
    let mut command = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    command.args(["build", "--quiet", "-p", "physis-cli"]);
    if !cfg!(debug_assertions) {
        command.arg("--release");
    }
    let status = command
        .current_dir(&root)
        .status()
        .map_err(|error| format!("cannot invoke cargo: {error}"))?;
    if !status.success() {
        return Err(format!("`cargo build -p physis-cli` failed with {status}"));
    }

    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let built = root.join("target").join(profile).join(exe);
    if built.is_file() {
        Ok(built)
    } else {
        Err(format!(
            "built physis-cli but no binary at {}; set PHYSIS_BIN",
            built.display()
        ))
    }
}

// --- MPM -------------------------------------------------------------------

const BAR_LENGTH: f64 = 0.5;
const BAR_WIDTH: f64 = 0.04;
const BAR_CELLS: usize = 25;
const BAR_POISSON: f64 = 0.35;
const BAR_YOUNGS: f64 = 1.0e5;
const BAR_DENSITY: f64 = 1000.0;
const BAR_AMPLITUDE: f64 = 0.002;
const BAR_PADDING: usize = 3;

fn bar_case() -> (Mpm, Vec<f64>, Vec<f64>, f64) {
    let material = NeoHookean::from_youngs(BAR_YOUNGS, BAR_POISSON, BAR_DENSITY).unwrap();
    let dx = BAR_LENGTH / BAR_CELLS as f64;
    let pad = BAR_PADDING as f64 * dx;
    let across = (BAR_WIDTH / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        BAR_LENGTH + pad,
        BAR_WIDTH + pad,
        BAR_WIDTH + pad,
        BAR_CELLS + 2 * BAR_PADDING,
        across + 2 * BAR_PADDING,
        across + 2 * BAR_PADDING,
    )
    .unwrap();
    let mut particles = block(
        [0.0, 0.0, 0.0],
        [BAR_LENGTH, BAR_WIDTH, BAR_WIDTH],
        dx,
        BAR_DENSITY,
    )
    .unwrap();
    let mut reference = Vec::with_capacity(particles.len());
    for particle in particles.iter_mut() {
        let phase = std::f64::consts::PI * particle.position[0] / BAR_LENGTH;
        let strain = -BAR_AMPLITUDE * std::f64::consts::PI / BAR_LENGTH * phase.sin();
        reference.push(particle.position[0]);
        particle.position[0] += BAR_AMPLITUDE * phase.cos();
        particle.deformation = Mat3::diag([
            1.0 + strain,
            1.0 - BAR_POISSON * strain,
            1.0 - BAR_POISSON * strain,
        ]);
    }
    let weights = reference
        .iter()
        .map(|x| (std::f64::consts::PI * x / BAR_LENGTH).cos())
        .collect();
    let dt = 0.2 * dx / material.dilatational_wave_speed();
    (
        Mpm::new(geometry, material, particles, MpmConfig::new(dt)),
        reference,
        weights,
        dt,
    )
}

fn mpm_wave_speed_error() -> f64 {
    let (mut mpm, reference, weights, dt) = bar_case();
    let norm: f64 = weights
        .iter()
        .map(|weight| weight * weight)
        .sum::<f64>()
        .max(f64::MIN_POSITIVE);
    let steps = (0.25 / dt) as usize;

    let mut times = Vec::with_capacity(steps);
    let mut modal = Vec::with_capacity(steps);
    for step in 0..steps {
        let q: f64 = mpm
            .particles()
            .iter()
            .zip(&reference)
            .zip(&weights)
            .map(|((particle, x0), weight)| (particle.position[0] - x0) * weight)
            .sum::<f64>()
            / norm;
        times.push(step as f64 * dt);
        modal.push(q);
        mpm.step().unwrap();
    }

    let mut crossings = Vec::new();
    for index in 1..modal.len() {
        let (previous, current) = (modal[index - 1], modal[index]);
        if previous == 0.0 || previous.signum() != current.signum() {
            let fraction = previous / (previous - current);
            crossings.push(times[index - 1] + fraction * dt);
        }
    }
    let half_periods: Vec<f64> = crossings.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let half_period = half_periods.iter().sum::<f64>() / half_periods.len() as f64;
    let period = 2.0 * half_period;

    let measured = 2.0 * BAR_LENGTH / period;
    let expected = mpm.material().bar_wave_speed();
    let relative = (measured - expected) / expected;
    eprintln!(
        "xtask bench:   measured {measured:.4} m/s, sqrt(E/rho) {expected:.4} m/s, error {relative:+.4}"
    );
    relative
}

// --- spatial SSA -----------------------------------------------------------

/// Reaction–diffusion length from a log-linear fit of the mean profile.
fn fitted_length(means: &[f64], from: usize, to: usize) -> f64 {
    let xs: Vec<f64> = (from..=to).map(|x| x as f64).collect();
    let ys: Vec<f64> = (from..=to).map(|x| means[x].ln()).collect();
    let count = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / count;
    let mean_y = ys.iter().sum::<f64>() / count;
    let mut covariance = 0.0;
    let mut variance = 0.0;
    for (x, y) in xs.iter().zip(&ys) {
        covariance += (x - mean_x) * (y - mean_y);
        variance += (x - mean_x) * (x - mean_x);
    }
    -variance / covariance
}

fn ssa_diffusion_length() -> f64 {
    let decay = 1.0;
    let diffusivity = 9.0;
    let cells_x = 14;
    let rows = 4;
    let source = 16_u64;

    let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(decay)),
    )
    .unwrap();
    let grid = SpatialGrid::new(
        cells_x,
        rows,
        1.0,
        1.0,
        Diffusivity::PerSpecies(vec![diffusivity, 0.0]),
    )
    .unwrap();
    let mut solver = SpatialSsa::new(net, grid, 0x5EED).unwrap();

    let mut sources = Vec::new();
    for y in 0..rows {
        sources.push(Cell::new(0, y as i64));
    }
    solver.seed_cells(&sources, &[source, 0]).unwrap();
    for &cell in &sources {
        solver.pin(cell).unwrap();
    }

    solver.run(100.0, 1.0).unwrap();
    solver.reset_statistics();
    solver.run(500.0, 1.0).unwrap();

    let mut profile = vec![0.0; cells_x];
    for (x, mean) in profile.iter_mut().enumerate() {
        let mut sum = 0.0;
        for y in 0..rows {
            sum += solver.mean_counts(Cell::new(x as i64, y as i64)).unwrap()[0];
        }
        *mean = sum / rows as f64;
    }
    let fitted = fitted_length(&profile, 1, 6);
    eprintln!("xtask bench:   fitted length {fitted:.3} cells (analytic 3.000)");
    fitted
}

// --- GPU -------------------------------------------------------------------

const GPU_WIDTH: u32 = 512;
const GPU_HEIGHT: u32 = 512;
const GPU_ITERATIONS: u32 = 100;
const GPU_WARMUP: u32 = 5;
/// Timed batches; the median is reported so one scheduling hiccup cannot
/// move the baseline.
const GPU_SAMPLES: usize = 5;

/// Plain-`f32` stencil throughput in cells per second, plus the adapter name.
///
/// Returns `(None, None)` when no adapter is available, so the metric is
/// skipped on machines and CI runners without a GPU.
fn gpu_throughput() -> (Option<f64>, Option<String>) {
    let device = match Device::new() {
        Ok(device) => device,
        Err(error) => {
            eprintln!("xtask bench:   skipped, no usable GPU adapter ({error})");
            return (None, None);
        }
    };
    let adapter = device.info().name.clone();
    if cfg!(debug_assertions) {
        eprintln!(
            "xtask bench:   skipped, {adapter} timing needs an optimised build (use --release)"
        );
        return (None, Some(adapter));
    }
    let grid = match Grid::new(GPU_WIDTH, GPU_HEIGHT) {
        Ok(grid) => grid,
        Err(error) => {
            eprintln!("xtask bench:   skipped, cannot build the grid ({error})");
            return (None, Some(adapter));
        }
    };
    let field = smooth_field(grid);
    let mut solver = match StencilSolver::new(&device, grid) {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("xtask bench:   skipped, cannot build the stencil solver ({error})");
            return (None, Some(adapter));
        }
    };
    if let Err(error) = solver.upload(&field) {
        eprintln!("xtask bench:   skipped, upload failed ({error})");
        return (None, Some(adapter));
    }
    if let Err(error) = solver.step(GPU_WARMUP) {
        eprintln!("xtask bench:   skipped, warm-up failed ({error})");
        return (None, Some(adapter));
    }

    let cells = grid.cells() as f64 * f64::from(GPU_ITERATIONS);
    let mut samples = Vec::with_capacity(GPU_SAMPLES);
    for _ in 0..GPU_SAMPLES {
        let started = Instant::now();
        if let Err(error) = solver.step(GPU_ITERATIONS) {
            eprintln!("xtask bench:   skipped, timed steps failed ({error})");
            return (None, Some(adapter));
        }
        samples.push(cells / started.elapsed().as_secs_f64().max(f64::MIN_POSITIVE));
    }
    samples.sort_by(f64::total_cmp);
    let throughput = samples[samples.len() / 2];
    eprintln!(
        "xtask bench:   {adapter}: {throughput:.3e} cells/s (median of {GPU_SAMPLES}, min {:.3e})",
        samples[0]
    );
    (Some(throughput), Some(adapter))
}

// ---------------------------------------------------------------------------
// Baseline comparison
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Status {
    Pass,
    Fail(String),
    Skip(String),
}

#[derive(Debug)]
struct Outcome {
    metric: &'static str,
    baseline: Option<f64>,
    measured: Option<f64>,
    band: String,
    status: Status,
}

fn read_baseline(path: &Path) -> Result<Measurements, String> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        format!(
            "cannot read the baseline at {}: {error}\n          run `cargo run -p xtask -- bench --save --reason \"…\"` to create it",
            path.display()
        )
    })?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|error| format!("{} is not valid JSON: {error}", path.display()))?;
    let schema = document.get("schema").and_then(Value::as_u64).unwrap_or(0);
    if schema != BASELINE_SCHEMA {
        return Err(format!(
            "{} has schema {schema}, expected {BASELINE_SCHEMA}",
            path.display()
        ));
    }
    let metrics = document
        .get("metrics")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{} has no `metrics` object", path.display()))?;
    let required = |key: &str| -> Result<f64, String> {
        metrics
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("{} is missing the metric `{key}`", path.display()))
    };
    let environment = document.get("environment");
    Ok(Measurements {
        advection_2d_order: required("advection_2d_order")?,
        advection_3d_order: required("advection_3d_order")?,
        hot_sphere_energy_drift: required("hot_sphere_energy_drift")?,
        tissue_oxygen_drift: required("tissue_oxygen_drift")?,
        mpm_wave_speed_error: required("mpm_wave_speed_error")?,
        ssa_diffusion_length: required("ssa_diffusion_length")?,
        gpu_f32_throughput: metrics.get("gpu_f32_throughput").and_then(Value::as_f64),
        environment: Environment {
            gpu_adapter: environment
                .and_then(|environment| environment.get("gpu_adapter"))
                .and_then(Value::as_str)
                .map(str::to_owned),
        },
    })
}

fn absolute_band(metric: &'static str, baseline: f64, measured: f64, band: f64) -> Outcome {
    let detail = format!("{measured:.6} vs {baseline:.6} (allowed ±{band:.3})");
    let status = if (measured - baseline).abs() <= band {
        Status::Pass
    } else {
        Status::Fail(detail.clone())
    };
    Outcome {
        metric,
        baseline: Some(baseline),
        measured: Some(measured),
        band: format!("±{band:.3} absolute"),
        status,
    }
}

fn drift_band(metric: &'static str, baseline: f64, measured: f64) -> Outcome {
    let allowed = (DRIFT_FACTOR * baseline.abs()).max(DRIFT_FLOOR);
    let detail = format!(
        "{measured:e} vs baseline {baseline:e} (allowed ≤ {allowed:e} = {}× baseline clamped to {DRIFT_FLOOR:e})",
        DRIFT_FACTOR
    );
    let status = if measured.abs() <= allowed {
        Status::Pass
    } else {
        Status::Fail(detail.clone())
    };
    Outcome {
        metric,
        baseline: Some(baseline),
        measured: Some(measured),
        band: format!("= max({DRIFT_FACTOR}× baseline, {DRIFT_FLOOR:e})"),
        status,
    }
}

fn relative_band(metric: &'static str, baseline: f64, measured: f64, fraction: f64) -> Outcome {
    let allowed = fraction * baseline.abs();
    let detail = format!(
        "{measured:.6} vs baseline {baseline:.6} (allowed ±{allowed:.6} = ±{:.0}%)",
        fraction * 100.0
    );
    let status = if (measured - baseline).abs() <= allowed {
        Status::Pass
    } else {
        Status::Fail(detail.clone())
    };
    Outcome {
        metric,
        baseline: Some(baseline),
        measured: Some(measured),
        band: format!("within ±{:.0}% of baseline", fraction * 100.0),
        status,
    }
}

fn compare(baseline: &Measurements, measured: &Measurements) -> Vec<Outcome> {
    let mut outcomes = vec![
        absolute_band(
            "advection_2d_order",
            baseline.advection_2d_order,
            measured.advection_2d_order,
            ORDER_BAND,
        ),
        absolute_band(
            "advection_3d_order",
            baseline.advection_3d_order,
            measured.advection_3d_order,
            ORDER_BAND,
        ),
        drift_band(
            "hot_sphere_energy_drift",
            baseline.hot_sphere_energy_drift,
            measured.hot_sphere_energy_drift,
        ),
        drift_band(
            "tissue_oxygen_drift",
            baseline.tissue_oxygen_drift,
            measured.tissue_oxygen_drift,
        ),
        absolute_band(
            "mpm_wave_speed_error",
            baseline.mpm_wave_speed_error,
            measured.mpm_wave_speed_error,
            MPM_ERROR_BAND,
        ),
        relative_band(
            "ssa_diffusion_length",
            baseline.ssa_diffusion_length,
            measured.ssa_diffusion_length,
            SSA_LENGTH_BAND,
        ),
    ];
    outcomes.push(gpu_outcome(baseline, measured));
    outcomes
}

fn gpu_outcome(baseline: &Measurements, measured: &Measurements) -> Outcome {
    let metric = "gpu_f32_throughput";
    match (&baseline.gpu_f32_throughput, &measured.gpu_f32_throughput) {
        (Some(baseline_value), Some(measured_value)) => {
            if baseline.environment.gpu_adapter != measured.environment.gpu_adapter {
                Outcome {
                    metric,
                    baseline: Some(*baseline_value),
                    measured: Some(*measured_value),
                    band: format!("within ±{:.0}% of baseline", THROUGHPUT_BAND * 100.0),
                    status: Status::Skip(format!(
                        "adapter changed ({} -> {})",
                        baseline
                            .environment
                            .gpu_adapter
                            .as_deref()
                            .unwrap_or("unknown"),
                        measured
                            .environment
                            .gpu_adapter
                            .as_deref()
                            .unwrap_or("unknown")
                    )),
                }
            } else {
                relative_band(metric, *baseline_value, *measured_value, THROUGHPUT_BAND)
            }
        }
        (None, None) => Outcome {
            metric,
            baseline: None,
            measured: None,
            band: format!("within ±{:.0}% of baseline", THROUGHPUT_BAND * 100.0),
            status: Status::Skip(
                "no throughput measured on this run (no adapter or unoptimised build)".into(),
            ),
        },
        (None, Some(_)) => Outcome {
            metric,
            baseline: None,
            measured: measured.gpu_f32_throughput,
            band: format!("within ±{:.0}% of baseline", THROUGHPUT_BAND * 100.0),
            status: Status::Skip("baseline has no GPU measurement".into()),
        },
        (Some(_), None) => Outcome {
            metric,
            baseline: baseline.gpu_f32_throughput,
            measured: None,
            band: format!("within ±{:.0}% of baseline", THROUGHPUT_BAND * 100.0),
            status: Status::Skip(
                "no throughput measured on this run (no adapter or unoptimised build)".into(),
            ),
        },
    }
}

fn report_check(baseline: &Measurements, measured: &Measurements) -> ExitCode {
    let outcomes = compare(baseline, measured);
    let mut failures = Vec::new();
    let mut report = Map::new();

    eprintln!(
        "xtask bench --check: comparing {} metric(s)",
        METRIC_KEYS.len()
    );
    for outcome in &outcomes {
        match &outcome.status {
            Status::Pass => eprintln!(
                "  ok       {:<24} {:>12}  (band {})",
                outcome.metric,
                format_metric(outcome.measured),
                outcome.band
            ),
            Status::Skip(reason) => eprintln!(
                "  skipped  {:<24} {:>12}  ({reason})",
                outcome.metric,
                format_metric(outcome.measured)
            ),
            Status::Fail(detail) => {
                eprintln!("  BREACH   {:<24} {detail}", outcome.metric);
                failures.push(json!({
                    "metric": outcome.metric,
                    "baseline": outcome.baseline,
                    "measured": outcome.measured,
                    "band": outcome.band,
                    "detail": detail,
                }));
            }
        }
        let mut entry = Map::new();
        entry.insert("baseline".into(), json!(outcome.baseline));
        entry.insert("measured".into(), json!(outcome.measured));
        entry.insert("band".into(), json!(outcome.band));
        entry.insert(
            "status".into(),
            json!(match &outcome.status {
                Status::Pass => "pass",
                Status::Fail(_) => "fail",
                Status::Skip(_) => "skipped",
            }),
        );
        if let Status::Skip(reason) = &outcome.status {
            entry.insert("reason".into(), json!(reason));
        }
        report.insert(outcome.metric.to_owned(), Value::Object(entry));
    }

    let breached = !failures.is_empty();
    let document = json!({
        "status": if breached { "breach" } else { "ok" },
        "failures": failures,
        "metrics": report,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&document).expect("the check report serialises")
    );
    if failures.is_empty() {
        eprintln!("xtask bench --check: all metrics within their bands");
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "xtask bench --check: {} metric(s) outside their bands",
            failures.len()
        );
        ExitCode::FAILURE
    }
}

fn format_metric(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.6e}"),
        None => "-".into(),
    }
}

// Keep the metric list honest: every key in `METRIC_KEYS` must reach the JSON.
#[cfg(test)]
mod tests {
    use super::*;

    fn healthy() -> Measurements {
        Measurements {
            advection_2d_order: 2.0,
            advection_3d_order: 2.0,
            hot_sphere_energy_drift: 1.0e-16,
            tissue_oxygen_drift: 3.0e-16,
            mpm_wave_speed_error: -0.0014,
            ssa_diffusion_length: 3.003,
            gpu_f32_throughput: Some(1.0e9),
            environment: Environment {
                gpu_adapter: Some("Test Adapter".into()),
            },
        }
    }

    fn failures(baseline: &Measurements, measured: &Measurements) -> Vec<&'static str> {
        compare(baseline, measured)
            .into_iter()
            .filter_map(|outcome| match outcome.status {
                Status::Fail(_) => Some(outcome.metric),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn every_metric_key_is_compared() {
        let outcomes = compare(&healthy(), &healthy());
        assert_eq!(outcomes.len(), METRIC_KEYS.len());
        for key in METRIC_KEYS {
            assert!(
                outcomes.iter().any(|outcome| outcome.metric == key),
                "metric `{key}` is not compared"
            );
        }
        assert!(failures(&healthy(), &healthy()).is_empty());
    }

    #[test]
    fn an_order_outside_the_band_fails() {
        let baseline = healthy();
        let mut measured = healthy();
        measured.advection_2d_order = 1.75;
        assert_eq!(failures(&baseline, &measured), ["advection_2d_order"]);

        let mut measured = healthy();
        measured.advection_3d_order = 2.25;
        assert_eq!(failures(&baseline, &measured), ["advection_3d_order"]);
    }

    #[test]
    fn a_drift_more_than_ten_times_the_baseline_fails() {
        let mut baseline = healthy();
        baseline.hot_sphere_energy_drift = 1.0e-13;
        let mut measured = healthy();
        measured.hot_sphere_energy_drift = 1.1e-12;
        assert_eq!(failures(&baseline, &measured), ["hot_sphere_energy_drift"]);

        // Ten times exactly is still allowed; the floor keeps round-off
        // baselines guarded rather than setting a zero-width band.
        let mut measured = healthy();
        measured.hot_sphere_energy_drift = 1.0e-12;
        assert!(failures(&baseline, &measured).is_empty());

        let mut baseline = healthy();
        baseline.tissue_oxygen_drift = 0.0;
        let mut measured = healthy();
        measured.tissue_oxygen_drift = 1.0e-9;
        assert_eq!(failures(&baseline, &measured), ["tissue_oxygen_drift"]);
    }

    #[test]
    fn a_slower_throughput_fails_and_a_different_adapter_skips() {
        let baseline = healthy();
        let mut measured = healthy();
        measured.gpu_f32_throughput = Some(0.6e9);
        assert_eq!(failures(&baseline, &measured), ["gpu_f32_throughput"]);

        measured.gpu_f32_throughput = Some(0.75e9);
        assert!(failures(&baseline, &measured).is_empty());

        let mut measured = healthy();
        measured.gpu_f32_throughput = Some(0.4e9);
        measured.environment.gpu_adapter = Some("Another Adapter".into());
        assert!(failures(&baseline, &measured).is_empty());

        let mut measured = healthy();
        measured.gpu_f32_throughput = None;
        measured.environment.gpu_adapter = None;
        assert!(failures(&baseline, &measured).is_empty());
    }

    #[test]
    fn mpm_and_ssa_bands_catch_a_regression() {
        let baseline = healthy();
        let mut measured = healthy();
        measured.mpm_wave_speed_error = 0.02;
        assert_eq!(failures(&baseline, &measured), ["mpm_wave_speed_error"]);

        let mut measured = healthy();
        measured.ssa_diffusion_length = 3.4;
        assert_eq!(failures(&baseline, &measured), ["ssa_diffusion_length"]);
    }

    #[test]
    fn a_baseline_round_trip_preserves_the_metrics() {
        let measured = healthy();
        let document = baseline_document(&measured, Some("test"), Some(0));
        let parsed = serde_json::to_string(&document).unwrap();
        let path =
            std::env::temp_dir().join(format!("physis-baseline-{}.json", std::process::id()));
        std::fs::write(&path, parsed).unwrap();
        let loaded = read_baseline(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.advection_2d_order, measured.advection_2d_order);
        assert_eq!(loaded.environment, measured.environment);
        assert_eq!(loaded.gpu_f32_throughput, measured.gpu_f32_throughput);
    }
}
