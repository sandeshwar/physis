//! Repository tasks for Physis.
//!
//! `xtask bench` re-measures the numbers the project's claims rest on, prints
//! them as JSON, and compares them with the committed baseline in
//! `docs/benchmarks.json`. The measurements mirror the fixtures in the crate
//! test suites (each metric names its source test in `docs/benchmarks.md`), so
//! a regression shows up both as a failing test and as a failing baseline
//! check with an explicit tolerance band.

#[path = "../../scripts/cargo_artifact.rs"]
mod cargo_artifact;

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand};
use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{
    Brinkman3D, Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{
    AdvectionDiffusion, AdvectionDiffusion3D, AdvectionScheme, Bc, Bounds, Bounds3D, CflControl,
    CflControl3D, ConservationLedger, ConservationLedger3D, DURATION, FaceVector3D, Grid2D, Grid3D,
    HeatCapacity3D, HotSphereCase, Location, Location3D, Material, Region3D, Scalar2D, Scalar3D,
};
use physis_gpu::{
    AdvectionScheme3D, CoupledModel3D, Device, DsTransportSolver3D, Grid, Grid3D as GpuGrid3D,
    StencilSolver, TimeScheme3D, smooth_field,
};
use physis_mpm::{Mat3, Mpm, MpmConfig, NeoHookean, block};
use physis_reaction::bridge::Wall;
use physis_reaction::spatial::{Diffusivity, SpatialGrid, SpatialSsa};
use physis_reaction::spatial3d::{SpatialGrid3, SpatialSsa3, WallSide3};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
use physis_space::{Cell, Cell3};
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
/// Allowed absolute change of the 3D pressure warm CG iteration count.
const PRESSURE_ITERATIONS_BAND: f64 = 3.0;
/// Allowed absolute change of the 2D cavity error against Ghia.
const CAVITY_ERROR_BAND: f64 = 0.01;
/// Allowed absolute change of the 3D cavity mid-plane error against 2D.
const CAVITY_3D_ERROR_BAND: f64 = 0.01;
/// Allowed relative change of the 3D conjugate temperature error.
const CONJUGATE_ERROR_BAND: f64 = 0.20;
/// Allowed relative change of the 3D Rayleigh-Benard critical Rayleigh number.
const RAYLEIGH_CRITICAL_BAND: f64 = 0.05;
/// Allowed relative change of the 3D natural-convection plume peak speed.
const PLUME_PEAK_BAND: f64 = 0.20;
/// Allowed absolute change of the tau-leap relative error against the continuum.
const TAU_ACCURACY_BAND: f64 = 0.01;
/// Allowed relative change of the tau-leap speedup over exact SSA.
const TAU_SPEEDUP_BAND: f64 = 0.50;

const METRIC_KEYS: [&str; 18] = [
    "advection_2d_order",
    "advection_3d_order",
    "hot_sphere_energy_drift",
    "tissue_oxygen_drift",
    "mpm_wave_speed_error",
    "ssa_diffusion_length",
    "gpu_f32_throughput",
    "coupled3d_gpu_throughput",
    "pressure_3d_warm_iterations",
    "cavity_2d_ghia_error",
    "cavity_3d_midplane_error",
    "conjugate_3d_temperature_error",
    "mms_coupled_velocity_order",
    "mms_coupled3d_temperature_order",
    "rayleigh_benard3d_critical_ra",
    "natural_convection3d_plume_peak",
    "tau_leap_accuracy",
    "tau_leap_speedup",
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
    coupled3d_gpu_throughput: Option<f64>,
    pressure_3d_warm_iterations: f64,
    cavity_2d_ghia_error: f64,
    cavity_3d_midplane_error: f64,
    conjugate_3d_temperature_error: f64,
    mms_coupled_velocity_order: f64,
    mms_coupled3d_temperature_order: f64,
    rayleigh_benard3d_critical_ra: f64,
    natural_convection3d_plume_peak: f64,
    tau_leap_accuracy: f64,
    tau_leap_speedup: Option<f64>,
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
            "coupled3d_gpu_throughput": self.coupled3d_gpu_throughput,
            "pressure_3d_warm_iterations": self.pressure_3d_warm_iterations,
            "cavity_2d_ghia_error": self.cavity_2d_ghia_error,
            "cavity_3d_midplane_error": self.cavity_3d_midplane_error,
            "conjugate_3d_temperature_error": self.conjugate_3d_temperature_error,
            "mms_coupled_velocity_order": self.mms_coupled_velocity_order,
            "mms_coupled3d_temperature_order": self.mms_coupled3d_temperature_order,
            "rayleigh_benard3d_critical_ra": self.rayleigh_benard3d_critical_ra,
            "natural_convection3d_plume_peak": self.natural_convection3d_plume_peak,
            "tau_leap_accuracy": self.tau_leap_accuracy,
            "tau_leap_speedup": self.tau_leap_speedup,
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

    eprintln!("xtask bench: 3D coupled GPU throughput (32³)…");
    let coupled3d_gpu_throughput = coupled3d_gpu_throughput();

    eprintln!("xtask bench: 3D pressure iterations (32³)…");
    let pressure_3d_warm_iterations = pressure_3d_warm_iterations();

    eprintln!("xtask bench: 2D cavity error against Ghia (16²)…");
    let cavity_2d_ghia_error = cavity_2d_ghia_error();

    eprintln!("xtask bench: 3D cavity mid-plane error (16³)…");
    let cavity_3d_midplane_error = cavity_3d_midplane_error();

    eprintln!("xtask bench: 3D conjugate error (n=48)…");
    let conjugate_3d_temperature_error = conjugate_3d_error(CONJUGATE_N);

    eprintln!("xtask bench: coupled MMS order (velocity)…");
    let mms_coupled_velocity_order = mms_coupled_velocity_order();

    eprintln!("xtask bench: coupled 3D MMS order (temperature)…");
    let mms_coupled3d_temperature_order = mms_coupled3d_temperature_order();

    eprintln!("xtask bench: 3D Rayleigh-Benard critical Ra…");
    let rayleigh_benard3d_critical_ra = rayleigh_benard3d_critical_ra();

    eprintln!("xtask bench: natural-convection 3D plume (n=12)…");
    let natural_convection3d_plume_peak = natural_convection3d_plume_peak(NATURAL_N);

    eprintln!("xtask bench: tau-leaping speed and accuracy…");
    let (tau_leap_accuracy, tau_leap_speedup) = tau_leap_metrics();

    Ok(Measurements {
        advection_2d_order,
        advection_3d_order,
        hot_sphere_energy_drift,
        tissue_oxygen_drift,
        mpm_wave_speed_error,
        ssa_diffusion_length,
        gpu_f32_throughput,
        coupled3d_gpu_throughput,
        pressure_3d_warm_iterations,
        cavity_2d_ghia_error,
        cavity_3d_midplane_error,
        conjugate_3d_temperature_error,
        mms_coupled_velocity_order,
        mms_coupled3d_temperature_order,
        rayleigh_benard3d_critical_ra,
        natural_convection3d_plume_peak,
        tau_leap_accuracy,
        tau_leap_speedup,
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

// --- 3D pressure -----------------------------------------------------------

const PRESSURE_N: usize = 32;
const PRESSURE_TOLERANCE: f64 = 1.0e-11;
const PRESSURE_DT: f64 = 1.0e-10;
const PRESSURE_SCALE: f64 = 1.0e-10;

/// Divergence-laden predictor over a sphere carved out of the box, the same
/// fixture `crates/physis-discir/tests/flow3d_pressure.rs` runs at 64³.
fn pressure_fixture(n: usize) -> (Grid3D, Region3D, FaceVector3D) {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let body = Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.16);
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    let mut x = Scalar3D::x_face(grid.clone());
    let mut y = Scalar3D::y_face(grid.clone());
    let mut z = Scalar3D::z_face(grid.clone());
    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let px = i as f64 * dx;
                let py = (j as f64 + 0.5) * dy;
                let pz = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * px).sin() * (PI * py).cos() * (PI * pz).cos()
                    + 0.05 * (3.0 * PI * px).sin() * (py - 0.5);
                let wall = i == 0 || i == n;
                let west = i > 0 && body.contains(i - 1, j, k);
                let east = i < n && body.contains(i, j, k);
                let value = if wall || west || east {
                    0.0
                } else {
                    PRESSURE_SCALE * raw
                };
                x.set_value(i, j, k, value);
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let px = (i as f64 + 0.5) * dx;
                let py = j as f64 * dy;
                let pz = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * px).cos() * (PI * py).sin() * (PI * pz).cos()
                    + 0.05 * (px - 0.5) * (2.0 * PI * py).sin();
                let wall = j == 0 || j == n;
                let south = j > 0 && body.contains(i, j - 1, k);
                let north = j < n && body.contains(i, j, k);
                let value = if wall || south || north {
                    0.0
                } else {
                    PRESSURE_SCALE * raw
                };
                y.set_value(i, j, k, value);
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let px = (i as f64 + 0.5) * dx;
                let py = (j as f64 + 0.5) * dy;
                let pz = k as f64 * dz;
                let raw = 0.2 * (PI * px).cos() * (PI * py).cos() * (PI * pz).sin()
                    + 0.03 * (PI * px).sin() * (py - 0.5) * (2.0 * PI * pz).cos();
                let wall = k == 0 || k == n;
                let back = k > 0 && body.contains(i, j, k - 1);
                let front = k < n && body.contains(i, j, k);
                let value = if wall || back || front {
                    0.0
                } else {
                    PRESSURE_SCALE * raw
                };
                z.set_value(i, j, k, value);
            }
        }
    }
    (grid, body, FaceVector3D { x, y, z })
}

/// Mean warm-started CG iterations of the multigrid-preconditioned 3D
/// pressure solve at `PRESSURE_N³`, after a cold first step.
fn pressure_3d_warm_iterations() -> f64 {
    let (grid, body, predict) = pressure_fixture(PRESSURE_N);
    let config = FlowConfig3D::new(0.0)
        .with_bounds(FlowBounds3D::no_slip())
        .with_advection(AdvectionScheme::Upwind)
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    let cfl = CflControl3D::default();

    let steps = 3usize;
    let mut cold_iterations = 0usize;
    let mut warm_iterations = 0usize;
    let mut worst_divergence: f64 = 0.0;
    let mut worst_residual: f64 = 0.0;
    for step in 0..steps {
        let scale = 1.0 + 1.0e-4 * (step + 1) as f64;
        flow.set_velocity(FaceVector3D {
            x: predict.x.plus_scaled(scale - 1.0, &predict.x),
            y: predict.y.plus_scaled(scale - 1.0, &predict.y),
            z: predict.z.plus_scaled(scale - 1.0, &predict.z),
        });
        let outcome = flow.step(&cfl, PRESSURE_DT, None, Some(&body)).unwrap();
        if step == 0 {
            cold_iterations = outcome.pressure_iterations;
        } else {
            warm_iterations += outcome.pressure_iterations;
        }
        worst_divergence = worst_divergence.max(outcome.max_divergence);
        worst_residual = worst_residual.max(outcome.pressure_residual);
    }
    let mean_warm = warm_iterations as f64 / (steps - 1) as f64;
    eprintln!(
        "xtask bench:   3D pressure n={PRESSURE_N}^3: cold {cold_iterations}, warm mean {mean_warm:.1} CG, \
         max residual {worst_residual:.3e}, max |div v| {worst_divergence:.3e}"
    );
    assert!(
        worst_residual < PRESSURE_TOLERANCE,
        "pressure relative residual {worst_residual:e} exceeds {PRESSURE_TOLERANCE:e}"
    );
    assert!(
        worst_divergence < 1.0e-10,
        "post-projection divergence {worst_divergence:e} exceeds 1e-10 1/s"
    );
    mean_warm
}

// --- 2D cavity -------------------------------------------------------------

const CAVITY_N: usize = 16;
const CAVITY_REYNOLDS: f64 = 100.0;
const CAVITY_LID_SPEED: f64 = 1.0;
const CAVITY_STEADY_TOLERANCE: f64 = 1.0e-5;
const CAVITY_MAX_STEPS: usize = 200_000;
const CAVITY_MAX_COURANT: f64 = 0.9;

/// Published `u`-velocity along the vertical centreline `x = 0.5` at Re = 100,
/// from Ghia et al. (1982) Table I: `(y, u)`.
const GHIA_RE100_U: &[(f64, f64)] = &[
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
];

fn cavity_2d_run(n: usize) -> (usize, Vec<(f64, f64)>) {
    let grid = Grid2D::square(1.0, n).unwrap();
    let viscosity = CAVITY_LID_SPEED / CAVITY_REYNOLDS;
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::no_slip())
        .with_lid_velocity(CAVITY_LID_SPEED);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(CAVITY_MAX_COURANT);
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut previous = flow.velocity().clone();
    let mut steps = 0usize;
    let mut rate;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
        let mut change: f64 = 0.0;
        for j in 0..ny {
            for i in 0..=nx {
                let now = flow.velocity().x.value(i as isize, j as isize);
                let old = previous.x.value(i as isize, j as isize);
                change = change.max((now - old).abs());
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let now = flow.velocity().y.value(i as isize, j as isize);
                let old = previous.y.value(i as isize, j as isize);
                change = change.max((now - old).abs());
            }
        }
        rate = change / step.dt;
        previous = flow.velocity().clone();
        if rate < CAVITY_STEADY_TOLERANCE || steps >= CAVITY_MAX_STEPS {
            break;
        }
    }
    assert!(
        rate < CAVITY_STEADY_TOLERANCE,
        "2D cavity n={n} did not reach steady state within {CAVITY_MAX_STEPS} steps (rate {rate:e})"
    );
    (steps, cavity_centreline_profile_2d(&flow))
}

fn cavity_2d_ghia_error() -> f64 {
    let (steps, profile) = cavity_2d_run(CAVITY_N);
    let error = ghia_error(&profile);
    eprintln!("xtask bench:   2D cavity n={CAVITY_N}: {steps} steps, max |Δu| vs Ghia {error:.5}");
    error
}

/// Integrates the 3D cube from rest until the velocity field stops changing,
/// matching `crates/physis-discir/tests/flow3d_cavity.rs`.
fn cavity_3d_run(n: usize) -> (usize, Vec<(f64, f64)>) {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let viscosity = CAVITY_LID_SPEED / CAVITY_REYNOLDS;
    let config = FlowConfig3D::new(viscosity)
        .with_bounds(FlowBounds3D::no_slip())
        .with_lid_velocity([CAVITY_LID_SPEED, 0.0, 0.0])
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let cfl = CflControl3D::new(CAVITY_MAX_COURANT);
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut previous = flow.velocity().clone();
    let mut steps = 0usize;
    let mut rate;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
        let mut change: f64 = 0.0;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let now = flow.velocity().x.value(i as isize, j as isize, k as isize);
                    let old = previous.x.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let now = flow.velocity().y.value(i as isize, j as isize, k as isize);
                    let old = previous.y.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let now = flow.velocity().z.value(i as isize, j as isize, k as isize);
                    let old = previous.z.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        rate = change / step.dt;
        previous = flow.velocity().clone();
        if rate < CAVITY_STEADY_TOLERANCE || steps >= CAVITY_MAX_STEPS {
            break;
        }
    }
    assert!(
        rate < CAVITY_STEADY_TOLERANCE,
        "3D cavity n={n} did not reach steady state within {CAVITY_MAX_STEPS} steps (rate {rate:e})"
    );
    (steps, cavity_centreline_profile_3d(&flow))
}

fn cavity_3d_midplane_error() -> f64 {
    let (steps_3d, profile_3d) = cavity_3d_run(CAVITY_N);
    let (steps_2d, profile_2d) = cavity_2d_run(CAVITY_N);
    let difference = max_profile_difference(&profile_3d, &profile_2d);
    eprintln!(
        "xtask bench:   3D cavity n={CAVITY_N}: {steps_3d} steps vs 2D {steps_2d} steps, mid-plane max |Δu| {difference:.5}"
    );
    difference
}

/// `u` along the vertical centreline `x = 0.5` of the 2D cavity as `(y, u)`
/// pairs at the cell-centred rows.
fn cavity_centreline_profile_2d(flow: &IncompressibleFlow) -> Vec<(f64, f64)> {
    let grid = flow.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let dy = grid.dy();
    let half = nx / 2;
    let east_weight = if nx.is_multiple_of(2) { 0.0 } else { 0.5 };
    let mut profile = Vec::with_capacity(ny);
    for j in 0..ny {
        let west = flow.velocity().x.value(half as isize, j as isize);
        let east = flow
            .velocity()
            .x
            .value((half + 1).min(nx) as isize, j as isize);
        let u = (1.0 - east_weight) * west + east_weight * east;
        profile.push(((j as f64 + 0.5) * dy, u));
    }
    profile
}

fn ghia_interpolate(profile: &[(f64, f64)], z: f64) -> f64 {
    if let Some((_, u)) = profile.iter().find(|(z0, _)| (z0 - z).abs() < 1e-12) {
        return *u;
    }
    let upper = profile
        .iter()
        .position(|(z0, _)| *z0 > z)
        .unwrap_or(profile.len() - 1);
    if upper == 0 {
        return profile[0].1;
    }
    let (z0, u0) = profile[upper - 1];
    let (z1, u1) = profile[upper];
    let weight = (z - z0) / (z1 - z0);
    u0 + weight * (u1 - u0)
}

fn ghia_error(profile: &[(f64, f64)]) -> f64 {
    GHIA_RE100_U
        .iter()
        .map(|(z, reference)| (ghia_interpolate(profile, *z) - reference).abs())
        .fold(0.0, f64::max)
}

/// `u` along the vertical centreline `x = y = 0.5` of the 3D cube as `(z, u)`
/// pairs at the cell-centred rows, averaged across the mid-plane in `y`.
fn cavity_centreline_profile_3d(flow: &IncompressibleFlow3D) -> Vec<(f64, f64)> {
    let grid = flow.grid();
    let (nx, nz) = (grid.nx(), grid.nz());
    let dz = grid.dz();
    let half = nx / 2;
    let east_weight = if nx.is_multiple_of(2) { 0.0 } else { 0.5 };
    let mut profile = Vec::with_capacity(nz);
    for k in 0..nz {
        let west = cavity_u_at_mid_plane(flow, half, k);
        let east = cavity_u_at_mid_plane(flow, (half + 1).min(nx), k);
        let u = (1.0 - east_weight) * west + east_weight * east;
        profile.push(((k as f64 + 0.5) * dz, u));
    }
    profile
}

/// `u` averaged across the mid-plane in `y`: the two cells straddling
/// `y = 0.5` when the resolution is even, or the single centre cell otherwise.
fn cavity_u_at_mid_plane(flow: &IncompressibleFlow3D, i: usize, k: usize) -> f64 {
    let ny = flow.grid().ny();
    let velocity = flow.velocity();
    if ny.is_multiple_of(2) {
        let j = ny / 2;
        0.5 * (velocity.x.value(i as isize, j as isize - 1, k as isize)
            + velocity.x.value(i as isize, j as isize, k as isize))
    } else {
        velocity.x.value(i as isize, (ny / 2) as isize, k as isize)
    }
}

fn max_profile_difference(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|((_, ua), (_, ub))| (ua - ub).abs())
        .fold(0.0, f64::max)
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

/// A deliberate override is the only way to benchmark an external executable.
fn physis_binary() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("PHYSIS_BIN").map(PathBuf::from) {
        if path.is_file() {
            return path
                .canonicalize()
                .map_err(|error| format!("cannot resolve PHYSIS_BIN: {error}"));
        }
        return Err(format!("PHYSIS_BIN={} is not a file", path.display()));
    }

    cargo_artifact::build(&workspace_root(), None, None)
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

// --- 3D coupled GPU throughput --------------------------------------------

/// Matches the `coupled_transport3d_throughput` example fixture: a 32³ cube
/// with a solid sphere in the middle and the analytic swirl velocity.
const COUPLED3D_N: u32 = 32;
const COUPLED3D_STEPS: u32 = 20;
const COUPLED3D_REPEATS: usize = 3;
const COUPLED3D_FLUID_CAPACITY: f64 = 4.0e6;
const COUPLED3D_FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const COUPLED3D_SOLID_CAPACITY: f64 = 4.5e6;
const COUPLED3D_SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const COUPLED3D_BASE_SPEED: f64 = 0.05;
const COUPLED3D_SWIRL_SPEED: f64 = 0.15;
const COUPLED3D_PERIOD: f64 = 1.5;

struct Coupled3dVelocity {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

fn coupled3d_swirl(t: f64) -> f64 {
    COUPLED3D_SWIRL_SPEED * (0.5 + 0.5 * (2.0 * PI * t / COUPLED3D_PERIOD).cos())
}

fn coupled3d_analytic_velocity(x: f64, y: f64, z: f64, t: f64) -> [f64; 3] {
    let amplitude = coupled3d_swirl(t);
    let u = COUPLED3D_BASE_SPEED + amplitude * (PI * x).sin() * (PI * y).cos() * (PI * z).cos();
    let v = -amplitude * (PI * x).cos() * (PI * y).sin() * (PI * z).cos();
    [u, v, 0.0]
}

fn coupled3d_velocity(grid: &Grid3D, t: f64) -> Coupled3dVelocity {
    let n = grid.nx();
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let mut x = vec![0.0; (n + 1) * n * n];
    let mut y = vec![0.0; n * (n + 1) * n];
    let mut z = vec![0.0; n * n * (n + 1)];
    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let [u, _, _] = coupled3d_analytic_velocity(
                    i as f64 * dx,
                    (j as f64 + 0.5) * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                );
                x[i + (n + 1) * (j + n * k)] = u;
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let [_, v, _] = coupled3d_analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    j as f64 * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                );
                y[i + n * (j + (n + 1) * k)] = v;
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let [_, _, w] = coupled3d_analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    (j as f64 + 0.5) * dy,
                    k as f64 * dz,
                    t,
                );
                z[i + n * (j + n * k)] = w;
            }
        }
    }
    Coupled3dVelocity { x, y, z }
}

/// Best wall-clock throughput (cells/s) of the 3D coupled thermal step on the
/// device at 32³. Uses the fixture of
/// `crates/physis-gpu/examples/coupled_transport3d_throughput.rs` (32³ cube,
/// sphere, analytic swirl) with the TVD-limited scheme the model defaults to.
fn coupled3d_gpu_throughput() -> Option<f64> {
    let device = match Device::new() {
        Ok(device) => device,
        Err(error) => {
            eprintln!("xtask bench:   skipped, no usable GPU adapter ({error})");
            return None;
        }
    };
    let adapter = device.info().name.clone();
    if cfg!(debug_assertions) {
        eprintln!(
            "xtask bench:   skipped, {adapter} timing needs an optimised build (use --release)"
        );
        return None;
    }
    match coupled3d_gpu_throughput_on(&device) {
        Ok(throughput) => {
            eprintln!(
                "xtask bench:   {adapter}: 32^3 coupled {throughput:.3e} cells/s (best of {COUPLED3D_REPEATS})"
            );
            Some(throughput)
        }
        Err(error) => {
            eprintln!("xtask bench:   skipped, 3D coupled step failed ({error})");
            None
        }
    }
}

fn coupled3d_gpu_throughput_on(device: &Device) -> Result<f64, physis_gpu::GpuError> {
    let cpu_grid = Grid3D::cube(1.0, COUPLED3D_N as usize).unwrap();
    let gpu_grid = GpuGrid3D::cube(COUPLED3D_N)?;
    let dx = cpu_grid.dx();
    let n = COUPLED3D_N as usize;
    let mut capacity = vec![0.0; gpu_grid.len()];
    let mut diffusivity = vec![0.0; gpu_grid.len()];
    let mut field = vec![0.0; gpu_grid.len()];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let [cx, cy, cz] = cpu_grid.cell_center(x, y, z);
                let inside =
                    ((cx - 0.5) * (cx - 0.5) + (cy - 0.5) * (cy - 0.5) + (cz - 0.5) * (cz - 0.5))
                        .sqrt()
                        <= 0.3;
                let (cap, diff) = if inside {
                    (COUPLED3D_SOLID_CAPACITY, COUPLED3D_SOLID_DIFFUSIVITY)
                } else {
                    (COUPLED3D_FLUID_CAPACITY, COUPLED3D_FLUID_DIFFUSIVITY)
                };
                let index = gpu_grid.index(x as u32, y as u32, z as u32);
                capacity[index] = cap;
                diffusivity[index] = diff;
                field[index] =
                    300.0 + 20.0 * (PI * cx).sin() * (PI * cy).cos() + 10.0 * (PI * cz).sin();
            }
        }
    }
    let initial = coupled3d_velocity(&cpu_grid, 0.0);
    let model = CoupledModel3D::new(
        dx,
        dx,
        dx,
        initial.x,
        initial.y,
        initial.z,
        capacity,
        diffusivity,
        0.5,
    )
    .with_scheme(AdvectionScheme3D::LimitedSecondOrderUpwind)
    .with_time(TimeScheme3D::Heun);
    let mut solver = DsTransportSolver3D::new_coupled(device, gpu_grid, model)?;
    let dt = 0.9 * solver.stable_dt();
    let velocities: Vec<Coupled3dVelocity> = (0..COUPLED3D_STEPS)
        .map(|step| coupled3d_velocity(&cpu_grid, step as f64 * dt))
        .collect();

    solver.upload_state(&field)?;
    solver.update_velocity(&velocities[0].x, &velocities[0].y, &velocities[0].z)?;
    solver.step(dt)?;
    solver.read_f64()?;

    let cells = gpu_grid.cells() as f64;
    let mut best = f64::INFINITY;
    for _ in 0..COUPLED3D_REPEATS {
        solver.upload_state(&field)?;
        let started = Instant::now();
        for velocity in &velocities {
            solver.update_velocity(&velocity.x, &velocity.y, &velocity.z)?;
            solver.step(dt)?;
        }
        solver.read_f64()?;
        best = best.min(started.elapsed().as_secs_f64());
    }
    Ok(cells * f64::from(COUPLED3D_STEPS) / best.max(f64::MIN_POSITIVE))
}

// --- 3D conjugate ----------------------------------------------------------

const CONJUGATE_N: usize = 48;
const CONJUGATE_EXTENT: f64 = 1.0;
const CONJUGATE_CORE_RADIUS: f64 = 0.05;
const CONJUGATE_SPHERE_RADIUS: f64 = 0.15;
const CONJUGATE_FAR_RADIUS: f64 = 0.35;
const CONJUGATE_HOT: f64 = 600.0;
const CONJUGATE_COLD: f64 = 293.15;
const CONJUGATE_MEASURE_RADIUS: f64 = 0.25;

/// The analytic piecewise `A + B/r` steady solution.
struct ConjugateAnalytic {
    r0: f64,
    r2: f64,
    k_steel: f64,
    k_water: f64,
    heat_over_4pi: f64,
}

impl ConjugateAnalytic {
    fn new(r0: f64, r1: f64, r2: f64, k_steel: f64, k_water: f64) -> Self {
        let resistance = (1.0 / r0 - 1.0 / r1) / k_steel + (1.0 / r1 - 1.0 / r2) / k_water;
        Self {
            r0,
            r2,
            k_steel,
            k_water,
            heat_over_4pi: (CONJUGATE_HOT - CONJUGATE_COLD) / resistance,
        }
    }

    fn temperature(&self, r: f64) -> f64 {
        if r <= self.r0 {
            CONJUGATE_HOT
        } else if r <= CONJUGATE_SPHERE_RADIUS {
            CONJUGATE_HOT - self.heat_over_4pi * (1.0 / r - 1.0 / self.r0) / self.k_steel
        } else {
            CONJUGATE_COLD + self.heat_over_4pi * (1.0 / r - 1.0 / self.r2) / self.k_water
        }
    }
}

fn harmonic_mean(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum > 0.0 { 2.0 * a * b / sum } else { 0.0 }
}

fn volume_equivalent_radius(cells: usize, h: f64) -> f64 {
    (3.0 * cells as f64 / (4.0 * PI)).cbrt() * h
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Steady conjugate conduction error on an `n³` grid: the largest temperature
/// error in a shell around `CONJUGATE_MEASURE_RADIUS`, relative to the hot-cold
/// span. Mirrors `crates/physis-discir/tests/conjugate3d.rs::solve_steady`.
fn conjugate_3d_error(n: usize) -> f64 {
    let h = CONJUGATE_EXTENT / n as f64;
    let half = 0.5 * CONJUGATE_EXTENT;
    let grid = Grid3D::new(-half, -half, -half, half, half, half, n, n, n)
        .expect("the test grid is valid");
    let steel = Material::steel();
    let water = Material::water();
    let k_steel = steel.conductivity();
    let k_water = water.conductivity();

    let total = n * n * n;
    let mut radius = vec![0.0f64; total];
    let mut conductivity = vec![0.0f64; total];
    let mut clamped = vec![false; total];
    let mut core_cells = 0usize;
    let mut steel_cells = 0usize;
    let mut enclosed_cells = 0usize;

    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let r = (x * x + y * y + z * z).sqrt();
        let flat = grid.flat_index(i, j, k);
        radius[flat] = r;
        conductivity[flat] = if r <= CONJUGATE_SPHERE_RADIUS {
            k_steel
        } else {
            k_water
        };
        clamped[flat] = r <= CONJUGATE_CORE_RADIUS || r >= CONJUGATE_FAR_RADIUS;
        if r <= CONJUGATE_CORE_RADIUS {
            core_cells += 1;
        }
        if r <= CONJUGATE_SPHERE_RADIUS {
            steel_cells += 1;
        }
        if r < CONJUGATE_FAR_RADIUS {
            enclosed_cells += 1;
        }
    }

    let r0 = volume_equivalent_radius(core_cells, h);
    let r1 = volume_equivalent_radius(steel_cells, h);
    let r2 = volume_equivalent_radius(enclosed_cells, h);
    let analytic = ConjugateAnalytic::new(r0, r1, r2, k_steel, k_water);

    // Assemble the SPD conduction operator over the unclamped cells. A face
    // conductance is the harmonic mean of the two cell conductivities, exactly
    // as in `face_fluxes3d`.
    let mut active_cells = Vec::new();
    let mut position = vec![usize::MAX; total];
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        if !clamped[flat] {
            position[flat] = active_cells.len();
            active_cells.push((i, j, k));
        }
    }
    let unknown = active_cells.len();
    let mut diagonal = vec![0.0f64; unknown];
    let mut rhs = vec![0.0f64; unknown];
    let mut neighbours: Vec<[(usize, f64); 6]> = Vec::with_capacity(unknown);
    let offsets: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];

    for (slot, &(i, j, k)) in active_cells.iter().enumerate() {
        let flat = grid.flat_index(i, j, k);
        let mut faces = [(0usize, 0.0f64); 6];
        for (face, (di, dj, dk)) in offsets.iter().enumerate() {
            let ni = (i as isize + di) as usize;
            let nj = (j as isize + dj) as usize;
            let nk = (k as isize + dk) as usize;
            let nflat = grid.flat_index(ni, nj, nk);
            let conductance = harmonic_mean(conductivity[flat], conductivity[nflat]);
            diagonal[slot] += conductance;
            if clamped[nflat] {
                rhs[slot] += conductance * analytic.temperature(radius[nflat]);
            }
            faces[face] = (nflat, conductance);
        }
        neighbours.push(faces);
    }

    let apply = |vector: &[f64], out: &mut [f64]| {
        for slot in 0..unknown {
            let mut value = diagonal[slot] * vector[slot];
            for &(nflat, conductance) in &neighbours[slot] {
                let neighbour = position[nflat];
                if neighbour != usize::MAX {
                    value -= conductance * vector[neighbour];
                }
            }
            out[slot] = value;
        }
    };

    // Start from the analytic profile: the remaining correction is only the
    // discretisation error, so the Krylov solve converges quickly.
    let mut solution: Vec<f64> = active_cells
        .iter()
        .map(|&(i, j, k)| analytic.temperature(radius[grid.flat_index(i, j, k)]))
        .collect();
    let mut operator_solution = vec![0.0f64; unknown];
    apply(&solution, &mut operator_solution);
    let mut residual: Vec<f64> = rhs
        .iter()
        .zip(&operator_solution)
        .map(|(b, ax)| b - ax)
        .collect();
    let mut direction = residual.clone();
    let mut residual_norm_squared = dot(&residual, &residual);
    let rhs_norm = dot(&rhs, &rhs).sqrt();
    let tolerance = 1e-10 * rhs_norm.max(1.0);
    let mut iterations = 0;

    while residual_norm_squared.sqrt() > tolerance && iterations < 5_000 {
        apply(&direction, &mut operator_solution);
        let curvature = dot(&direction, &operator_solution);
        assert!(curvature > 0.0, "the conduction operator must be SPD");
        let step = residual_norm_squared / curvature;
        for slot in 0..unknown {
            solution[slot] += step * direction[slot];
            residual[slot] -= step * operator_solution[slot];
        }
        let next_norm_squared = dot(&residual, &residual);
        let beta = next_norm_squared / residual_norm_squared;
        for slot in 0..unknown {
            direction[slot] = residual[slot] + beta * direction[slot];
        }
        residual_norm_squared = next_norm_squared;
        iterations += 1;
    }
    assert!(
        residual_norm_squared.sqrt() <= tolerance,
        "steady-state solve did not converge in {iterations} iterations"
    );

    let mut field = Scalar3D::cell(grid.clone());
    field.set_bounds(Bounds3D::neumann());
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        let value = if clamped[flat] {
            analytic.temperature(radius[flat])
        } else {
            solution[position[flat]]
        };
        field.set_value(i, j, k, value);
    }

    let mut max_error = 0.0f64;
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        if (radius[flat] - CONJUGATE_MEASURE_RADIUS).abs() <= 0.5 * h {
            let exact = analytic.temperature(radius[flat]);
            let error = (field.value(i as isize, j as isize, k as isize) - exact).abs();
            max_error = max_error.max(error);
        }
    }
    let relative_to_span = max_error / (CONJUGATE_HOT - CONJUGATE_COLD);
    eprintln!(
        "xtask bench:   conjugate 3D n={n}: CG={iterations}, max temperature error relative to span {relative_to_span:.3e}"
    );
    relative_to_span
}

// --- coupled MMS -----------------------------------------------------------

const MMS_K: f64 = std::f64::consts::TAU;
const MMS_U: f64 = 0.2;
const MMS_B: f64 = 1.0;
const MMS_NU: f64 = 0.01;
const MMS_ALPHA: f64 = 0.01;
const MMS_BETA: f64 = 0.1;
const MMS_GRAVITY: f64 = 9.81;
const MMS_T_REF: f64 = 0.0;
const MMS_FINAL_TIME: f64 = 0.05;
const MMS_SIZES: [usize; 3] = [32, 64, 128];

struct MmsErrors {
    velocity: f64,
}

fn mms_exact_velocity(x: f64, y: f64) -> [f64; 2] {
    [
        MMS_U * (MMS_K * x).sin() * (MMS_K * y).cos(),
        -MMS_U * (MMS_K * x).cos() * (MMS_K * y).sin(),
    ]
}

fn mms_exact_temperature(x: f64, y: f64) -> f64 {
    MMS_B * (MMS_K * x).cos() * (MMS_K * y).sin()
}

fn mms_source_streamfunction(x: f64, y: f64, coefficient: f64) -> f64 {
    coefficient / MMS_K * (MMS_K * x).sin() * (MMS_K * y).sin()
}

fn mms_momentum_source_coefficient() -> f64 {
    2.0 * MMS_NU * MMS_K * MMS_K * MMS_U + 0.5 * MMS_BETA * MMS_GRAVITY * MMS_B
}

fn mms_temperature_source(x: f64, y: f64) -> f64 {
    -0.5 * MMS_U * MMS_B * MMS_K * (2.0 * MMS_K * y).sin()
        + 2.0 * MMS_ALPHA * MMS_K * MMS_K * MMS_B * (MMS_K * x).cos() * (MMS_K * y).sin()
}

/// Face-sampled momentum source whose discrete divergence vanishes exactly.
fn mms_source_faces(grid: &Grid2D) -> (Scalar2D, Scalar2D) {
    let (dx, dy) = (grid.dx(), grid.dy());
    let [x0, y0] = grid.origin();
    let coefficient = mms_momentum_source_coefficient();
    let mut sx = Scalar2D::x_face(grid.clone());
    let mut sy = Scalar2D::y_face(grid.clone());
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let x = x0 + i as f64 * dx;
            let y = y0 + j as f64 * dy;
            let low = mms_source_streamfunction(x, y, coefficient);
            let high = mms_source_streamfunction(x, y + dy, coefficient);
            sx.set(i, j, [(high - low) / dy]);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let x = x0 + i as f64 * dx;
            let y = y0 + j as f64 * dy;
            let low = mms_source_streamfunction(x, y, coefficient);
            let high = mms_source_streamfunction(x + dx, y, coefficient);
            sy.set(i, j, [-(high - low) / dx]);
        }
    }
    sx.set_bounds(Bounds::periodic());
    sy.set_bounds(Bounds::periodic());
    (sx, sy)
}

fn mms_relative_l2(errors: &[f64], norm: &[f64]) -> f64 {
    let numerator: f64 = errors.iter().map(|value| value * value).sum();
    let denominator: f64 = norm.iter().map(|value| value * value).sum();
    (numerator / denominator).sqrt()
}

fn mms_run(n: usize) -> MmsErrors {
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(MMS_NU)
        .with_buoyancy(Buoyancy::new([0.0, -MMS_GRAVITY], MMS_BETA, MMS_T_REF))
        .with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(mms_exact_velocity);

    let mut temperature = Scalar2D::from_fn(grid.clone(), Location::Cell, mms_exact_temperature);
    temperature.set_bounds(Bounds::periodic());

    let capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, MMS_ALPHA);
    let (source_x, source_y) = mms_source_faces(&grid);
    let mut source_t = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        source_t.set_value(i, j, mms_temperature_source(x, y));
    }
    source_t.set_bounds(Bounds::periodic());

    let cfl = CflControl::new(0.5);
    while flow.time() < MMS_FINAL_TIME - 1.0e-12 {
        let fstep = flow
            .step(&cfl, MMS_FINAL_TIME - flow.time(), Some(&temperature), None)
            .unwrap();
        let dt = fstep.dt;

        let mut velocity = flow.velocity().clone();
        velocity.x.set_bounds(Bounds::periodic());
        velocity.y.set_bounds(Bounds::periodic());
        velocity.x.axpy(dt, &source_x);
        velocity.y.axpy(dt, &source_y);
        flow.set_velocity(velocity);

        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, dt).unwrap();
        temperature = tstep.state;
        temperature.axpy(dt, &source_t);
        temperature.set_bounds(Bounds::periodic());
    }

    let [x0, y0] = grid.origin();
    let mut velocity_errors = Vec::new();
    let mut velocity_norm = Vec::new();
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let x = x0 + i as f64 * grid.dx();
            let y = y0 + (j as f64 + 0.5) * grid.dy();
            let exact = mms_exact_velocity(x, y)[0];
            velocity_errors.push(flow.velocity().x_at(i as isize, j as isize) - exact);
            velocity_norm.push(exact);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            let y = y0 + j as f64 * grid.dy();
            let exact = mms_exact_velocity(x, y)[1];
            velocity_errors.push(flow.velocity().y_at(i as isize, j as isize) - exact);
            velocity_norm.push(exact);
        }
    }

    MmsErrors {
        velocity: mms_relative_l2(&velocity_errors, &velocity_norm),
    }
}

/// Mean observed velocity order of the coupled Boussinesq manufactured
/// solution across `MMS_SIZES`. Both advection operators are TVD-limited
/// second-order upwind now, so the expected value is about 2.
fn mms_coupled_velocity_order() -> f64 {
    let mut previous: Option<MmsErrors> = None;
    let mut orders = Vec::new();
    for &n in &MMS_SIZES {
        let result = mms_run(n);
        if let Some(previous) = &previous {
            let order = (previous.velocity / result.velocity).log2();
            eprintln!(
                "xtask bench:   mms n={n:3}: velocity L2 {:.3e}, order {order:.3}",
                result.velocity
            );
            orders.push(order);
        }
        previous = Some(result);
    }
    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    eprintln!("xtask bench:   coupled MMS mean velocity order {mean:.3}");
    mean
}

// --- coupled 3D MMS --------------------------------------------------------

const MMS3D_K: f64 = std::f64::consts::TAU;
const MMS3D_U: f64 = 0.2;
const MMS3D_B: f64 = 1.0;
const MMS3D_ALPHA: f64 = 0.01;
const MMS3D_FINAL_TIME: f64 = 0.05;
const MMS3D_SIZES: [usize; 3] = [16, 32, 64];

fn mms3d_exact_velocity(x: f64, y: f64, z: f64) -> [f64; 3] {
    [
        MMS3D_U * (MMS3D_K * x).sin() * (MMS3D_K * y).cos() * (MMS3D_K * z).cos(),
        -MMS3D_U * (MMS3D_K * x).cos() * (MMS3D_K * y).sin() * (MMS3D_K * z).cos(),
        0.0,
    ]
}

fn mms3d_exact_temperature(x: f64, y: f64, z: f64) -> f64 {
    MMS3D_B * (MMS3D_K * x).cos() * (MMS3D_K * y).sin() * (MMS3D_K * z).cos()
}

fn mms3d_temperature_source(x: f64, y: f64, z: f64) -> f64 {
    let (_, cx) = (MMS3D_K * x).sin_cos();
    let (sy, cy) = (MMS3D_K * y).sin_cos();
    let (_, cz) = (MMS3D_K * z).sin_cos();
    let advective = -MMS3D_U * MMS3D_B * MMS3D_K * cz * cz * sy * cy;
    let diffusive = 3.0 * MMS3D_ALPHA * MMS3D_K * MMS3D_K * MMS3D_B * cx * sy * cz;
    advective + diffusive
}

/// Relative temperature L2 error of the 3D coupled manufactured solution,
/// mirroring `crates/physis-discir/tests/mms_coupled3d.rs::run`.
fn mms3d_run(n: usize) -> f64 {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let config = FlowConfig3D::new(MMS3D_ALPHA)
        .with_bounds(FlowBounds3D::periodic())
        .with_pressure_tolerance(1.0e-11);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(mms3d_exact_velocity);

    let mut temperature =
        Scalar3D::from_fn(grid.clone(), Location3D::Cell, mms3d_exact_temperature);
    temperature.set_bounds(Bounds3D::periodic());

    let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, MMS3D_ALPHA);
    let mut source = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        source.set_value(i, j, k, mms3d_temperature_source(x, y, z));
    }
    source.set_bounds(Bounds3D::periodic());

    let cfl = CflControl3D::new(0.5);
    let mut time = 0.0;
    while time < MMS3D_FINAL_TIME - 1.0e-12 {
        let model = flow.thermal_model(&capacity, &diffusivity);
        let Some(stable) = cfl.stable_dt(&model) else {
            break;
        };
        let dt = stable.min(MMS3D_FINAL_TIME - time);
        let tstep = temperature.advance(&model, dt).unwrap();
        temperature = tstep.state;
        temperature.axpy(dt, &source);
        temperature.set_bounds(Bounds3D::periodic());
        time += dt;
    }

    let mut errors = Vec::new();
    let mut norm = Vec::new();
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let exact = mms3d_exact_temperature(x, y, z);
        errors.push(temperature.value(i as isize, j as isize, k as isize) - exact);
        norm.push(exact);
    }
    mms_relative_l2(&errors, &norm)
}

fn mms_coupled3d_temperature_order() -> f64 {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for &n in &MMS3D_SIZES {
        let error = mms3d_run(n);
        if let Some(previous) = previous {
            let order = (previous / error).log2();
            eprintln!(
                "xtask bench:   3D MMS n={n:3}: temperature L2 {error:.3e}, order {order:.3}"
            );
            orders.push(order);
        }
        previous = Some(error);
    }
    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    eprintln!("xtask bench:   coupled 3D MMS mean temperature order {mean:.3}");
    mean
}

// --- 3D Rayleigh-Benard ----------------------------------------------------

const RB3D_ASPECT: f64 = 2.0;
const RB3D_DEPTH: f64 = 1.0;
const RB3D_HOT: f64 = 1.0;
const RB3D_COLD: f64 = 0.0;
const RB3D_PERTURBATION: f64 = 1.0e-4;
const RB3D_DURATION: f64 = 2.5;
const RB3D_SAMPLE_INTERVAL: f64 = 0.5;
const RB3D_GROWTH_WINDOW: (f64, f64) = (1.0, 2.5);
const RB3D_NX: usize = 16;
const RB3D_NY: usize = 16;
const RB3D_NZ: usize = 4;
const RB3D_RA_LOW: f64 = 1500.0;
const RB3D_RA_HIGH: f64 = 1800.0;

/// Exponential growth rate of the peak speed over the linear window, mirroring
/// `crates/physis-discir/tests/rayleigh_benard3d.rs::run_case`.
fn rb3d_growth(ra: f64) -> f64 {
    let grid = Grid3D::new(
        0.0,
        0.0,
        0.0,
        RB3D_ASPECT,
        1.0,
        RB3D_DEPTH,
        RB3D_NX,
        RB3D_NY,
        RB3D_NZ,
    )
    .unwrap();
    let mut temperature = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let [x, y, _] = grid.cell_center(i, j, k);
        let conductive = RB3D_COLD + (RB3D_HOT - RB3D_COLD) * (1.0 - y);
        let seed = RB3D_PERTURBATION * (2.0 * PI * x / RB3D_ASPECT).cos() * (PI * y).sin();
        temperature.set_value(i, j, k, conductive + seed);
    }
    temperature.set_bounds(Bounds3D {
        left: Bc::Periodic,
        right: Bc::Periodic,
        bottom: Bc::Dirichlet(RB3D_HOT),
        top: Bc::Dirichlet(RB3D_COLD),
        back: Bc::Periodic,
        front: Bc::Periodic,
    });

    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let config = FlowConfig3D::new(1.0)
        .with_buoyancy(Buoyancy3D::new([0.0, -ra, 0.0], 1.0, RB3D_COLD))
        .with_bounds(FlowBounds3D::channel())
        .with_pressure_tolerance(1.0e-9);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let cfl = CflControl3D::new(0.8);

    let mut history = Vec::new();
    let mut next_sample = 0.0;
    while flow.time() < RB3D_DURATION - 1.0e-9 {
        let fstep = flow.step(&cfl, 1.0, Some(&temperature), None).unwrap();
        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        temperature = tstep.state;
        if flow.time() + 1.0e-9 >= next_sample {
            history.push((flow.time(), flow.velocity().max_speed()));
            next_sample += RB3D_SAMPLE_INTERVAL;
        }
    }

    let sample_at = |target: f64| {
        history
            .iter()
            .find(|(time, _)| *time >= target - 1.0e-9)
            .copied()
            .unwrap()
    };
    let (t0, v0) = sample_at(RB3D_GROWTH_WINDOW.0);
    let (t1, v1) = sample_at(RB3D_GROWTH_WINDOW.1);
    (v1 / v0).ln() / (t1 - t0)
}

fn rayleigh_benard3d_critical_ra() -> f64 {
    let below = rb3d_growth(RB3D_RA_LOW);
    let above = rb3d_growth(RB3D_RA_HIGH);
    assert!(
        below < 0.0,
        "Ra={RB3D_RA_LOW} should be below critical but has growth rate {below:+.3}"
    );
    assert!(
        above > 0.0,
        "Ra={RB3D_RA_HIGH} should be above critical but has growth rate {above:+.3}"
    );
    let critical = RB3D_RA_LOW + (RB3D_RA_HIGH - RB3D_RA_LOW) * (-below) / (above - below);
    eprintln!(
        "xtask bench:   3D Rayleigh-Benard Ra_c {critical:.1} (growth {below:+.3} at {RB3D_RA_LOW}, {above:+.3} at {RB3D_RA_HIGH})"
    );
    critical
}

// --- 3D natural convection -------------------------------------------------

const NATURAL_EXTENT: f64 = 1.0;
const NATURAL_RADIUS: f64 = 0.2;
const NATURAL_CENTRE: [f64; 3] = [0.5, 0.5, 0.5];
const NATURAL_HOT: f64 = 1.0;
const NATURAL_COLD: f64 = 0.0;
const NATURAL_BETA: f64 = 1.0;
const NATURAL_GRAVITY: f64 = 10.0;
const NATURAL_VISCOSITY: f64 = 0.01;
const NATURAL_DIFFUSIVITY: f64 = 0.01;
const NATURAL_PENALTY_TIME: f64 = 0.002;
const NATURAL_DURATION: f64 = 0.6;
const NATURAL_DT_REQUEST: f64 = 0.01;
const NATURAL_CFL: f64 = 0.5;
const NATURAL_N: usize = 12;

/// Peak upward velocity in the plume column above the hot sphere, mirroring
/// `crates/physis-discir/tests/natural_convection3d.rs::run_case`.
fn natural_convection3d_plume_peak(n: usize) -> f64 {
    let grid = Grid3D::cube(NATURAL_EXTENT, n).unwrap();
    let sphere = Region3D::sphere(&grid, NATURAL_CENTRE, NATURAL_RADIUS);
    let fluid = sphere.complement();

    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, NATURAL_COLD);
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, NATURAL_HOT);
    }

    let capacity = HeatCapacity3D::uniform(&grid, &Material::water());
    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, NATURAL_DIFFUSIVITY);

    let config = FlowConfig3D::new(NATURAL_VISCOSITY)
        .with_buoyancy(Buoyancy3D::new(
            [0.0, -NATURAL_GRAVITY, 0.0],
            NATURAL_BETA,
            NATURAL_COLD,
        ))
        .with_brinkman(Brinkman3D::new(NATURAL_PENALTY_TIME))
        .with_bounds(FlowBounds3D::no_slip());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();

    let cfl = CflControl3D::new(NATURAL_CFL);
    while flow.time() < NATURAL_DURATION - 1.0e-12 {
        let remaining = NATURAL_DURATION - flow.time();
        let thermal: AdvectionDiffusion3D = flow.thermal_model(capacity.field(), &diffusivity);
        let dt = cfl
            .clamp_dt(
                flow.clamp_dt(&cfl, NATURAL_DT_REQUEST.min(remaining))
                    .unwrap(),
                &thermal,
            )
            .unwrap();
        let fstep = flow
            .step(&cfl, dt, Some(&temperature), Some(&sphere))
            .unwrap();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        let mut state = tstep.state;
        for (i, j, k) in sphere.cells() {
            state.set_value(i, j, k, NATURAL_HOT);
        }
        temperature = state;
    }

    let velocity = flow.velocity();
    let mut plume_peak: f64 = 0.0;
    for (i, j, k) in fluid.cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let v = 0.5
            * (velocity.y_at(i as isize, j as isize, k as isize)
                + velocity.y_at(i as isize, j as isize + 1, k as isize));
        let in_plume = (x - NATURAL_CENTRE[0]).abs() <= NATURAL_RADIUS
            && (z - NATURAL_CENTRE[2]).abs() <= NATURAL_RADIUS
            && y > NATURAL_CENTRE[1] + NATURAL_RADIUS
            && y < NATURAL_EXTENT - grid.dy();
        if in_plume {
            plume_peak = plume_peak.max(v);
        }
    }
    eprintln!("xtask bench:   natural convection 3D n={n}: plume peak {plume_peak:.4e} m/s");
    plume_peak
}

// --- tau-leaping -----------------------------------------------------------

const TAU_SEED: u64 = 0x7A0_3A11;
/// A threshold high enough that no cell enters the continuum regime, so the
/// exact run is pure Gillespie and the tau run is pure tau-leaping.
const TAU_HIGH_THRESHOLD: u64 = u64::MAX;

fn tau_tissue_network(decay: f64) -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("respiration", [("O2", 1.0)], [("CO2", 1.0)])
            .with_law(MassAction::new(decay)),
    )
    .unwrap();
    net
}

fn tau_tissue_grid() -> SpatialGrid3 {
    SpatialGrid3::new(5, 2, 2, 1.0, Diffusivity::PerSpecies(vec![1.0, 0.0])).unwrap()
}

fn tau_all_cells(grid: &SpatialGrid3) -> Vec<Cell3> {
    (0..grid.cells()).map(|i| grid.cell_of(i)).collect()
}

fn tau_mean_o2(solver: &SpatialSsa3, grid: &SpatialGrid3) -> f64 {
    let cells = tau_all_cells(grid);
    let sum: f64 = cells
        .iter()
        .map(|cell| solver.mean_counts(*cell).unwrap()[0])
        .sum();
    sum / cells.len() as f64
}

/// Steady-state mean O2 from the threshold-1 continuum reference solver.
fn tau_continuum_mean_o2(net: &ReactionNetwork, grid: &SpatialGrid3, t_end: f64) -> f64 {
    let mut continuum =
        SpatialSsa3::with_threshold(net.clone(), grid.clone(), TAU_SEED, 1).unwrap();
    continuum.seed_cells(&tau_all_cells(grid), &[0, 0]).unwrap();
    continuum
        .set_wall(WallSide3::Left, Wall::permeable(2, 1000.0, 1.0))
        .unwrap();
    continuum.run(t_end, 0.01).unwrap();
    tau_all_cells(grid)
        .iter()
        .map(|cell| continuum.counts(*cell).unwrap()[0] as f64)
        .sum::<f64>()
        / grid.cells() as f64
}

/// Relative tau-leap error against the continuum tissue slab, plus the measured
/// speedup over exact SSA. The speedup is timing-dependent and therefore
/// skipped in a debug build.
fn tau_leap_metrics() -> (f64, Option<f64>) {
    let decay = 0.4;
    let dt = 0.1;
    let burn_in = 30.0;
    let window = 20.0;
    let net = tau_tissue_network(decay);
    let grid = tau_tissue_grid();
    let cells = tau_all_cells(&grid);
    let wall = Wall::permeable(2, 1000.0, 1.0);

    let fresh = || {
        let mut solver =
            SpatialSsa3::with_threshold(net.clone(), grid.clone(), TAU_SEED, TAU_HIGH_THRESHOLD)
                .unwrap();
        solver.seed_cells(&cells, &[0, 0]).unwrap();
        solver.set_wall(WallSide3::Left, wall.clone()).unwrap();
        solver
    };

    let continuum = tau_continuum_mean_o2(&net, &grid, burn_in + window);

    // The exact-SSA side of the ratio is the noisy one, so measure the pair
    // several times and keep the median speedup rather than one sample.
    let repeats = if cfg!(debug_assertions) { 1 } else { 3 };
    let mut speedups = Vec::with_capacity(repeats);
    let mut tau_mean = 0.0;
    for _ in 0..repeats {
        let mut tau = fresh();
        let tau_started = Instant::now();
        tau.run_tau(burn_in, dt).unwrap();
        tau.reset_statistics();
        tau.run_tau(burn_in + window, dt).unwrap();
        let tau_elapsed = tau_started.elapsed();

        let mut ssa = fresh();
        let ssa_started = Instant::now();
        ssa.run(burn_in, dt).unwrap();
        ssa.reset_statistics();
        ssa.run(burn_in + window, dt).unwrap();
        let ssa_elapsed = ssa_started.elapsed();

        tau_mean = tau_mean_o2(&tau, &grid);
        if !cfg!(debug_assertions) {
            speedups.push(ssa_elapsed.as_secs_f64() / tau_elapsed.as_secs_f64().max(1e-9));
        }
    }

    let accuracy = (tau_mean - continuum).abs() / continuum;
    let speedup = if speedups.is_empty() {
        None
    } else {
        speedups.sort_by(f64::total_cmp);
        Some(speedups[speedups.len() / 2])
    };
    eprintln!(
        "xtask bench:   tau mean O2 {tau_mean:.2} vs continuum {continuum:.2} \
         (relative error {accuracy:.3}), speedup {}",
        match speedup {
            Some(speedup) => format!("{speedup:.1}x"),
            None => "skipped in a debug build".into(),
        }
    );
    (accuracy, speedup)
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
        coupled3d_gpu_throughput: metrics
            .get("coupled3d_gpu_throughput")
            .and_then(Value::as_f64),
        pressure_3d_warm_iterations: required("pressure_3d_warm_iterations")?,
        cavity_2d_ghia_error: required("cavity_2d_ghia_error")?,
        cavity_3d_midplane_error: required("cavity_3d_midplane_error")?,
        conjugate_3d_temperature_error: required("conjugate_3d_temperature_error")?,
        mms_coupled_velocity_order: required("mms_coupled_velocity_order")?,
        mms_coupled3d_temperature_order: required("mms_coupled3d_temperature_order")?,
        rayleigh_benard3d_critical_ra: required("rayleigh_benard3d_critical_ra")?,
        natural_convection3d_plume_peak: required("natural_convection3d_plume_peak")?,
        tau_leap_accuracy: required("tau_leap_accuracy")?,
        tau_leap_speedup: metrics.get("tau_leap_speedup").and_then(Value::as_f64),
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
    outcomes.push(gpu_metric_outcome(
        "coupled3d_gpu_throughput",
        baseline.coupled3d_gpu_throughput,
        measured.coupled3d_gpu_throughput,
        &baseline.environment,
        &measured.environment,
    ));
    outcomes.push(absolute_band(
        "pressure_3d_warm_iterations",
        baseline.pressure_3d_warm_iterations,
        measured.pressure_3d_warm_iterations,
        PRESSURE_ITERATIONS_BAND,
    ));
    outcomes.push(absolute_band(
        "cavity_2d_ghia_error",
        baseline.cavity_2d_ghia_error,
        measured.cavity_2d_ghia_error,
        CAVITY_ERROR_BAND,
    ));
    outcomes.push(absolute_band(
        "cavity_3d_midplane_error",
        baseline.cavity_3d_midplane_error,
        measured.cavity_3d_midplane_error,
        CAVITY_3D_ERROR_BAND,
    ));
    outcomes.push(relative_band(
        "conjugate_3d_temperature_error",
        baseline.conjugate_3d_temperature_error,
        measured.conjugate_3d_temperature_error,
        CONJUGATE_ERROR_BAND,
    ));
    outcomes.push(absolute_band(
        "mms_coupled_velocity_order",
        baseline.mms_coupled_velocity_order,
        measured.mms_coupled_velocity_order,
        ORDER_BAND,
    ));
    outcomes.push(absolute_band(
        "mms_coupled3d_temperature_order",
        baseline.mms_coupled3d_temperature_order,
        measured.mms_coupled3d_temperature_order,
        ORDER_BAND,
    ));
    outcomes.push(relative_band(
        "rayleigh_benard3d_critical_ra",
        baseline.rayleigh_benard3d_critical_ra,
        measured.rayleigh_benard3d_critical_ra,
        RAYLEIGH_CRITICAL_BAND,
    ));
    outcomes.push(relative_band(
        "natural_convection3d_plume_peak",
        baseline.natural_convection3d_plume_peak,
        measured.natural_convection3d_plume_peak,
        PLUME_PEAK_BAND,
    ));
    outcomes.push(absolute_band(
        "tau_leap_accuracy",
        baseline.tau_leap_accuracy,
        measured.tau_leap_accuracy,
        TAU_ACCURACY_BAND,
    ));
    outcomes.push(tau_speedup_outcome(baseline, measured));
    outcomes
}

fn gpu_outcome(baseline: &Measurements, measured: &Measurements) -> Outcome {
    gpu_metric_outcome(
        "gpu_f32_throughput",
        baseline.gpu_f32_throughput,
        measured.gpu_f32_throughput,
        &baseline.environment,
        &measured.environment,
    )
}

fn gpu_metric_outcome(
    metric: &'static str,
    baseline: Option<f64>,
    measured: Option<f64>,
    baseline_environment: &Environment,
    measured_environment: &Environment,
) -> Outcome {
    let band = format!("within ±{:.0}% of baseline", THROUGHPUT_BAND * 100.0);
    match (baseline, measured) {
        (Some(baseline_value), Some(measured_value)) => {
            if baseline_environment.gpu_adapter != measured_environment.gpu_adapter {
                Outcome {
                    metric,
                    baseline: Some(baseline_value),
                    measured: Some(measured_value),
                    band,
                    status: Status::Skip(format!(
                        "adapter changed ({} -> {})",
                        baseline_environment
                            .gpu_adapter
                            .as_deref()
                            .unwrap_or("unknown"),
                        measured_environment
                            .gpu_adapter
                            .as_deref()
                            .unwrap_or("unknown")
                    )),
                }
            } else {
                relative_band(metric, baseline_value, measured_value, THROUGHPUT_BAND)
            }
        }
        (None, None) => Outcome {
            metric,
            baseline: None,
            measured: None,
            band,
            status: Status::Skip(
                "no throughput measured on this run (no adapter or unoptimised build)".into(),
            ),
        },
        (None, Some(measured_value)) => Outcome {
            metric,
            baseline: None,
            measured: Some(measured_value),
            band,
            status: Status::Skip("baseline has no GPU measurement".into()),
        },
        (Some(baseline_value), None) => Outcome {
            metric,
            baseline: Some(baseline_value),
            measured: None,
            band,
            status: Status::Skip(
                "no throughput measured on this run (no adapter or unoptimised build)".into(),
            ),
        },
    }
}

fn tau_speedup_outcome(baseline: &Measurements, measured: &Measurements) -> Outcome {
    let metric = "tau_leap_speedup";
    let band = format!("within ±{:.0}% of baseline", TAU_SPEEDUP_BAND * 100.0);
    match (&baseline.tau_leap_speedup, &measured.tau_leap_speedup) {
        (Some(baseline_value), Some(measured_value)) => {
            relative_band(metric, *baseline_value, *measured_value, TAU_SPEEDUP_BAND)
        }
        (None, None) => Outcome {
            metric,
            baseline: None,
            measured: None,
            band,
            status: Status::Skip("no throughput measured on this run (unoptimised build)".into()),
        },
        (None, Some(_)) => Outcome {
            metric,
            baseline: None,
            measured: measured.tau_leap_speedup,
            band,
            status: Status::Skip("baseline has no tau-leap speedup measurement".into()),
        },
        (Some(_), None) => Outcome {
            metric,
            baseline: baseline.tau_leap_speedup,
            measured: None,
            band,
            status: Status::Skip("no throughput measured on this run (unoptimised build)".into()),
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

    #[test]
    fn cargo_artifacts_use_the_reported_paths_including_fresh_builds() {
        let messages = r#"
{"reason":"compiler-artifact","target":{"name":"build-script-build"},"executable":"/target/debug/build/dependency"}
{"reason":"compiler-artifact","target":{"name":"physis_ffi"},"filenames":["/custom output/release/libphysis_ffi.rlib","/custom output/release/libphysis_ffi.so"]}
{"reason":"compiler-artifact","target":{"name":"physis"},"fresh":true,"executable":"/custom output/release/physis"}
{"reason":"build-finished","success":true}
"#;
        assert_eq!(
            cargo_artifact::artifact(messages, None),
            Some(PathBuf::from("/custom output/release/physis"))
        );
        assert_eq!(
            cargo_artifact::artifact(messages, Some("libphysis_ffi.so")),
            Some(PathBuf::from("/custom output/release/libphysis_ffi.so"))
        );
        assert!(cargo_artifact::artifact(messages, Some("missing.dll")).is_none());
        assert!(cargo_artifact::artifact("", None).is_none());
    }

    #[test]
    fn cargo_rebuilds_a_changed_cli_in_the_selected_target_and_profile() {
        use std::fs;

        // Keep this independent of the real CLI and its build directory.
        let root = std::env::temp_dir().join(format!(
            "physis-fixture-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            r#"
[package]
name = "physis-cli"
version = "0.1.0"
edition = "2024"

[[bin]]
name = "physis"
path = "main.rs"

[features]
default = ["surrogate"]
surrogate = []
"#,
        )
        .unwrap();
        fs::write(
            root.join("Cargo.lock"),
            r#"version = 4
[[package]]
name = "physis-cli"
version = "0.1.0"
"#,
        )
        .unwrap();
        let source = root.join("main.rs");
        let target = root.join("custom target");
        let build = |profile: &str, enabled| {
            let path =
                cargo_artifact::build_in(&root, &target.join(profile), None, enabled).unwrap();
            assert!(
                path.canonicalize()
                    .unwrap()
                    .starts_with(target.canonicalize().unwrap())
            );
            assert!(path.parent().unwrap().ends_with(profile));
            String::from_utf8(Command::new(path).output().unwrap().stdout).unwrap()
        };
        fs::write(&source, r#"fn main() { print!("old") }"#).unwrap();
        assert_eq!(build("release", None), "old");
        assert_eq!(build("debug", None), "old");
        fs::write(
            &source,
            r#"fn main() { print!("new {}", cfg!(feature = "surrogate")) }"#,
        )
        .unwrap();
        assert_eq!(build("debug", None), "new true");
        assert_eq!(build("debug", Some(false)), "new false");
        assert_eq!(build("debug", Some(true)), "new true");
        fs::remove_dir_all(root).unwrap();
    }

    fn healthy() -> Measurements {
        Measurements {
            advection_2d_order: 2.0,
            advection_3d_order: 2.0,
            hot_sphere_energy_drift: 1.0e-16,
            tissue_oxygen_drift: 3.0e-16,
            mpm_wave_speed_error: -0.0014,
            ssa_diffusion_length: 3.003,
            gpu_f32_throughput: Some(1.0e9),
            coupled3d_gpu_throughput: Some(4.0e7),
            pressure_3d_warm_iterations: 8.0,
            cavity_2d_ghia_error: 0.056,
            cavity_3d_midplane_error: 0.037,
            conjugate_3d_temperature_error: 3.7e-3,
            mms_coupled_velocity_order: 0.95,
            mms_coupled3d_temperature_order: 1.91,
            rayleigh_benard3d_critical_ra: 1677.0,
            natural_convection3d_plume_peak: 0.1,
            tau_leap_accuracy: 0.0038,
            tau_leap_speedup: Some(7.8),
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

        let mut measured = healthy();
        measured.coupled3d_gpu_throughput = Some(2.0e7);
        assert_eq!(failures(&baseline, &measured), ["coupled3d_gpu_throughput"]);
        measured.coupled3d_gpu_throughput = Some(4.5e7);
        assert!(failures(&baseline, &measured).is_empty());
        measured.coupled3d_gpu_throughput = None;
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
    fn new_capability_bands_catch_a_regression_and_skip_debug_speedup() {
        let baseline = healthy();

        let mut measured = healthy();
        measured.pressure_3d_warm_iterations = 12.0;
        assert_eq!(
            failures(&baseline, &measured),
            ["pressure_3d_warm_iterations"]
        );

        let mut measured = healthy();
        measured.cavity_2d_ghia_error = 0.075;
        assert_eq!(failures(&baseline, &measured), ["cavity_2d_ghia_error"]);

        let mut measured = healthy();
        measured.conjugate_3d_temperature_error = 0.005;
        assert_eq!(
            failures(&baseline, &measured),
            ["conjugate_3d_temperature_error"]
        );

        let mut measured = healthy();
        measured.mms_coupled_velocity_order = 0.6;
        assert_eq!(
            failures(&baseline, &measured),
            ["mms_coupled_velocity_order"]
        );

        let mut measured = healthy();
        measured.tau_leap_accuracy = 0.02;
        assert_eq!(failures(&baseline, &measured), ["tau_leap_accuracy"]);

        let mut measured = healthy();
        measured.tau_leap_speedup = Some(2.0);
        assert_eq!(failures(&baseline, &measured), ["tau_leap_speedup"]);

        let mut measured = healthy();
        measured.tau_leap_speedup = None;
        assert!(failures(&baseline, &measured).is_empty());
    }

    #[test]
    fn three_d_validation_bands_catch_a_regression() {
        let baseline = healthy();

        let mut measured = healthy();
        measured.cavity_3d_midplane_error = 0.05;
        assert_eq!(failures(&baseline, &measured), ["cavity_3d_midplane_error"]);

        let mut measured = healthy();
        measured.mms_coupled3d_temperature_order = 1.5;
        assert_eq!(
            failures(&baseline, &measured),
            ["mms_coupled3d_temperature_order"]
        );

        let mut measured = healthy();
        measured.rayleigh_benard3d_critical_ra = 1850.0;
        assert_eq!(
            failures(&baseline, &measured),
            ["rayleigh_benard3d_critical_ra"]
        );

        let mut measured = healthy();
        measured.natural_convection3d_plume_peak = 0.15;
        assert_eq!(
            failures(&baseline, &measured),
            ["natural_convection3d_plume_peak"]
        );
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
        assert_eq!(
            loaded.coupled3d_gpu_throughput,
            measured.coupled3d_gpu_throughput
        );
        assert_eq!(
            loaded.pressure_3d_warm_iterations,
            measured.pressure_3d_warm_iterations
        );
        assert_eq!(loaded.tau_leap_speedup, measured.tau_leap_speedup);
    }
}
