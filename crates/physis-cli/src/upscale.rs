//! Steady conduction renormalisation for the 2D and 3D conduction paths.
//!
//! `--upscale K` builds a `FineField` from the lowered conductivity `k`, asks
//! `physis-scale` for the periodic effective tensor of every `K x K` block
//! (or `K x K x K` cube in 3D), checks each tensor against its
//! arithmetic/harmonic bounds, and solves the steady coarse problem. When a
//! coarse gradient exceeds `--zoom-threshold`, the cells are zoomed on true
//! `k(x)` and the compared error is reported alongside the coarse-only error.
//!
//! Both coarse and zoomed fields are compared with the dense fine reference on
//! the same two-point flux discretisation, so the reported L2 error measures
//! the coefficient model rather than a difference of schemes.
//!
//! `--zoom-runtime` runs the unsteady `physis-scale` runtime (`runtime` in 2D,
//! `runtime3d` in 3D): patches spawn where a coarse step's gradient exceeds
//! `--zoom-threshold`, evolve the fine heat equation on each step, retire when
//! the internal gradient flattens, and override the coarse face conductance.
//! The report gives the coupling rounds, steps, retired patches and the L2
//! error of both the zoomed and coarse-only histories against the dense fine
//! reference.

use std::fmt;
use std::time::{Duration, Instant};

use physis_scale::coarse3d::Model3;
use physis_scale::field::FineField;
use physis_scale::field3d::FineField3D;
use physis_scale::grid::{Edge, IsotropicProblem, Sides};
use physis_scale::grid3d::{IsotropicProblem3, Sides3, relative_l2_3d};
use physis_scale::runtime::{
    RunReport, Runtime, RuntimeConfig, fine_reference_with_capacity,
    relative_l2_with_capacity as runtime_relative_l2,
};
use physis_scale::runtime3d::{
    RunReport3, Runtime3, RuntimeConfig3, fine_reference3d_with_capacity,
    relative_l2_3d_with_capacity as runtime_relative_l2_3d,
};
use physis_scale::zoom::{Model, ZoomConfig, relative_l2};
use physis_scale::zoom3d::ZoomConfig3;

use crate::lower::{Thermal3DConfig, ThermalConfig};

/// Gradient magnitude, in the unit-box macro coordinates, above which a
/// coarse cell is zoomed when `--zoom-threshold` is not supplied.
pub const DEFAULT_ZOOM_THRESHOLD: f64 = 1.0;

/// Options for an `--upscale` steady conduction run.
#[derive(Debug, Clone, Copy)]
pub struct UpscaleOptions {
    /// Fine cells per coarse cell side.
    pub ratio: usize,
    /// Macro gradient magnitude above which a coarse cell is zoomed.
    pub zoom_threshold: Option<f64>,
}

/// Summary of a zoom session on the coarse field.
#[derive(Debug, Clone)]
pub struct ZoomSummary {
    pub threshold: f64,
    pub cells: usize,
    pub rounds: usize,
    pub steps: usize,
    pub retired: usize,
    pub converged: bool,
    pub flux_continuity: f64,
}

/// Result of an `--upscale` steady conduction run.
#[derive(Debug)]
pub struct UpscaleOutcome {
    pub ratio: usize,
    pub coarse_grid: [usize; 2],
    pub cells_checked: usize,
    pub coarse_l2: f64,
    pub zoom_l2: Option<f64>,
    pub zoom: Option<ZoomSummary>,
    pub elapsed: Duration,
}

/// Result of a 3D `--upscale` steady conduction run.
#[derive(Debug)]
pub struct Upscale3DOutcome {
    pub ratio: usize,
    pub coarse_grid: [usize; 3],
    pub cells_checked: usize,
    pub coarse_l2: f64,
    pub zoom_l2: Option<f64>,
    pub zoom: Option<ZoomSummary>,
    pub elapsed: Duration,
}

/// Builds the fine conductivity field `k = diffusivity * capacity`.
fn conductivity(config: &ThermalConfig) -> Result<FineField, String> {
    let grid = &config.grid;
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut values = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let k = config.diffusivity.value(i as isize, j as isize)
                * config.capacity.at(i as isize, j as isize);
            values.push(k);
        }
    }
    FineField::new(nx, ny, values).map_err(|error| format!("fine conductivity field: {error}"))
}

fn check_bounds(model: &Model, tensors: &[physis_scale::Tensor]) -> Result<(), String> {
    for (index, (bounds, tensor)) in model.bounds().iter().zip(tensors).enumerate() {
        let (ci, cj) = (
            index % model.coarse_shape().0,
            index / model.coarse_shape().0,
        );
        bounds
            .check(tensor, 1e-9)
            .map_err(|error| format!("coarse cell ({ci}, {cj}): {error}"))?;
    }
    Ok(())
}

/// Runs the steady coarse solve, bounds check, optional zoom and the dense
/// fine comparison for a lowered 2D conduction configuration.
///
/// # Errors
///
/// Returns a message when the grid cannot be upscaled by the requested ratio,
/// when an effective tensor leaves its arithmetic/harmonic bounds, or when a
/// steady solve or zoom fails.
pub fn execute(config: &ThermalConfig, options: UpscaleOptions) -> Result<UpscaleOutcome, String> {
    let started = Instant::now();
    let ratio = options.ratio;
    if ratio == 0 {
        return Err("--upscale needs a positive factor".to_owned());
    }
    let threshold = options.zoom_threshold.unwrap_or(DEFAULT_ZOOM_THRESHOLD);
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(format!(
            "--zoom-threshold needs a finite non-negative value; got {threshold}"
        ));
    }
    let fine = conductivity(config)?;
    let (nx, ny) = (fine.nx(), fine.ny());
    if nx != ny {
        return Err(format!(
            "--upscale needs a square conduction grid; got {nx} x {ny}"
        ));
    }
    check_spacing(&[config.grid.dx(), config.grid.dy()])?;
    if !nx.is_multiple_of(ratio) {
        return Err(format!(
            "--upscale {ratio} needs grid dimensions divisible by {ratio}; got {nx} x {ny}"
        ));
    }

    let model = Model::new(fine.clone(), ratio)
        .map_err(|error| format!("upscale model rejected the field: {error}"))?;
    check_bounds(&model, model.effective_tensors())?;
    let cells_checked = model.bounds().len();
    let coarse_grid = model.coarse_shape();

    let coarse = model
        .coarse_only()
        .map_err(|error| format!("coarse steady solve failed: {error}"))?;
    let fine_solution = IsotropicProblem::new(&fine)
        .solve(Sides {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides::default()
        })
        .map_err(|error| format!("fine steady reference solve failed: {error}"))?;
    let coarse_l2 = relative_l2(&coarse, &fine_solution, ratio);

    let mut demand = Vec::new();
    for j in 0..coarse_grid.1 {
        for i in 0..coarse_grid.0 {
            let gradient = coarse.gradient(i, j);
            if gradient[0].hypot(gradient[1]) > threshold {
                demand.push((i, j));
            }
        }
    }

    let (zoom_l2, zoom) = if demand.is_empty() {
        (None, None)
    } else {
        let zoom_config = ZoomConfig {
            ratio,
            ..ZoomConfig::default()
        };
        let report = model
            .zoom(&zoom_config, &demand)
            .map_err(|error| format!("zoom failed: {error}"))?;
        check_bounds(&model, &report.tensors)?;
        let zoomed_l2 = relative_l2(&report.solution, &fine_solution, ratio);
        let retired = report.cells.iter().filter(|cell| cell.retired).count();
        (
            Some(zoomed_l2),
            Some(ZoomSummary {
                threshold,
                cells: demand.len(),
                rounds: report.rounds,
                steps: report.zoom_steps,
                retired,
                converged: report.converged,
                flux_continuity: report.flux_continuity,
            }),
        )
    };

    Ok(UpscaleOutcome {
        ratio,
        coarse_grid: [coarse_grid.0, coarse_grid.1],
        cells_checked,
        coarse_l2,
        zoom_l2,
        zoom,
        elapsed: started.elapsed(),
    })
}

/// Builds the fine 3D conductivity field `k = diffusivity * capacity`.
fn conductivity_3d(config: &Thermal3DConfig) -> Result<FineField3D, String> {
    let grid = &config.grid;
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut values = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let kappa = config.diffusivity.value(i as isize, j as isize, k as isize);
                let capacity = config.capacity.at(i as isize, j as isize, k as isize);
                values.push(kappa * capacity);
            }
        }
    }
    FineField3D::new(nx, ny, nz, values)
        .map_err(|error| format!("fine conductivity field: {error}"))
}

fn check_bounds_3d(model: &Model3, tensors: &[physis_scale::Tensor3]) -> Result<(), String> {
    let (cx, cy, _) = model.coarse_shape();
    for (index, (bounds, tensor)) in model.bounds().iter().zip(tensors).enumerate() {
        let ci = index % cx;
        let cj = (index / cx) % cy;
        let ck = index / (cx * cy);
        bounds
            .check(tensor, 1e-9)
            .map_err(|error| format!("coarse cell ({ci}, {cj}, {ck}): {error}"))?;
    }
    Ok(())
}

/// Runs the steady coarse solve, bounds check, optional zoom and the dense
/// fine comparison for a lowered 3D conduction configuration.
///
/// # Errors
///
/// Returns a message when the grid is not cubic or cannot be upscaled by the
/// requested ratio, when an effective tensor leaves its arithmetic/harmonic
/// bounds, or when a steady solve or zoom fails.
pub fn execute_3d(
    config: &Thermal3DConfig,
    options: UpscaleOptions,
) -> Result<Upscale3DOutcome, String> {
    let started = Instant::now();
    let ratio = options.ratio;
    if ratio == 0 {
        return Err("--upscale needs a positive factor".to_owned());
    }
    let threshold = options.zoom_threshold.unwrap_or(DEFAULT_ZOOM_THRESHOLD);
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(format!(
            "--zoom-threshold needs a finite non-negative value; got {threshold}"
        ));
    }
    let fine = conductivity_3d(config)?;
    let (nx, ny, nz) = (fine.nx(), fine.ny(), fine.nz());
    if nx != ny || ny != nz {
        return Err(format!(
            "--upscale needs a cubic conduction grid; got {nx} x {ny} x {nz}"
        ));
    }
    check_spacing(&[config.grid.dx(), config.grid.dy(), config.grid.dz()])?;
    if !nx.is_multiple_of(ratio) {
        return Err(format!(
            "--upscale {ratio} needs grid dimensions divisible by {ratio}; got {nx} x {ny} x {nz}"
        ));
    }

    let model = Model3::new(fine.clone(), ratio)
        .map_err(|error| format!("upscale model rejected the field: {error}"))?;
    check_bounds_3d(&model, model.effective_tensors())?;
    let cells_checked = model.bounds().len();
    let coarse_grid = model.coarse_shape();

    let coarse = model
        .coarse_only()
        .map_err(|error| format!("coarse steady solve failed: {error}"))?;
    let fine_solution = IsotropicProblem3::new(&fine)
        .solve(Sides3 {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides3::default()
        })
        .map_err(|error| format!("fine steady reference solve failed: {error}"))?;
    let coarse_l2 = relative_l2_3d(&coarse, &fine_solution, ratio);

    let mut demand = Vec::new();
    for ck in 0..coarse_grid.2 {
        for cj in 0..coarse_grid.1 {
            for ci in 0..coarse_grid.0 {
                let gradient = coarse.gradient(ci, cj, ck);
                let magnitude = gradient[0].hypot(gradient[1]).hypot(gradient[2]);
                if magnitude > threshold {
                    demand.push((ci, cj, ck));
                }
            }
        }
    }

    let (zoom_l2, zoom) = if demand.is_empty() {
        (None, None)
    } else {
        let zoom_config = ZoomConfig3 {
            ratio,
            ..ZoomConfig3::default()
        };
        let report = model
            .zoom(&zoom_config, &demand)
            .map_err(|error| format!("zoom failed: {error}"))?;
        check_bounds_3d(&model, &report.tensors)?;
        let zoomed_l2 = relative_l2_3d(&report.solution, &fine_solution, ratio);
        let retired = report.cells.iter().filter(|cell| cell.retired).count();
        (
            Some(zoomed_l2),
            Some(ZoomSummary {
                threshold,
                cells: demand.len(),
                rounds: report.rounds,
                steps: report.zoom_steps,
                retired,
                converged: report.converged,
                flux_continuity: report.flux_continuity,
            }),
        )
    };

    Ok(Upscale3DOutcome {
        ratio,
        coarse_grid: [coarse_grid.0, coarse_grid.1, coarse_grid.2],
        cells_checked,
        coarse_l2,
        zoom_l2,
        zoom,
        elapsed: started.elapsed(),
    })
}

/// Coarse steps an unsteady `--zoom-runtime` run advances when `--steps` is
/// not supplied.
pub const DEFAULT_RUNTIME_STEPS: usize = 10;

/// Options for an unsteady `--zoom-runtime` conduction run.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeOptions {
    /// Fine cells per coarse cell side.
    pub ratio: usize,
    /// Macro gradient magnitude above which a coarse cell spawns a patch.
    pub zoom_threshold: Option<f64>,
    /// Coarse steps to advance; defaults to [`DEFAULT_RUNTIME_STEPS`].
    pub steps: Option<u32>,
}

/// Summary of an unsteady zoom runtime session.
#[derive(Debug, Clone)]
pub struct RuntimeSummary {
    pub threshold: f64,
    pub dt: f64,
    pub steps: usize,
    pub rounds: usize,
    pub created: usize,
    pub retired: usize,
    pub peak_live: usize,
    pub patch_solves: usize,
    pub converged: bool,
    pub energy_drift: f64,
}

/// Result of an unsteady 2D `--zoom-runtime` run.
#[derive(Debug)]
pub struct RuntimeOutcome {
    pub ratio: usize,
    pub coarse_grid: [usize; 2],
    pub coarse_l2: f64,
    pub zoom_l2: f64,
    pub runtime: RuntimeSummary,
    pub elapsed: Duration,
}

/// Result of an unsteady 3D `--zoom-runtime` run.
#[derive(Debug)]
pub struct Runtime3DOutcome {
    pub ratio: usize,
    pub coarse_grid: [usize; 3],
    pub coarse_l2: f64,
    pub zoom_l2: f64,
    pub runtime: RuntimeSummary,
    pub elapsed: Duration,
}

fn runtime_threshold(options: RuntimeOptions) -> Result<f64, String> {
    let threshold = options.zoom_threshold.unwrap_or(DEFAULT_ZOOM_THRESHOLD);
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(format!(
            "--zoom-threshold needs a finite non-negative value; got {threshold}"
        ));
    }
    Ok(threshold)
}

fn runtime_steps(options: RuntimeOptions) -> Result<usize, String> {
    let steps = options
        .steps
        .map_or(DEFAULT_RUNTIME_STEPS, |steps| steps as usize);
    if steps == 0 {
        return Err("--zoom-runtime needs at least one step".to_owned());
    }
    Ok(steps)
}

/// The multiscale lattice is a unit box of cubic cells, so a lattice time is
/// the physical one over the squared box side.
fn lattice_dt(dt: f64, cells: usize, spacing: f64) -> f64 {
    let side = cells as f64 * spacing;
    dt / (side * side)
}

/// Volumetric heat capacity `rho cp` of every fine cell.
fn heat_capacity(config: &ThermalConfig) -> Vec<f64> {
    let (nx, ny) = (config.grid.nx(), config.grid.ny());
    (0..nx * ny)
        .map(|p| config.capacity.at((p % nx) as isize, (p / nx) as isize))
        .collect()
}

fn heat_capacity_3d(config: &Thermal3DConfig) -> Vec<f64> {
    let (nx, ny, nz) = (config.grid.nx(), config.grid.ny(), config.grid.nz());
    (0..nx * ny * nz)
        .map(|p| {
            config.capacity.at(
                (p % nx) as isize,
                (p / nx % ny) as isize,
                (p / (nx * ny)) as isize,
            )
        })
        .collect()
}

/// The lattice has one spacing, so stretched cells would be a different problem.
fn check_spacing(spacing: &[f64]) -> Result<(), String> {
    if spacing
        .iter()
        .any(|d| (d - spacing[0]).abs() > 1e-9 * spacing[0])
    {
        return Err(format!(
            "--upscale needs equal cell spacing on every axis; got {spacing:?} m"
        ));
    }
    Ok(())
}

fn initial_temperature(config: &ThermalConfig) -> Vec<f64> {
    let (nx, ny) = (config.grid.nx(), config.grid.ny());
    let mut values = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            values.push(config.temperature.value(i as isize, j as isize));
        }
    }
    values
}

fn initial_temperature_3d(config: &Thermal3DConfig) -> Vec<f64> {
    let (nx, ny, nz) = (config.grid.nx(), config.grid.ny(), config.grid.nz());
    let mut values = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                values.push(config.temperature.value(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn summarize_runtime(report: &RunReport, threshold: f64, dt: f64, steps: usize) -> RuntimeSummary {
    RuntimeSummary {
        threshold,
        dt,
        steps,
        rounds: report.steps.iter().map(|step| step.picard_rounds).sum(),
        created: report.created(),
        retired: report.retired(),
        peak_live: report.peak_live(),
        patch_solves: report.patch_solves,
        converged: report.steps.iter().all(|step| step.converged),
        energy_drift: report.energy_drift,
    }
}

fn summarize_runtime_3d(
    report: &RunReport3,
    threshold: f64,
    dt: f64,
    steps: usize,
) -> RuntimeSummary {
    RuntimeSummary {
        threshold,
        dt,
        steps,
        rounds: report.steps.iter().map(|step| step.picard_rounds).sum(),
        created: report.created(),
        retired: report.retired(),
        peak_live: report.peak_live(),
        patch_solves: report.patch_solves,
        converged: report.steps.iter().all(|step| step.converged),
        energy_drift: report.energy_drift,
    }
}

/// Runs the unsteady zoom runtime for a lowered 2D conduction configuration
/// and compares the zoomed and coarse-only histories with the dense fine
/// reference.
///
/// The coarse step is the module's horizon divided by the step count, so the
/// run covers the declared horizon in `--steps` steps. Patches spawn when a
/// coarse cell's temperature drop exceeds `--zoom-threshold` times the coarse
/// cell width, and retire at a fifth of that threshold.
///
/// # Errors
///
/// Returns a message when the grid cannot be upscaled by the requested ratio,
/// when the threshold or step count is invalid, or when the runtime or fine
/// reference solve fails.
pub fn execute_runtime(
    config: &ThermalConfig,
    options: RuntimeOptions,
) -> Result<RuntimeOutcome, String> {
    let started = Instant::now();
    let ratio = options.ratio;
    if ratio == 0 {
        return Err("--upscale needs a positive factor".to_owned());
    }
    let threshold = runtime_threshold(options)?;
    let steps = runtime_steps(options)?;
    let fine = conductivity(config)?;
    let (nx, ny) = (fine.nx(), fine.ny());
    if nx != ny {
        return Err(format!(
            "--upscale needs a square conduction grid; got {nx} x {ny}"
        ));
    }
    check_spacing(&[config.grid.dx(), config.grid.dy()])?;
    if !nx.is_multiple_of(ratio) {
        return Err(format!(
            "--upscale {ratio} needs grid dimensions divisible by {ratio}; got {nx} x {ny}"
        ));
    }
    let dt = config.duration / steps as f64;
    let lattice_dt = lattice_dt(dt, nx, config.grid.dx());
    let coarse_n = nx / ratio;
    let h = 1.0 / coarse_n as f64;
    let create_tol = (threshold * h).max(f64::EPSILON);
    let retire_tol = 0.2 * create_tol;
    let initial = initial_temperature(config);
    let capacity = heat_capacity(config);

    let mut runtime = Runtime::with_capacity(
        fine.clone(),
        capacity.clone(),
        initial.clone(),
        RuntimeConfig {
            ratio,
            dt: lattice_dt,
            create_tol,
            retire_tol,
            ..RuntimeConfig::default()
        },
    )
    .map_err(|error| format!("zoom runtime rejected the field: {error}"))?;
    let mut baseline = Runtime::with_capacity(
        fine.clone(),
        capacity.clone(),
        initial.clone(),
        RuntimeConfig {
            dt: lattice_dt,
            ..RuntimeConfig::coarse_only(ratio)
        },
    )
    .map_err(|error| format!("coarse runtime rejected the field: {error}"))?;

    let fine_run =
        fine_reference_with_capacity(&fine, &capacity, &initial, lattice_dt, steps, 1e-12)
            .map_err(|error| format!("fine runtime reference failed: {error}"))?;
    let report = runtime
        .run(steps)
        .map_err(|error| format!("zoom runtime failed: {error}"))?;
    let coarse_report = baseline
        .run(steps)
        .map_err(|error| format!("coarse runtime failed: {error}"))?;

    let coarse_l2 = runtime_relative_l2(
        &coarse_report.final_state,
        &fine_run.values,
        &capacity,
        (nx, ny),
        ratio,
    );
    let zoom_l2 = runtime_relative_l2(
        &report.final_state,
        &fine_run.values,
        &capacity,
        (nx, ny),
        ratio,
    );

    Ok(RuntimeOutcome {
        ratio,
        coarse_grid: [coarse_n, coarse_n],
        coarse_l2,
        zoom_l2,
        runtime: summarize_runtime(&report, threshold, dt, steps),
        elapsed: started.elapsed(),
    })
}

/// Runs the unsteady zoom runtime for a lowered 3D conduction configuration
/// and compares the zoomed and coarse-only histories with the dense fine
/// reference.
///
/// # Errors
///
/// Returns a message when the grid is not cubic or cannot be upscaled by the
/// requested ratio, when the threshold or step count is invalid, or when the
/// runtime or fine reference solve fails.
pub fn execute_runtime_3d(
    config: &Thermal3DConfig,
    options: RuntimeOptions,
) -> Result<Runtime3DOutcome, String> {
    let started = Instant::now();
    let ratio = options.ratio;
    if ratio == 0 {
        return Err("--upscale needs a positive factor".to_owned());
    }
    let threshold = runtime_threshold(options)?;
    let steps = runtime_steps(options)?;
    let fine = conductivity_3d(config)?;
    let (nx, ny, nz) = (fine.nx(), fine.ny(), fine.nz());
    if nx != ny || ny != nz {
        return Err(format!(
            "--upscale needs a cubic conduction grid; got {nx} x {ny} x {nz}"
        ));
    }
    check_spacing(&[config.grid.dx(), config.grid.dy(), config.grid.dz()])?;
    if !nx.is_multiple_of(ratio) {
        return Err(format!(
            "--upscale {ratio} needs grid dimensions divisible by {ratio}; got {nx} x {ny} x {nz}"
        ));
    }
    let dt = config.duration / steps as f64;
    let lattice_dt = lattice_dt(dt, nx, config.grid.dx());
    let coarse_n = nx / ratio;
    let h = 1.0 / coarse_n as f64;
    let create_tol = (threshold * h).max(f64::EPSILON);
    let retire_tol = 0.2 * create_tol;
    let initial = initial_temperature_3d(config);
    let capacity = heat_capacity_3d(config);

    let mut runtime = Runtime3::with_capacity(
        fine.clone(),
        capacity.clone(),
        initial.clone(),
        RuntimeConfig3 {
            ratio,
            dt: lattice_dt,
            create_tol,
            retire_tol,
            ..RuntimeConfig3::default()
        },
    )
    .map_err(|error| format!("zoom runtime rejected the field: {error}"))?;
    let mut baseline = Runtime3::with_capacity(
        fine.clone(),
        capacity.clone(),
        initial.clone(),
        RuntimeConfig3 {
            dt: lattice_dt,
            ..RuntimeConfig3::coarse_only3(ratio)
        },
    )
    .map_err(|error| format!("coarse runtime rejected the field: {error}"))?;

    let fine_run =
        fine_reference3d_with_capacity(&fine, &capacity, &initial, lattice_dt, steps, 1e-10)
            .map_err(|error| format!("fine runtime reference failed: {error}"))?;
    let report = runtime
        .run(steps)
        .map_err(|error| format!("zoom runtime failed: {error}"))?;
    let coarse_report = baseline
        .run(steps)
        .map_err(|error| format!("coarse runtime failed: {error}"))?;

    let coarse_l2 = runtime_relative_l2_3d(
        &coarse_report.final_state,
        &fine_run.values,
        &capacity,
        (nx, ny, nz),
        ratio,
    );
    let zoom_l2 = runtime_relative_l2_3d(
        &report.final_state,
        &fine_run.values,
        &capacity,
        (nx, ny, nz),
        ratio,
    );

    Ok(Runtime3DOutcome {
        ratio,
        coarse_grid: [coarse_n, coarse_n, coarse_n],
        coarse_l2,
        zoom_l2,
        runtime: summarize_runtime_3d(&report, threshold, dt, steps),
        elapsed: started.elapsed(),
    })
}

/// An unsteady `--zoom-runtime` run report as the text the CLI prints.
pub struct RuntimeReport<'a> {
    pub outcome: &'a RuntimeOutcome,
    pub config: &'a ThermalConfig,
}

fn write_runtime_lines(f: &mut fmt::Formatter<'_>, runtime: &RuntimeSummary) -> fmt::Result {
    writeln!(f, "zoom threshold: {:?}", runtime.threshold)?;
    writeln!(f, "zoom steps: {}", runtime.steps)?;
    writeln!(f, "zoom rounds: {}", runtime.rounds)?;
    writeln!(f, "zoom created: {}", runtime.created)?;
    writeln!(f, "zoom retired: {}", runtime.retired)?;
    writeln!(f, "zoom peak live: {}", runtime.peak_live)?;
    writeln!(f, "zoom patch solves: {}", runtime.patch_solves)?;
    writeln!(f, "zoom energy drift: {:?}", runtime.energy_drift)?;
    writeln!(f, "zoom converged: {}", runtime.converged)
}

impl fmt::Display for RuntimeReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: cpu (upscale runtime)")?;
        writeln!(f, "upscale ratio: {}", outcome.ratio)?;
        writeln!(
            f,
            "coarse grid: {} x {} cells",
            outcome.coarse_grid[0], outcome.coarse_grid[1]
        )?;
        write_runtime_lines(f, &outcome.runtime)?;
        writeln!(f, "L2 error (coarse): {:?}", outcome.coarse_l2)?;
        writeln!(f, "L2 error (zoomed): {:?}", outcome.zoom_l2)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// A 3D unsteady `--zoom-runtime` run report as the text the CLI prints.
pub struct Runtime3DReport<'a> {
    pub outcome: &'a Runtime3DOutcome,
    pub config: &'a Thermal3DConfig,
}

impl fmt::Display for Runtime3DReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.nz(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: cpu (upscale runtime)")?;
        writeln!(f, "upscale ratio: {}", outcome.ratio)?;
        writeln!(
            f,
            "coarse grid: {} x {} x {} cells",
            outcome.coarse_grid[0], outcome.coarse_grid[1], outcome.coarse_grid[2]
        )?;
        write_runtime_lines(f, &outcome.runtime)?;
        writeln!(f, "L2 error (coarse): {:?}", outcome.coarse_l2)?;
        writeln!(f, "L2 error (zoomed): {:?}", outcome.zoom_l2)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

fn write_runtime_json(out: &mut String, runtime: &RuntimeSummary) {
    out.push_str(&format!(
        "  \"zoom\": {{\n    \"threshold\": {},\n    \"dt\": {},\n    \"steps\": {},\n    \
         \"rounds\": {},\n    \"created\": {},\n    \"retired\": {},\n    \
         \"peak_live\": {},\n    \"patch_solves\": {},\n    \"energy_drift\": {},\n    \
         \"converged\": {}\n  }},\n",
        json_number(runtime.threshold),
        json_number(runtime.dt),
        runtime.steps,
        runtime.rounds,
        runtime.created,
        runtime.retired,
        runtime.peak_live,
        runtime.patch_solves,
        json_number(runtime.energy_drift),
        runtime.converged
    ));
}

/// The same unsteady `--zoom-runtime` report as one JSON object.
pub fn runtime_to_json(outcome: &RuntimeOutcome, config: &ThermalConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (upscale runtime)\",\n");
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
        config.grid.nx(),
        config.grid.ny(),
        json_number(config.grid.dx())
    ));
    out.push_str(&format!("  \"upscale_ratio\": {},\n", outcome.ratio));
    out.push_str(&format!(
        "  \"coarse_grid\": {{\"nx\": {}, \"ny\": {}}},\n",
        outcome.coarse_grid[0], outcome.coarse_grid[1]
    ));
    write_runtime_json(&mut out, &outcome.runtime);
    out.push_str(&format!(
        "  \"l2_error_coarse\": {},\n",
        json_number(outcome.coarse_l2)
    ));
    out.push_str(&format!(
        "  \"l2_error_zoomed\": {},\n",
        json_number(outcome.zoom_l2)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {}\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("}\n");
    out
}

/// The same 3D unsteady `--zoom-runtime` report as one JSON object.
pub fn runtime_3d_to_json(outcome: &Runtime3DOutcome, config: &Thermal3DConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (upscale runtime)\",\n");
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}, \"dy\": {}, \"dz\": {}}},\n",
        config.grid.nx(),
        config.grid.ny(),
        config.grid.nz(),
        json_number(config.grid.dx()),
        json_number(config.grid.dy()),
        json_number(config.grid.dz())
    ));
    out.push_str(&format!("  \"upscale_ratio\": {},\n", outcome.ratio));
    out.push_str(&format!(
        "  \"coarse_grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}}},\n",
        outcome.coarse_grid[0], outcome.coarse_grid[1], outcome.coarse_grid[2]
    ));
    write_runtime_json(&mut out, &outcome.runtime);
    out.push_str(&format!(
        "  \"l2_error_coarse\": {},\n",
        json_number(outcome.coarse_l2)
    ));
    out.push_str(&format!(
        "  \"l2_error_zoomed\": {},\n",
        json_number(outcome.zoom_l2)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {}\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("}\n");
    out
}

/// An `--upscale` run report as the text the CLI prints.
pub struct UpscaleReport<'a> {
    pub outcome: &'a UpscaleOutcome,
    pub config: &'a ThermalConfig,
}

impl fmt::Display for UpscaleReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: cpu (upscale)")?;
        writeln!(f, "upscale ratio: {}", outcome.ratio)?;
        writeln!(
            f,
            "coarse grid: {} x {} cells",
            outcome.coarse_grid[0], outcome.coarse_grid[1]
        )?;
        writeln!(
            f,
            "effective tensors: {} cells, bounds check: ok",
            outcome.cells_checked
        )?;
        writeln!(f, "L2 error (coarse): {:?}", outcome.coarse_l2)?;
        if let (Some(l2), Some(zoom)) = (outcome.zoom_l2, &outcome.zoom) {
            writeln!(f, "zoom threshold: {:?}", zoom.threshold)?;
            writeln!(f, "zoom cells: {}", zoom.cells)?;
            writeln!(f, "zoom rounds: {}", zoom.rounds)?;
            writeln!(f, "zoom steps: {}", zoom.steps)?;
            writeln!(f, "zoom retired: {}", zoom.retired)?;
            writeln!(f, "zoom converged: {}", zoom.converged)?;
            writeln!(f, "zoom flux continuity: {:?}", zoom.flux_continuity)?;
            writeln!(f, "L2 error (zoomed): {l2:?}")?;
        } else {
            writeln!(f, "zoom cells: 0")?;
            writeln!(f, "L2 error (zoomed): none")?;
        }
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

pub(crate) fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_owned()
    }
}

/// The same `--upscale` report as one JSON object.
pub fn upscale_to_json(outcome: &UpscaleOutcome, config: &ThermalConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (upscale)\",\n");
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
        config.grid.nx(),
        config.grid.ny(),
        json_number(config.grid.dx())
    ));
    out.push_str(&format!("  \"upscale_ratio\": {},\n", outcome.ratio));
    out.push_str(&format!(
        "  \"coarse_grid\": {{\"nx\": {}, \"ny\": {}}},\n",
        outcome.coarse_grid[0], outcome.coarse_grid[1]
    ));
    out.push_str(&format!(
        "  \"cells_checked\": {},\n",
        outcome.cells_checked
    ));
    out.push_str("  \"bounds_check\": \"ok\",\n");
    out.push_str(&format!(
        "  \"l2_error_coarse\": {},\n",
        json_number(outcome.coarse_l2)
    ));
    match (outcome.zoom_l2, &outcome.zoom) {
        (Some(l2), Some(zoom)) => {
            out.push_str(&format!("  \"l2_error_zoomed\": {},\n", json_number(l2)));
            out.push_str("  \"zoom\": {\n");
            out.push_str(&format!(
                "    \"threshold\": {},\n",
                json_number(zoom.threshold)
            ));
            out.push_str(&format!("    \"cells\": {},\n", zoom.cells));
            out.push_str(&format!("    \"rounds\": {},\n", zoom.rounds));
            out.push_str(&format!("    \"steps\": {},\n", zoom.steps));
            out.push_str(&format!("    \"retired\": {},\n", zoom.retired));
            out.push_str(&format!("    \"converged\": {},\n", zoom.converged));
            out.push_str(&format!(
                "    \"flux_continuity\": {}\n",
                json_number(zoom.flux_continuity)
            ));
            out.push_str("  },\n");
        }
        _ => {
            out.push_str("  \"l2_error_zoomed\": null,\n");
            out.push_str("  \"zoom\": {\n");
            out.push_str("    \"threshold\": null,\n");
            out.push_str("    \"cells\": 0,\n");
            out.push_str("    \"rounds\": 0,\n");
            out.push_str("    \"steps\": 0,\n");
            out.push_str("    \"retired\": 0,\n");
            out.push_str("    \"converged\": true,\n");
            out.push_str("    \"flux_continuity\": 0.0\n");
            out.push_str("  },\n");
        }
    }
    out.push_str(&format!(
        "  \"elapsed_seconds\": {}\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("}\n");
    out
}

/// A 3D `--upscale` run report as the text the CLI prints.
pub struct Upscale3DReport<'a> {
    pub outcome: &'a Upscale3DOutcome,
    pub config: &'a Thermal3DConfig,
}

impl fmt::Display for Upscale3DReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        writeln!(
            f,
            "grid: {} x {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.nz(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: cpu (upscale)")?;
        writeln!(f, "upscale ratio: {}", outcome.ratio)?;
        writeln!(
            f,
            "coarse grid: {} x {} x {} cells",
            outcome.coarse_grid[0], outcome.coarse_grid[1], outcome.coarse_grid[2]
        )?;
        writeln!(
            f,
            "effective tensors: {} cells, bounds check: ok",
            outcome.cells_checked
        )?;
        writeln!(f, "L2 error (coarse): {:?}", outcome.coarse_l2)?;
        if let (Some(l2), Some(zoom)) = (outcome.zoom_l2, &outcome.zoom) {
            writeln!(f, "zoom threshold: {:?}", zoom.threshold)?;
            writeln!(f, "zoom cells: {}", zoom.cells)?;
            writeln!(f, "zoom rounds: {}", zoom.rounds)?;
            writeln!(f, "zoom steps: {}", zoom.steps)?;
            writeln!(f, "zoom retired: {}", zoom.retired)?;
            writeln!(f, "zoom converged: {}", zoom.converged)?;
            writeln!(f, "zoom flux continuity: {:?}", zoom.flux_continuity)?;
            writeln!(f, "L2 error (zoomed): {l2:?}")?;
        } else {
            writeln!(f, "zoom cells: 0")?;
            writeln!(f, "L2 error (zoomed): none")?;
        }
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// The same 3D `--upscale` report as one JSON object.
pub fn upscale_3d_to_json(outcome: &Upscale3DOutcome, config: &Thermal3DConfig) -> String {
    let mut out = String::from("{\n");
    out.push_str("  \"backend\": \"cpu (upscale)\",\n");
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}, \"dy\": {}, \"dz\": {}}},\n",
        config.grid.nx(),
        config.grid.ny(),
        config.grid.nz(),
        json_number(config.grid.dx()),
        json_number(config.grid.dy()),
        json_number(config.grid.dz())
    ));
    out.push_str(&format!("  \"upscale_ratio\": {},\n", outcome.ratio));
    out.push_str(&format!(
        "  \"coarse_grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}}},\n",
        outcome.coarse_grid[0], outcome.coarse_grid[1], outcome.coarse_grid[2]
    ));
    out.push_str(&format!(
        "  \"cells_checked\": {},\n",
        outcome.cells_checked
    ));
    out.push_str("  \"bounds_check\": \"ok\",\n");
    out.push_str(&format!(
        "  \"l2_error_coarse\": {},\n",
        json_number(outcome.coarse_l2)
    ));
    match (outcome.zoom_l2, &outcome.zoom) {
        (Some(l2), Some(zoom)) => {
            out.push_str(&format!("  \"l2_error_zoomed\": {},\n", json_number(l2)));
            out.push_str("  \"zoom\": {\n");
            out.push_str(&format!(
                "    \"threshold\": {},\n",
                json_number(zoom.threshold)
            ));
            out.push_str(&format!("    \"cells\": {},\n", zoom.cells));
            out.push_str(&format!("    \"rounds\": {},\n", zoom.rounds));
            out.push_str(&format!("    \"steps\": {},\n", zoom.steps));
            out.push_str(&format!("    \"retired\": {},\n", zoom.retired));
            out.push_str(&format!("    \"converged\": {},\n", zoom.converged));
            out.push_str(&format!(
                "    \"flux_continuity\": {}\n",
                json_number(zoom.flux_continuity)
            ));
            out.push_str("  },\n");
        }
        _ => {
            out.push_str("  \"l2_error_zoomed\": null,\n");
            out.push_str("  \"zoom\": {\n");
            out.push_str("    \"threshold\": null,\n");
            out.push_str("    \"cells\": 0,\n");
            out.push_str("    \"rounds\": 0,\n");
            out.push_str("    \"steps\": 0,\n");
            out.push_str("    \"retired\": 0,\n");
            out.push_str("    \"converged\": true,\n");
            out.push_str("    \"flux_continuity\": 0.0\n");
            out.push_str("  },\n");
        }
    }
    out.push_str(&format!(
        "  \"elapsed_seconds\": {}\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str("}\n");
    out
}
