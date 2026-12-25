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

use std::fmt;
use std::time::{Duration, Instant};

use physis_scale::coarse3d::Model3;
use physis_scale::field::FineField;
use physis_scale::field3d::FineField3D;
use physis_scale::grid::{Edge, IsotropicProblem, Sides};
use physis_scale::grid3d::{IsotropicProblem3, Sides3, relative_l2_3d};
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

fn json_number(value: f64) -> String {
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
