//! Driving the lowered configuration through a finite-volume solver and
//! rendering the run report.
//!
//! The CPU path is the `physis-discir` reference solver. The GPU path runs the
//! same flux-form thermal step on Metal in double-single (see
//! `physis_gpu::DsTransportSolver`), reads the field back at census intervals
//! and accumulates the conservation totals in `f64` on the host.

use std::fmt;
use std::time::Duration;

use physis_discir::{
    AdvectionDiffusion, Bounds, ConservationLedger, ConservationReport, KahanSum, Region, Scalar2D,
};
use physis_gpu::{Device, DsTransportSolver, Grid as GpuGrid, TransportModel};

use crate::lower::Config;

/// A completed run.
#[derive(Debug)]
pub struct Outcome {
    /// Backend that produced the report, e.g. `cpu` or `gpu (metal)`.
    pub backend: String,
    /// Time steps taken.
    pub steps: usize,
    /// Simulated seconds.
    pub simulated_seconds: f64,
    /// Largest local CFL number observed.
    pub max_courant: f64,
    /// Conservation accounting.
    pub conservation: ConservationReport,
    /// Mean temperature over the body.
    pub sphere_mean: f64,
    /// Mean temperature over the fluid.
    pub water_mean: f64,
    /// Wall-clock duration of parse, check, lowering and stepping.
    pub elapsed: Duration,
}

/// Advances the configuration by at most `step_cap` steps.
///
/// # Errors
///
/// Returns a message when the solver rejects a step (a malformed `dt`, a grid
/// mismatch, or a non-positive coefficient).
pub fn execute(config: &Config, step_cap: Option<u32>) -> Result<Outcome, String> {
    let model =
        AdvectionDiffusion::from_fields(config.velocity_field(), config.diffusivity.clone())
            .with_capacity(config.capacity.field().clone())
            .with_bounds(Bounds::neumann());

    let mut temperature = config.temperature.clone();
    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&temperature, &config.capacity);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon.max(1.0);
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let advance = temperature
            .advance_local(&model, &config.cfl, remaining)
            .map_err(|error| format!("solver step failed: {error}"))?;
        ledger.account_flux(&advance.fluxes, advance.coarse_dt);
        max_courant = max_courant.max(advance.max_courant);
        temperature = advance.state;
        time = (time + advance.coarse_dt).min(horizon);
        steps += 1;
    }

    let mut conservation = ledger.finish(None, Some((&temperature, &config.capacity)));
    conservation.mass_initial = config.mass;
    conservation.mass_final = config.mass;
    conservation.mass_drift = 0.0;
    let sphere_mean = mean_temperature(&temperature, &config.sphere);
    let water_mean = mean_temperature(&temperature, &config.sphere.complement());

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
    })
}

/// Number of census readbacks the GPU path takes over a run.
const CENSUS_BUCKETS: usize = 8;

/// Advances the configuration on the GPU by at most `step_cap` steps.
///
/// The thermal step is the same flux-form advection–diffusion update the CPU
/// path runs, in double-single on the device. The host uploads the state and
/// the piecewise capacity/diffusivity, applies the same CFL control, reads the
/// double-single planes back every census interval (`run / 8` steps, at least
/// one) and accumulates the energy totals in `f64` with Kahan compensation.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid or a readback fails.
pub fn execute_gpu(
    config: &Config,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Outcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU solver failed: {error}");
    let nx = config.grid.nx();
    let ny = config.grid.ny();
    let grid = GpuGrid::new(nx as u32, ny as u32)
        .map_err(|error| format!("GPU grid rejected: {error}"))?;
    let volume = config.grid.volume();

    let mut capacity = vec![0.0; grid.len()];
    let mut diffusivity = vec![0.0; grid.len()];
    let mut temperature = vec![0.0; grid.len()];
    for (i, j) in config.grid.iter_cells() {
        let index = grid.index(i as u32, j as u32);
        capacity[index] = config.capacity.at(i as isize, j as isize);
        diffusivity[index] = config.diffusivity.value(i as isize, j as isize);
        temperature[index] = config.temperature.value(i as isize, j as isize);
    }

    let mut model = TransportModel::new(
        config.grid.dx(),
        config.grid.dy(),
        config.velocity,
        capacity.clone(),
        diffusivity,
        config.cfl.max_courant,
    );
    model.substep_threshold = config.cfl.substep_threshold;
    let mut solver = DsTransportSolver::new(device, grid, model)
        .map_err(|error| format!("GPU solver setup failed: {error}"))?;
    solver.upload_state(&temperature).map_err(lane)?;

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon.max(1.0);
    let stable = solver.stable_dt();
    let expected = if stable.is_finite() {
        (horizon / stable).ceil().max(1.0) as usize
    } else {
        1
    };
    let census = expected.div_ceil(CENSUS_BUCKETS).max(1);

    let energy_initial = energy(&temperature, &capacity, grid, volume);
    let mut census_totals = vec![energy_initial];
    let mut latest = temperature;
    let mut read_step = 0;
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let advance = solver.step(remaining).map_err(lane)?;
        max_courant = max_courant.max(advance.max_courant);
        time = (time + advance.coarse_dt).min(horizon);
        steps += 1;
        if steps % census == 0 || time >= horizon - tolerance {
            latest = solver.read_f64().map_err(lane)?;
            census_totals.push(energy(&latest, &capacity, grid, volume));
            read_step = steps;
        }
    }
    if read_step != steps {
        latest = solver.read_f64().map_err(lane)?;
        census_totals.push(energy(&latest, &capacity, grid, volume));
    }

    let energy_final = census_totals.last().copied().unwrap_or(energy_initial);
    let (energy_in, energy_out) = solver.boundary_totals();
    let conservation = ConservationReport {
        mass_initial: config.mass,
        mass_final: config.mass,
        mass_in: 0.0,
        mass_out: 0.0,
        mass_drift: 0.0,
        energy_initial,
        energy_final,
        energy_in,
        energy_out,
        energy_drift: (energy_final - energy_initial) - (energy_in - energy_out),
    };
    let sphere_mean = gpu_region_mean(&latest, grid, &config.sphere);
    let water_mean = gpu_region_mean(&latest, grid, &config.sphere.complement());

    Ok(Outcome {
        backend: format!("gpu ({})", device.info().backend).to_lowercase(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
    })
}

/// `sum(capacity * temperature * volume)` over the interior, Kahan-compensated.
fn energy(field: &[f64], capacity: &[f64], grid: GpuGrid, volume: f64) -> f64 {
    let mut sum = KahanSum::new();
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            sum.add(capacity[index] * field[index] * volume);
        }
    }
    sum.value()
}

/// Mean temperature over the cells of `region`, Kahan-compensated.
fn gpu_region_mean(field: &[f64], grid: GpuGrid, region: &Region) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut sum = KahanSum::new();
    for (i, j) in region.cells() {
        sum.add(field[grid.index(i as u32, j as u32)]);
    }
    sum.value() / count as f64
}

fn mean_temperature(temperature: &Scalar2D, region: &Region) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut total = KahanSum::new();
    for (i, j) in region.cells() {
        total.add(temperature.value(i as isize, j as isize));
    }
    total.value() / count as f64
}

/// A run report as the text the CLI prints.
pub struct Report<'a> {
    pub outcome: &'a Outcome,
    pub config: &'a Config,
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            self.config.grid.nx(),
            self.config.grid.ny(),
            self.config.grid.dx()
        )?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(
            f,
            "mass drift: {:?} (relative {:?})",
            conservation.mass_drift,
            conservation.mass_drift_relative()
        )?;
        writeln!(
            f,
            "energy drift: {:?} (relative {:?})",
            conservation.energy_drift,
            conservation.energy_drift_relative()
        )?;
        writeln!(f, "sphere mean temperature: {:?} K", outcome.sphere_mean)?;
        writeln!(f, "water mean temperature: {:?} K", outcome.water_mean)?;
        write!(f, "elapsed: {:?} s", outcome.elapsed.as_secs_f64())
    }
}

/// The same report as one JSON object.
pub fn to_json(outcome: &Outcome, config: &Config) -> String {
    let conservation = &outcome.conservation;
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"backend\": {},\n",
        json_string(&outcome.backend)
    ));
    out.push_str(&format!("  \"steps\": {},\n", outcome.steps));
    out.push_str(&format!(
        "  \"simulated_seconds\": {},\n",
        json_number(outcome.simulated_seconds)
    ));
    out.push_str(&format!(
        "  \"max_courant\": {},\n",
        json_number(outcome.max_courant)
    ));
    out.push_str(&format!(
        "  \"mass_drift\": {},\n",
        json_number(conservation.mass_drift)
    ));
    out.push_str(&format!(
        "  \"mass_drift_relative\": {},\n",
        json_number(conservation.mass_drift_relative())
    ));
    out.push_str(&format!(
        "  \"energy_drift\": {},\n",
        json_number(conservation.energy_drift)
    ));
    out.push_str(&format!(
        "  \"energy_drift_relative\": {},\n",
        json_number(conservation.energy_drift_relative())
    ));
    out.push_str(&format!(
        "  \"sphere_mean_temperature\": {},\n",
        json_number(outcome.sphere_mean)
    ));
    out.push_str(&format!(
        "  \"water_mean_temperature\": {},\n",
        json_number(outcome.water_mean)
    ));
    out.push_str(&format!(
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    out.push_str(&format!(
        "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
        config.grid.nx(),
        config.grid.ny(),
        json_number(config.grid.dx())
    ));
    out.push_str("  \"notes\": [");
    for (index, note) in config.notes.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_string(note));
    }
    out.push_str("]\n}\n");
    out
}

fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_string()
    }
}

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => out.push_str("\\u0000"),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}
