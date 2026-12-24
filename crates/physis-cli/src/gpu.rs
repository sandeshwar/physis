//! The GPU execution path for `physis run`.
//!
//! Kept beside `simulate` rather than inside it because `physis-ffi` compiles
//! `simulate.rs` by path to reuse the CPU reference report, and the host
//! embedding must not pull the graphics stack into its C ABI.

use std::time::Duration;

use physis_discir::{ConservationReport, KahanSum, Region};
use physis_gpu::{Device, DsTransportSolver, Grid as GpuGrid, TransportModel};

use crate::lower::ThermalConfig;
use crate::simulate::Outcome;

/// Number of census readbacks the GPU path takes over a run.
const CENSUS_BUCKETS: usize = 8;

/// Advances the thermal configuration on the GPU by at most `step_cap` steps.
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
    config: &ThermalConfig,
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
        reaction: None,
        flow: None,
        flow3d: None,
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
