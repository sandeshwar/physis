//! The GPU execution path for `physis run`.
//!
//! Kept beside `simulate` rather than inside it because `physis-ffi` compiles
//! `simulate.rs` by path to reuse the CPU reference report, and the host
//! embedding must not pull the graphics stack into its C ABI.

use std::time::Duration;

use physis_discir::flow::IncompressibleFlow;
use physis_discir::{ConservationReport, HeatCapacity, KahanSum, Region, Scalar2D};
use physis_gpu::{CoupledModel, Device, DsTransportSolver, Grid as GpuGrid, TransportModel};

use crate::lower::{FlowThermalConfig, ThermalConfig};
use crate::simulate::{CoupledThermal, Outcome};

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

/// Runs the coupled thermal–flow configuration on the GPU by at most
/// `step_cap` steps.
///
/// The momentum prediction, Brinkman penalization and pressure projection stay
/// on the CPU reference solver; the energy equation advances through the
/// double-single coupled kernel with the projected staggered velocity. The
/// step length is clamped with [`crate::simulate::clamp_coupled_dt`], exactly
/// as on the CPU path, and the conservation ledger is closed from census
/// readbacks of the double-single state.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid or a readback fails.
pub fn execute_coupled(
    config: &FlowThermalConfig,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Outcome, String> {
    crate::simulate::execute_coupled(config, step_cap, |flow, capacity, diffusivity, region| {
        CoupledGpu::new(device, config, flow, capacity, diffusivity, region)
    })
}

/// The GPU energy step and its live host mirror of the temperature field.
struct CoupledGpu<'a> {
    device: &'a Device,
    grid: GpuGrid,
    solver: DsTransportSolver<'a>,
    temperature: Scalar2D,
    max_courant: f64,
    energy_initial: f64,
    census: usize,
    steps: usize,
    census_energies: Vec<f64>,
    boundary_in: f64,
    boundary_out: f64,
}

impl<'a> CoupledGpu<'a> {
    fn new(
        device: &'a Device,
        config: &FlowThermalConfig,
        flow: &IncompressibleFlow,
        capacity: &HeatCapacity,
        diffusivity: &Scalar2D,
        region: &Region,
    ) -> Result<Self, String> {
        let lane = |error: physis_gpu::GpuError| format!("GPU coupled solver failed: {error}");
        let grid = GpuGrid::new(config.grid.nx() as u32, config.grid.ny() as u32)
            .map_err(|error| format!("GPU grid rejected: {error}"))?;
        let model = coupled_model(
            flow,
            capacity,
            diffusivity,
            region,
            grid,
            config.cfl.max_courant,
        );
        let mut solver = DsTransportSolver::new_coupled(device, grid, model)
            .map_err(|error| format!("GPU coupled solver setup failed: {error}"))?;
        let temperature = config.temperature.clone();
        solver
            .upload_state(&haloed_field(&temperature, grid))
            .map_err(lane)?;
        let stable = flow.stable_dt(&config.cfl);
        let expected = stable.map_or(1, |limit| {
            (config.duration / limit).ceil().max(1.0) as usize
        });
        Ok(Self {
            device,
            grid,
            solver,
            energy_initial: capacity.energy(&temperature),
            temperature,
            max_courant: config.cfl.max_courant,
            census: expected.div_ceil(CENSUS_BUCKETS).max(1),
            steps: 0,
            census_energies: Vec::new(),
            boundary_in: 0.0,
            boundary_out: 0.0,
        })
    }

    /// Rebuilds the solver for the new material fields and body mask, keeping
    /// the boundary account already accumulated before the change.
    fn rebuild(
        &mut self,
        flow: &IncompressibleFlow,
        capacity: &HeatCapacity,
        diffusivity: &Scalar2D,
        region: &Region,
    ) -> Result<(), String> {
        let lane = |error: physis_gpu::GpuError| format!("GPU coupled solver failed: {error}");
        let (boundary_in, boundary_out) = self.solver.boundary_totals();
        self.boundary_in += boundary_in;
        self.boundary_out += boundary_out;
        let max_courant = self.max_courant;
        let model = coupled_model(flow, capacity, diffusivity, region, self.grid, max_courant);
        let mut solver = DsTransportSolver::new_coupled(self.device, self.grid, model)
            .map_err(|error| format!("GPU coupled solver setup failed: {error}"))?;
        solver
            .upload_state(&haloed_field(&self.temperature, self.grid))
            .map_err(lane)?;
        self.solver = solver;
        Ok(())
    }
}

impl CoupledThermal for CoupledGpu<'_> {
    fn backend(&self) -> String {
        format!("gpu ({})", self.device.info().backend).to_lowercase()
    }

    fn temperature(&self) -> &Scalar2D {
        &self.temperature
    }

    fn temperature_mut(&mut self) -> &mut Scalar2D {
        &mut self.temperature
    }

    fn advance(
        &mut self,
        flow: &IncompressibleFlow,
        capacity: &HeatCapacity,
        _diffusivity: &Scalar2D,
        dt: f64,
    ) -> Result<(), String> {
        let lane = |error: physis_gpu::GpuError| format!("GPU coupled solver failed: {error}");
        let nx = self.grid.width() as usize;
        let ny = self.grid.height() as usize;
        let mut velocity_x = Vec::with_capacity((nx + 1) * ny);
        for j in 0..ny {
            for i in 0..=nx {
                velocity_x.push(flow.velocity().x_at(i as isize, j as isize));
            }
        }
        let mut velocity_y = Vec::with_capacity(nx * (ny + 1));
        for j in 0..=ny {
            for i in 0..nx {
                velocity_y.push(flow.velocity().y_at(i as isize, j as isize));
            }
        }
        self.solver
            .update_velocity(&velocity_x, &velocity_y)
            .map_err(lane)?;
        self.solver.step(dt).map_err(lane)?;
        let haloed = self.solver.read_f64().map_err(lane)?;
        for y in 0..ny {
            for x in 0..nx {
                self.temperature
                    .set_value(x, y, haloed[self.grid.index(x as u32, y as u32)]);
            }
        }
        self.steps += 1;
        if self.steps.is_multiple_of(self.census) {
            self.census_energies
                .push(capacity.energy(&self.temperature));
        }
        Ok(())
    }

    fn sync(
        &mut self,
        flow: &IncompressibleFlow,
        capacity: &HeatCapacity,
        diffusivity: &Scalar2D,
        region: &Region,
    ) -> Result<(), String> {
        self.rebuild(flow, capacity, diffusivity, region)
    }

    fn conservation(&mut self, capacity: &HeatCapacity) -> Result<ConservationReport, String> {
        let energy_final = capacity.energy(&self.temperature);
        if self.census_energies.last() != Some(&energy_final) {
            self.census_energies.push(energy_final);
        }
        let (boundary_in, boundary_out) = self.solver.boundary_totals();
        let energy_in = self.boundary_in + boundary_in;
        let energy_out = self.boundary_out + boundary_out;
        Ok(ConservationReport {
            mass_initial: 0.0,
            mass_final: 0.0,
            mass_in: 0.0,
            mass_out: 0.0,
            mass_drift: 0.0,
            energy_initial: self.energy_initial,
            energy_final,
            energy_in,
            energy_out,
            energy_drift: (energy_final - self.energy_initial) - (energy_in - energy_out),
        })
    }
}

/// Builds the GPU coupled model from the CPU flow, materials and body mask.
fn coupled_model(
    flow: &IncompressibleFlow,
    capacity: &HeatCapacity,
    diffusivity: &Scalar2D,
    region: &Region,
    grid: GpuGrid,
    max_courant: f64,
) -> CoupledModel {
    let nx = grid.width() as usize;
    let ny = grid.height() as usize;
    let stride = grid.stride() as usize;
    let mut velocity_x = Vec::with_capacity((nx + 1) * ny);
    for j in 0..ny {
        for i in 0..=nx {
            velocity_x.push(flow.velocity().x_at(i as isize, j as isize));
        }
    }
    let mut velocity_y = Vec::with_capacity(nx * (ny + 1));
    for j in 0..=ny {
        for i in 0..nx {
            velocity_y.push(flow.velocity().y_at(i as isize, j as isize));
        }
    }
    let mut haloed_capacity = vec![0.0; grid.len()];
    let mut haloed_diffusivity = vec![0.0; grid.len()];
    let mut body = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let index = (j + 1) * stride + (i + 1);
            haloed_capacity[index] = capacity.at(i as isize, j as isize);
            haloed_diffusivity[index] = diffusivity.value(i as isize, j as isize);
            body[j * nx + i] = region.contains(i, j);
        }
    }
    CoupledModel::new(
        flow.grid().dx(),
        flow.grid().dy(),
        velocity_x,
        velocity_y,
        haloed_capacity,
        haloed_diffusivity,
        max_courant,
    )
    .with_body(body)
}

/// Copies the interior of a cell field into the GPU's haloed layout.
fn haloed_field(field: &Scalar2D, grid: GpuGrid) -> Vec<f64> {
    let mut out = vec![0.0; grid.len()];
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            out[grid.index(x, y)] = field.value(x as isize, y as isize);
        }
    }
    out
}
