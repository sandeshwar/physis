//! The GPU execution path for `physis run`.
//!
//! Kept beside `simulate` rather than inside it because `physis-ffi` compiles
//! `simulate.rs` by path to reuse the CPU reference report, and the host
//! embedding must not pull the graphics stack into its C ABI.

use std::time::Duration;

use physis_discir::flow::{FlowAngularImpulse, FlowImpulse, FlowStep, IncompressibleFlow};
use physis_discir::{
    AdvectionDiffusion, CflControl, ConservationReport, FaceVector2D, FluxBalance, Grid2D,
    HeatCapacity, KahanSum, Region, Region3D, Scalar2D,
};
use physis_gpu::{
    CoupledModel, Device, DsTransportSolver, DsTransportSolver3D, Grid as GpuGrid,
    Grid3D as GpuGrid3D, PressureProjection, ProjectionBounds, ProjectionConfig, TransportModel,
    TransportModel3D,
};

use crate::lower::{FlowThermalConfig, ReactionConfig, Thermal3DConfig, ThermalConfig};
use crate::simulate::{CoupledFlow, CoupledThermal, HostFlow, Outcome};

/// Number of census readbacks the GPU path takes over a run.
const CENSUS_BUCKETS: usize = 8;

/// Cells at or above which a coupled GPU run puts the pressure projection on
/// the device.
///
/// The device solve is a Jacobi-preconditioned CG in double-single: it needs
/// more iterations than the host IC(0) solve and pays a fixed dispatch and
/// host-sync cost per step. At 80x80 that overhead makes it slower than the
/// host projection, while from 256x256 (65,536 cells) the device wins; the
/// selection is made per grid so a small run does not silently take the
/// slower path.
pub(crate) const DEVICE_PROJECTION_MIN_CELLS: usize = 256 * 256;

/// Whether a coupled run on `grid` should put the pressure projection on the
/// device.
pub(crate) fn device_projection_wins(grid: &Grid2D) -> bool {
    grid.nx() * grid.ny() >= device_projection_min_cells()
}

/// A `note:` line stating which pressure-projection path a coupled GPU run
/// will take and why.
pub(crate) fn projection_note(grid: &Grid2D) -> String {
    let cells = grid.nx() * grid.ny();
    let threshold = device_projection_min_cells();
    if cells >= threshold {
        format!(
            "the coupled pressure projection runs on the device \
             ({cells} cells, at or above the {threshold} cell threshold)"
        )
    } else {
        format!(
            "the coupled run keeps the pressure projection on the host because \
             {cells} cells is below the {threshold} cell threshold where the device solve wins"
        )
    }
}

/// Cell count below which the host projection is kept. `PHYSIS_GPU_PROJECTION_MIN_CELLS`
/// overrides it so a measurement can force either path on the same grid.
fn device_projection_min_cells() -> usize {
    std::env::var("PHYSIS_GPU_PROJECTION_MIN_CELLS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEVICE_PROJECTION_MIN_CELLS)
}

/// Cells at or above which a reaction GPU run puts diffusion on the device.
///
/// Reuses the coupled projection's measured 65,536-cell crossover: a small
/// grid pays the device dispatch and the per-step host sync without enough
/// cells to amortise them, so it stays on the host reference advance.
pub(crate) const DEVICE_DIFFUSION_MIN_CELLS: usize = DEVICE_PROJECTION_MIN_CELLS;

/// Overrides the diffusion threshold so a measurement or test can force either
/// path on the same grid.
fn device_diffusion_min_cells() -> usize {
    std::env::var("PHYSIS_GPU_DIFFUSION_MIN_CELLS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEVICE_DIFFUSION_MIN_CELLS)
}

/// Whether a reaction run on `config` should put diffusion on the device.
///
/// The fixed-concentration limit (`p -> infinity`) needs a Dirichlet face the
/// device transport kernel does not implement, so that case stays on the host.
pub(crate) fn reaction_uses_device(config: &ReactionConfig) -> bool {
    let mobile_species = config
        .species_fields
        .iter()
        .filter(|field| field.diffusivity > 0.0)
        .count();
    config.network.reactions().len() == 1
        && mobile_species == 1
        && config.permeability.is_finite()
        && config.grid.nx() * config.grid.ny() >= device_diffusion_min_cells()
}

/// A `note:` line stating which reaction-diffusion path a run will take and
/// what remains on the host.
pub(crate) fn reaction_note(config: &ReactionConfig) -> String {
    let cells = config.grid.nx() * config.grid.ny();
    let threshold = device_diffusion_min_cells();
    let mobile_species = config
        .species_fields
        .iter()
        .filter(|field| field.diffusivity > 0.0)
        .count();
    if config.network.reactions().len() > 1 || mobile_species > 1 {
        "multiple reactions or diffusing species keep the reaction diffusion step on the CPU \
         backend; the device kernel transports a single diffusing species"
            .to_owned()
    } else if !config.permeability.is_finite() {
        "the fixed-concentration vessel wall needs a Dirichlet diffusion step the device kernel \
         does not implement; the reaction solve runs on the CPU backend"
            .to_owned()
    } else if cells >= threshold {
        format!(
            "the reaction diffusion step runs on the device ({cells} cells, at or above the \
             {threshold} cell threshold); the capillary wall exchange and Michaelis–Menten \
             uptake stay on the host after each readback"
        )
    } else {
        format!(
            "the reaction run keeps diffusion on the host because {cells} cells is below the \
             {threshold} cell threshold where the device solve wins"
        )
    }
}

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
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        mpm: None,
        surrogate: None,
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

/// Cells at or above which a 3D thermal run puts the transport step on the
/// device.
///
/// Reuses the same 65,536-cell crossover as the other device transport paths:
/// a smaller grid pays the dispatch and per-step synchronisation costs without
/// enough cells to amortise them, so it stays on the host reference advance.
pub(crate) const DEVICE_TRANSPORT3D_MIN_CELLS: usize = DEVICE_DIFFUSION_MIN_CELLS;

/// Overrides the 3D thermal threshold so a measurement or test can force either
/// path on the same grid.
fn device_transport3d_min_cells() -> usize {
    std::env::var("PHYSIS_GPU_TRANSPORT3D_MIN_CELLS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEVICE_TRANSPORT3D_MIN_CELLS)
}

/// Whether a 3D thermal run on `config` should put the transport step on the
/// device.
pub(crate) fn thermal3d_uses_device(config: &Thermal3DConfig) -> bool {
    config.grid.cell_count() >= device_transport3d_min_cells()
}

/// A `note:` line stating which 3D thermal path a run will take and what stays
/// on the host.
pub(crate) fn thermal3d_note(config: &Thermal3DConfig) -> String {
    let cells = config.grid.cell_count();
    let threshold = device_transport3d_min_cells();
    if cells >= threshold {
        format!(
            "the 3D thermal step runs on the device ({cells} cells, at or above the {threshold} \
             cell threshold); the 3D coupled thermal–flow path stays on the CPU because device \
             pressure projection is not implemented in 3D yet"
        )
    } else {
        format!(
            "the 3D thermal run keeps the thermal step on the host because {cells} cells is \
             below the {threshold} cell threshold where the device solve wins"
        )
    }
}

/// Advances the 3D conduction thermal configuration on the GPU by at most
/// `step_cap` steps.
///
/// The thermal step is the same flux-form advection–diffusion update the CPU
/// 3D path runs, in double-single on the device. The host uploads the state and
/// the piecewise capacity/diffusivity, applies the same CFL control, reads the
/// double-single state back every census interval (`run / 8` steps, at least
/// one) and accumulates the energy totals in `f64` with Kahan compensation.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid or a readback fails.
pub fn execute_gpu_3d(
    config: &Thermal3DConfig,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Outcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU 3D solver failed: {error}");
    let nx = config.grid.nx();
    let ny = config.grid.ny();
    let nz = config.grid.nz();
    let grid = GpuGrid3D::new(nx as u32, ny as u32, nz as u32)
        .map_err(|error| format!("GPU 3D grid rejected: {error}"))?;
    let volume = config.grid.volume();

    let mut capacity = vec![0.0; grid.len()];
    let mut diffusivity = vec![0.0; grid.len()];
    let mut temperature = vec![0.0; grid.len()];
    for (i, j, k) in config.grid.iter_cells() {
        let index = grid.index(i as u32, j as u32, k as u32);
        capacity[index] = config.capacity.at(i as isize, j as isize, k as isize);
        diffusivity[index] = config.diffusivity.value(i as isize, j as isize, k as isize);
        temperature[index] = config.temperature.value(i as isize, j as isize, k as isize);
    }

    let model = TransportModel3D::new(
        config.grid.dx(),
        config.grid.dy(),
        config.grid.dz(),
        [0.0, 0.0, 0.0],
        capacity.clone(),
        diffusivity,
        config.cfl.max_courant,
    );
    let mut solver = DsTransportSolver3D::new(device, grid, model)
        .map_err(|error| format!("GPU 3D solver setup failed: {error}"))?;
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

    let energy_initial = energy3d(&temperature, &capacity, grid, volume);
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
        time = (time + advance.dt).min(horizon);
        steps += 1;
        if steps % census == 0 || time >= horizon - tolerance {
            latest = solver.read_f64().map_err(lane)?;
            census_totals.push(energy3d(&latest, &capacity, grid, volume));
            read_step = steps;
        }
    }
    if read_step != steps {
        latest = solver.read_f64().map_err(lane)?;
        census_totals.push(energy3d(&latest, &capacity, grid, volume));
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
    let sphere_mean = gpu_region_mean3d(&latest, grid, &config.sphere);
    let water_mean = gpu_region_mean3d(&latest, grid, &config.sphere.complement());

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
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        mpm: None,
        surrogate: None,
    })
}

/// `sum(capacity * temperature * volume)` over the interior of a haloed 3D
/// field, Kahan-compensated.
fn energy3d(field: &[f64], capacity: &[f64], grid: GpuGrid3D, volume: f64) -> f64 {
    let mut sum = KahanSum::new();
    for z in 0..grid.nz() {
        for y in 0..grid.ny() {
            for x in 0..grid.nx() {
                let index = grid.index(x, y, z);
                sum.add(capacity[index] * field[index] * volume);
            }
        }
    }
    sum.value()
}

/// Mean temperature over the cells of `region` in a haloed 3D field,
/// Kahan-compensated.
fn gpu_region_mean3d(field: &[f64], grid: GpuGrid3D, region: &Region3D) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut sum = KahanSum::new();
    for (i, j, k) in region.cells() {
        sum.add(field[grid.index(i as u32, j as u32, k as u32)]);
    }
    sum.value() / count as f64
}

/// Runs the reaction–diffusion configuration with the diffusion step on the
/// device by at most `step_cap` steps.
///
/// The diffusion step is the flux-form double-single transport kernel with
/// zero velocity and unit capacity, configured as a single explicit Euler step
/// to match the CPU reference. After each readback the host applies the
/// capillary wall exchange and the implicit Michaelis–Menten uptake, then
/// uploads the state for the next step, so the accounting path is the same as
/// the CPU solver's.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid or a readback fails.
pub fn execute_reaction(
    config: &ReactionConfig,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Outcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU reaction solver failed: {error}");
    let nx = config.grid.nx();
    let ny = config.grid.ny();
    let grid = GpuGrid::new(nx as u32, ny as u32)
        .map_err(|error| format!("GPU grid rejected: {error}"))?;

    // Pure diffusion: capacity 1, uniform diffusivity, zero velocity. The CPU
    // reference takes one explicit Euler step; an unreachable substep threshold
    // puts every cell in the coarse bucket so the uniform kernel does the same.
    let capacity = vec![1.0; grid.len()];
    let mut diffusivity = vec![0.0; grid.len()];
    for (i, j) in config.grid.iter_cells() {
        diffusivity[grid.index(i as u32, j as u32)] = config.diffusivity;
    }
    let mut model = TransportModel::new(
        config.grid.dx(),
        config.grid.dy(),
        [0.0, 0.0],
        capacity,
        diffusivity,
        config.cfl.max_courant,
    );
    model.substep_threshold = f64::INFINITY;
    let mut solver = DsTransportSolver::new(device, grid, model)
        .map_err(|error| format!("GPU reaction solver setup failed: {error}"))?;

    let mut haloed = vec![0.0; grid.len()];
    let diffuse = |state: &Scalar2D, _model: &AdvectionDiffusion, dt: f64| {
        for y in 0..ny {
            for x in 0..nx {
                haloed[grid.index(x as u32, y as u32)] = state.value(x as isize, y as isize);
            }
        }
        solver.upload_state(&haloed).map_err(lane)?;
        solver.step(dt).map_err(lane)?;
        let read = solver.read_f64().map_err(lane)?;
        let mut next = state.clone();
        for y in 0..ny {
            for x in 0..nx {
                next.set_value(x, y, read[grid.index(x as u32, y as u32)]);
            }
        }
        let (inflow, outflow) = solver.boundary_totals();
        Ok((next, FluxBalance { inflow, outflow }))
    };

    let backend = format!("gpu ({})", device.info().backend).to_lowercase();
    crate::simulate::run_reaction(config, step_cap, &backend, diffuse)
}

/// Runs the coupled thermal–flow configuration on the GPU by at most
/// `step_cap` steps.
///
/// The energy equation always advances through the double-single coupled
/// kernel. For the momentum step, the prediction and Brinkman penalization are
/// host steps from [`IncompressibleFlow::predict_velocity`]; the pressure
/// projection runs on the device through [`PressureProjection`] when the grid
/// is large enough for it to win (see [`DEVICE_PROJECTION_MIN_CELLS`]), and
/// otherwise stays on the host reference solver. The step length is clamped
/// with [`crate::simulate::clamp_coupled_dt`], exactly as on the CPU path, and
/// the conservation ledger is closed from census readbacks of the
/// double-single state.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid or a readback fails.
pub fn execute_coupled(
    config: &FlowThermalConfig,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Outcome, String> {
    if device_projection_wins(&config.grid) {
        let stepper = DeviceFlow::new(device);
        crate::simulate::execute_coupled(
            config,
            step_cap,
            |flow, capacity, diffusivity, region| {
                CoupledGpu::new(device, config, flow, capacity, diffusivity, region)
            },
            stepper,
        )
    } else {
        crate::simulate::execute_coupled(
            config,
            step_cap,
            |flow, capacity, diffusivity, region| {
                CoupledGpu::new(device, config, flow, capacity, diffusivity, region)
            },
            HostFlow,
        )
    }
}

/// The device momentum step: host prediction, device pressure projection and
/// the velocity update back onto the staggered grid.
struct DeviceFlow<'a> {
    device: &'a Device,
    region: Option<Region>,
    projection: Option<PressureProjection<'a>>,
    warm_start: Option<Vec<f64>>,
}

impl<'a> DeviceFlow<'a> {
    fn new(device: &'a Device) -> Self {
        Self {
            device,
            region: None,
            projection: None,
            warm_start: None,
        }
    }
}

impl CoupledFlow for DeviceFlow<'_> {
    fn advance(
        &mut self,
        flow: &mut IncompressibleFlow,
        cfl: &CflControl,
        dt: f64,
        temperature: &Scalar2D,
        region: &Region,
        pivot: [f64; 2],
    ) -> Result<FlowStep, String> {
        let grid = flow.grid().clone();
        let (nx, ny) = (grid.nx(), grid.ny());
        let density = flow.config().density;
        let tolerance = flow.config().pressure_tolerance;
        let max_iterations = flow.config().pressure_max_iterations.max(25_000);

        let prediction = flow
            .predict_velocity(cfl, dt, Some(temperature), Some(region))
            .map_err(|error| format!("flow step failed: {error}"))?;
        let velocity_before = flow.velocity().clone();
        let momentum_before = flow.momentum();
        let angular_before = flow.angular_momentum();
        let momentum_pred = face_momentum(&prediction.velocity, &grid, density);
        let angular_pred = face_angular_momentum(&prediction.velocity, &grid, pivot, density);

        if self.region.as_ref() != Some(region) {
            let gpu_grid = GpuGrid::new(
                u32::try_from(nx).map_err(|_| "grid too large for the GPU".to_owned())?,
                u32::try_from(ny).map_err(|_| "grid too large for the GPU".to_owned())?,
            )
            .map_err(|error| format!("GPU grid rejected: {error}"))?;
            let mask = body_mask(&grid, region);
            let config = ProjectionConfig::new(grid.dx(), grid.dy())
                .with_bounds(ProjectionBounds::no_slip())
                .with_tolerance(tolerance)
                .with_max_iterations(max_iterations)
                .with_checkpoint(64);
            let projection = PressureProjection::new(self.device, gpu_grid, config, Some(&mask))
                .map_err(|error| format!("GPU pressure projection setup failed: {error}"))?;
            self.projection = Some(projection);
            self.region = Some(region.clone());
            self.warm_start = None;
        }

        let velocity_x = flatten_x(&prediction.velocity, nx, ny);
        let velocity_y = flatten_y(&prediction.velocity, nx, ny);
        let projection = self
            .projection
            .as_mut()
            .expect("the projection is built above");
        let outcome = projection
            .project(
                &velocity_x,
                &velocity_y,
                prediction.dt,
                self.warm_start.as_deref(),
            )
            .map_err(|error| format!("GPU pressure projection failed: {error}"))?;
        if outcome.residual > tolerance && outcome.iterations >= max_iterations {
            return Err(format!(
                "GPU pressure projection failed: {} iterations left residual {:e}",
                outcome.iterations, outcome.residual
            ));
        }

        let mut x_face = Scalar2D::x_face(grid.clone());
        let mut y_face = Scalar2D::y_face(grid.clone());
        for j in 0..ny {
            for i in 0..=nx {
                x_face.set(i, j, [outcome.velocity_x[j * (nx + 1) + i]]);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                y_face.set(i, j, [outcome.velocity_y[j * nx + i]]);
            }
        }
        flow.set_velocity(FaceVector2D {
            x: x_face,
            y: y_face,
        });
        self.warm_start = Some(outcome.pressure);

        let projected = flow.velocity();
        let momentum_after = flow.momentum();
        let angular_after = flow.angular_momentum();
        let divergence = projected.divergence();
        let mut max_divergence: f64 = 0.0;
        for (i, j) in grid.iter_cells() {
            if !region.contains(i, j) {
                max_divergence = max_divergence.max(divergence.value(i as isize, j as isize).abs());
            }
        }
        let courant = {
            let mut model =
                AdvectionDiffusion::uniform(&grid, [0.0, 0.0], flow.config().kinematic_viscosity);
            model.velocity = velocity_before;
            cfl.local_cfl(&model, prediction.dt).max_abs()
        };

        Ok(FlowStep {
            dt: prediction.dt,
            pressure_iterations: outcome.iterations,
            pressure_residual: outcome.residual,
            max_divergence,
            courant,
            max_speed: projected.max_speed(),
            slip_speed: slip_speed(projected, &grid, region),
            impulse: FlowImpulse {
                advective: [
                    momentum_pred[0] - momentum_before[0] - prediction.drag[0],
                    momentum_pred[1] - momentum_before[1] - prediction.drag[1],
                ],
                viscous: [0.0; 2],
                pressure: [
                    momentum_after[0] - momentum_pred[0],
                    momentum_after[1] - momentum_pred[1],
                ],
                body: [0.0; 2],
                buoyancy: [0.0; 2],
                drag: prediction.drag,
            },
            angular_impulse: FlowAngularImpulse {
                advective: angular_pred - angular_before - prediction.penalty_torque,
                viscous: 0.0,
                pressure: angular_after - angular_pred,
                body: 0.0,
                buoyancy: 0.0,
                inflow: 0.0,
                outflow: 0.0,
                enforcement: 0.0,
            },
            penalty_torque: prediction.penalty_torque,
            body_pressure_impulse: [0.0; 2],
            inflow: [0.0; 2],
            outflow: [0.0; 2],
        })
    }
}

/// Row-major `j * nx + i` cell mask of the immersed body.
fn body_mask(grid: &Grid2D, region: &Region) -> Vec<bool> {
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut mask = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            mask[j * nx + i] = region.contains(i, j);
        }
    }
    mask
}

fn flatten_x(velocity: &FaceVector2D, nx: usize, ny: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity((nx + 1) * ny);
    for j in 0..ny {
        for i in 0..=nx {
            values.push(velocity.x_at(i as isize, j as isize));
        }
    }
    values
}

fn flatten_y(velocity: &FaceVector2D, nx: usize, ny: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * (ny + 1));
    for j in 0..=ny {
        for i in 0..nx {
            values.push(velocity.y_at(i as isize, j as isize));
        }
    }
    values
}

/// Face-weighted total momentum `∫ ρ v dV`, matching the host ledger.
fn face_momentum(velocity: &FaceVector2D, grid: &Grid2D, density: f64) -> [f64; 2] {
    let (nx, ny) = (grid.nx(), grid.ny());
    let volume = grid.volume();
    let mut x = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
            x += weight * volume * velocity.x_at(i as isize, j as isize);
        }
    }
    let mut y = 0.0;
    for j in 0..=ny {
        for i in 0..nx {
            let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
            y += weight * volume * velocity.y_at(i as isize, j as isize);
        }
    }
    [density * x, density * y]
}

/// Face-weighted angular momentum about `pivot`, matching the host ledger.
fn face_angular_momentum(
    velocity: &FaceVector2D,
    grid: &Grid2D,
    pivot: [f64; 2],
    density: f64,
) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let volume = grid.volume();
    let [x0, y0] = grid.origin();
    let mut sum = 0.0;
    for j in 0..ny {
        let y = y0 + (j as f64 + 0.5) * grid.dy();
        for i in 0..=nx {
            let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
            sum += weight * volume * (-(y - pivot[1])) * velocity.x_at(i as isize, j as isize);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            sum += weight * volume * (x - pivot[0]) * velocity.y_at(i as isize, j as isize);
        }
    }
    density * sum
}

/// Largest speed on a face touching the immersed body, matching the host
/// Brinkman slip diagnostic.
fn slip_speed(velocity: &FaceVector2D, grid: &Grid2D, region: &Region) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut slip: f64 = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            let west = i > 0 && region.contains(i - 1, j);
            let east = i < nx && region.contains(i, j);
            if west || east {
                slip = slip.max(velocity.x_at(i as isize, j as isize).abs());
            }
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            let south = j > 0 && region.contains(i, j - 1);
            let north = j < ny && region.contains(i, j);
            if south || north {
                slip = slip.max(velocity.y_at(i as isize, j as isize).abs());
            }
        }
    }
    slip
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
