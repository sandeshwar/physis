//! The GPU execution path for `physis run`.
//!
//! Kept beside `simulate` rather than inside it because `physis-ffi` compiles
//! `simulate.rs` by path to reuse the CPU reference report, and the host
//! embedding must not pull the graphics stack into its C ABI.

use std::time::Duration;

use physis_discir::amr::AmrDomain;
use physis_discir::amr3d::AmrDomain3D;
use physis_discir::flow::{
    Brinkman, FlowAngularImpulse, FlowBc, FlowImpulse, FlowStep, IncompressibleFlow, InflowProfile,
};
use physis_discir::flow3d::{
    Brinkman3D, Flow3DBody, FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
    MomentumPrediction3D, RigidBody3D,
};
use physis_discir::{
    AdvectionDiffusion, AdvectionScheme, CflControl, ConservationLedger3D, ConservationReport,
    FaceVector2D, FaceVector3D, Grid2D, Grid3D, HeatCapacity, HeatCapacity3D, KahanSum, Region,
    Region3D, Scalar2D, Scalar3D, TaylorGreen3D, TimeScheme,
};
use physis_gpu::{
    AmrBrick2D, AmrBrick3D, CoupledModel, CoupledModel3D, Device, DsAmrTransport2D,
    DsAmrTransport3D, DsTiledTransportSolver, DsTiledTransportSolver3D, DsTransportSolver,
    DsTransportSolver3D, Grid as GpuGrid, Grid3D as GpuGrid3D, MomentumAdvection3D, MomentumBc,
    MomentumBounds, MomentumBounds3D, MomentumBrinkman, MomentumBrinkman3D, MomentumBuoyancy,
    MomentumBuoyancy3D, MomentumConfig, MomentumConfig3D, MomentumInflowProfile, MomentumPredictor,
    MomentumPredictor3D, PressureProjection, PressureProjection3D, ProjectionBounds,
    ProjectionBounds3D, ProjectionConfig, ProjectionConfig3D, ReactionModel, ReactionSolver,
    SpatialDiffusion3D, StaggeredVelocity3D, TransportModel, TransportModel3D,
};
use physis_reaction::spatial3d::{EdgeDiffuser, EdgeDiffusion, SpatialError3};

use crate::lower::{
    FlowThermal3DConfig, FlowThermalConfig, ReactionConfig, ReactionSpatial3DConfig,
    Thermal3DConfig, ThermalConfig, VelocityProfile3D,
};
use crate::simulate::{
    Amr3dOutcome, AmrOutcome, CoupledFlow, CoupledThermal, FinalField, FlowOutcome3D, FrameSink,
    HostFlow, Outcome, SpatialEngine, Tiled3dGpuOutcome, TiledGpuOutcome, advance_time, amr_setup,
    amr3d_setup, clamp_coupled_dt3d, conservation_3d, mean_temperature3d, moving, plume_profile3d,
    traction_force_3d,
};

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

// The single-substrate device kernel has no stock limiter for other reactants.
fn has_finite_coreactant(config: &ReactionConfig) -> bool {
    config.network.reactions().iter().any(|reaction| {
        reaction.net().iter().any(|&(kind, delta)| {
            delta < 0 && kind != config.substrate && !config.buffered.contains(&kind)
        })
    })
}

/// Whether a reaction run on `config` should put diffusion on the device.
///
/// Both finite-permeability walls and the fixed-concentration (`p → ∞`)
/// Dirichlet wall run on the device.
pub(crate) fn reaction_uses_device(config: &ReactionConfig) -> bool {
    let mobile_species = config
        .species_fields
        .iter()
        .filter(|field| field.diffusivity > 0.0)
        .count();
    config.network.reactions().len() == 1
        && !has_finite_coreactant(config)
        && matches!(
            config.network.reactions()[0].law(),
            physis_reaction::rate::RateLaw::MichaelisMenten(_)
        )
        && mobile_species == 1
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
    let michaelis_menten = config.network.reactions().len() == 1
        && matches!(
            config.network.reactions()[0].law(),
            physis_reaction::rate::RateLaw::MichaelisMenten(_)
        );
    if has_finite_coreactant(config) {
        "finite co-reactant inventories require the CPU reaction solver".to_owned()
    } else if config.network.reactions().len() > 1 || mobile_species > 1 {
        "multiple reactions or diffusing species keep the reaction diffusion step on the CPU \
         backend; the device kernel transports a single diffusing species"
            .to_owned()
    } else if !michaelis_menten {
        "the device reaction kernel only implements Michaelis–Menten uptake; this reaction keeps \
         the step on the CPU backend"
            .to_owned()
    } else if cells >= threshold {
        let wall = if config.permeability.is_finite() {
            "capillary wall exchange"
        } else {
            "fixed-concentration vessel wall"
        };
        format!(
            "the reaction diffusion step, {wall} and Michaelis–Menten uptake \
             run on the device ({cells} cells, at or above the {threshold} cell threshold); \
             the host reads the field back only at census"
        )
    } else {
        format!(
            "the reaction run keeps diffusion on the host because {cells} cells is below the \
             {threshold} cell threshold where the device solve wins"
        )
    }
}

/// Cells at or above which a 3D spatial reaction run puts the continuum
/// diffusion step on the device.
///
/// Reuses the 65,536-cell crossover of the other device transport paths: the
/// host still runs the continuum reactions, the wall exchange and the
/// stochastic SSA per step, so a smaller grid pays the upload, dispatch and
/// readback without enough cells to amortise them.
/// `PHYSIS_GPU_SPATIAL3D_MIN_CELLS` overrides the threshold for a measurement
/// or test.
pub(crate) const DEVICE_SPATIAL3D_MIN_CELLS: usize = DEVICE_DIFFUSION_MIN_CELLS;

/// Overrides the 3D spatial reaction threshold so a measurement or test can
/// force either path on the same grid.
fn device_spatial3d_min_cells() -> usize {
    std::env::var("PHYSIS_GPU_SPATIAL3D_MIN_CELLS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEVICE_SPATIAL3D_MIN_CELLS)
}

/// Whether a 3D spatial reaction run should put its continuum diffusion step
/// on the device.
///
/// Only the exact hybrid engine has a continuum part; tau-leaping keeps every
/// cell stochastic and stays on the host.
pub(crate) fn spatial3d_uses_device(
    config: &ReactionSpatial3DConfig,
    engine: SpatialEngine,
) -> bool {
    engine == SpatialEngine::Exact && config.grid.cells() >= device_spatial3d_min_cells()
}

/// A `note:` line stating which 3D spatial reaction path a run will take and
/// what stays on the host.
pub(crate) fn spatial3d_note(config: &ReactionSpatial3DConfig, engine: SpatialEngine) -> String {
    let cells = config.grid.cells();
    let threshold = device_spatial3d_min_cells();
    if engine == SpatialEngine::Tau {
        "the 3D spatial reaction run uses tau-leaping, which has no GPU path; \
         the spatial SSA stays on the CPU"
            .to_owned()
    } else if cells >= threshold {
        format!(
            "the 3D spatial continuum diffusion step runs on the device ({cells} cells, at or \
             above the {threshold} cell threshold); the reactions, wall exchange and stochastic \
             SSA step stay on the host"
        )
    } else {
        format!(
            "the 3D spatial reaction run keeps the diffusion step on the host because {cells} \
             cells is below the {threshold} cell threshold where the device solve wins"
        )
    }
}

/// Device-backed continuum diffusion for the 3D spatial reaction solver.
///
/// The solver offers each step the packed slot graph, counts and carried edge
/// residuals; this adapter uploads them, runs [`SpatialDiffusion3D`] and
/// returns the updated state. Every other part of the spatial step (continuum
/// reactions, the permeable wall exchange and the stochastic SSA) stays on the
/// host.
pub struct Spatial3DDiffuser<'a> {
    device: &'a Device,
    solver: Option<SpatialDiffusion3D<'a>>,
    slots: usize,
    species: usize,
    spacing: f64,
    neighbours: Vec<u32>,
    flags: Vec<u32>,
    diffusivities: Vec<f64>,
}

impl<'a> Spatial3DDiffuser<'a> {
    /// Creates a diffuser that builds its device buffers on the first step.
    pub fn new(device: &'a Device) -> Self {
        Self {
            device,
            solver: None,
            slots: 0,
            species: 0,
            spacing: 0.0,
            neighbours: Vec::new(),
            flags: Vec::new(),
            diffusivities: Vec::new(),
        }
    }
}

fn spatial3d_flags(view: &EdgeDiffusion<'_>) -> Vec<u32> {
    (0..view.slots)
        .map(|slot| {
            let mut flag = 0_u32;
            if view.stochastic[slot] {
                flag |= 1;
            }
            if view.pinned[slot] {
                flag |= 2;
            }
            flag
        })
        .collect()
}

impl EdgeDiffuser for Spatial3DDiffuser<'_> {
    fn diffuse(&mut self, view: &mut EdgeDiffusion<'_>) -> Result<(), SpatialError3> {
        let flags = spatial3d_flags(view);
        let graph_changed = self.solver.is_none()
            || self.slots != view.slots
            || self.species != view.species
            || self.spacing.to_bits() != view.spacing.to_bits()
            || self.neighbours.as_slice() != view.neighbours
            || self.flags != flags
            || self.diffusivities.as_slice() != view.diffusivities;
        if graph_changed {
            let solver = SpatialDiffusion3D::new(
                self.device,
                view.slots,
                view.species,
                view.spacing,
                view.neighbours,
                &flags,
                view.diffusivities,
            )
            .map_err(|error| SpatialError3::DiffusionBackend(error.to_string()))?;
            self.slots = view.slots;
            self.species = view.species;
            self.spacing = view.spacing;
            self.neighbours = view.neighbours.to_vec();
            self.flags = flags;
            self.diffusivities = view.diffusivities.to_vec();
            self.solver = Some(solver);
        }
        let solver = self
            .solver
            .as_mut()
            .expect("the diffusion solver is built above");
        solver
            .upload_state(view.counts, view.residuals)
            .map_err(|error| SpatialError3::DiffusionBackend(error.to_string()))?;
        solver
            .step(view.dt)
            .map_err(|error| SpatialError3::DiffusionBackend(error.to_string()))?;
        let (counts, residuals) = solver
            .read_state()
            .map_err(|error| SpatialError3::DiffusionBackend(error.to_string()))?;
        let species = view.species;
        for slot in 0..view.slots {
            let range = slot * species..(slot + 1) * species;
            if counts[range.clone()] != view.counts[range.clone()] {
                view.touched.push(slot);
            }
            view.counts[range.clone()].copy_from_slice(&counts[range]);
        }
        view.residuals.copy_from_slice(&residuals);
        Ok(())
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
    sink: &mut dyn FrameSink,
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
    let tolerance = 1e-12 * horizon;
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
        time = advance_time(time, advance.coarse_dt, horizon)?;
        steps += 1;
        if steps % census == 0 || time >= horizon - tolerance {
            latest = solver.read_f64().map_err(lane)?;
            census_totals.push(energy(&latest, &capacity, grid, volume));
            read_step = steps;
        }
        if sink.due(steps) {
            let values = solver.read_f64().map_err(lane)?;
            sink.record(
                steps,
                time,
                &FinalField::TwoD {
                    name: "temperature".to_owned(),
                    field: scalar2d_from_gpu(
                        &config.temperature,
                        config.grid.clone(),
                        &grid,
                        &values,
                    ),
                },
            )?;
        }
    }
    if read_step != steps {
        latest = solver.read_f64().map_err(lane)?;
        census_totals.push(energy(&latest, &capacity, grid, volume));
    }

    let final_field = scalar2d_from_gpu(&config.temperature, config.grid.clone(), &grid, &latest);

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
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::TwoD {
            name: "temperature".to_owned(),
            field: final_field,
        }),
    })
}

/// Advances the 2D tiled thermal configuration on the GPU by at most
/// `step_cap` local steps.
///
/// [`DsTiledTransportSolver`] packs the `BX x BY` brick decomposition into one
/// field with a halo gather and runs the same two-level advection–diffusion
/// kernel as the dense device path. Every brick advances together at the same
/// local step, so brick-level sleeping and skipped brick-steps are not part of
/// this path. The host uploads the state and reads the field back once at the
/// end, computing the temperature integral, capacity-weighted energy and
/// region means in `f64`.
///
/// # Errors
///
/// Returns a message when the adapter rejects the decomposition or a solver
/// step or readback fails.
pub fn execute_tiled(
    config: &ThermalConfig,
    bricks: [usize; 2],
    step_cap: Option<u32>,
    device: &Device,
) -> Result<TiledGpuOutcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU tiled solver failed: {error}");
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

    let brick_counts = [bricks[0] as u32, bricks[1] as u32];
    let mut solver = DsTiledTransportSolver::new(device, grid, brick_counts, model)
        .map_err(|error| format!("GPU tiled solver setup failed: {error}"))?;
    solver.upload_state(&temperature).map_err(lane)?;

    let scalar_start = scalar_integral(&temperature, grid, volume);
    let energy_start = energy(&temperature, &capacity, grid, volume);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0u32;
    let mut dt = 0.0;
    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps >= cap) {
            break;
        }
        let remaining = horizon - time;
        let advance = solver.step(remaining).map_err(lane)?;
        dt = advance.fine_dt;
        time = advance_time(time, advance.coarse_dt, horizon)?;
        steps += 1;
    }
    let latest = solver.read_f64().map_err(lane)?;

    let scalar_end = scalar_integral(&latest, grid, volume);
    let energy_end = energy(&latest, &capacity, grid, volume);
    let (energy_in, energy_out) = solver.boundary_totals();
    let sphere_mean = gpu_region_mean(&latest, grid, &config.sphere);
    let water_mean = gpu_region_mean(&latest, grid, &config.sphere.complement());

    Ok(TiledGpuOutcome {
        backend: format!("gpu ({})", device.info().backend).to_lowercase(),
        grid: [nx, ny],
        bricks_xy: [solver.bricks()[0] as usize, solver.bricks()[1] as usize],
        brick_extents: [
            solver.brick_extents()[0] as usize,
            solver.brick_extents()[1] as usize,
        ],
        steps,
        simulated_seconds: time,
        dt,
        scalar_start,
        scalar_end,
        energy_start,
        energy_end,
        energy_in,
        energy_out,
        fine_cells: solver.fine_cells(),
        coarse_cells: solver.coarse_cells(),
        dispatches_per_step: solver.dispatches_per_step(),
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
    })
}

/// Advances the 3D conduction thermal configuration on the GPU by at most
/// `step_cap` steps through the tiled brick decomposition.
///
/// [`DsTiledTransportSolver3D`] packs the `BX x BY x BZ` brick decomposition
/// into one field with a device-side halo gather and runs the same 3D
/// transport kernel as the dense device path. Every brick advances together at
/// the same local step, so brick-level sleeping and skipped brick-steps stay
/// on the CPU tiled path. The host uploads the state and reads the field back
/// once at the end, computing the temperature integral, capacity-weighted
/// energy and region means in `f64`.
///
/// # Errors
///
/// Returns a message when the adapter rejects the decomposition or a solver
/// step or readback fails.
pub fn execute_tiled3d(
    config: &Thermal3DConfig,
    bricks: [usize; 3],
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Tiled3dGpuOutcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU tiled 3D solver failed: {error}");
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
    let brick_counts = [bricks[0] as u32, bricks[1] as u32, bricks[2] as u32];
    let mut solver = DsTiledTransportSolver3D::new(device, grid, brick_counts, model)
        .map_err(|error| format!("GPU tiled 3D solver setup failed: {error}"))?;
    solver.upload_state(&temperature).map_err(lane)?;

    let scalar_start = scalar_integral3d(&temperature, grid, volume);
    let energy_start = energy3d(&temperature, &capacity, grid, volume);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0u32;
    let mut dt = 0.0_f64;
    let mut max_courant = 0.0_f64;
    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps >= cap) {
            break;
        }
        let remaining = horizon - time;
        let advance = solver.step(remaining).map_err(lane)?;
        dt = advance.dt;
        max_courant = max_courant.max(advance.max_courant);
        time = advance_time(time, advance.dt, horizon)?;
        steps += 1;
    }
    let latest = solver.read_f64().map_err(lane)?;

    let scalar_end = scalar_integral3d(&latest, grid, volume);
    let energy_end = energy3d(&latest, &capacity, grid, volume);
    let (energy_in, energy_out) = solver.boundary_totals();
    let sphere_mean = gpu_region_mean3d(&latest, grid, &config.sphere);
    let water_mean = gpu_region_mean3d(&latest, grid, &config.sphere.complement());

    Ok(Tiled3dGpuOutcome {
        backend: format!("gpu ({})", device.info().backend).to_lowercase(),
        grid: [nx, ny, nz],
        bricks_xyz: [
            solver.bricks()[0] as usize,
            solver.bricks()[1] as usize,
            solver.bricks()[2] as usize,
        ],
        brick_extents: [
            solver.brick_extents()[0] as usize,
            solver.brick_extents()[1] as usize,
            solver.brick_extents()[2] as usize,
        ],
        steps,
        simulated_seconds: time,
        dt,
        max_courant,
        scalar_start,
        scalar_end,
        energy_start,
        energy_end,
        energy_in,
        energy_out,
        dispatches_per_step: solver.dispatches_per_step(),
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
    })
}

/// Advances the 2D adaptive conduction configuration on the device by at most
/// `step_cap` coarse intervals, matching `simulate::execute_amr`.
///
/// The host keeps the quadtree and every split/merge decision (`adapt`), and
/// hands each interval's brick layout to [`DsAmrTransport2D`]. The device runs
/// the same advection and diffusion sweep (including `dt / 2^level`
/// subcycling) as the CPU patch, then the host reads the brick values and the
/// coarse–fine register back before the next adaptation.
///
/// # Errors
///
/// Returns a message when the setup rejects the run, or a device setup, step
/// or readback fails.
pub fn execute_amr(
    config: &ThermalConfig,
    max_level: u8,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<AmrOutcome, String> {
    let setup = amr_setup(config, max_level, step_cap)?;
    let temperature = &config.temperature;
    let initial = |x: f64, y: f64| {
        let i = x.floor() as isize;
        let j = y.floor() as isize;
        temperature.value(i, j)
    };
    let mut domain = AmrDomain::adaptive(setup.amr_config, initial)
        .map_err(|error| format!("adaptive solver rejected the run: {error}"))?
        .with_thermal_fields(&config.diffusivity, config.capacity.field())?;
    let materials: Vec<_> = config
        .grid
        .iter_cells()
        .map(|(i, j)| {
            let capacity = config.capacity.at(i as isize, j as isize);
            let alpha = config.diffusivity.value(i as isize, j as isize);
            [
                capacity,
                alpha / config.grid.dx() / config.grid.dx() * capacity,
            ]
        })
        .collect();
    let report = domain.run_with(setup.intervals, |patch, dt, velocity| {
        let keys: Vec<_> = patch.keys().into_iter().collect();
        let mut payload: Vec<(u8, [u32; 2], Vec<f64>)> = Vec::with_capacity(keys.len());
        for key in &keys {
            if let Some(brick) = patch.brick(*key) {
                payload.push((brick.level(), brick.tile(), brick.values().to_vec()));
            }
        }
        let views: Vec<AmrBrick2D<'_>> = payload
            .iter()
            .map(|(level, tile, values)| AmrBrick2D {
                level: *level,
                tile: *tile,
                values: values.as_slice(),
            })
            .collect();
        let registers = patch.register_entries();
        let mut stepper = DsAmrTransport2D::new_with_materials(
            device,
            patch.max_level(),
            &views,
            &registers,
            &materials,
        )
        .map_err(|error| format!("GPU adaptive solver setup failed: {error}"))?;
        stepper
            .advance_with_diffusion(velocity, dt, setup.diffusivity)
            .map_err(|error| format!("GPU adaptive step failed: {error}"))?;
        let updated = stepper
            .read_bricks()
            .map_err(|error| format!("GPU adaptive readback failed: {error}"))?;
        for (key, values) in keys.iter().zip(updated) {
            if let Some(brick) = patch.brick_mut(*key) {
                brick.values_mut().copy_from_slice(&values);
            }
        }
        patch.replace_registers(&stepper.take_registers());
        patch.add_register_traffic(stepper.register_traffic());
        Ok(())
    })?;
    Ok(AmrOutcome {
        report,
        simulated_seconds: setup.intervals as f64 * setup.coarse_dt,
        elapsed: Duration::ZERO,
        bricks_xy: [setup.bricks[0] as usize, setup.bricks[1] as usize],
        max_level,
        coarse_dt: setup.coarse_dt,
        diffusivity: setup.diffusivity,
        capacity: setup.capacity,
        backend: format!(
            "gpu ({}) (amr)",
            device.info().backend.to_string().to_lowercase()
        ),
    })
}

/// Advances the 3D adaptive conduction configuration on the device by at most
/// `step_cap` coarse intervals, matching `simulate::execute_amr3d`.
///
/// The host keeps the octree and every split/merge decision (`adapt`), and
/// hands each interval's brick layout to [`DsAmrTransport3D`]. The device runs
/// the same advection and diffusion sweep (including `dt / 2^level`
/// subcycling) as the CPU patch, then the host reads the brick values and the
/// coarse–fine register back before the next adaptation.
///
/// # Errors
///
/// Returns a message when the setup rejects the run, or a device setup, step
/// or readback fails.
pub fn execute_amr3d(
    config: &Thermal3DConfig,
    max_level: u8,
    step_cap: Option<u32>,
    device: &Device,
) -> Result<Amr3dOutcome, String> {
    let setup = amr3d_setup(config, max_level, step_cap)?;
    let temperature = &config.temperature;
    let initial = |x: f64, y: f64, z: f64| {
        let i = x.floor() as isize;
        let j = y.floor() as isize;
        let k = z.floor() as isize;
        temperature.value(i, j, k)
    };
    let mut domain = AmrDomain3D::adaptive(setup.amr_config, initial)
        .map_err(|error| format!("adaptive solver rejected the run: {error}"))?
        .with_thermal_fields(&config.diffusivity, config.capacity.field())?;
    let materials: Vec<_> = config
        .grid
        .iter_cells()
        .map(|(i, j, k)| {
            let capacity = config.capacity.at(i as isize, j as isize, k as isize);
            let alpha = config.diffusivity.value(i as isize, j as isize, k as isize);
            [
                capacity,
                alpha / config.grid.dx() / config.grid.dx() * capacity,
            ]
        })
        .collect();
    let report = domain.run_with(setup.intervals, |patch, dt, velocity| {
        let keys: Vec<_> = patch.keys().into_iter().collect();
        let mut payload: Vec<(u8, [u32; 3], Vec<f64>)> = Vec::with_capacity(keys.len());
        for key in &keys {
            if let Some(brick) = patch.brick(*key) {
                payload.push((brick.level(), brick.tile(), brick.values().to_vec()));
            }
        }
        let views: Vec<AmrBrick3D<'_>> = payload
            .iter()
            .map(|(level, tile, values)| AmrBrick3D {
                level: *level,
                tile: *tile,
                values: values.as_slice(),
            })
            .collect();
        let registers = patch.register_entries();
        let mut stepper = DsAmrTransport3D::new_with_materials(
            device,
            patch.max_level(),
            &views,
            &registers,
            &materials,
        )
        .map_err(|error| format!("GPU adaptive solver setup failed: {error}"))?;
        stepper
            .advance_with_diffusion(velocity, dt, setup.diffusivity)
            .map_err(|error| format!("GPU adaptive step failed: {error}"))?;
        let updated = stepper
            .read_bricks()
            .map_err(|error| format!("GPU adaptive readback failed: {error}"))?;
        for (key, values) in keys.iter().zip(updated) {
            if let Some(brick) = patch.brick_mut(*key) {
                brick.values_mut().copy_from_slice(&values);
            }
        }
        patch.replace_registers(&stepper.take_registers());
        patch.add_register_traffic(stepper.register_traffic());
        Ok(())
    })?;
    Ok(Amr3dOutcome {
        report,
        simulated_seconds: setup.intervals as f64 * setup.coarse_dt,
        elapsed: Duration::ZERO,
        bricks_xyz: [
            setup.bricks[0] as usize,
            setup.bricks[1] as usize,
            setup.bricks[2] as usize,
        ],
        max_level,
        coarse_dt: setup.coarse_dt,
        diffusivity: setup.diffusivity,
        capacity: setup.capacity,
        backend: format!(
            "gpu ({}) (amr)",
            device.info().backend.to_string().to_lowercase()
        ),
    })
}

/// Rebuilds a host 2D scalar field from a device readback.
fn scalar2d_from_gpu(
    template: &Scalar2D,
    lattice: Grid2D,
    grid: &GpuGrid,
    values: &[f64],
) -> Scalar2D {
    let mut field = template.clone();
    for (i, j) in lattice.iter_cells() {
        field.set_value(i, j, values[grid.index(i as u32, j as u32)]);
    }
    field
}

/// Rebuilds a host 3D scalar field from a device readback.
fn scalar3d_from_gpu(
    template: &Scalar3D,
    lattice: Grid3D,
    grid: &GpuGrid3D,
    values: &[f64],
) -> Scalar3D {
    let mut field = template.clone();
    for (i, j, k) in lattice.iter_cells() {
        field.set_value(i, j, k, values[grid.index(i as u32, j as u32, k as u32)]);
    }
    field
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

/// `sum(temperature * volume)` over the interior, Kahan-compensated.
fn scalar_integral(field: &[f64], grid: GpuGrid, volume: f64) -> f64 {
    let mut sum = KahanSum::new();
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            sum.add(field[grid.index(x, y)] * volume);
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
             cell threshold)"
        )
    } else {
        format!(
            "the 3D thermal run keeps the thermal step on the host because {cells} cells is \
             below the {threshold} cell threshold where the device solve wins"
        )
    }
}

/// Cells at or above which a coupled 3D run puts the pressure projection on the
/// device.
///
/// Measured crossover on this machine: with 30 steps on the settling fixture,
/// the 28³ grid was 1.13× slower on the device, 30³ was 1.05× faster and 32³
/// (32,768 cells) was 1.24× faster; at 40³ the device is about 1.6× faster.
/// The 32³ threshold keeps a small margin over the measured crossover. The 2D
/// threshold (65,536 cells) is higher because a 3D grid has three times as
/// many faces for the same cell count. `PHYSIS_GPU_PROJECTION3D_MIN_CELLS`
/// overrides the threshold for a measurement or test.
pub(crate) const DEVICE_PROJECTION3D_MIN_CELLS: usize = 32 * 32 * 32;

/// Overrides the 3D coupled projection threshold so a measurement or test can
/// force either path on the same grid.
fn projection3d_min_cells() -> usize {
    std::env::var("PHYSIS_GPU_PROJECTION3D_MIN_CELLS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEVICE_PROJECTION3D_MIN_CELLS)
}

/// Whether a coupled 3D run on `config` should put the pressure projection and
/// the thermal step on the device.
pub(crate) fn coupled3d_uses_device(config: &FlowThermal3DConfig) -> bool {
    config.grid.cell_count() >= projection3d_min_cells()
}

/// A `note:` line stating which pressure-projection and thermal paths a
/// coupled 3D run will take and why.
pub(crate) fn coupled3d_note(config: &FlowThermal3DConfig) -> String {
    let cells = config.grid.cell_count();
    let threshold = projection3d_min_cells();
    if cells >= threshold {
        format!(
            "the 3D coupled pressure projection runs on the device ({cells} cells, at or above \
             the {threshold} cell threshold); the 3D momentum prediction and Brinkman penalization \
             run on the device; the 3D thermal advection-diffusion step runs on the device with \
             the projected staggered velocity"
        )
    } else {
        format!(
            "the 3D coupled run keeps the pressure projection and thermal step on the host \
             because {cells} cells is below the {threshold} cell threshold where the device \
             solve wins"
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
    sink: &mut dyn FrameSink,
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
    let tolerance = 1e-12 * horizon;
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
        time = advance_time(time, advance.dt, horizon)?;
        steps += 1;
        if steps % census == 0 || time >= horizon - tolerance {
            latest = solver.read_f64().map_err(lane)?;
            census_totals.push(energy3d(&latest, &capacity, grid, volume));
            read_step = steps;
        }
        if sink.due(steps) {
            let values = solver.read_f64().map_err(lane)?;
            sink.record(
                steps,
                time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: scalar3d_from_gpu(
                        &config.temperature,
                        config.grid.clone(),
                        &grid,
                        &values,
                    ),
                },
            )?;
        }
    }
    if read_step != steps {
        latest = solver.read_f64().map_err(lane)?;
        census_totals.push(energy3d(&latest, &capacity, grid, volume));
    }

    let final_field = scalar3d_from_gpu(&config.temperature, config.grid.clone(), &grid, &latest);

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
        equations: None,
        population: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: final_field,
        }),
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

/// `sum(temperature * volume)` over the interior, Kahan-compensated, in 3D.
fn scalar_integral3d(field: &[f64], grid: GpuGrid3D, volume: f64) -> f64 {
    let mut sum = KahanSum::new();
    for z in 0..grid.nz() {
        for y in 0..grid.ny() {
            for x in 0..grid.nx() {
                let index = grid.index(x, y, z);
                sum.add(field[index] * volume);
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

/// The GPU 3D coupled momentum projection.
///
/// The device momentum predictor supplies the penalized face velocities.
/// The host stages these for [`PressureProjection3D`] without running a
/// host pressure solve. The body mask is rebuilt when the body moves.
struct DeviceProjection3D<'a> {
    device: &'a Device,
    cpu_grid: Grid3D,
    gpu_grid: GpuGrid3D,
    projection: Option<PressureProjection3D<'a>>,
    region: Option<Region3D>,
    warm_start: Option<Vec<f64>>,
    tolerance: f64,
    max_iterations: usize,
}

struct ProjectionMetrics3D {
    iterations: usize,
    residual: f64,
    max_divergence: f64,
    velocity: StaggeredVelocity3D,
    pressure: Vec<f64>,
    rebuilt: bool,
}

impl<'a> DeviceProjection3D<'a> {
    fn new(
        device: &'a Device,
        cpu_grid: Grid3D,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Self, String> {
        let nx =
            u32::try_from(cpu_grid.nx()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let ny =
            u32::try_from(cpu_grid.ny()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let nz =
            u32::try_from(cpu_grid.nz()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let gpu_grid =
            GpuGrid3D::new(nx, ny, nz).map_err(|error| format!("GPU 3D grid rejected: {error}"))?;
        Ok(Self {
            device,
            cpu_grid,
            gpu_grid,
            projection: None,
            region: None,
            warm_start: None,
            tolerance,
            max_iterations,
        })
    }

    fn project(
        &mut self,
        flow: &mut IncompressibleFlow3D,
        dt: f64,
        region: &Region3D,
    ) -> Result<ProjectionMetrics3D, String> {
        let (nx, ny, nz) = (self.cpu_grid.nx(), self.cpu_grid.ny(), self.cpu_grid.nz());
        let rebuilt = self.projection.is_none() || self.region.as_ref() != Some(region);
        if rebuilt {
            let mask = body_mask_3d(&self.cpu_grid, region);
            let config =
                ProjectionConfig3D::new(self.cpu_grid.dx(), self.cpu_grid.dy(), self.cpu_grid.dz())
                    .with_bounds(ProjectionBounds3D::no_slip())
                    .with_tolerance(self.tolerance)
                    .with_max_iterations(self.max_iterations)
                    .with_checkpoint(64);
            let projection =
                PressureProjection3D::new(self.device, self.gpu_grid, config, Some(&mask))
                    .map_err(|error| format!("GPU 3D pressure projection setup failed: {error}"))?;
            self.projection = Some(projection);
            self.region = Some(region.clone());
            self.warm_start = None;
        }

        let predicted = flow.velocity();
        let velocity_x = flatten_x3d(predicted, nx, ny, nz);
        let velocity_y = flatten_y3d(predicted, nx, ny, nz);
        let velocity_z = flatten_z3d(predicted, nx, ny, nz);
        let projection = self
            .projection
            .as_mut()
            .expect("the projection is built above");
        let outcome = projection
            .project(
                &velocity_x,
                &velocity_y,
                &velocity_z,
                dt,
                self.warm_start.as_deref(),
            )
            .map_err(|error| format!("GPU 3D pressure projection failed: {error}"))?;
        if !outcome.residual.is_finite() || outcome.residual > self.tolerance {
            return Err(format!(
                "GPU 3D pressure projection failed: {} iterations left residual {:e}",
                outcome.iterations, outcome.residual
            ));
        }

        let mut x_face = Scalar3D::x_face(self.cpu_grid.clone());
        let mut y_face = Scalar3D::y_face(self.cpu_grid.clone());
        let mut z_face = Scalar3D::z_face(self.cpu_grid.clone());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    x_face.set(i, j, k, [outcome.velocity_x[i + (nx + 1) * (j + ny * k)]]);
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    y_face.set(i, j, k, [outcome.velocity_y[i + nx * (j + (ny + 1) * k)]]);
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    z_face.set(i, j, k, [outcome.velocity_z[i + nx * (j + ny * k)]]);
                }
            }
        }
        let projected = FaceVector3D {
            x: x_face,
            y: y_face,
            z: z_face,
        };
        flow.set_velocity(projected.clone());
        let pressure = outcome.pressure.clone();
        self.warm_start = Some(outcome.pressure);
        let velocity = projection.velocity();
        let max_divergence = max_divergence_3d(&projected, &self.cpu_grid, region);
        Ok(ProjectionMetrics3D {
            iterations: outcome.iterations,
            residual: outcome.residual,
            max_divergence,
            velocity,
            pressure,
            rebuilt,
        })
    }
}

/// Row-major `i + nx * (j + ny * k)` cell mask of the immersed 3D body.
fn body_mask_3d(grid: &Grid3D, region: &Region3D) -> Vec<bool> {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut mask = vec![false; nx * ny * nz];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                mask[i + nx * (j + ny * k)] = region.contains(i, j, k);
            }
        }
    }
    mask
}

fn flatten_x3d(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity((nx + 1) * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                values.push(velocity.x_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn flatten_y3d(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * (ny + 1) * nz);
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                values.push(velocity.y_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn flatten_z3d(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * ny * (nz + 1));
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                values.push(velocity.z_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

/// Largest `|div v|` over the fluid cells immediately after the projection.
fn max_divergence_3d(velocity: &FaceVector3D, grid: &Grid3D, region: &Region3D) -> f64 {
    let divergence = velocity.divergence();
    let mut max: f64 = 0.0;
    for (i, j, k) in grid.iter_cells() {
        if !region.contains(i, j, k) {
            max = max.max(divergence.value(i as isize, j as isize, k as isize).abs());
        }
    }
    max
}

/// Largest speed relative to the body on a face touching it, matching the CPU
/// Brinkman slip diagnostic. Zero without a Brinkman body.
fn slip_speed_3d(
    velocity: &FaceVector3D,
    grid: &Grid3D,
    region: &Region3D,
    brinkman: Option<&Brinkman3D>,
) -> f64 {
    let Some(brinkman) = brinkman else {
        return 0.0;
    };
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let [x0, y0, z0] = grid.origin();
    let solid = |axis: usize, i: f64, j: f64, k: f64| {
        brinkman.solid_velocity_at([x0 + i * grid.dx(), y0 + j * grid.dy(), z0 + k * grid.dz()])
            [axis]
    };
    let mut slip: f64 = 0.0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                let west = i > 0 && region.contains(i - 1, j, k);
                let east = i < nx && region.contains(i, j, k);
                if west || east {
                    let fluid = velocity.x_at(i as isize, j as isize, k as isize);
                    let solid = solid(0, i as f64, j as f64 + 0.5, k as f64 + 0.5);
                    slip = slip.max((fluid - solid).abs());
                }
            }
        }
    }
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                let south = j > 0 && region.contains(i, j - 1, k);
                let north = j < ny && region.contains(i, j, k);
                if south || north {
                    let fluid = velocity.y_at(i as isize, j as isize, k as isize);
                    let solid = solid(1, i as f64 + 0.5, j as f64, k as f64 + 0.5);
                    slip = slip.max((fluid - solid).abs());
                }
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                let back = k > 0 && region.contains(i, j, k - 1);
                let front = k < nz && region.contains(i, j, k);
                if back || front {
                    let fluid = velocity.z_at(i as isize, j as isize, k as isize);
                    let solid = solid(2, i as f64 + 0.5, j as f64 + 0.5, k as f64);
                    slip = slip.max((fluid - solid).abs());
                }
            }
        }
    }
    slip
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3_3d(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3_3d(v: [f64; 3], factor: f64) -> [f64; 3] {
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

fn magnitude3_3d(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

/// The coupled 3D thermal advection–diffusion step on the device.
///
/// The solver is bound to the projection's device-resident staggered velocity
/// ([`DsTransportSolver3D::new_coupled_with_velocity`]), so the thermal step
/// advects with the projected faces without a host velocity copy. It rebuilds
/// whenever the device projection is rebuilt (the body mask moved and the
/// shared velocity buffers were reallocated) and whenever the material fields
/// are re-rasterised.
struct GpuThermal3D<'a> {
    device: &'a Device,
    grid: Grid3D,
    gpu_grid: GpuGrid3D,
    max_courant: f64,
    solver: Option<DsTransportSolver3D<'a>>,
}

impl<'a> GpuThermal3D<'a> {
    fn new(device: &'a Device, grid: Grid3D, max_courant: f64) -> Result<Self, String> {
        let nx = u32::try_from(grid.nx()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let ny = u32::try_from(grid.ny()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let nz = u32::try_from(grid.nz()).map_err(|_| "grid too large for the GPU".to_owned())?;
        let gpu_grid =
            GpuGrid3D::new(nx, ny, nz).map_err(|error| format!("GPU 3D grid rejected: {error}"))?;
        Ok(Self {
            device,
            grid,
            gpu_grid,
            max_courant,
            solver: None,
        })
    }

    /// Rebuilds the coupled solver for new material fields and a new shared
    /// velocity handle.
    fn rebuild(
        &mut self,
        capacity: &HeatCapacity3D,
        diffusivity: &Scalar3D,
        velocity: StaggeredVelocity3D,
    ) -> Result<(), String> {
        let mut haloed_capacity = vec![0.0; self.gpu_grid.len()];
        let mut haloed_diffusivity = vec![0.0; self.gpu_grid.len()];
        for (i, j, k) in self.grid.iter_cells() {
            let index = self.gpu_grid.index(i as u32, j as u32, k as u32);
            haloed_capacity[index] = capacity.at(i as isize, j as isize, k as isize);
            haloed_diffusivity[index] = diffusivity.value(i as isize, j as isize, k as isize);
        }
        let (nx, ny, nz) = (
            self.gpu_grid.nx() as usize,
            self.gpu_grid.ny() as usize,
            self.gpu_grid.nz() as usize,
        );
        // The shared velocity buffers carry the projected faces; these arrays
        // only seed the solver's CFL rate.
        let model = CoupledModel3D::new(
            self.grid.dx(),
            self.grid.dy(),
            self.grid.dz(),
            vec![0.0; (nx + 1) * ny * nz],
            vec![0.0; nx * (ny + 1) * nz],
            vec![0.0; nx * ny * (nz + 1)],
            haloed_capacity,
            haloed_diffusivity,
            self.max_courant,
        );
        let solver = DsTransportSolver3D::new_coupled_with_velocity(
            self.device,
            self.gpu_grid,
            model,
            velocity,
        )
        .map_err(|error| format!("GPU 3D coupled thermal solver setup failed: {error}"))?;
        self.solver = Some(solver);
        Ok(())
    }

    /// One coupled advection–diffusion Heun step against the projected
    /// staggered velocity, returning the new state and the boundary amounts
    /// it moved.
    fn step(&mut self, state: &Scalar3D, dt: f64) -> Result<(Scalar3D, f64, f64), String> {
        let mut haloed = vec![0.0; self.gpu_grid.len()];
        for (i, j, k) in self.grid.iter_cells() {
            haloed[self.gpu_grid.index(i as u32, j as u32, k as u32)] =
                state.value(i as isize, j as isize, k as isize);
        }
        let solver = self
            .solver
            .as_mut()
            .ok_or_else(|| "the GPU 3D coupled thermal solver was not built".to_owned())?;
        solver
            .upload_state(&haloed)
            .map_err(|error| format!("GPU 3D thermal upload failed: {error}"))?;
        solver
            .step(dt)
            .map_err(|error| format!("GPU 3D thermal step failed: {error}"))?;
        let read = solver
            .read_f64()
            .map_err(|error| format!("GPU 3D thermal readback failed: {error}"))?;
        let (energy_in, energy_out) = solver.boundary_totals();
        let mut next = state.clone();
        for (i, j, k) in self.grid.iter_cells() {
            next.set_value(
                i,
                j,
                k,
                read[self.gpu_grid.index(i as u32, j as u32, k as u32)],
            );
        }
        Ok((next, energy_in, energy_out))
    }
}

/// The 3D GPU momentum configuration. Device projection is selected by the
/// explicit staging calls in both the held and moving body paths.
fn flow_config_3d_gpu(config: &FlowThermal3DConfig) -> FlowConfig3D {
    let mut flow_config = FlowConfig3D::new(config.kinematic_viscosity)
        .with_density(config.density)
        .with_brinkman(config.brinkman)
        .with_bounds(FlowBounds3D::no_slip())
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind)
        .with_pressure_tolerance(1.0e-11);
    if let Some(buoyancy) = config.buoyancy {
        flow_config = flow_config.with_buoyancy(buoyancy);
    }
    flow_config
}

/// The 3D GPU momentum configuration: maps the host flow settings onto the
/// device predictor.
fn momentum_config_3d(grid: &Grid3D, flow: &IncompressibleFlow3D) -> MomentumConfig3D {
    let config = flow.config();
    let bounds = config.bounds;
    let map_bc = |bc: FlowBc3D| match bc {
        FlowBc3D::NoSlip => MomentumBc::NoSlip,
        FlowBc3D::Periodic => MomentumBc::Periodic,
        FlowBc3D::Inflow => MomentumBc::Inflow,
        FlowBc3D::Outflow => MomentumBc::Outflow,
    };
    let advection = match config.advection {
        AdvectionScheme::Upwind => MomentumAdvection3D::Upwind,
        AdvectionScheme::SecondOrderUpwind => MomentumAdvection3D::SecondOrderUpwind,
        AdvectionScheme::LimitedSecondOrderUpwind => MomentumAdvection3D::LimitedSecondOrderUpwind,
    };
    let mut momentum = MomentumConfig3D::new(grid.dx(), grid.dy(), grid.dz())
        .with_origin(grid.origin())
        .with_viscosity(config.kinematic_viscosity)
        .with_density(config.density)
        .with_body_force(config.body_force)
        .with_bounds(MomentumBounds3D {
            left: map_bc(bounds.left),
            right: map_bc(bounds.right),
            bottom: map_bc(bounds.bottom),
            top: map_bc(bounds.top),
            back: map_bc(bounds.back),
            front: map_bc(bounds.front),
        })
        .with_lid_velocity(config.lid_velocity)
        .with_inflow(config.inflow_velocity)
        .with_advection(advection);
    if let Some(buoyancy) = config.buoyancy {
        momentum = momentum.with_buoyancy(MomentumBuoyancy3D {
            gravity: buoyancy.gravity,
            beta: buoyancy.beta,
            t_ref: buoyancy.t_ref,
        });
    }
    if let Some(brinkman) = config.brinkman {
        momentum = momentum.with_brinkman(MomentumBrinkman3D {
            penalty_time: brinkman.penalty_time,
            solid_velocity: brinkman.solid_velocity,
            solid_angular_velocity: brinkman.solid_angular_velocity,
            solid_pivot: brinkman.solid_pivot,
            passes: brinkman.passes,
        });
    }
    momentum
}

/// Builds a staggered `FaceVector3D` from the flat device slices.
fn velocity_from_slices_3d(
    grid: &Grid3D,
    velocity_x: &[f64],
    velocity_y: &[f64],
    velocity_z: &[f64],
) -> FaceVector3D {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut x_face = Scalar3D::x_face(grid.clone());
    let mut y_face = Scalar3D::y_face(grid.clone());
    let mut z_face = Scalar3D::z_face(grid.clone());
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                x_face.set(i, j, k, [velocity_x[i + (nx + 1) * (j + ny * k)]]);
            }
        }
    }
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                y_face.set(i, j, k, [velocity_y[i + nx * (j + (ny + 1) * k)]]);
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                z_face.set(i, j, k, [velocity_z[i + nx * (j + ny * k)]]);
            }
        }
    }
    FaceVector3D {
        x: x_face,
        y: y_face,
        z: z_face,
    }
}

/// The device 3D momentum predictor used by the coupled run.
struct DeviceMomentum3D<'a> {
    predictor: MomentumPredictor3D<'a>,
    config: MomentumConfig3D,
}

impl<'a> DeviceMomentum3D<'a> {
    fn new(device: &'a Device, grid: &Grid3D, flow: &IncompressibleFlow3D) -> Result<Self, String> {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let gpu_grid = GpuGrid3D::new(nx as u32, ny as u32, nz as u32)
            .map_err(|error| format!("GPU 3D grid rejected: {error}"))?;
        let config = momentum_config_3d(grid, flow);
        let predictor = MomentumPredictor3D::new(device, gpu_grid, &config)
            .map_err(|error| format!("GPU 3D momentum predictor setup failed: {error}"))?;
        Ok(Self { predictor, config })
    }

    /// Predicts the momentum half of a step on the device.
    #[allow(clippy::too_many_arguments)]
    fn predict(
        &mut self,
        grid: &Grid3D,
        flow: &IncompressibleFlow3D,
        dt: f64,
        temperature: &Scalar3D,
        region: &Region3D,
    ) -> Result<MomentumPrediction3D, String> {
        self.config = momentum_config_3d(grid, flow);
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let velocity_x = flatten_x3d(flow.velocity(), nx, ny, nz);
        let velocity_y = flatten_y3d(flow.velocity(), nx, ny, nz);
        let velocity_z = flatten_z3d(flow.velocity(), nx, ny, nz);
        let mut temperature_flat = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    temperature_flat.push(temperature.value(i as isize, j as isize, k as isize));
                }
            }
        }
        let body = body_mask_3d(grid, region);
        let outcome = self
            .predictor
            .predict(
                &self.config,
                dt,
                &velocity_x,
                &velocity_y,
                &velocity_z,
                Some(&temperature_flat),
                Some(&body),
            )
            .map_err(|error| format!("GPU 3D momentum prediction failed: {error}"))?;
        Ok(MomentumPrediction3D {
            dt,
            velocity: velocity_from_slices_3d(
                grid,
                &outcome.velocity_x,
                &outcome.velocity_y,
                &outcome.velocity_z,
            ),
            drag: outcome.drag,
            penalty_torque: outcome.penalty_torque,
        })
    }
}

/// Aggregated diagnostics for the 3D GPU coupled loop.
struct Gpu3DStats {
    steps: usize,
    time: f64,
    max_courant: f64,
    max_velocity: f64,
    max_divergence: f64,
    max_slip_speed: f64,
    max_pressure_iterations: usize,
    total_pressure_iterations: usize,
    momentum_residual: f64,
    angular_momentum_residual: f64,
}

impl Gpu3DStats {
    fn new() -> Self {
        Self {
            steps: 0,
            time: 0.0,
            max_courant: 0.0,
            max_velocity: 0.0,
            max_divergence: 0.0,
            max_slip_speed: 0.0,
            max_pressure_iterations: 0,
            total_pressure_iterations: 0,
            momentum_residual: 0.0,
            angular_momentum_residual: 0.0,
        }
    }
}

/// Builds the 3D GPU coupled outcome from the final state.
#[allow(clippy::too_many_arguments)]
fn finish_coupled_3d_gpu(
    config: &FlowThermal3DConfig,
    backend: String,
    flow: &IncompressibleFlow3D,
    temperature: &Scalar3D,
    region: &Region3D,
    mut report: physis_discir::ConservationReport3D,
    gpu_energy_in: f64,
    gpu_energy_out: f64,
    remap: moving::Remap,
    stats: Gpu3DStats,
    body: &RigidBody3D,
    body_held: bool,
) -> Outcome {
    report.energy_in += gpu_energy_in;
    report.energy_out += gpu_energy_out;
    report.energy_drift =
        (report.energy_final - report.energy_initial) - (report.energy_in - report.energy_out);
    let sphere_mean = mean_temperature3d(temperature, region);
    let water_mean = mean_temperature3d(temperature, &region.complement());
    let plume = plume_profile3d(flow, region, body.centre, config.sphere_radius);
    let traction_force = traction_force_3d(config);
    Outcome {
        backend,
        steps: stats.steps,
        simulated_seconds: stats.time,
        max_courant: stats.max_courant,
        conservation: conservation_3d(config, report),
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        equations: None,
        population: None,
        flow: None,
        flow3d: Some(FlowOutcome3D {
            max_velocity: stats.max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            max_divergence: stats.max_divergence,
            max_slip_speed: stats.max_slip_speed,
            body_position: body.centre,
            body_velocity: body.velocity,
            body_angular_velocity: body.angular_velocity,
            body_force: body.force,
            body_traction: config.body_traction,
            body_traction_force: traction_force,
            body_torque: body.torque,
            body_travel: body.travelled,
            body_held,
            remap,
            momentum_residual: stats.momentum_residual,
            angular_momentum_residual: stats.angular_momentum_residual,
            mean_pressure_iterations: if stats.steps == 0 {
                0.0
            } else {
                stats.total_pressure_iterations as f64 / stats.steps as f64
            },
            max_pressure_iterations: stats.max_pressure_iterations,
        }),
        channel: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::ThreeD {
            name: "temperature".to_owned(),
            field: temperature.clone(),
        }),
    }
}

/// Runs a coupled 3D thermal–flow configuration with the momentum prediction,
/// Brinkman penalization, projection and coupled thermal advection–diffusion
/// on the device by at most `step_cap` steps.
pub fn execute_coupled_3d(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if config.body_released() {
        execute_coupled_3d_free(config, step_cap, device, sink)
    } else {
        execute_coupled_3d_held(config, step_cap, device, sink)
    }
}

fn execute_coupled_3d_held(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut flow = IncompressibleFlow3D::new(config.grid.clone(), flow_config_3d_gpu(config))
        .map_err(|error| format!("the flow solver could not be built: {error}"))?;
    if let Some(VelocityProfile3D::TaylorGreen { amplitude }) = config.velocity_profile {
        let vortex = TaylorGreen3D::new(amplitude);
        flow.set_velocity_fn(|x, y, z| vortex.velocity_at(x, y, z));
    } else if config.velocity != [0.0, 0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _, _| velocity);
    }
    flow.set_body_pivot(config.sphere_centre);

    let sphere = &config.sphere;
    let mut momentum = DeviceMomentum3D::new(device, &config.grid, &flow)?;
    let mut temperature = config.temperature.clone();
    let capacity = config.capacity.clone();
    let diffusivity = config.diffusivity.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);

    let mut projector = DeviceProjection3D::new(device, config.grid.clone(), 1.0e-11, 25_000)?;
    let mut thermal = GpuThermal3D::new(device, config.grid.clone(), config.cfl.max_courant)?;

    let max_acceleration = moving::buoyancy_limit_3d(config);
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut stats = Gpu3DStats::new();
    let mut gpu_energy_in = 0.0;
    let mut gpu_energy_out = 0.0;

    while stats.time < horizon - tolerance {
        if step_cap.is_some_and(|cap| stats.steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - stats.time;
        let pre_step_model = flow.thermal_model(capacity.field(), &diffusivity);
        let dt = clamp_coupled_dt3d(
            &flow,
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;
        let prediction = momentum.predict(&config.grid, &flow, dt, &temperature, sphere)?;
        let mut flow_step = flow
            .stage_for_device_projection(&config.cfl, prediction)
            .map_err(|error| format!("flow step failed: {error}"))?;
        let momentum_pred = flow.momentum();
        let angular_pred = flow.angular_momentum();
        let metrics = projector.project(&mut flow, flow_step.dt, sphere)?;
        if metrics.rebuilt {
            thermal.rebuild(&capacity, &diffusivity, metrics.velocity.clone())?;
        }
        let momentum_after = flow.momentum();
        let angular_after = flow.angular_momentum();
        flow_step.impulse.pressure = sub3(momentum_after, momentum_pred);
        flow_step.angular_impulse.pressure = sub3(angular_after, angular_pred);
        flow_step.angular_impulse.enforcement = [0.0; 3];
        flow_step.pressure_iterations = metrics.iterations;
        flow_step.pressure_residual = metrics.residual;
        flow_step.max_divergence = metrics.max_divergence;
        flow_step.max_speed = flow.velocity().max_speed();
        flow_step.slip_speed = slip_speed_3d(
            flow.velocity(),
            &config.grid,
            sphere,
            flow.config().brinkman.as_ref(),
        );

        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let substeps = moving::thermal_steps(flow_step.dt, config.cfl.stable_dt(&model))?;
        for _ in 0..substeps {
            let (next_temperature, energy_in, energy_out) =
                thermal.step(&temperature, flow_step.dt / f64::from(substeps))?;
            temperature = next_temperature;
            gpu_energy_in += energy_in;
            gpu_energy_out += energy_out;
        }
        stats.time = advance_time(stats.time, flow_step.dt, horizon)?;
        stats.steps += 1;
        stats.max_courant = stats.max_courant.max(flow_step.courant);
        stats.max_velocity = stats.max_velocity.max(flow_step.max_speed);
        stats.max_divergence = stats.max_divergence.max(flow_step.max_divergence);
        stats.max_slip_speed = stats.max_slip_speed.max(flow_step.slip_speed);
        stats.max_pressure_iterations = stats
            .max_pressure_iterations
            .max(flow_step.pressure_iterations);
        stats.total_pressure_iterations += flow_step.pressure_iterations;
        if sink.due(stats.steps) {
            sink.record(
                stats.steps,
                stats.time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let body = RigidBody3D::new(
        config.sphere_centre,
        [0.0; 3],
        config.sphere_radius,
        config.sphere_density,
        config.density,
        [0.0; 3],
    )
    .map_err(|error| format!("the body could not be built: {error}"))?;
    Ok(finish_coupled_3d_gpu(
        config,
        format!("gpu ({})", device.info().backend).to_lowercase(),
        &flow,
        &temperature,
        sphere,
        report,
        gpu_energy_in,
        gpu_energy_out,
        moving::Remap::new(sphere.count(), config.grid.cell_count()),
        stats,
        &body,
        true,
    ))
}

fn execute_coupled_3d_free(
    config: &FlowThermal3DConfig,
    step_cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let mut body = RigidBody3D::new(
        config.sphere_centre,
        config.body_velocity,
        config.sphere_radius,
        config.sphere_density,
        config.density,
        config.body_gravity,
    )
    .map_err(|error| format!("the body could not be built: {error}"))?;
    body.angular_velocity = config.body_angular_velocity;
    let traction_force = traction_force_3d(config);
    if let Some(force) = traction_force {
        body.external_force = force;
    }
    let mut coupled = Flow3DBody::new(config.grid.clone(), flow_config_3d_gpu(config), body)
        .map_err(|error| format!("the coupled 3D flow could not be built: {error}"))?;
    if let Some(VelocityProfile3D::TaylorGreen { amplitude }) = config.velocity_profile {
        let vortex = TaylorGreen3D::new(amplitude);
        coupled
            .flow_mut()
            .set_velocity_fn(|x, y, z| vortex.velocity_at(x, y, z));
    } else if config.velocity != [0.0, 0.0, 0.0] {
        let velocity = config.velocity;
        coupled.flow_mut().set_velocity_fn(|_, _, _| velocity);
    }
    coupled.impose_body_velocity();

    let mut region = coupled.region().clone();
    let mut momentum = DeviceMomentum3D::new(device, &config.grid, coupled.flow())?;
    let mut temperature = config.temperature.clone();
    let mut capacity = config.capacity.clone();
    let mut diffusivity = config.diffusivity.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);
    let mut remap = moving::Remap::new(region.count(), config.grid.cell_count());

    let mut projector = DeviceProjection3D::new(device, config.grid.clone(), 1.0e-11, 25_000)?;
    let mut thermal = GpuThermal3D::new(device, config.grid.clone(), config.cfl.max_courant)?;

    let max_acceleration = moving::buoyancy_limit_3d(config);
    let cell = config.grid.dx().min(config.grid.dy()).min(config.grid.dz());
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut stats = Gpu3DStats::new();
    let mut gpu_energy_in = 0.0;
    let mut gpu_energy_out = 0.0;

    while stats.time < horizon - tolerance {
        if step_cap.is_some_and(|cap| stats.steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - stats.time;
        let pre_step_model = coupled.flow().thermal_model(capacity.field(), &diffusivity);
        let dt = clamp_coupled_dt3d(
            coupled.flow(),
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;
        let body_before = *coupled.body();
        let region_before = region.clone();
        let fluid_before = coupled.flow().momentum();
        let angular_before = coupled.flow().angular_momentum();
        let carried_mass = body_before.carried_mass(body_before.added_mass(
            config.density,
            &region_before,
            &config.grid,
        ));
        let carried_inertia = body_before.carried_inertia(body_before.rotational_added_inertia(
            config.density,
            &region_before,
            &config.grid,
        ));

        let budget = config.cfl.max_courant * cell;
        let mut dt = moving::body_dt(
            body_before.velocity,
            body_before.gravity,
            body_before.density,
            body_before.fluid_density,
            budget,
            dt,
        );
        let before = coupled.clone();
        let (step, fluid_after, angular_after, body_pressure_impulse, body_pressure_torque) = loop {
            coupled
                .stage_body()
                .map_err(|error| format!("flow step failed: {error}"))?;
            let prediction = momentum.predict(
                &config.grid,
                coupled.flow(),
                dt,
                &temperature,
                &region_before,
            )?;
            let mut stage = coupled
                .stage_for_device_projection_flow(&config.cfl, prediction)
                .map_err(|error| format!("flow step failed: {error}"))?;
            let fluid_pred = coupled.flow().momentum();
            let angular_pred = coupled.flow().angular_momentum();
            let metrics = projector.project(coupled.flow_mut(), stage.flow.dt, &region_before)?;
            if metrics.rebuilt {
                thermal.rebuild(&capacity, &diffusivity, metrics.velocity.clone())?;
            }
            let divergence_tolerance = coupled.flow().config().divergence_tolerance;
            if !metrics.max_divergence.is_finite() || metrics.max_divergence > divergence_tolerance
            {
                return Err(format!(
                    "GPU 3D pressure projection left divergence {:e} s^-1 above tolerance {divergence_tolerance:e} s^-1",
                    metrics.max_divergence
                ));
            }
            // Reconstruct the pressure impulse and torque the device projection
            // delivered to the body faces from its cell-centred potential, with the
            // same stencil, weights and sign convention as the host `step`.
            let (body_pressure_impulse, body_pressure_torque) = coupled
                .flow()
                .body_pressure_response_from_potential(
                    &metrics.pressure,
                    &region_before,
                    stage.flow.dt,
                )
                .map_err(|error| format!("body pressure reconstruction failed: {error}"))?;
            stage.flow.body_pressure_impulse = body_pressure_impulse;
            stage.flow.body_pressure_torque = body_pressure_torque;
            let fluid_after = coupled.flow().momentum();
            let angular_after = coupled.flow().angular_momentum();
            stage.flow.impulse.pressure = sub3(fluid_after, fluid_pred);
            stage.flow.angular_impulse.pressure = sub3(angular_after, angular_pred);
            stage.flow.angular_impulse.enforcement = [0.0; 3];
            stage.flow.pressure_iterations = metrics.iterations;
            stage.flow.pressure_residual = metrics.residual;
            stage.flow.max_divergence = metrics.max_divergence;
            stage.flow.max_speed = coupled.flow().velocity().max_speed();
            stage.flow.courant = coupled.flow().projected_courant(stage.flow.dt, &config.cfl);
            stage.flow.slip_speed = slip_speed_3d(
                coupled.flow().velocity(),
                &config.grid,
                &region_before,
                coupled.flow().config().brinkman.as_ref(),
            );
            let step = coupled
                .finish_device_projection(stage, body_pressure_impulse, body_pressure_torque)
                .map_err(|error| format!("body step failed: {error}"))?;
            if step.body.displacement <= budget && step.flow.courant <= config.cfl.max_courant {
                break (
                    step,
                    fluid_after,
                    angular_after,
                    body_pressure_impulse,
                    body_pressure_torque,
                );
            }
            dt = step.flow.dt * 0.5;
            coupled.clone_from(&before);
        };
        let body_after = *coupled.body();
        let pressure_delivered = scale3_3d(body_pressure_impulse, -1.0);
        let pressure_torque_delivered = scale3_3d(body_pressure_torque, -1.0);

        let net_weight = (config.sphere_density - config.density) * body_before.volume();
        let mut expected = [0.0; 3];
        for term in [
            step.flow.impulse.advective,
            step.flow.impulse.viscous,
            step.flow.impulse.pressure,
            step.flow.impulse.body,
            step.flow.impulse.buoyancy,
            scale3_3d(config.body_gravity, net_weight * step.flow.dt),
            scale3_3d(body_before.external_force, step.flow.dt),
            pressure_delivered,
            step.body.wall_impulse,
            step.body.lagged_impulse,
            sub3(step.flow.inflow, step.flow.outflow),
        ] {
            expected = add3_3d(expected, term);
        }
        let total_before = add3_3d(fluid_before, scale3_3d(body_before.velocity, carried_mass));
        let total_after = add3_3d(fluid_after, scale3_3d(body_after.velocity, carried_mass));
        let residual = sub3(total_after, total_before);
        let residual = sub3(residual, expected);
        let scale = magnitude3_3d(total_before)
            .max(magnitude3_3d(total_after))
            .max(magnitude3_3d(expected))
            .max(magnitude3_3d(step.body.wall_impulse))
            .max(f64::MIN_POSITIVE);
        stats.momentum_residual = stats.momentum_residual.max(magnitude3_3d(residual) / scale);

        let angular = step.flow.angular_impulse;
        let mut expected_angular = [0.0; 3];
        for term in [
            angular.advective,
            angular.viscous,
            angular.pressure,
            angular.body,
            angular.buoyancy,
            angular.inflow,
            scale3_3d(angular.outflow, -1.0),
            angular.enforcement,
            pressure_torque_delivered,
            step.body.lagged_angular_impulse,
        ] {
            expected_angular = add3_3d(expected_angular, term);
        }
        let total_angular_before = add3_3d(
            angular_before,
            scale3_3d(body_before.angular_velocity, carried_inertia),
        );
        let total_angular_after = add3_3d(
            angular_after,
            scale3_3d(body_after.angular_velocity, carried_inertia),
        );
        let angular_scale = magnitude3_3d(total_angular_before)
            .max(magnitude3_3d(total_angular_after))
            .max(magnitude3_3d(expected_angular));
        if angular_scale > 1.0e-10 {
            let delta = sub3(
                sub3(total_angular_after, total_angular_before),
                expected_angular,
            );
            stats.angular_momentum_residual = stats
                .angular_momentum_residual
                .max(magnitude3_3d(delta) / angular_scale);
        }

        let model = moving::thermal_model_3d(
            coupled.flow(),
            &region,
            &temperature,
            &capacity,
            &diffusivity,
        )?;
        let (nx, ny, nz) = (config.grid.nx(), config.grid.ny(), config.grid.nz());
        // Device projection is complete. Heat transport uses the relative
        // face velocity, since swept volume is transferred by the remap.
        thermal
            .solver
            .as_mut()
            .ok_or("missing thermal solver")?
            .update_velocity(
                &flatten_x3d(&model.velocity, nx, ny, nz),
                &flatten_y3d(&model.velocity, nx, ny, nz),
                &flatten_z3d(&model.velocity, nx, ny, nz),
            )
            .map_err(|e| format!("GPU thermal projection upload failed: {e}"))?;
        let substeps = moving::thermal_steps(step.flow.dt, config.cfl.stable_dt(&model))?;
        for _ in 0..substeps {
            let (next_temperature, energy_in, energy_out) =
                thermal.step(&temperature, step.flow.dt / f64::from(substeps))?;
            temperature = next_temperature;
            gpu_energy_in += energy_in;
            gpu_energy_out += energy_out;
        }
        let next_region = coupled.region();
        if *next_region != region {
            remap.move_3d(
                config,
                &region,
                next_region,
                &mut temperature,
                &mut capacity,
                &mut diffusivity,
            )?;
            region.clone_from(next_region);
        }

        stats.time = advance_time(stats.time, step.flow.dt, horizon)?;
        stats.steps += 1;
        stats.max_courant = stats.max_courant.max(step.flow.courant);
        stats.max_velocity = stats.max_velocity.max(step.flow.max_speed);
        stats.max_divergence = stats.max_divergence.max(step.flow.max_divergence);
        stats.max_slip_speed = stats.max_slip_speed.max(step.flow.slip_speed);
        stats.max_pressure_iterations = stats
            .max_pressure_iterations
            .max(step.flow.pressure_iterations);
        stats.total_pressure_iterations += step.flow.pressure_iterations;
        if sink.due(stats.steps) {
            sink.record(
                stats.steps,
                stats.time,
                &FinalField::ThreeD {
                    name: "temperature".to_owned(),
                    field: temperature.clone(),
                },
            )?;
        }
    }

    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let body = *coupled.body();
    Ok(finish_coupled_3d_gpu(
        config,
        format!("gpu ({})", device.info().backend).to_lowercase(),
        coupled.flow(),
        &temperature,
        &region,
        report,
        gpu_energy_in,
        gpu_energy_out,
        remap,
        stats,
        &body,
        false,
    ))
}

/// Runs the reaction–diffusion configuration with the whole operator split on
/// the device by at most `step_cap` steps.
///
/// Each step is one double-single pointwise dispatch ([`ReactionSolver`]):
/// explicit-Euler diffusion with clamped Neumann walls (or a Dirichlet ghost on
/// the `x = 0` face for a fixed-concentration wall), the capillary wall
/// exchange on the `x = 0` column using the pre-diffusion value, and the
/// implicit Michaelis–Menten uptake in the reaction region, with product
/// species advanced by the same extent. Consumption and the wall-channel
/// inflow/outflow accumulate on the device, so the host only reads the state
/// back at a census frame, at a warm-up convergence checkpoint, and at the end
/// of the run.
///
/// # Errors
///
/// Returns a message when the adapter rejects the grid, a step fails, or a
/// readback fails.
pub fn execute_reaction(
    config: &ReactionConfig,
    step_cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let lane = |error: physis_gpu::GpuError| format!("GPU reaction solver failed: {error}");
    let nx = config.grid.nx();
    let ny = config.grid.ny();
    let grid = GpuGrid::new(nx as u32, ny as u32)
        .map_err(|error| format!("GPU grid rejected: {error}"))?;

    // The time step is the CPU reference's CFL limit for the same zero-velocity
    // explicit Euler diffusion model.
    let models: Vec<Option<AdvectionDiffusion>> = config
        .species_fields
        .iter()
        .map(|field| {
            if field.diffusivity > 0.0 {
                Some(
                    AdvectionDiffusion::uniform(&config.grid, [0.0, 0.0], field.diffusivity)
                        .with_time(TimeScheme::Euler),
                )
            } else {
                None
            }
        })
        .collect();
    let mut dt = f64::INFINITY;
    let mut cfl_rate: f64 = 0.0;
    for model in models.iter().flatten() {
        if let Some(limit) = config.cfl.stable_dt(model) {
            dt = dt.min(limit);
        }
        cfl_rate = cfl_rate.max(config.cfl.local_cfl(model, 1.0).max_abs());
    }
    if !dt.is_finite() {
        return Err("the reaction grid has no stable time step".to_string());
    }

    // Every non-substrate species the primary reaction touches is immobile and
    // advances by the same reaction extent.
    let reaction = &config.network.reactions()[config.reaction_index];
    let product_species: Vec<(usize, f64)> = reaction
        .net()
        .iter()
        .filter(|(species, _)| *species != config.substrate && !config.buffered.contains(species))
        .map(|(species, delta)| (*species, *delta as f64))
        .collect();
    let product_deltas: Vec<f64> = product_species.iter().map(|(_, delta)| *delta).collect();

    let mut region = vec![0.0; grid.len()];
    for (i, j) in config.region.cells() {
        region[grid.index(i as u32, j as u32)] = 1.0;
    }
    let model = ReactionModel {
        dx: config.grid.dx(),
        dy: config.grid.dy(),
        diffusivity: config.diffusivity,
        wall_value: config.wall_value,
        permeability: config.permeability,
        km: config.km,
        vmax: config.vmax,
        stoichiometry: -config.substrate_delta as f64,
        region,
    };
    let mut solver = ReactionSolver::new(device, grid, model, product_deltas)
        .map_err(|error| format!("GPU reaction solver setup failed: {error}"))?;

    let haloed_field = |species: usize| {
        let mut field = vec![0.0; grid.len()];
        for (i, j) in config.grid.iter_cells() {
            field[grid.index(i as u32, j as u32)] = config.species_fields[species]
                .initial
                .value(i as isize, j as isize);
        }
        field
    };
    let substrate_initial = haloed_field(config.substrate);
    let product_initial: Vec<Vec<f64>> = product_species
        .iter()
        .map(|(species, _)| haloed_field(*species))
        .collect();
    solver
        .upload_state(&substrate_initial, &product_initial)
        .map_err(lane)?;

    // Reach the reaction–diffusion steady state before accounting, exactly as
    // the CPU reference does. The kernel tracks the largest region-cell change
    // on the device, so the warm-up only reads that scalar at checkpoints.
    let warmup_tolerance = 1e-10 * config.wall_value;
    let warmup_limit = 400_000;
    const WARMUP_CHECKPOINT: usize = 64;
    let checkpoint = if config.region.is_empty() {
        1
    } else {
        WARMUP_CHECKPOINT
    };
    let mut warmup_steps = 0usize;
    loop {
        let chunk = checkpoint.min(warmup_limit - warmup_steps).max(1);
        for _ in 0..chunk {
            solver.step(dt).map_err(lane)?;
        }
        warmup_steps += chunk;
        let change = solver.read_max_change().map_err(lane)?;
        solver.reset_max_change();
        if change <= warmup_tolerance || warmup_steps >= warmup_limit {
            break;
        }
    }

    let mut state: Vec<Scalar2D> = config
        .species_fields
        .iter()
        .map(|field| field.initial.clone())
        .collect();
    let apply_readback = |state: &mut [Scalar2D], substrate: &[f64], products: &[Vec<f64>]| {
        for (i, j) in config.grid.iter_cells() {
            let index = grid.index(i as u32, j as u32);
            state[config.substrate].set_value(i, j, substrate[index]);
        }
        for ((species, _), field) in product_species.iter().zip(products.iter()) {
            for (i, j) in config.grid.iter_cells() {
                let index = grid.index(i as u32, j as u32);
                state[*species].set_value(i, j, field[index]);
            }
        }
    };
    let (substrate, products) = solver.read_state().map_err(lane)?;
    apply_readback(&mut state, &substrate, &products);
    let initial_totals = crate::simulate::species_totals(&state);
    let o2_initial = initial_totals[config.substrate];
    solver.reset_accumulators();

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon;
    let mut time = 0.0;
    let mut steps = 0usize;
    let mut max_courant: f64 = 0.0;
    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let step = dt.min(horizon - time);
        solver.step(step).map_err(lane)?;
        max_courant = max_courant.max(cfl_rate * step);
        time = advance_time(time, step, horizon)?;
        steps += 1;
        if sink.due(steps) {
            let (substrate, _) = solver.read_state().map_err(lane)?;
            let mut field = config.species_fields[config.substrate].initial.clone();
            for (i, j) in config.grid.iter_cells() {
                field.set_value(i, j, substrate[grid.index(i as u32, j as u32)]);
            }
            sink.record(
                steps,
                time,
                &FinalField::TwoD {
                    name: config.network.species()[config.substrate].clone(),
                    field,
                },
            )?;
        }
    }

    let (substrate, products) = solver.read_state().map_err(lane)?;
    let (wall_in, wall_out) = solver.read_wall_totals().map_err(lane)?;
    let consumed = solver.read_consumed().map_err(lane)?;
    apply_readback(&mut state, &substrate, &products);

    let final_totals = crate::simulate::species_totals(&state);
    let o2_final = final_totals[config.substrate];
    let supplied_total = wall_in - wall_out;
    let balance = (o2_initial + supplied_total - consumed) - o2_final;
    let balance_relative = if supplied_total.abs() > 0.0 {
        balance.abs() / supplied_total.abs()
    } else {
        0.0
    };

    let (min_tissue, mean_tissue) =
        crate::simulate::tissue_statistics(&state[config.substrate], &config.region);
    let penetration_depth =
        crate::simulate::penetration_depth(&state[config.substrate], config.wall_value);
    let wall_area = config.grid.face_area_x() * config.grid.ny() as f64;
    let wall_flux = if time > 0.0 {
        supplied_total / (wall_area * time)
    } else {
        0.0
    };

    let species_names = config.network.species().to_vec();
    let supply_element = physis_reaction::element_totals(
        &config.formulas,
        &crate::simulate::species_supply(
            &config.network,
            config.substrate,
            supplied_total,
            &config.buffered,
            std::iter::once(consumed / (-config.substrate_delta) as f64),
        ),
    );
    let mut before = physis_reaction::element_totals(&config.formulas, &initial_totals);
    for (element, amount) in &supply_element {
        *before.entry(element.clone()).or_insert(0.0) += amount;
    }
    let after = physis_reaction::element_totals(&config.formulas, &final_totals);
    let drifts = physis_reaction::relative_drift(&before, &after);
    let elements: Vec<crate::simulate::ElementReport> = drifts
        .iter()
        .map(|(element, drift)| crate::simulate::ElementReport {
            element: element.clone(),
            before: before.get(element).copied().unwrap_or(0.0),
            after: after.get(element).copied().unwrap_or(0.0),
            supplied: supply_element.get(element).copied().unwrap_or(0.0),
            relative_drift: *drift,
        })
        .collect();
    let element_drift = elements
        .iter()
        .map(|report| report.relative_drift)
        .fold(0.0_f64, f64::max);
    let stoichiometry_balanced =
        physis_reaction::element_imbalance(&config.network, &config.formulas).is_empty();

    let conservation = ConservationReport {
        mass_initial: o2_initial,
        mass_final: o2_final,
        mass_in: supplied_total,
        mass_drift: balance,
        ..ConservationReport::default()
    };

    Ok(Outcome {
        backend: format!("gpu ({})", device.info().backend).to_lowercase(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: Some(crate::simulate::ReactionOutcome {
            o2_initial,
            o2_final,
            supplied: supplied_total,
            consumed,
            wall_flux,
            balance,
            balance_relative,
            min_tissue,
            mean_tissue,
            penetration_depth,
            analytic_depth: config.analytic_depth,
            warmup_steps,
            species_names,
            species_totals: final_totals,
            elements,
            element_drift,
            stoichiometry_balanced,
        }),
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        channel: None,
        equations: None,
        population: None,
        mpm: None,
        surrogate: None,
        field: Some(FinalField::TwoD {
            name: config.network.species()[config.substrate].clone(),
            field: state[config.substrate].clone(),
        }),
    })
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
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if device_projection_wins(&config.grid) {
        let stepper = DeviceFlow::new(device);
        crate::simulate::execute_coupled(
            config,
            step_cap,
            sink,
            |flow, capacity, diffusivity| {
                CoupledGpu::new(device, config, flow, capacity, diffusivity)
            },
            stepper,
        )
    } else {
        crate::simulate::execute_coupled(
            config,
            step_cap,
            sink,
            |flow, capacity, diffusivity| {
                CoupledGpu::new(device, config, flow, capacity, diffusivity)
            },
            HostFlow,
        )
    }
}

/// The device momentum step: device momentum prediction, device pressure
/// projection and the velocity update back onto the staggered grid.
struct DeviceFlow<'a> {
    device: &'a Device,
    region: Option<Region>,
    projection: Option<PressureProjection<'a>>,
    momentum: Option<MomentumPredictor<'a>>,
    warm_start: Option<Vec<f64>>,
}

impl<'a> DeviceFlow<'a> {
    fn new(device: &'a Device) -> Self {
        Self {
            device,
            region: None,
            projection: None,
            momentum: None,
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
        let dt = flow
            .clamp_dt(cfl, dt)
            .map_err(|error| format!("flow step failed: {error}"))?;
        let gpu_grid = GpuGrid::new(
            u32::try_from(nx).map_err(|_| "grid too large for the GPU".to_owned())?,
            u32::try_from(ny).map_err(|_| "grid too large for the GPU".to_owned())?,
        )
        .map_err(|error| format!("GPU grid rejected: {error}"))?;

        let velocity_before = flow.velocity().clone();
        let momentum_before = flow.momentum();
        let angular_before = flow.angular_momentum();
        let momentum_config = momentum_config(&grid, flow);
        if self.momentum.is_none() {
            self.momentum = Some(
                MomentumPredictor::new(self.device, gpu_grid, &momentum_config)
                    .map_err(|error| format!("GPU momentum predictor setup failed: {error}"))?,
            );
        }
        let velocity_x = flatten_x(&velocity_before, nx, ny);
        let velocity_y = flatten_y(&velocity_before, nx, ny);
        let mut temperature_flat = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                temperature_flat.push(temperature.value(i as isize, j as isize));
            }
        }
        let body = body_mask(&grid, region);
        let prediction = self
            .momentum
            .as_mut()
            .expect("the momentum predictor is built above")
            .predict(
                &momentum_config,
                dt,
                &velocity_x,
                &velocity_y,
                Some(&temperature_flat),
                Some(&body),
            )
            .map_err(|error| format!("GPU momentum prediction failed: {error}"))?;
        let predicted = velocity_from_slices(&grid, &prediction.velocity_x, &prediction.velocity_y);
        let momentum_pred = face_momentum(&predicted, &grid, density);
        let angular_pred = face_angular_momentum(&predicted, &grid, pivot, density);

        if self.region.as_ref() != Some(region) {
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

        let projection = self
            .projection
            .as_mut()
            .expect("the projection is built above");
        let outcome = projection
            .project(
                &prediction.velocity_x,
                &prediction.velocity_y,
                dt,
                self.warm_start.as_deref(),
            )
            .map_err(|error| format!("GPU pressure projection failed: {error}"))?;
        if outcome.residual > tolerance && outcome.iterations >= max_iterations {
            return Err(format!(
                "GPU pressure projection failed: {} iterations left residual {:e}",
                outcome.iterations, outcome.residual
            ));
        }

        let projected_velocity =
            velocity_from_slices(&grid, &outcome.velocity_x, &outcome.velocity_y);
        let divergence = projected_velocity.divergence();
        let mut max_divergence: f64 = 0.0;
        for (i, j) in grid.iter_cells() {
            if !region.contains(i, j) {
                max_divergence = max_divergence.max(divergence.value(i as isize, j as isize).abs());
            }
        }
        let divergence_tolerance = flow.config().divergence_tolerance;
        if !max_divergence.is_finite() || max_divergence > divergence_tolerance {
            return Err(format!(
                "GPU pressure projection left divergence {max_divergence:e} s^-1 above tolerance \
                 {divergence_tolerance:e} s^-1"
            ));
        }
        // Reconstruct the pressure impulse and moment the projection delivered
        // to the body faces from the device potential, with the same stencil,
        // weights and sign conventions as `IncompressibleFlow::step`.
        let (body_pressure_impulse, body_pressure_moment) = flow
            .body_pressure_response_from_potential(&outcome.pressure, region, dt)
            .map_err(|error| format!("GPU body pressure reconstruction failed: {error}"))?;
        flow.set_velocity(projected_velocity);
        flow.record_body_pressure_response(body_pressure_impulse, body_pressure_moment);
        self.warm_start = Some(outcome.pressure);

        let projected = flow.velocity();
        let momentum_after = flow.momentum();
        let angular_after = flow.angular_momentum();
        let courant = {
            let mut model =
                AdvectionDiffusion::uniform(&grid, [0.0, 0.0], flow.config().kinematic_viscosity);
            model.velocity = projected.clone();
            cfl.local_cfl(&model, dt).max_abs()
        };

        Ok(FlowStep {
            dt,
            pressure_iterations: outcome.iterations,
            pressure_residual: outcome.residual,
            max_divergence,
            courant,
            max_speed: projected.max_speed(),
            slip_speed: slip_speed(projected, &grid, region, flow.config().brinkman.as_ref()),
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
            body_pressure_impulse,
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

/// Builds a staggered `FaceVector2D` from flat MAC slices.
fn velocity_from_slices(grid: &Grid2D, velocity_x: &[f64], velocity_y: &[f64]) -> FaceVector2D {
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut x_face = Scalar2D::x_face(grid.clone());
    let mut y_face = Scalar2D::y_face(grid.clone());
    for j in 0..ny {
        for i in 0..=nx {
            x_face.set(i, j, [velocity_x[j * (nx + 1) + i]]);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            y_face.set(i, j, [velocity_y[j * nx + i]]);
        }
    }
    FaceVector2D {
        x: x_face,
        y: y_face,
    }
}

/// Maps the host flow configuration onto the device momentum configuration.
fn momentum_config(grid: &Grid2D, flow: &IncompressibleFlow) -> MomentumConfig {
    let config = flow.config();
    let bounds = config.bounds;
    let map_bc = |bc: FlowBc| match bc {
        FlowBc::NoSlip => MomentumBc::NoSlip,
        FlowBc::Periodic => MomentumBc::Periodic,
        FlowBc::Inflow => MomentumBc::Inflow,
        FlowBc::Outflow => MomentumBc::Outflow,
    };
    let inflow_profile = match config.inflow_profile {
        InflowProfile::Uniform => MomentumInflowProfile::Uniform,
        InflowProfile::Parabolic => MomentumInflowProfile::Parabolic,
    };
    let mut momentum = MomentumConfig::new(grid.dx(), grid.dy())
        .with_origin(grid.origin())
        .with_viscosity(config.kinematic_viscosity)
        .with_density(config.density)
        .with_body_force(config.body_force)
        .with_bounds(MomentumBounds {
            left: map_bc(bounds.left),
            right: map_bc(bounds.right),
            bottom: map_bc(bounds.bottom),
            top: map_bc(bounds.top),
        })
        .with_lid_velocity(config.lid_velocity)
        .with_inflow(config.inflow_velocity, inflow_profile);
    if let Some(buoyancy) = config.buoyancy {
        momentum = momentum.with_buoyancy(MomentumBuoyancy {
            gravity: buoyancy.gravity,
            beta: buoyancy.beta,
            t_ref: buoyancy.t_ref,
        });
    }
    if let Some(brinkman) = config.brinkman {
        momentum = momentum.with_brinkman(MomentumBrinkman {
            penalty_time: brinkman.penalty_time,
            solid_velocity: brinkman.solid_velocity,
            solid_angular_velocity: brinkman.solid_angular_velocity,
            solid_pivot: brinkman.solid_pivot,
            passes: brinkman.passes,
        });
    }
    momentum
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

/// Largest speed relative to the body on a face touching it, matching the host
/// Brinkman slip diagnostic. Zero without a Brinkman body.
fn slip_speed(
    velocity: &FaceVector2D,
    grid: &Grid2D,
    region: &Region,
    brinkman: Option<&Brinkman>,
) -> f64 {
    let Some(brinkman) = brinkman else {
        return 0.0;
    };
    let (nx, ny) = (grid.nx(), grid.ny());
    let [x0, y0] = grid.origin();
    let solid = |axis: usize, i: f64, j: f64| {
        brinkman.solid_velocity_at([x0 + i * grid.dx(), y0 + j * grid.dy()])[axis]
    };
    let mut slip: f64 = 0.0;
    for j in 0..ny {
        for i in 0..=nx {
            let west = i > 0 && region.contains(i - 1, j);
            let east = i < nx && region.contains(i, j);
            if west || east {
                let fluid = velocity.x_at(i as isize, j as isize);
                slip = slip.max((fluid - solid(0, i as f64, j as f64 + 0.5)).abs());
            }
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            let south = j > 0 && region.contains(i, j - 1);
            let north = j < ny && region.contains(i, j);
            if south || north {
                let fluid = velocity.y_at(i as isize, j as isize);
                slip = slip.max((fluid - solid(1, i as f64 + 0.5, j as f64)).abs());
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
    remapped: bool,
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
    ) -> Result<Self, String> {
        let lane = |error: physis_gpu::GpuError| format!("GPU coupled solver failed: {error}");
        let grid = GpuGrid::new(config.grid.nx() as u32, config.grid.ny() as u32)
            .map_err(|error| format!("GPU grid rejected: {error}"))?;
        let model = coupled_model(
            flow.velocity(),
            capacity,
            diffusivity,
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
            remapped: false,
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
}

impl CoupledThermal for CoupledGpu<'_> {
    fn backend(&self) -> String {
        format!("gpu ({})", self.device.info().backend).to_lowercase()
    }

    fn temperature(&self) -> &Scalar2D {
        &self.temperature
    }

    fn temperature_mut(&mut self) -> &mut Scalar2D {
        // The host remaps temperature and material fields together. Upload
        // them with the next step’s projected velocity, once it is available.
        self.remapped = true;
        &mut self.temperature
    }

    fn advance(
        &mut self,
        model: &AdvectionDiffusion,
        capacity: &HeatCapacity,
        dt: f64,
    ) -> Result<(), String> {
        let lane = |error: physis_gpu::GpuError| format!("GPU coupled solver failed: {error}");
        let nx = self.grid.width() as usize;
        let ny = self.grid.height() as usize;
        if self.remapped {
            let (boundary_in, boundary_out) = self.solver.boundary_totals();
            self.boundary_in += boundary_in;
            self.boundary_out += boundary_out;
            let updated = coupled_model(
                &model.velocity,
                capacity,
                &model.diffusivity,
                self.grid,
                self.max_courant,
            );
            self.solver.update_coupled(updated).map_err(lane)?;
            self.solver
                .upload_state(&haloed_field(&self.temperature, self.grid))
                .map_err(lane)?;
            self.remapped = false;
        } else {
            self.solver
                .update_velocity(
                    &flatten_x(&model.velocity, nx, ny),
                    &flatten_y(&model.velocity, nx, ny),
                )
                .map_err(lane)?;
        }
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

/// Builds the GPU coupled model from the CPU flow and materials.
/// The split already supplies projected relative velocities for each step.
fn coupled_model(
    velocity: &FaceVector2D,
    capacity: &HeatCapacity,
    diffusivity: &Scalar2D,
    grid: GpuGrid,
    max_courant: f64,
) -> CoupledModel {
    let nx = grid.width() as usize;
    let ny = grid.height() as usize;
    CoupledModel::new(
        diffusivity.grid().dx(),
        diffusivity.grid().dy(),
        flatten_x(velocity, nx, ny),
        flatten_y(velocity, nx, ny),
        haloed_field(capacity.field(), grid),
        haloed_field(diffusivity, grid),
        max_courant,
    )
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

#[cfg(test)]
mod tests {
    use super::{DeviceFlow, reaction_note, reaction_uses_device, spatial3d_flags};
    use crate::lower::{ReactionConfig, SpeciesField};
    use crate::simulate::{CoupledFlow, HostFlow};
    use physis_discir::flow::{Brinkman, FlowBounds, FlowConfig, IncompressibleFlow, RigidBody2D};
    use physis_discir::{CflControl, Grid2D, Location, Region, Scalar2D};
    use physis_reaction::spatial3d::EdgeDiffusion;
    use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};

    #[test]
    fn reaction_uses_device_rejects_single_mass_action() {
        let mut network = ReactionNetwork::new(["A", "B"]).unwrap();
        network
            .add_reaction(
                ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)])
                    .with_law(MassAction::new(1.0)),
            )
            .unwrap();
        let grid = Grid2D::square(1.0, 256).unwrap();
        let config = ReactionConfig {
            region: Region::disk(&grid, [0.5, 0.5], 0.25),
            species_fields: vec![
                SpeciesField {
                    initial: Scalar2D::constant(grid.clone(), Location::Cell, 1.0),
                    diffusivity: 1.0e-5,
                },
                SpeciesField {
                    initial: Scalar2D::constant(grid.clone(), Location::Cell, 0.0),
                    diffusivity: 0.0,
                },
            ],
            grid,
            diffusivity: 1.0e-5,
            wall_value: 1.0,
            permeability: f64::INFINITY,
            network,
            buffered: Vec::new(),
            reaction_index: 0,
            substrate: 0,
            substrate_delta: -1,
            vmax: 0.0,
            km: 0.0,
            analytic_depth: None,
            formulas: Vec::new(),
            duration: 1.0,
            cfl: CflControl::new(0.5),
            notes: Vec::new(),
        };
        assert!(!reaction_uses_device(&config));
        assert!(reaction_note(&config).contains("Michaelis–Menten"));
    }

    #[test]
    fn spatial3d_flags_reflect_reclassification() {
        let mut counts = [1_u64, 0];
        let mut residuals = [0.0_f64; 6];
        let mut touched = Vec::new();
        let neighbours = [u32::MAX; 12];
        let diffusivities = [1.0e-6];
        let before_flags = {
            let before = EdgeDiffusion {
                slots: 2,
                species: 1,
                spacing: 1.0,
                area: 1.0,
                dt: 0.1,
                counts: &mut counts,
                residuals: &mut residuals,
                pinned: &[false, true],
                stochastic: &[false, false],
                neighbours: &neighbours,
                diffusivities: &diffusivities,
                touched: &mut touched,
            };
            spatial3d_flags(&before)
        };
        let after_flags = {
            let after = EdgeDiffusion {
                slots: 2,
                species: 1,
                spacing: 1.0,
                area: 1.0,
                dt: 0.1,
                counts: &mut counts,
                residuals: &mut residuals,
                pinned: &[false, true],
                stochastic: &[true, false],
                neighbours: &neighbours,
                diffusivities: &diffusivities,
                touched: &mut touched,
            };
            spatial3d_flags(&after)
        };
        assert_eq!(before_flags, vec![0, 2]);
        assert_eq!(after_flags, vec![1, 2]);
        assert_ne!(before_flags, after_flags);
    }

    #[test]
    fn device_flow_reconstructs_and_delivers_the_body_pressure_force() {
        let Ok(device) = physis_gpu::Device::new() else {
            return;
        };
        if physis_gpu::PressureProjection::check_limits(&device).is_err() {
            return;
        }
        let grid = Grid2D::square(1.0, 24).unwrap();
        let config = FlowConfig::new(0.02)
            .with_density(1.0)
            .with_brinkman(Brinkman::new(1.0e-3))
            .with_bounds(FlowBounds::no_slip())
            .with_pressure_tolerance(1.0e-10);
        let mut host_flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
        let mut device_solver = IncompressibleFlow::new(grid.clone(), config).unwrap();
        let body =
            RigidBody2D::new([0.5, 0.6], [0.0, 0.0], 0.0, 0.08, 2.0, 1.0, [0.0, -9.81]).unwrap();
        let region = body.region(&grid);
        for flow in [&mut host_flow, &mut device_solver] {
            flow.set_velocity_fn(|_, _| [0.2, 0.0]);
            flow.set_body_pivot(body.centre);
        }
        let temperature = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        let cfl = CflControl::new(0.5);
        let dt = 0.002;
        let host_step = HostFlow
            .advance(&mut host_flow, &cfl, dt, &temperature, &region, body.centre)
            .unwrap();
        let mut stepper = DeviceFlow::new(&device);
        let device_step = stepper
            .advance(
                &mut device_solver,
                &cfl,
                dt,
                &temperature,
                &region,
                body.centre,
            )
            .unwrap();
        assert!(
            device_step.body_pressure_impulse[0].abs() > 1.0e-9
                || device_step.body_pressure_impulse[1].abs() > 1.0e-9,
            "the device step must reconstruct a nonzero body pressure impulse: {:?}",
            device_step.body_pressure_impulse
        );
        let scale = host_step
            .body_pressure_impulse
            .iter()
            .fold(0.0_f64, |max, value| max.max(value.abs()))
            .max(1.0e-12);
        for k in 0..2 {
            let relative =
                (device_step.body_pressure_impulse[k] - host_step.body_pressure_impulse[k]).abs()
                    / scale;
            assert!(
                relative < 1.0e-5,
                "pressure impulse component {k} disagrees by {relative:e}: device {:?} vs host {:?}",
                device_step.body_pressure_impulse,
                host_step.body_pressure_impulse
            );
        }
        let host_moment = host_flow.body_pressure_moment();
        let device_moment = device_solver.body_pressure_moment();
        assert!(
            (device_moment - host_moment).abs() <= 1.0e-5 * host_moment.abs().max(1.0e-9),
            "pressure moment disagrees: device {device_moment:e} vs host {host_moment:e}"
        );
        // The solver state and the returned FlowStep must agree so the shared
        // runtime body loop delivers exactly the reconstructed response.
        assert_eq!(
            device_solver.body_pressure_impulse(),
            device_step.body_pressure_impulse
        );
        assert_eq!(device_solver.body_pressure_moment(), device_moment);

        // Delivering the pressure share changes the body update relative to the
        // drag-only legacy path and matches the CPU coupling within tolerance.
        let added_mass = 4.0 * 1.0 * region.count() as f64 * grid.volume();
        let added_inertia = body.rotational_added_inertia(1.0, &region, &grid);
        let mut host_body = body;
        let mut device_body = body;
        let mut drag_only = body;
        host_body
            .advance_with_pressure(
                host_step.dt,
                host_step.impulse.drag,
                [
                    -host_step.body_pressure_impulse[0],
                    -host_step.body_pressure_impulse[1],
                ],
                host_step.penalty_torque,
                -host_moment,
                added_mass,
                added_inertia,
                Some(&grid),
            )
            .unwrap();
        let device_delivered = device_body
            .advance_with_pressure(
                device_step.dt,
                device_step.impulse.drag,
                [
                    -device_step.body_pressure_impulse[0],
                    -device_step.body_pressure_impulse[1],
                ],
                device_step.penalty_torque,
                -device_moment,
                added_mass,
                added_inertia,
                Some(&grid),
            )
            .unwrap();
        let _drag_only_step = drag_only
            .advance(
                device_step.dt,
                device_step.impulse.drag,
                device_step.penalty_torque,
                added_mass,
                added_inertia,
                Some(&grid),
            )
            .unwrap();
        let net_weight = (2.0 - 1.0) * body.area();
        for k in 0..2 {
            let delivered = -device_step.body_pressure_impulse[k];
            let expected = (-device_step.impulse.drag[k] + delivered) / device_step.dt
                + net_weight * body.gravity[k];
            assert!(
                (device_delivered.force[k] - expected).abs() < 1.0e-9,
                "body force[{k}] {} does not include the pressure impulse {delivered:e} (expected {expected:e})",
                device_delivered.force[k]
            );
        }
        assert_ne!(
            device_body.velocity, drag_only.velocity,
            "pressure delivery must change the body velocity relative to drag-only"
        );
        assert!(
            (device_body.velocity[1] - host_body.velocity[1]).abs()
                < 1.0e-5 * host_body.velocity[1].abs().max(1.0e-6),
            "device body velocity {:?} vs host {:?}",
            device_body.velocity,
            host_body.velocity
        );
        let _ = _drag_only_step;
    }
}
