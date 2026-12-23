//! Driving a lowered configuration through the CPU finite-volume solver and
//! rendering the run report.
//!
//! The CPU path is the `physis-discir` reference solver. The GPU path runs the
//! same flux-form thermal step on Metal in double-single (see `crate::gpu` and
//! `physis_gpu::DsTransportSolver`), reads the field back at census intervals
//! and accumulates the conservation totals in `f64` on the host.

use std::fmt;
use std::time::Duration;

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{
    AdvectionDiffusion, AdvectionDiffusion3D, Bc, Bounds, Bounds3D, CflControl, ConservationLedger,
    ConservationLedger3D, ConservationReport, FaceVector3D, FluxBalance, KahanSum, Region,
    Region3D, Scalar2D, Scalar3D, TimeScheme,
};

use crate::lower::{Config, FlowThermalConfig, ReactionConfig, Thermal3DConfig, ThermalConfig};

/// The operator split the coupled thermal–flow path applies each step.
pub const FLOW_SPLIT: &str = "momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> \
     pressure projection -> energy advection-diffusion with the projected velocity";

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
    /// Oxygen accounting and profile, for a reaction run.
    pub reaction: Option<ReactionOutcome>,
    /// Flow figures, for a coupled thermal–flow run.
    pub flow: Option<FlowOutcome>,
}

/// Velocity and pressure figures from a coupled run.
#[derive(Debug, Clone, Copy)]
pub struct FlowOutcome {
    /// Largest face speed after any step, m/s.
    pub max_velocity: f64,
    /// Mean cell-centred upward velocity in the column above the body, m/s.
    ///
    /// The column is two body radii each side of the axis and one to four
    /// radii above it, so it spans the rising core *and* the return flow that
    /// closes the circulation. It is reported for continuity; the plume itself
    /// is described by [`Self::plume_peak_velocity`].
    pub mean_upward_velocity: f64,
    /// Cells the plume average was taken over.
    pub plume_cells: usize,
    /// Fastest cell-centred upward velocity in the column, m/s.
    pub plume_peak_velocity: f64,
    /// Distance of that peak from the body's axis, in m.
    pub plume_peak_offset: f64,
    /// Mean upward velocity over the outer band of the column at the height of
    /// the peak, m/s; the return flow makes this negative.
    pub plume_edge_velocity: f64,
    /// Mean conjugate-gradient iterations per pressure projection.
    pub mean_pressure_iterations: f64,
    /// Largest conjugate-gradient iteration count in one projection.
    pub max_pressure_iterations: usize,
    /// Largest `|div v|` immediately after a projection, 1/s.
    pub max_divergence: f64,
    /// Largest residual slip on a face touching the body, m/s.
    pub max_slip_speed: f64,
}

/// Oxygen figures from a reaction run.
#[derive(Debug, Clone, Copy)]
pub struct ReactionOutcome {
    /// Total O₂ in the tissue after the steady-state warm-up.
    pub o2_initial: f64,
    /// Total O₂ in the tissue at the end of the run.
    pub o2_final: f64,
    /// O₂ that entered through the capillary wall.
    pub supplied: f64,
    /// O₂ removed by the Michaelis–Menten reaction.
    pub consumed: f64,
    /// `initial + supplied - consumed - final`.
    pub balance: f64,
    /// The same residual relative to the supplied amount.
    pub balance_relative: f64,
    /// Smallest tissue O₂ concentration.
    pub min_tissue: f64,
    /// Mean tissue O₂ concentration.
    pub mean_tissue: f64,
    /// Distance from the wall where O₂ falls to `1/e` of the vessel value.
    pub penetration_depth: f64,
    /// First-order reaction–diffusion length `sqrt(D Km / (n Vmax))`.
    pub analytic_depth: f64,
    /// Steps advanced before accounting to reach steady state.
    pub warmup_steps: usize,
}

/// Advances the configuration by at most `step_cap` steps.
///
/// # Errors
///
/// Returns a message when the solver rejects a step (a malformed `dt`, a grid
/// mismatch, or a non-positive coefficient).
pub fn execute(config: &Config, step_cap: Option<u32>) -> Result<Outcome, String> {
    match config {
        Config::Thermal(config) => execute_thermal(config, step_cap),
        Config::Thermal3D(config) => execute_thermal3d(config, step_cap),
        Config::Flow(config) => execute_flow(config, step_cap),
        Config::Reaction(config) => execute_reaction(config, step_cap),
    }
}

/// Clamps a requested step to the tighter of the momentum, thermal and
/// buoyancy-acceleration stability limits, so the operator-split step is stable
/// in both equations.
///
/// The velocity-based limit only sees the velocity at the start of the step; a
/// hot body accelerates the fluid inside one step, so the clamp additionally
/// requires `dt * 2 (|v| + a dt) / dx <= max_courant` for the largest buoyant
/// acceleration `a`, which bounds the end-of-step velocity as well.
///
/// # Errors
///
/// Returns a message when the request is not a positive finite number.
pub(crate) fn clamp_coupled_dt(
    flow: &IncompressibleFlow,
    thermal: &AdvectionDiffusion,
    cfl: &CflControl,
    max_acceleration: f64,
    requested: f64,
) -> Result<f64, String> {
    let mut limit = flow
        .clamp_dt(cfl, requested)
        .map_err(|error| format!("coupled time step rejected: {error}"))?;
    limit = limit.min(cfl.stable_dt(thermal).unwrap_or(f64::INFINITY));
    if max_acceleration.is_finite() && max_acceleration > 0.0 {
        let grid = flow.grid();
        let cell = grid.dx().min(grid.dy());
        let speed = flow.velocity().max_speed();
        let budget = 2.0 * max_acceleration * cfl.max_courant * cell;
        let accelerated = (-speed + (speed * speed + budget).sqrt()) / (2.0 * max_acceleration);
        limit = limit.min(accelerated);
    }
    Ok(limit)
}

fn execute_flow(config: &FlowThermalConfig, step_cap: Option<u32>) -> Result<Outcome, String> {
    let mut flow_config = FlowConfig::new(config.kinematic_viscosity)
        .with_density(config.density)
        .with_brinkman(config.brinkman)
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-12);
    if let Some(buoyancy) = config.buoyancy {
        flow_config = flow_config.with_buoyancy(buoyancy);
    }
    let mut flow = IncompressibleFlow::new(config.grid.clone(), flow_config)
        .map_err(|error| format!("the flow solver could not be built: {error}"))?;
    if config.velocity != [0.0, 0.0] {
        let velocity = config.velocity;
        flow.set_velocity_fn(|_, _| velocity);
    }

    let mut temperature = config.temperature.clone();
    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&temperature, &config.capacity);

    // The hottest cell drives the largest buoyant acceleration; the field only
    // cools, so this bound stays valid for the whole run.
    let max_acceleration = config
        .buoyancy
        .map(|buoyancy| {
            let deviation = buoyancy.acceleration(temperature.max_abs());
            deviation[0].hypot(deviation[1])
        })
        .unwrap_or(0.0);

    let horizon = config.duration;
    let tolerance = 1e-12 * horizon.max(1.0);
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut max_velocity: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut max_slip_speed: f64 = 0.0;
    let mut max_pressure_iterations = 0usize;
    let mut total_pressure_iterations = 0usize;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let remaining = horizon - time;
        let pre_step_model = flow.thermal_model(config.capacity.field(), &config.diffusivity);
        let dt = clamp_coupled_dt(
            &flow,
            &pre_step_model,
            &config.cfl,
            max_acceleration,
            remaining,
        )?;
        let flow_step = flow
            .step(&config.cfl, dt, Some(&temperature), Some(&config.sphere))
            .map_err(|error| format!("flow step failed: {error}"))?;

        let model = flow.thermal_model(config.capacity.field(), &config.diffusivity);
        let energy_step = temperature
            .advance(&model, flow_step.dt)
            .map_err(|error| format!("energy step failed: {error}"))?;
        ledger.account_flux(&energy_step.fluxes, flow_step.dt);
        temperature = energy_step.state;

        time = (time + flow_step.dt).min(horizon);
        steps += 1;
        max_courant = max_courant.max(flow_step.courant);
        max_velocity = max_velocity.max(flow_step.max_speed);
        max_divergence = max_divergence.max(flow_step.max_divergence);
        max_slip_speed = max_slip_speed.max(flow_step.slip_speed);
        max_pressure_iterations = max_pressure_iterations.max(flow_step.pressure_iterations);
        total_pressure_iterations += flow_step.pressure_iterations;
    }

    let mut conservation = ledger.finish(None, Some((&temperature, &config.capacity)));
    conservation.mass_initial = config.mass;
    conservation.mass_final = config.mass;
    conservation.mass_drift = 0.0;

    let sphere_mean = mean_temperature(&temperature, &config.sphere);
    let water_mean = mean_temperature(&temperature, &config.sphere.complement());
    let plume = plume_profile(
        &flow,
        &config.sphere,
        config.sphere_centre,
        config.sphere_radius,
    );

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        flow: Some(FlowOutcome {
            max_velocity,
            mean_upward_velocity: plume.mean,
            plume_cells: plume.cells,
            plume_peak_velocity: plume.peak,
            plume_peak_offset: plume.peak_offset,
            plume_edge_velocity: plume.edge,
            mean_pressure_iterations: if steps == 0 {
                0.0
            } else {
                total_pressure_iterations as f64 / steps as f64
            },
            max_pressure_iterations,
            max_divergence,
            max_slip_speed,
        }),
    })
}

/// Vertical velocity in the column of fluid above the body.
#[derive(Clone, Copy, Debug)]
struct Plume {
    /// Mean cell-centred upward velocity over the whole column, m/s.
    mean: f64,
    /// Number of cells in the column.
    cells: usize,
    /// Fastest cell-centred upward velocity in the column, m/s.
    peak: f64,
    /// Distance of the peak from the body's axis, in m.
    peak_offset: f64,
    /// Mean upward velocity over the column's outer band at the peak's row.
    edge: f64,
}

/// Measures the column of fluid above the body: `|x - x_c| < 2R` and
/// `1R < y - y_c < 4R`, as in the flow plume test.
///
/// The column is deliberately wide — two radii each side of the axis — so its
/// mean carries both the rising core and the return flow that closes the
/// circulation. The mean therefore understates a plume that is narrower than
/// the column, and can even change sign, so the plume is also characterised
/// where it actually is: the fastest upward sample (with how far it sits off
/// the axis) and the outer band of that same row, which incompressibility
/// forces downward.
fn plume_profile(
    flow: &IncompressibleFlow,
    sphere: &Region,
    centre: [f64; 2],
    radius: f64,
) -> Plume {
    let grid = flow.grid();
    let mut sum = KahanSum::new();
    let mut cells = 0usize;
    let mut peak = f64::NEG_INFINITY;
    let mut peak_offset = f64::NAN;
    let mut peak_row = 0usize;
    let mut samples: Vec<(usize, f64, f64)> = Vec::new();
    for (i, j) in sphere.complement().cells() {
        let [x, y] = grid.cell_center(i, j);
        let offset = (x - centre[0]).abs();
        if offset >= 2.0 * radius || y <= centre[1] + radius || y >= centre[1] + 4.0 * radius {
            continue;
        }
        let upward = 0.5
            * (flow.velocity().y_at(i as isize, j as isize)
                + flow.velocity().y_at(i as isize, j as isize + 1));
        sum.add(upward);
        cells += 1;
        samples.push((j, offset, upward));
        if upward > peak {
            peak = upward;
            peak_offset = offset;
            peak_row = j;
        }
    }
    // Incompressibility forces the return flow down where the core rises, so
    // the outer band of the peak's own row must carry a downward mean.
    let mut edge = KahanSum::new();
    let mut edge_cells = 0usize;
    for (j, offset, upward) in &samples {
        if *j == peak_row && *offset >= 1.5 * radius {
            edge.add(*upward);
            edge_cells += 1;
        }
    }
    Plume {
        mean: if cells == 0 {
            f64::NAN
        } else {
            sum.value() / cells as f64
        },
        cells,
        peak,
        peak_offset,
        edge: if edge_cells == 0 {
            f64::NAN
        } else {
            edge.value() / edge_cells as f64
        },
    }
}

fn execute_thermal(config: &ThermalConfig, step_cap: Option<u32>) -> Result<Outcome, String> {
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
        reaction: None,
        flow: None,
    })
}

/// Runs the conduction-only 3D thermal configuration on the CPU by at most
/// `step_cap` steps.
fn execute_thermal3d(config: &Thermal3DConfig, step_cap: Option<u32>) -> Result<Outcome, String> {
    let mut velocity = FaceVector3D::zero(&config.grid);
    velocity.set_bounds(Bounds3D::neumann());
    let model = AdvectionDiffusion3D::from_fields(velocity, config.diffusivity.clone())
        .with_capacity(config.capacity.field().clone())
        .with_bounds(Bounds3D::neumann());

    let mut temperature = config.temperature.clone();
    let mut ledger = ConservationLedger3D::new();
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
        let dt = config
            .cfl
            .clamp_dt(remaining, &model)
            .map_err(|error| format!("solver step failed: {error}"))?;
        let advance = temperature
            .advance(&model, dt)
            .map_err(|error| format!("solver step failed: {error}"))?;
        ledger.account_flux(&advance.fluxes, dt);
        max_courant = max_courant.max(config.cfl.local_cfl(&model, dt).max_abs());
        temperature = advance.state;
        time = (time + dt).min(horizon);
        steps += 1;
    }

    let report = ledger.finish(None, Some((&temperature, &config.capacity)));
    let conservation = ConservationReport {
        mass_initial: config.mass,
        mass_final: config.mass,
        mass_in: 0.0,
        mass_out: 0.0,
        mass_drift: 0.0,
        energy_initial: report.energy_initial,
        energy_final: report.energy_final,
        energy_in: report.energy_in,
        energy_out: report.energy_out,
        energy_drift: report.energy_drift,
    };
    let sphere_mean = mean_temperature3d(&temperature, &config.sphere);
    let water_mean = mean_temperature3d(&temperature, &config.sphere.complement());

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean,
        water_mean,
        elapsed: Duration::ZERO,
        reaction: None,
        flow: None,
    })
}

/// Runs the reaction–diffusion configuration on the CPU by at most `step_cap`
/// steps.
fn execute_reaction(config: &ReactionConfig, step_cap: Option<u32>) -> Result<Outcome, String> {
    let model = AdvectionDiffusion::uniform(&config.grid, [0.0, 0.0], config.diffusivity)
        .with_time(TimeScheme::Euler);
    let mut state = config.initial.clone();
    let mut bounds = Bounds::neumann();
    bounds.left = Bc::Dirichlet(config.wall_value);
    state.set_bounds(bounds);

    let dt = config
        .cfl
        .stable_dt(&model)
        .ok_or_else(|| "the reaction grid has no stable time step".to_string())?;
    let cfl_rate = config.cfl.local_cfl(&model, 1.0).max_abs();

    // Reach the reaction–diffusion steady state before accounting, so the
    // conserved balance is `supplied = consumed` rather than dominated by the
    // initial charge of the tissue.
    let warmup_tolerance = 1e-10 * config.wall_value;
    let warmup_limit = 400_000;
    let mut warmup_steps = 0;
    loop {
        let (next, _, _) = react_diffuse(&state, &model, config, dt)?;
        let change = max_change(&state, &next, &config.region);
        state = next;
        warmup_steps += 1;
        if change <= warmup_tolerance || warmup_steps >= warmup_limit {
            break;
        }
    }

    let o2_initial = state.volume_integral();
    let horizon = config.duration;
    let tolerance = 1e-12 * horizon.max(1.0);
    let mut time = 0.0;
    let mut steps = 0;
    let mut max_courant: f64 = 0.0;
    let mut supplied = KahanSum::new();
    let mut consumed = 0.0;

    while time < horizon - tolerance {
        if step_cap.is_some_and(|cap| steps as u32 >= cap) {
            break;
        }
        let step = dt.min(horizon - time);
        let (next, step_balance, step_consumed) = react_diffuse(&state, &model, config, step)?;
        supplied.add(step_balance.inflow - step_balance.outflow);
        consumed += step_consumed;
        max_courant = max_courant.max(cfl_rate * step);
        state = next;
        time = (time + step).min(horizon);
        steps += 1;
    }

    let o2_final = state.volume_integral();
    let supplied_total = supplied.value();
    let balance = (o2_initial + supplied_total - consumed) - o2_final;
    let balance_relative = if supplied_total.abs() > 0.0 {
        balance.abs() / supplied_total.abs()
    } else {
        0.0
    };

    let (min_tissue, mean_tissue) = tissue_statistics(&state, &config.region);
    let penetration_depth = penetration_depth(&state, config.wall_value);

    let conservation = ConservationReport {
        mass_initial: o2_initial,
        mass_final: o2_final,
        mass_in: supplied_total,
        mass_drift: balance,
        ..ConservationReport::default()
    };

    Ok(Outcome {
        backend: "cpu".to_owned(),
        steps,
        simulated_seconds: time,
        max_courant,
        conservation,
        sphere_mean: f64::NAN,
        water_mean: f64::NAN,
        elapsed: Duration::ZERO,
        reaction: Some(ReactionOutcome {
            o2_initial,
            o2_final,
            supplied: supplied_total,
            consumed,
            balance,
            balance_relative,
            min_tissue,
            mean_tissue,
            penetration_depth,
            analytic_depth: config.analytic_depth,
            warmup_steps,
        }),
        flow: None,
    })
}

/// One operator-split step: diffuse with the finite-volume core, then consume
/// the substrate implicitly so the reaction cannot drive it negative.
fn react_diffuse(
    state: &Scalar2D,
    model: &AdvectionDiffusion,
    config: &ReactionConfig,
    dt: f64,
) -> Result<(Scalar2D, FluxBalance, f64), String> {
    let advance = state
        .advance(model, dt)
        .map_err(|error| format!("solver step failed: {error}"))?;
    let balance = advance.fluxes.boundary_balance(state.grid(), dt);
    let mut next = advance.state;

    let reaction = &config.network.reactions()[config.reaction_index];
    let expanded = reaction.expanded_substrates();
    let mut values = vec![0.0; expanded.len()];
    let reactions_per_substrate = -config.substrate_delta as f64;
    let volume = config.grid.volume();
    let mut consumed = 0.0;

    for (i, j) in config.region.cells() {
        let old = next.value(i as isize, j as isize);
        if old <= 0.0 {
            continue;
        }
        values.fill(0.0);
        for (slot, &species) in expanded.iter().enumerate() {
            if species == config.substrate {
                values[slot] = old;
            }
        }
        let rate = reaction.law().rate(&values);
        if !rate.is_finite() {
            return Err("the reaction rate became non-finite".to_string());
        }

        // Implicit Euler for dc/dt = -n Vmax c/(Km + c), positive root of
        // (c_new - c)(Km + c_new) + n Vmax dt c_new = 0.
        let a = config.km - old + dt * reactions_per_substrate * config.vmax;
        let discriminant = a * a + 4.0 * config.km * old;
        let updated = (0.5 * (-a + discriminant.sqrt())).clamp(0.0, old);
        consumed += (old - updated) * volume;
        next.set_value(i, j, updated);
    }

    Ok((next, balance, consumed))
}

fn max_change(before: &Scalar2D, after: &Scalar2D, region: &Region) -> f64 {
    let mut change: f64 = 0.0;
    for (i, j) in region.cells() {
        change = change.max(
            (after.value(i as isize, j as isize) - before.value(i as isize, j as isize)).abs(),
        );
    }
    change
}

fn tissue_statistics(state: &Scalar2D, region: &Region) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut total = KahanSum::new();
    let mut count = 0;
    for (i, j) in region.cells() {
        let value = state.value(i as isize, j as isize);
        min = min.min(value);
        total.add(value);
        count += 1;
    }
    let mean = if count > 0 {
        total.value() / count as f64
    } else {
        f64::NAN
    };
    (min, mean)
}

fn penetration_depth(state: &Scalar2D, wall_value: f64) -> f64 {
    let grid = state.grid();
    let target = wall_value / std::f64::consts::E;
    let mut previous = column_mean(state, 0);
    if previous <= target {
        return 0.5 * grid.dx();
    }
    for i in 1..grid.nx() {
        let current = column_mean(state, i);
        if current <= target {
            let x0 = (i as f64 - 0.5) * grid.dx();
            let x1 = (i as f64 + 0.5) * grid.dx();
            let fraction = (previous - target) / (previous - current);
            return x0 + fraction * (x1 - x0);
        }
        previous = current;
    }
    0.5 * (grid.nx() as f64 + 1.0) * grid.dx()
}

fn column_mean(state: &Scalar2D, i: usize) -> f64 {
    let mut total = KahanSum::new();
    for j in 0..state.grid().ny() {
        total.add(state.value(i as isize, j as isize));
    }
    total.value() / state.grid().ny() as f64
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

fn mean_temperature3d(temperature: &Scalar3D, region: &Region3D) -> f64 {
    let count = region.count();
    if count == 0 {
        return f64::NAN;
    }
    let mut total = KahanSum::new();
    for (i, j, k) in region.cells() {
        total.add(temperature.value(i as isize, j as isize, k as isize));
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
        match self.config {
            Config::Thermal(config) => self.fmt_thermal(f, config),
            Config::Thermal3D(config) => self.fmt_thermal3d(f, config),
            Config::Flow(config) => self.fmt_flow(f, config),
            Config::Reaction(config) => self.fmt_reaction(f, config),
        }
    }
}

impl Report<'_> {
    fn fmt_thermal3d(&self, f: &mut fmt::Formatter<'_>, config: &Thermal3DConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        writeln!(
            f,
            "grid: {} x {} x {} cells ({:?} m per cell)",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.nz(),
            config.grid.dx()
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

    fn fmt_thermal(&self, f: &mut fmt::Formatter<'_>, config: &ThermalConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.dx()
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

    fn fmt_flow(&self, f: &mut fmt::Formatter<'_>, config: &FlowThermalConfig) -> fmt::Result {
        let outcome = self.outcome;
        let conservation = &outcome.conservation;
        let flow = outcome.flow.expect("a coupled run has flow figures");
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.dx()
        )?;
        writeln!(f, "backend: {}", outcome.backend)?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "operator split: {FLOW_SPLIT}")?;
        writeln!(f, "max velocity: {:?} m/s", flow.max_velocity)?;
        writeln!(
            f,
            "mean upward velocity above sphere: {:?} m/s ({} cells; column mean over |x - x_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)",
            flow.mean_upward_velocity, flow.plume_cells
        )?;
        writeln!(
            f,
            "peak upward velocity above sphere: {:?} m/s ({:.2} R off the axis)",
            flow.plume_peak_velocity,
            flow.plume_peak_offset / config.sphere_radius
        )?;
        writeln!(
            f,
            "return flow at the column edge: {:?} m/s (mean over |x - x_c| >= 1.5R at the peak's height)",
            flow.plume_edge_velocity
        )?;
        writeln!(
            f,
            "pressure CG iterations per step: mean {:?}, max {}",
            flow.mean_pressure_iterations, flow.max_pressure_iterations
        )?;
        writeln!(
            f,
            "max |div v| after projection: {:?} 1/s",
            flow.max_divergence
        )?;
        writeln!(f, "max slip speed on body: {:?} m/s", flow.max_slip_speed)?;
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

    fn fmt_reaction(&self, f: &mut fmt::Formatter<'_>, config: &ReactionConfig) -> fmt::Result {
        let outcome = self.outcome;
        let oxygen = outcome.reaction.expect("a reaction run has oxygen figures");
        writeln!(
            f,
            "grid: {} x {} cells ({:?} m per cell)",
            config.grid.nx(),
            config.grid.ny(),
            config.grid.dx()
        )?;
        writeln!(f, "steps: {}", outcome.steps)?;
        writeln!(f, "simulated seconds: {:?}", outcome.simulated_seconds)?;
        writeln!(f, "max CFL: {:?}", outcome.max_courant)?;
        writeln!(f, "steady-state warm-up steps: {}", oxygen.warmup_steps)?;
        writeln!(f, "O2 total before: {:?} mol", oxygen.o2_initial)?;
        writeln!(f, "O2 total after: {:?} mol", oxygen.o2_final)?;
        writeln!(f, "O2 supplied through wall: {:?} mol", oxygen.supplied)?;
        writeln!(f, "O2 consumed by respiration: {:?} mol", oxygen.consumed)?;
        writeln!(
            f,
            "O2 conservation residual: {:?} mol (relative {:?})",
            oxygen.balance, oxygen.balance_relative
        )?;
        writeln!(f, "min tissue O2: {:?} mol/m³", oxygen.min_tissue)?;
        writeln!(f, "mean tissue O2: {:?} mol/m³", oxygen.mean_tissue)?;
        writeln!(
            f,
            "penetration depth: {:?} m (analytic lambda {:?} m)",
            oxygen.penetration_depth, oxygen.analytic_depth
        )?;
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
        "  \"elapsed_seconds\": {},\n",
        json_number(outcome.elapsed.as_secs_f64())
    ));
    match config {
        Config::Thermal3D(config) => {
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
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"dx\": {}, \"dy\": {}, \"dz\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                config.grid.nz(),
                json_number(config.grid.dx()),
                json_number(config.grid.dy()),
                json_number(config.grid.dz())
            ));
        }
        Config::Thermal(config) => {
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
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                json_number(config.grid.dx())
            ));
        }
        Config::Flow(config) => {
            let flow = outcome.flow.expect("a coupled run has flow figures");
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
                "  \"max_velocity\": {},\n",
                json_number(flow.max_velocity)
            ));
            out.push_str(&format!(
                "  \"mean_upward_velocity_above_sphere\": {},\n",
                json_number(flow.mean_upward_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_above_sphere\": {},\n",
                json_number(flow.plume_peak_velocity)
            ));
            out.push_str(&format!(
                "  \"peak_upward_velocity_offset\": {},\n",
                json_number(flow.plume_peak_offset)
            ));
            out.push_str(&format!(
                "  \"return_flow_at_column_edge\": {},\n",
                json_number(flow.plume_edge_velocity)
            ));
            out.push_str(&format!("  \"plume_cells\": {},\n", flow.plume_cells));
            out.push_str(&format!(
                "  \"pressure_iterations_mean\": {},\n",
                json_number(flow.mean_pressure_iterations)
            ));
            out.push_str(&format!(
                "  \"pressure_iterations_max\": {},\n",
                flow.max_pressure_iterations
            ));
            out.push_str(&format!(
                "  \"max_divergence\": {},\n",
                json_number(flow.max_divergence)
            ));
            out.push_str(&format!(
                "  \"max_slip_speed\": {},\n",
                json_number(flow.max_slip_speed)
            ));
            out.push_str(&format!(
                "  \"operator_split\": {},\n",
                json_string(FLOW_SPLIT)
            ));
            out.push_str(&format!(
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                json_number(config.grid.dx())
            ));
        }
        Config::Reaction(config) => {
            let oxygen = outcome.reaction.expect("a reaction run has oxygen figures");
            out.push_str(&format!(
                "  \"o2_initial\": {},\n",
                json_number(oxygen.o2_initial)
            ));
            out.push_str(&format!(
                "  \"o2_final\": {},\n",
                json_number(oxygen.o2_final)
            ));
            out.push_str(&format!(
                "  \"o2_supplied\": {},\n",
                json_number(oxygen.supplied)
            ));
            out.push_str(&format!(
                "  \"o2_consumed\": {},\n",
                json_number(oxygen.consumed)
            ));
            out.push_str(&format!(
                "  \"o2_conservation_residual\": {},\n",
                json_number(oxygen.balance)
            ));
            out.push_str(&format!(
                "  \"o2_conservation_relative\": {},\n",
                json_number(oxygen.balance_relative)
            ));
            out.push_str(&format!(
                "  \"min_tissue_o2\": {},\n",
                json_number(oxygen.min_tissue)
            ));
            out.push_str(&format!(
                "  \"mean_tissue_o2\": {},\n",
                json_number(oxygen.mean_tissue)
            ));
            out.push_str(&format!(
                "  \"penetration_depth\": {},\n",
                json_number(oxygen.penetration_depth)
            ));
            out.push_str(&format!(
                "  \"analytic_lambda\": {},\n",
                json_number(oxygen.analytic_depth)
            ));
            out.push_str(&format!("  \"warmup_steps\": {},\n", oxygen.warmup_steps));
            out.push_str(&format!(
                "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"dx\": {}}},\n",
                config.grid.nx(),
                config.grid.ny(),
                json_number(config.grid.dx())
            ));
        }
    }
    out.push_str("  \"notes\": [");
    for (index, note) in config.notes().iter().enumerate() {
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

#[cfg(test)]
mod tests {
    use super::clamp_coupled_dt;
    use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
    use physis_discir::{AdvectionDiffusion, CflControl, Grid2D};

    #[test]
    fn the_coupled_step_is_clamped_by_the_buoyant_acceleration() {
        let grid = Grid2D::square(1.0, 24).unwrap();
        let mut flow = IncompressibleFlow::new(
            grid.clone(),
            FlowConfig::new(1.0e-6).with_bounds(FlowBounds::periodic()),
        )
        .unwrap();
        flow.set_velocity_fn(|_, _| [0.05, 0.0]);
        let thermal = AdvectionDiffusion::uniform(&grid, [0.05, 0.0], 1.0e-7);
        let cfl = CflControl::new(0.5);
        let acceleration = 0.633;

        let flow_limit = flow.stable_dt(&cfl).unwrap();
        let acceleration_limit = (-0.05
            + (0.05f64 * 0.05 + 2.0 * acceleration * cfl.max_courant * grid.dx()).sqrt())
            / (2.0 * acceleration);
        let expected = flow_limit
            .min(acceleration_limit)
            .min(cfl.stable_dt(&thermal).unwrap_or(f64::INFINITY));

        let dt = clamp_coupled_dt(&flow, &thermal, &cfl, acceleration, 1.0e9).unwrap();
        assert!(
            dt < 1.0e9,
            "a request past the limit must be clamped, got {dt:e}"
        );
        assert!(
            dt <= expected + 1e-12 * expected,
            "clamped {dt:e} exceeds the coupled limit {expected:e}"
        );
        assert!(
            (dt - expected).abs() <= 1e-9 * expected,
            "dt {dt:e} vs {expected:e}"
        );

        // Without a buoyant acceleration the velocity limit is the binding one.
        let passive = clamp_coupled_dt(&flow, &thermal, &cfl, 0.0, 1.0e9).unwrap();
        assert!((passive - flow_limit).abs() <= 1e-12 * flow_limit);
        println!(
            "coupled clamp: flow {flow_limit:e}, buoyant {acceleration_limit:e}, applied {dt:e}"
        );
    }
}
