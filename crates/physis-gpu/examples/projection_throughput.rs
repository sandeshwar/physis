//! Measures the GPU pressure projection inside a full coupled thermal–flow
//! step: CPU momentum prediction (advection, viscosity, buoyancy, Brinkman) →
//! GPU projection (pressure Poisson + velocity update) → GPU coupled thermal
//! step, against the current mixed path where the whole momentum step
//! (prediction *and* projection) stays on the host.
//!
//! ```text
//! cargo run --release -p physis-gpu --example projection_throughput -- \
//!     --sizes 80,512,1280 --steps 2 --repeat 1
//! ```

use std::error::Error;
use std::time::Instant;

use physis_discir::flow::{Brinkman, Buoyancy, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Location, Region, Scalar2D};
use physis_gpu::{
    CoupledModel, Device, DsTransportSolver, Grid, PressureProjection, ProjectionBounds,
    ProjectionConfig,
};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const AMBIENT: f64 = 293.0;
const DENSITY: f64 = 998.0;
const VISCOSITY: f64 = 1.0e-6;
const MAX_ITERATIONS: usize = 25_000;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu pressure projection: full coupled step");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);
    println!(
        "  sizes:        {} steps, {} repeat(s)",
        options.steps, options.repeat
    );

    for &nx in &options.sizes {
        let fixture = fixture(nx);
        let cells = (nx * nx) as f64;

        // Warm-up (pipeline cache, command buffer) on a small throwaway solve.
        {
            let model = fixture.coupled_model(&fixture.initial_velocity());
            let mut solver = DsTransportSolver::new_coupled(&device, Grid::new(nx, nx)?, model)?;
            solver.upload_state(&fixture.temperature_gpu)?;
            solver.step(1.0e-6)?;
            solver.read_f64()?;
        }

        let mut best_gpu = f64::INFINITY;
        let mut gpu_run = None;
        for _ in 0..options.repeat {
            let run = run_gpu_projection(
                &device,
                &fixture,
                options.steps,
                options.max_iterations,
                options.warmup,
            )?;
            if run.total < best_gpu {
                best_gpu = run.total;
                gpu_run = Some(run);
            }
        }
        let gpu_run = gpu_run.expect("at least one repeat");
        let mut best_mixed = f64::INFINITY;
        let mut mixed_run = None;
        if !options.gpu_only {
            for _ in 0..options.repeat {
                let run = run_mixed(&device, &fixture, options.steps, options.warmup)?;
                if run.total < best_mixed {
                    best_mixed = run.total;
                    mixed_run = Some(run);
                }
            }
        }

        println!("\n  === {}x{} ({} cells) ===", nx, nx, nx * nx);
        println!(
            "  gpu projection: {:.6} s total  ({:.3e} cells/s)  mean {:.0} iters, {:.1} syncs/step",
            gpu_run.total,
            cells * f64::from(options.steps) / gpu_run.total,
            gpu_run.iterations as f64 / f64::from(options.steps),
            gpu_run.host_syncs as f64 / f64::from(options.steps),
        );
        println!(
            "    prediction {:.6} s  projection {:.6} s  thermal {:.6} s  readback {:.6} s",
            gpu_run.prediction, gpu_run.projection, gpu_run.thermal, gpu_run.readback,
        );
        if let Some(mixed_run) = &mixed_run {
            println!(
                "  mixed path:     {:.6} s total  ({:.3e} cells/s)  speed-up {:.2}x",
                mixed_run.total,
                cells * f64::from(options.steps) / mixed_run.total,
                mixed_run.total / gpu_run.total,
            );
            println!(
                "    cpu momentum {:.6} s  thermal {:.6} s  readback {:.6} s",
                mixed_run.prediction + mixed_run.projection,
                mixed_run.thermal,
                mixed_run.readback,
            );
        }
        if let Some(mixed_run) = &mixed_run {
            println!(
                "  iterations/step: gpu (Jacobi) {:.0} (residual {:.2e}), cpu (IC(0)) {:.0} (residual {:.2e})",
                gpu_run.iterations as f64 / f64::from(options.steps),
                gpu_run.residual,
                mixed_run.iterations as f64 / f64::from(options.steps),
                mixed_run.residual,
            );
        } else {
            println!(
                "  iterations/step: gpu (Jacobi) {:.0} (residual {:.2e})",
                gpu_run.iterations as f64 / f64::from(options.steps),
                gpu_run.residual,
            );
        }
        if !gpu_run.convergence.is_empty() {
            let mut last = 0usize;
            print!("    convergence (last step):");
            for sample in gpu_run.convergence.iter().rev().take(12).rev() {
                if sample.0 != last {
                    print!(" {}:{:.1e}", sample.0, sample.1);
                    last = sample.0;
                }
            }
            println!();
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Options {
    sizes: [u32; 3],
    steps: u32,
    repeat: u32,
    gpu_only: bool,
    max_iterations: usize,
    warmup: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            sizes: [80, 512, 1280],
            steps: 2,
            repeat: 1,
            gpu_only: false,
            max_iterations: MAX_ITERATIONS,
            warmup: true,
        };
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--sizes" => {
                    let raw = value()?;
                    let parsed: Vec<u32> = raw
                        .split(',')
                        .map(|part| part.parse::<u32>())
                        .collect::<Result<_, _>>()
                        .map_err(|_| "bad --sizes".to_owned())?;
                    if parsed.len() != 3 {
                        return Err("--sizes takes three comma-separated sizes".to_owned());
                    }
                    options.sizes = [parsed[0], parsed[1], parsed[2]];
                }
                "--steps" => {
                    options.steps = value()?.parse().map_err(|_| "bad --steps".to_owned())?;
                }
                "--repeat" => {
                    options.repeat = value()?.parse().map_err(|_| "bad --repeat".to_owned())?;
                }
                "--gpu-only" => options.gpu_only = true,
                "--no-warmup" => options.warmup = false,
                "--iters" => {
                    options.max_iterations =
                        value()?.parse().map_err(|_| "bad --iters".to_owned())?;
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}

struct Fixture {
    nx: u32,
    cpu_grid: physis_discir::Grid2D,
    gpu_grid: Grid,
    body: Region,
    body_mask: Vec<bool>,
    temperature: Scalar2D,
    temperature_gpu: Vec<f64>,
    capacity_gpu: Vec<f64>,
    diffusivity_gpu: Vec<f64>,
    cfl: CflControl,
    dt: f64,
}

impl Fixture {
    /// A Taylor-Green velocity that satisfies the wall/body conditions; used
    /// only to warm the transport solver's pipeline cache.
    fn initial_velocity(&self) -> (Vec<f64>, Vec<f64>) {
        let nx = self.nx as usize;
        let dx = self.cpu_grid.dx();
        let dy = self.cpu_grid.dy();
        let mut vx = vec![0.0; (nx + 1) * nx];
        let mut vy = vec![0.0; nx * (nx + 1)];
        for j in 0..nx {
            for i in 0..=nx {
                let x = i as f64 * dx;
                let y = (j as f64 + 0.5) * dy;
                let value =
                    0.1 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos();
                vx[j * (nx + 1) + i] = value;
            }
        }
        for j in 0..=nx {
            for i in 0..nx {
                let x = (i as f64 + 0.5) * dx;
                let y = j as f64 * dy;
                let value =
                    -0.1 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin();
                vy[j * nx + i] = value;
            }
        }
        (vx, vy)
    }

    fn coupled_model(&self, velocity: &(Vec<f64>, Vec<f64>)) -> CoupledModel {
        CoupledModel::new(
            self.cpu_grid.dx(),
            self.cpu_grid.dy(),
            velocity.0.clone(),
            velocity.1.clone(),
            self.capacity_gpu.clone(),
            self.diffusivity_gpu.clone(),
            0.5,
        )
        .with_body(self.body_mask.clone())
    }
}

fn fixture(nx: u32) -> Fixture {
    let n = nx as usize;
    let cpu_grid = physis_discir::Grid2D::square(1.0, n).expect("cpu grid");
    let gpu_grid = Grid::new(nx, nx).expect("gpu grid");
    let dx = cpu_grid.dx();
    let dy = cpu_grid.dy();
    let body = Region::disk(&cpu_grid, [0.5, 0.5], 0.14);
    let mut capacity = Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_CAPACITY);
    let mut diffusivity = Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_DIFFUSIVITY);
    let mut body_mask = vec![false; n * n];
    for j in 0..n {
        for i in 0..n {
            if body.contains(i, j) {
                body_mask[j * n + i] = true;
                capacity.set_value(i, j, SOLID_CAPACITY);
                diffusivity.set_value(i, j, SOLID_DIFFUSIVITY);
            }
        }
    }
    let mut temperature = Scalar2D::cell(cpu_grid.clone());
    let mut temperature_gpu = vec![0.0; gpu_grid.len()];
    let mut capacity_gpu = vec![0.0; gpu_grid.len()];
    let mut diffusivity_gpu = vec![0.0; gpu_grid.len()];
    for j in 0..n {
        for i in 0..n {
            let cx = (i as f64 + 0.5) * dx - 0.5;
            let cy = (j as f64 + 0.5) * dy - 0.5;
            let value = AMBIENT + 250.0 * (-(cx * cx + cy * cy) / 0.02).exp();
            temperature.set_value(i, j, value);
            let index = gpu_grid.index(i as u32, j as u32);
            temperature_gpu[index] = value;
            capacity_gpu[index] = capacity.value(i as isize, j as isize);
            diffusivity_gpu[index] = diffusivity.value(i as isize, j as isize);
        }
    }

    let cfl = CflControl {
        max_courant: 0.5,
        substep_threshold: 0.25,
    };
    let flow = flow_for(&cpu_grid, &body);
    let dt = flow.clamp_dt(&cfl, 1.0e-1).expect("a positive stable step");
    Fixture {
        nx,
        cpu_grid,
        gpu_grid,
        body,
        body_mask,
        temperature,
        temperature_gpu,
        capacity_gpu,
        diffusivity_gpu,
        cfl,
        dt,
    }
}

fn flow_for(grid: &physis_discir::Grid2D, body: &Region) -> IncompressibleFlow {
    let mut config = FlowConfig::new(VISCOSITY)
        .with_density(DENSITY)
        .with_buoyancy(Buoyancy::new([0.0, -9.81], 2.0e-4, AMBIENT))
        .with_brinkman(Brinkman::new(1.0e-2))
        .with_pressure_tolerance(1.0e-11);
    config.pressure_max_iterations = MAX_ITERATIONS;
    let _ = body;
    IncompressibleFlow::new(grid.clone(), config).expect("flow")
}

#[derive(Clone, Copy, Default)]
struct Timings {
    total: f64,
    prediction: f64,
    projection: f64,
    thermal: f64,
    readback: f64,
    iterations: usize,
    host_syncs: usize,
    residual: f64,
}

struct Run {
    total: f64,
    prediction: f64,
    projection: f64,
    thermal: f64,
    readback: f64,
    iterations: usize,
    host_syncs: usize,
    residual: f64,
    convergence: Vec<(usize, f64)>,
}

impl From<Timings> for Run {
    fn from(t: Timings) -> Self {
        Self {
            total: t.total,
            prediction: t.prediction,
            projection: t.projection,
            thermal: t.thermal,
            readback: t.readback,
            iterations: t.iterations,
            host_syncs: t.host_syncs,
            residual: t.residual,
            convergence: Vec::new(),
        }
    }
}

/// One step of the current mixed path: CPU `IncompressibleFlow::step`
/// (prediction + IC(0) projection) and the GPU thermal step.
fn advance_mixed(
    flow: &mut IncompressibleFlow,
    transport: &mut DsTransportSolver<'_>,
    fixture: &Fixture,
    temperature: &mut Scalar2D,
) -> Result<Timings, Box<dyn Error>> {
    let n = fixture.nx as usize;
    let mut timing = Timings::default();
    let start = Instant::now();
    let flow_step = flow.step(
        &fixture.cfl,
        fixture.dt,
        Some(temperature),
        Some(&fixture.body),
    )?;
    let after_momentum = start.elapsed().as_secs_f64();
    let mut vx = Vec::with_capacity((n + 1) * n);
    for j in 0..n {
        for i in 0..=n {
            vx.push(flow.velocity().x.value(i as isize, j as isize));
        }
    }
    let mut vy = Vec::with_capacity(n * (n + 1));
    for j in 0..=n {
        for i in 0..n {
            vy.push(flow.velocity().y.value(i as isize, j as isize));
        }
    }
    let after_extract = start.elapsed().as_secs_f64();
    transport.update_velocity(&vx, &vy)?;
    transport.step(fixture.dt)?;
    let after_thermal = start.elapsed().as_secs_f64();
    let haloed = transport.read_f64()?;
    for j in 0..n {
        for i in 0..n {
            temperature.set_value(i, j, haloed[fixture.gpu_grid.index(i as u32, j as u32)]);
        }
    }
    let total = start.elapsed().as_secs_f64();
    timing.prediction = after_momentum;
    timing.projection = after_extract - after_momentum;
    timing.thermal = after_thermal - after_extract;
    timing.readback = total - after_thermal;
    timing.total = total;
    timing.iterations = flow_step.pressure_iterations;
    timing.residual = flow_step.pressure_residual;
    Ok(timing)
}

fn run_mixed(
    device: &Device,
    fixture: &Fixture,
    steps: u32,
    warmup: bool,
) -> Result<Run, Box<dyn Error>> {
    let mut flow = flow_for(&fixture.cpu_grid, &fixture.body);
    let velocity = fixture.initial_velocity();
    let mut transport =
        DsTransportSolver::new_coupled(device, fixture.gpu_grid, fixture.coupled_model(&velocity))?;
    transport.upload_state(&fixture.temperature_gpu)?;
    let mut temperature = fixture.temperature.clone();

    // One untimed warm-up step so both paths start from the same warm state.
    if warmup {
        eprintln!("    mixed warm-up…");
        advance_mixed(&mut flow, &mut transport, fixture, &mut temperature)?;
        eprintln!("    mixed warm-up done");
    }
    let mut total = Timings::default();
    for step_index in 0..steps {
        eprintln!("    mixed step {step_index}…");
        let step = advance_mixed(&mut flow, &mut transport, fixture, &mut temperature)?;
        total.total += step.total;
        total.prediction += step.prediction;
        total.projection += step.projection;
        total.thermal += step.thermal;
        total.readback += step.readback;
        total.iterations += step.iterations;
        total.residual = step.residual;
    }
    Ok(total.into())
}

/// One step of the new path: CPU momentum prediction, GPU projection and GPU
/// thermal step.
struct GpuStep {
    timing: Timings,
    residual: f64,
    convergence: Vec<(usize, f64)>,
}

fn advance_gpu_projection(
    flow: &mut IncompressibleFlow,
    transport: &mut DsTransportSolver<'_>,
    projection: &mut PressureProjection<'_>,
    fixture: &Fixture,
    temperature: &mut Scalar2D,
    warm_start: &mut Option<Vec<f64>>,
) -> Result<GpuStep, Box<dyn Error>> {
    let n = fixture.nx as usize;
    let mut timing = Timings::default();
    let start = Instant::now();
    let prediction = flow.predict_velocity(
        &fixture.cfl,
        fixture.dt,
        Some(temperature),
        Some(&fixture.body),
    )?;
    let after_prediction = start.elapsed().as_secs_f64();

    let mut vx = Vec::with_capacity((n + 1) * n);
    for j in 0..n {
        for i in 0..=n {
            vx.push(prediction.velocity.x.value(i as isize, j as isize));
        }
    }
    let mut vy = Vec::with_capacity(n * (n + 1));
    for j in 0..=n {
        for i in 0..n {
            vy.push(prediction.velocity.y.value(i as isize, j as isize));
        }
    }
    let outcome = projection.project(&vx, &vy, prediction.dt, warm_start.as_deref())?;
    let after_projection = start.elapsed().as_secs_f64();

    // Hand the corrected velocity to the CPU state for the next predictor.
    let mut ux = Scalar2D::x_face(fixture.cpu_grid.clone());
    let mut vy_field = Scalar2D::y_face(fixture.cpu_grid.clone());
    for j in 0..n {
        for i in 0..=n {
            ux.set(i, j, [outcome.velocity_x[j * (n + 1) + i]]);
        }
    }
    for j in 0..=n {
        for i in 0..n {
            vy_field.set(i, j, [outcome.velocity_y[j * n + i]]);
        }
    }
    flow.set_velocity(physis_discir::FaceVector2D { x: ux, y: vy_field });
    *warm_start = Some(outcome.pressure.clone());

    transport.update_velocity(&outcome.velocity_x, &outcome.velocity_y)?;
    transport.step(prediction.dt)?;
    let after_thermal = start.elapsed().as_secs_f64();
    let haloed = transport.read_f64()?;
    for j in 0..n {
        for i in 0..n {
            temperature.set_value(i, j, haloed[fixture.gpu_grid.index(i as u32, j as u32)]);
        }
    }
    let total = start.elapsed().as_secs_f64();
    timing.prediction = after_prediction;
    timing.projection = after_projection - after_prediction;
    timing.thermal = after_thermal - after_projection;
    timing.readback = total - after_thermal;
    timing.total = total;
    timing.iterations = outcome.iterations;
    timing.host_syncs = outcome.host_syncs;
    timing.residual = outcome.residual;
    Ok(GpuStep {
        timing,
        residual: outcome.residual,
        convergence: outcome
            .convergence
            .iter()
            .map(|sample| (sample.iterations, sample.residual))
            .collect(),
    })
}

fn run_gpu_projection(
    device: &Device,
    fixture: &Fixture,
    steps: u32,
    max_iterations: usize,
    warmup: bool,
) -> Result<Run, Box<dyn Error>> {
    let mut flow = flow_for(&fixture.cpu_grid, &fixture.body);
    let velocity = fixture.initial_velocity();
    let mut transport =
        DsTransportSolver::new_coupled(device, fixture.gpu_grid, fixture.coupled_model(&velocity))?;
    transport.upload_state(&fixture.temperature_gpu)?;
    let mut projection = PressureProjection::new(
        device,
        fixture.gpu_grid,
        ProjectionConfig::new(fixture.cpu_grid.dx(), fixture.cpu_grid.dy())
            .with_bounds(ProjectionBounds::no_slip())
            .with_tolerance(1.0e-11)
            .with_max_iterations(max_iterations)
            .with_checkpoint(64),
        Some(&fixture.body_mask),
    )?;
    let mut temperature = fixture.temperature.clone();
    let mut warm_start: Option<Vec<f64>> = None;

    // One untimed warm-up step so both paths start from the same warm state.
    if warmup {
        eprintln!("    gpu warm-up…");
        advance_gpu_projection(
            &mut flow,
            &mut transport,
            &mut projection,
            fixture,
            &mut temperature,
            &mut warm_start,
        )?;
        eprintln!("    gpu warm-up done");
    }

    let mut total = Timings::default();
    let mut convergence = Vec::new();
    let mut residual = 0.0;
    for step_index in 0..steps {
        eprintln!("    gpu step {step_index}…");
        let step = advance_gpu_projection(
            &mut flow,
            &mut transport,
            &mut projection,
            fixture,
            &mut temperature,
            &mut warm_start,
        )?;
        total.total += step.timing.total;
        total.prediction += step.timing.prediction;
        total.projection += step.timing.projection;
        total.thermal += step.timing.thermal;
        total.readback += step.timing.readback;
        total.iterations += step.timing.iterations;
        total.host_syncs += step.timing.host_syncs;
        total.residual = step.residual;
        convergence = step.convergence;
        residual = step.residual;
    }
    let _ = residual;
    let mut run: Run = total.into();
    run.convergence = convergence;
    Ok(run)
}
